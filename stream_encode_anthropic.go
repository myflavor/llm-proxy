package main

import (
	"io"
	"net/http"
)

// anthropicEncoder writes Anthropic Messages SSE from IR stream events.
type anthropicEncoder struct {
	w       io.Writer
	flusher http.Flusher
	model   string
	msgID   string

	started bool
	stopped bool
	inTok   int
	outTok  int
	finish  string // IR stop reason

	blocks     []*anthBlock
	toolBlocks map[int]*anthBlock // IR ToolIndex → block
}

type anthBlock struct {
	index     int
	blockType string // thinking / text / tool_use
	closed    bool
}

func newAnthropicEncoder(w io.Writer, flusher http.Flusher, model string, initialInputTokens int) *anthropicEncoder {
	return &anthropicEncoder{
		w:          w,
		flusher:    flusher,
		model:      model,
		msgID:      newMessageID(),
		inTok:      initialInputTokens,
		finish:     "end_turn",
		toolBlocks: map[int]*anthBlock{},
	}
}

func (e *anthropicEncoder) emit(event string, data interface{}) error {
	return emitSSE(e.w, e.flusher, event, data)
}

func (e *anthropicEncoder) ensureStarted() error {
	if e.started {
		return nil
	}
	e.started = true
	return e.emit("message_start", map[string]interface{}{
		"type": "message_start",
		"message": map[string]interface{}{
			"id": e.msgID, "type": "message", "role": "assistant", "content": []interface{}{},
			"model": e.model, "stop_reason": nil, "stop_sequence": nil,
			"usage": map[string]int{"input_tokens": e.inTok, "output_tokens": 0},
		},
	})
}

func (e *anthropicEncoder) alloc(bt string) *anthBlock {
	bs := &anthBlock{index: len(e.blocks), blockType: bt}
	e.blocks = append(e.blocks, bs)
	return bs
}

func (e *anthropicEncoder) closeBlock(bs *anthBlock) error {
	if bs == nil || bs.closed {
		return nil
	}
	bs.closed = true
	return e.emit("content_block_stop", map[string]interface{}{
		"type": "content_block_stop", "index": bs.index,
	})
}

func (e *anthropicEncoder) closeOpen(types ...string) error {
	allow := map[string]bool{}
	for _, t := range types {
		allow[t] = true
	}
	for _, bs := range e.blocks {
		if !bs.closed && (len(allow) == 0 || allow[bs.blockType]) {
			if err := e.closeBlock(bs); err != nil {
				return err
			}
		}
	}
	return nil
}

func (e *anthropicEncoder) openThinking() (*anthBlock, error) {
	for _, bs := range e.blocks {
		if bs.blockType == "thinking" && !bs.closed {
			return bs, nil
		}
	}
	bs := e.alloc("thinking")
	if err := e.emit("content_block_start", map[string]interface{}{
		"type": "content_block_start", "index": bs.index,
		"content_block": map[string]interface{}{"type": "thinking", "thinking": ""},
	}); err != nil {
		return nil, err
	}
	return bs, nil
}

func (e *anthropicEncoder) openText() (*anthBlock, error) {
	if err := e.closeOpen("thinking"); err != nil {
		return nil, err
	}
	for _, bs := range e.blocks {
		if bs.blockType == "text" && !bs.closed {
			return bs, nil
		}
	}
	bs := e.alloc("text")
	if err := e.emit("content_block_start", map[string]interface{}{
		"type": "content_block_start", "index": bs.index,
		"content_block": map[string]interface{}{"type": "text", "text": ""},
	}); err != nil {
		return nil, err
	}
	return bs, nil
}

func (e *anthropicEncoder) takeUsage(ev streamEvent) {
	if ev.InputSet {
		e.inTok = ev.InputTokens
	}
	if ev.OutputSet {
		e.outTok = ev.OutputTokens
	}
}

func (e *anthropicEncoder) Handle(ev streamEvent) error {
	switch ev.Kind {
	case streamUsage:
		e.takeUsage(ev)
		return nil

	case streamThinkingDelta:
		if err := e.ensureStarted(); err != nil {
			return err
		}
		bs, err := e.openThinking()
		if err != nil {
			return err
		}
		return e.emit("content_block_delta", map[string]interface{}{
			"type": "content_block_delta", "index": bs.index,
			"delta": map[string]interface{}{"type": "thinking_delta", "thinking": ev.Thinking},
		})

	case streamTextDelta:
		if err := e.ensureStarted(); err != nil {
			return err
		}
		bs, err := e.openText()
		if err != nil {
			return err
		}
		return e.emit("content_block_delta", map[string]interface{}{
			"type": "content_block_delta", "index": bs.index,
			"delta": map[string]interface{}{"type": "text_delta", "text": ev.Text},
		})

	case streamToolStart:
		if err := e.ensureStarted(); err != nil {
			return err
		}
		if err := e.closeOpen("thinking", "text"); err != nil {
			return err
		}
		bs := e.alloc("tool_use")
		e.toolBlocks[ev.ToolIndex] = bs
		return e.emit("content_block_start", map[string]interface{}{
			"type": "content_block_start", "index": bs.index,
			"content_block": map[string]interface{}{
				"type": "tool_use", "id": ev.ToolCallID, "name": ev.ToolName,
				"input": map[string]interface{}{},
			},
		})

	case streamToolArgsDelta:
		if err := e.ensureStarted(); err != nil {
			return err
		}
		bs := e.toolBlocks[ev.ToolIndex]
		if bs == nil {
			return nil
		}
		return e.emit("content_block_delta", map[string]interface{}{
			"type": "content_block_delta", "index": bs.index,
			"delta": map[string]interface{}{"type": "input_json_delta", "partial_json": ev.ArgsDelta},
		})

	case streamFinish:
		e.takeUsage(ev)
		if ev.FinishReason != "" {
			e.finish = ev.FinishReason
		}
		return nil

	case streamEnd:
		return e.emitTerminal()
	}
	return nil
}

func (e *anthropicEncoder) emitTerminal() error {
	if e.stopped {
		return nil
	}
	e.stopped = true
	if err := e.ensureStarted(); err != nil {
		return err
	}
	// Anthropic clients expect at least one content block.
	if len(e.blocks) == 0 {
		if _, err := e.openText(); err != nil {
			return err
		}
	}
	if err := e.closeOpen(); err != nil {
		return err
	}
	if e.finish == "" {
		e.finish = "end_turn"
	}
	if err := e.emit("message_delta", map[string]interface{}{
		"type":  "message_delta",
		"delta": map[string]interface{}{"stop_reason": e.finish, "stop_sequence": nil},
		"usage": map[string]int{"output_tokens": e.outTok},
	}); err != nil {
		return err
	}
	return e.emit("message_stop", map[string]interface{}{"type": "message_stop"})
}

func (e *anthropicEncoder) Close() error {
	return e.emitTerminal()
}
