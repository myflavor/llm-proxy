package main

import (
	"io"
	"net/http"
	"strings"
	"time"
)

// responsesEncoder writes OpenAI Responses API SSE from IR stream events.
type responsesEncoder struct {
	w       io.Writer
	flusher http.Flusher
	model   string

	respID      string
	msgID       string
	reasoningID string

	started   bool
	completed bool
	status    string // completed / incomplete

	inTok  int
	outTok int

	hasReasoning   bool
	hasMessage     bool
	hasContentPart bool
	outputIdx      int

	reasoningContent strings.Builder
	textContent      strings.Builder

	// Open tools keyed by IR ToolIndex.
	tools map[int]*respTool

	finalOutput []interface{}
}

type respTool struct {
	itemID   string
	callID   string
	name     string
	args     strings.Builder
	outIndex int
	open     bool
}

func newResponsesEncoder(w io.Writer, flusher http.Flusher, model string) *responsesEncoder {
	return &responsesEncoder{
		w:           w,
		flusher:     flusher,
		model:       model,
		respID:      newResponseID(),
		msgID:       newMessageID(),
		reasoningID: newReasoningID(),
		status:      "completed",
		tools:       map[int]*respTool{},
	}
}

func (e *responsesEncoder) emit(event string, data interface{}) error {
	return emitSSE(e.w, e.flusher, event, data)
}

func (e *responsesEncoder) ensureStarted() error {
	if e.started {
		return nil
	}
	e.started = true
	return e.emit("response.created", map[string]interface{}{
		"type": "response.created",
		"response": map[string]interface{}{
			"id": e.respID, "object": "response", "created_at": time.Now().Unix(),
			"model": e.model, "output": []interface{}{}, "status": "in_progress",
		},
	})
}

func (e *responsesEncoder) takeUsage(ev streamEvent) {
	if ev.InputSet {
		e.inTok = ev.InputTokens
	}
	if ev.OutputSet {
		e.outTok = ev.OutputTokens
	}
}

func (e *responsesEncoder) flushReasoning() error {
	if !e.hasReasoning {
		return nil
	}
	text := e.reasoningContent.String()
	item := map[string]interface{}{
		"type": "reasoning", "id": e.reasoningID,
		"content": []interface{}{map[string]interface{}{"type": "reasoning_text", "text": text}},
		"summary": []interface{}{map[string]interface{}{"type": "summary_text", "text": text}},
		"status":  "completed",
	}
	if err := e.emit("response.output_item.done", map[string]interface{}{
		"type": "response.output_item.done", "output_index": e.outputIdx, "item": item,
	}); err != nil {
		return err
	}
	e.finalOutput = append(e.finalOutput, item)
	e.outputIdx++
	e.hasReasoning = false
	e.reasoningID = newReasoningID()
	e.reasoningContent.Reset()
	return nil
}

func (e *responsesEncoder) flushMessage() error {
	if e.hasContentPart {
		if err := e.emit("response.content_part.done", map[string]interface{}{
			"type": "response.content_part.done", "output_index": e.outputIdx, "content_index": 0,
			"part": map[string]interface{}{"type": "output_text", "text": "", "annotations": []interface{}{}},
		}); err != nil {
			return err
		}
		e.hasContentPart = false
	}
	if !e.hasMessage {
		return nil
	}
	item := map[string]interface{}{
		"type": "message", "id": e.msgID, "role": "assistant",
		"content": []interface{}{map[string]interface{}{
			"type": "output_text", "text": e.textContent.String(), "annotations": []interface{}{},
		}},
		"status": "completed",
	}
	if err := e.emit("response.output_item.done", map[string]interface{}{
		"type": "response.output_item.done", "output_index": e.outputIdx, "item": item,
	}); err != nil {
		return err
	}
	e.finalOutput = append(e.finalOutput, item)
	e.outputIdx++
	e.hasMessage = false
	e.msgID = newMessageID()
	e.textContent.Reset()
	return nil
}

func (e *responsesEncoder) flushTool(t *respTool) error {
	if t == nil || !t.open {
		return nil
	}
	item := map[string]interface{}{
		"type": "function_call", "id": t.itemID,
		"call_id": t.callID, "name": t.name, "arguments": t.args.String(),
		"status": "completed",
	}
	if err := e.emit("response.output_item.done", map[string]interface{}{
		"type": "response.output_item.done", "output_index": t.outIndex, "item": item,
	}); err != nil {
		return err
	}
	e.finalOutput = append(e.finalOutput, item)
	e.outputIdx++
	t.open = false
	return nil
}

func (e *responsesEncoder) flushAllTools() error {
	for _, t := range e.tools {
		if err := e.flushTool(t); err != nil {
			return err
		}
	}
	return nil
}

func (e *responsesEncoder) closeAll() error {
	if err := e.flushAllTools(); err != nil {
		return err
	}
	if err := e.flushMessage(); err != nil {
		return err
	}
	return e.flushReasoning()
}

func (e *responsesEncoder) Handle(ev streamEvent) error {
	switch ev.Kind {
	case streamUsage:
		e.takeUsage(ev)
		return nil

	case streamThinkingDelta:
		if err := e.ensureStarted(); err != nil {
			return err
		}
		if !e.hasReasoning {
			e.hasReasoning = true
			if err := e.emit("response.output_item.added", map[string]interface{}{
				"type": "response.output_item.added", "output_index": e.outputIdx,
				"item": map[string]interface{}{
					"type": "reasoning", "id": e.reasoningID,
					"content": []interface{}{}, "summary": []interface{}{},
					"status": "in_progress",
				},
			}); err != nil {
				return err
			}
		}
		e.reasoningContent.WriteString(ev.Thinking)
		return e.emit("response.reasoning_text.delta", map[string]interface{}{
			"type": "response.reasoning_text.delta", "output_index": e.outputIdx, "content_index": 0,
			"delta": ev.Thinking,
		})

	case streamTextDelta:
		if err := e.ensureStarted(); err != nil {
			return err
		}
		if err := e.flushReasoning(); err != nil {
			return err
		}
		if !e.hasMessage {
			e.hasMessage = true
			if err := e.emit("response.output_item.added", map[string]interface{}{
				"type": "response.output_item.added", "output_index": e.outputIdx,
				"item": map[string]interface{}{
					"type": "message", "id": e.msgID, "role": "assistant",
					"content": []interface{}{}, "status": "in_progress",
				},
			}); err != nil {
				return err
			}
		}
		if !e.hasContentPart {
			e.hasContentPart = true
			if err := e.emit("response.content_part.added", map[string]interface{}{
				"type": "response.content_part.added", "output_index": e.outputIdx, "content_index": 0,
				"part": map[string]interface{}{"type": "output_text", "text": "", "annotations": []interface{}{}},
			}); err != nil {
				return err
			}
		}
		e.textContent.WriteString(ev.Text)
		return e.emit("response.output_text.delta", map[string]interface{}{
			"type": "response.output_text.delta", "output_index": e.outputIdx, "content_index": 0,
			"delta": ev.Text,
		})

	case streamToolStart:
		if err := e.ensureStarted(); err != nil {
			return err
		}
		if err := e.flushAllTools(); err != nil {
			return err
		}
		if err := e.flushMessage(); err != nil {
			return err
		}
		if err := e.flushReasoning(); err != nil {
			return err
		}
		t := &respTool{
			itemID:   newFunctionCallID(),
			callID:   ev.ToolCallID,
			name:     ev.ToolName,
			outIndex: e.outputIdx,
			open:     true,
		}
		e.tools[ev.ToolIndex] = t
		return e.emit("response.output_item.added", map[string]interface{}{
			"type": "response.output_item.added", "output_index": e.outputIdx,
			"item": map[string]interface{}{
				"type": "function_call", "id": t.itemID,
				"call_id": t.callID, "name": t.name, "arguments": "",
			},
		})

	case streamToolArgsDelta:
		t := e.tools[ev.ToolIndex]
		if t == nil || !t.open {
			return nil
		}
		t.args.WriteString(ev.ArgsDelta)
		return e.emit("response.function_call_arguments.delta", map[string]interface{}{
			"type": "response.function_call_arguments.delta", "output_index": t.outIndex,
			"delta": ev.ArgsDelta,
		})

	case streamFinish:
		e.takeUsage(ev)
		if ev.FinishReason == "max_tokens" {
			e.status = "incomplete"
		}
		// Defer response.completed until streamEnd / Close.
		return nil

	case streamEnd:
		return e.emitCompleted()
	}
	return nil
}

func (e *responsesEncoder) emitCompleted() error {
	if e.completed {
		return nil
	}
	if err := e.ensureStarted(); err != nil {
		return err
	}
	if err := e.closeAll(); err != nil {
		return err
	}
	if err := e.emit("response.completed", map[string]interface{}{
		"type": "response.completed",
		"response": map[string]interface{}{
			"id": e.respID, "object": "response", "created_at": time.Now().Unix(),
			"model": e.model, "status": e.status,
			"output": e.finalOutput,
			"usage": map[string]interface{}{
				"input_tokens": e.inTok, "output_tokens": e.outTok,
				"total_tokens": e.inTok + e.outTok,
			},
		},
	}); err != nil {
		return err
	}
	e.completed = true
	return nil
}

func (e *responsesEncoder) Close() error {
	return e.emitCompleted()
}
