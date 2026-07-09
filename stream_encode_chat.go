package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

// chatEncoder writes OpenAI Chat Completions SSE from IR stream events.
type chatEncoder struct {
	w       io.Writer
	flusher http.Flusher
	model   string
	chunkID string
	started bool
	ended   bool
	inTok   int
	outTok  int
	hasTool bool
	finish  string // OpenAI finish_reason
}

func newChatEncoder(w io.Writer, flusher http.Flusher, model string) *chatEncoder {
	return &chatEncoder{
		w:       w,
		flusher: flusher,
		model:   model,
		chunkID: newChatCompletionID(),
		finish:  "stop",
	}
}

func (e *chatEncoder) ensureStarted() {
	if e.started {
		return
	}
	e.started = true
	emitOpenAIChunk(e.w, e.flusher, e.chunkID, e.model, map[string]interface{}{
		"role": "assistant", "content": "",
	}, nil)
}

func (e *chatEncoder) takeUsage(ev streamEvent) {
	if ev.InputSet {
		e.inTok = ev.InputTokens
	}
	if ev.OutputSet {
		e.outTok = ev.OutputTokens
	}
}

func (e *chatEncoder) Handle(ev streamEvent) error {
	switch ev.Kind {
	case streamUsage:
		e.takeUsage(ev)
		return nil

	case streamThinkingDelta:
		e.ensureStarted()
		emitOpenAIChunk(e.w, e.flusher, e.chunkID, e.model, map[string]interface{}{
			"reasoning_content": ev.Thinking,
		}, nil)
		return nil

	case streamTextDelta:
		e.ensureStarted()
		emitOpenAIChunk(e.w, e.flusher, e.chunkID, e.model, map[string]interface{}{
			"content": ev.Text,
		}, nil)
		return nil

	case streamToolStart:
		e.ensureStarted()
		e.hasTool = true
		emitOpenAIChunk(e.w, e.flusher, e.chunkID, e.model, map[string]interface{}{
			"tool_calls": []interface{}{map[string]interface{}{
				"index": ev.ToolIndex, "type": "function", "id": ev.ToolCallID,
				"function": map[string]interface{}{"name": ev.ToolName, "arguments": ""},
			}},
		}, nil)
		return nil

	case streamToolArgsDelta:
		e.ensureStarted()
		emitOpenAIChunk(e.w, e.flusher, e.chunkID, e.model, map[string]interface{}{
			"tool_calls": []interface{}{map[string]interface{}{
				"index": ev.ToolIndex, "type": "function",
				"function": map[string]interface{}{"arguments": ev.ArgsDelta},
			}},
		}, nil)
		return nil

	case streamFinish:
		e.takeUsage(ev)
		e.finish = mapFinishReasonReverse(ev.FinishReason)
		if e.hasTool && e.finish == "stop" {
			e.finish = "tool_calls"
		}
		// Defer final chunk until streamEnd / Close so trailing usage can arrive.
		return nil

	case streamEnd:
		return e.emitTerminal()
	}
	return nil
}

func (e *chatEncoder) emitTerminal() error {
	if e.ended {
		return nil
	}
	e.ended = true
	e.ensureStarted()
	if e.hasTool && (e.finish == "" || e.finish == "stop") {
		e.finish = "tool_calls"
	}
	if e.finish == "" {
		e.finish = "stop"
	}
	chunk := map[string]interface{}{
		"id": e.chunkID, "object": "chat.completion.chunk", "created": time.Now().Unix(),
		"model": e.model, "choices": []interface{}{map[string]interface{}{
			"index": 0, "delta": map[string]interface{}{}, "finish_reason": e.finish,
		}},
	}
	if e.inTok > 0 || e.outTok > 0 {
		chunk["usage"] = map[string]interface{}{
			"prompt_tokens":     e.inTok,
			"completion_tokens": e.outTok,
			"total_tokens":      e.inTok + e.outTok,
		}
	}
	b, _ := json.Marshal(chunk)
	if _, err := fmt.Fprintf(e.w, "data: %s\n\n", b); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(e.w, "data: [DONE]\n\n"); err != nil {
		return err
	}
	e.flusher.Flush()
	return nil
}

func (e *chatEncoder) Close() error {
	return e.emitTerminal()
}
