package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// translateAnthropicToOpenAIStream translates Anthropic SSE → OpenAI SSE.
func translateAnthropicToOpenAIStream(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string) error {
	scanner := newSSEScanner(upstream)

	chunkID := newChatCompletionID()
	var started, finished bool
	var inputTokens, outputTokens int
	toolBlocks := map[int]int{} // Anthropic content_block index → OpenAI tool_call index
	var nextToolIdx int

	// emitFinalChunk emits the terminal chat.completion.chunk carrying
	// finish_reason and (when available) usage, then [DONE].
	emitFinalChunk := func(finishReason string) error {
		chunk := map[string]interface{}{
			"id": chunkID, "object": "chat.completion.chunk", "created": time.Now().Unix(),
			"model": model, "choices": []interface{}{map[string]interface{}{
				"index": 0, "delta": map[string]interface{}{}, "finish_reason": finishReason,
			}},
		}
		if inputTokens > 0 || outputTokens > 0 {
			chunk["usage"] = map[string]interface{}{
				"prompt_tokens":     inputTokens,
				"completion_tokens": outputTokens,
				"total_tokens":      inputTokens + outputTokens,
			}
		}
		b, _ := json.Marshal(chunk)
		if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
			return err
		}
		flusher.Flush()
		return nil
	}

	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}

		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "" {
			continue
		}

		var event map[string]interface{}
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			continue
		}

		etype, _ := event["type"].(string)

		switch etype {
		case "message_start":
			started = true
			if msg, ok := event["message"].(map[string]interface{}); ok {
				if usage, ok := msg["usage"].(map[string]interface{}); ok {
					if v, ok := usage["input_tokens"].(float64); ok {
						inputTokens = int(v)
					}
				}
			}
			chunk := map[string]interface{}{
				"id": chunkID, "object": "chat.completion.chunk", "created": time.Now().Unix(),
				"model": model, "choices": []interface{}{map[string]interface{}{
					"index": 0, "delta": map[string]interface{}{"role": "assistant", "content": ""},
					"finish_reason": nil,
				}},
			}
			b, _ := json.Marshal(chunk)
			fmt.Fprintf(w, "data: %s\n\n", b)
			flusher.Flush()

		case "content_block_start":
			if !started {
				continue
			}
			cb, _ := event["content_block"].(map[string]interface{})
			cbType, _ := cb["type"].(string)
			if cbType == "tool_use" {
				idx, _ := event["index"].(float64)
				blockIdx := int(idx)
				toolIdx := nextToolIdx
				nextToolIdx++
				toolBlocks[blockIdx] = toolIdx
				toolCallID, _ := cb["id"].(string)
				toolCallName, _ := cb["name"].(string)
				emitOpenAIChunk(w, flusher, chunkID, model, map[string]interface{}{
					"tool_calls": []interface{}{map[string]interface{}{
						"index": toolIdx, "type": "function", "id": toolCallID,
						"function": map[string]interface{}{"name": toolCallName, "arguments": ""},
					}},
				}, nil)
			}

		case "content_block_delta":
			if !started {
				continue
			}
			delta, _ := event["delta"].(map[string]interface{})
			deltaType, _ := delta["type"].(string)

			switch deltaType {
			case "text_delta":
				content, _ := delta["text"].(string)
				if content != "" {
					emitOpenAIChunk(w, flusher, chunkID, model, map[string]interface{}{"content": content}, nil)
				}
			case "thinking_delta":
				thinking, _ := delta["thinking"].(string)
				emitOpenAIChunk(w, flusher, chunkID, model, map[string]interface{}{"reasoning_content": thinking}, nil)
			case "input_json_delta":
				idx, _ := event["index"].(float64)
				blockIdx := int(idx)
				toolIdx := toolBlocks[blockIdx]
				partialJSON, _ := delta["partial_json"].(string)
				emitOpenAIChunk(w, flusher, chunkID, model, map[string]interface{}{
					"tool_calls": []interface{}{map[string]interface{}{
						"index": toolIdx, "type": "function",
						"function": map[string]interface{}{"arguments": partialJSON},
					}},
				}, nil)
			}

		case "message_delta":
			if !started {
				continue
			}
			if usage, ok := event["usage"].(map[string]interface{}); ok {
				if v, ok := usage["output_tokens"].(float64); ok {
					outputTokens = int(v)
				}
			}
			delta, _ := event["delta"].(map[string]interface{})
			stopReason, _ := delta["stop_reason"].(string)
			finishReason := mapFinishReasonReverse(stopReason)
			if err := emitFinalChunk(finishReason); err != nil {
				return err
			}
			finished = true

		case "message_stop":
			if !finished {
				if err := emitFinalChunk("stop"); err != nil {
					return err
				}
				finished = true
			}
			fmt.Fprintf(w, "data: [DONE]\n\n")
			flusher.Flush()
			return nil
		}
	}
	// Fallback: upstream closed without message_stop — emit a terminal
	// chunk + [DONE] so the OpenAI client doesn't hang.
	if !finished {
		if err := emitFinalChunk("stop"); err != nil {
			return err
		}
	}
	fmt.Fprintf(w, "data: [DONE]\n\n")
	flusher.Flush()
	return scanner.Err()
}
