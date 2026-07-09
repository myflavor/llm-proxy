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

// translateResponsesToOpenAIStream translates Responses SSE → OpenAI Chat Completions SSE.
func translateResponsesToOpenAIStream(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string) error {
	chunkID := newChatCompletionID()
	var started, isReasoning bool
	var inputTokens, outputTokens int
	var hasToolCalls bool
	toolCallIdx := map[int]int{} // Responses output_index → OpenAI tool_call index
	var nextToolIdx int

	scanner := newSSEScanner(upstream)

	ensureStarted := func() {
		if !started {
			started = true
			emitOpenAIChunk(w, flusher, chunkID, model, map[string]interface{}{"role": "assistant", "content": ""}, nil)
		}
	}

	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}

		line := scanner.Text()
		if !strings.HasPrefix(line, "event: ") {
			continue
		}
		eventType := strings.TrimPrefix(line, "event: ")

		if !scanner.Scan() {
			break
		}
		dataLine := scanner.Text()
		if !strings.HasPrefix(dataLine, "data: ") {
			continue
		}
		dataStr := strings.TrimPrefix(dataLine, "data: ")

		var event map[string]interface{}
		if err := json.Unmarshal([]byte(dataStr), &event); err != nil {
			continue
		}

		switch eventType {
		case "response.created":
			ensureStarted()

		case "response.output_item.added":
			ensureStarted()
			item, _ := event["item"].(map[string]interface{})
			itemType, _ := item["type"].(string)
			switch itemType {
			case "reasoning":
				isReasoning = true
			case "message":
				isReasoning = false
			case "function_call":
				hasToolCalls = true
				callID, _ := item["call_id"].(string)
				toolName, _ := item["name"].(string)
				outputIdx, _ := event["output_index"].(float64)
				toolIdx := nextToolIdx
				nextToolIdx++
				toolCallIdx[int(outputIdx)] = toolIdx
				emitOpenAIChunk(w, flusher, chunkID, model, map[string]interface{}{
					"tool_calls": []interface{}{map[string]interface{}{
						"index": toolIdx, "type": "function", "id": callID,
						"function": map[string]interface{}{"name": toolName, "arguments": ""},
					}},
				}, nil)
			}

		case "response.output_text.delta":
			if !started {
				continue
			}
			delta, _ := event["delta"].(string)
			if delta != "" {
				if isReasoning {
					emitOpenAIChunk(w, flusher, chunkID, model, map[string]interface{}{"reasoning_content": delta}, nil)
				} else {
					emitOpenAIChunk(w, flusher, chunkID, model, map[string]interface{}{"content": delta}, nil)
				}
			}

		case "response.function_call_arguments.delta":
			if !started {
				continue
			}
			delta, _ := event["delta"].(string)
			outputIdx, _ := event["output_index"].(float64)
			toolIdx := toolCallIdx[int(outputIdx)]
			if delta != "" {
				emitOpenAIChunk(w, flusher, chunkID, model, map[string]interface{}{
					"tool_calls": []interface{}{map[string]interface{}{
						"index": toolIdx, "type": "function",
						"function": map[string]interface{}{"arguments": delta},
					}},
				}, nil)
			}

		case "response.completed":
			respData, _ := event["response"].(map[string]interface{})
			if usage, ok := respData["usage"].(map[string]interface{}); ok {
				if v, ok := usage["input_tokens"].(float64); ok {
					inputTokens = int(v)
				}
				if v, ok := usage["output_tokens"].(float64); ok {
					outputTokens = int(v)
				}
			}
			ensureStarted()
			finishReason := "stop"
			respStatus, _ := respData["status"].(string)
			if hasToolCalls {
				finishReason = "tool_calls"
			} else if respStatus == "incomplete" {
				finishReason = "length"
			}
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
			fmt.Fprintf(w, "data: %s\n\n", b)
			fmt.Fprintf(w, "data: [DONE]\n\n")
			flusher.Flush()
			return nil
		}
	}
	// Fallback: upstream closed without response.completed — emit a
	// terminal chunk + [DONE] so the OpenAI client doesn't hang.
	ensureStarted()
	finishReason := "stop"
	if hasToolCalls {
		finishReason = "tool_calls"
	}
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
	fmt.Fprintf(w, "data: %s\n\n", b)
	fmt.Fprintf(w, "data: [DONE]\n\n")
	flusher.Flush()
	return scanner.Err()
}
