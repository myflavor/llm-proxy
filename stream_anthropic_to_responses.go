package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"time"
)

// ============================================================
// 流式转换：Anthropic SSE → Responses SSE
// ============================================================

func translateAnthropicToResponsesStream(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string) error {
	respID := newResponseID()
	msgID := newMessageID()
	reasoningID := newReasoningID()
	var started, hasReasoning, hasMessage, hasContentPart, hasFunctionCall bool
	var inputTokens, outputTokens int
	var outputIdx int
	var reasoningContent strings.Builder
	var textContent strings.Builder
	var functionCallID, functionCallName, functionCallArgs, functionCallOriginalID string
	var anthStopReason string
	// finalOutput accumulates each item as it is flushed (same ID/content as
	// its output_item.done event) so response.completed carries the complete,
	// consistent output array instead of rebuilt-from-reset-builders items.
	var finalOutput []interface{}

	emit := func(event string, data interface{}) error {
		return emitSSE(w, flusher, event, data)
	}

	ensureStarted := func() error {
		if started {
			return nil
		}
		started = true
		return emit("response.created", map[string]interface{}{
			"type": "response.created",
			"response": map[string]interface{}{
				"id": respID, "object": "response", "created_at": time.Now().Unix(),
				"model": model, "output": []interface{}{}, "status": "in_progress",
			},
		})
	}

	flushFunctionCall := func() error {
		if !hasFunctionCall {
			return nil
		}
		item := map[string]interface{}{
			"type": "function_call", "id": functionCallID,
			"call_id": functionCallOriginalID, "name": functionCallName, "arguments": functionCallArgs,
			"status": "completed",
		}
		if err := emit("response.output_item.done", map[string]interface{}{
			"type": "response.output_item.done", "output_index": outputIdx,
			"item": item,
		}); err != nil {
			return err
		}
		finalOutput = append(finalOutput, item)
		outputIdx++
		hasFunctionCall = false
		functionCallArgs = ""
		return nil
	}

	flushReasoning := func() error {
		if !hasReasoning {
			return nil
		}
		item := map[string]interface{}{
			"type": "reasoning", "id": reasoningID,
			"content": []interface{}{map[string]interface{}{"type": "reasoning_text", "text": reasoningContent.String()}},
			"summary": []interface{}{map[string]interface{}{"type": "summary_text", "text": reasoningContent.String()}},
			"status":  "completed",
		}
		if err := emit("response.output_item.done", map[string]interface{}{
			"type": "response.output_item.done", "output_index": outputIdx,
			"item": item,
		}); err != nil {
			return err
		}
		finalOutput = append(finalOutput, item)
		outputIdx++
		hasReasoning = false
		reasoningID = newReasoningID()
		reasoningContent.Reset()
		return nil
	}

	flushMessage := func() error {
		if hasContentPart {
			if err := emit("response.content_part.done", map[string]interface{}{
				"type": "response.content_part.done", "output_index": outputIdx, "content_index": 0,
				"part": map[string]interface{}{"type": "output_text", "text": "", "annotations": []interface{}{}},
			}); err != nil {
				return err
			}
			hasContentPart = false
		}
		if hasMessage {
			item := map[string]interface{}{
				"type": "message", "id": msgID, "role": "assistant",
				"content": []interface{}{map[string]interface{}{"type": "output_text", "text": textContent.String(), "annotations": []interface{}{}}},
				"status":  "completed",
			}
			if err := emit("response.output_item.done", map[string]interface{}{
				"type": "response.output_item.done", "output_index": outputIdx,
				"item": item,
			}); err != nil {
				return err
			}
			finalOutput = append(finalOutput, item)
			outputIdx++
			hasMessage = false
			msgID = newMessageID()
			textContent.Reset()
		}
		return nil
	}

	scanner := newSSEScanner(upstream)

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
		dataStr := strings.TrimPrefix(line, "data: ")
		if dataStr == "" {
			continue
		}

		var event map[string]interface{}
		if err := json.Unmarshal([]byte(dataStr), &event); err != nil {
			continue
		}

		etype, _ := event["type"].(string)

		switch etype {
		case "message_start":
			if err := ensureStarted(); err != nil {
				return err
			}
			if msg, ok := event["message"].(map[string]interface{}); ok {
				if usage, ok := msg["usage"].(map[string]interface{}); ok {
					if v, ok := usage["input_tokens"].(float64); ok {
						inputTokens = int(v)
					}
				}
			}

		case "content_block_start":
			if err := ensureStarted(); err != nil {
				return err
			}
			cb, _ := event["content_block"].(map[string]interface{})
			cbType, _ := cb["type"].(string)

			switch cbType {
			case "thinking":
				hasReasoning = true
				if err := emit("response.output_item.added", map[string]interface{}{
					"type": "response.output_item.added", "output_index": outputIdx,
					"item": map[string]interface{}{
						"type": "reasoning", "id": reasoningID,
						"content": []interface{}{}, "summary": []interface{}{},
						"status": "in_progress",
					},
				}); err != nil {
					return err
				}
			case "text":
				if err := flushReasoning(); err != nil {
					return err
				}
				hasMessage = true
				if err := emit("response.output_item.added", map[string]interface{}{
					"type": "response.output_item.added", "output_index": outputIdx,
					"item": map[string]interface{}{
						"type": "message", "id": msgID, "role": "assistant",
						"content": []interface{}{}, "status": "in_progress",
					},
				}); err != nil {
					return err
				}
				hasContentPart = true
				if err := emit("response.content_part.added", map[string]interface{}{
					"type": "response.content_part.added", "output_index": outputIdx, "content_index": 0,
					"part": map[string]interface{}{"type": "output_text", "text": "", "annotations": []interface{}{}},
				}); err != nil {
					return err
				}
			case "tool_use":
				if err := flushFunctionCall(); err != nil {
					return err
				}
				if err := flushMessage(); err != nil {
					return err
				}
				if err := flushReasoning(); err != nil {
					return err
				}
				toolID, _ := cb["id"].(string)
				toolName, _ := cb["name"].(string)
				functionCallID = newFunctionCallID()
				functionCallName = toolName
				functionCallArgs = ""
				functionCallOriginalID = toolID
				hasFunctionCall = true
				if err := emit("response.output_item.added", map[string]interface{}{
					"type": "response.output_item.added", "output_index": outputIdx,
					"item": map[string]interface{}{
						"type": "function_call", "id": functionCallID,
						"call_id": toolID, "name": toolName, "arguments": "",
					},
				}); err != nil {
					return err
				}
			}

		case "content_block_delta":
			if err := ensureStarted(); err != nil {
				return err
			}
			delta, _ := event["delta"].(map[string]interface{})
			deltaType, _ := delta["type"].(string)

			switch deltaType {
			case "thinking_delta":
				thinking, _ := delta["thinking"].(string)
				if thinking != "" && hasReasoning {
					reasoningContent.WriteString(thinking)
					// Reasoning text streams as response.reasoning_text.delta
					// (NOT response.output_text.delta, which is reserved for
					// message output_text content parts).
					if err := emit("response.reasoning_text.delta", map[string]interface{}{
						"type": "response.reasoning_text.delta", "output_index": outputIdx, "content_index": 0,
						"delta": thinking,
					}); err != nil {
						return err
					}
				}
			case "text_delta":
				text, _ := delta["text"].(string)
				if text != "" {
					textContent.WriteString(text)
				}
				if text != "" && hasMessage {
					if err := emit("response.output_text.delta", map[string]interface{}{
						"type": "response.output_text.delta", "output_index": outputIdx, "content_index": 0,
						"delta": text,
					}); err != nil {
						return err
					}
				}
			case "input_json_delta":
				partialJSON, _ := delta["partial_json"].(string)
				if partialJSON != "" {
					functionCallArgs += partialJSON
					if err := emit("response.function_call_arguments.delta", map[string]interface{}{
						"type": "response.function_call_arguments.delta", "output_index": outputIdx,
						"delta": partialJSON,
					}); err != nil {
						return err
					}
				}
			}

		case "content_block_stop":
			cbType, _ := event["content_block_type"].(string)
			_ = cbType // type info not always present; rely on state flags

			if hasContentPart {
				if err := flushMessage(); err != nil {
					return err
				}
			} else if hasReasoning {
				if err := flushReasoning(); err != nil {
					return err
				}
			} else if hasFunctionCall {
				if err := flushFunctionCall(); err != nil {
					return err
				}
			}

		case "message_delta":
			if err := ensureStarted(); err != nil {
				return err
			}
			if usage, ok := event["usage"].(map[string]interface{}); ok {
				if v, ok := usage["output_tokens"].(float64); ok {
					outputTokens = int(v)
				}
			}
			if delta, ok := event["delta"].(map[string]interface{}); ok {
				if sr, ok := delta["stop_reason"].(string); ok {
					anthStopReason = sr
				}
			}

		case "message_stop":
			if err := ensureStarted(); err != nil {
				return err
			}
			// Flush any remaining items
			if err := flushMessage(); err != nil {
				return err
			}
			if err := flushReasoning(); err != nil {
				return err
			}
			if err := flushFunctionCall(); err != nil {
				return err
			}
			status := "completed"
			if anthStopReason == "max_tokens" {
				status = "incomplete"
			}
			return emit("response.completed", map[string]interface{}{
				"type": "response.completed",
				"response": map[string]interface{}{
					"id": respID, "object": "response", "created_at": time.Now().Unix(),
					"model": model, "status": status,
					"output": finalOutput,
					"usage": map[string]interface{}{
						"input_tokens": inputTokens, "output_tokens": outputTokens,
						"total_tokens": inputTokens + outputTokens,
					},
				},
			})
		}
	}
	// Fallback: upstream closed without message_stop — flush any open
	// items and emit response.completed so the client doesn't hang.
	if err := ensureStarted(); err != nil {
		return err
	}
	if err := flushMessage(); err != nil {
		return err
	}
	if err := flushReasoning(); err != nil {
		return err
	}
	if err := flushFunctionCall(); err != nil {
		return err
	}
	if err := emit("response.completed", map[string]interface{}{
		"type": "response.completed",
		"response": map[string]interface{}{
			"id": respID, "object": "response", "created_at": time.Now().Unix(),
			"model": model, "status": "completed",
			"output": finalOutput,
			"usage": map[string]interface{}{
				"input_tokens": inputTokens, "output_tokens": outputTokens,
				"total_tokens": inputTokens + outputTokens,
			},
		},
	}); err != nil {
		return err
	}
	return scanner.Err()
}
