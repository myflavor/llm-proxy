package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
)

// ============================================================
// Responses SSE → Anthropic SSE 流式转换
// ============================================================

func translateResponsesToAnthropicStream(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string) error {
	msgID := newMessageID()
	var started, isReasoning, hasToolUse bool
	var inputTokens, outputTokens int
	var blockIndex int
	var hasTextBlock, hasThinkingBlock, hasToolBlock bool

	emit := func(event string, data interface{}) error {
		return emitSSE(w, flusher, event, data)
	}

	emitMessageStart := func() error {
		return emit("message_start", map[string]interface{}{
			"type": "message_start",
			"message": map[string]interface{}{
				"id": msgID, "type": "message", "role": "assistant", "content": []interface{}{},
				"model": model, "stop_reason": nil, "stop_sequence": nil,
				"usage": map[string]interface{}{"input_tokens": inputTokens, "output_tokens": 0},
			},
		})
	}

	closeCurrentBlock := func() error {
		if hasTextBlock || hasThinkingBlock || hasToolBlock {
			if err := emit("content_block_stop", map[string]interface{}{
				"type": "content_block_stop", "index": blockIndex,
			}); err != nil {
				return err
			}
			blockIndex++
			hasTextBlock = false
			hasThinkingBlock = false
			hasToolBlock = false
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
		case "response.created", "response.in_progress":
			if started {
				continue
			}
			started = true
			if err := emitMessageStart(); err != nil {
				return err
			}

		case "response.output_item.added":
			item, _ := event["item"].(map[string]interface{})
			itemType, _ := item["type"].(string)
			switch itemType {
			case "reasoning":
				isReasoning = true
				if err := closeCurrentBlock(); err != nil {
					return err
				}
				hasThinkingBlock = true
				if err := emit("content_block_start", map[string]interface{}{
					"type": "content_block_start", "index": blockIndex,
					"content_block": map[string]interface{}{"type": "thinking", "thinking": ""},
				}); err != nil {
					return err
				}
			case "message":
				isReasoning = false
			case "function_call":
				hasToolUse = true
				if err := closeCurrentBlock(); err != nil {
					return err
				}
				hasToolBlock = true
				if err := emit("content_block_start", map[string]interface{}{
					"type": "content_block_start", "index": blockIndex,
					"content_block": map[string]interface{}{
						"type": "tool_use", "id": item["call_id"], "name": item["name"], "input": map[string]interface{}{},
					},
				}); err != nil {
					return err
				}
			}

		case "response.content_part.added":
			if !started {
				started = true
				if err := emitMessageStart(); err != nil {
					return err
				}
			}
			if err := closeCurrentBlock(); err != nil {
				return err
			}
			hasTextBlock = true
			if err := emit("content_block_start", map[string]interface{}{
				"type": "content_block_start", "index": blockIndex,
				"content_block": map[string]interface{}{"type": "text", "text": ""},
			}); err != nil {
				return err
			}

		case "response.output_text.delta":
			delta, _ := event["delta"].(string)
			if delta != "" {
				if isReasoning {
					if err := emit("content_block_delta", map[string]interface{}{
						"type": "content_block_delta", "index": blockIndex,
						"delta": map[string]interface{}{"type": "thinking_delta", "thinking": delta},
					}); err != nil {
						return err
					}
				} else {
					if err := emit("content_block_delta", map[string]interface{}{
						"type": "content_block_delta", "index": blockIndex,
						"delta": map[string]interface{}{"type": "text_delta", "text": delta},
					}); err != nil {
						return err
					}
				}
			}

		case "response.function_call_arguments.delta":
			delta, _ := event["delta"].(string)
			if delta != "" {
				if err := emit("content_block_delta", map[string]interface{}{
					"type": "content_block_delta", "index": blockIndex,
					"delta": map[string]interface{}{"type": "input_json_delta", "partial_json": delta},
				}); err != nil {
					return err
				}
			}

		case "response.content_part.done":
			if err := closeCurrentBlock(); err != nil {
				return err
			}

		case "response.output_item.done":
			item, _ := event["item"].(map[string]interface{})
			itemType, _ := item["type"].(string)
			switch itemType {
			case "reasoning":
				if hasThinkingBlock {
					if err := closeCurrentBlock(); err != nil {
						return err
					}
				}
				isReasoning = false
			case "function_call":
				// Don't close block here; let response.completed handle it
				// to avoid resetting hasToolBlock before the final close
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
			if !started {
				started = true
				if err := emitMessageStart(); err != nil {
					return err
				}
			}
			// Close any remaining open block
			if err := closeCurrentBlock(); err != nil {
				return err
			}
			stopReason := "end_turn"
			if hasToolUse {
				stopReason = "tool_use"
			}
			// Check upstream status for incomplete responses
			if respStatus, ok := respData["status"].(string); ok && respStatus == "incomplete" {
				stopReason = "max_tokens"
			}
			if err := emit("message_delta", map[string]interface{}{
				"type":  "message_delta",
				"delta": map[string]interface{}{"stop_reason": stopReason, "stop_sequence": nil},
				"usage": map[string]interface{}{"output_tokens": outputTokens},
			}); err != nil {
				return err
			}
			return emit("message_stop", map[string]interface{}{"type": "message_stop"})
		}
	}
	// Fallback: upstream closed without response.completed — emit
	// message_delta + message_stop so the Anthropic client doesn't hang.
	if !started {
		if err := emitMessageStart(); err != nil {
			return err
		}
	}
	if err := closeCurrentBlock(); err != nil {
		return err
	}
	stopReason := "end_turn"
	if hasToolUse {
		stopReason = "tool_use"
	}
	if err := emit("message_delta", map[string]interface{}{
		"type":  "message_delta",
		"delta": map[string]interface{}{"stop_reason": stopReason, "stop_sequence": nil},
		"usage": map[string]interface{}{"output_tokens": outputTokens},
	}); err != nil {
		return err
	}
	if err := emit("message_stop", map[string]interface{}{"type": "message_stop"}); err != nil {
		return err
	}
	return scanner.Err()
}
