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
// 流式转换：Chat Completions SSE → Responses SSE
// ============================================================

func translateChatCompletionsToResponsesStream(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string) error {
	respID := newResponseID()
	msgID := newMessageID()
	reasoningID := newReasoningID()
	var started, hasReasoning, hasMessage, hasContentPart, completed bool
	var outputIdx int
	var inputTokens, outputTokens int
	var reasoningContent strings.Builder
	var textContent strings.Builder
	var pendingToolID, pendingToolName, pendingToolCallID, pendingToolArgs string // deferred close for function_call items
	// finalOutput accumulates each item as it is flushed (with the same ID and
	// content emitted in its output_item.done event) so response.completed
	// carries the complete, consistent output array — not rebuilt from
	// already-reset builders with fresh IDs.
	var finalOutput []interface{}
	// status is captured from finish_reason and emitted at [DONE]/loop-end so
	// the trailing usage-only chunk (include_usage) is read first.
	status := "completed"

	emit := func(event string, data interface{}) error {
		return emitSSE(w, flusher, event, data)
	}

	scanner := newSSEScanner(upstream)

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

	flushReasoning := func() error {
		if !hasReasoning {
			return nil
		}
		reasoningText := reasoningContent.String()
		item := map[string]interface{}{
			"type": "reasoning", "id": reasoningID,
			"content": []interface{}{map[string]interface{}{"type": "reasoning_text", "text": reasoningText}},
			"summary": []interface{}{map[string]interface{}{"type": "summary_text", "text": reasoningText}},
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

	closePendingTool := func() error {
		if pendingToolID != "" {
			item := map[string]interface{}{
				"type": "function_call", "id": pendingToolID,
				"call_id": pendingToolCallID, "name": pendingToolName, "arguments": pendingToolArgs,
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
			pendingToolID = ""
			pendingToolName = ""
			pendingToolCallID = ""
			pendingToolArgs = ""
		}
		return nil
	}

	closeAll := func() error {
		if err := closePendingTool(); err != nil {
			return err
		}
		if err := flushMessage(); err != nil {
			return err
		}
		return flushReasoning()
	}

	emitCompleted := func() error {
		if completed {
			return nil
		}
		if err := ensureStarted(); err != nil {
			return err
		}
		if err := closeAll(); err != nil {
			return err
		}
		if err := emit("response.completed", map[string]interface{}{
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
		}); err != nil {
			return err
		}
		completed = true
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
		if data == "[DONE]" {
			return emitCompleted()
		}

		var chunk struct {
			Choices []struct {
				Delta struct {
					Role             string `json:"role"`
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
					ToolCalls        []struct {
						Index    int    `json:"index"`
						ID       string `json:"id"`
						Type     string `json:"type"`
						Function struct {
							Name      string `json:"name"`
							Arguments string `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"delta"`
				FinishReason *string `json:"finish_reason"`
			} `json:"choices"`
			Usage *struct {
				PromptTokens     int `json:"prompt_tokens"`
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			continue
		}
		if len(chunk.Choices) == 0 {
			if chunk.Usage != nil {
				inputTokens = chunk.Usage.PromptTokens
				outputTokens = chunk.Usage.CompletionTokens
			}
			continue
		}
		choice := chunk.Choices[0]

		// Reasoning content → reasoning output item
		if choice.Delta.ReasoningContent != "" {
			if err := ensureStarted(); err != nil {
				return err
			}
			if !hasReasoning {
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
			}
			reasoningContent.WriteString(choice.Delta.ReasoningContent)
		}

		// Text content → output_text delta
		if choice.Delta.Content != "" {
			if err := flushReasoning(); err != nil {
				return err
			}
			if !hasMessage {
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
			}
			if !hasContentPart {
				hasContentPart = true
				if err := emit("response.content_part.added", map[string]interface{}{
					"type": "response.content_part.added", "output_index": outputIdx, "content_index": 0,
					"part": map[string]interface{}{"type": "output_text", "text": "", "annotations": []interface{}{}},
				}); err != nil {
					return err
				}
			}
			textContent.WriteString(choice.Delta.Content)
			if err := emit("response.output_text.delta", map[string]interface{}{
				"type": "response.output_text.delta", "output_index": outputIdx, "content_index": 0,
				"delta": choice.Delta.Content,
			}); err != nil {
				return err
			}
		}

		// Tool calls → function_call items
		for _, tc := range choice.Delta.ToolCalls {
			if tc.Function.Name != "" {
				// Close any previous pending tool call
				if err := closePendingTool(); err != nil {
					return err
				}
				// Close current message/reasoning
				if err := flushMessage(); err != nil {
					return err
				}
				if err := flushReasoning(); err != nil {
					return err
				}
				pendingToolID = newFunctionCallID()
				pendingToolName = tc.Function.Name
				pendingToolCallID = tc.ID
				pendingToolArgs = ""
				if err := emit("response.output_item.added", map[string]interface{}{
					"type": "response.output_item.added", "output_index": outputIdx,
					"item": map[string]interface{}{
						"type": "function_call", "id": pendingToolID,
						"call_id": tc.ID, "name": pendingToolName, "arguments": "",
					},
				}); err != nil {
					return err
				}
			}
			if tc.Function.Arguments != "" {
				pendingToolArgs += tc.Function.Arguments
				if err := emit("response.function_call_arguments.delta", map[string]interface{}{
					"type": "response.function_call_arguments.delta", "output_index": outputIdx,
					"delta": tc.Function.Arguments,
				}); err != nil {
					return err
				}
			}
		}

		if choice.FinishReason != nil {
			if *choice.FinishReason == "length" {
				status = "incomplete"
			}
			if chunk.Usage != nil {
				inputTokens = chunk.Usage.PromptTokens
				outputTokens = chunk.Usage.CompletionTokens
			}
			// Defer response.completed until [DONE] (or loop exit). OpenAI
			// sends usage in a separate final chunk AFTER finish_reason when
			// include_usage is set; emitting here would report 0 tokens.
		}
	}
	// Fallback: upstream closed without [DONE] — emit response.completed
	// so the Responses client doesn't hang.
	if err := emitCompleted(); err != nil {
		return err
	}
	return scanner.Err()
}
