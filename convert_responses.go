package main

import (
	"context"
	"encoding/json"
	"strings"
	"time"
)

// ============================================================
// Responses → IR 转换
// ============================================================

func responsesToIR(body []byte) (*IRRequest, error) {
	var req responsesReq
	if err := json.Unmarshal(body, &req); err != nil {
		return nil, err
	}

	ir := &IRRequest{
		Model:       req.Model,
		Stream:      req.Stream,
		MaxTokens:   req.MaxOutputTokens,
		Temperature: req.Temperature,
		TopP:        req.TopP,
	}

	// instructions → system prompt
	ir.SystemPrompt = req.Instructions

	// input → messages
	switch v := req.Input.(type) {
	case string:
		if v != "" {
			ir.Messages = append(ir.Messages, IRMessage{
				Role:    "user",
				Content: []IRContentBlock{{Type: "text", Text: v}},
			})
		}
	case []interface{}:
		for _, raw := range v {
			itemBytes, _ := json.Marshal(raw)
			var item responsesInputItem
			if err := json.Unmarshal(itemBytes, &item); err != nil {
				continue
			}
			switch item.Type {
			case "message", "":
				// Default to message when type is missing (codex doesn't always set it)
				if item.Role == "" {
					item.Role = "user"
				}
				msg := IRMessage{Role: item.Role}
				switch c := item.Content.(type) {
				case string:
					if c != "" {
						msg.Content = append(msg.Content, IRContentBlock{Type: "text", Text: c})
					}
				case []interface{}:
					for _, partRaw := range c {
						partBytes, _ := json.Marshal(partRaw)
						var part responsesContentPart
						if err := json.Unmarshal(partBytes, &part); err != nil {
							continue
						}
						switch part.Type {
						case "input_text", "output_text":
							msg.Content = append(msg.Content, IRContentBlock{Type: "text", Text: part.Text})
						case "input_image":
							msg.Content = append(msg.Content, IRContentBlock{Type: "image", ImageURL: part.ImageURL})
						}
					}
				}
				if len(msg.Content) > 0 {
					ir.Messages = append(ir.Messages, msg)
				}
			case "function_call":
				// Codex sends function_call items from previous response in the input.
				// Convert to assistant message with tool_use content.
				var input map[string]interface{}
				if item.Arguments != "" {
					json.Unmarshal([]byte(item.Arguments), &input)
				}
				ir.Messages = append(ir.Messages, IRMessage{
					Role: "assistant",
					Content: []IRContentBlock{{
						Type:      "tool_use",
						ToolUseID: item.CallID,
						ToolName:  item.Name,
						ToolInput: input,
					}},
				})
			case "function_call_output":
				ir.Messages = append(ir.Messages, IRMessage{
					Role:       "tool",
					ToolCallID: item.CallID,
					Content:    []IRContentBlock{{Type: "text", Text: item.Output}},
				})
			}
		}
	}

	// tools
	for _, t := range req.Tools {
		if t.Type == "function" {
			ir.Tools = append(ir.Tools, IRTool{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  t.Parameters,
			})
		}
	}

	// reasoning
	if req.Reasoning != nil {
		ir.Thinking = &IRThinking{Enabled: true, Effort: req.Reasoning.Effort, Summary: req.Reasoning.Summary}
	}

	// tool_choice
	if req.ToolChoice != nil {
		tc := &IRToolChoice{}
		switch v := req.ToolChoice.(type) {
		case string:
			tc.Type = v
		case map[string]interface{}:
			if fn, ok := v["function"].(map[string]interface{}); ok {
				tc.Type = "specific"
				tc.Name, _ = fn["name"].(string)
			}
		}
		ir.ToolChoice = tc
	}

	// text.format → extensions
	if req.Text != nil && req.Text.Format != nil {
		ir.Extensions = map[string]interface{}{
			"response_format": req.Text.Format,
		}
	}

	return ir, nil
}

// ============================================================
// IR → Responses 响应转换
// ============================================================

// irToResponsesRequest converts IR request to OpenAI Responses API request format.
func irToResponsesRequest(ctx context.Context, ir *IRRequest) map[string]interface{} {
	req := map[string]interface{}{
		"model":  ir.Model,
		"stream": ir.Stream,
	}

	// instructions
	if ir.SystemPrompt != "" {
		req["instructions"] = ir.SystemPrompt
	}

	// input: build InputItem array
	var input []interface{}
	for _, m := range ir.Messages {
		if m.Role == "tool" {
			// tool result → function_call_output
			input = append(input, map[string]interface{}{
				"type":    "function_call_output",
				"call_id": m.ToolCallID,
				"output":  extractText(m.Content),
			})
			continue
		}
		// Assistant message: emit items in original content order. Text
		// accumulates into a message item flushed before any tool_use, so
		// [text, tool_use] stays [message, function_call] instead of being
		// reversed into [function_call, message].
		if m.Role == "assistant" {
			var pendingText strings.Builder
			flushText := func() {
				if pendingText.Len() == 0 {
					return
				}
				input = append(input, map[string]interface{}{
					"type": "message",
					"role": "assistant",
					"content": []interface{}{
						map[string]interface{}{"type": "output_text", "text": pendingText.String()},
					},
				})
				pendingText.Reset()
			}
			hasContent := false
			for _, b := range m.Content {
				switch b.Type {
				case "text":
					pendingText.WriteString(b.Text)
					hasContent = true
				case "tool_use":
					flushText()
					input = append(input, map[string]interface{}{
						"type":      "function_call",
						"id":        b.ToolUseID,
						"call_id":   b.ToolUseID,
						"name":      b.ToolName,
						"arguments": mustJSON(b.ToolInput),
					})
					hasContent = true
				}
			}
			flushText()
			if hasContent {
				continue
			}
		}
		// regular message
		item := map[string]interface{}{
			"type": "message",
			"role": m.Role,
		}
		var parts []interface{}
		for _, b := range m.Content {
			switch b.Type {
			case "text":
				parts = append(parts, map[string]interface{}{"type": "input_text", "text": b.Text})
			case "image":
				parts = append(parts, map[string]interface{}{
					"type":      "input_image",
					"image_url": b.ImageURL,
				})
			}
		}
		if len(parts) > 0 {
			item["content"] = parts
		}
		input = append(input, item)
	}
	req["input"] = input

	// max_output_tokens
	if ir.MaxTokens > 0 {
		req["max_output_tokens"] = ir.MaxTokens
	}
	if ir.Temperature != nil {
		req["temperature"] = *ir.Temperature
	}
	if ir.TopP != nil {
		req["top_p"] = *ir.TopP
	}

	// tools
	if len(ir.Tools) > 0 {
		var tools []interface{}
		for _, t := range ir.Tools {
			tools = append(tools, map[string]interface{}{
				"type":        "function",
				"name":        t.Name,
				"description": t.Description,
				"parameters":  t.Parameters,
			})
		}
		req["tools"] = tools
	}

	// tool_choice
	if ir.ToolChoice != nil {
		switch ir.ToolChoice.Type {
		case "auto":
			req["tool_choice"] = "auto"
		case "none":
			req["tool_choice"] = "none"
		case "required", "any":
			req["tool_choice"] = "required"
		case "specific":
			if ir.ToolChoice.Name != "" {
				req["tool_choice"] = map[string]interface{}{
					"type":     "function",
					"function": map[string]interface{}{"name": ir.ToolChoice.Name},
				}
			}
		}
		if ir.ToolChoice.DisableParallelToolUse {
			req["parallel_tool_calls"] = false
		}
	}

	// reasoning effort + summary
	if ir.Thinking != nil && ir.Thinking.Effort != "" {
		clamped := clampEffortForResponses(ir.Thinking.Effort)
		reasoning := map[string]interface{}{"effort": clamped}
		if ir.Thinking.Summary != "" {
			reasoning["summary"] = ir.Thinking.Summary
		}
		req["reasoning"] = reasoning
		if clamped != ir.Thinking.Effort {
			rlog(requestContextFrom(ctx), "effort %s → reasoning.effort=%s (clamped)", ir.Thinking.Effort, clamped)
		} else {
			rlog(requestContextFrom(ctx), "effort %s → reasoning.effort", ir.Thinking.Effort)
		}
	}

	return req
}

func irToResponses(ir *IRResponse) map[string]interface{} {
	// Map IR stop reason to Responses API status. max_tokens means the
	// upstream truncated the response, which the Responses API reports as
	// "incomplete" (not "completed").
	status := "completed"
	if ir.StopReason == "max_tokens" {
		status = "incomplete"
	}
	resp := map[string]interface{}{
		"id":         ir.ID,
		"object":     "response",
		"created_at": time.Now().Unix(),
		"model":      ir.Model,
		"status":     status,
	}

	var output []interface{}
	var messageContent []interface{}

	for _, b := range ir.Content {
		switch b.Type {
		case "thinking":
			// Flush any pending message content first
			if len(messageContent) > 0 {
				output = append(output, map[string]interface{}{
					"type":    "message",
					"id":      newMessageID(),
					"role":    "assistant",
					"content": messageContent,
					"status":  "completed",
				})
				messageContent = nil
			}
			reasoningContent := []interface{}{}
			reasoningSummary := []interface{}{}
			if b.Thinking != "" {
				reasoningContent = []interface{}{map[string]interface{}{
					"type": "reasoning_text", "text": b.Thinking,
				}}
				reasoningSummary = []interface{}{map[string]interface{}{
					"type": "summary_text", "text": b.Thinking,
				}}
			}
			output = append(output, map[string]interface{}{
				"type":    "reasoning",
				"id":      newReasoningID(),
				"content": reasoningContent,
				"summary": reasoningSummary,
			})
		case "text":
			messageContent = append(messageContent, map[string]interface{}{
				"type":        "output_text",
				"text":        b.Text,
				"annotations": []interface{}{},
			})
		case "tool_use":
			// Flush any pending message content first
			if len(messageContent) > 0 {
				output = append(output, map[string]interface{}{
					"type":    "message",
					"id":      newMessageID(),
					"role":    "assistant",
					"content": messageContent,
					"status":  "completed",
				})
				messageContent = nil
			}
			output = append(output, map[string]interface{}{
				"type":      "function_call",
				"id":        newFunctionCallID(),
				"call_id":   b.ToolUseID,
				"name":      b.ToolName,
				"arguments": mustJSON(b.ToolInput),
			})
		case "redacted_thinking":
			// No faithful representation in the Responses API: reasoning
			// content/summary are plain text, so encrypted redacted thinking
			// cannot be carried over. Dropping is intentional; the
			// Anthropic→Anthropic path preserves these blocks.
		}
	}

	// Flush remaining message content
	if len(messageContent) > 0 {
		output = append(output, map[string]interface{}{
			"type":    "message",
			"id":      newMessageID(),
			"role":    "assistant",
			"content": messageContent,
			"status":  "completed",
		})
	}

	resp["output"] = output

	if ir.Usage.InputTokens > 0 || ir.Usage.OutputTokens > 0 {
		resp["usage"] = map[string]interface{}{
			"input_tokens":  ir.Usage.InputTokens,
			"output_tokens": ir.Usage.OutputTokens,
			"total_tokens":  ir.Usage.InputTokens + ir.Usage.OutputTokens,
		}
	}
	return resp
}

// ============================================================
// Responses 响应 → IR 转换
// ============================================================

func responsesToIRResponse(body []byte, model string) *IRResponse {
	var resp responsesResp
	if err := json.Unmarshal(body, &resp); err != nil {
		return &IRResponse{
			ID:         newResponseID(),
			Model:      model,
			Role:       "assistant",
			Content:    []IRContentBlock{{Type: "text", Text: "[upstream response parse error]"}},
			StopReason: "end_turn",
		}
	}

	ir := &IRResponse{
		ID:         resp.ID,
		Model:      model,
		Role:       "assistant",
		StopReason: "end_turn",
	}

	if resp.Error != nil {
		ir.Content = []IRContentBlock{{Type: "text", Text: resp.Error.Message}}
		return ir
	}

	for _, item := range resp.Output {
		switch item.Type {
		case "message":
			for _, c := range item.Content {
				switch c.Type {
				case "output_text":
					ir.Content = append(ir.Content, IRContentBlock{Type: "text", Text: c.Text})
				}
			}
		case "reasoning":
			for _, c := range item.Content {
				if c.Type == "reasoning_text" {
					ir.Content = append(ir.Content, IRContentBlock{Type: "thinking", Thinking: c.Text})
				}
			}
		case "function_call":
			var input map[string]interface{}
			json.Unmarshal([]byte(item.Arguments), &input)
			ir.Content = append(ir.Content, IRContentBlock{
				Type:      "tool_use",
				ToolUseID: item.CallID,
				ToolName:  item.Name,
				ToolInput: input,
			})
		}
	}

	// Map upstream status to stop_reason
	switch resp.Status {
	case "incomplete":
		ir.StopReason = "max_tokens"
	case "failed":
		ir.StopReason = "end_turn"
	}

	// If output contains function_call items, set stop reason to tool_use
	for _, b := range ir.Content {
		if b.Type == "tool_use" {
			ir.StopReason = "tool_use"
			break
		}
	}

	if resp.Usage != nil {
		ir.Usage = IRUsage{
			InputTokens:  resp.Usage.InputTokens,
			OutputTokens: resp.Usage.OutputTokens,
		}
	}
	return ir
}
