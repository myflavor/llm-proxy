package main

import (
	"context"
	"encoding/json"
	"strings"
	"time"
)

// ============================================================
// IR → Chat Completions 请求转换
// ============================================================

func irToChatCompletions(ctx context.Context, ir *IRRequest) map[string]interface{} {
	oa := map[string]interface{}{
		"model":  ir.Model,
		"stream": ir.Stream,
	}
	if ir.Stream {
		oa["stream_options"] = map[string]interface{}{"include_usage": true}
	}
	if ir.MaxTokens > 0 {
		// Send only max_completion_tokens (the current OpenAI standard;
		// max_tokens is deprecated). Setting both is rejected by some
		// upstreams (e.g. Volcengine Ark).
		oa["max_completion_tokens"] = ir.MaxTokens
	}
	if ir.Temperature != nil {
		oa["temperature"] = *ir.Temperature
	}
	if ir.TopP != nil {
		oa["top_p"] = *ir.TopP
	}
	if len(ir.StopSequences) > 0 {
		oa["stop"] = ir.StopSequences
	}
	if ir.Metadata != nil && ir.Metadata.UserID != "" {
		oa["user"] = ir.Metadata.UserID
	}
	// structured output
	if ir.Extensions != nil {
		if rf, ok := ir.Extensions["response_format"]; ok {
			oa["response_format"] = rf
		}
	}

	// messages
	var messages []interface{}
	if ir.SystemPrompt != "" {
		messages = append(messages, map[string]interface{}{"role": "system", "content": ir.SystemPrompt})
	}
	for _, m := range ir.Messages {
		if m.Role == "assistant" {
			msg := map[string]interface{}{"role": "assistant"}
			var textParts []string
			var reasoningParts []string
			var toolCalls []interface{}
			for _, b := range m.Content {
				switch b.Type {
				case "text":
					textParts = append(textParts, b.Text)
				case "thinking":
					reasoningParts = append(reasoningParts, b.Thinking)
				case "tool_use":
					toolCalls = append(toolCalls, map[string]interface{}{
						"id":   b.ToolUseID,
						"type": "function",
						"function": map[string]interface{}{
							"name":      b.ToolName,
							"arguments": mustJSON(b.ToolInput),
						},
					})
				}
			}
			msg["content"] = nil
			if len(textParts) > 0 {
				msg["content"] = strings.Join(textParts, "")
			}
			if len(reasoningParts) > 0 {
				msg["reasoning_content"] = strings.Join(reasoningParts, "")
			}
			if len(toolCalls) > 0 {
				msg["tool_calls"] = toolCalls
			}
			messages = append(messages, msg)
		} else if m.Role == "tool" {
			messages = append(messages, map[string]interface{}{
				"role":         "tool",
				"tool_call_id": m.ToolCallID,
				"content":      extractText(m.Content),
			})
		} else {
			// user message — check for image blocks
			var contentParts []interface{}
			for _, b := range m.Content {
				switch b.Type {
				case "text":
					contentParts = append(contentParts, map[string]interface{}{"type": "text", "text": b.Text})
				case "image":
					contentParts = append(contentParts, map[string]interface{}{
						"type":      "image_url",
						"image_url": map[string]interface{}{"url": b.ImageURL},
					})
				}
			}
			if len(contentParts) == 0 {
				continue
			}
			if len(contentParts) == 1 {
				if p, ok := contentParts[0].(map[string]interface{}); ok && p["type"] == "text" {
					messages = append(messages, map[string]interface{}{"role": "user", "content": p["text"]})
				} else {
					messages = append(messages, map[string]interface{}{"role": "user", "content": contentParts})
				}
			} else {
				messages = append(messages, map[string]interface{}{"role": "user", "content": contentParts})
			}
		}
	}
	oa["messages"] = messages

	// tools
	if len(ir.Tools) > 0 {
		var tools []interface{}
		for _, t := range ir.Tools {
			tools = append(tools, map[string]interface{}{
				"type": "function",
				"function": map[string]interface{}{
					"name":        t.Name,
					"description": t.Description,
					"parameters":  t.Parameters,
				},
			})
		}
		oa["tools"] = tools
	}

	// tool_choice
	if ir.ToolChoice != nil {
		switch ir.ToolChoice.Type {
		case "auto":
			oa["tool_choice"] = "auto"
		case "required", "any":
			oa["tool_choice"] = "required"
		case "none":
			oa["tool_choice"] = "none"
		case "specific":
			if ir.ToolChoice.Name != "" {
				oa["tool_choice"] = map[string]interface{}{
					"type":     "function",
					"function": map[string]interface{}{"name": ir.ToolChoice.Name},
				}
			}
		}
		if ir.ToolChoice.DisableParallelToolUse {
			oa["parallel_tool_calls"] = false
		}
	}

	// reasoning_effort (OpenAI standard)
	if ir.Thinking != nil && ir.Thinking.Effort != "" && ir.Thinking.Effort != "none" {
		clamped := clampEffortForChatCompletions(ir.Thinking.Effort)
		oa["reasoning_effort"] = clamped
		if clamped != ir.Thinking.Effort {
			rlog(requestContextFrom(ctx), "effort %s → reasoning_effort=%s (clamped)", ir.Thinking.Effort, clamped)
		} else {
			rlog(requestContextFrom(ctx), "effort %s → reasoning_effort", ir.Thinking.Effort)
		}
	}

	return oa
}

// ============================================================
// Chat Completions 请求 → IR 转换
// ============================================================

func chatCompletionsToIRRequest(body []byte) (*IRRequest, error) {
	var oa struct {
		Model               string                   `json:"model"`
		Messages            []map[string]interface{} `json:"messages"`
		MaxTokens           int                      `json:"max_tokens"`
		MaxCompletionTokens int                      `json:"max_completion_tokens"`
		Temperature         *float64                 `json:"temperature,omitempty"`
		TopP                *float64                 `json:"top_p,omitempty"`
		Stop                []string                 `json:"stop,omitempty"`
		Stream              bool                     `json:"stream,omitempty"`
		Tools               []struct {
			Type     string `json:"type"`
			Function struct {
				Name        string      `json:"name"`
				Description string      `json:"description,omitempty"`
				Parameters  interface{} `json:"parameters"`
			} `json:"function"`
		} `json:"tools,omitempty"`
		ToolChoice      interface{} `json:"tool_choice,omitempty"`
		ResponseFormat  interface{} `json:"response_format,omitempty"`
		ReasoningEffort string      `json:"reasoning_effort,omitempty"`
	}
	if err := json.Unmarshal(body, &oa); err != nil {
		return nil, err
	}

	maxTokens := oa.MaxTokens
	if maxTokens == 0 {
		maxTokens = oa.MaxCompletionTokens // max_completion_tokens is the newer field
	}
	ir := &IRRequest{
		Model:         oa.Model,
		MaxTokens:     maxTokens,
		Temperature:   oa.Temperature,
		TopP:          oa.TopP,
		StopSequences: oa.Stop,
		Stream:        oa.Stream,
	}

	if oa.ResponseFormat != nil {
		ir.Extensions = map[string]interface{}{"response_format": oa.ResponseFormat}
	}

	for _, m := range oa.Messages {
		role, _ := m["role"].(string)
		if role == "system" || role == "developer" {
			text := extractText(m["content"])
			if ir.SystemPrompt != "" && text != "" {
				ir.SystemPrompt += "\n" + text
			} else if text != "" {
				ir.SystemPrompt = text
			}
			continue
		}
		if role == "tool" {
			toolCallID, _ := m["tool_call_id"].(string)
			content, _ := m["content"].(string)
			ir.Messages = append(ir.Messages, IRMessage{
				Role:       "tool",
				ToolCallID: toolCallID,
				Content:    []IRContentBlock{{Type: "text", Text: content}},
			})
			continue
		}
		msg := IRMessage{Role: role}
		if contentStr, ok := m["content"].(string); ok {
			msg.Content = []IRContentBlock{{Type: "text", Text: contentStr}}
		} else if contentArr, ok := m["content"].([]interface{}); ok {
			for _, part := range contentArr {
				pm, ok := part.(map[string]interface{})
				if !ok {
					continue
				}
				switch pm["type"] {
				case "text":
					if txt, _ := pm["text"].(string); txt != "" {
						msg.Content = append(msg.Content, IRContentBlock{Type: "text", Text: txt})
					}
				case "image_url":
					if imgURL, ok := pm["image_url"].(map[string]interface{}); ok {
						if url, _ := imgURL["url"].(string); url != "" {
							msg.Content = append(msg.Content, IRContentBlock{Type: "image", ImageURL: url})
						}
					}
				}
			}
		}
		// Assistant messages with tool_calls
		if role == "assistant" {
			// reasoning_content (can exist with or without tool_calls)
			if rc, ok := m["reasoning_content"].(string); ok && rc != "" {
				msg.Content = append(msg.Content, IRContentBlock{Type: "thinking", Thinking: rc})
			}
			if tcRaw, ok := m["tool_calls"].([]interface{}); ok {
				for _, t := range tcRaw {
					tc, ok := t.(map[string]interface{})
					if !ok {
						continue
					}
					fn, _ := tc["function"].(map[string]interface{})
					name, _ := fn["name"].(string)
					args, _ := fn["arguments"].(string)
					var input map[string]interface{}
					json.Unmarshal([]byte(args), &input)
					id, _ := tc["id"].(string)
					msg.Content = append(msg.Content, IRContentBlock{
						Type:      "tool_use",
						ToolUseID: id,
						ToolName:  name,
						ToolInput: input,
					})
				}
			}
		}
		if len(msg.Content) > 0 {
			ir.Messages = append(ir.Messages, msg)
		}
	}

	for _, t := range oa.Tools {
		ir.Tools = append(ir.Tools, IRTool{
			Name:        t.Function.Name,
			Description: t.Function.Description,
			Parameters:  t.Function.Parameters,
		})
	}

	if oa.ToolChoice != nil {
		tc := &IRToolChoice{}
		switch v := oa.ToolChoice.(type) {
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

	if oa.ReasoningEffort != "" {
		ir.Thinking = &IRThinking{Enabled: true, Effort: oa.ReasoningEffort}
	}

	return ir, nil
}

// ============================================================
// IR → Chat Completions 响应转换
// ============================================================

func irToChatCompletionsResponse(ir *IRResponse) map[string]interface{} {
	msg := map[string]interface{}{"role": "assistant"}
	var content string
	var reasoningParts []string
	var toolCalls []interface{}

	for _, b := range ir.Content {
		switch b.Type {
		case "text":
			content += b.Text
		case "thinking":
			reasoningParts = append(reasoningParts, b.Thinking)
		case "tool_use":
			toolCalls = append(toolCalls, map[string]interface{}{
				"id":   b.ToolUseID,
				"type": "function",
				"function": map[string]interface{}{
					"name":      b.ToolName,
					"arguments": mustJSON(b.ToolInput),
				},
			})
		case "redacted_thinking":
			// No equivalent in OpenAI Chat Completions: the reasoning_content
			// field is plain text, so encrypted redacted thinking cannot be
			// represented. Dropping is intentional; the Anthropic→Anthropic
			// path preserves these blocks via irToAnthropicResponse.
		}
	}
	if content != "" {
		msg["content"] = content
	} else if len(toolCalls) > 0 {
		msg["content"] = nil // spec requires null for tool-call-only responses
	}
	if len(reasoningParts) > 0 {
		msg["reasoning_content"] = strings.Join(reasoningParts, "")
	}
	if len(toolCalls) > 0 {
		msg["tool_calls"] = toolCalls
	}

	resp := map[string]interface{}{
		"id": newChatCompletionID(), "object": "chat.completion", "created": time.Now().Unix(),
		"model": ir.Model,
		"choices": []interface{}{map[string]interface{}{
			"index": 0, "message": msg, "finish_reason": mapFinishReasonReverse(ir.StopReason),
		}},
	}
	if ir.Usage.InputTokens > 0 || ir.Usage.OutputTokens > 0 {
		resp["usage"] = map[string]interface{}{
			"prompt_tokens":     ir.Usage.InputTokens,
			"completion_tokens": ir.Usage.OutputTokens,
			"total_tokens":      ir.Usage.InputTokens + ir.Usage.OutputTokens,
		}
	}
	return resp
}

// ============================================================
// Chat Completions 响应 → IR 转换
// ============================================================

func chatCompletionsToIR(body []byte, model string) *IRResponse {
	var oa struct {
		ID      string `json:"id"`
		Choices []struct {
			Message struct {
				Role             string `json:"role"`
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
				ToolCalls        []struct {
					ID       string `json:"id"`
					Type     string `json:"type"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
			FinishReason *string `json:"finish_reason"`
		} `json:"choices"`
		Usage *struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}

	if err := json.Unmarshal(body, &oa); err != nil {
		var errResp struct {
			Error struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		msg := "[upstream response parse error]"
		if json.Unmarshal(body, &errResp) == nil && errResp.Error.Message != "" {
			msg = errResp.Error.Message
		}
		return &IRResponse{
			ID:         newResponseID(),
			Model:      model,
			Role:       "assistant",
			Content:    []IRContentBlock{{Type: "text", Text: msg}},
			StopReason: "end_turn",
		}
	}

	ir := &IRResponse{
		ID:    newResponseID(),
		Model: model,
		Role:  "assistant",
	}

	if len(oa.Choices) > 0 {
		msg := oa.Choices[0].Message
		if msg.Role != "" {
			ir.Role = msg.Role
		}
		if msg.ReasoningContent != "" {
			ir.Content = append(ir.Content, IRContentBlock{Type: "thinking", Thinking: msg.ReasoningContent})
		}
		if msg.Content != "" {
			ir.Content = append(ir.Content, IRContentBlock{Type: "text", Text: msg.Content})
		}
		for _, tc := range msg.ToolCalls {
			var input map[string]interface{}
			json.Unmarshal([]byte(tc.Function.Arguments), &input)
			ir.Content = append(ir.Content, IRContentBlock{
				Type:      "tool_use",
				ToolUseID: tc.ID,
				ToolName:  tc.Function.Name,
				ToolInput: input,
			})
		}
		if oa.Choices[0].FinishReason != nil {
			ir.StopReason = mapFinishReason(*oa.Choices[0].FinishReason)
		} else {
			ir.StopReason = "end_turn"
		}
	}

	if oa.Usage != nil {
		ir.Usage = IRUsage{
			InputTokens:  oa.Usage.PromptTokens,
			OutputTokens: oa.Usage.CompletionTokens,
		}
	}
	return ir
}
