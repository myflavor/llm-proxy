package main

import (
	"context"
	"encoding/json"
	"strings"
)

// ============================================================
// Anthropic Messages 请求 → IR 转换
// ============================================================

func anthropicToIRRequest(req anthropicMsgReq) *IRRequest {
	ir := &IRRequest{
		Model:         req.Model,
		MaxTokens:     req.MaxTokens, // 0 = unset; the Anthropic-specific floor is applied outbound in irToAnthropicRequest
		Temperature:   req.Temperature,
		TopP:          req.TopP,
		TopK:          req.TopK,
		StopSequences: req.StopSequences,
		Stream:        req.Stream,
	}

	// system → system prompt
	ir.SystemPrompt = extractText(req.System)

	// thinking
	if req.Thinking != nil && req.Thinking.Type == "enabled" {
		ir.Thinking = &IRThinking{Enabled: true, BudgetTokens: req.Thinking.BudgetTokens, Display: req.Thinking.Display}
		if req.Thinking.BudgetTokens > 0 && ir.Thinking.Effort == "" {
			ir.Thinking.Effort = budgetToEffort(req.Thinking.BudgetTokens)
		}
	} else if req.Thinking != nil && req.Thinking.Type == "adaptive" {
		ir.Thinking = &IRThinking{Enabled: true, Display: req.Thinking.Display}
	}
	if req.OutputConfig != nil && req.OutputConfig.Effort != "" {
		if ir.Thinking == nil {
			ir.Thinking = &IRThinking{Enabled: true}
		}
		ir.Thinking.Effort = req.OutputConfig.Effort
	}

	// metadata
	if req.Metadata != nil && req.Metadata.UserID != "" {
		ir.Metadata = &IRMetadata{UserID: req.Metadata.UserID}
	}

	// messages
	for _, m := range req.Messages {
		msg := IRMessage{Role: m.Role}
		if blocks, ok := m.Content.([]interface{}); ok {
			// Separate tool_results from other content.
			// Anthropic: tool_result is a block inside user message.
			// IR/OpenAI: tool result must be a separate role:"tool" message.
			var toolResults []IRMessage
			for _, block := range blocks {
				b, ok := block.(map[string]interface{})
				if !ok {
					continue
				}
				switch b["type"] {
				case "text":
					if txt, _ := b["text"].(string); txt != "" {
						msg.Content = append(msg.Content, IRContentBlock{Type: "text", Text: txt})
					}
				case "thinking":
					if txt, _ := b["thinking"].(string); txt != "" {
						sig, _ := b["signature"].(string)
						msg.Content = append(msg.Content, IRContentBlock{Type: "thinking", Thinking: txt, Signature: sig})
					}
				case "redacted_thinking":
					if data, _ := b["data"].(string); data != "" {
						msg.Content = append(msg.Content, IRContentBlock{Type: "redacted_thinking", Data: data})
					}
				case "tool_use":
					input, _ := b["input"].(map[string]interface{})
					id, _ := b["id"].(string)
					name, _ := b["name"].(string)
					msg.Content = append(msg.Content, IRContentBlock{
						Type:      "tool_use",
						ToolUseID: id,
						ToolName:  name,
						ToolInput: input,
					})
				case "tool_result":
					toolCallID, _ := b["tool_use_id"].(string)
					isErr, _ := b["is_error"].(bool)
					resultContent := ""
					if c, ok := b["content"].(string); ok {
						resultContent = c
					} else if blocks2, ok := b["content"].([]interface{}); ok {
						resultContent = extractText(blocks2)
					}
					toolResults = append(toolResults, IRMessage{
						Role:       "tool",
						ToolCallID: toolCallID,
						Content:    []IRContentBlock{{Type: "text", Text: resultContent, IsError: isErr}},
					})
				case "image":
					if url := extractImageURL(b); url != "" {
						msg.Content = append(msg.Content, IRContentBlock{Type: "image", ImageURL: url})
					}
				}
			}
			// Append tool result messages first — they must immediately follow
			// the preceding assistant tool_use. OpenAI/DeepSeek reject a tool_calls
			// assistant message if any other role (incl. a user text message) is
			// inserted between it and the matching role:tool responses.
			ir.Messages = append(ir.Messages, toolResults...)
			// Then append the user message's non-tool content (e.g. text), if any.
			if len(msg.Content) > 0 {
				ir.Messages = append(ir.Messages, msg)
			}
		} else if contentStr, ok := m.Content.(string); ok {
			msg.Content = []IRContentBlock{{Type: "text", Text: contentStr}}
			if len(msg.Content) > 0 {
				ir.Messages = append(ir.Messages, msg)
			}
		}
	}

	// tools
	for _, t := range req.Tools {
		ir.Tools = append(ir.Tools, IRTool{
			Name:        t.Name,
			Description: t.Description,
			Parameters:  t.InputSchema,
		})
	}

	// tool_choice
	if req.ToolChoice != nil {
		tc := &IRToolChoice{}
		if m, ok := req.ToolChoice.(map[string]interface{}); ok {
			switch m["type"] {
			case "auto":
				tc.Type = "auto"
			case "any":
				tc.Type = "required"
			case "none":
				tc.Type = "none"
			case "tool":
				tc.Type = "specific"
				tc.Name, _ = m["name"].(string)
			}
			if v, ok := m["disable_parallel_tool_use"].(bool); ok {
				tc.DisableParallelToolUse = v
			}
		}
		ir.ToolChoice = tc
	}

	return ir
}

// ============================================================
// IR → Anthropic Messages 请求转换
// ============================================================

func irToAnthropicRequest(ctx context.Context, ir *IRRequest) *anthropicMsgReq {
	maxTokens := ir.MaxTokens
	if maxTokens == 0 {
		maxTokens = 4096 // Anthropic requires max_tokens > 0 for actual generation
	}
	req := &anthropicMsgReq{
		Model:         ir.Model,
		MaxTokens:     maxTokens,
		Temperature:   ir.Temperature,
		TopP:          ir.TopP,
		TopK:          ir.TopK,
		StopSequences: ir.StopSequences,
		Stream:        ir.Stream,
	}

	if ir.SystemPrompt != "" {
		req.System = ir.SystemPrompt
	}

	for _, m := range ir.Messages {
		if m.Role == "assistant" {
			msg := anthropicMsg{Role: "assistant"}
			var blocks []interface{}
			for _, b := range m.Content {
				switch b.Type {
				case "text":
					blocks = append(blocks, map[string]interface{}{"type": "text", "text": b.Text})
				case "thinking":
					block := map[string]interface{}{"type": "thinking", "thinking": b.Thinking}
					if b.Signature != "" {
						block["signature"] = b.Signature
					}
					blocks = append(blocks, block)
				case "redacted_thinking":
					blocks = append(blocks, map[string]interface{}{"type": "redacted_thinking", "data": b.Data})
				case "tool_use":
					blocks = append(blocks, map[string]interface{}{
						"type": "tool_use", "id": b.ToolUseID, "name": b.ToolName,
						"input": toolInputOrEmpty(b.ToolInput),
					})
				}
			}
			if len(blocks) > 0 {
				msg.Content = blocks
				req.Messages = append(req.Messages, msg)
			}
		} else if m.Role == "tool" {
			resultContent := extractText(m.Content)
			toolResult := map[string]interface{}{
				"type":        "tool_result",
				"tool_use_id": m.ToolCallID,
				"content":     resultContent,
			}
			// Preserve is_error flag if present
			for _, b := range m.Content {
				if b.IsError {
					toolResult["is_error"] = true
					break
				}
			}
			req.Messages = append(req.Messages, anthropicMsg{
				Role:    "user",
				Content: []interface{}{toolResult},
			})
		} else {
			// user message — check for image blocks
			msg := anthropicMsg{Role: "user"}
			var blocks []interface{}
			for _, b := range m.Content {
				switch b.Type {
				case "text":
					blocks = append(blocks, map[string]interface{}{"type": "text", "text": b.Text})
				case "image":
					if strings.HasPrefix(b.ImageURL, "data:") {
						// data URL → base64 source
						parts := strings.SplitN(b.ImageURL, ",", 2)
						if len(parts) == 2 {
							headerParts := strings.SplitN(parts[0], ":", 2)
							mediaType := ""
							if len(headerParts) == 2 {
								mediaType = strings.TrimSuffix(headerParts[1], ";base64")
							}
							blocks = append(blocks, map[string]interface{}{
								"type": "image",
								"source": map[string]interface{}{
									"type":       "base64",
									"media_type": mediaType,
									"data":       parts[1],
								},
							})
						}
					} else {
						blocks = append(blocks, map[string]interface{}{
							"type": "image",
							"source": map[string]interface{}{
								"type": "url",
								"url":  b.ImageURL,
							},
						})
					}
				}
			}
			if len(blocks) > 0 {
				if len(blocks) == 1 {
					if b, ok := blocks[0].(map[string]interface{}); ok && b["type"] == "text" {
						msg.Content = b["text"]
					} else {
						msg.Content = blocks
					}
				} else {
					msg.Content = blocks
				}
				req.Messages = append(req.Messages, msg)
			}
		}
	}

	// tools
	for _, t := range ir.Tools {
		req.Tools = append(req.Tools, anthropicTool{
			Name:        t.Name,
			Description: t.Description,
			InputSchema: t.Parameters,
		})
	}

	// tool_choice
	if ir.ToolChoice != nil {
		tc := map[string]interface{}{}
		switch ir.ToolChoice.Type {
		case "auto":
			tc["type"] = "auto"
		case "required", "any":
			tc["type"] = "any"
		case "none":
			tc["type"] = "none"
		case "specific":
			if ir.ToolChoice.Name != "" {
				tc["type"] = "tool"
				tc["name"] = ir.ToolChoice.Name
			}
		}
		if ir.ToolChoice.DisableParallelToolUse {
			tc["disable_parallel_tool_use"] = true
		}
		if len(tc) > 0 {
			req.ToolChoice = tc
		}
	}

	// thinking
	if ir.Thinking != nil && ir.Thinking.Enabled {
		display := ir.Thinking.Display
		if display == "" {
			display = "summarized"
		}
		if ir.Thinking.Effort != "" {
			// 新格式：adaptive thinking + output_config.effort
			clamped := clampEffortForAnthropic(ir.Thinking.Effort)
			req.Thinking = &anthropicThinking{Type: "adaptive", Display: display}
			req.OutputConfig = &anthropicOutputCfg{Effort: clamped}
			if clamped != ir.Thinking.Effort {
				rlog(requestContextFrom(ctx), "effort %s → output_config.effort=%s (clamped)", ir.Thinking.Effort, clamped)
			} else {
				rlog(requestContextFrom(ctx), "effort %s → output_config.effort", ir.Thinking.Effort)
			}
		} else if ir.Thinking.BudgetTokens > 0 {
			// 旧格式：enabled + budget_tokens
			req.Thinking = &anthropicThinking{Type: "enabled", BudgetTokens: ir.Thinking.BudgetTokens, Display: display}
		} else {
			req.Thinking = &anthropicThinking{Type: "adaptive"}
		}
	}

	// metadata
	if ir.Metadata != nil && ir.Metadata.UserID != "" {
		req.Metadata = &anthropicMetadata{UserID: ir.Metadata.UserID}
	}

	return req
}

// ============================================================
// Anthropic Messages 响应 → IR 转换
// ============================================================

func anthropicToIR(body []byte, model string) *IRResponse {
	var anth struct {
		ID      string `json:"id"`
		Role    string `json:"role"`
		Content []struct {
			Type      string      `json:"type"`
			Text      string      `json:"text,omitempty"`
			Thinking  string      `json:"thinking,omitempty"`
			Signature string      `json:"signature,omitempty"`
			Data      string      `json:"data,omitempty"`
			ID        string      `json:"id,omitempty"`
			Name      string      `json:"name,omitempty"`
			Input     interface{} `json:"input,omitempty"`
		} `json:"content"`
		StopReason string `json:"stop_reason"`
		Usage      *struct {
			InputTokens  int `json:"input_tokens"`
			OutputTokens int `json:"output_tokens"`
		} `json:"usage"`
	}

	if err := json.Unmarshal(body, &anth); err != nil {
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
		ID:         newResponseID(),
		Model:      model,
		Role:       "assistant",
		StopReason: "end_turn",
	}

	if anth.Role != "" {
		ir.Role = anth.Role
	}
	if anth.StopReason != "" {
		ir.StopReason = anth.StopReason
	}

	for _, c := range anth.Content {
		switch c.Type {
		case "text":
			ir.Content = append(ir.Content, IRContentBlock{Type: "text", Text: c.Text})
		case "thinking":
			ir.Content = append(ir.Content, IRContentBlock{Type: "thinking", Thinking: c.Thinking, Signature: c.Signature})
		case "redacted_thinking":
			ir.Content = append(ir.Content, IRContentBlock{Type: "redacted_thinking", Data: c.Data})
		case "tool_use":
			input, _ := c.Input.(map[string]interface{})
			ir.Content = append(ir.Content, IRContentBlock{
				Type:      "tool_use",
				ToolUseID: c.ID,
				ToolName:  c.Name,
				ToolInput: input,
			})
		}
	}

	if anth.Usage != nil {
		ir.Usage = IRUsage{
			InputTokens:  anth.Usage.InputTokens,
			OutputTokens: anth.Usage.OutputTokens,
		}
	}
	return ir
}

// ============================================================
// IR → Anthropic Messages 响应转换
// ============================================================

func irToAnthropicResponse(ir *IRResponse) map[string]interface{} {
	var contentBlocks []interface{}
	for _, b := range ir.Content {
		switch b.Type {
		case "text":
			contentBlocks = append(contentBlocks, map[string]interface{}{"type": "text", "text": b.Text})
		case "thinking":
			block := map[string]interface{}{"type": "thinking", "thinking": b.Thinking}
			if b.Signature != "" {
				block["signature"] = b.Signature
			}
			contentBlocks = append(contentBlocks, block)
		case "redacted_thinking":
			contentBlocks = append(contentBlocks, map[string]interface{}{"type": "redacted_thinking", "data": b.Data})
		case "tool_use":
			contentBlocks = append(contentBlocks, map[string]interface{}{
				"type": "tool_use", "id": b.ToolUseID, "name": b.ToolName,
				"input": toolInputOrEmpty(b.ToolInput),
			})
		}
	}
	if len(contentBlocks) == 0 {
		contentBlocks = []interface{}{map[string]interface{}{"type": "text", "text": ""}}
	}

	stopReason := ir.StopReason
	if stopReason == "" {
		stopReason = "end_turn"
	}
	// Map non-Anthropic stop reasons to valid ones
	switch stopReason {
	case "refusal":
		stopReason = "end_turn"
	case "incomplete":
		stopReason = "max_tokens"
	}

	// Anthropic 用 msg_ 前缀
	id := ir.ID
	if !strings.HasPrefix(id, "msg_") {
		id = newMessageID()
	}

	resp := map[string]interface{}{
		"id":            id,
		"type":          "message",
		"role":          ir.Role,
		"content":       contentBlocks,
		"model":         ir.Model,
		"stop_reason":   stopReason,
		"stop_sequence": nil,
	}
	if ir.Usage.InputTokens > 0 || ir.Usage.OutputTokens > 0 {
		resp["usage"] = map[string]interface{}{
			"input_tokens":  ir.Usage.InputTokens,
			"output_tokens": ir.Usage.OutputTokens,
		}
	}
	return resp
}
