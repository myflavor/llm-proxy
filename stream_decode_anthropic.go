package main

import (
	"context"
	"encoding/json"
	"io"
	"strings"
)

// decodeAnthropicStream parses Anthropic Messages SSE into IR events.
func decodeAnthropicStream(ctx context.Context, r io.Reader, emit streamEmit) error {
	scanner := newSSEScanner(r)
	// Anthropic content_block index → sequential tool index for IR.
	blockToTool := map[int]int{}
	nextTool := 0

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
			if msg, ok := event["message"].(map[string]interface{}); ok {
				if usage, ok := msg["usage"].(map[string]interface{}); ok {
					if v, ok := usage["input_tokens"].(float64); ok {
						if err := emit(streamEvent{
							Kind:        streamUsage,
							InputTokens: int(v),
							InputSet:    true,
						}); err != nil {
							return err
						}
					}
				}
			}

		case "content_block_start":
			cb, _ := event["content_block"].(map[string]interface{})
			cbType, _ := cb["type"].(string)
			if cbType == "tool_use" {
				idx, _ := event["index"].(float64)
				blockIdx := int(idx)
				toolIdx := nextTool
				nextTool++
				blockToTool[blockIdx] = toolIdx
				id, _ := cb["id"].(string)
				name, _ := cb["name"].(string)
				if err := emit(streamEvent{
					Kind:       streamToolStart,
					ToolIndex:  toolIdx,
					ToolCallID: id,
					ToolName:   name,
				}); err != nil {
					return err
				}
			}

		case "content_block_delta":
			delta, _ := event["delta"].(map[string]interface{})
			deltaType, _ := delta["type"].(string)
			switch deltaType {
			case "text_delta":
				if text, _ := delta["text"].(string); text != "" {
					if err := emit(streamEvent{Kind: streamTextDelta, Text: text}); err != nil {
						return err
					}
				}
			case "thinking_delta":
				if thinking, _ := delta["thinking"].(string); thinking != "" {
					if err := emit(streamEvent{Kind: streamThinkingDelta, Thinking: thinking}); err != nil {
						return err
					}
				}
			case "input_json_delta":
				idx, _ := event["index"].(float64)
				toolIdx, ok := blockToTool[int(idx)]
				if !ok {
					continue
				}
				partial, _ := delta["partial_json"].(string)
				if partial != "" {
					if err := emit(streamEvent{
						Kind:      streamToolArgsDelta,
						ToolIndex: toolIdx,
						ArgsDelta: partial,
					}); err != nil {
						return err
					}
				}
			}

		case "message_delta":
			ev := streamEvent{Kind: streamFinish, FinishReason: "end_turn"}
			if usage, ok := event["usage"].(map[string]interface{}); ok {
				if v, ok := usage["output_tokens"].(float64); ok {
					ev.OutputTokens = int(v)
					ev.OutputSet = true
				}
			}
			if delta, ok := event["delta"].(map[string]interface{}); ok {
				if sr, ok := delta["stop_reason"].(string); ok && sr != "" {
					ev.FinishReason = sr // already IR-canonical for Anthropic
				}
			}
			if err := emit(ev); err != nil {
				return err
			}

		case "message_stop":
			return emit(streamEvent{Kind: streamEnd})
		}
	}
	return scanner.Err()
}
