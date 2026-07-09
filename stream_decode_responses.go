package main

import (
	"context"
	"encoding/json"
	"io"
	"strings"
)

// decodeResponsesStream parses OpenAI Responses API SSE into IR events.
func decodeResponsesStream(ctx context.Context, r io.Reader, emit streamEmit) error {
	scanner := newSSEScanner(r)
	isReasoning := false
	// Responses output_index → sequential tool index for IR.
	outToTool := map[int]int{}
	nextTool := 0
	hasTool := false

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
		case "response.output_item.added":
			item, _ := event["item"].(map[string]interface{})
			itemType, _ := item["type"].(string)
			switch itemType {
			case "reasoning":
				isReasoning = true
			case "message":
				isReasoning = false
			case "function_call":
				hasTool = true
				isReasoning = false
				outputIdx, _ := event["output_index"].(float64)
				toolIdx := nextTool
				nextTool++
				outToTool[int(outputIdx)] = toolIdx
				callID, _ := item["call_id"].(string)
				name, _ := item["name"].(string)
				if err := emit(streamEvent{
					Kind:       streamToolStart,
					ToolIndex:  toolIdx,
					ToolCallID: callID,
					ToolName:   name,
				}); err != nil {
					return err
				}
			}

		case "response.output_text.delta":
			delta, _ := event["delta"].(string)
			if delta == "" {
				continue
			}
			// Some providers stream reasoning through output_text while a
			// reasoning item is active; preserve that mapping.
			if isReasoning {
				if err := emit(streamEvent{Kind: streamThinkingDelta, Thinking: delta}); err != nil {
					return err
				}
			} else {
				if err := emit(streamEvent{Kind: streamTextDelta, Text: delta}); err != nil {
					return err
				}
			}

		case "response.reasoning_text.delta":
			delta, _ := event["delta"].(string)
			if delta != "" {
				if err := emit(streamEvent{Kind: streamThinkingDelta, Thinking: delta}); err != nil {
					return err
				}
			}

		case "response.function_call_arguments.delta":
			delta, _ := event["delta"].(string)
			if delta == "" {
				continue
			}
			outputIdx, _ := event["output_index"].(float64)
			toolIdx, ok := outToTool[int(outputIdx)]
			if !ok {
				continue
			}
			if err := emit(streamEvent{
				Kind:      streamToolArgsDelta,
				ToolIndex: toolIdx,
				ArgsDelta: delta,
			}); err != nil {
				return err
			}

		case "response.completed":
			respData, _ := event["response"].(map[string]interface{})
			if usage, ok := respData["usage"].(map[string]interface{}); ok {
				ev := streamEvent{Kind: streamUsage}
				if v, ok := usage["input_tokens"].(float64); ok {
					ev.InputTokens = int(v)
					ev.InputSet = true
				}
				if v, ok := usage["output_tokens"].(float64); ok {
					ev.OutputTokens = int(v)
					ev.OutputSet = true
				}
				if ev.InputSet || ev.OutputSet {
					if err := emit(ev); err != nil {
						return err
					}
				}
			}
			finish := "end_turn"
			if hasTool {
				finish = "tool_use"
			} else if status, _ := respData["status"].(string); status == "incomplete" {
				finish = "max_tokens"
			}
			if err := emit(streamEvent{Kind: streamFinish, FinishReason: finish}); err != nil {
				return err
			}
			return emit(streamEvent{Kind: streamEnd})
		}
	}
	return scanner.Err()
}
