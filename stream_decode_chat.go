package main

import (
	"context"
	"encoding/json"
	"io"
	"strings"
)

// decodeChatCompletionsStream parses OpenAI Chat Completions SSE into IR events.
// finish_reason is emitted as streamFinish without ending the stream so a
// subsequent empty-choices usage chunk (include_usage) can still be observed;
// [DONE] (or encoder Close) is the true terminal signal.
func decodeChatCompletionsStream(ctx context.Context, r io.Reader, emit streamEmit) error {
	scanner := newSSEScanner(r)
	seenTools := map[int]bool{}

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
			return emit(streamEvent{Kind: streamEnd})
		}

		var chunk struct {
			Choices []struct {
				Delta struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
					ToolCalls        []struct {
						Index    int    `json:"index"`
						ID       string `json:"id"`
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
				if err := emit(streamEvent{
					Kind:         streamUsage,
					InputTokens:  chunk.Usage.PromptTokens,
					OutputTokens: chunk.Usage.CompletionTokens,
					InputSet:     true,
					OutputSet:    true,
				}); err != nil {
					return err
				}
			}
			continue
		}
		choice := chunk.Choices[0]

		if choice.Delta.ReasoningContent != "" {
			if err := emit(streamEvent{Kind: streamThinkingDelta, Thinking: choice.Delta.ReasoningContent}); err != nil {
				return err
			}
		}
		if choice.Delta.Content != "" {
			if err := emit(streamEvent{Kind: streamTextDelta, Text: choice.Delta.Content}); err != nil {
				return err
			}
		}
		for _, tc := range choice.Delta.ToolCalls {
			if !seenTools[tc.Index] && (tc.Function.Name != "" || tc.ID != "") {
				seenTools[tc.Index] = true
				if err := emit(streamEvent{
					Kind:       streamToolStart,
					ToolIndex:  tc.Index,
					ToolCallID: tc.ID,
					ToolName:   tc.Function.Name,
				}); err != nil {
					return err
				}
			} else if !seenTools[tc.Index] {
				// First sight of index without name/id — still open a slot so
				// subsequent args deltas have a target (matches prior Anthropic path).
				seenTools[tc.Index] = true
				if err := emit(streamEvent{Kind: streamToolStart, ToolIndex: tc.Index}); err != nil {
					return err
				}
			}
			if tc.Function.Arguments != "" {
				if err := emit(streamEvent{
					Kind:      streamToolArgsDelta,
					ToolIndex: tc.Index,
					ArgsDelta: tc.Function.Arguments,
				}); err != nil {
					return err
				}
			}
		}

		if choice.FinishReason != nil {
			ev := streamEvent{
				Kind:         streamFinish,
				FinishReason: mapFinishReason(*choice.FinishReason),
			}
			if chunk.Usage != nil {
				ev.InputTokens = chunk.Usage.PromptTokens
				ev.OutputTokens = chunk.Usage.CompletionTokens
				ev.InputSet = true
				ev.OutputSet = true
			}
			if err := emit(ev); err != nil {
				return err
			}
		}
	}
	return scanner.Err()
}
