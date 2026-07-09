package main

import (
	"bytes"
	"context"
	"io"
	"strings"
	"testing"
)

// nopFlusher is a no-op http.Flusher for unit tests.
type nopFlusher struct{}

func (nopFlusher) Flush() {}

func TestPipeChatToAnthropicTextAndUsage(t *testing.T) {
	upstream := strings.Join([]string{
		`data: {"choices":[{"delta":{"role":"assistant","content":"Hi"}}]}`,
		``,
		`data: {"choices":[{"delta":{},"finish_reason":"stop"}]}`,
		``,
		`data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1}}`,
		``,
		`data: [DONE]`,
		``,
	}, "\n")

	var out bytes.Buffer
	err := translateStream(context.Background(), strings.NewReader(upstream), &out, nopFlusher{}, "m", 0)
	if err != nil {
		t.Fatal(err)
	}
	s := out.String()
	if !strings.Contains(s, "message_start") {
		t.Fatalf("missing message_start: %s", s)
	}
	if !strings.Contains(s, "text_delta") || !strings.Contains(s, "Hi") {
		t.Fatalf("missing text: %s", s)
	}
	if !strings.Contains(s, `"output_tokens":1`) {
		t.Fatalf("usage not deferred until after include_usage chunk: %s", s)
	}
	if !strings.Contains(s, "message_stop") {
		t.Fatalf("missing message_stop: %s", s)
	}
}

func TestPipeAnthropicToChatTerminal(t *testing.T) {
	upstream := strings.Join([]string{
		`data: {"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":0}}}`,
		``,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		``,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Yo"}}`,
		``,
		`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}`,
		``,
		`data: {"type":"message_stop"}`,
		``,
	}, "\n")

	var out bytes.Buffer
	err := translateAnthropicToOpenAIStream(context.Background(), strings.NewReader(upstream), &out, nopFlusher{}, "m")
	if err != nil {
		t.Fatal(err)
	}
	s := out.String()
	if !strings.Contains(s, `"content":"Yo"`) {
		t.Fatalf("missing content: %s", s)
	}
	if !strings.Contains(s, `"finish_reason":"stop"`) {
		t.Fatalf("missing finish: %s", s)
	}
	if !strings.Contains(s, `"completion_tokens":2`) {
		t.Fatalf("missing usage: %s", s)
	}
	if !strings.Contains(s, "[DONE]") {
		t.Fatalf("missing DONE: %s", s)
	}
}

func TestPipeChatToResponsesDefersCompletedForUsage(t *testing.T) {
	upstream := strings.Join([]string{
		`data: {"choices":[{"delta":{"content":"A"}}]}`,
		``,
		`data: {"choices":[{"delta":{},"finish_reason":"stop"}]}`,
		``,
		`data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1}}`,
		``,
		`data: [DONE]`,
		``,
	}, "\n")

	var out bytes.Buffer
	err := translateChatCompletionsToResponsesStream(context.Background(), strings.NewReader(upstream), &out, nopFlusher{}, "m")
	if err != nil {
		t.Fatal(err)
	}
	s := out.String()
	if !strings.Contains(s, "response.completed") {
		t.Fatalf("missing completed: %s", s)
	}
	if !strings.Contains(s, `"input_tokens":5`) || !strings.Contains(s, `"output_tokens":1`) {
		t.Fatalf("usage missing on completed: %s", s)
	}
	// Single terminal event line (type appears in event: line and JSON body).
	if strings.Count(s, "event: response.completed") != 1 {
		t.Fatalf("expected one completed event, got: %s", s)
	}
}

func TestPipeChatToResponsesIncompleteStatus(t *testing.T) {
	upstream := strings.Join([]string{
		`data: {"choices":[{"delta":{"content":"x"}}]}`,
		``,
		`data: {"choices":[{"delta":{},"finish_reason":"length"}]}`,
		``,
		`data: [DONE]`,
		``,
	}, "\n")

	var out bytes.Buffer
	err := translateChatCompletionsToResponsesStream(context.Background(), strings.NewReader(upstream), &out, nopFlusher{}, "m")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), `"status":"incomplete"`) {
		t.Fatalf("expected incomplete: %s", out.String())
	}
}

func TestEncoderCloseWithoutEndStillTerminates(t *testing.T) {
	// Upstream closes without [DONE] — encoder Close must still emit terminal frames.
	upstream := `data: {"choices":[{"delta":{"content":"z"}}]}` + "\n\n"
	var out bytes.Buffer
	err := translateStream(context.Background(), strings.NewReader(upstream), &out, nopFlusher{}, "m", 1)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "message_stop") {
		t.Fatalf("Close should emit stop: %s", out.String())
	}
}

func TestDecodeChatToolStart(t *testing.T) {
	upstream := strings.Join([]string{
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"fn","arguments":""}}]}}]}`,
		``,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}`,
		``,
		`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		``,
		`data: [DONE]`,
		``,
	}, "\n")

	var events []streamEvent
	err := decodeChatCompletionsStream(context.Background(), strings.NewReader(upstream), func(ev streamEvent) error {
		events = append(events, ev)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	var sawStart, sawArgs, sawFinish, sawEnd bool
	for _, ev := range events {
		switch ev.Kind {
		case streamToolStart:
			sawStart = true
			if ev.ToolName != "fn" || ev.ToolCallID != "c1" {
				t.Fatalf("tool start: %+v", ev)
			}
		case streamToolArgsDelta:
			sawArgs = true
		case streamFinish:
			sawFinish = true
			if ev.FinishReason != "tool_use" {
				t.Fatalf("finish: %q", ev.FinishReason)
			}
		case streamEnd:
			sawEnd = true
		}
	}
	if !sawStart || !sawArgs || !sawFinish || !sawEnd {
		t.Fatalf("events incomplete: %+v", events)
	}
}

// Ensure translate wrappers are wired (compile-time / smoke).
func TestTranslatorSignatures(t *testing.T) {
	var _ StreamTranslator = translateAnthropicToOpenAIStream
	var _ StreamTranslator = translateChatCompletionsToResponsesStream
	var _ StreamTranslator = translateAnthropicToResponsesStream
	var _ StreamTranslator = translateResponsesToOpenAIStream
	var _ StreamTranslator = translateResponsesToAnthropicStream
	_ = io.Discard
}
