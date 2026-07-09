package main

import (
	"context"
	"encoding/json"
	"testing"
)

func TestToolInputOrEmpty(t *testing.T) {
	if got := toolInputOrEmpty(nil); got == nil || len(got) != 0 {
		t.Fatalf("nil input: got %#v", got)
	}
	in := map[string]interface{}{"a": 1}
	if got := toolInputOrEmpty(in); got["a"] != 1 {
		t.Fatalf("non-nil input: got %#v", got)
	}
}

func TestPrepareIRDropParams(t *testing.T) {
	ir := &IRRequest{
		Model:      "client",
		Thinking:   &IRThinking{Enabled: true, Effort: "high"},
		ToolChoice: &IRToolChoice{Type: "auto"},
	}
	p := &Provider{Name: "upstream-model", DropParams: true}
	prepareIR(ir, p)
	if ir.Model != "upstream-model" {
		t.Fatalf("model: %q", ir.Model)
	}
	if ir.Thinking != nil || ir.ToolChoice != nil {
		t.Fatalf("drop_params did not clear fields: thinking=%v tool=%v", ir.Thinking, ir.ToolChoice)
	}
}

func TestIRToChatCompletionsMaxCompletionTokens(t *testing.T) {
	ir := &IRRequest{Model: "m", MaxTokens: 128, Stream: true}
	out := irToChatCompletions(context.Background(), ir)
	if _, ok := out["max_tokens"]; ok {
		t.Fatal("must not set deprecated max_tokens")
	}
	if out["max_completion_tokens"] != 128 {
		t.Fatalf("max_completion_tokens: %#v", out["max_completion_tokens"])
	}
	if _, ok := out["stream_options"]; !ok {
		t.Fatal("expected stream_options when streaming")
	}
}

func TestAnthropicMaxTokensDefaultOutboundOnly(t *testing.T) {
	// Inbound zero stays zero in IR.
	ir := anthropicToIRRequest(anthropicMsgReq{Model: "m", MaxTokens: 0})
	if ir.MaxTokens != 0 {
		t.Fatalf("IR should keep 0, got %d", ir.MaxTokens)
	}
	// Outbound Anthropic applies the 4096 floor.
	req := irToAnthropicRequest(context.Background(), ir)
	if req.MaxTokens != 4096 {
		t.Fatalf("outbound floor: got %d", req.MaxTokens)
	}
}

func TestIRToResponsesStatusIncomplete(t *testing.T) {
	ir := &IRResponse{ID: "resp_1", Model: "m", StopReason: "max_tokens"}
	out := irToResponses(ir)
	if out["status"] != "incomplete" {
		t.Fatalf("status: %#v", out["status"])
	}
}

func TestChatCompletionsToolUseRoundTripArgs(t *testing.T) {
	body := []byte(`{
		"model":"m",
		"messages":[{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}]}]
	}`)
	ir, err := chatCompletionsToIRRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	if len(ir.Messages) != 1 || len(ir.Messages[0].Content) != 1 {
		t.Fatalf("messages: %+v", ir.Messages)
	}
	b := ir.Messages[0].Content[0]
	if b.Type != "tool_use" || b.ToolName != "f" || b.ToolInput["x"].(float64) != 1 {
		t.Fatalf("tool block: %+v", b)
	}
	// Anthropic outbound never sends null input
	anth := irToAnthropicRequest(context.Background(), ir)
	raw, _ := json.Marshal(anth)
	if !json.Valid(raw) {
		t.Fatal("invalid json")
	}
}
