package main

import (
	"context"
	"io"
	"net/http"
)

// streamKind is a protocol-neutral unit of streaming progress.
// Upstream SSE is decoded into these events; client SSE is encoded from them.
// Adding a protocol means writing one decoder + one encoder, not N×M translators.
type streamKind int

const (
	// streamUsage updates token counts (may arrive without other content).
	streamUsage streamKind = iota
	// streamThinkingDelta is a reasoning/thinking text fragment.
	streamThinkingDelta
	// streamTextDelta is assistant visible text.
	streamTextDelta
	// streamToolStart opens a tool/function call (id + name).
	streamToolStart
	// streamToolArgsDelta appends partial JSON arguments for an open tool call.
	streamToolArgsDelta
	// streamFinish records the IR stop reason; terminal client frames may wait
	// for a later streamUsage / streamEnd (OpenAI include_usage pattern).
	streamFinish
	// streamEnd means the upstream stream closed cleanly.
	streamEnd
)

// streamEvent is one IR stream frame.
type streamEvent struct {
	Kind streamKind

	Text     string
	Thinking string

	// Tool fields (streamToolStart / streamToolArgsDelta).
	// ToolIndex is the upstream tool index (OpenAI tool_calls[].index, or a
	// local sequential id from Anthropic/Responses decoders).
	ToolIndex  int
	ToolCallID string
	ToolName   string
	ArgsDelta  string

	// FinishReason is IR-canonical: end_turn / max_tokens / tool_use / refusal.
	FinishReason string

	// Usage (streamUsage, and optionally piggy-backed on other events).
	// InputSet / OutputSet mark which token fields are meaningful so partial
	// updates (Anthropic message_start input-only, message_delta output-only)
	// do not clobber the other counter.
	InputTokens  int
	OutputTokens int
	InputSet     bool
	OutputSet    bool
}

// streamEmit is the callback a decoder uses to push events into an encoder.
type streamEmit func(streamEvent) error

// streamDecoder reads an upstream SSE body and emits IR stream events.
type streamDecoder func(ctx context.Context, r io.Reader, emit streamEmit) error

// streamEncoder turns IR stream events into a client protocol SSE stream.
type streamEncoder interface {
	Handle(ev streamEvent) error
	// Close flushes any deferred terminal frames (finish / [DONE] / response.completed).
	Close() error
}

// pipeStream decodes upstream SSE into IR events and encodes them to the client.
// Close is always called so clients never hang when the upstream ends abruptly.
func pipeStream(ctx context.Context, upstream io.Reader, decode streamDecoder, enc streamEncoder) error {
	err := decode(ctx, upstream, enc.Handle)
	closeErr := enc.Close()
	if err != nil {
		return err
	}
	return closeErr
}

// --- Public translators (thin wrappers over decoder + encoder) ---

func translateStream(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string, inputTokens int) error {
	return pipeStream(ctx, upstream, decodeChatCompletionsStream, newAnthropicEncoder(w, flusher, model, inputTokens))
}

func translateAnthropicToOpenAIStream(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string) error {
	return pipeStream(ctx, upstream, decodeAnthropicStream, newChatEncoder(w, flusher, model))
}

func translateChatCompletionsToResponsesStream(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string) error {
	return pipeStream(ctx, upstream, decodeChatCompletionsStream, newResponsesEncoder(w, flusher, model))
}

func translateAnthropicToResponsesStream(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string) error {
	return pipeStream(ctx, upstream, decodeAnthropicStream, newResponsesEncoder(w, flusher, model))
}

func translateResponsesToOpenAIStream(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string) error {
	return pipeStream(ctx, upstream, decodeResponsesStream, newChatEncoder(w, flusher, model))
}

func translateResponsesToAnthropicStream(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string) error {
	return pipeStream(ctx, upstream, decodeResponsesStream, newAnthropicEncoder(w, flusher, model, 0))
}
