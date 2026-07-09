package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

// emitOpenAIChunk writes an OpenAI SSE chunk.
func emitOpenAIChunk(w io.Writer, flusher http.Flusher, chunkID, model string, delta map[string]interface{}, finishReason *string) {
	chunk := map[string]interface{}{
		"id": chunkID, "object": "chat.completion.chunk", "created": time.Now().Unix(),
		"model": model, "choices": []interface{}{map[string]interface{}{
			"index": 0, "delta": delta, "finish_reason": finishReason,
		}},
	}
	b, _ := json.Marshal(chunk)
	fmt.Fprintf(w, "data: %s\n\n", b)
	flusher.Flush()
}

// handleOpenAI handles POST /v1/chat/completions.
func handleOpenAI(w http.ResponseWriter, r *http.Request) {
	setCORS(w)

	body, err := readRequestBody(r)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]interface{}{
			"error": map[string]interface{}{"message": err.Error(), "type": "invalid_request_error"},
		})
		return
	}

	var req struct {
		Model string `json:"model"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]interface{}{
			"error": map[string]interface{}{"message": "invalid JSON body", "type": "invalid_request_error"},
		})
		return
	}

	p, err := getProvider(req.Model)
	if err != nil {
		writeJSON(w, http.StatusNotFound, map[string]interface{}{
			"error": map[string]interface{}{"message": err.Error(), "type": "invalid_request_error"},
		})
		return
	}
	logDispatch(requestContextFrom(r.Context()), req.Model, p)

	switch p.Type {
	case ProviderOpenAI:
		var m map[string]interface{}
		if err := json.Unmarshal(body, &m); err != nil || m == nil {
			writeJSON(w, http.StatusBadRequest, map[string]interface{}{
				"error": map[string]interface{}{"message": "invalid JSON body", "type": "invalid_request_error"},
			})
			return
		}
		m["model"] = p.Name
		if len(p.ExtraParams) > 0 {
			applyExtraParams(m, p.ExtraParams)
		}
		rewritten, _ := json.Marshal(m)
		forwardUpstream(w, r, p.ChatURL, p.APIKey, rewritten, nil)

	case ProviderAnthropic:
		ir, err := chatCompletionsToIRRequest(body)
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]interface{}{
				"error": map[string]interface{}{"message": err.Error(), "type": "invalid_request_error"},
			})
			return
		}
		prepareIR(ir, p)
		anthBody, err := marshalWithExtra(irToAnthropicRequest(r.Context(), ir), p.ExtraParams)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		proxyConverted(w, r, req.Model, p.MessagesURL, anthBody, anthropicHeaders(p), ir.Stream,
			"upstream error (OpenAI→Anthropic path)",
			translateAnthropicToOpenAIStream,
			func(status int, resBody []byte) {
				writeJSON(w, status, irToChatCompletionsResponse(anthropicToIR(resBody, req.Model)))
			},
		)

	case ProviderResponses:
		ir, err := chatCompletionsToIRRequest(body)
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]interface{}{
				"error": map[string]interface{}{"message": err.Error(), "type": "invalid_request_error"},
			})
			return
		}
		prepareIR(ir, p)
		responsesReq := irToResponsesRequest(r.Context(), ir)
		applyExtraParams(responsesReq, p.ExtraParams)
		responsesBody, err := json.Marshal(responsesReq)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		proxyConverted(w, r, req.Model, p.ResponsesURL, responsesBody, bearerHeaders(p), ir.Stream,
			"upstream error (OpenAI→Responses path)",
			translateResponsesToOpenAIStream,
			func(status int, resBody []byte) {
				writeJSON(w, status, irToChatCompletionsResponse(responsesToIRResponse(resBody, req.Model)))
			},
		)

	default:
		writeError(w, http.StatusInternalServerError, "unsupported provider type")
	}
}
