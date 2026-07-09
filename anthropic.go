package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
)

// handleAnthropic handles POST /v1/messages.
func handleAnthropic(w http.ResponseWriter, r *http.Request) {
	setCORS(w)

	body, err := readRequestBody(r)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]interface{}{
			"error": map[string]interface{}{"message": err.Error(), "type": "invalid_request_error"},
		})
		return
	}

	var req anthropicMsgReq
	if err := json.Unmarshal(body, &req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]interface{}{
			"error": map[string]interface{}{"message": err.Error(), "type": "invalid_request_error"},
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
	case ProviderAnthropic:
		req.Model = p.Name
		rewritten, err := marshalWithExtra(req, p.ExtraParams)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		forwardUpstream(w, r, p.MessagesURL, "", rewritten, anthropicHeaders(p))

	case ProviderResponses:
		ir := anthropicToIRRequest(req)
		prepareIR(ir, p)
		responsesReq := irToResponsesRequest(r.Context(), ir)
		applyExtraParams(responsesReq, p.ExtraParams)
		responsesBody, err := json.Marshal(responsesReq)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		proxyConverted(w, r, req.Model, p.ResponsesURL, responsesBody, bearerHeaders(p), ir.Stream,
			"upstream error (Responses path)",
			translateResponsesToAnthropicStream,
			func(status int, resBody []byte) {
				writeJSON(w, status, irToAnthropicResponse(responsesToIRResponse(resBody, req.Model)))
			},
		)

	case ProviderOpenAI:
		ir := anthropicToIRRequest(req)
		prepareIR(ir, p)
		oaReq := irToChatCompletions(r.Context(), ir)
		applyExtraParams(oaReq, p.ExtraParams)
		oaBody, err := json.Marshal(oaReq)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		// OpenAI→Anthropic stream needs a token estimate for message_start.
		var translate StreamTranslator
		if ir.Stream {
			inputTokens := countTokens(oaReq)
			translate = func(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string) error {
				return translateStream(ctx, upstream, w, flusher, model, inputTokens)
			}
		}
		proxyConverted(w, r, req.Model, p.ChatURL, oaBody, bearerHeaders(p), ir.Stream,
			"upstream error (OpenAI path)",
			translate,
			func(status int, resBody []byte) {
				writeJSON(w, status, irToAnthropicResponse(chatCompletionsToIR(resBody, req.Model)))
			},
		)

	default:
		writeError(w, http.StatusInternalServerError, "unsupported provider type")
	}
}
