package main

import (
	"bytes"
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
		// Rewrite model name and forward.
		req.Model = p.Name
		rewritten, _ := json.Marshal(req)
		forwardUpstream(w, r, req.Model, p.MessagesURL, p, rewritten)

	case ProviderResponses:
		// Convert Anthropic request → IR → Responses format.
		ir := anthropicToIRRequest(req)
		if dropHas(p.DropParams, "thinking") {
			ir.Thinking = nil
		}
		if dropHas(p.DropParams, "tool_choice") {
			ir.ToolChoice = nil
		}
		ir.Model = p.Name
		responsesReq := irToResponsesRequest(r.Context(), ir)
		applyDropParams(responsesReq, p.DropParams)
		applyOverrideParams(responsesReq, p.OverrideParams)
		responsesBody, err := json.Marshal(responsesReq)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}

		ctx := r.Context()
		setOutbound(ctx, req.Model, p.ResponsesURL, responsesBody)
		req2, err := http.NewRequestWithContext(ctx, "POST", p.ResponsesURL, bytes.NewReader(responsesBody))
		if err != nil {
			writeProxyError(w, r, err)
			return
		}
		req2.Header.Set(headerContentType, contentTypeJSON)
		req2.Header.Set(headerAuthorization, authBearerPrefix+p.APIKey)
		applyHeaderOverrides(req2.Header, p.DropHeaders, p.OverrideHeaders)

		resp, err := httpClient.Do(req2)
		if err != nil {
			writeProxyError(w, r, err)
			return
		}
		defer resp.Body.Close()

		if resp.StatusCode >= 400 {
			errBody := readResponseBody(ctx, resp.Body, "upstream error")
			writeBugReport(ctx, resp.StatusCode, errBody, "upstream error (Responses path)")
			writeJSON(w, resp.StatusCode, map[string]interface{}{
				"error": map[string]interface{}{"type": "api_error", "message": extractUpstreamError(errBody)},
			})
			return
		}

		if ir.Stream {
			flusher, err := setupSSEStream(w, resp.StatusCode)
			if err != nil {
				writeError(w, http.StatusInternalServerError, err.Error())
				return
			}

			if err := translateResponsesToAnthropicStream(ctx, resp.Body, w, flusher, req.Model); err != nil {
				return
			}
			return
		}

		// Non-streaming: Responses response → IR → Anthropic format.
		resBody, _ := io.ReadAll(resp.Body)
		irResp := responsesToIRResponse(resBody, req.Model)
		anthResp := irToAnthropicResponse(irResp)
		writeJSON(w, resp.StatusCode, anthResp)

	case ProviderOpenAI:
		// Convert Anthropic request → IR → OpenAI format.
		ir := anthropicToIRRequest(req)
		if dropHas(p.DropParams, "thinking") {
			ir.Thinking = nil
		}
		if dropHas(p.DropParams, "tool_choice") {
			ir.ToolChoice = nil
		}
		ir.Model = p.Name
		oaReq := irToChatCompletions(r.Context(), ir)
		applyDropParams(oaReq, p.DropParams)
		applyOverrideParams(oaReq, p.OverrideParams)
		oaBody, err := json.Marshal(oaReq)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}

		ctx := r.Context()
		setOutbound(ctx, req.Model, p.ChatURL, oaBody)
		req2, err := http.NewRequestWithContext(ctx, "POST", p.ChatURL, bytes.NewReader(oaBody))
		if err != nil {
			writeProxyError(w, r, err)
			return
		}
		req2.Header.Set(headerContentType, contentTypeJSON)
		req2.Header.Set(headerAuthorization, authBearerPrefix+p.APIKey)
		applyHeaderOverrides(req2.Header, p.DropHeaders, p.OverrideHeaders)

		resp, err := httpClient.Do(req2)
		if err != nil {
			writeProxyError(w, r, err)
			return
		}
		defer resp.Body.Close()

		if resp.StatusCode >= 400 {
			errBody := readResponseBody(ctx, resp.Body, "upstream error")
			writeBugReport(ctx, resp.StatusCode, errBody, "upstream error (OpenAI path)")
			writeJSON(w, resp.StatusCode, map[string]interface{}{
				"error": map[string]interface{}{"type": "api_error", "message": extractUpstreamError(errBody)},
			})
			return
		}

		if ir.Stream {
			flusher, err := setupSSEStream(w, resp.StatusCode)
			if err != nil {
				writeError(w, http.StatusInternalServerError, err.Error())
				return
			}

			inputTokens := countTokens(oaReq)
			if err := translateStream(ctx, resp.Body, w, flusher, req.Model, inputTokens); err != nil {
				return
			}
			return
		}

		// Non-streaming: OpenAI response → IR → Anthropic format.
		resBody, _ := io.ReadAll(resp.Body)
		irResp := chatCompletionsToIR(resBody, req.Model)
		anthResp := irToAnthropicResponse(irResp)
		writeJSON(w, resp.StatusCode, anthResp)

	default:
		writeError(w, http.StatusInternalServerError, "unsupported provider type")
	}
}
