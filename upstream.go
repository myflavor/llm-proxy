package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
)

// prepareIR rewrites the client model to the upstream model name and applies
// drop_params (strips thinking / tool_choice when the upstream cannot accept them).
func prepareIR(ir *IRRequest, p *Provider) {
	ir.Model = p.Name
	if p.DropParams {
		ir.Thinking = nil
		ir.ToolChoice = nil
	}
}

// anthropicHeaders returns the headers required for Anthropic Messages API calls.
func anthropicHeaders(p *Provider) map[string]string {
	return map[string]string{
		"x-api-key":         p.APIKey,
		"anthropic-version": anthropicAPIVersion,
	}
}

// bearerHeaders returns Authorization: Bearer headers for OpenAI-style APIs.
func bearerHeaders(p *Provider) map[string]string {
	return map[string]string{
		headerAuthorization: authBearerPrefix + p.APIKey,
	}
}

// marshalWithExtra marshals v to JSON. When extra is non-empty, the payload is
// reopened as a map so ExtraParams can be merged in (used for struct-encoded
// Anthropic bodies that still need free-form param injection).
func marshalWithExtra(v interface{}, extra map[string]interface{}) ([]byte, error) {
	body, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	if len(extra) == 0 {
		return body, nil
	}
	var m map[string]interface{}
	if err := json.Unmarshal(body, &m); err != nil || m == nil {
		return body, nil
	}
	applyExtraParams(m, extra)
	return json.Marshal(m)
}

// StreamTranslator converts an upstream SSE body into the client protocol.
type StreamTranslator func(ctx context.Context, upstream io.Reader, w io.Writer, flusher http.Flusher, model string) error

// proxyConverted POSTs a converted request body upstream and either streams
// the response through translate or hands the raw body to writeNonStream.
// All conversion-path handlers share this so transport, bug reports, and
// error shaping live in one place.
func proxyConverted(
	w http.ResponseWriter,
	r *http.Request,
	clientModel string,
	url string,
	body []byte,
	headers map[string]string,
	stream bool,
	bugNote string,
	translate StreamTranslator,
	writeNonStream func(status int, resBody []byte),
) {
	ctx := r.Context()
	setOutbound(ctx, clientModel, url, body)

	req2, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(body))
	if err != nil {
		writeProxyError(w, r, err)
		return
	}
	req2.Header.Set(headerContentType, contentTypeJSON)
	for k, v := range headers {
		req2.Header.Set(k, v)
	}

	resp, err := httpClient.Do(req2)
	if err != nil {
		writeProxyError(w, r, err)
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		errBody := readResponseBody(ctx, resp.Body, "upstream error")
		writeBugReport(ctx, resp.StatusCode, errBody, bugNote)
		writeJSON(w, resp.StatusCode, map[string]interface{}{
			"error": map[string]interface{}{"type": "api_error", "message": extractUpstreamError(errBody)},
		})
		return
	}

	if stream {
		flusher, err := setupSSEStream(w, resp.StatusCode)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		_ = translate(ctx, resp.Body, w, flusher, clientModel)
		return
	}

	resBody, _ := io.ReadAll(resp.Body)
	writeNonStream(resp.StatusCode, resBody)
}
