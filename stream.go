package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

// streamPassthrough copies an upstream response to the client, supporting SSE.
func streamPassthrough(w http.ResponseWriter, resp *http.Response) {
	contentType := resp.Header.Get(headerContentType)
	if contentType == "" {
		contentType = contentTypeJSON
	}
	w.Header().Set(headerContentType, contentType)
	w.Header().Set("Cache-Control", "no-cache")

	if flusher, ok := w.(http.Flusher); ok {
		http.NewResponseController(w).SetWriteDeadline(time.Time{})
		w.WriteHeader(resp.StatusCode)
		buf := make([]byte, 4096)
		for {
			n, readErr := resp.Body.Read(buf)
			if n > 0 {
				if _, writeErr := w.Write(buf[:n]); writeErr != nil {
					return
				}
				flusher.Flush()
			}
			if readErr != nil {
				break
			}
		}
	} else {
		w.WriteHeader(resp.StatusCode)
		io.Copy(w, resp.Body)
	}
}

// setupSSEStream initializes SSE streaming response
func setupSSEStream(w http.ResponseWriter, statusCode int) (http.Flusher, error) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		return nil, fmt.Errorf("streaming not supported")
	}
	w.Header().Set(headerContentType, contentTypeSSE)
	w.Header().Set("Cache-Control", "no-cache")
	http.NewResponseController(w).SetWriteDeadline(time.Time{})
	w.WriteHeader(statusCode)
	return flusher, nil
}

// newSSEScanner creates a scanner tuned for SSE line parsing.
func newSSEScanner(r io.Reader) *bufio.Scanner {
	s := bufio.NewScanner(r)
	s.Buffer(make([]byte, 64*1024), 1024*1024)
	return s
}

// forwardUpstream forwards a request body to an upstream endpoint and streams the response back.
func forwardUpstream(w http.ResponseWriter, r *http.Request, url string, apiKey string, body []byte, extraHeaders map[string]string) {
	setOutbound(r.Context(), "", url, body) // body is the rewritten inbound request; model left blank
	req, err := http.NewRequestWithContext(r.Context(), "POST", url, bytes.NewReader(body))
	if err != nil {
		writeProxyError(w, r, err)
		return
	}
	req.Header.Set(headerContentType, contentTypeJSON)
	if apiKey != "" {
		req.Header.Set(headerAuthorization, authBearerPrefix+apiKey)
	}
	for k, v := range extraHeaders {
		req.Header.Set(k, v)
	}

	resp, err := httpClient.Do(req)
	if err != nil {
		writeProxyError(w, r, err)
		return
	}
	defer resp.Body.Close()

	streamPassthrough(w, resp)
}

// emitSSE writes an SSE event.
func emitSSE(w io.Writer, flusher http.Flusher, event string, data interface{}) error {
	jsonBytes, err := json.Marshal(data)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, jsonBytes); err != nil {
		return err
	}
	flusher.Flush()
	return nil
}
