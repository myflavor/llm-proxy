package main

import (
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"time"
)

// formatBytes returns a human-readable byte count (e.g. "256B", "1.2KB", "3.4MB").
func formatBytes(n int64) string {
	switch {
	case n < 1024:
		return fmt.Sprintf("%dB", n)
	case n < 1024*1024:
		return fmt.Sprintf("%.1fKB", float64(n)/1024)
	default:
		return fmt.Sprintf("%.1fMB", float64(n)/(1024*1024))
	}
}

// rlog logs a message tagged with the request's short ID so lines from
// concurrent requests stay distinguishable. Falls back to the bare logger
// when no request context is available.
func rlog(rc *requestContext, format string, args ...interface{}) {
	msg := fmt.Sprintf(format, args...)
	if rc == nil {
		log.Print(msg)
		return
	}
	log.Printf("[%s] %s", rc.SID, msg)
}

// logDispatch logs the model routing decision (client model → upstream model),
// noting the round-robin group member when the request targeted a group.
func logDispatch(rc *requestContext, clientModel string, p *Provider) {
	if _, ok := groupsByName[clientModel]; ok {
		rlog(rc, "model %s → %s (via %s)", clientModel, p.Name, p.ModelName)
	} else {
		rlog(rc, "model %s → %s", clientModel, p.Name)
	}
}

// Public endpoints that bypass authentication
var publicPaths = []string{
	"/health",
	"/v1/models",
	"/models",
}

func isPublicPath(path string) bool {
	for _, p := range publicPaths {
		if path == p {
			return true
		}
	}
	return false
}

// responseWriter wraps http.ResponseWriter to capture status code and bytes written.
type responseWriter struct {
	http.ResponseWriter
	status        int
	headerWritten bool
	bytesWritten  int64
}

func (rw *responseWriter) WriteHeader(code int) {
	if !rw.headerWritten {
		rw.status = code
		rw.headerWritten = true
		rw.ResponseWriter.WriteHeader(code)
	}
}

func (rw *responseWriter) Write(b []byte) (int, error) {
	if !rw.headerWritten {
		rw.WriteHeader(http.StatusOK)
	}
	n, err := rw.ResponseWriter.Write(b)
	rw.bytesWritten += int64(n)
	return n, err
}

// Flush implements http.Flusher by delegating to the underlying writer.
func (rw *responseWriter) Flush() {
	if f, ok := rw.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// Unwrap exposes the underlying ResponseWriter so http.ResponseController
// (SetWriteDeadline, etc.) can reach the real connection.
func (rw *responseWriter) Unwrap() http.ResponseWriter {
	return rw.ResponseWriter
}

// authMiddleware checks Authorization: Bearer <key> if serverAPIKey is set.
func authMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if serverAPIKey == "" {
			next.ServeHTTP(w, r)
			return
		}
		// Health, models, and CORS bypass auth.
		path := urlPath(r.URL.Path)
		if isPublicPath(path) || r.Method == http.MethodOptions {
			next.ServeHTTP(w, r)
			return
		}

		// Check Authorization: Bearer <key> (OpenAI style)
		key := ""
		if auth := r.Header.Get(headerAuthorization); strings.HasPrefix(auth, authBearerPrefix) {
			key = strings.TrimPrefix(auth, authBearerPrefix)
		}
		// Also check x-api-key header (Anthropic style)
		if key == "" {
			key = r.Header.Get("x-api-key")
		}
		if key == "" {
			writeJSON(w, http.StatusUnauthorized, map[string]interface{}{
				"error": map[string]interface{}{"message": "missing API key (use Authorization: Bearer or x-api-key)", "type": "auth_error"},
			})
			return
		}
		if subtle.ConstantTimeCompare([]byte(key), []byte(serverAPIKey)) != 1 {
			writeJSON(w, http.StatusUnauthorized, map[string]interface{}{
				"error": map[string]interface{}{"message": "invalid API key", "type": "auth_error"},
			})
			return
		}
		next.ServeHTTP(w, r)
	})
}

// logMiddleware logs each request and recovers from panics.
func logMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		rw := &responseWriter{ResponseWriter: w, status: 200, headerWritten: false}

		// Build a request context: read body first so we can log its size.
		rc := &requestContext{
			ID:        newRequestID(),
			StartTime: start,
			Method:    r.Method,
			Path:      urlPath(r.URL.Path),
		}
		rc.SID = rc.ID[:8]
		// Buffer the body for POST-like handlers (readRequestBody). Skip
		// methods that never carry a body so /health and /models stay cheap.
		if r.Body != nil && r.Method != http.MethodGet && r.Method != http.MethodHead && r.Method != http.MethodOptions {
			const maxBody = 32 * 1024 * 1024
			// Cap the inbound body before reading so a hostile/huge client
			// can't exhaust memory. The 32MB ceiling matches readRequestBody.
			r.Body = http.MaxBytesReader(w, r.Body, maxBody)
			buf, err := io.ReadAll(r.Body)
			r.Body.Close()
			if err != nil {
				r = r.WithContext(withRequestContext(r.Context(), rc))
				var maxErr *http.MaxBytesError
				if errors.As(err, &maxErr) {
					rlog(rc, "%s %s in=too-large", r.Method, rc.Path)
					writeJSON(rw, http.StatusRequestEntityTooLarge, map[string]interface{}{
						"error": map[string]interface{}{
							"message": fmt.Sprintf("request body exceeds %d bytes", maxBody),
							"type":    "invalid_request_error",
						},
					})
					rlog(rc, "status=%d time=%s out=%s", rw.status, time.Since(start).Round(time.Millisecond), formatBytes(rw.bytesWritten))
					return
				}
				rlog(rc, "read inbound body err: %v", err)
			} else {
				rc.ClientBody = buf
			}
		}
		r = r.WithContext(withRequestContext(r.Context(), rc))

		rlog(rc, "%s %s in=%s", r.Method, rc.Path, formatBytes(int64(len(rc.ClientBody))))

		defer func() {
			if rec := recover(); rec != nil {
				rlog(rc, "PANIC: %v", rec)
				// Only write error response if headers haven't been sent yet
				if !rw.headerWritten {
					writeError(rw, http.StatusInternalServerError, fmt.Sprintf("internal error: %v", rec))
					rw.status = 500
				}
			}
			rlog(rc, "status=%d time=%s out=%s", rw.status, time.Since(start).Round(time.Millisecond), formatBytes(rw.bytesWritten))
			if rc.Report != nil {
				if fname, err := saveBugReport(rc.Report); err != nil {
					rlog(rc, "bugreport save err: %v", err)
				} else {
					rlog(rc, "bugreport → %s", fname)
				}
			}
		}()

		next.ServeHTTP(rw, r)
	})
}

// --- HTTP helpers ---

func urlPath(u string) string {
	if i := strings.Index(u, "?"); i != -1 {
		return u[:i]
	}
	return u
}

func setCORS(w http.ResponseWriter) {
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Headers", "*")
	w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
}

func writeJSON(w http.ResponseWriter, status int, v interface{}) {
	w.Header().Set(headerContentType, contentTypeJSON)
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func writeProxyError(w http.ResponseWriter, r *http.Request, err error) {
	// If the client canceled the request (context canceled), this is not a
	// proxy/upstream bug — skip the bug report and return 499.
	ctxErr := r.Context().Err()
	// Transport / request-construction failure: record a bug report (status 0)
	// since this is an upstream-unreachable or proxy-internal failure worth
	// diagnosing. The outbound URL/body/model are stashed on the requestContext
	// by the handler before building req2.
	if rc := requestContextFrom(r.Context()); rc != nil && ctxErr == nil {
		writeBugReport(r.Context(), 0, nil, "proxy error: "+err.Error())
	}
	status := http.StatusBadGateway
	if ctxErr != nil {
		status = 499
	}
	writeJSON(w, status, map[string]interface{}{
		"error": map[string]interface{}{"message": err.Error(), "type": "proxy_error"},
	})
}

func extractUpstreamError(body []byte) string {
	var errResp struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &errResp) == nil && errResp.Error.Message != "" {
		return errResp.Error.Message
	}
	return string(body)
}

func readRequestBody(r *http.Request) ([]byte, error) {
	const maxBody = 32 * 1024 * 1024
	rc := requestContextFrom(r.Context())
	if rc == nil || len(rc.ClientBody) == 0 {
		return nil, fmt.Errorf("request body not available")
	}
	if len(rc.ClientBody) > maxBody {
		return nil, fmt.Errorf("request body exceeds %d bytes", maxBody)
	}
	return rc.ClientBody, nil
}
