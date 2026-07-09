package main

import (
	"encoding/json"
	"net/http"
)

// ============================================================
// OpenAI Responses API 类型定义
// ============================================================

// --- 请求 ---

type responsesReq struct {
	Model              string                 `json:"model"`
	Input              interface{}            `json:"input"` // string or []responsesInputItem
	Instructions       string                 `json:"instructions,omitempty"`
	Tools              []responsesTool        `json:"tools,omitempty"`
	Stream             bool                   `json:"stream,omitempty"`
	Text               *responsesTextCfg      `json:"text,omitempty"`
	Reasoning          *responsesReasoningCfg `json:"reasoning,omitempty"`
	MaxOutputTokens    int                    `json:"max_output_tokens,omitempty"`
	Temperature        *float64               `json:"temperature,omitempty"`
	TopP               *float64               `json:"top_p,omitempty"`
	PreviousResponseID string                 `json:"previous_response_id,omitempty"`
	Include            []string               `json:"include,omitempty"`
	Store              *bool                  `json:"store,omitempty"`
	ToolChoice         interface{}            `json:"tool_choice,omitempty"`
}

type responsesInputItem struct {
	Type      string      `json:"type"` // "message", "function_call", "function_call_output"
	Role      string      `json:"role,omitempty"`
	Content   interface{} `json:"content,omitempty"`   // string or []responsesContentPart
	CallID    string      `json:"call_id,omitempty"`   // for function_call and function_call_output
	Output    string      `json:"output,omitempty"`    // for function_call_output
	Name      string      `json:"name,omitempty"`      // for function_call
	Arguments string      `json:"arguments,omitempty"` // for function_call (JSON string)
}

type responsesContentPart struct {
	Type     string `json:"type"` // "input_text", "input_image", "output_text", "refusal"
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
}

type responsesTool struct {
	Type        string      `json:"type"` // "function", "web_search", etc.
	Name        string      `json:"name,omitempty"`
	Description string      `json:"description,omitempty"`
	Parameters  interface{} `json:"parameters,omitempty"`
	Strict      *bool       `json:"strict,omitempty"`
}

type responsesTextCfg struct {
	Format interface{} `json:"format,omitempty"` // structured output schema
}

type responsesReasoningCfg struct {
	Effort  string `json:"effort,omitempty"`  // low/medium/high
	Summary string `json:"summary,omitempty"` // auto/none
}

// --- 响应 ---

type responsesResp struct {
	ID        string                `json:"id"`
	Object    string                `json:"object"` // "response"
	CreatedAt int64                 `json:"created_at"`
	Model     string                `json:"model"`
	Output    []responsesOutputItem `json:"output"`
	Usage     *responsesUsage       `json:"usage,omitempty"`
	Status    string                `json:"status"` // "completed", "failed", etc.
	Error     *responsesError       `json:"error,omitempty"`
}

type responsesOutputItem struct {
	Type    string                   `json:"type"` // "message", "reasoning", "function_call"
	ID      string                   `json:"id,omitempty"`
	Role    string                   `json:"role,omitempty"`    // for message
	Content []responsesOutputContent `json:"content,omitempty"` // for message
	// function_call fields
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	// reasoning fields
	Summary []interface{} `json:"summary,omitempty"`
}

type responsesOutputContent struct {
	Type        string        `json:"type"` // "output_text", "refusal", "reasoning_text"
	Text        string        `json:"text,omitempty"`
	Annotations []interface{} `json:"annotations,omitempty"`
}

type responsesUsage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
	TotalTokens  int `json:"total_tokens"`
}

type responsesError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    string `json:"code,omitempty"`
}

// ============================================================
// handleResponses — POST /v1/responses
// ============================================================

func handleResponses(w http.ResponseWriter, r *http.Request) {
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

	// 上游原生支持 Responses API → 直接透传（previous_response_id 等
	// 有状态字段原样转发，由上游处理）
	if p.Type == ProviderResponses {
		var m map[string]interface{}
		if err := json.Unmarshal(body, &m); err != nil || m == nil {
			writeJSON(w, http.StatusBadRequest, map[string]interface{}{
				"error": map[string]interface{}{"message": "invalid JSON body", "type": "invalid_request_error"},
			})
			return
		}
		m["model"] = p.Name
		rewritten, _ := json.Marshal(m)
		forwardUpstream(w, r, p.ResponsesURL, p.APIKey, rewritten, nil)
		return
	}

	// 转换路径无状态：previous_response_id 无法支持（IR 不保留上游状态）
	var fullReq responsesReq
	json.Unmarshal(body, &fullReq)
	if fullReq.PreviousResponseID != "" {
		writeJSON(w, http.StatusBadRequest, map[string]interface{}{
			"error": map[string]interface{}{
				"message": "previous_response_id is not supported by this proxy on cross-format paths",
				"type":    "invalid_request_error",
			},
		})
		return
	}

	// Responses → IR → 上游格式
	ir, err := responsesToIR(body)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]interface{}{
			"error": map[string]interface{}{"message": err.Error(), "type": "invalid_request_error"},
		})
		return
	}

	switch p.Type {
	case ProviderOpenAI:
		handleResponsesToOpenAI(w, r, p, ir)
	case ProviderAnthropic:
		handleResponsesToAnthropic(w, r, p, ir)
	}
}

func handleResponsesToOpenAI(w http.ResponseWriter, r *http.Request, p *Provider, ir *IRRequest) {
	clientModel := ir.Model
	prepareIR(ir, p)
	oaReq := irToChatCompletions(r.Context(), ir)
	applyExtraParams(oaReq, p.ExtraParams)
	oaBody, err := json.Marshal(oaReq)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	proxyConverted(w, r, clientModel, p.ChatURL, oaBody, bearerHeaders(p), ir.Stream,
		"upstream error (Responses→OpenAI path)",
		translateChatCompletionsToResponsesStream,
		func(status int, resBody []byte) {
			writeJSON(w, status, irToResponses(chatCompletionsToIR(resBody, clientModel)))
		},
	)
}

func handleResponsesToAnthropic(w http.ResponseWriter, r *http.Request, p *Provider, ir *IRRequest) {
	clientModel := ir.Model
	prepareIR(ir, p)
	anthBody, err := marshalWithExtra(irToAnthropicRequest(r.Context(), ir), p.ExtraParams)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	proxyConverted(w, r, clientModel, p.MessagesURL, anthBody, anthropicHeaders(p), ir.Stream,
		"upstream error (Responses→Anthropic path)",
		translateAnthropicToResponsesStream,
		func(status int, resBody []byte) {
			writeJSON(w, status, irToResponses(anthropicToIR(resBody, clientModel)))
		},
	)
}
