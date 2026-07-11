package main

import (
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"regexp"
	"strings"
	"sync/atomic"
	"time"
)

var (
	providersByModel = map[string]*Provider{} // model_name → Provider
	providerList     []*Provider
	groupsByName     = map[string]*Group{} // group_name → Group
	groupList        []*Group
	serverAPIKey     string              // empty = no auth required
	serverPort       string              // listen port, default "5000"
	startedAt        = time.Now().Unix() // fixed timestamp for model listing
	httpClient       *http.Client        // initialized with configured timeout
)

// Group holds a list of providers for round-robin load balancing.
type Group struct {
	Name      string
	Providers []*Provider
	counter   atomic.Uint64
}

// ProviderEntry defines a provider that auto-discovers models from a /models endpoint.
type ProviderEntry struct {
	Name            string                 `yaml:"name"` // 前缀名，客户端模型名为 name/model_id
	Type            string                 `yaml:"type"` // openai / anthropic / responses
	BaseURL         string                 `yaml:"base_url"`
	APIKey          string                 `yaml:"api_key"`
	Match           string                 `yaml:"match"`            // optional regex; only matching model IDs are registered
	Strip           string                 `yaml:"strip"`            // optional regex; matches are removed from the model ID when building the client name
	OverrideParams  map[string]interface{} `yaml:"override_params"`  // 覆盖/注入到上游请求体的参数
	OverrideHeaders map[string]string      `yaml:"override_headers"` // 追加到上游请求的自定义头（值支持 ${ENV_VAR}）
	DropParams      []string               `yaml:"drop_params"`      // 丢弃的参数（thinking/tool_choice 作用于 IR 层，其它删请求体顶层 key）
	DropHeaders     []string               `yaml:"drop_headers"`     // 从上游请求删除的请求头名
}

// buildProvider creates a Provider from common fields and registers it.
// Returns created=false without modifying state if name already exists,
// so the first registered entry wins (manual models take priority over
// auto-discovered ones).
func buildProvider(name, modelID, providerTypeStr, apiKey, baseURL string) (bool, error) {
	providerType := ProviderType(providerTypeStr)
	baseURL = strings.TrimRight(baseURL, "/")

	p := &Provider{
		Name:      modelID,
		Type:      providerType,
		APIKey:    apiKey,
		BaseURL:   baseURL,
		ModelName: name,
	}

	switch providerType {
	case ProviderOpenAI:
		p.ChatURL = baseURL + "/chat/completions"
		p.ResponsesURL = baseURL + "/responses"
	case ProviderAnthropic:
		p.MessagesURL = baseURL + "/v1/messages"
	case ProviderResponses:
		p.ResponsesURL = baseURL + "/responses"
	default:
		return false, fmt.Errorf("unknown provider type %q (expected openai/anthropic/responses)", providerTypeStr)
	}

	if _, exists := providersByModel[name]; exists {
		log.Printf("WARNING: duplicate model %q skipped", name)
		return false, nil
	}
	providersByModel[name] = p
	providerList = append(providerList, p)
	return true, nil
}

// stripID removes all substrings of modelID that match the strip regex.
// Returns modelID unchanged when strip is empty.
func stripID(modelID, strip string) (string, error) {
	if strip == "" {
		return modelID, nil
	}
	re, err := regexp.Compile(strip)
	if err != nil {
		return "", fmt.Errorf("invalid strip regex %q: %w", strip, err)
	}
	return re.ReplaceAllString(modelID, ""), nil
}

// fetchModels queries a provider's models endpoint and returns matching model IDs.
// Endpoint and auth headers differ by protocol.
func fetchModels(entry ProviderEntry) ([]string, error) {
	baseURL := strings.TrimRight(entry.BaseURL, "/")

	switch ProviderType(entry.Type) {
	case ProviderOpenAI, ProviderResponses:
		// GET {base_url}/models with Authorization: Bearer
		req, err := http.NewRequest("GET", baseURL+"/models", nil)
		if err != nil {
			return nil, fmt.Errorf("create request: %w", err)
		}
		if entry.APIKey != "" {
			req.Header.Set("Authorization", "Bearer "+entry.APIKey)
		}
		applyHeaderOverrides(req.Header, entry.DropHeaders, entry.OverrideHeaders)
		return doFetchModels(req, entry.Match)

	case ProviderAnthropic:
		// GET {base_url}/v1/models with x-api-key + anthropic-version
		req, err := http.NewRequest("GET", baseURL+"/v1/models", nil)
		if err != nil {
			return nil, fmt.Errorf("create request: %w", err)
		}
		if entry.APIKey != "" {
			req.Header.Set("x-api-key", entry.APIKey)
			req.Header.Set("anthropic-version", anthropicAPIVersion)
		}
		applyHeaderOverrides(req.Header, entry.DropHeaders, entry.OverrideHeaders)
		return doFetchModels(req, entry.Match)

	default:
		return nil, fmt.Errorf("unknown provider type %q (expected openai/anthropic/responses)", entry.Type)
	}
}

// doFetchModels executes the request and returns model IDs matching the optional match regex.
func doFetchModels(req *http.Request, match string) ([]string, error) {
	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("fetch %s: %w", req.URL, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("fetch %s: status %d: %s", req.URL, resp.StatusCode, string(body))
	}

	var result struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, fmt.Errorf("parse response from %s: %w", req.URL, err)
	}

	var re *regexp.Regexp
	if match != "" {
		re, err = regexp.Compile(match)
		if err != nil {
			return nil, fmt.Errorf("invalid match regex %q: %w", match, err)
		}
	}

	var ids []string
	for _, m := range result.Data {
		if m.ID == "" {
			continue
		}
		if re != nil && !re.MatchString(m.ID) {
			continue
		}
		ids = append(ids, m.ID)
	}
	return ids, nil
}

// getProvider looks up a provider by model name.
// If the name matches a group, round-robin selects from the group's providers.
func getProvider(modelName string) (*Provider, error) {
	if p, ok := providersByModel[modelName]; ok {
		return p, nil
	}
	if g, ok := groupsByName[modelName]; ok {
		idx := g.counter.Add(1) % uint64(len(g.Providers))
		return g.Providers[idx], nil
	}
	return nil, fmt.Errorf("model %q not found", modelName)
}

// handleModels handles GET /v1/models.
func handleModels(w http.ResponseWriter, r *http.Request) {
	setCORS(w)
	models := make([]map[string]interface{}, 0, len(providerList)+len(groupList))
	for _, p := range providerList {
		models = append(models, map[string]interface{}{
			"id":       p.ModelName,
			"object":   "model",
			"created":  startedAt,
			"owned_by": string(p.Type),
		})
	}
	for _, g := range groupList {
		models = append(models, map[string]interface{}{
			"id":       g.Name,
			"object":   "model",
			"created":  startedAt,
			"owned_by": "group",
		})
	}
	writeJSON(w, http.StatusOK, map[string]interface{}{"object": "list", "data": models})
}
