package main

import (
	"fmt"
	"log"
	"net/http"
	"net/url"
	"os"
	"time"

	"gopkg.in/yaml.v3"
)

// Anthropic API version for all requests
const anthropicAPIVersion = "2023-06-01"

// Config represents the YAML configuration file.
type Config struct {
	Server    ServerConfig    `yaml:"server"`
	Providers []ProviderEntry `yaml:"providers"`
	Models    []ModelEntry    `yaml:"models"`
	Groups    []GroupEntry    `yaml:"groups"`
}

// ServerConfig holds server-level settings.
type ServerConfig struct {
	Port           string `yaml:"port"` // listen port, default "5000"
	APIKey         string `yaml:"api_key"`
	TimeoutMinutes int    `yaml:"timeout_minutes"` // HTTP client timeout in minutes, default 10
	BugReport      bool   `yaml:"bug_report"`      // write bugreports/ on upstream >=400 (also LLM_PROXY_BUG_REPORT=1)
}

// GroupEntry defines a group of models for round-robin load balancing.
type GroupEntry struct {
	Name   string   `yaml:"name"`   // client-facing group name
	Models []string `yaml:"models"` // list of model names to round-robin across
}

// ModelEntry is a single model definition in the config.
type ModelEntry struct {
	Name            string                 `yaml:"name"`  // 客户端使用的模型名
	Type            string                 `yaml:"type"`  // openai / anthropic / responses
	Model           string                 `yaml:"model"` // 上游模型名
	APIKey          string                 `yaml:"api_key"`
	BaseURL         string                 `yaml:"base_url"`
	DropParams      bool                   `yaml:"drop_params"`      // 丢弃上游不支持的参数
	OverrideParams  map[string]interface{} `yaml:"override_params"`  // 覆盖/注入到上游请求体的参数（IR 转换后、remove 之后应用）
	OverrideHeaders map[string]string      `yaml:"override_headers"` // 覆盖/追加到上游请求的自定义头（值支持 ${ENV_VAR}）
	RemoveParams    []string               `yaml:"remove_params"`    // 从上游请求体删除的顶层参数 key
	RemoveHeaders   []string               `yaml:"remove_headers"`   // 从上游请求删除的请求头名
}

// ProviderType represents the upstream API format.
type ProviderType string

const (
	ProviderOpenAI    ProviderType = "openai"
	ProviderAnthropic ProviderType = "anthropic"
	ProviderResponses ProviderType = "responses" // 上游原生支持 Responses API
)

// Provider is a resolved upstream endpoint.
type Provider struct {
	Name            string       // 上游模型名
	Type            ProviderType // openai / anthropic / responses
	APIKey          string
	BaseURL         string // base URL
	ChatURL         string // full chat completions URL
	MessagesURL     string // full messages URL (for anthropic)
	ResponsesURL    string // full responses URL
	DropParams      bool
	OverrideParams  map[string]interface{} // 覆盖/注入到上游请求体的参数
	OverrideHeaders map[string]string      // 覆盖/追加到上游请求的自定义头
	RemoveParams    []string               // 从上游请求体删除的顶层参数 key
	RemoveHeaders   []string               // 从上游请求删除的请求头名
	ModelName       string                 // 客户端使用的模型名
}

// validateModelEntry validates a model configuration entry
func validateModelEntry(entry ModelEntry) error {
	if entry.Name == "" {
		return fmt.Errorf("model name cannot be empty")
	}
	if entry.Model == "" {
		return fmt.Errorf("model %q: upstream model name cannot be empty", entry.Name)
	}
	if entry.BaseURL == "" {
		return fmt.Errorf("model %q: base_url cannot be empty", entry.Name)
	}
	if _, err := url.Parse(entry.BaseURL); err != nil {
		return fmt.Errorf("model %q: invalid base_url: %w", entry.Name, err)
	}
	// If api_key is provided as empty string, reject it
	if key, ok := entry.OverrideParams["api_key"].(string); ok && key == "" {
		return fmt.Errorf("model %q: api_key cannot be empty string", entry.Name)
	}
	return nil
}

// loadConfig reads and parses the YAML config file.
// Supports ${ENV_VAR} substitution in api_key fields.
func loadConfig(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read config: %w", err)
	}

	content := os.ExpandEnv(string(data))

	var cfg Config
	if err := yaml.Unmarshal([]byte(content), &cfg); err != nil {
		return fmt.Errorf("parse config: %w", err)
	}

	serverAPIKey = cfg.Server.APIKey
	serverPort = cfg.Server.Port
	if serverPort == "" {
		serverPort = "5000"
	}

	// Initialize HTTP client early so fetchModels can use it
	timeoutMinutes := cfg.Server.TimeoutMinutes
	if timeoutMinutes <= 0 {
		timeoutMinutes = 10
	}
	httpClient = &http.Client{Timeout: time.Duration(timeoutMinutes) * time.Minute}

	// Register static models from "models" section
	for _, entry := range cfg.Models {
		if err := validateModelEntry(entry); err != nil {
			return err
		}
		created, err := buildProvider(entry.Name, entry.Model, entry.Type, entry.APIKey, entry.BaseURL)
		if err != nil {
			return fmt.Errorf("model %q: %w", entry.Name, err)
		}
		// apply drop_params, override/remove params and headers only when newly registered
		if created {
			providersByModel[entry.Name].DropParams = entry.DropParams
			providersByModel[entry.Name].OverrideParams = entry.OverrideParams
			providersByModel[entry.Name].OverrideHeaders = entry.OverrideHeaders
			providersByModel[entry.Name].RemoveParams = entry.RemoveParams
			providersByModel[entry.Name].RemoveHeaders = entry.RemoveHeaders
		}
	}

	// Auto-discover models from "providers" section
	for _, entry := range cfg.Providers {
		if entry.Name == "" {
			return fmt.Errorf("provider name cannot be empty")
		}
		if entry.BaseURL == "" {
			return fmt.Errorf("provider %q: base_url cannot be empty", entry.Name)
		}
		if entry.Type == "" {
			return fmt.Errorf("provider %q: type cannot be empty", entry.Name)
		}

		modelIDs, err := fetchModels(entry)
		if err != nil {
			return fmt.Errorf("provider %q: %w", entry.Name, err)
		}

		for _, modelID := range modelIDs {
			clientID, err := stripID(modelID, entry.Strip)
			if err != nil {
				return fmt.Errorf("provider %q: %w", entry.Name, err)
			}
			clientName := entry.Name + "/" + clientID
			created, err := buildProvider(clientName, modelID, entry.Type, entry.APIKey, entry.BaseURL)
			if err != nil {
				return fmt.Errorf("provider %q model %q: %w", entry.Name, modelID, err)
			}
			if created {
				providersByModel[clientName].OverrideParams = entry.OverrideParams
				providersByModel[clientName].OverrideHeaders = entry.OverrideHeaders
				providersByModel[clientName].RemoveParams = entry.RemoveParams
				providersByModel[clientName].RemoveHeaders = entry.RemoveHeaders
			}
		}
		log.Printf("provider %q: discovered %d models", entry.Name, len(modelIDs))
	}

	// Register groups for round-robin load balancing
	for _, entry := range cfg.Groups {
		if entry.Name == "" {
			return fmt.Errorf("group name cannot be empty")
		}
		if len(entry.Models) == 0 {
			return fmt.Errorf("group %q: models list cannot be empty", entry.Name)
		}
		if _, exists := providersByModel[entry.Name]; exists {
			return fmt.Errorf("group %q: name conflicts with an existing model", entry.Name)
		}
		if _, exists := groupsByName[entry.Name]; exists {
			return fmt.Errorf("group %q: duplicate group name", entry.Name)
		}
		g := &Group{Name: entry.Name}
		for _, modelName := range entry.Models {
			p, ok := providersByModel[modelName]
			if !ok {
				return fmt.Errorf("group %q: model %q not found", entry.Name, modelName)
			}
			g.Providers = append(g.Providers, p)
		}
		groupsByName[entry.Name] = g
		groupList = append(groupList, g)
		log.Printf("group %q: registered with %d models", entry.Name, len(g.Providers))
	}

	bugReportEnabled = cfg.Server.BugReport || os.Getenv("LLM_PROXY_BUG_REPORT") == "1"

	return nil
}
