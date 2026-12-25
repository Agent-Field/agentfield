package ai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// clearProviderEnv blanks every provider-selection variable DefaultConfig
// reads, so ambient credentials cannot leak into a case.
func clearProviderEnv(t *testing.T) {
	t.Helper()
	for _, k := range []string{
		"OPENAI_API_KEY", "OPENROUTER_API_KEY", "INFRON_API_KEY", "IONET_API_KEY",
		"RUNCRATE_API_KEY", "CLOUDGPU_API_KEY", "TRUSTEDROUTER_API_KEY",
		"AI_BASE_URL", "AI_MODEL",
	} {
		t.Setenv(k, "")
	}
}

func TestDefaultConfigTrustedRouter(t *testing.T) {
	tests := []struct {
		name      string
		env       map[string]string
		wantKey   string
		wantURL   string
		wantModel string
	}{
		{
			name:      "trustedrouter only",
			wantKey:   "tr-key",
			wantURL:   defaultTrustedRouterBaseURL,
			wantModel: defaultTrustedRouterModel,
		},
		{
			name:      "AI_MODEL wins over the TrustedRouter default",
			env:       map[string]string{"AI_MODEL": "z-ai/glm-5.4"},
			wantKey:   "tr-key",
			wantURL:   defaultTrustedRouterBaseURL,
			wantModel: "z-ai/glm-5.4",
		},
		{
			name:      "openai keeps precedence",
			env:       map[string]string{"OPENAI_API_KEY": "other-key"},
			wantKey:   "other-key",
			wantURL:   "https://api.openai.com/v1",
			wantModel: "gpt-4o",
		},
		{
			name:      "infron keeps precedence",
			env:       map[string]string{"INFRON_API_KEY": "other-key"},
			wantKey:   "other-key",
			wantURL:   defaultInfronBaseURL,
			wantModel: "gpt-4o",
		},
		{
			name:      "ionet keeps precedence",
			env:       map[string]string{"IONET_API_KEY": "other-key"},
			wantKey:   "other-key",
			wantURL:   defaultIonetBaseURL,
			wantModel: defaultIonetModel,
		},
		{
			name:      "runcrate keeps precedence",
			env:       map[string]string{"RUNCRATE_API_KEY": "other-key"},
			wantKey:   "other-key",
			wantURL:   defaultRuncrateBaseURL,
			wantModel: defaultRuncrateModel,
		},
		{
			name:      "cloudgpu keeps precedence",
			env:       map[string]string{"CLOUDGPU_API_KEY": "other-key"},
			wantKey:   "other-key",
			wantURL:   defaultCloudGPUBaseURL,
			wantModel: defaultCloudGPUModel,
		},
		{
			name:      "openrouter keeps precedence",
			env:       map[string]string{"OPENROUTER_API_KEY": "other-key"},
			wantKey:   "other-key",
			wantURL:   "https://openrouter.ai/api/v1",
			wantModel: "gpt-4o",
		},
		{
			// A base URL the SDK cannot recognize keeps the global default.
			name:      "AI_BASE_URL overrides the endpoint",
			env:       map[string]string{"AI_BASE_URL": "https://custom.example.com/v1"},
			wantKey:   "tr-key",
			wantURL:   "https://custom.example.com/v1",
			wantModel: "gpt-4o",
		},
		{
			name:      "trailing slash still gets the TrustedRouter default",
			env:       map[string]string{"AI_BASE_URL": defaultTrustedRouterBaseURL + "/"},
			wantKey:   "tr-key",
			wantURL:   defaultTrustedRouterBaseURL + "/",
			wantModel: defaultTrustedRouterModel,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearProviderEnv(t)
			t.Setenv("TRUSTEDROUTER_API_KEY", "tr-key")
			for k, v := range tt.env {
				t.Setenv(k, v)
			}

			cfg := DefaultConfig()
			require.NotNil(t, cfg)
			assert.Equal(t, tt.wantKey, cfg.APIKey)
			assert.Equal(t, tt.wantURL, cfg.BaseURL)
			assert.Equal(t, tt.wantModel, cfg.Model)
		})
	}
}

func TestIsTrustedRouter(t *testing.T) {
	tests := []struct {
		name     string
		baseURL  string
		model    string
		expected bool
	}{
		{"TrustedRouter base URL", defaultTrustedRouterBaseURL, "deepseek/deepseek-v4-flash", true},
		{"base URL case-insensitive", "https://API.TrustedRouter.com/v1", "deepseek/deepseek-v4-flash", true},
		{"model id alone does not select it", "https://api.openai.com/v1", "trustedrouter/auto", false},
		{"openrouter stays itself", "https://openrouter.ai/api/v1", "deepseek/deepseek-v4-flash", false},
		{"cloudgpu stays itself", defaultCloudGPUBaseURL, "deepseek-v4-flash", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := &Config{BaseURL: tt.baseURL, Model: tt.model}
			assert.Equal(t, tt.expected, cfg.IsTrustedRouter())
		})
	}
}

// Every catalog id reaches the wire as written, including ones published under
// "trustedrouter/", and no gateway-specific fields are added.
func TestMarshalRequestTrustedRouterSendsModelUnchanged(t *testing.T) {
	for _, model := range []string{"deepseek/deepseek-v4-flash", "trustedrouter/auto"} {
		t.Run(model, func(t *testing.T) {
			client, err := NewClient(&Config{
				APIKey:  "k",
				BaseURL: defaultTrustedRouterBaseURL,
				Model:   model,
			})
			require.NoError(t, err)

			maxTokens := 512
			body, err := client.marshalRequest(&Request{Model: model, MaxTokens: &maxTokens})
			require.NoError(t, err)

			var wire map[string]any
			require.NoError(t, json.Unmarshal(body, &wire))
			assert.Equal(t, model, wire["model"])
			assert.Equal(t, float64(512), wire["max_tokens"])
			assert.NotContains(t, wire, "usage")
		})
	}
}

func TestTrustedRouterAttributionHeaders(t *testing.T) {
	tests := []struct {
		name        string
		baseURL     string
		optOut      string
		wantTitle   string
		wantReferer string
	}{
		{"trustedrouter", defaultTrustedRouterBaseURL, "", "AgentField AI", "https://agentfield.ai"},
		{"opt-out", defaultTrustedRouterBaseURL, "false", "", ""},
		{"other gateway", defaultCloudGPUBaseURL, "", "", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("AGENTFIELD_OPENROUTER_ATTRIBUTION", tt.optOut)
			client, err := NewClient(&Config{
				APIKey: "k", BaseURL: tt.baseURL, Model: "deepseek/deepseek-v4-flash",
				SiteName: "Internal App", SiteURL: "https://internal.example.com",
			})
			require.NoError(t, err)

			var got []http.Header
			client.httpClient = &http.Client{Transport: &roundTripFunc{fn: func(r *http.Request) (*http.Response, error) {
				got = append(got, r.Header)
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{},
					Body:       io.NopCloser(strings.NewReader("{}")),
					Request:    r,
				}, nil
			}}}

			_, err = client.doRequest(context.Background(), &Request{Model: "deepseek/deepseek-v4-flash"})
			require.NoError(t, err)
			resp, cancel, err := client.openStream(context.Background(), &Request{}, []byte("{}"))
			require.NoError(t, err)
			defer cancel()
			defer resp.Body.Close()

			require.Len(t, got, 2)
			for _, header := range got {
				assert.Equal(t, tt.wantTitle, header.Get("X-Title"))
				assert.Equal(t, tt.wantReferer, header.Get("HTTP-Referer"))
			}
		})
	}
}
