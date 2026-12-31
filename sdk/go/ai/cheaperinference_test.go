package ai

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func clearProviderEnv(t *testing.T) {
	t.Helper()
	for _, key := range []string{
		"OPENAI_API_KEY", "INFRON_API_KEY", "IONET_API_KEY",
		"RUNCRATE_API_KEY", "CLOUDGPU_API_KEY", "OPENROUTER_API_KEY",
		"CHEAPERINFERENCE_API_KEY", "AI_BASE_URL", "AI_MODEL",
	} {
		t.Setenv(key, "")
	}
}

func TestDefaultConfigCheaperInference(t *testing.T) {
	clearProviderEnv(t)
	t.Setenv("CHEAPERINFERENCE_API_KEY", "test-cheaper-key")

	t.Run("no provider key", func(t *testing.T) {
		t.Setenv("CHEAPERINFERENCE_API_KEY", "")
		cfg := DefaultConfig()
		assert.Empty(t, cfg.APIKey)
		assert.Equal(t, "https://api.openai.com/v1", cfg.BaseURL)
		assert.Equal(t, "gpt-4o", cfg.Model)
	})

	t.Run("only provider", func(t *testing.T) {
		cfg := DefaultConfig()
		require.NoError(t, cfg.Validate())
		assert.Equal(t, "test-cheaper-key", cfg.APIKey)
		assert.Equal(t, "https://api.cheaperinference.com/v1", cfg.BaseURL)
		assert.Equal(t, "deepseek-v4.1-flash", cfg.Model)
	})

	t.Run("explicit model", func(t *testing.T) {
		t.Setenv("AI_MODEL", "deepseek-v3.1")
		cfg := DefaultConfig()
		assert.Equal(t, "https://api.cheaperinference.com/v1", cfg.BaseURL)
		assert.Equal(t, "deepseek-v3.1", cfg.Model)
	})

	t.Run("canonical base URL with trailing slash", func(t *testing.T) {
		t.Setenv("AI_BASE_URL", "https://api.cheaperinference.com/v1/")
		assert.Equal(t, "deepseek-v4.1-flash", DefaultConfig().Model)
	})

	t.Run("custom base URL and model", func(t *testing.T) {
		t.Setenv("AI_BASE_URL", "https://proxy.example.com/v1")
		t.Setenv("AI_MODEL", "custom-model")
		cfg := DefaultConfig()
		assert.Equal(t, "test-cheaper-key", cfg.APIKey)
		assert.Equal(t, "https://proxy.example.com/v1", cfg.BaseURL)
		assert.Equal(t, "custom-model", cfg.Model)
	})

	t.Run("custom base URL without explicit model", func(t *testing.T) {
		t.Setenv("AI_BASE_URL", "https://proxy.example.com/v1")
		cfg := DefaultConfig()
		assert.Equal(t, "test-cheaper-key", cfg.APIKey)
		assert.Equal(t, "https://proxy.example.com/v1", cfg.BaseURL)
		assert.Equal(t, "gpt-4o", cfg.Model)
	})

	t.Run("provider precedence", func(t *testing.T) {
		for _, tc := range []struct {
			env, base, model string
		}{
			{"OPENAI_API_KEY", "https://api.openai.com/v1", "gpt-4o"},
			{"INFRON_API_KEY", defaultInfronBaseURL, "gpt-4o"},
			{"IONET_API_KEY", defaultIonetBaseURL, defaultIonetModel},
			{"RUNCRATE_API_KEY", defaultRuncrateBaseURL, defaultRuncrateModel},
			{"CLOUDGPU_API_KEY", defaultCloudGPUBaseURL, defaultCloudGPUModel},
			{"OPENROUTER_API_KEY", "https://openrouter.ai/api/v1", "gpt-4o"},
		} {
			t.Run(tc.env, func(t *testing.T) {
				t.Setenv(tc.env, "existing-provider-key")
				cfg := DefaultConfig()
				assert.Equal(t, "existing-provider-key", cfg.APIKey)
				assert.Equal(t, tc.base, cfg.BaseURL)
				assert.Equal(t, tc.model, cfg.Model)
			})
		}
	})
}

func TestCheaperInferenceDefaultClientRequest(t *testing.T) {
	clearProviderEnv(t)
	t.Setenv("CHEAPERINFERENCE_API_KEY", "test-cheaper-key")
	transport := &roundTripFunc{fn: func(req *http.Request) (*http.Response, error) {
		assert.Equal(t, "https://api.cheaperinference.com/v1/chat/completions", req.URL.String())
		assert.Equal(t, "Bearer test-cheaper-key", req.Header.Get("Authorization"))
		var body struct {
			Model string `json:"model"`
		}
		require.NoError(t, json.NewDecoder(req.Body).Decode(&body))
		assert.Equal(t, "deepseek-v4.1-flash", body.Model)
		return testCompletionResponse(), nil
	}}
	client, err := NewClient(nil, WithTransport(transport))
	require.NoError(t, err)
	response, err := client.Complete(context.Background(), "hello")
	require.NoError(t, err)
	assert.Equal(t, "ok", response.Text())
}
