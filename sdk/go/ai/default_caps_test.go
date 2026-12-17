package ai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// wireBody is the subset of the chat-completion request body that these tests
// inspect. A non-nil MaxTokens means the value reached the wire as max_tokens
// (the present-but-zero case is what pins the uncapped default behavior).
type wireBody struct {
	MaxTokens *int `json:"max_tokens"`
}

// newCapturingClient builds a client from cfg backed by a capture transport,
// so the body of the next Complete call is decoded into wire without any
// network access. BaseURL must be a non-vouched host (e.g. api.example.com)
// so the max_completion_tokens rewrite never rewrites max_tokens.
func newCapturingClient(t *testing.T, cfg *Config) (*Client, *wireBody) {
	t.Helper()
	wire := &wireBody{}
	transport := &roundTripFunc{fn: func(req *http.Request) (*http.Response, error) {
		b, err := io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(b, wire); err != nil {
			return nil, err
		}
		return testCompletionResponse(), nil
	}}
	client, err := NewClient(cfg, WithTransport(transport))
	require.NoError(t, err)
	return client, wire
}

// A partial config with ApplyDefaultCaps set gets the SDK's default caps:
// the client's MaxTokens and Timeout are filled from the defaults, the HTTP
// client timeout follows, the completion request carries max_tokens=4096 on
// the wire, and the caller's struct is not mutated.
func TestApplyDefaultCaps_FillsZeroCaps(t *testing.T) {
	cfg := &Config{
		APIKey:           "test-key",
		BaseURL:          "https://api.example.com/v1",
		Model:            "gpt-4o",
		ApplyDefaultCaps: true,
	}

	client, wire := newCapturingClient(t, cfg)

	assert.Equal(t, defaultMaxTokens, client.config.MaxTokens)
	assert.Equal(t, defaultTimeout, client.config.Timeout)
	assert.Equal(t, defaultTimeout, client.httpClient.Timeout)

	// The merge happens on a copy: the caller's struct keeps its zeros.
	assert.Zero(t, cfg.MaxTokens)
	assert.Zero(t, cfg.Timeout)

	_, err := client.Complete(context.Background(), "hello")
	require.NoError(t, err)

	require.NotNil(t, wire.MaxTokens, "max_tokens must be present on the wire")
	assert.Equal(t, defaultMaxTokens, *wire.MaxTokens)
}

// Explicit nonzero caps are always honored; ApplyDefaultCaps fills only the
// zero-valued caps, in either combination.
func TestApplyDefaultCaps_HonorsExplicitCaps(t *testing.T) {
	tests := []struct {
		name        string
		maxTokens   int
		timeout     time.Duration
		wantTokens  int
		wantTimeout time.Duration
	}{
		{"both explicit", 500, 5 * time.Second, 500, 5 * time.Second},
		{"only max tokens explicit", 500, 0, 500, defaultTimeout},
		{"only timeout explicit", 0, 5 * time.Second, defaultMaxTokens, 5 * time.Second},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := &Config{
				APIKey:           "test-key",
				BaseURL:          "https://api.example.com/v1",
				Model:            "gpt-4o",
				MaxTokens:        tt.maxTokens,
				Timeout:          tt.timeout,
				ApplyDefaultCaps: true,
			}

			client, wire := newCapturingClient(t, cfg)

			assert.Equal(t, tt.wantTokens, client.config.MaxTokens)
			assert.Equal(t, tt.wantTimeout, client.config.Timeout)
			assert.Equal(t, tt.wantTimeout, client.httpClient.Timeout)

			_, err := client.Complete(context.Background(), "hello")
			require.NoError(t, err)

			require.NotNil(t, wire.MaxTokens, "max_tokens must be present on the wire")
			assert.Equal(t, tt.wantTokens, *wire.MaxTokens)
		})
	}
}

// Without the flag, a partial config keeps its current behavior exactly:
// zero caps stay zero, the HTTP client has no timeout, and max_tokens=0 goes
// on the wire. This pins the withdrawn #1187 regression: defaults must not
// apply to partial configs unless explicitly opted in.
func TestPartialConfig_WithoutFlag_Unchanged(t *testing.T) {
	cfg := &Config{
		APIKey:  "test-key",
		BaseURL: "https://api.example.com/v1",
		Model:   "gpt-4o",
	}

	client, wire := newCapturingClient(t, cfg)

	assert.Zero(t, client.config.MaxTokens)
	assert.Zero(t, client.config.Timeout)
	assert.Zero(t, client.httpClient.Timeout)

	_, err := client.Complete(context.Background(), "hello")
	require.NoError(t, err)

	require.NotNil(t, wire.MaxTokens, "max_tokens must be present on the wire")
	assert.Zero(t, *wire.MaxTokens)
}

// A per-call WithMaxTokens still wins over the client-level capped default,
// and a call without an override still uses the client-level cap.
func TestApplyDefaultCaps_RequestOverrideWins(t *testing.T) {
	cfg := &Config{
		APIKey:           "test-key",
		BaseURL:          "https://api.example.com/v1",
		Model:            "gpt-4o",
		ApplyDefaultCaps: true,
	}

	client, wire := newCapturingClient(t, cfg)

	_, err := client.Complete(context.Background(), "hello", WithMaxTokens(10))
	require.NoError(t, err)
	require.NotNil(t, wire.MaxTokens, "max_tokens must be present on the wire")
	assert.Equal(t, 10, *wire.MaxTokens)

	_, err = client.Complete(context.Background(), "hello")
	require.NoError(t, err)
	require.NotNil(t, wire.MaxTokens, "max_tokens must be present on the wire")
	assert.Equal(t, defaultMaxTokens, *wire.MaxTokens)
}
