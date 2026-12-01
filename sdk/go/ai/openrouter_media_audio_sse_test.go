package ai

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestGenerateAudioSSEOptionalSpace(t *testing.T) {
	for _, prefix := range []string{"data: ", "data:"} {
		t.Run(prefix, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprintf(w, "%s{\"choices\":[{\"delta\":{\"content\":\"hello\",\"audio\":{\"data\":\"QUJD\"}}}]}\n\n%s[DONE]\n\n", prefix, prefix)
			}))
			defer srv.Close()
			p := &OpenRouterMediaProvider{APIKey: "local", BaseURL: srv.URL, Client: srv.Client()}
			p.SeedModelMeta("openai/gpt-audio-mini", []string{"text", "audio"}, []string{"text"})
			got, err := p.GenerateAudio(context.Background(), AudioRequest{Text: "hi", Model: "openai/gpt-audio-mini", Format: "pcm16"})
			if err != nil {
				t.Fatal(err)
			}
			if got.Text != "hello" || got.Audio == nil || got.Audio.Data != "QUJD" {
				t.Fatalf("lost SSE output: %+v audio=%+v", got, got.Audio)
			}
		})
	}
}

// An in-band {"error":{...}} SSE event on HTTP 200 is a provider failure.
// Without the check, GenerateAudio skips it (no choices) and returns empty
// or truncated audio.
func TestGenerateAudioInStreamError(t *testing.T) {
	const errEvent = `{"error":{"code":429,"message":"upstream rate limited"}}`
	cases := []struct {
		name string
		body string
	}{
		{
			name: "error only",
			body: "data: " + errEvent + "\n\ndata: [DONE]\n\n",
		},
		{
			name: "error after partial audio",
			body: "data: {\"choices\":[{\"delta\":{\"audio\":{\"data\":\"QUJD\"}}}]}\n\n" +
				"data: " + errEvent + "\n\ndata: [DONE]\n\n",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, tc.body)
			}))
			defer srv.Close()
			p := &OpenRouterMediaProvider{APIKey: "local", BaseURL: srv.URL, Client: srv.Client()}
			p.SeedModelMeta("openai/gpt-audio-mini", []string{"text", "audio"}, []string{"text"})
			got, err := p.GenerateAudio(context.Background(), AudioRequest{
				Text: "hi", Model: "openai/gpt-audio-mini", Format: "pcm16",
			})
			if err == nil {
				t.Fatalf("expected in-stream error, got response %+v", got)
			}
			if !strings.Contains(err.Error(), "upstream rate limited") {
				t.Fatalf("error should carry provider message, got %q", err.Error())
			}
			if !strings.Contains(err.Error(), "429") {
				t.Fatalf("error should carry provider code, got %q", err.Error())
			}
		})
	}
}
