package harness

import (
	"context"
	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSystemPromptIsPrependedToPrompt(t *testing.T) {
	testSystemPrompt(t, Options{SystemPrompt: "Be terse."}, "Be terse.\n\nTask:\nhello")
}

func TestEmptySystemPromptPreservesPrompt(t *testing.T) {
	testSystemPrompt(t, Options{SystemPrompt: ""}, "hello")
}

func testSystemPrompt(t *testing.T, opts Options, want string) {
	t.Helper()

	t.Run("codex", func(t *testing.T) {
		var got string
		p := NewCodexProvider("codex")
		p.runCLI = func(_ context.Context, _ []string, _ map[string]string, _ string, _ int, stdin []byte) (*CLIResult, error) {
			got = string(stdin)
			return &CLIResult{}, nil
		}
		_, err := p.Execute(context.Background(), "hello", opts)
		require.NoError(t, err)
		assert.Equal(t, want, got)
	})

	t.Run("cursor", func(t *testing.T) {
		var got string
		p := NewCursorProvider("agent")
		p.runCLI = func(_ context.Context, cmd []string, _ map[string]string, _ string, _ int) (*CLIResult, error) {
			got = cmd[len(cmd)-1]
			return &CLIResult{}, nil
		}
		_, err := p.Execute(context.Background(), "hello", opts)
		require.NoError(t, err)
		assert.Equal(t, want, got)
	})

	t.Run("gemini", func(t *testing.T) {
		if runtime.GOOS == "windows" {
			t.Skip("shell fixture requires POSIX")
		}
		script := writeTestScript(t, t.TempDir(), "gemini", "#!/bin/sh\nprintf '%s' \"$2\"\n")
		raw, err := NewGeminiProvider(script).Execute(context.Background(), "hello", opts)
		require.NoError(t, err)
		assert.Equal(t, want, raw.Result)
	})
}

// gemini and cursor take the prompt as a CLI argument and reject one that starts
// with "-" as an unknown option, so a markdown-bullet system prompt (or a task
// like "- fix it") must reach them as a plain value. codex reads stdin and is
// unaffected.
func TestDashLeadingPromptIsNotReadAsAnOption(t *testing.T) {
	const want = "\n- Be terse.\n\nTask:\nhello"
	opts := Options{SystemPrompt: "- Be terse."}

	t.Run("cursor", func(t *testing.T) {
		var got string
		p := NewCursorProvider("agent")
		p.runCLI = func(_ context.Context, cmd []string, _ map[string]string, _ string, _ int) (*CLIResult, error) {
			got = cmd[len(cmd)-1]
			return &CLIResult{}, nil
		}
		_, err := p.Execute(context.Background(), "hello", opts)
		require.NoError(t, err)
		assert.Equal(t, want, got)

		_, err = p.Execute(context.Background(), "- fix it", Options{})
		require.NoError(t, err)
		assert.Equal(t, "\n- fix it", got)
	})

	t.Run("gemini", func(t *testing.T) {
		if runtime.GOOS == "windows" {
			t.Skip("shell fixture requires POSIX")
		}
		// Bracket the argument: the provider trims the CLI's stdout, which
		// would hide a leading newline.
		script := writeTestScript(t, t.TempDir(), "gemini", "#!/bin/sh\nprintf '<%s>' \"$2\"\n")
		raw, err := NewGeminiProvider(script).Execute(context.Background(), "hello", opts)
		require.NoError(t, err)
		assert.Equal(t, "<"+want+">", raw.Result)
	})
}
