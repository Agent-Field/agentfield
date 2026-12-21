package floo

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"time"
)

// Config points the client at the remote Floo MCP server. The API key is
// the user's Floo API key (env var FLOO_KEY in the node config), sent as
// Authorization: Bearer, as documented at
// https://getfloo.com/docs/guides/mcp.
type Config struct {
	MCPURL         string
	APIKey         string
	TimeoutSeconds int
	HTTPClient     *http.Client
}

type Client struct {
	cfg        Config
	httpClient *http.Client
	nextID     atomic.Int64
}

func NewClient(cfg Config) (*Client, error) {
	cfg.MCPURL = strings.TrimSpace(cfg.MCPURL)
	if cfg.MCPURL == "" {
		cfg.MCPURL = "https://api.getfloo.com/mcp"
	}
	if strings.TrimSpace(cfg.APIKey) == "" {
		return nil, errors.New("floo API key is required (FLOO_KEY)")
	}
	if cfg.TimeoutSeconds <= 0 {
		cfg.TimeoutSeconds = 30
	}
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: time.Duration(cfg.TimeoutSeconds) * time.Second}
	}
	return &Client{cfg: cfg, httpClient: httpClient}, nil
}

func (c *Client) Health(ctx context.Context) (any, error) {
	return c.ListTools(ctx)
}

func (c *Client) ListTools(ctx context.Context) (any, error) {
	return c.rpc(ctx, "tools/list", map[string]any{})
}

func (c *Client) CallTool(ctx context.Context, name string, arguments map[string]any) (any, error) {
	if strings.TrimSpace(name) == "" {
		return nil, errors.New("name is required")
	}
	if arguments == nil {
		arguments = map[string]any{}
	}
	return c.rpc(ctx, "tools/call", map[string]any{"name": name, "arguments": arguments})
}

type rpcRequest struct {
	JSONRPC string         `json:"jsonrpc"`
	ID      int64          `json:"id"`
	Method  string         `json:"method"`
	Params  map[string]any `json:"params"`
}

type rpcResponse struct {
	Result json.RawMessage `json:"result"`
	Error  *struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func (c *Client) rpc(ctx context.Context, method string, params map[string]any) (any, error) {
	payload, err := json.Marshal(rpcRequest{JSONRPC: "2.0", ID: c.nextID.Add(1), Method: method, Params: params})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.cfg.MCPURL, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+c.cfg.APIKey)
	req.Header.Set("Accept", "application/json, text/event-stream")
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("floo MCP status %d: %s", resp.StatusCode, strings.TrimSpace(string(data)))
	}
	// Streamable HTTP servers may answer with a JSON body or an SSE stream
	// whose data: lines carry the JSON-RPC response.
	body := extractJSONRPC(data)
	var out rpcResponse
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, err
	}
	if out.Error != nil {
		return nil, fmt.Errorf("floo MCP error %d: %s", out.Error.Code, out.Error.Message)
	}
	if len(out.Result) == 0 {
		return map[string]any{"ok": true}, nil
	}
	var result any
	if err := json.Unmarshal(out.Result, &result); err != nil {
		return nil, err
	}
	return result, nil
}

func extractJSONRPC(data []byte) []byte {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || trimmed[0] == '{' {
		return trimmed
	}
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "data:") {
			if candidate := strings.TrimSpace(strings.TrimPrefix(line, "data:")); strings.HasPrefix(candidate, "{") {
				return []byte(candidate)
			}
		}
	}
	return trimmed
}
