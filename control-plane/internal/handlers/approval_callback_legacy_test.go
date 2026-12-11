package handlers

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestApprovalCallbackWithoutInstanceRoutingUsesOriginalURL(t *testing.T) {
	store := newTestExecutionStorage(&types.AgentNode{ID: "worker"})
	require.NoError(t, store.CreateExecutionRecord(context.Background(), &types.Execution{
		ExecutionID: "legacy-exec", AgentNodeID: "worker",
	}))
	services.SetWebhookAllowedHosts([]string{"127.0.0.1"})
	t.Cleanup(func() { services.SetWebhookAllowedHosts(nil) })

	for _, tc := range []struct {
		name string
		ctrl *webhookApprovalController
		exec string
	}{
		{"no store", &webhookApprovalController{}, "legacy-exec"},
		{"no execution record", &webhookApprovalController{store: store}, "missing-exec"},
		{"no instance assignment", &webhookApprovalController{store: store}, "legacy-exec"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			headers := make(chan http.Header, 1)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				headers <- r.Header.Clone()
				w.WriteHeader(http.StatusOK)
			}))
			defer server.Close()
			retry, message := tc.ctrl.attemptApprovalCallback(approvalCallback{
				url: server.URL + "/webhooks/approval", executionID: tc.exec,
			}, []byte(`{"decision":"approved"}`))
			require.False(t, retry)
			require.Empty(t, message)
			got := <-headers
			require.Equal(t, tc.exec, got.Get("X-Execution-ID"))
			require.Empty(t, got.Get("X-Agent-Instance-ID"))
		})
	}
}
