package handlers

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/nodelink"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func TestAssignFailuresAnswerRetryableOrConflict(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ctx := context.Background()
	h := &nodelink.Hub{Sweep: time.Hour}
	t.Cleanup(h.Close)
	require.NoError(t, h.RegisterInstance(ctx, &types.AgentNode{ID: "worker", InstanceID: "boot", Version: "1"}))
	_, _, err := h.AssignExecution(ctx, &types.Execution{ExecutionID: "x", AgentNodeID: "worker"})
	require.Error(t, err)
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	writeExecutionError(c, err)
	require.Equal(t, http.StatusServiceUnavailable, w.Code)

	w = httptest.NewRecorder()
	c, _ = gin.CreateTestContext(w)
	writeExecutionError(c, &nodelink.PipeError{Code: http.StatusConflict, Words: "node instance lost: boot"})
	require.Equal(t, http.StatusConflict, w.Code)
}

func TestInstanceRegistrationLockIsPerNode(t *testing.T) {
	unlockA := lockInstanceRegistration("a")
	done := make(chan struct{})
	go func() { unlock := lockInstanceRegistration("b"); unlock(); close(done) }()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("another node's registration waited on node a")
	}
	unlockA()
	unlockA() // releasing twice is harmless
	unlock := lockInstanceRegistration("a")
	unlock()
}
