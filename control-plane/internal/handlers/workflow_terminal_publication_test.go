package handlers

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

// The workflow handler's existing error-path stub embeds a nil StorageProvider.
// Supply the two lookups used by the execution event publisher.
func (s *workflowEventStoreStub) GetExecutionEventBus() *events.ExecutionEventBus { return nil }

func (s *workflowEventStoreStub) GetWorkflowExecution(context.Context, string) (*types.WorkflowExecution, error) {
	return s.workflow, nil
}

func TestTerminalPublicationOccursOnceAcrossBothCallbacks(t *testing.T) {
	const (
		workflow        = "/api/v1/workflow/executions/events"
		callback        = "/api/v1/executions/exec-sync/status"
		failAllAttempts = 10
	)
	for _, tc := range []struct {
		name               string
		status             string
		want               events.ExecutionEventType
		first              string
		projectionFailures int
	}{
		{"workflow first", "succeeded", events.ExecutionCompleted, workflow, 0},
		{"status first", "succeeded", events.ExecutionCompleted, callback, 0},
		{"concurrent delivery", "succeeded", events.ExecutionCompleted, "", 0},
		{"workflow reports failure", "failed", events.ExecutionFailed, workflow, 0},
		{"workflow reports cancellation", "cancelled", events.ExecutionUpdated, workflow, 0},
		{"projection succeeds on retry", "succeeded", events.ExecutionCompleted, workflow, 1},
		{"projection retries exhausted after commit", "succeeded", events.ExecutionCompleted, workflow, failAllAttempts},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store := &projectionFailureStore{testExecutionStorage: newTestExecutionStorage(nil)}
			router := gin.New()
			router.POST(workflow, WorkflowExecutionEventHandler(store))
			router.POST("/api/v1/executions/:execution_id/status", UpdateExecutionStatusHandler(store, services.NopPayloadStore{}, nil, time.Second))
			post := func(path, status string) *httptest.ResponseRecorder {
				body := `{"execution_id":"exec-sync","status":"` + status + `"}`
				req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
				req.Header.Set("Content-Type", "application/json")
				resp := httptest.NewRecorder()
				router.ServeHTTP(resp, req)
				return resp
			}
			require.Equal(t, http.StatusOK, post(workflow, "running").Code)
			store.updateFailures = tc.projectionFailures
			bus := store.GetExecutionEventBus()
			ch := bus.Subscribe(t.Name())
			defer bus.Unsubscribe(t.Name())

			checkEvent := func() {
				t.Helper()
				select {
				case event := <-ch:
					require.Equal(t, tc.want, event.Type)
					require.Equal(t, "exec-sync", event.ExecutionID)
					require.Equal(t, tc.status, event.Status)
				case <-time.After(time.Second):
					t.Fatal("missing terminal execution event")
				}
			}

			switch tc.first {
			case workflow:
				wf := post(workflow, tc.status)
				if tc.projectionFailures == failAllAttempts {
					require.Equal(t, http.StatusInternalServerError, wf.Code, wf.Body.String())
					row, err := store.GetExecutionRecord(t.Context(), "exec-sync")
					require.NoError(t, err)
					require.NotNil(t, row)
					require.Equal(t, tc.status, row.Status)
				} else {
					require.Equal(t, http.StatusOK, wf.Code, wf.Body.String())
				}
				checkEvent()
				require.Equal(t, http.StatusOK, post(callback, tc.status).Code)
			case callback:
				require.Equal(t, http.StatusOK, post(callback, tc.status).Code)
				checkEvent()
				require.Equal(t, http.StatusOK, post(workflow, tc.status).Code)
			default:
				var wf, status *httptest.ResponseRecorder
				var wg sync.WaitGroup
				start := make(chan struct{})
				wg.Go(func() {
					<-start
					wf = post(workflow, tc.status)
				})
				wg.Go(func() {
					<-start
					status = post(callback, tc.status)
				})
				close(start)
				wg.Wait()
				require.Equal(t, http.StatusOK, wf.Code, wf.Body.String())
				require.Equal(t, http.StatusOK, status.Code, status.Body.String())
				checkEvent()
			}
			// Both handlers publish synchronously, so any duplicate is now buffered.
			require.Empty(t, ch, "duplicate execution event")
		})
	}
}
