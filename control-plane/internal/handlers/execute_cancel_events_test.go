package handlers

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/internal/events"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func TestCancellationAPIsPublishToStorageAndGlobalBuses(t *testing.T) {
	for _, tree := range []bool{false, true} {
		name := "execution"
		if tree {
			name = "tree"
		}
		t.Run(name, func(t *testing.T) {
			store, ctx := setupTestStorage(t)
			require.NoError(t, store.CreateExecutionRecord(ctx, &types.Execution{
				ExecutionID: "cancel-me", RunID: "run", AgentNodeID: "worker",
				InstanceID: "boot-1", Status: types.ExecutionStatusRunning,
			}))
			scoped := store.GetExecutionEventBus()
			localEvents := scoped.Subscribe(t.Name())
			defer scoped.Unsubscribe(t.Name())
			globalEvents := events.GlobalExecutionEventBus.Subscribe(t.Name())
			defer events.GlobalExecutionEventBus.Unsubscribe(t.Name())
			g := gin.New()
			path := "/cancel/cancel-me"
			if tree {
				g.POST("/cancel/:workflowId", CancelWorkflowTreeHandler(store))
				path = "/cancel/run"
			} else {
				g.POST("/cancel/:execution_id", CancelExecutionHandler(store))
			}
			w := httptest.NewRecorder()
			g.ServeHTTP(w, httptest.NewRequest(http.MethodPost, path, strings.NewReader(`{"reason":"stop build"}`)))
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			for _, ch := range []chan events.ExecutionEvent{localEvents, globalEvents} {
				var cancellations []events.ExecutionEvent
				for len(ch) > 0 {
					ev := <-ch
					if ev.Type == events.ExecutionCancelledEvent {
						cancellations = append(cancellations, ev)
					}
				}
				require.Len(t, cancellations, 1)
				ev := cancellations[0]
				require.Equal(t, "cancel-me", ev.ExecutionID)
				require.Equal(t, "worker", ev.AgentNodeID)
				require.Equal(t, types.ExecutionStatusCancelled, ev.Status)
				require.Equal(t, "stop build", ev.Data.(map[string]interface{})["reason"])
			}
		})
	}
}

func TestCancellationWithSharedGlobalBusPublishesOnce(t *testing.T) {
	store := newCancelHandlerStorage()
	store.eventBus = events.GlobalExecutionEventBus
	ch := events.GlobalExecutionEventBus.Subscribe(t.Name())
	defer events.GlobalExecutionEventBus.Unsubscribe(t.Name())
	publishExecutionCancelled(store, &types.Execution{ExecutionID: "cancel-me"}, nil)
	require.Len(t, ch, 1)
}
