package storage

import (
	"context"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestNodeInstancePoolsPersistSeparatelyAndReadBoundedStatuses(t *testing.T) {
	ls, ctx := setupTestLocalStorage(t)
	require.NoError(t, ls.SaveNodeInstancePool(ctx, "worker", `{"instances":{"boot-1":{"ready":true}}}`))
	require.NoError(t, ls.SaveNodeInstancePool(ctx, "other", `{"instances":{}}`))
	require.NoError(t, ls.SaveNodeInstancePool(ctx, "worker", `{"instances":{"boot-2":{"draining":true}}}`))
	rows, err := ls.LoadNodeInstancePools(ctx)
	require.NoError(t, err)
	require.Len(t, rows, 2)
	require.Contains(t, rows["worker"], "boot-2")
	require.NotContains(t, rows["worker"], "boot-1")
	seedRunningWorkflowExecution(t, ls, "instance-exec", "worker", time.Now())
	_, err = ls.UpdateExecutionRecord(ctx, "instance-exec", func(e *types.Execution) (*types.Execution, error) {
		e.Status = types.ExecutionStatusSucceeded
		return e, nil
	})
	require.NoError(t, err)
	// More than one bounded SQL batch, including absent and duplicate IDs.
	ids := make([]string, 514)
	for n := range ids {
		ids[n] = "missing"
	}
	ids[513] = "instance-exec"
	statuses, err := ls.NodeInstanceExecutionStatuses(ctx, ids)
	require.NoError(t, err)
	require.Equal(t, map[string]string{"instance-exec": types.ExecutionStatusSucceeded}, statuses)
}

func TestNodeInstanceStorageReportsAnUnusableContextAndDatabase(t *testing.T) {
	ls, _ := setupTestLocalStorage(t)
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := ls.LoadNodeInstancePools(cancelled)
	require.ErrorContains(t, err, "context cancelled")
	require.ErrorContains(t, ls.SaveNodeInstancePool(cancelled, "worker", "{}"), "context cancelled")
	_, err = ls.NodeInstanceExecutionStatuses(cancelled, []string{"a"})
	require.ErrorContains(t, err, "context cancelled")

	// With the database closed, the query itself fails and each method returns it.
	ctx := context.Background()
	sqlDB, err := ls.gormDB.DB()
	require.NoError(t, err)
	require.NoError(t, sqlDB.Close())
	_, err = ls.LoadNodeInstancePools(ctx)
	require.Error(t, err)
	require.Error(t, ls.SaveNodeInstancePool(ctx, "worker", "{}"))
	_, err = ls.NodeInstanceExecutionStatuses(ctx, []string{"a"})
	require.Error(t, err)
}

func TestNodeInstanceExecutionStatusesWithNoIDsIsEmpty(t *testing.T) {
	ls, ctx := setupTestLocalStorage(t)
	statuses, err := ls.NodeInstanceExecutionStatuses(ctx, nil)
	require.NoError(t, err)
	require.Empty(t, statuses)
}
