package services

import (
	"context"
	"errors"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

type tagApprovalRaceStorage struct {
	storage.StorageProvider
	armDelay atomic.Bool
	entered  chan struct{}
	release  chan struct{}
}

func (s *tagApprovalRaceStorage) GetAgent(ctx context.Context, id string) (*types.AgentNode, error) {
	node, err := s.StorageProvider.GetAgent(ctx, id)
	if err == nil && s.armDelay.CompareAndSwap(true, false) {
		close(s.entered)
		<-s.release
	}
	return node, err
}

func (s *tagApprovalRaceStorage) UpdateAgentLocked(
	ctx context.Context,
	id, version string,
	fn func(existing *types.AgentNode) (*types.AgentNode, error),
) error {
	return s.StorageProvider.UpdateAgentLocked(ctx, id, version, func(existing *types.AgentNode) (*types.AgentNode, error) {
		if s.armDelay.CompareAndSwap(true, false) {
			close(s.entered)
			<-s.release
		}
		return fn(existing)
	})
}

type statusUpdateRevokeHookStorage struct {
	storage.StorageProvider
	onUpdateAgentHealth func(ctx context.Context, id string, status types.HealthStatus) error
}

func (s *statusUpdateRevokeHookStorage) UpdateAgentHealth(ctx context.Context, id string, status types.HealthStatus) error {
	if s.onUpdateAgentHealth != nil {
		if err := s.onUpdateAgentHealth(ctx, id, status); err != nil {
			return err
		}
	}
	return s.StorageProvider.UpdateAgentHealth(ctx, id, status)
}

func TestStatusManager_HealthUpdateRacingAdminRevokeLeavesAgentPending(t *testing.T) {
	ctx := context.Background()
	tempDir := t.TempDir()

	ls := storage.NewLocalStorage(storage.LocalStorageConfig{})
	require.NoError(t, ls.Initialize(ctx, storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tempDir, "status-race.db"),
			KVStorePath:  filepath.Join(tempDir, "status-race.bolt"),
		},
	}))
	t.Cleanup(func() { _ = ls.Close(ctx) })

	now := time.Now().UTC()
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "agent-status-race",
		Version:         "1.0.0",
		TeamID:          "default",
		BaseURL:         "http://127.0.0.1:9402",
		DeploymentType:  "long_running",
		LifecycleStatus: types.AgentStatusReady,
		HealthStatus:    types.HealthStatusActive,
		ApprovedTags:    []string{"finance"},
		RegisteredAt:    now,
		LastHeartbeat:   now,
	}))

	tagSvc := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, ls)

	var armRevoke atomic.Bool
	var revokeTriggered atomic.Bool
	wrapped := &statusUpdateRevokeHookStorage{
		StorageProvider: ls,
		onUpdateAgentHealth: func(callCtx context.Context, id string, _ types.HealthStatus) error {
			// Inject admin revoke after StatusManager's GetAgent check and immediately
			// before persistStatus calls UpdateAgentLifecycleStatus(..., ready).
			if id == "agent-status-race" && armRevoke.CompareAndSwap(true, false) {
				revokeTriggered.Store(true)
				return tagSvc.RevokeAgentTags(callCtx, id, "admin", "revoke racing status update")
			}
			return nil
		},
	}

	sm := NewStatusManager(wrapped, StatusManagerConfig{}, nil, nil)
	activeState := types.AgentStateActive
	readyLifecycle := types.AgentStatusReady
	armRevoke.Store(true)

	require.NoError(t, sm.UpdateAgentStatus(ctx, "agent-status-race", &types.AgentStatusUpdate{
		State:           &activeState,
		LifecycleStatus: &readyLifecycle,
		Source:          types.StatusSourceHealthCheck,
		Reason:          "health check succeeded",
		Version:         "1.0.0",
	}))
	require.True(t, revokeTriggered.Load(), "hook must inject admin revoke before lifecycle status write")

	stored, err := ls.GetAgent(ctx, "agent-status-race")
	require.NoError(t, err)
	require.Equal(t, types.AgentStatusPendingApproval, stored.LifecycleStatus, "racing health/status update must not move agent out of pending_approval")
	require.Empty(t, stored.ApprovedTags)
}

func TestTagApprovalService_ConcurrentApproveAndRejectSerialized(t *testing.T) {
	ctx := context.Background()
	tempDir := t.TempDir()

	t.Setenv("AGENTFIELD_SQLITE_MAX_OPEN_CONNS", "2")
	ls := storage.NewLocalStorage(storage.LocalStorageConfig{})
	require.NoError(t, ls.Initialize(ctx, storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tempDir, "test.db"),
			KVStorePath:  filepath.Join(tempDir, "test.bolt"),
		},
	}))
	t.Cleanup(func() { _ = ls.Close(ctx) })

	now := time.Now().UTC()
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "agent-race",
		Version:         "1.0.0",
		TeamID:          "default",
		BaseURL:         "http://127.0.0.1:9401",
		DeploymentType:  "long_running",
		LifecycleStatus: types.AgentStatusPendingApproval,
		HealthStatus:    types.HealthStatusUnknown,
		ProposedTags:    []string{"finance"},
		RegisteredAt:    now,
		LastHeartbeat:   now,
	}))

	wrapped := &tagApprovalRaceStorage{
		StorageProvider: ls,
		entered:         make(chan struct{}),
		release:         make(chan struct{}),
	}
	wrapped.armDelay.Store(true)

	svc := NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, wrapped)

	approveDone := make(chan error, 1)
	go func() {
		approveDone <- svc.ApproveAgentTags(ctx, "agent-race", []string{"finance"}, "admin-a")
	}()

	<-wrapped.entered

	rejectDone := make(chan error, 1)
	go func() {
		rejectDone <- svc.RejectAgentTags(ctx, "agent-race", "admin-b", "policy violation")
	}()

	time.Sleep(150 * time.Millisecond)
	close(wrapped.release)

	approveErr := <-approveDone
	rejectErr := <-rejectDone

	// Exactly one state transition from pending_approval may succeed; the other
	// must observe the committed row and fail with ErrNotPendingApproval.
	require.NoError(t, approveErr, "first transition holding the lock should commit")
	require.True(t, errors.Is(rejectErr, ErrNotPendingApproval), "second transition must fail with ErrNotPendingApproval, got: %v", rejectErr)

	final, err := ls.GetAgent(ctx, "agent-race")
	require.NoError(t, err)
	require.Equal(t, types.AgentStatusStarting, final.LifecycleStatus)
	require.Equal(t, []string{"finance"}, final.ApprovedTags)
}
