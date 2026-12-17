package services

import (
	"sync"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestExecutionVC_Idempotency_SequentialAndConcurrent(t *testing.T) {
	vcService, didService, provider, ctx := setupVCTestEnvironment(t)

	regResp, err := didService.RegisterAgent(&types.DIDRegistrationRequest{
		AgentNodeID: "agent-idem",
		Reasoners:   []types.ReasonerDefinition{{ID: "work"}},
		Skills:      []types.SkillDefinition{{ID: "helper"}},
	})
	require.NoError(t, err)
	require.True(t, regResp.Success)

	agentDID := regResp.IdentityPackage.AgentDID.DID
	callerDID := regResp.IdentityPackage.ReasonerDIDs["work"].DID
	targetDID := regResp.IdentityPackage.SkillDIDs["helper"].DID

	t.Run("SDK posts first then control plane issues produces one receipt", func(t *testing.T) {
		execID := "exec-idem-sdk-first"
		sdkCtx := &types.ExecutionContext{
			ExecutionID:  execID,
			WorkflowID:   "wf-idem-1",
			SessionID:    "sess-1",
			CallerDID:    callerDID,
			TargetDID:    targetDID,
			AgentNodeDID: agentDID,
			Timestamp:    time.Now().UTC(),
		}
		first, err := vcService.GenerateExecutionVC(sdkCtx, []byte(`{"in":1}`), []byte(`{"out":1}`), string(types.ExecutionStatusSucceeded), nil, 25)
		require.NoError(t, err)
		require.NotNil(t, first)

		cpCtx := &types.ExecutionContext{
			ExecutionID:  execID,
			WorkflowID:   "wf-idem-1",
			SessionID:    "sess-1",
			CallerDID:    callerDID,
			TargetDID:    agentDID, // even with a different target DID, same execution_id must return the stored VC
			AgentNodeDID: agentDID,
			Timestamp:    time.Now().UTC(),
		}
		second, err := vcService.GenerateExecutionVC(cpCtx, []byte(`{"in":1}`), []byte(`{"out":1}`), string(types.ExecutionStatusSucceeded), nil, 30)
		require.NoError(t, err)
		require.NotNil(t, second)
		require.Equal(t, first.VCID, second.VCID, "second call for same execution_id must return the stored receipt")

		stored, err := provider.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &execID})
		require.NoError(t, err)
		require.Len(t, stored, 1, "must persist exactly one receipt for execution_id")
	})

	t.Run("control plane issues first then SDK posts produces one receipt", func(t *testing.T) {
		execID := "exec-idem-cp-first"
		cpCtx := &types.ExecutionContext{
			ExecutionID:  execID,
			WorkflowID:   "wf-idem-2",
			SessionID:    "sess-2",
			CallerDID:    callerDID,
			TargetDID:    targetDID,
			AgentNodeDID: agentDID,
			Timestamp:    time.Now().UTC(),
		}
		first, err := vcService.GenerateExecutionVC(cpCtx, []byte(`{"in":2}`), []byte(`{"out":2}`), string(types.ExecutionStatusSucceeded), nil, 15)
		require.NoError(t, err)
		require.NotNil(t, first)

		sdkCtx := &types.ExecutionContext{
			ExecutionID:  execID,
			WorkflowID:   "wf-idem-2",
			SessionID:    "sess-2",
			CallerDID:    callerDID,
			TargetDID:    "",
			AgentNodeDID: agentDID,
			Timestamp:    time.Now().UTC(),
		}
		second, err := vcService.GenerateExecutionVC(sdkCtx, []byte(`{"in":2}`), []byte(`{"out":2}`), string(types.ExecutionStatusSucceeded), nil, 15)
		require.NoError(t, err)
		require.NotNil(t, second)
		require.Equal(t, first.VCID, second.VCID, "SDK call after control plane issue must return the existing receipt")

		stored, err := provider.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &execID})
		require.NoError(t, err)
		require.Len(t, stored, 1, "must persist exactly one receipt for execution_id")
	})

	t.Run("concurrent pair produces one receipt", func(t *testing.T) {
		execID := "exec-idem-concurrent"
		start := make(chan struct{})
		results := make([]*types.ExecutionVC, 2)
		errs := make([]error, 2)

		var wg sync.WaitGroup
		for i := 0; i < 2; i++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				tDID := targetDID
				if idx == 1 {
					tDID = agentDID
				}
				execCtx := &types.ExecutionContext{
					ExecutionID:  execID,
					WorkflowID:   "wf-idem-concurrent",
					SessionID:    "sess-c",
					CallerDID:    callerDID,
					TargetDID:    tDID,
					AgentNodeDID: agentDID,
					Timestamp:    time.Now().UTC(),
				}
				<-start
				results[idx], errs[idx] = vcService.GenerateExecutionVC(execCtx, []byte(`{"in":"race"}`), []byte(`{"out":"race"}`), string(types.ExecutionStatusSucceeded), nil, 10)
			}(i)
		}
		close(start)
		wg.Wait()

		require.NoError(t, errs[0])
		require.NoError(t, errs[1])
		require.NotNil(t, results[0])
		require.NotNil(t, results[1])
		require.Equal(t, results[0].VCID, results[1].VCID, "concurrent issuers must agree on the single stored receipt")

		stored, err := provider.ListExecutionVCs(ctx, types.VCFilters{ExecutionID: &execID})
		require.NoError(t, err)
		require.Len(t, stored, 1, "concurrent pair must produce exactly one stored receipt")
	})
}
