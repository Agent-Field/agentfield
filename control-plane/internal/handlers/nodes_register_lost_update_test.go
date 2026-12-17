package handlers

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type lostUpdateHookStorage struct {
	storage.StorageProvider
	onGetAgent         func(ctx context.Context, id string) (*types.AgentNode, error)
	onGetAgentVersion  func(ctx context.Context, id, version string) (*types.AgentNode, error)
	onGetAgentTagVC    func(ctx context.Context, agentID string) (*types.AgentTagVCRecord, error)
	onGetAgentDID      func(ctx context.Context, agentID string) (*types.AgentDIDInfo, error)
	onRevokeTagVC      func(ctx context.Context, agentID string) error
	afterUpdateCompute func()
}

func (s *lostUpdateHookStorage) GetAgent(ctx context.Context, id string) (*types.AgentNode, error) {
	if s.onGetAgent != nil {
		return s.onGetAgent(ctx, id)
	}
	return s.StorageProvider.GetAgent(ctx, id)
}

func (s *lostUpdateHookStorage) GetAgentVersion(ctx context.Context, id, version string) (*types.AgentNode, error) {
	if s.onGetAgentVersion != nil {
		return s.onGetAgentVersion(ctx, id, version)
	}
	return s.StorageProvider.GetAgentVersion(ctx, id, version)
}

func (s *lostUpdateHookStorage) GetAgentTagVC(ctx context.Context, agentID string) (*types.AgentTagVCRecord, error) {
	if s.onGetAgentTagVC != nil {
		return s.onGetAgentTagVC(ctx, agentID)
	}
	return s.StorageProvider.GetAgentTagVC(ctx, agentID)
}

func (s *lostUpdateHookStorage) GetAgentDID(ctx context.Context, agentID string) (*types.AgentDIDInfo, error) {
	if s.onGetAgentDID != nil {
		return s.onGetAgentDID(ctx, agentID)
	}
	return s.StorageProvider.GetAgentDID(ctx, agentID)
}

func (s *lostUpdateHookStorage) RevokeAgentTagVC(ctx context.Context, agentID string) error {
	if s.onRevokeTagVC != nil {
		return s.onRevokeTagVC(ctx, agentID)
	}
	return s.StorageProvider.RevokeAgentTagVC(ctx, agentID)
}

func (s *lostUpdateHookStorage) UpdateAgentLocked(
	ctx context.Context,
	id, version string,
	fn func(existing *types.AgentNode) (*types.AgentNode, error),
) error {
	return s.StorageProvider.UpdateAgentLocked(ctx, id, version, func(existing *types.AgentNode) (*types.AgentNode, error) {
		out, err := fn(existing)
		if err == nil && out != nil && s.afterUpdateCompute != nil {
			s.afterUpdateCompute()
		}
		return out, err
	})
}

func TestRegisterNodeHandler_LostUpdateAdminRevokeRace(t *testing.T) {
	ctx := context.Background()

	var armRevoke atomic.Bool
	var revokeTriggered atomic.Bool
	var tagSvcRef *services.TagApprovalService

	router, _, tagSvc, verifier, _, _, getAgent, getTagVC := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
		DefaultMode: "manual",
	}, func(base storage.StorageProvider) storage.StorageProvider {
		return &lostUpdateHookStorage{
			StorageProvider: base,
			onGetAgentVersion: func(callCtx context.Context, id, version string) (*types.AgentNode, error) {
				// Fires on the stale empty-version check during versioned registration:
				// pre-fix this sits between GetAgentVersion(id, version) and RegisterAgent;
				// post-fix it runs before UpdateAgentLocked reads the committed row.
				if id == "alpha" && version == "" && armRevoke.CompareAndSwap(true, false) {
					revokeTriggered.Store(true)
					require.NoError(t, tagSvcRef.RevokeAgentTags(callCtx, id, "admin", "concurrent revoke during registration"))
				}
				return base.GetAgentVersion(callCtx, id, version)
			},
		}
	})
	tagSvcRef = tagSvc

	rec := registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9120",
		"version":"1.0.0",
		"proposed_tags":["alpha-role","shared-role"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9120"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role", "shared-role"}, "admin"))

	// Confirm the agent starts approved with an active tag VC.
	vcBefore, err := verifier.VerifyAgentTagVC(ctx, "alpha")
	require.NoError(t, err)
	require.ElementsMatch(t, []string{"alpha-role", "shared-role"}, vcBefore.CredentialSubject.Permissions.Tags)

	// Re-register while injecting an admin revoke in flight.
	armRevoke.Store(true)
	rec = registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9120",
		"version":"1.0.0",
		"proposed_tags":["alpha-role","shared-role"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9120"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	require.True(t, revokeTriggered.Load(), "hook must inject admin revoke during registration")

	node := getAgent()
	assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus, "admin revoke must not be overwritten by registration")
	assert.Empty(t, node.ApprovedTags, "revoked approvals must not be restored by registration")
	assert.False(t, services.IsRegistrationPendingApproval(node), "admin revocation must remain distinct from registration pending state")

	record, err := getTagVC("alpha")
	require.NoError(t, err)
	assert.NotNil(t, record.RevokedAt, "active tag VC must remain revoked after racing registration")
	_, err = verifier.VerifyAgentTagVC(ctx, "alpha")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "revoked")
}

func TestRegisterNodeHandler_LostUpdateAdminApproveRace(t *testing.T) {
	ctx := context.Background()

	var armApprove atomic.Bool
	var approveTriggered atomic.Bool
	var tagSvcRef *services.TagApprovalService

	router, _, tagSvc, verifier, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
		DefaultMode: "manual",
	}, func(base storage.StorageProvider) storage.StorageProvider {
		return &lostUpdateHookStorage{
			StorageProvider: base,
			onGetAgentVersion: func(callCtx context.Context, id, version string) (*types.AgentNode, error) {
				if id == "alpha" && version == "" && armApprove.CompareAndSwap(true, false) {
					approveTriggered.Store(true)
					require.NoError(t, tagSvcRef.ApproveAgentTags(callCtx, id, []string{"alpha-role"}, "alice-admin"))
				}
				return base.GetAgentVersion(callCtx, id, version)
			},
		}
	})
	tagSvcRef = tagSvc

	rec := registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9121",
		"version":"1.0.0",
		"proposed_tags":["alpha-role"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9121"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	require.Equal(t, types.AgentStatusPendingApproval, getAgent().LifecycleStatus)

	// Re-register while injecting an admin approve in flight.
	armApprove.Store(true)
	rec = registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9121",
		"version":"1.0.0",
		"proposed_tags":["alpha-role"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9121"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	require.True(t, approveTriggered.Load(), "hook must inject admin approve during registration")

	node := getAgent()
	assert.Equal(t, types.AgentStatusStarting, node.LifecycleStatus, "admin approval must not be clobbered back to pending_approval")
	assert.Equal(t, []string{"alpha-role"}, node.ApprovedTags, "admin-approved tags must survive racing registration")

	vc, err := verifier.VerifyAgentTagVC(ctx, "alpha")
	require.NoError(t, err, "admin-issued tag VC must remain active")
	assert.Equal(t, []string{"alpha-role"}, vc.CredentialSubject.Permissions.Tags)
	assert.Equal(t, "alice-admin", vc.CredentialSubject.ApprovedBy)
}

func TestRegisterNodeHandler_PostCommitAdminApproveSurvivesVCReconcile(t *testing.T) {
	ctx := context.Background()

	var armApprove atomic.Bool
	var approveTriggered atomic.Bool
	var tagSvcRef *services.TagApprovalService

	router, _, tagSvc, verifier, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
		DefaultMode: "manual",
	}, func(base storage.StorageProvider) storage.StorageProvider {
		return &lostUpdateHookStorage{
			StorageProvider: base,
			onGetAgentTagVC: func(callCtx context.Context, agentID string) (*types.AgentTagVCRecord, error) {
				if agentID == "alpha" && armApprove.CompareAndSwap(true, false) {
					approveTriggered.Store(true)
					require.NoError(t, tagSvcRef.ApproveAgentTags(callCtx, agentID, []string{"alpha-role"}, "bob-admin"))
				}
				return base.GetAgentTagVC(callCtx, agentID)
			},
		}
	})
	tagSvcRef = tagSvc

	rec := registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9122",
		"version":"1.0.0",
		"proposed_tags":["alpha-role"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9122"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	require.Equal(t, types.AgentStatusPendingApproval, getAgent().LifecycleStatus)

	// Admin approval commits after registration wrote pending_approval, right as
	// registration reaches VC reconciliation.
	armApprove.Store(true)
	rec = registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9122",
		"version":"1.0.0",
		"proposed_tags":["alpha-role"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9122"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	require.True(t, approveTriggered.Load(), "hook must inject post-commit admin approval")

	node := getAgent()
	assert.Equal(t, types.AgentStatusStarting, node.LifecycleStatus)
	assert.Equal(t, []string{"alpha-role"}, node.ApprovedTags)

	vc, err := verifier.VerifyAgentTagVC(ctx, "alpha")
	require.NoError(t, err, "stale registration VC reconciliation must not revoke post-commit admin VC")
	assert.Equal(t, []string{"alpha-role"}, vc.CredentialSubject.Permissions.Tags)
	assert.Equal(t, "bob-admin", vc.CredentialSubject.ApprovedBy)
}

func TestRegisterServerlessAgentHandler_LostUpdateAdminRevokeRace(t *testing.T) {
	ctx := context.Background()
	gin.SetMode(gin.TestMode)

	discoveryServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"node_id":"serverless-race",
			"version":"1.0.0",
			"reasoners":[{"id":"r1","input_schema":{"type":"object"},"output_schema":{"type":"object"},"tags":["shared-role"]}],
			"skills":[]
		}`))
	}))
	defer discoveryServer.Close()

	ls, didSvc, didWebSvc := setupHandlerDIDEnv(t)
	didCfg := &config.DIDConfig{
		Enabled:          true,
		Method:           "did:key",
		KeyAlgorithm:     "Ed25519",
		DerivationMethod: "BIP32",
		KeyRotationDays:  90,
		Keystore: config.KeystoreConfig{
			Type: "local",
			Path: filepath.Join(t.TempDir(), "vc-keys"),
		},
	}
	vcSvc := services.NewVCService(didCfg, didSvc, ls)
	require.NoError(t, vcSvc.Initialize())

	tagSvc := services.NewTagApprovalService(config.TagApprovalRulesConfig{DefaultMode: "manual"}, ls)
	tagSvc.SetVCService(vcSvc)

	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "serverless-race",
		Version:         "1.0.0",
		DeploymentType:  "serverless",
		LifecycleStatus: types.AgentStatusReady,
		ApprovedTags:    []string{"shared-role"},
	}))
	require.NoError(t, ls.StoreAgentTagVC(
		ctx,
		"serverless-race",
		"did:key:z6MkServerlessRace",
		"urn:agentfield:agent-tag-vc:serverless-race",
		`{"type":["VerifiableCredential","AgentTagCredential"]}`,
		"sig-race",
		time.Now().UTC(),
		nil,
	))

	var armRevoke atomic.Bool
	var revokeTriggered atomic.Bool
	wrapped := &lostUpdateHookStorage{
		StorageProvider: ls,
		onGetAgent: func(callCtx context.Context, id string) (*types.AgentNode, error) {
			node, err := ls.GetAgent(callCtx, id)
			if id == "serverless-race" && armRevoke.CompareAndSwap(true, false) {
				revokeTriggered.Store(true)
				require.NoError(t, tagSvc.RevokeAgentTags(callCtx, id, "admin", "concurrent serverless revoke"))
			}
			return node, err
		},
	}

	router := gin.New()
	router.POST("/serverless/register", RegisterServerlessAgentHandler(wrapped, nil, didSvc, nil, didWebSvc, []string{"127.0.0.1", "localhost"}))

	armRevoke.Store(true)
	req := httptest.NewRequest(http.MethodPost, "/serverless/register", strings.NewReader(`{"invocation_url":"`+discoveryServer.URL+`"}`))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	require.True(t, revokeTriggered.Load(), "hook must inject admin revoke during serverless registration")
	assert.Equal(t, http.StatusServiceUnavailable, resp.Code, "racing serverless registration must observe admin revocation and return 503; body: %s", resp.Body.String())
	var body map[string]string
	require.NoError(t, json.Unmarshal(resp.Body.Bytes(), &body))
	assert.Equal(t, "agent_pending_approval", body["error"])

	stored, err := ls.GetAgent(ctx, "serverless-race")
	require.NoError(t, err)
	assert.Equal(t, types.AgentStatusPendingApproval, stored.LifecycleStatus, "serverless registration must not overwrite admin revoke")
	assert.Empty(t, stored.ApprovedTags)

	vc, err := ls.GetAgentTagVC(ctx, "serverless-race")
	require.NoError(t, err)
	assert.NotNil(t, vc.RevokedAt)
}

func TestRegisterNodeHandler_MidLockAdminRevokeSerialized(t *testing.T) {
	ctx := context.Background()
	t.Setenv("AGENTFIELD_SQLITE_MAX_OPEN_CONNS", "2")

	const body = `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9123",
		"version":"1.0.0",
		"proposed_tags":["alpha-role","shared-role"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9123"}
	}`

	var arm atomic.Bool
	var tagSvcRef *services.TagApprovalService
	revokeErr := make(chan error, 1)

	router, _, tagSvc, verifier, _, _, getAgent, getTagVC := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
		DefaultMode: "manual",
	}, func(base storage.StorageProvider) storage.StorageProvider {
		return &lostUpdateHookStorage{
			StorageProvider: base,
			afterUpdateCompute: func() {
				if arm.CompareAndSwap(true, false) {
					go func() {
						revokeErr <- tagSvcRef.RevokeAgentTags(ctx, "alpha", "admin", "mid-lock revoke")
					}()
					time.Sleep(400 * time.Millisecond)
				}
			},
		}
	})
	tagSvcRef = tagSvc

	require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code)
	require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role", "shared-role"}, "admin"))

	arm.Store(true)
	require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code)

	select {
	case err := <-revokeErr:
		require.NoError(t, err)
	case <-time.After(15 * time.Second):
		t.Fatal("mid-lock revoke did not finish")
	}

	node := getAgent()
	assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus, "mid-lock admin revoke must not be overwritten by registration commit")
	assert.Empty(t, node.ApprovedTags, "revoked tags must remain cleared")

	rec, err := getTagVC("alpha")
	require.NoError(t, err)
	assert.NotNil(t, rec.RevokedAt)
	_, err = verifier.VerifyAgentTagVC(ctx, "alpha")
	assert.Error(t, err)
}

func TestRevokeAgentTags_PostCommitContextCancelAndRepair(t *testing.T) {
	const body = `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9124",
		"version":"1.0.0",
		"proposed_tags":["alpha-role","shared-role"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9124"}
	}`

	t.Run("context canceled between row commit and VC revoke still revokes VC", func(t *testing.T) {
		ctx := context.Background()
		var arm atomic.Bool
		var cancelRef context.CancelFunc

		router, _, tagSvc, verifier, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		}, func(base storage.StorageProvider) storage.StorageProvider {
			return &lostUpdateHookStorage{
				StorageProvider: base,
				onRevokeTagVC: func(c context.Context, id string) error {
					if arm.CompareAndSwap(true, false) {
						cancelRef()
					}
					return base.RevokeAgentTagVC(c, id)
				},
			}
		})

		require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role", "shared-role"}, "admin"))

		reqCtx, cancel := context.WithCancel(ctx)
		cancelRef = cancel
		arm.Store(true)
		require.NoError(t, tagSvc.RevokeAgentTags(reqCtx, "alpha", "admin", "client disconnected"))

		node := getAgent()
		assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		assert.Empty(t, node.ApprovedTags)

		_, vcErr := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.Error(t, vcErr, "post-commit VC revoke must succeed despite caller context cancellation")
		assert.Contains(t, vcErr.Error(), "revoked")
	})

	t.Run("retry already_revoked repairs stranded active VC", func(t *testing.T) {
		ctx := context.Background()
		var failOnce atomic.Bool

		router, _, tagSvc, verifier, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		}, func(base storage.StorageProvider) storage.StorageProvider {
			return &lostUpdateHookStorage{
				StorageProvider: base,
				onRevokeTagVC: func(c context.Context, id string) error {
					if failOnce.CompareAndSwap(true, false) {
						return errors.New("simulated transient VC revoke failure")
					}
					return base.RevokeAgentTagVC(c, id)
				},
			}
		})

		require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role", "shared-role"}, "admin"))

		failOnce.Store(true)
		require.NoError(t, tagSvc.RevokeAgentTags(ctx, "alpha", "admin", "first attempt"))

		// Row is revoked, VC is stranded active due to the simulated post-commit failure.
		node := getAgent()
		require.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		_, vcErr := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, vcErr, "precondition: VC should be stranded active before retry")

		// Retry returns already_revoked and repairs the stranded VC.
		retryErr := tagSvc.RevokeAgentTags(ctx, "alpha", "admin", "retry")
		require.ErrorContains(t, retryErr, "already_revoked")

		_, vcErrAfter := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.Error(t, vcErrAfter, "already_revoked retry must revoke any surviving active tag VC")
		assert.Contains(t, vcErrAfter.Error(), "revoked")
	})

	t.Run("re-registration of revoked agent repairs stranded active VC", func(t *testing.T) {
		ctx := context.Background()
		var failOnce atomic.Bool

		router, _, tagSvc, verifier, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		}, func(base storage.StorageProvider) storage.StorageProvider {
			return &lostUpdateHookStorage{
				StorageProvider: base,
				onRevokeTagVC: func(c context.Context, id string) error {
					if failOnce.CompareAndSwap(true, false) {
						return errors.New("simulated crash before VC revoke")
					}
					return base.RevokeAgentTagVC(c, id)
				},
			}
		})

		require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role", "shared-role"}, "admin"))

		failOnce.Store(true)
		require.NoError(t, tagSvc.RevokeAgentTags(ctx, "alpha", "admin", "first attempt"))

		_, vcErr := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, vcErr, "precondition: VC should be stranded active before re-registration")

		// Re-registering the revoked agent must keep it revoked and clean up the active VC.
		require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code)

		node := getAgent()
		assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		assert.Empty(t, node.ApprovedTags)
		assert.False(t, services.IsRegistrationPendingApproval(node))

		_, vcErrAfter := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.Error(t, vcErrAfter, "re-registration of an admin-revoked agent must revoke any surviving active tag VC")
		assert.Contains(t, vcErrAfter.Error(), "revoked")
	})
}

func TestRegisterNodeHandler_MultiVersionReRegisterPreservesTagVC(t *testing.T) {
	ctx := context.Background()
	router, ls, _, verifier, _, _, _, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
		DefaultMode: "auto",
	}, nil)

	registerVersion := func(version, tagsJSON string) {
		body := `{"id":"alpha","base_url":"http://127.0.0.1:9125","version":"` + version + `","proposed_tags":` + tagsJSON + `,"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9125"}}`
		require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code)
	}

	registerVersion("1.0.0", `["a-role","b-role"]`)
	vc, err := verifier.VerifyAgentTagVC(ctx, "alpha")
	require.NoError(t, err)
	require.ElementsMatch(t, []string{"a-role", "b-role"}, vc.CredentialSubject.Permissions.Tags)

	registerVersion("2.0.0", `["a-role"]`)
	vc, err = verifier.VerifyAgentTagVC(ctx, "alpha")
	require.NoError(t, err)
	require.ElementsMatch(t, []string{"a-role"}, vc.CredentialSubject.Permissions.Tags)

	// Re-register v1 after v2 exists: post-store guard must check v1's row, not v2's.
	registerVersion("1.0.0", `["a-role","b-role"]`)
	vc, err = verifier.VerifyAgentTagVC(ctx, "alpha")
	require.NoError(t, err, "re-registering v1 after v2 exists must keep v1's active tag VC")
	require.ElementsMatch(t, []string{"a-role", "b-role"}, vc.CredentialSubject.Permissions.Tags)

	v1, err := ls.GetAgentVersion(ctx, "alpha", "1.0.0")
	require.NoError(t, err)
	require.ElementsMatch(t, []string{"a-role", "b-role"}, v1.ApprovedTags)

	v2, err := ls.GetAgentVersion(ctx, "alpha", "2.0.0")
	require.NoError(t, err)
	require.ElementsMatch(t, []string{"a-role"}, v2.ApprovedTags)
}

func TestRegisterNodeHandler_PreservesEmptySkillTagsJSON(t *testing.T) {
	// Unit-level check that cloneAgentNodeForUpdate preserves empty vs nil for all copied slices.
	cloned := cloneAgentNodeForUpdate(types.AgentNode{
		ID:           "clone-check",
		ProposedTags: []string{},
		ApprovedTags: nil,
		Reasoners: []types.ReasonerDefinition{
			{ID: "r1", Tags: []string{}, ProposedTags: []string{}, ApprovedTags: nil},
		},
		Skills: []types.SkillDefinition{
			{ID: "s1", Tags: []string{}, ProposedTags: []string{}, ApprovedTags: nil},
			{ID: "s2", Tags: nil},
		},
		Sessions: []types.SessionDefinition{
			{Name: "sess1", Tags: []string{}, ProposedTags: []string{}, ApprovedTags: nil},
		},
	})
	assert.NotNil(t, cloned.ProposedTags)
	assert.Empty(t, cloned.ProposedTags)
	assert.Nil(t, cloned.ApprovedTags)
	assert.NotNil(t, cloned.Reasoners[0].Tags)
	assert.NotNil(t, cloned.Reasoners[0].ProposedTags)
	assert.Nil(t, cloned.Reasoners[0].ApprovedTags)
	assert.NotNil(t, cloned.Skills[0].Tags)
	assert.NotNil(t, cloned.Skills[0].ProposedTags)
	assert.Nil(t, cloned.Skills[0].ApprovedTags)
	assert.Nil(t, cloned.Skills[1].Tags)
	assert.NotNil(t, cloned.Sessions[0].Tags)
	assert.NotNil(t, cloned.Sessions[0].ProposedTags)
	assert.Nil(t, cloned.Sessions[0].ApprovedTags)

	const body = `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9126",
		"version":"1.0.0",
		"reasoners":[{"id":"r1","input_schema":{},"output_schema":{},"tags":[]}],
		"skills":[
			{"id":"s1","input_schema":{},"tags":[]},
			{"id":"s2","input_schema":{}}
		],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9126"}
	}`

	for _, mode := range []string{"manual", "auto"} {
		t.Run("mode="+mode, func(t *testing.T) {
			router, ls, _, _, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
				DefaultMode: mode,
			}, nil)
			router.GET("/nodes/:node_id", GetNodeHandler(ls))

			for _, step := range []string{"initial", "reregister"} {
				require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code, step)

				stored := getAgent()
				require.Len(t, stored.Skills, 2, step)
				assert.NotNil(t, stored.Skills[0].Tags, "%s: empty skill tags slice must stay non-nil", step)
				assert.Nil(t, stored.Skills[1].Tags, "%s: omitted skill tags slice must stay nil", step)

				skillsJSON, err := json.Marshal(stored.Skills)
				require.NoError(t, err)
				assert.Contains(t, string(skillsJSON), `"id":"s1"`)
				assert.Contains(t, string(skillsJSON), `"tags":[]`, "%s: stored JSON must encode empty skill tags as []", step)
				assert.Contains(t, string(skillsJSON), `"tags":null`, "%s: stored JSON must keep omitted skill tags as null", step)

				getReq := httptest.NewRequest(http.MethodGet, "/nodes/alpha", nil)
				getResp := httptest.NewRecorder()
				router.ServeHTTP(getResp, getReq)
				require.Equal(t, http.StatusOK, getResp.Code, step)
				assert.Contains(t, getResp.Body.String(), `"tags":[]`, "%s: GET node response must return empty skill tags as []", step)
			}
		})
	}
}

func TestRegisterNodeHandler_PostStoreGuardReissuesOnConcurrentApprovalChange(t *testing.T) {
	rulesCfg := config.TagApprovalRulesConfig{
		DefaultMode: "manual",
		Rules: []config.TagApprovalRule{
			{Tags: []string{"alpha-role", "shared-role"}, Approval: "auto"},
			{Tags: []string{"secret-role"}, Approval: "manual"},
		},
	}

	t.Run("narrowing approval reissues VC for committed tags instead of revoking", func(t *testing.T) {
		ctx := context.Background()
		const body = `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9127",
			"version":"1.0.0",
			"proposed_tags":["alpha-role","shared-role","secret-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9127"}
		}`

		var arm atomic.Bool
		var fired atomic.Bool
		var tagSvcRef *services.TagApprovalService

		router, _, tagSvc, verifier, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, rulesCfg, func(base storage.StorageProvider) storage.StorageProvider {
			return &lostUpdateHookStorage{
				StorageProvider: base,
				onGetAgentDID: func(c context.Context, agentID string) (*types.AgentDIDInfo, error) {
					if agentID == "alpha" && arm.CompareAndSwap(true, false) {
						fired.Store(true)
						require.NoError(t, tagSvcRef.ApproveAgentTags(c, agentID, []string{"shared-role"}, "carol-admin"))
					}
					return base.GetAgentDID(c, agentID)
				},
			}
		})
		tagSvcRef = tagSvc

		// First registration leaves alpha pending_approval with auto-approved partial tags [alpha-role, shared-role].
		require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code)
		node := getAgent()
		require.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		require.ElementsMatch(t, []string{"alpha-role", "shared-role"}, node.ApprovedTags)

		// Second registration reconciles [alpha-role, shared-role]; mid-issuance admin narrows approval to [shared-role].
		arm.Store(true)
		require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code)
		require.True(t, fired.Load(), "hook must trigger concurrent narrowing approval")

		node = getAgent()
		assert.Equal(t, types.AgentStatusStarting, node.LifecycleStatus)
		assert.ElementsMatch(t, []string{"shared-role"}, node.ApprovedTags)

		vc, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err, "post-store guard must reissue VC for committed tags instead of revoking")
		assert.ElementsMatch(t, []string{"shared-role"}, vc.CredentialSubject.Permissions.Tags)
	})

	t.Run("widening approval reissues VC for committed tags instead of keeping stale subset", func(t *testing.T) {
		ctx := context.Background()
		const body = `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9128",
			"version":"1.0.0",
			"proposed_tags":["shared-role","secret-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9128"}
		}`

		var arm atomic.Bool
		var fired atomic.Bool
		var tagSvcRef *services.TagApprovalService

		router, _, tagSvc, verifier, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, rulesCfg, func(base storage.StorageProvider) storage.StorageProvider {
			return &lostUpdateHookStorage{
				StorageProvider: base,
				onGetAgentDID: func(c context.Context, agentID string) (*types.AgentDIDInfo, error) {
					if agentID == "alpha" && arm.CompareAndSwap(true, false) {
						fired.Store(true)
						require.NoError(t, tagSvcRef.ApproveAgentTags(c, agentID, []string{"shared-role", "secret-role"}, "carol-admin"))
					}
					return base.GetAgentDID(c, agentID)
				},
			}
		})
		tagSvcRef = tagSvc

		// First registration leaves alpha pending_approval with partial approval [shared-role].
		require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code)
		node := getAgent()
		require.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		require.ElementsMatch(t, []string{"shared-role"}, node.ApprovedTags)

		// Second registration reconciles [shared-role]; mid-issuance admin widens approval to [shared-role, secret-role].
		arm.Store(true)
		require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code)
		require.True(t, fired.Load(), "hook must trigger concurrent widening approval")

		node = getAgent()
		assert.Equal(t, types.AgentStatusStarting, node.LifecycleStatus)
		assert.ElementsMatch(t, []string{"shared-role", "secret-role"}, node.ApprovedTags)

		vc, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err, "post-store guard must keep VC active and updated to committed tags")
		assert.ElementsMatch(t, []string{"shared-role", "secret-role"}, vc.CredentialSubject.Permissions.Tags)
	})
}

func TestApproveAgentTags_PostCommitContextCancelStillIssuesVC(t *testing.T) {
	const body = `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9124",
		"version":"1.0.0",
		"proposed_tags":["alpha-role","shared-role"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9124"}
	}`

	ctx := context.Background()
	var arm atomic.Bool
	var cancelRef context.CancelFunc

	router, _, tagSvc, verifier, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
		DefaultMode: "manual",
	}, func(base storage.StorageProvider) storage.StorageProvider {
		return &lostUpdateHookStorage{
			StorageProvider: base,
			onGetAgentDID: func(c context.Context, id string) (*types.AgentDIDInfo, error) {
				// The row has committed; the client goes away before the VC is issued.
				if arm.CompareAndSwap(true, false) {
					cancelRef()
				}
				return base.GetAgentDID(c, id)
			},
		}
	})

	require.Equal(t, http.StatusCreated, registerNodeWithBody(t, router, body).Code)

	reqCtx, cancel := context.WithCancel(ctx)
	cancelRef = cancel
	arm.Store(true)
	require.NoError(t, tagSvc.ApproveAgentTags(reqCtx, "alpha", []string{"alpha-role", "shared-role"}, "admin"))
	require.False(t, arm.Load(), "the hook must have fired after the row commit")

	node := getAgent()
	assert.ElementsMatch(t, []string{"alpha-role", "shared-role"}, node.ApprovedTags)
	_, vcErr := verifier.VerifyAgentTagVC(ctx, "alpha")
	require.NoError(t, vcErr, "post-commit VC issue must succeed despite caller context cancellation")
}
