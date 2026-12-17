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

type tagVCHookStorage struct {
	storage.StorageProvider
	onRevokeTagVC func(ctx context.Context, agentID string) error
	onGetAgentDID func(ctx context.Context, agentID string) (*types.AgentDIDInfo, error)
}

func (s *tagVCHookStorage) RevokeAgentTagVC(ctx context.Context, agentID string) error {
	if s.onRevokeTagVC != nil {
		return s.onRevokeTagVC(ctx, agentID)
	}
	return s.StorageProvider.RevokeAgentTagVC(ctx, agentID)
}

func (s *tagVCHookStorage) GetAgentDID(ctx context.Context, agentID string) (*types.AgentDIDInfo, error) {
	if s.onGetAgentDID != nil {
		return s.onGetAgentDID(ctx, agentID)
	}
	return s.StorageProvider.GetAgentDID(ctx, agentID)
}

func setupTagVCRegisterEnvWithStorage(
	t *testing.T,
	tagCfg config.TagApprovalRulesConfig,
	wrap func(storage.StorageProvider) storage.StorageProvider,
) (*gin.Engine, storage.StorageProvider, *services.TagApprovalService, *services.TagVCVerifier, *services.DIDService, *services.VCService, func() *types.AgentNode, func(string) (*types.AgentTagVCRecord, error)) {
	t.Helper()
	gin.SetMode(gin.TestMode)

	ls, didSvc, didWebSvc := setupHandlerDIDEnv(t)
	var store storage.StorageProvider = ls
	if wrap != nil {
		store = wrap(ls)
	}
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

	tagSvc := services.NewTagApprovalService(tagCfg, store)
	tagSvc.SetVCService(vcSvc)

	verifier := services.NewTagVCVerifier(ls, vcSvc)

	router := gin.New()
	router.POST("/nodes/register", RegisterNodeHandler(store, nil, didSvc, nil, didWebSvc, tagSvc))

	getAgent := func() *types.AgentNode {
		node, err := ls.GetAgent(context.Background(), "alpha")
		require.NoError(t, err)
		require.NotNil(t, node)
		return node
	}
	getTagVC := func(agentID string) (*types.AgentTagVCRecord, error) {
		return ls.GetAgentTagVC(context.Background(), agentID)
	}
	return router, ls, tagSvc, verifier, didSvc, vcSvc, getAgent, getTagVC
}

func setupTagVCRegisterEnv(t *testing.T, tagCfg config.TagApprovalRulesConfig) (*gin.Engine, *services.TagApprovalService, *services.TagVCVerifier, *services.DIDService, *services.VCService, func() *types.AgentNode, func(string) (*types.AgentTagVCRecord, error)) {
	t.Helper()
	router, _, tagSvc, verifier, didSvc, vcSvc, getAgent, getTagVC := setupTagVCRegisterEnvWithStorage(t, tagCfg, nil)
	return router, tagSvc, verifier, didSvc, vcSvc, getAgent, getTagVC
}

// Test 1: Bug reproduction — re-registering alpha proposing only marketing,
// orchestrator must remove previously approved alpha-role from ApprovedTags.
func TestRegisterNodeHandler_ReregisterDropsUnrequestedApprovedTags(t *testing.T) {
	t.Run("manual rules drop unrequested tag and require approval for new tags", func(t *testing.T) {
		router, tagSvc, _, _, _, getAgent, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		})

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9101",
			"version":"1.0.0",
			"proposed_tags":["alpha-role"],
			"reasoners":[{"id":"r1","proposed_tags":["alpha-role"]}],
			"skills":[{"id":"s1","proposed_tags":["alpha-role"]}],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9101"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		require.NoError(t, tagSvc.ApproveAgentTags(context.Background(), "alpha", []string{"alpha-role"}, "admin"))
		require.Equal(t, []string{"alpha-role"}, getAgent().ApprovedTags)

		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9101",
			"version":"1.0.0",
			"proposed_tags":["marketing","orchestrator"],
			"reasoners":[{"id":"r1","proposed_tags":["marketing"]}],
			"skills":[{"id":"s1","proposed_tags":["orchestrator"]}],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9101"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		node := getAgent()
		assert.Empty(t, node.ApprovedTags, "alpha-role must not remain in ApprovedTags when no longer proposed")
		assert.NotContains(t, node.ApprovedTags, "alpha-role")
		assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		assert.Empty(t, node.Reasoners[0].ApprovedTags)
		assert.Empty(t, node.Skills[0].ApprovedTags)
		assert.NotContains(t, services.CanonicalAgentTags(node), "alpha-role")
	})

	t.Run("auto rules replace dropped approved tag with newly proposed auto-approved tags", func(t *testing.T) {
		router, _, _, _, _, getAgent, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
			DefaultMode: "auto",
		})

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9102",
			"version":"1.0.0",
			"proposed_tags":["alpha-role"],
			"reasoners":[{"id":"r1","proposed_tags":["alpha-role"]}],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9102"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		require.Equal(t, []string{"alpha-role"}, getAgent().ApprovedTags)

		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9102",
			"version":"1.0.0",
			"proposed_tags":["marketing","orchestrator"],
			"reasoners":[{"id":"r1","proposed_tags":["marketing","orchestrator"]}],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9102"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		node := getAgent()
		assert.NotContains(t, node.ApprovedTags, "alpha-role")
		assert.ElementsMatch(t, []string{"marketing", "orchestrator"}, node.ApprovedTags)
		assert.Equal(t, types.AgentStatusStarting, node.LifecycleStatus)
	})
}

// Test 2: A tag still proposed keeps its approval across restarts (no re-approval
// needed), while tags no longer proposed are dropped. Case-insensitive and
// trimmed matching applies across top-level, reasoners, skills, and sessions.
func TestRegisterNodeHandler_ReregisterKeepsStillProposedApprovedTags(t *testing.T) {
	router, tagSvc, _, _, _, getAgent, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
		DefaultMode: "manual",
	})

	initialBody := `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9103",
		"version":"1.0.0",
		"proposed_tags":["alpha-role","shared-role"],
		"reasoners":[{"id":"r1","proposed_tags":["shared-role","alpha-role"]}],
		"skills":[{"id":"s1","tags":["shared-role"]}],
		"sessions":[{"name":"voice","provider":"openai","transport":"webrtc","proposed_tags":["shared-role"]}],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9103"}
	}`
	rec := registerNodeWithBody(t, router, initialBody)
	require.Equal(t, http.StatusCreated, rec.Code)
	require.NoError(t, tagSvc.ApproveAgentTags(context.Background(), "alpha", []string{"alpha-role", "shared-role"}, "admin"))

	// Restart re-registering with the exact same tags keeps both approvals without re-approval.
	rec = registerNodeWithBody(t, router, initialBody)
	require.Equal(t, http.StatusCreated, rec.Code)
	node := getAgent()
	assert.Equal(t, types.AgentStatusStarting, node.LifecycleStatus)
	assert.ElementsMatch(t, []string{"alpha-role", "shared-role"}, node.ApprovedTags)

	// Re-register proposing only shared-role (with whitespace/casing) via reasoner/skill/session:
	// shared-role stays approved without re-approval, while alpha-role is dropped.
	rec = registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9103",
		"version":"1.0.0",
		"reasoners":[{"id":"r1","proposed_tags":[" Shared-Role "]}],
		"skills":[{"id":"s1","tags":["SHARED-ROLE"]}],
		"sessions":[{"name":"voice","provider":"openai","transport":"webrtc","tags":["shared-role"]}],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9103"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)

	node = getAgent()
	assert.Equal(t, types.AgentStatusStarting, node.LifecycleStatus, "still-proposed approved tag must not require re-approval")
	assert.Equal(t, []string{"shared-role"}, node.ApprovedTags)
	assert.Equal(t, []string{" Shared-Role "}, node.Reasoners[0].ApprovedTags)
	assert.Equal(t, []string{"SHARED-ROLE"}, node.Skills[0].ApprovedTags)
	types.HydrateAgentSessions(node)
	require.Len(t, node.Sessions, 1)
	assert.Equal(t, []string{"shared-role"}, node.Sessions[0].ApprovedTags)
}

// Test 3: The serverless registration path intersects ApprovedTags with what
// the agent still declares and revokes any stale Tag VC when tags shrink.
func TestRegisterServerlessAgentHandler_ReregisterDropsUnrequestedApprovedTags(t *testing.T) {
	gin.SetMode(gin.TestMode)

	discoveryServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.Equal(t, "/discover", r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"node_id":"serverless-alpha",
			"version":"1.0.0",
			"reasoners":[{"id":"r1","input_schema":{"type":"object"},"output_schema":{"type":"object"},"tags":[" Shared-Role ","marketing"]}],
			"skills":[{"id":"s1","input_schema":{"type":"object"},"tags":["orchestrator"]}]
		}`))
	}))
	defer discoveryServer.Close()

	ls, _, _ := setupHandlerDIDEnv(t)
	ctx := context.Background()
	require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
		ID:              "serverless-alpha",
		Version:         "1.0.0",
		DeploymentType:  "serverless",
		LifecycleStatus: types.AgentStatusReady,
		ApprovedTags:    []string{"alpha-role", "shared-role"},
	}))
	require.NoError(t, ls.StoreAgentTagVC(
		ctx,
		"serverless-alpha",
		"did:key:z6MkServerlessAlpha",
		"urn:agentfield:agent-tag-vc:serverless-old",
		`{"type":["VerifiableCredential","AgentTagCredential"],"credentialSubject":{"agentId":"serverless-alpha","permissions":{"tags":["alpha-role","shared-role"]}}}`,
		"sig-old",
		time.Now().UTC(),
		nil,
	))

	router := gin.New()
	router.POST("/serverless/register", RegisterServerlessAgentHandler(ls, nil, nil, nil, nil, []string{"127.0.0.1", "localhost"}))

	req := httptest.NewRequest(http.MethodPost, "/serverless/register", strings.NewReader(`{"invocation_url":"`+discoveryServer.URL+`"}`))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	require.Equal(t, http.StatusCreated, resp.Code)

	stored, err := ls.GetAgent(ctx, "serverless-alpha")
	require.NoError(t, err)
	require.NotNil(t, stored)
	assert.Equal(t, types.AgentStatusReady, stored.LifecycleStatus)
	assert.Equal(t, []string{"shared-role"}, stored.ApprovedTags, "dropped alpha-role must be removed and unapproved marketing/orchestrator must not be added")
	require.Len(t, stored.Reasoners, 1)
	assert.Equal(t, []string{" Shared-Role "}, stored.Reasoners[0].ApprovedTags)
	require.Len(t, stored.Skills, 1)
	assert.Empty(t, stored.Skills[0].ApprovedTags)

	tagVC, err := ls.GetAgentTagVC(ctx, "serverless-alpha")
	require.NoError(t, err)
	require.NotNil(t, tagVC)
	assert.NotNil(t, tagVC.RevokedAt, "stale tag VC certifying dropped tag must be revoked")
}

// Test 4: An empty intersection on re-registration that parks the agent in
// pending_approval must not be mistaken for an admin revocation on the next
// registration, while an actual admin revocation remains sticky.
func TestRegisterNodeHandler_EmptyIntersectionDoesNotBecomeStickyAdminRevocation(t *testing.T) {
	router, tagSvc, _, _, _, getAgent, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
		DefaultMode: "auto",
		Rules: []config.TagApprovalRule{
			{Tags: []string{"alpha-role", "manual-only"}, Approval: "manual"},
		},
	})

	// 1. Register with alpha-role and have admin approve it.
	rec := registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9104",
		"version":"1.0.0",
		"proposed_tags":["alpha-role"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9104"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	require.NoError(t, tagSvc.ApproveAgentTags(context.Background(), "alpha", []string{"alpha-role"}, "admin"))

	// 2. Re-register proposing only manual-only: empty intersection -> pending_approval with empty ApprovedTags.
	rec = registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9104",
		"version":"1.0.0",
		"proposed_tags":["manual-only"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9104"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	node := getAgent()
	assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
	assert.Empty(t, node.ApprovedTags)

	// 3. Next registration proposes only an auto-approved tag: must NOT be stuck as admin-revoked.
	rec = registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9104",
		"version":"1.0.0",
		"proposed_tags":["public"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9104"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	node = getAgent()
	assert.Equal(t, types.AgentStatusStarting, node.LifecycleStatus, "empty-intersection re-registration must not turn into a sticky admin revocation")
	assert.Equal(t, []string{"public"}, node.ApprovedTags)

	// 4. By contrast, an explicit admin revocation MUST stay sticky even if the
	// agent re-registers with auto-approved tags or attempts to spoof metadata.
	require.NoError(t, tagSvc.RevokeAgentTags(context.Background(), "alpha", "admin", "security incident"))
	rec = registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9104",
		"version":"1.0.0",
		"proposed_tags":["public"],
		"metadata":{"custom":{"pending_approval_source":"registration"}},
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9104"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	node = getAgent()
	assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus, "explicit admin revocation must remain pending_approval")
	assert.Empty(t, node.ApprovedTags, "explicit admin revocation must not auto-approve tags on reconnect")
}

// Test 5: When re-registration shrinks ApprovedTags, the agent's Tag VC must
// match the narrowed set (reissued for non-empty sets, revoked when empty).
func TestRegisterNodeHandler_ReregisterShrinkUpdatesTagVC(t *testing.T) {
	ctx := context.Background()

	t.Run("narrowed approved tags reissues tag VC without dropped tag", func(t *testing.T) {
		router, tagSvc, verifier, _, _, _, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		})

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9105",
			"version":"1.0.0",
			"proposed_tags":["alpha-role","shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9105"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role", "shared-role"}, "admin"))

		vcBefore, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err)
		assert.ElementsMatch(t, []string{"alpha-role", "shared-role"}, vcBefore.CredentialSubject.Permissions.Tags)

		// Re-register dropping alpha-role and keeping shared-role.
		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9105",
			"version":"1.0.0",
			"proposed_tags":["shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9105"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		vcAfter, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err)
		assert.Equal(t, []string{"shared-role"}, vcAfter.CredentialSubject.Permissions.Tags)
		assert.NotEqual(t, vcBefore.ID, vcAfter.ID)
	})

	t.Run("empty approved set revokes previous tag VC", func(t *testing.T) {
		router, tagSvc, verifier, _, _, _, getTagVC := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		})

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9106",
			"version":"1.0.0",
			"proposed_tags":["alpha-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9106"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role"}, "admin"))

		_, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err)

		// Re-register proposing only unapproved tags -> approved set shrinks to empty.
		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9106",
			"version":"1.0.0",
			"proposed_tags":["marketing","orchestrator"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9106"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		record, err := getTagVC("alpha")
		require.NoError(t, err)
		require.NotNil(t, record)
		assert.NotNil(t, record.RevokedAt, "previous tag VC must be revoked when approved tags shrink to empty")

		_, err = verifier.VerifyAgentTagVC(ctx, "alpha")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "revoked")
	})

	t.Run("disjoint auto-approved tags reissue tag VC for new set", func(t *testing.T) {
		router, _, verifier, _, _, _, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
			DefaultMode: "auto",
		})

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9107",
			"version":"1.0.0",
			"proposed_tags":["alpha-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9107"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		vcBefore, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err)
		assert.Equal(t, []string{"alpha-role"}, vcBefore.CredentialSubject.Permissions.Tags)

		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9107",
			"version":"1.0.0",
			"proposed_tags":["marketing","orchestrator"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9107"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		vcAfter, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err)
		assert.ElementsMatch(t, []string{"marketing", "orchestrator"}, vcAfter.CredentialSubject.Permissions.Tags)
	})

	t.Run("nil tagApprovalService still revokes stale tag VC when approved tags shrink", func(t *testing.T) {
		ls, _, _ := setupHandlerDIDEnv(t)
		require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
			ID:              "alpha",
			Version:         "1.0.0",
			BaseURL:         "http://127.0.0.1:9108",
			LifecycleStatus: types.AgentStatusReady,
			ApprovedTags:    []string{"alpha-role", "shared-role", "shared-role", " "},
		}))
		require.NoError(t, ls.StoreAgentTagVC(
			ctx,
			"alpha",
			"did:key:z6MkAlphaNoSvc",
			"urn:agentfield:agent-tag-vc:nosvc-old",
			`{"type":["VerifiableCredential","AgentTagCredential"]}`,
			"sig-old",
			time.Now().UTC(),
			nil,
		))

		router := gin.New()
		router.POST("/nodes/register", RegisterNodeHandler(ls, nil, nil, nil, nil, nil))
		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9108",
			"version":"1.0.0",
			"proposed_tags":["shared-role"," ","shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9108"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		node, err := ls.GetAgent(ctx, "alpha")
		require.NoError(t, err)
		assert.Equal(t, []string{"shared-role"}, node.ApprovedTags)

		record, err := ls.GetAgentTagVC(ctx, "alpha")
		require.NoError(t, err)
		assert.NotNil(t, record.RevokedAt)
	})
}

// M1 (E2): Serverless registration must reject any existing pending_approval
// row (including registration-parked and partially-approved rows) with 503.
func TestRegisterServerlessAgentHandler_RejectsPendingApprovalAgent(t *testing.T) {
	ctx := context.Background()

	t.Run("registration-parked agent with marker is rejected with 503", func(t *testing.T) {
		router, ls, _, _, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		}, nil)

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9110",
			"version":"1.0.0",
			"proposed_tags":["admin-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9110"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		parked := getAgent()
		require.Equal(t, types.AgentStatusPendingApproval, parked.LifecycleStatus)
		require.Empty(t, parked.ApprovedTags)
		require.True(t, services.IsRegistrationPendingApproval(parked))

		discoveryServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"node_id":"alpha",
				"version":"1.0.0",
				"reasoners":[{"id":"r1","input_schema":{"type":"object"},"output_schema":{"type":"object"},"tags":["admin-role"]}],
				"skills":[]
			}`))
		}))
		defer discoveryServer.Close()

		serverlessRouter := gin.New()
		serverlessRouter.POST("/serverless/register", RegisterServerlessAgentHandler(ls, nil, nil, nil, nil, []string{"127.0.0.1", "localhost"}))

		req := httptest.NewRequest(http.MethodPost, "/serverless/register", strings.NewReader(`{"invocation_url":"`+discoveryServer.URL+`"}`))
		req.Header.Set("Content-Type", "application/json")
		resp := httptest.NewRecorder()
		serverlessRouter.ServeHTTP(resp, req)

		require.Equal(t, http.StatusServiceUnavailable, resp.Code)
		var body map[string]string
		require.NoError(t, json.Unmarshal(resp.Body.Bytes(), &body))
		assert.Equal(t, "agent_pending_approval", body["error"])

		after := getAgent()
		assert.Equal(t, types.AgentStatusPendingApproval, after.LifecycleStatus)
		assert.Empty(t, after.ApprovedTags)
		assert.Empty(t, services.CanonicalAgentTags(after))
	})

	t.Run("partially approved pending agent is also rejected with 503", func(t *testing.T) {
		router, ls, _, _, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
			DefaultMode: "auto",
			Rules: []config.TagApprovalRule{
				{Tags: []string{"admin-role"}, Approval: "manual"},
			},
		}, nil)

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9111",
			"version":"1.0.0",
			"proposed_tags":["public","admin-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9111"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		parked := getAgent()
		require.Equal(t, types.AgentStatusPendingApproval, parked.LifecycleStatus)
		require.Equal(t, []string{"public"}, parked.ApprovedTags)

		discoveryServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"node_id":"alpha",
				"version":"1.0.0",
				"reasoners":[{"id":"r1","input_schema":{"type":"object"},"output_schema":{"type":"object"},"tags":["admin-role"]}],
				"skills":[]
			}`))
		}))
		defer discoveryServer.Close()

		serverlessRouter := gin.New()
		serverlessRouter.POST("/serverless/register", RegisterServerlessAgentHandler(ls, nil, nil, nil, nil, []string{"127.0.0.1", "localhost"}))

		req := httptest.NewRequest(http.MethodPost, "/serverless/register", strings.NewReader(`{"invocation_url":"`+discoveryServer.URL+`"}`))
		req.Header.Set("Content-Type", "application/json")
		resp := httptest.NewRecorder()
		serverlessRouter.ServeHTTP(resp, req)

		require.Equal(t, http.StatusServiceUnavailable, resp.Code)
		stored, err := ls.GetAgent(ctx, "alpha")
		require.NoError(t, err)
		assert.Equal(t, types.AgentStatusPendingApproval, stored.LifecycleStatus)
	})
}

// M3 (E6): Fresh auto-approval branch must derive item ApprovedTags from
// result.AutoApproved (via proposed_tags), never leaking legacy item.Tags.
func TestRegisterNodeHandler_AutoApprovalDoesNotLeakLegacyTags(t *testing.T) {
	router, tagSvc, _, _, _, getAgent, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
		DefaultMode: "auto",
		Rules: []config.TagApprovalRule{
			{Tags: []string{"alpha-role"}, Approval: "manual"},
		},
	})

	rec := registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9112",
		"version":"1.0.0",
		"proposed_tags":["alpha-role"],
		"reasoners":[{"id":"r1","proposed_tags":["alpha-role"]}],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9112"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	require.NoError(t, tagSvc.ApproveAgentTags(context.Background(), "alpha", []string{"alpha-role"}, "admin"))

	// Re-register with two-field payload where legacy tags still lists alpha-role
	// while proposed_tags requests only the auto-approved marketing tag.
	rec = registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9112",
		"version":"1.0.0",
		"proposed_tags":["marketing"],
		"reasoners":[{"id":"r1","tags":["alpha-role"],"proposed_tags":["marketing"]}],
		"skills":[{"id":"s1","tags":["alpha-role"],"proposed_tags":["marketing"]}],
		"sessions":[{"name":"voice","provider":"openai","transport":"webrtc","tags":["alpha-role"],"proposed_tags":["marketing"]}],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9112"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)

	node := getAgent()
	assert.Equal(t, types.AgentStatusStarting, node.LifecycleStatus)
	assert.Equal(t, []string{"marketing"}, node.ApprovedTags)
	require.Len(t, node.Reasoners, 1)
	assert.Equal(t, []string{"marketing"}, node.Reasoners[0].ApprovedTags)
	require.Len(t, node.Skills, 1)
	assert.Equal(t, []string{"marketing"}, node.Skills[0].ApprovedTags)
	types.HydrateAgentSessions(node)
	require.Len(t, node.Sessions, 1)
	assert.Equal(t, []string{"marketing"}, node.Sessions[0].ApprovedTags)
	assert.NotContains(t, services.CanonicalAgentTags(node), "alpha-role")
	assert.Equal(t, []string{"marketing"}, services.CanonicalAgentTags(node))
}

// M2 (E3, E4, fail-closed shrink revoke): Level-triggered VC reconciliation,
// revoke-before-RegisterAgent with 500 on real storage error, and post-store
// re-read against concurrent admin revocation.
func TestRegisterNodeHandler_LevelTriggeredTagVCReconciliation(t *testing.T) {
	ctx := context.Background()

	t.Run("E3: stale active VC reconciled when approved is empty on subsequent registration", func(t *testing.T) {
		router, ls, tagSvc, verifier, _, _, getAgent, getTagVC := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		}, nil)

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9113",
			"version":"1.0.0",
			"proposed_tags":["alpha-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9113"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role"}, "admin"))
		_, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err)

		// Simulate a prior failure that persisted empty ApprovedTags (registration-parked)
		// while leaving the old active VC certifying alpha-role untouched.
		staleNode := getAgent()
		staleNode.ApprovedTags = nil
		staleNode.LifecycleStatus = types.AgentStatusPendingApproval
		services.MarkRegistrationPendingApproval(staleNode)
		require.NoError(t, ls.RegisterAgent(ctx, staleNode))

		// Subsequent registration has existing.ApprovedTags=[] and new.ApprovedTags=[]
		// (shrank == false). Level-triggered reconciliation must revoke the stale VC.
		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9113",
			"version":"1.0.0",
			"proposed_tags":["marketing"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9113"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		record, err := getTagVC("alpha")
		require.NoError(t, err)
		assert.NotNil(t, record.RevokedAt, "level-triggered reconciliation must revoke stale VC when approved is empty")
		_, err = verifier.VerifyAgentTagVC(ctx, "alpha")
		require.Error(t, err)
	})

	t.Run("E3: stale active VC with wider tags reissued on subsequent registration when narrowed row already persisted", func(t *testing.T) {
		router, ls, tagSvc, verifier, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		}, nil)

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9114",
			"version":"1.0.0",
			"proposed_tags":["alpha-role","shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9114"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role", "shared-role"}, "alice-admin"))
		vcBefore, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err)

		// Simulate narrowed row persisted while active VC still certifies both tags.
		narrowed := getAgent()
		narrowed.ApprovedTags = []string{"shared-role"}
		require.NoError(t, ls.RegisterAgent(ctx, narrowed))

		// Re-register with shared-role (shrank == false): level-triggered reconciliation
		// detects active VC tags differ from ApprovedTags and reissues for shared-role.
		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9114",
			"version":"1.0.0",
			"proposed_tags":["shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9114"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		vcAfter, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err)
		assert.Equal(t, []string{"shared-role"}, vcAfter.CredentialSubject.Permissions.Tags)
		assert.Equal(t, "alice-admin", vcAfter.CredentialSubject.ApprovedBy)
		assert.Equal(t, vcBefore.CredentialSubject.ApprovedAt, vcAfter.CredentialSubject.ApprovedAt)
	})

	t.Run("shrink revoke storage error returns 500 before RegisterAgent so retry still sees shrink", func(t *testing.T) {
		var failRevoke atomic.Bool
		router, _, tagSvc, verifier, _, _, getAgent, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		}, func(base storage.StorageProvider) storage.StorageProvider {
			return &tagVCHookStorage{
				StorageProvider: base,
				onRevokeTagVC: func(ctx context.Context, agentID string) error {
					if failRevoke.Load() {
						return errors.New("database is locked")
					}
					return base.RevokeAgentTagVC(ctx, agentID)
				},
			}
		})

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9115",
			"version":"1.0.0",
			"proposed_tags":["alpha-role","shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9115"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role", "shared-role"}, "admin"))

		failRevoke.Store(true)
		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9115",
			"version":"1.0.0",
			"proposed_tags":["shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9115"}
		}`)
		require.Equal(t, http.StatusInternalServerError, rec.Code, "real revoke storage error must return 500 before persisting shrunk row")
		assert.ElementsMatch(t, []string{"alpha-role", "shared-role"}, getAgent().ApprovedTags, "row must not be overwritten when pre-register revoke fails")

		failRevoke.Store(false)
		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9115",
			"version":"1.0.0",
			"proposed_tags":["shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9115"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		assert.Equal(t, []string{"shared-role"}, getAgent().ApprovedTags)
		vcAfter, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err)
		assert.Equal(t, []string{"shared-role"}, vcAfter.CredentialSubject.Permissions.Tags)
	})

	t.Run("E4: concurrent admin revocation during VC issuance does not leave an active VC", func(t *testing.T) {
		var injectRevoke atomic.Bool
		var tagSvcRef *services.TagApprovalService

		router, _, tagSvc, verifier, _, _, getAgent, getTagVC := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		}, func(base storage.StorageProvider) storage.StorageProvider {
			return &tagVCHookStorage{
				StorageProvider: base,
				onGetAgentDID: func(ctx context.Context, agentID string) (*types.AgentDIDInfo, error) {
					if injectRevoke.CompareAndSwap(true, false) && tagSvcRef != nil {
						require.NoError(t, tagSvcRef.RevokeAgentTags(ctx, agentID, "admin", "concurrent revoke"))
					}
					return base.GetAgentDID(ctx, agentID)
				},
			}
		})
		tagSvcRef = tagSvc

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9116",
			"version":"1.0.0",
			"proposed_tags":["alpha-role","shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9116"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role", "shared-role"}, "admin"))

		// Trigger admin revoke right inside issueTagVC's GetAgentDID call.
		injectRevoke.Store(true)
		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9116",
			"version":"1.0.0",
			"proposed_tags":["shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9116"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		node := getAgent()
		assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		assert.Empty(t, node.ApprovedTags)

		record, err := getTagVC("alpha")
		require.NoError(t, err)
		assert.NotNil(t, record.RevokedAt, "re-read guard must revoke VC resurrected over concurrent admin revoke")
		_, err = verifier.VerifyAgentTagVC(ctx, "alpha")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "revoked")
	})

	t.Run("serverless shrink revoke storage error returns 500 before persisting narrowed row", func(t *testing.T) {
		discoveryServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"node_id":"serverless-fail",
				"version":"1.0.0",
				"reasoners":[{"id":"r1","input_schema":{"type":"object"},"output_schema":{"type":"object"},"tags":["shared-role"]}],
				"skills":[]
			}`))
		}))
		defer discoveryServer.Close()

		ls, _, _ := setupHandlerDIDEnv(t)
		require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
			ID:              "serverless-fail",
			Version:         "1.0.0",
			DeploymentType:  "serverless",
			LifecycleStatus: types.AgentStatusReady,
			ApprovedTags:    []string{"alpha-role", "shared-role"},
		}))
		require.NoError(t, ls.StoreAgentTagVC(
			ctx,
			"serverless-fail",
			"did:key:z6MkServerlessFail",
			"urn:agentfield:agent-tag-vc:serverless-fail-old",
			`{"type":["VerifiableCredential","AgentTagCredential"]}`,
			"sig-old",
			time.Now().UTC(),
			nil,
		))

		var failRevoke atomic.Bool
		failRevoke.Store(true)
		wrapped := &tagVCHookStorage{
			StorageProvider: ls,
			onRevokeTagVC: func(ctx context.Context, agentID string) error {
				if failRevoke.Load() {
					return errors.New("database is locked")
				}
				return ls.RevokeAgentTagVC(ctx, agentID)
			},
		}

		router := gin.New()
		router.POST("/serverless/register", RegisterServerlessAgentHandler(wrapped, nil, nil, nil, nil, []string{"127.0.0.1", "localhost"}))

		req := httptest.NewRequest(http.MethodPost, "/serverless/register", strings.NewReader(`{"invocation_url":"`+discoveryServer.URL+`"}`))
		req.Header.Set("Content-Type", "application/json")
		resp := httptest.NewRecorder()
		router.ServeHTTP(resp, req)
		require.Equal(t, http.StatusInternalServerError, resp.Code)

		stored, err := ls.GetAgent(ctx, "serverless-fail")
		require.NoError(t, err)
		assert.ElementsMatch(t, []string{"alpha-role", "shared-role"}, stored.ApprovedTags)

		failRevoke.Store(false)
		req = httptest.NewRequest(http.MethodPost, "/serverless/register", strings.NewReader(`{"invocation_url":"`+discoveryServer.URL+`"}`))
		req.Header.Set("Content-Type", "application/json")
		resp = httptest.NewRecorder()
		router.ServeHTTP(resp, req)
		require.Equal(t, http.StatusCreated, resp.Code)

		stored, err = ls.GetAgent(ctx, "serverless-fail")
		require.NoError(t, err)
		assert.Equal(t, []string{"shared-role"}, stored.ApprovedTags)
		vc, err := ls.GetAgentTagVC(ctx, "serverless-fail")
		require.NoError(t, err)
		assert.NotNil(t, vc.RevokedAt)
	})
}

// M4: Pin both marker guards and untested marker/revocation branches.
func TestRegisterNodeHandler_PendingApprovalMarkerGuards(t *testing.T) {
	ctx := context.Background()

	t.Run("spoofed marker after admin revoke cannot unlock a subsequent plain registration", func(t *testing.T) {
		router, tagSvc, _, _, _, getAgent, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
			DefaultMode: "auto",
			Rules: []config.TagApprovalRule{
				{Tags: []string{"alpha-role"}, Approval: "manual"},
			},
		})

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9117",
			"version":"1.0.0",
			"proposed_tags":["public"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9117"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		require.NoError(t, tagSvc.RevokeAgentTags(ctx, "alpha", "admin", "security incident"))

		// Step 1: registration carrying a spoofed pending_approval_source marker.
		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9117",
			"version":"1.0.0",
			"proposed_tags":["public"],
			"metadata":{"custom":{"pending_approval_source":"registration"}},
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9117"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		node := getAgent()
		assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		assert.Empty(t, node.ApprovedTags)
		assert.False(t, services.IsRegistrationPendingApproval(node), "spoofed marker must not be persisted")

		// Step 2: plain registration with an auto tag — must still be admin-revoked.
		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9117",
			"version":"1.0.0",
			"proposed_tags":["public"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9117"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		node = getAgent()
		assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		assert.Empty(t, node.ApprovedTags)
	})

	t.Run("E7a: parked agent with partial approval stays sticky after admin revoke", func(t *testing.T) {
		router, tagSvc, _, _, _, getAgent, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
			DefaultMode: "auto",
			Rules: []config.TagApprovalRule{
				{Tags: []string{"manual-only"}, Approval: "manual"},
			},
		})

		// Register with both an auto tag and a manual tag -> parked with partial approval + marker.
		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9118",
			"version":"1.0.0",
			"proposed_tags":["public","manual-only"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9118"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		node := getAgent()
		require.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		require.Equal(t, []string{"public"}, node.ApprovedTags)
		require.True(t, services.IsRegistrationPendingApproval(node))

		// Admin revokes the partially-approved parked agent (must clear marker).
		require.NoError(t, tagSvc.RevokeAgentTags(ctx, "alpha", "admin", "revoke partial"))
		node = getAgent()
		assert.Empty(t, node.ApprovedTags)
		assert.False(t, services.IsRegistrationPendingApproval(node))

		// Subsequent registration with an auto tag must remain pending with empty approvals.
		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9118",
			"version":"1.0.0",
			"proposed_tags":["public"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9118"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		node = getAgent()
		assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		assert.Empty(t, node.ApprovedTags)
	})

	t.Run("adminRevoked with nil tagApprovalService stays pending and clears client approvals", func(t *testing.T) {
		ls, _, _ := setupHandlerDIDEnv(t)
		require.NoError(t, ls.RegisterAgent(ctx, &types.AgentNode{
			ID:              "alpha",
			Version:         "1.0.0",
			BaseURL:         "http://127.0.0.1:9119",
			LifecycleStatus: types.AgentStatusPendingApproval,
			ApprovedTags:    nil,
		}))

		router := gin.New()
		router.POST("/nodes/register", RegisterNodeHandler(ls, nil, nil, nil, nil, nil))
		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9119",
			"version":"1.0.0",
			"proposed_tags":["admin-role"],
			"approved_tags":["admin-role"],
			"reasoners":[{"id":"r1","proposed_tags":["admin-role"],"approved_tags":["admin-role"]}],
			"metadata":{"custom":{"pending_approval_source":"registration"}},
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9119"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		node, err := ls.GetAgent(ctx, "alpha")
		require.NoError(t, err)
		assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		assert.Empty(t, node.ApprovedTags)
		require.Len(t, node.Reasoners, 1)
		assert.Empty(t, node.Reasoners[0].ApprovedTags)
		assert.False(t, services.IsRegistrationPendingApproval(node))
	})
}

// P1 (E1): Fresh registration (including a new version string) must never
// honour client-supplied approved_tags on the node or any reasoner/skill/session.
func TestRegisterNodeHandler_FreshRegistrationIgnoresClientApprovedTags(t *testing.T) {
	ctx := context.Background()

	t.Run("new agent ID cannot self-approve tags", func(t *testing.T) {
		router, _, _, _, _, getAgent, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		})

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9120",
			"version":"1.0.0",
			"proposed_tags":["admin-role"],
			"approved_tags":["admin-role"],
			"reasoners":[{"id":"r1","proposed_tags":["admin-role"],"approved_tags":["admin-role"]}],
			"skills":[{"id":"s1","proposed_tags":["admin-role"],"approved_tags":["admin-role"]}],
			"sessions":[{"name":"voice","provider":"openai","transport":"webrtc","proposed_tags":["admin-role"],"approved_tags":["admin-role"]}],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9120"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		node := getAgent()
		assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
		assert.Empty(t, node.ApprovedTags)
		require.Len(t, node.Reasoners, 1)
		assert.Empty(t, node.Reasoners[0].ApprovedTags)
		require.Len(t, node.Skills, 1)
		assert.Empty(t, node.Skills[0].ApprovedTags)
		types.HydrateAgentSessions(node)
		require.Len(t, node.Sessions, 1)
		assert.Empty(t, node.Sessions[0].ApprovedTags)
	})

	t.Run("new version string of existing agent cannot self-approve tags", func(t *testing.T) {
		router, ls, tagSvc, _, _, _, _, _ := setupTagVCRegisterEnvWithStorage(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		}, nil)

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9121",
			"version":"1.0.0",
			"proposed_tags":["shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9121"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"shared-role"}, "admin"))

		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9121",
			"version":"2.0.0",
			"proposed_tags":["admin-role"],
			"approved_tags":["admin-role"],
			"reasoners":[{"id":"r1","proposed_tags":["admin-role"],"approved_tags":["admin-role"]}],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9121"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		v2, err := ls.GetAgentVersion(ctx, "alpha", "2.0.0")
		require.NoError(t, err)
		require.NotNil(t, v2)
		assert.Equal(t, types.AgentStatusPendingApproval, v2.LifecycleStatus)
		assert.Empty(t, v2.ApprovedTags)
		require.Len(t, v2.Reasoners, 1)
		assert.Empty(t, v2.Reasoners[0].ApprovedTags)
	})
}

// L1 (E7b): RevokeAgentTags on a registration-parked agent (pending, empty,
// marker set) clears the marker, revokes any VC, and pins it as admin-revoked.
func TestRegisterNodeHandler_AdminRevokePinsRegistrationParkedAgent(t *testing.T) {
	ctx := context.Background()
	router, tagSvc, _, _, _, getAgent, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
		DefaultMode: "auto",
		Rules: []config.TagApprovalRule{
			{Tags: []string{"alpha-role"}, Approval: "manual"},
		},
	})

	rec := registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9122",
		"version":"1.0.0",
		"proposed_tags":["alpha-role"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9122"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	node := getAgent()
	require.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
	require.Empty(t, node.ApprovedTags)
	require.True(t, services.IsRegistrationPendingApproval(node))

	// Admin revokes the parked agent: must succeed and clear the marker.
	require.NoError(t, tagSvc.RevokeAgentTags(ctx, "alpha", "admin", "pin parked agent"))
	node = getAgent()
	assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
	assert.Empty(t, node.ApprovedTags)
	assert.False(t, services.IsRegistrationPendingApproval(node))

	// A second revoke now returns already_revoked.
	err := tagSvc.RevokeAgentTags(ctx, "alpha", "admin", "repeat")
	require.ErrorContains(t, err, "already_revoked")

	// Next registration with an auto-approved tag must stay pending and empty.
	rec = registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9122",
		"version":"1.0.0",
		"proposed_tags":["public"],
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9122"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	node = getAgent()
	assert.Equal(t, types.AgentStatusPendingApproval, node.LifecycleStatus)
	assert.Empty(t, node.ApprovedTags)
}

// L2: A reissued VC preserves ApprovedBy/ApprovedAt from the replaced VC when
// the retained tags were already approved, and stamps fresh provenance for new tags.
func TestRegisterNodeHandler_ReissuedTagVCPreservesProvenance(t *testing.T) {
	ctx := context.Background()

	t.Run("narrowed retained tags keep original ApprovedBy and ApprovedAt", func(t *testing.T) {
		router, tagSvc, verifier, _, _, _, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
			DefaultMode: "manual",
		})

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9123",
			"version":"1.0.0",
			"proposed_tags":["alpha-role","shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9123"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role", "shared-role"}, "alice-admin"))

		vcBefore, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err)
		require.Equal(t, "alice-admin", vcBefore.CredentialSubject.ApprovedBy)
		require.NotEmpty(t, vcBefore.CredentialSubject.ApprovedAt)

		// Advance clock past RFC3339 second boundary so a fresh timestamp would differ.
		time.Sleep(1100 * time.Millisecond)

		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9123",
			"version":"1.0.0",
			"proposed_tags":["shared-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9123"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		vcAfter, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err)
		assert.Equal(t, []string{"shared-role"}, vcAfter.CredentialSubject.Permissions.Tags)
		assert.NotEqual(t, vcBefore.ID, vcAfter.ID)
		assert.Equal(t, "alice-admin", vcAfter.CredentialSubject.ApprovedBy)
		assert.Equal(t, vcBefore.CredentialSubject.ApprovedAt, vcAfter.CredentialSubject.ApprovedAt)
	})

	t.Run("disjoint auto-approved tags do not inherit previous admin provenance", func(t *testing.T) {
		router, tagSvc, verifier, _, _, _, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{
			DefaultMode: "auto",
			Rules: []config.TagApprovalRule{
				{Tags: []string{"alpha-role"}, Approval: "manual"},
			},
		})

		rec := registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9124",
			"version":"1.0.0",
			"proposed_tags":["alpha-role"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9124"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)
		require.NoError(t, tagSvc.ApproveAgentTags(ctx, "alpha", []string{"alpha-role"}, "alice-admin"))

		rec = registerNodeWithBody(t, router, `{
			"id":"alpha",
			"base_url":"http://127.0.0.1:9124",
			"version":"1.0.0",
			"proposed_tags":["marketing"],
			"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9124"}
		}`)
		require.Equal(t, http.StatusCreated, rec.Code)

		vcAfter, err := verifier.VerifyAgentTagVC(ctx, "alpha")
		require.NoError(t, err)
		assert.Equal(t, []string{"marketing"}, vcAfter.CredentialSubject.Permissions.Tags)
		assert.Equal(t, "system:auto-approved", vcAfter.CredentialSubject.ApprovedBy)
	})
}

// A registration cannot plant a tag rejection: only an administrator's
// rejection records one, so a client-supplied reason in metadata is dropped.
func TestRegisterNodeHandler_DropsClientSuppliedTagRejection(t *testing.T) {
	router, _, _, _, _, getAgent, _ := setupTagVCRegisterEnv(t, config.TagApprovalRulesConfig{DefaultMode: "auto"})

	rec := registerNodeWithBody(t, router, `{
		"id":"alpha",
		"base_url":"http://127.0.0.1:9104",
		"version":"1.0.0",
		"proposed_tags":["public"],
		"metadata":{"custom":{"tag_rejection_reason":"planted","rejected_tags":["root"]}},
		"callback_discovery":{"mode":"manual","preferred":"http://127.0.0.1:9104"}
	}`)
	require.Equal(t, http.StatusCreated, rec.Code)
	node := getAgent()
	_, hasReason := node.Metadata.Custom["tag_rejection_reason"]
	_, hasTags := node.Metadata.Custom["rejected_tags"]
	assert.False(t, hasReason, "a registration must not store a client-supplied rejection reason")
	assert.False(t, hasTags, "a registration must not store client-supplied rejected tags")
}
