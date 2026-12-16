package handlers

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/services"
	"github.com/Agent-Field/agentfield/control-plane/internal/storage"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func setupHandlerDIDEnv(t *testing.T) (*storage.LocalStorage, *services.DIDService, *services.DIDWebService) {
	t.Helper()
	tempDir := t.TempDir()
	ls := storage.NewLocalStorage(storage.LocalStorageConfig{})
	require.NoError(t, ls.Initialize(context.Background(), storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tempDir, "test.db"),
			KVStorePath:  filepath.Join(tempDir, "test.bolt"),
		},
	}))
	t.Cleanup(func() { _ = ls.Close(context.Background()) })

	ksDir := filepath.Join(tempDir, "keys")
	didCfg := &config.DIDConfig{
		Enabled:          true,
		Method:           "did:key",
		KeyAlgorithm:     "Ed25519",
		DerivationMethod: "BIP32",
		KeyRotationDays:  90,
		Keystore: config.KeystoreConfig{
			Type: "local",
			Path: ksDir,
		},
	}
	ks, err := services.NewKeystoreService(&didCfg.Keystore)
	require.NoError(t, err)

	registry := services.NewDIDRegistryWithStorage(ls)
	require.NoError(t, registry.Initialize())

	didSvc := services.NewDIDService(didCfg, ks, registry)
	require.NoError(t, didSvc.Initialize("test-server"))

	didWebSvc := services.NewDIDWebService("localhost:8080", didSvc, ls)
	return ls, didSvc, didWebSvc
}

func setupFailingDIDService(t *testing.T, store storage.StorageProvider) *services.DIDService {
	t.Helper()
	ksDir := filepath.Join(t.TempDir(), "keys")
	// Enabled: true but registry is never initialized for any server ID, so
	// didService.RegisterAgent returns Success: false.
	didCfg := &config.DIDConfig{
		Enabled: true,
		Keystore: config.KeystoreConfig{
			Type: "local",
			Path: ksDir,
		},
	}
	ks, err := services.NewKeystoreService(&didCfg.Keystore)
	require.NoError(t, err)

	registry := services.NewDIDRegistryWithStorage(store)
	return services.NewDIDService(didCfg, ks, registry)
}

func TestRegisterServerlessAgentHandler_DIDSuccessReturnsAgentDID(t *testing.T) {
	gin.SetMode(gin.TestMode)

	discoveryServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.Equal(t, "/discover", r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"node_id":"serverless-did-ok",
			"version":"1.0.0",
			"reasoners":[{"id":"r1","input_schema":{"type":"object"},"output_schema":{"type":"object"}}],
			"skills":[{"id":"s1","input_schema":{"type":"object"}}]
		}`))
	}))
	defer discoveryServer.Close()

	store, didSvc, didWebSvc := setupHandlerDIDEnv(t)

	router := gin.New()
	router.POST("/serverless/register", RegisterServerlessAgentHandler(store, nil, didSvc, nil, didWebSvc, []string{"127.0.0.1", "localhost"}))

	req := httptest.NewRequest(http.MethodPost, "/serverless/register", strings.NewReader(`{"invocation_url":"`+discoveryServer.URL+`"}`))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	require.Equal(t, http.StatusCreated, resp.Code, "body: %s", resp.Body.String())

	var payload map[string]any
	require.NoError(t, json.Unmarshal(resp.Body.Bytes(), &payload))

	storedDID, err := didSvc.GetExistingAgentDID("serverless-did-ok")
	require.NoError(t, err)
	require.NotEmpty(t, storedDID.DID)

	require.Equal(t, storedDID.DID, payload["agent_did"], "serverless registration response must return agent_did")
}

func TestRegisterServerlessAgentHandler_DIDFailureReturnsErrorAndLeavesNoOrphan(t *testing.T) {
	gin.SetMode(gin.TestMode)

	discoveryServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"node_id":"serverless-did-fail",
			"version":"1.0.0",
			"reasoners":[{"id":"r1","input_schema":{"type":"object"},"output_schema":{"type":"object"}}],
			"skills":[]
		}`))
	}))
	defer discoveryServer.Close()

	tempDir := t.TempDir()
	store := storage.NewLocalStorage(storage.LocalStorageConfig{})
	require.NoError(t, store.Initialize(context.Background(), storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tempDir, "test.db"),
			KVStorePath:  filepath.Join(tempDir, "test.bolt"),
		},
	}))
	t.Cleanup(func() { _ = store.Close(context.Background()) })

	failingDID := setupFailingDIDService(t, store)

	router := gin.New()
	router.POST("/serverless/register", RegisterServerlessAgentHandler(store, nil, failingDID, nil, nil, []string{"127.0.0.1", "localhost"}))

	req := httptest.NewRequest(http.MethodPost, "/serverless/register", strings.NewReader(`{"invocation_url":"`+discoveryServer.URL+`"}`))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	require.Equal(t, http.StatusInternalServerError, resp.Code,
		"serverless registration must return an error instead of 201 when DID registration fails; body=%s", resp.Body.String())

	// Node must not be left orphaned without a DID in storage.
	storedNode, err := store.GetAgent(context.Background(), "serverless-did-fail")
	require.True(t, err != nil || storedNode == nil, "failed DID registration must not leave an orphan DID-less node in storage")
}

func TestRegisterNodeHandler_DIDSuccessReturnsAgentDID(t *testing.T) {
	gin.SetMode(gin.TestMode)

	store, didSvc, didWebSvc := setupHandlerDIDEnv(t)

	router := gin.New()
	router.POST("/nodes/register", RegisterNodeHandler(store, nil, didSvc, nil, didWebSvc, nil))

	body := `{
		"id": "standard-did-ok",
		"version": "1.0.0",
		"base_url": "http://127.0.0.1:9191",
		"reasoners": [{"id":"r1","input_schema":{"type":"object"},"output_schema":{"type":"object"}}],
		"skills": []
	}`
	req := httptest.NewRequest(http.MethodPost, "/nodes/register", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	require.Equal(t, http.StatusCreated, resp.Code, "body: %s", resp.Body.String())

	var payload map[string]any
	require.NoError(t, json.Unmarshal(resp.Body.Bytes(), &payload))

	storedDID, err := didSvc.GetExistingAgentDID("standard-did-ok")
	require.NoError(t, err)
	require.NotEmpty(t, storedDID.DID)

	require.Equal(t, storedDID.DID, payload["agent_did"], "standard registration response must return agent_did")
}

func TestRegisterNodeHandler_DIDFailureLeavesNoOrphan(t *testing.T) {
	gin.SetMode(gin.TestMode)

	tempDir := t.TempDir()
	store := storage.NewLocalStorage(storage.LocalStorageConfig{})
	require.NoError(t, store.Initialize(context.Background(), storage.StorageConfig{
		Mode: "local",
		Local: storage.LocalStorageConfig{
			DatabasePath: filepath.Join(tempDir, "test.db"),
			KVStorePath:  filepath.Join(tempDir, "test.bolt"),
		},
	}))
	t.Cleanup(func() { _ = store.Close(context.Background()) })

	failingDID := setupFailingDIDService(t, store)

	router := gin.New()
	router.POST("/nodes/register", RegisterNodeHandler(store, nil, failingDID, nil, nil, nil))

	body := `{
		"id": "standard-did-fail",
		"version": "1.0.0",
		"base_url": "http://127.0.0.1:9192",
		"reasoners": [{"id":"r1","input_schema":{"type":"object"},"output_schema":{"type":"object"}}],
		"skills": []
	}`
	req := httptest.NewRequest(http.MethodPost, "/nodes/register", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	require.Equal(t, http.StatusInternalServerError, resp.Code)

	storedNode, err := store.GetAgent(context.Background(), "standard-did-fail")
	require.True(t, err != nil || storedNode == nil, "failed DID registration must not leave an orphan DID-less node in storage")
}
