package storage

import (
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"

	"github.com/stretchr/testify/require"
)

// registerTestVersion inserts one agent_nodes row with an explicit registered_at
// so tests control registration order deterministically.
func registerTestVersion(t *testing.T, ls *LocalStorage, id, version string, registeredAt time.Time) {
	t.Helper()

	err := ls.RegisterAgent(t.Context(), &types.AgentNode{
		ID:           id,
		Version:      version,
		BaseURL:      "http://localhost:0",
		RegisteredAt: registeredAt,
		HealthStatus: "healthy",
	})
	require.NoError(t, err)
}

// GetAgent must return the most recently registered version when an agent
// has no unversioned row (registered_at wins over string order).
func TestGetAgent_ReturnsNewestRegisteredVersion(t *testing.T) {
	ls, _ := setupLocalStorage(t)

	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	registerTestVersion(t, ls, "alpha", "1.0.0", base)
	registerTestVersion(t, ls, "alpha", "1.1.0", base.Add(1*time.Hour))

	got, err := ls.GetAgent(t.Context(), "alpha")
	require.NoError(t, err)
	require.Equal(t, "1.1.0", got.Version)
}

// Registration time must win over string order: "1.9.0" registered after
// "1.10.0" is the newest, even though "1.10.0" sorts first as a string.
func TestGetAgent_RegistrationTimeWinsOverStringOrder(t *testing.T) {
	ls, _ := setupLocalStorage(t)

	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	registerTestVersion(t, ls, "beta", "1.10.0", base)
	registerTestVersion(t, ls, "beta", "1.9.0", base.Add(1*time.Hour))

	got, err := ls.GetAgent(t.Context(), "beta")
	require.NoError(t, err)
	require.Equal(t, "1.9.0", got.Version)
}

// An unversioned row keeps winning, exactly as before: GetAgent returns it
// even when a versioned row was registered more recently.
func TestGetAgent_PrefersUnversionedRow(t *testing.T) {
	ls, _ := setupLocalStorage(t)

	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	registerTestVersion(t, ls, "gamma", "1.0.0", base)
	registerTestVersion(t, ls, "gamma", "", base.Add(1*time.Hour))
	registerTestVersion(t, ls, "gamma", "1.1.0", base.Add(2*time.Hour))

	got, err := ls.GetAgent(t.Context(), "gamma")
	require.NoError(t, err)
	require.Equal(t, "", got.Version)
}
