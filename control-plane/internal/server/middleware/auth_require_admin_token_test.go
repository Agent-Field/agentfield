package middleware

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

// RequireAdminToken fails closed: an unconfigured admin token is a 403 rather
// than a fall back to the global API key, and only an exact X-Admin-Token match
// reaches the handler.
func TestRequireAdminToken(t *testing.T) {
	tests := []struct {
		name        string
		adminToken  string
		headerToken string
		wantStatus  int
		wantError   string
		wantCalled  bool
	}{
		{
			name:       "no admin token configured fails closed",
			adminToken: "",
			wantStatus: http.StatusForbidden,
			wantError:  "admin_token_required",
			wantCalled: false,
		},
		{
			name:        "configured token, header missing is forbidden",
			adminToken:  "admin-secret",
			headerToken: "",
			wantStatus:  http.StatusForbidden,
			wantError:   "forbidden",
			wantCalled:  false,
		},
		{
			name:        "configured token, wrong value is forbidden",
			adminToken:  "admin-secret",
			headerToken: "wrong-secret",
			wantStatus:  http.StatusForbidden,
			wantError:   "forbidden",
			wantCalled:  false,
		},
		{
			name:        "configured token, matching header passes through",
			adminToken:  "admin-secret",
			headerToken: "admin-secret",
			wantStatus:  http.StatusOK,
			wantCalled:  true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gin.SetMode(gin.TestMode)
			router := gin.New()
			called := false
			router.Use(RequireAdminToken(tt.adminToken))
			router.GET("/admin/nodes/suspend", func(c *gin.Context) {
				called = true
				c.String(http.StatusOK, "ok")
			})

			req := httptest.NewRequest(http.MethodGet, "/admin/nodes/suspend", nil)
			if tt.headerToken != "" {
				req.Header.Set("X-Admin-Token", tt.headerToken)
			}
			recorder := httptest.NewRecorder()
			router.ServeHTTP(recorder, req)

			require.Equal(t, tt.wantStatus, recorder.Code)
			require.Equal(t, tt.wantCalled, called, "handler must run only on a matching admin token")
			if tt.wantError != "" {
				var body map[string]interface{}
				require.NoError(t, json.Unmarshal(recorder.Body.Bytes(), &body))
				require.Equal(t, tt.wantError, body["error"])
			}
		})
	}
}

// A configured admin token must not be satisfiable through the Bearer header
// or the query string; RequireAdminToken only reads X-Admin-Token.
func TestRequireAdminToken_IgnoresBearerAndQuery(t *testing.T) {
	gin.SetMode(gin.TestMode)
	called := false
	router := gin.New()
	router.Use(RequireAdminToken("admin-secret"))
	router.GET("/admin/nodes/suspend", func(c *gin.Context) {
		called = true
		c.String(http.StatusOK, "ok")
	})

	req := httptest.NewRequest(http.MethodGet, "/admin/nodes/suspend?admin_token=admin-secret", nil)
	req.Header.Set("Authorization", "Bearer admin-secret")
	recorder := httptest.NewRecorder()
	router.ServeHTTP(recorder, req)

	require.False(t, called)
	require.Equal(t, http.StatusForbidden, recorder.Code)
	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(recorder.Body.Bytes(), &body))
	require.Equal(t, "forbidden", body["error"])
}
