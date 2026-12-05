package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/karizzz/shuttle/internal/gateway"
)

const testConfig = `{"customer-support":{"primaries":[{"model":"gpt-4o-prod","weight":90},{"model":"gpt-4o-canary","weight":10}]}}`

func newAdminTestMux(t *testing.T, token string) (*http.ServeMux, *gateway.MockLLMClient, *gateway.ConfigManager, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, []byte(testConfig), 0644); err != nil {
		t.Fatalf("write config: %v", err)
	}
	cm, err := gateway.NewConfigManager(path)
	if err != nil {
		t.Fatalf("NewConfigManager() error = %v", err)
	}
	mock := gateway.NewMockLLMClient()
	mux := http.NewServeMux()
	registerAdminRoutes(mux, mock, cm, gateway.NewClientRegistry(mock), false, token)
	return mux, mock, cm, path
}

func TestAdminRoutes_MethodAndAuth(t *testing.T) {
	const mockPath = "/admin/mock?model=gpt-4o-canary&error_rate=0"
	tests := []struct {
		name       string
		token      string
		method     string
		path       string
		authHeader string
		wantStatus int
		wantHeader [2]string // header name, value
	}{
		{name: "GET mock is rejected", method: http.MethodGet, path: mockPath, wantStatus: http.StatusMethodNotAllowed, wantHeader: [2]string{"Allow", "POST"}},
		{name: "GET reload is rejected", method: http.MethodGet, path: "/admin/reload", wantStatus: http.StatusMethodNotAllowed, wantHeader: [2]string{"Allow", "POST"}},
		{name: "POST without configured token is open", method: http.MethodPost, path: mockPath, wantStatus: http.StatusOK},

		{name: "missing bearer token", token: "s3cret", method: http.MethodPost, path: mockPath, wantStatus: http.StatusUnauthorized, wantHeader: [2]string{"WWW-Authenticate", "Bearer"}},
		{name: "wrong bearer token", token: "s3cret", method: http.MethodPost, path: mockPath, authHeader: "Bearer nope", wantStatus: http.StatusUnauthorized},
		{name: "non-bearer scheme", token: "s3cret", method: http.MethodPost, path: mockPath, authHeader: "Basic s3cret", wantStatus: http.StatusUnauthorized},
		{name: "lowercase bearer scheme", token: "s3cret", method: http.MethodPost, path: mockPath, authHeader: "bearer s3cret", wantStatus: http.StatusOK},
		{name: "correct bearer token", token: "s3cret", method: http.MethodPost, path: mockPath, authHeader: "Bearer s3cret", wantStatus: http.StatusOK},
		{name: "GET with correct token is still rejected", token: "s3cret", method: http.MethodGet, path: mockPath, authHeader: "Bearer s3cret", wantStatus: http.StatusMethodNotAllowed},
		{name: "missing model parameter", method: http.MethodPost, path: "/admin/mock", wantStatus: http.StatusBadRequest},
		{name: "invalid error_rate", method: http.MethodPost, path: "/admin/mock?model=m&error_rate=x", wantStatus: http.StatusBadRequest},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			mux, _, _, _ := newAdminTestMux(t, tc.token)
			req := httptest.NewRequest(tc.method, tc.path, nil)
			if tc.authHeader != "" {
				req.Header.Set("Authorization", tc.authHeader)
			}
			rec := httptest.NewRecorder()
			mux.ServeHTTP(rec, req)

			if rec.Code != tc.wantStatus {
				t.Fatalf("status = %d, want %d (body: %q)", rec.Code, tc.wantStatus, rec.Body.String())
			}
			if name := tc.wantHeader[0]; name != "" && rec.Header().Get(name) != tc.wantHeader[1] {
				t.Errorf("%s header = %q, want %q", name, rec.Header().Get(name), tc.wantHeader[1])
			}
		})
	}
}

func TestAdminRoutes_Effects(t *testing.T) {
	t.Run("mock injects faults into the mock client", func(t *testing.T) {
		mux, mock, _, _ := newAdminTestMux(t, "")
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/admin/mock?model=gpt-4o-canary&error_rate=1", nil))
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		if _, _, err := mock.Generate(context.Background(), "hi", "gpt-4o-canary", 0.7, 10); err == nil {
			t.Error("Generate() error = nil after error_rate=1, want an injected error")
		}
	})

	t.Run("reload applies the config file on disk", func(t *testing.T) {
		mux, _, cm, path := newAdminTestMux(t, "")
		if err := os.WriteFile(path, []byte(`{"customer-support":{"primaries":[{"model":"gpt-4o-prod","weight":100},{"model":"gpt-4o-canary","weight":0}]}}`), 0644); err != nil {
			t.Fatal(err)
		}
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/admin/reload", nil))
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		rule, _ := cm.GetRouteRule("customer-support")
		if rule.Primaries[1].Weight != 0 {
			t.Errorf("canary weight after reload = %d, want 0", rule.Primaries[1].Weight)
		}
	})

	t.Run("reload returns 500 on an invalid config file", func(t *testing.T) {
		mux, _, _, path := newAdminTestMux(t, "")
		if err := os.WriteFile(path, []byte(`{"bad":{"primaries":[{"model":"m","weight":100,"provider":"unknown"}]}}`), 0644); err != nil {
			t.Fatal(err)
		}
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/admin/reload", nil))
		if rec.Code != http.StatusInternalServerError {
			t.Fatalf("status = %d, want 500", rec.Code)
		}
	})
}
