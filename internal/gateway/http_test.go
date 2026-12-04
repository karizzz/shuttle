package gateway

import (
	"bytes"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func newTestHTTPMux(t *testing.T, cfgJSON string, client LLMClient) (*http.ServeMux, *Router) {
	t.Helper()
	router, _ := newTestRouter(t, cfgJSON, client)
	mux := http.NewServeMux()
	NewHTTPHandler(router, router.configManager).RegisterRoutes(mux)
	return mux, router
}

func TestHTTPHandler_HealthAndReadiness(t *testing.T) {
	t.Run("healthz and readyz return 200 when routes exist", func(t *testing.T) {
		mux, _ := newTestHTTPMux(t, `{"support":{"primaries":[{"model":"m1","weight":100}]}}`, &stubLLMClient{response: "ok"})

		for _, tc := range []struct {
			method     string
			path       string
			wantStatus int
			wantBody   string
		}{
			{http.MethodGet, "/healthz", http.StatusOK, "ok"},
			{http.MethodGet, "/readyz", http.StatusOK, "ready"},
			{http.MethodPost, "/healthz", http.StatusMethodNotAllowed, ""},
			{http.MethodPost, "/readyz", http.StatusMethodNotAllowed, ""},
		} {
			rec := httptest.NewRecorder()
			mux.ServeHTTP(rec, httptest.NewRequest(tc.method, tc.path, nil))
			if rec.Code != tc.wantStatus {
				t.Errorf("%s %s status = %d, want %d", tc.method, tc.path, rec.Code, tc.wantStatus)
			}
			if tc.wantBody != "" {
				if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
					t.Errorf("%s Content-Type = %q, want application/json", tc.path, ct)
				}
				var body map[string]string
				if err := json.NewDecoder(rec.Body).Decode(&body); err != nil {
					t.Fatalf("decode %s: %v", tc.path, err)
				}
				if body["status"] != tc.wantBody {
					t.Errorf("%s status field = %q, want %q", tc.path, body["status"], tc.wantBody)
				}
			}
		}
	})

	t.Run("readyz returns 503 with reason when no routes configured", func(t *testing.T) {
		mux, _ := newTestHTTPMux(t, `{}`, &stubLLMClient{response: "ok"})
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("GET /readyz status = %d, want 503", rec.Code)
		}
		var body map[string]string
		if err := json.NewDecoder(rec.Body).Decode(&body); err != nil {
			t.Fatalf("decode /readyz: %v", err)
		}
		if body["status"] != "not ready" || body["reason"] != "no routes configured" {
			t.Errorf("/readyz body = %v, want status='not ready' reason='no routes configured'", body)
		}
	})
}

func TestHTTPHandler_ChatCompletions(t *testing.T) {
	cfg := `{
		"customer-support": {
			"primaries": [
				{"model": "gpt-4o-prod", "weight": 100},
				{"model": "gpt-4o-canary", "weight": 0}
			],
			"shadows": [{"model": "haiku-shadow", "sample_rate": 1.0}]
		}
	}`

	t.Run("extracts last user message, applies defaults, and honors header controls", func(t *testing.T) {
		client := &stubLLMClient{response: "hello from backend", tokens: 42}
		mux, router := newTestHTTPMux(t, cfg, client)

		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{
			"model": "customer-support",
			"messages": [
				{"role": "system", "content": "Be concise"},
				{"role": "user", "content": "First user turn"},
				{"role": "assistant", "content": "Reply"},
				{"role": "user", "content": "Latest user prompt"}
			]
		}`))
		req.Header.Set("X-Model-Version", "gpt-4o-canary")
		req.Header.Set("X-Shadow-Disable", "TRUE")
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, req)
		router.WaitShadows()

		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200; body = %s", rec.Code, rec.Body.String())
		}
		if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
			t.Errorf("Content-Type = %q, want application/json", ct)
		}

		client.mu.Lock()
		gotPrompt, gotTemp, gotMax := client.lastPrompt, client.lastTemp, client.lastMaxTokens
		client.mu.Unlock()
		if gotPrompt != "Latest user prompt" || gotTemp != 0.7 || gotMax != 0 {
			t.Errorf("Generate args = (%q, %v, %d), want (%q, 0.7, 0)", gotPrompt, gotTemp, gotMax, "Latest user prompt")
		}

		var resp chatCompletionResponse
		if err := json.NewDecoder(rec.Body).Decode(&resp); err != nil {
			t.Fatalf("decode response: %v", err)
		}
		if !strings.HasPrefix(resp.ID, "shuttle-") || resp.Object != "chat.completion" || resp.Model != "gpt-4o-canary" {
			t.Errorf("unexpected response metadata: %+v", resp)
		}
		if len(resp.Choices) != 1 || resp.Choices[0].Message.Role != "assistant" ||
			resp.Choices[0].Message.Content != "hello from backend" || resp.Choices[0].FinishReason != "stop" {
			t.Errorf("unexpected choices: %+v", resp.Choices)
		}
		if resp.Usage.TotalTokens != 42 {
			t.Errorf("TotalTokens = %d, want 42", resp.Usage.TotalTokens)
		}
		if client.callCount() != 1 {
			t.Errorf("client callCount = %d, want 1 (shadow should be disabled)", client.callCount())
		}
	})

	errorCases := []struct {
		name       string
		method     string
		body       string
		headers    map[string]string
		clientErr  error
		wantStatus int
		wantType   string
		wantCode   string
	}{
		{
			name:       "method not allowed",
			method:     http.MethodGet,
			wantStatus: http.StatusMethodNotAllowed,
			wantType:   "invalid_request_error",
			wantCode:   "method_not_allowed",
		},
		{
			name:       "malformed JSON body",
			method:     http.MethodPost,
			body:       `{bad json`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
			wantCode:   "invalid_body",
		},
		{
			name:       "missing model",
			method:     http.MethodPost,
			body:       `{"messages":[{"role":"user","content":"hi"}]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
			wantCode:   "missing_model",
		},
		{
			name:       "empty messages",
			method:     http.MethodPost,
			body:       `{"model":"customer-support","messages":[]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
			wantCode:   "missing_messages",
		},
		{
			name:       "no user message",
			method:     http.MethodPost,
			body:       `{"model":"customer-support","messages":[{"role":"system","content":"sys"}]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
			wantCode:   "missing_user_message",
		},
		{
			name:       "empty user content",
			method:     http.MethodPost,
			body:       `{"model":"customer-support","messages":[{"role":"user","content":""}]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
			wantCode:   "empty_user_message",
		},
		{
			name:       "unknown route returns 400",
			method:     http.MethodPost,
			body:       `{"model":"no-such-route","messages":[{"role":"user","content":"hi"}]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
			wantCode:   "route_not_found",
		},
		{
			name:       "invalid X-Model-Version returns 400",
			method:     http.MethodPost,
			body:       `{"model":"customer-support","messages":[{"role":"user","content":"hi"}]}`,
			headers:    map[string]string{"X-Model-Version": "nonexistent"},
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
			wantCode:   "invalid_model_override",
		},
		{
			name:       "backend failure returns 500",
			method:     http.MethodPost,
			body:       `{"model":"customer-support","messages":[{"role":"user","content":"hi"}]}`,
			clientErr:  errors.New("provider 503"),
			wantStatus: http.StatusInternalServerError,
			wantType:   "api_error",
			wantCode:   "inference_failed",
		},
	}

	for _, tc := range errorCases {
		t.Run(tc.name, func(t *testing.T) {
			mux, _ := newTestHTTPMux(t, cfg, &stubLLMClient{err: tc.clientErr})
			req := httptest.NewRequest(tc.method, "/v1/chat/completions", bytes.NewBufferString(tc.body))
			for k, v := range tc.headers {
				req.Header.Set(k, v)
			}
			rec := httptest.NewRecorder()
			mux.ServeHTTP(rec, req)

			if rec.Code != tc.wantStatus {
				t.Fatalf("status = %d, want %d; body = %s", rec.Code, tc.wantStatus, rec.Body.String())
			}
			var errResp chatErrorResponse
			if err := json.NewDecoder(rec.Body).Decode(&errResp); err != nil {
				t.Fatalf("decode error response: %v", err)
			}
			if errResp.Error.Type != tc.wantType || errResp.Error.Code != tc.wantCode {
				t.Errorf("error = (%q, %q), want (%q, %q)", errResp.Error.Type, errResp.Error.Code, tc.wantType, tc.wantCode)
			}
		})
	}
}
