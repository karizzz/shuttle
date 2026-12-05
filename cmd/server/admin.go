package main

import (
	"crypto/sha256"
	"crypto/subtle"
	"fmt"
	"log"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/karizzz/shuttle/internal/gateway"
)

// registerAdminRoutes mounts the POST-only /admin/* demo endpoints on mux. ServeMux method
// patterns answer other methods with 405 and an Allow: POST header.
// If token is non-empty, every admin request must send "Authorization: Bearer <token>".
// An empty token leaves the endpoints open for zero-config local development.
func registerAdminRoutes(mux *http.ServeMux, mockLLM *gateway.MockLLMClient, cm *gateway.ConfigManager, cr *gateway.ClientRegistry, hasOpenAIKey bool, token string) {
	if token == "" {
		log.Println("[WARN] SHUTTLE_ADMIN_TOKEN is unset: /admin/* endpoints accept unauthenticated requests")
	}

	// Example: curl -X POST "http://localhost:8080/admin/mock?model=gpt-4o-canary&error_rate=0.8&latency_ms=200"
	mux.HandleFunc("POST /admin/mock", requireAdmin(token, func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		model := q.Get("model")
		if model == "" {
			http.Error(w, "model parameter is required", http.StatusBadRequest)
			return
		}

		config := &gateway.MockModelConfig{}
		if v := q.Get("error_rate"); v != "" {
			val, err := strconv.ParseFloat(v, 64)
			if err != nil {
				http.Error(w, "invalid error_rate value", http.StatusBadRequest)
				return
			}
			config.ErrorRate = val
		}
		if v := q.Get("drift_rate"); v != "" {
			val, err := strconv.ParseFloat(v, 64)
			if err != nil {
				http.Error(w, "invalid drift_rate value", http.StatusBadRequest)
				return
			}
			config.DriftRate = val
		}
		if v := q.Get("latency_ms"); v != "" {
			val, err := strconv.Atoi(v)
			if err != nil {
				http.Error(w, "invalid latency_ms value", http.StatusBadRequest)
				return
			}
			config.Latency = time.Duration(val) * time.Millisecond
		}

		mockLLM.SetConfig(model, config)
		log.Printf("[ADMIN] Updated configuration for mock model %s: latency=%v error_rate=%.2f drift_rate=%.2f",
			model, config.Latency, config.ErrorRate, config.DriftRate)
		fmt.Fprintf(w, "Successfully updated mock settings for %s:\nLatency: %v\nError Rate: %.2f\nDrift Rate: %.2f\n",
			model, config.Latency, config.ErrorRate, config.DriftRate)
	}))

	// Reload replaces the routing config but does not reset RollbackController sliding windows.
	mux.HandleFunc("POST /admin/reload", requireAdmin(token, func(w http.ResponseWriter, r *http.Request) {
		if err := cm.Load(); err != nil {
			http.Error(w, fmt.Sprintf("failed to reload config: %v", err), http.StatusInternalServerError)
			return
		}
		syncModelProviders(cm, cr, hasOpenAIKey)
		w.Write([]byte("Successfully loaded config.json from disk"))
	}))
}

// requireAdmin rejects requests without a matching bearer token with 401 when token is set.
// Both sides are hashed first so the comparison takes constant time regardless of the
// token's length. The scheme name is case-insensitive (RFC 7235).
func requireAdmin(token string, next http.HandlerFunc) http.HandlerFunc {
	want := sha256.Sum256([]byte(token))
	return func(w http.ResponseWriter, r *http.Request) {
		if token != "" {
			scheme, presented, _ := strings.Cut(r.Header.Get("Authorization"), " ")
			got := sha256.Sum256([]byte(presented))
			if !strings.EqualFold(scheme, "Bearer") || subtle.ConstantTimeCompare(got[:], want[:]) != 1 {
				w.Header().Set("WWW-Authenticate", "Bearer")
				http.Error(w, "unauthorized", http.StatusUnauthorized)
				return
			}
		}
		next(w, r)
	}
}
