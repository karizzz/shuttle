package eval

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/karizzz/shuttle/internal/gateway"
)

func newTestController(t *testing.T, cfgJSON string) (*RollbackController, *gateway.ConfigManager, chan gateway.EvalRequest) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, []byte(cfgJSON), 0644); err != nil {
		t.Fatalf("write temp config: %v", err)
	}
	cm, err := gateway.NewConfigManager(path)
	if err != nil {
		t.Fatalf("NewConfigManager() error = %v", err)
	}
	ch := make(chan gateway.EvalRequest, 64)
	return NewRollbackController(cm, ch), cm, ch
}

func primaryWeight(t *testing.T, cm *gateway.ConfigManager, route, model string) int {
	t.Helper()
	rule, ok := cm.GetRouteRule(route)
	if !ok {
		t.Fatalf("route %q not found", route)
	}
	for _, p := range rule.Primaries {
		if p.Model == model {
			return p.Weight
		}
	}
	t.Fatalf("model %q not found in primaries for %q", model, route)
	return -1
}

const twoPrimaryConfig = `{
	"customer-support": {
		"primaries": [
			{"model": "gpt-4o-prod", "weight": 90},
			{"model": "gpt-4o-canary", "weight": 10}
		],
		"shadows": [
			{"model": "claude-3-haiku-shadow", "sample_rate": 1.0}
		]
	}
}`

func TestRollbackController_CanaryErrorRateRollbackAndWindowReset(t *testing.T) {
	rc, cm, _ := newTestController(t, twoPrimaryConfig)

	// 4 requests (< minSamples=5) with 100% errors must NOT trigger rollback yet.
	for i := 0; i < 4; i++ {
		rc.processRequest(gateway.EvalRequest{
			RequestID:    "short",
			RouteKey:     "customer-support",
			PrimaryModel: "gpt-4o-canary",
			PrimaryErr:   errors.New("500 upstream"),
		})
	}
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
		t.Fatalf("weight after 4 samples = %d, want 10 (below minSamples)", w)
	}

	// 5th sample reaches minSamples with >= 10% error rate -> rollback to 0, prod -> 100.
	rc.processRequest(gateway.EvalRequest{
		RequestID:    "req-00005",
		RouteKey:     "customer-support",
		PrimaryModel: "gpt-4o-canary",
		PrimaryErr:   errors.New("500 upstream"),
	})
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 0 {
		t.Errorf("canary weight after rollback = %d, want 0", w)
	}
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-prod"); w != 100 {
		t.Errorf("prod weight after rollback = %d, want 100", w)
	}

	// Re-enabling canary and sending 1 error must NOT immediately re-trigger rollback (window was reset).
	if err := cm.UpdateCanaryWeight("customer-support", "gpt-4o-canary", 10); err != nil {
		t.Fatalf("re-enable canary: %v", err)
	}
	rc.processRequest(gateway.EvalRequest{
		RequestID:    "after-reset",
		RouteKey:     "customer-support",
		PrimaryModel: "gpt-4o-canary",
		PrimaryErr:   errors.New("single error after reset"),
	})
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
		t.Errorf("canary weight after 1 post-reset error = %d, want 10 (window should be reset)", w)
	}
}

func TestRollbackController_IgnoresStablePrimaryModel(t *testing.T) {
	rc, cm, _ := newTestController(t, `{
		"customer-support": {
			"primaries": [
				{"model": "gpt-4o-prod", "weight": 100},
				{"model": "gpt-4o-canary", "weight": 0}
			]
		}
	}`)

	for i := 0; i < 10; i++ {
		rc.processRequest(gateway.EvalRequest{
			RequestID:    "req-12345678",
			RouteKey:     "customer-support",
			PrimaryModel: "gpt-4o-prod",
			PrimaryErr:   errors.New("transient error"),
		})
	}
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-prod"); w != 100 {
		t.Fatalf("stable 100%% primary weight changed to %d, want 100", w)
	}
}

func TestRollbackController_ShadowDecisionsAndBoundaries(t *testing.T) {
	t.Run("semantic drift below 0.75 rolls back primary candidate", func(t *testing.T) {
		rc, cm, _ := newTestController(t, twoPrimaryConfig)
		for i := 0; i < 5; i++ {
			rc.processRequest(gateway.EvalRequest{
				RequestID:    "id1", // short ID verifies no slice panic
				RouteKey:     "customer-support",
				PrimaryModel: "gpt-4o-prod",
				PrimaryText:  "reset your password in account settings",
				ShadowModel:  "gpt-4o-canary",
				ShadowText:   "completely unrelated hallucinated output",
			})
		}
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 0 {
			t.Errorf("canary weight after semantic drift = %d, want 0", w)
		}
	})

	t.Run("shadow high error rate rolls back primary candidate", func(t *testing.T) {
		rc, cm, _ := newTestController(t, twoPrimaryConfig)
		for i := 0; i < 5; i++ {
			rc.processRequest(gateway.EvalRequest{
				RequestID:    "req-12345678",
				RouteKey:     "customer-support",
				PrimaryModel: "gpt-4o-prod",
				PrimaryText:  "normal response",
				ShadowModel:  "gpt-4o-canary",
				ShadowErr:    errors.New("shadow 500"),
			})
		}
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 0 {
			t.Errorf("canary weight after shadow error rollback = %d, want 0", w)
		}
	})

	t.Run("shadow errors do not dilute avgJaccard into false drift rollback", func(t *testing.T) {
		rc, cm, _ := newTestController(t, twoPrimaryConfig)
		// Jaccard("a b c d e", "a b c d") = 4/5 = 0.80 (>= 0.75 rollback, < 0.85 promote).
		// 10 successes at 0.80 + 1 shadow error = 1/11 (9.1% < 10% error threshold).
		// If the error were counted as 0.0 similarity, avgJaccard would drop to 8.0/11 = 0.727 < 0.75.
		for i := 0; i < 10; i++ {
			rc.processRequest(gateway.EvalRequest{
				RequestID:    "req-12345678",
				RouteKey:     "customer-support",
				PrimaryModel: "gpt-4o-prod",
				PrimaryText:  "a b c d e",
				ShadowModel:  "gpt-4o-canary",
				ShadowText:   "a b c d",
			})
		}
		rc.processRequest(gateway.EvalRequest{
			RequestID:    "req-err-11",
			RouteKey:     "customer-support",
			PrimaryModel: "gpt-4o-prod",
			PrimaryText:  "a b c d e",
			ShadowModel:  "gpt-4o-canary",
			ShadowErr:    errors.New("transient shadow error"),
		})
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
			t.Errorf("canary weight = %d, want 10 (error must not skew avgJaccard below 0.75)", w)
		}
	})

	t.Run("full window with 0.80 similarity neither promotes nor rolls back", func(t *testing.T) {
		rc, cm, _ := newTestController(t, twoPrimaryConfig)
		for i := 0; i < 20; i++ {
			rc.processRequest(gateway.EvalRequest{
				RequestID:    "req-12345678",
				RouteKey:     "customer-support",
				PrimaryModel: "gpt-4o-prod",
				PrimaryText:  "a b c d e",
				ShadowModel:  "gpt-4o-canary",
				ShadowText:   "a b c d",
			})
		}
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
			t.Errorf("canary weight at 0.80 similarity = %d, want 10 (must stay in [0.75, 0.85) band)", w)
		}
	})

	t.Run("full window with high similarity and low error promotes candidate to 100", func(t *testing.T) {
		rc, cm, _ := newTestController(t, twoPrimaryConfig)
		for i := 0; i < 20; i++ {
			rc.processRequest(gateway.EvalRequest{
				RequestID:    "req-12345678",
				RouteKey:     "customer-support",
				PrimaryModel: "gpt-4o-prod",
				PrimaryText:  "Your password reset link has been sent to your email.",
				ShadowModel:  "gpt-4o-canary",
				ShadowText:   "Your password reset link has been sent to your email.",
			})
		}
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 100 {
			t.Errorf("canary weight after promotion = %d, want 100", w)
		}
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-prod"); w != 0 {
			t.Errorf("prod weight after promotion = %d, want 0", w)
		}
	})

	t.Run("shadow-only model never mutates primary weights", func(t *testing.T) {
		rc, cm, _ := newTestController(t, twoPrimaryConfig)
		for i := 0; i < 5; i++ {
			rc.processRequest(gateway.EvalRequest{
				RequestID:    "req-12345678",
				RouteKey:     "customer-support",
				PrimaryModel: "gpt-4o-prod",
				PrimaryText:  "normal response",
				ShadowModel:  "claude-3-haiku-shadow",
				ShadowErr:    errors.New("shadow timeout"),
			})
		}
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-prod"); w != 90 {
			t.Errorf("prod weight = %d, want 90 (unchanged)", w)
		}
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
			t.Errorf("canary weight = %d, want 10 (unchanged)", w)
		}
	})
}

func TestRollbackController_SlidingWindowEviction(t *testing.T) {
	rc, cm, _ := newTestController(t, twoPrimaryConfig)

	sendOK := func() {
		rc.processRequest(gateway.EvalRequest{
			RequestID:    "ok-12345678",
			RouteKey:     "customer-support",
			PrimaryModel: "gpt-4o-prod",
			PrimaryText:  "identical text",
			ShadowModel:  "gpt-4o-canary",
			ShadowText:   "identical text",
		})
	}

	// Send 10 successes, then 1 error (1/11 = 9.1% < 10% rollback), then 9 successes.
	// At 20 samples: 1/20 = 5% error rate (>= 2% promotion threshold, < 10% rollback) -> no action.
	for i := 0; i < 10; i++ {
		sendOK()
	}
	rc.processRequest(gateway.EvalRequest{
		RequestID:    "err-11",
		RouteKey:     "customer-support",
		PrimaryModel: "gpt-4o-prod",
		PrimaryText:  "identical text",
		ShadowModel:  "gpt-4o-canary",
		ShadowErr:    errors.New("single transient error"),
	})
	for i := 0; i < 9; i++ {
		sendOK()
	}
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
		t.Fatalf("weight at 20 samples (1/20 error) = %d, want 10", w)
	}

	// 10 more successes shift the error to position 0 (still in window) -> still no promotion.
	for i := 0; i < 10; i++ {
		sendOK()
	}
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
		t.Fatalf("weight before error eviction = %d, want 10", w)
	}

	// Next success evicts the error at position 0 -> window is 20/20 clean -> promotes to 100.
	sendOK()
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 100 {
		t.Errorf("canary weight after evicting old error = %d, want 100", w)
	}
}

func TestRollbackController_StartLoopConcurrency(t *testing.T) {
	rc, cm, ch := newTestController(t, twoPrimaryConfig)
	rc.Start()

	for i := 0; i < 5; i++ {
		ch <- gateway.EvalRequest{
			RequestID:    "loop-1234",
			RouteKey:     "customer-support",
			PrimaryModel: "gpt-4o-canary",
			PrimaryErr:   errors.New("canary failure"),
		}
	}
	close(ch)

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if primaryWeight(t, cm, "customer-support", "gpt-4o-canary") == 0 {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("Start() loop did not roll back canary weight to 0 within 2s (got %d)",
		primaryWeight(t, cm, "customer-support", "gpt-4o-canary"))
}
