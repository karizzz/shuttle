package eval

import (
	"bytes"
	"errors"
	"flag"
	"log"
	"math/rand/v2"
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

// sendPrimary feeds one primary-only outcome for model into the controller.
func sendPrimary(rc *RollbackController, model string, failed bool) {
	req := gateway.EvalRequest{RequestID: "req-12345678", RouteKey: "customer-support", PrimaryModel: model}
	if failed {
		req.PrimaryErr = errors.New("500 upstream")
	}
	rc.processRequest(req)
}

func TestRollbackController_CircuitBreakerAndWindowReset(t *testing.T) {
	rc, cm, _ := newTestController(t, twoPrimaryConfig)

	// 9 failures (< breakerWindow=10) must NOT trigger the breaker.
	for i := 0; i < 9; i++ {
		sendPrimary(rc, "gpt-4o-canary", true)
	}
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
		t.Fatalf("weight after 9 failures = %d, want 10 (below breakerWindow)", w)
	}

	// The 10th failure fills the breaker window at 100% errors -> rollback to 0, prod -> 100.
	sendPrimary(rc, "gpt-4o-canary", true)
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 0 {
		t.Errorf("canary weight after rollback = %d, want 0", w)
	}
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-prod"); w != 100 {
		t.Errorf("prod weight after rollback = %d, want 100", w)
	}

	// Re-enabling the canary and sending 1 failure must NOT re-trigger rollback (window was reset).
	if err := cm.UpdateCanaryWeight("customer-support", "gpt-4o-canary", 10); err != nil {
		t.Fatalf("re-enable canary: %v", err)
	}
	sendPrimary(rc, "gpt-4o-canary", true)
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
		t.Errorf("canary weight after 1 post-reset failure = %d, want 10 (window should be reset)", w)
	}
}

func TestRollbackController_CircuitBreakerIgnoresHealthyHistory(t *testing.T) {
	rc, cm, _ := newTestController(t, twoPrimaryConfig)

	// 190 healthy canary requests fill most of the 200-request window.
	for i := 0; i < 190; i++ {
		sendPrimary(rc, "gpt-4o-canary", false)
	}
	// 4 failures: 4/10 recent is below 50%, and 4/194 overall is far below it.
	for i := 0; i < 4; i++ {
		sendPrimary(rc, "gpt-4o-canary", true)
	}
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
		t.Fatalf("weight after 4 failures = %d, want 10", w)
	}
	// The 5th failure makes 5 of the last 10 fail, so the breaker fires even though the
	// whole window is 97% healthy.
	sendPrimary(rc, "gpt-4o-canary", true)
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 0 {
		t.Errorf("canary weight = %d, want 0 (breaker must not be diluted by healthy history)", w)
	}
}

func TestRollbackController_BayesianRegression(t *testing.T) {
	t.Run("sustained regression rolls back, but not before 20 canary samples", func(t *testing.T) {
		rc, cm, _ := newTestController(t, twoPrimaryConfig)
		rolledBackAt := 0
		for i := 0; i < 200 && rolledBackAt == 0; i++ {
			sendPrimary(rc, "gpt-4o-prod", i%50 == 0)  // baseline: 2% errors
			sendPrimary(rc, "gpt-4o-canary", i%7 == 0) // canary: ~14% errors, never 5 of 10 in a row
			if primaryWeight(t, cm, "customer-support", "gpt-4o-canary") == 0 {
				rolledBackAt = i + 1
			}
		}
		if rolledBackAt == 0 {
			t.Fatal("canary at ~14% errors vs 2% baseline was never rolled back")
		}
		if rolledBackAt < rc.minCanarySamples {
			t.Errorf("rolled back after %d canary samples, want at least %d", rolledBackAt, rc.minCanarySamples)
		}
	})

	t.Run("equal error rates are never rolled back", func(t *testing.T) {
		rc, cm, _ := newTestController(t, twoPrimaryConfig)
		for i := 0; i < 200; i++ {
			sendPrimary(rc, "gpt-4o-prod", i%20 == 0)
			sendPrimary(rc, "gpt-4o-canary", i%20 == 0)
		}
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
			t.Errorf("canary weight = %d, want 10 (5%% vs 5%% is not a regression)", w)
		}
	})

	t.Run("one error in five canary samples is noise", func(t *testing.T) {
		rc, cm, _ := newTestController(t, twoPrimaryConfig)
		for i := 0; i < 200; i++ {
			sendPrimary(rc, "gpt-4o-prod", false)
		}
		for i := 0; i < 5; i++ {
			sendPrimary(rc, "gpt-4o-canary", i == 0)
		}
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
			t.Errorf("canary weight = %d, want 10 (too few samples to judge)", w)
		}
	})
}

func TestRollbackController_BaselinePooling(t *testing.T) {
	const threePrimaryConfig = `{
		"customer-support": {
			"primaries": [
				{"model": "peer-a", "weight": 45},
				{"model": "peer-b", "weight": 45},
				{"model": "gpt-4o-canary", "weight": 10},
				{"model": "old-canary", "weight": 0}
			]
		}
	}`
	// Canary fails on every third request: ~33% errors, but never 5 of any 10.
	runCanary := func(rc *RollbackController) {
		for i := 0; i < 20; i++ {
			sendPrimary(rc, "gpt-4o-canary", i%3 == 0)
		}
	}

	t.Run("peers are pooled to reach the baseline minimum", func(t *testing.T) {
		rc, cm, _ := newTestController(t, threePrimaryConfig)
		for i := 0; i < 15; i++ {
			sendPrimary(rc, "peer-a", false)
			sendPrimary(rc, "peer-b", false)
		}
		runCanary(rc)
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 0 {
			t.Errorf("canary weight = %d, want 0 (30 pooled healthy baseline samples vs 33%% canary errors)", w)
		}
	})

	t.Run("one peer alone is too little baseline data", func(t *testing.T) {
		rc, cm, _ := newTestController(t, threePrimaryConfig)
		for i := 0; i < 15; i++ {
			sendPrimary(rc, "peer-a", false)
		}
		runCanary(rc)
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
			t.Errorf("canary weight = %d, want 10 (only 15 baseline samples, below the minimum of 20)", w)
		}
	})

	t.Run("a model at weight 0 does not join the baseline", func(t *testing.T) {
		rc, cm, _ := newTestController(t, threePrimaryConfig)
		for i := 0; i < 30; i++ {
			sendPrimary(rc, "peer-a", false)
			sendPrimary(rc, "old-canary", true) // reached only via X-Model-Version; must be ignored
		}
		runCanary(rc)
		if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 0 {
			t.Errorf("canary weight = %d, want 0 (failures of a weight-0 model must not inflate the baseline)", w)
		}
	})
}

// breakerCounter is a log sink that counts rollbacks attributed to the circuit breaker.
type breakerCounter struct{ n int }

func (c *breakerCounter) Write(p []byte) (int, error) {
	if bytes.Contains(p, []byte("Circuit Breaker")) {
		c.n++
	}
	return len(p), nil
}

var aaTrials = flag.Int("aa-trials", 100, "A/A simulation trials per error rate (use 2000+ to measure the rate for the ADR)")

// TestRollbackController_AAFalseRollbackRate runs the whole primary path (windows, Bayesian
// check, circuit breaker) on canary and baseline streams with the SAME true error rate. Every
// rollback is a false positive. The check runs after every canary request, so this measures
// the false-rollback rate under continuous monitoring, not a single fixed-horizon test.
func TestRollbackController_AAFalseRollbackRate(t *testing.T) {
	breakers := &breakerCounter{}
	log.SetOutput(breakers)
	t.Cleanup(func() { log.SetOutput(os.Stderr) })

	const (
		canaryRequests = 400 // about 4000 requests at a 10% canary share
		canaryShare    = 0.10
	)
	// maxFalseRate bounds the measured rate. Runs at -aa-trials=2000 gave 0.0% at 1% errors and
	// 1.4% at 5% errors (see docs/decisions/005-bayesian-canary-analysis.md). The 5% bound leaves
	// headroom for the small default sample and still fails the 0.95 threshold, which measured 31%.
	// The last case disables the breaker so the Bayesian threshold alone is measured: 0.4% at
	// -aa-trials=2000, against 8.3% for a 0.99 threshold, which the 3% bound rejects.
	tests := []struct {
		name         string
		errorRate    float64
		noBreaker    bool
		maxFalseRate float64
	}{
		{name: "error rate 1%", errorRate: 0.01, maxFalseRate: 0.05},
		{name: "error rate 5%", errorRate: 0.05, maxFalseRate: 0.05},
		{name: "error rate 5%, breaker off", errorRate: 0.05, noBreaker: true, maxFalseRate: 0.03},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewPCG(uint64(tc.errorRate*1000), 42))
			falseRollbacks := 0
			breakers.n = 0
			for trial := 0; trial < *aaTrials; trial++ {
				rc, cm, _ := newTestController(t, twoPrimaryConfig)
				if tc.noBreaker {
					rc.breakerErrorRate = 2 // unreachable: an error rate never exceeds 1
				}
				for sent := 0; sent < canaryRequests; {
					model := "gpt-4o-prod"
					if rng.Float64() < canaryShare {
						model = "gpt-4o-canary"
						sent++
					}
					sendPrimary(rc, model, rng.Float64() < tc.errorRate)
					if model == "gpt-4o-canary" && primaryWeight(t, cm, "customer-support", model) == 0 {
						falseRollbacks++
						break
					}
				}
			}
			rate := float64(falseRollbacks) / float64(*aaTrials)
			t.Logf("false rollbacks: %d/%d (%.1f%%), %d by the circuit breaker, over %d canary requests per trial",
				falseRollbacks, *aaTrials, rate*100, breakers.n, canaryRequests)
			if rate > tc.maxFalseRate {
				t.Errorf("false-rollback rate = %.1f%%, want at most %.1f%%", rate*100, tc.maxFalseRate*100)
			}
		})
	}
}

func TestRollbackController_WeightZeroClearsStaleWindow(t *testing.T) {
	rc, cm, _ := newTestController(t, twoPrimaryConfig)
	for i := 0; i < 9; i++ {
		sendPrimary(rc, "gpt-4o-canary", true)
	}
	// An operator zeroes the canary outside the controller (for example by editing config.json
	// and reloading), then re-enables it.
	if err := cm.UpdateCanaryWeight("customer-support", "gpt-4o-canary", 0); err != nil {
		t.Fatal(err)
	}
	sendPrimary(rc, "gpt-4o-canary", true) // pinned request at weight 0: must be ignored
	if err := cm.UpdateCanaryWeight("customer-support", "gpt-4o-canary", 10); err != nil {
		t.Fatal(err)
	}
	sendPrimary(rc, "gpt-4o-canary", true)
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-canary"); w != 10 {
		t.Errorf("canary weight = %d, want 10 (the 9 old failures must not count after re-enabling)", w)
	}
}

func TestRollbackController_NeverJudgesHighestWeightPrimary(t *testing.T) {
	rc, cm, _ := newTestController(t, twoPrimaryConfig)
	// The 90% primary fails every request while the canary stays healthy. It is the baseline,
	// so it must keep its weight: failing over is not a canary rollback.
	for i := 0; i < 100; i++ {
		sendPrimary(rc, "gpt-4o-prod", true)
		sendPrimary(rc, "gpt-4o-canary", false)
	}
	if w := primaryWeight(t, cm, "customer-support", "gpt-4o-prod"); w != 90 {
		t.Errorf("prod weight = %d, want 90 (the baseline is never rolled back)", w)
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

	for i := 0; i < 10; i++ {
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
