package gateway

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
)

func newTestRouter(t *testing.T, cfgJSON string, client LLMClient) (*Router, chan EvalRequest) {
	t.Helper()
	path := writeTempConfig(t, cfgJSON)
	cm, err := NewConfigManager(path)
	if err != nil {
		t.Fatalf("NewConfigManager() error = %v", err)
	}
	evalCh := make(chan EvalRequest, 128)
	return NewRouter(cm, client, evalCh), evalCh
}

func TestRouter_WeightedDistribution(t *testing.T) {
	client := &stubLLMClient{response: "ok", tokens: 10}
	router, _ := newTestRouter(t, `{
		"customer-support": {
			"primaries": [
				{"model": "gpt-4o-prod", "weight": 90},
				{"model": "gpt-4o-canary", "weight": 10}
			]
		}
	}`, client)

	const iterations = 10000
	counts := map[string]int{}
	for i := 0; i < iterations; i++ {
		res, err := router.Route(context.Background(), "customer-support", "hello", 0.7, 50, RouteOptions{})
		if err != nil {
			t.Fatalf("Route() error = %v", err)
		}
		counts[res.ModelUsed]++
	}

	prodRatio := float64(counts["gpt-4o-prod"]) / iterations
	if prodRatio < 0.87 || prodRatio > 0.93 {
		t.Errorf("gpt-4o-prod ratio = %.4f (counts=%v), expected within [0.87, 0.93]", prodRatio, counts)
	}
}

func TestRouter_OverridesAndErrors(t *testing.T) {
	client := &stubLLMClient{response: "ok", tokens: 12}
	router, evalCh := newTestRouter(t, `{
		"customer-support": {
			"primaries": [
				{"model": "gpt-4o-prod", "weight": 100},
				{"model": "gpt-4o-canary", "weight": 0}
			],
			"shadows": [{"model": "haiku-shadow", "sample_rate": 1.0}]
		},
		"zero-weights": {
			"primaries": [
				{"model": "m1", "weight": 0},
				{"model": "m2", "weight": 0}
			]
		}
	}`, client)

	t.Run("valid model override pins primary and still dispatches shadow", func(t *testing.T) {
		res, err := router.Route(context.Background(), "customer-support", "hi", 0.7, 50, RouteOptions{
			ModelOverride: "gpt-4o-canary",
		})
		if err != nil {
			t.Fatalf("Route() error = %v", err)
		}
		router.WaitShadows()
		if res.ModelUsed != "gpt-4o-canary" {
			t.Errorf("ModelUsed = %q, want %q", res.ModelUsed, "gpt-4o-canary")
		}
		gotShadow := false
		for len(evalCh) > 0 {
			if ev := <-evalCh; ev.ShadowModel == "haiku-shadow" {
				gotShadow = true
			}
		}
		if !gotShadow {
			t.Error("expected shadow traffic to fire normally during X-Model-Version override")
		}
	})

	t.Run("invalid model override returns ErrInvalidModelOverride", func(t *testing.T) {
		_, err := router.Route(context.Background(), "customer-support", "hi", 0.7, 50, RouteOptions{
			ModelOverride: "does-not-exist",
		})
		if !errors.Is(err, ErrInvalidModelOverride) {
			t.Fatalf("Route() err = %v, want ErrInvalidModelOverride", err)
		}
	})

	t.Run("unknown route returns ErrRouteNotFound", func(t *testing.T) {
		_, err := router.Route(context.Background(), "unknown-route", "hi", 0.7, 50, RouteOptions{})
		if !errors.Is(err, ErrRouteNotFound) {
			t.Fatalf("Route() err = %v, want ErrRouteNotFound", err)
		}
	})

	t.Run("all-zero primary weights returns error", func(t *testing.T) {
		_, err := router.Route(context.Background(), "zero-weights", "hi", 0.7, 50, RouteOptions{})
		if err == nil {
			t.Fatal("expected error for all-zero weights, got nil")
		}
	})
}

func TestRouter_ShadowDispatchAndDisable(t *testing.T) {
	tests := []struct {
		name           string
		sampleRate     string
		disableShadow  bool
		wantShadowCall bool
	}{
		{"fires shadow at sample_rate 1.0", "1.0", false, true},
		{"never fires shadow at sample_rate 0.0", "0.0", false, false},
		{"DisableShadow suppresses shadow even at sample_rate 1.0", "1.0", true, false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			client := &stubLLMClient{response: "ok", tokens: 5}
			router, evalCh := newTestRouter(t, `{
				"support": {
					"primaries": [{"model": "gpt-4o-prod", "weight": 100}],
					"shadows": [{"model": "haiku-shadow", "sample_rate": `+tc.sampleRate+`}]
				}
			}`, client)

			_, err := router.Route(context.Background(), "support", "hi", 0.7, 50, RouteOptions{
				DisableShadow: tc.disableShadow,
			})
			if err != nil {
				t.Fatalf("Route() error = %v", err)
			}
			router.WaitShadows()

			gotShadow := false
			for len(evalCh) > 0 {
				ev := <-evalCh
				if ev.ShadowModel == "haiku-shadow" {
					gotShadow = true
				}
			}
			if gotShadow != tc.wantShadowCall {
				t.Errorf("gotShadow = %v, want %v (total client calls=%d)", gotShadow, tc.wantShadowCall, client.callCount())
			}
		})
	}
	t.Run("shadow does not fire when primary fails", func(t *testing.T) {
		client := &stubLLMClient{err: errors.New("primary down")}
		router, _ := newTestRouter(t, `{
			"support": {
				"primaries": [{"model": "gpt-4o-prod", "weight": 100}],
				"shadows": [{"model": "haiku-shadow", "sample_rate": 1.0}]
			}
		}`, client)

		if _, err := router.Route(context.Background(), "support", "hi", 0.7, 50, RouteOptions{}); err == nil {
			t.Fatal("expected primary error")
		}
		router.WaitShadows()
		if client.callCount() != 1 {
			t.Errorf("client callCount = %d, want 1 (shadow must not fire on primary error)", client.callCount())
		}
	})

	t.Run("shadow panic is recovered without crashing or leaking WaitGroup", func(t *testing.T) {
		client := &stubLLMClient{
			fn: func(ctx context.Context, prompt, model string, temp float32, maxTokens uint32) (string, uint32, error) {
				if model == "haiku-shadow" {
					panic("simulated shadow panic")
				}
				return "primary ok", 5, nil
			},
		}
		router, _ := newTestRouter(t, `{
			"support": {
				"primaries": [{"model": "gpt-4o-prod", "weight": 100}],
				"shadows": [{"model": "haiku-shadow", "sample_rate": 1.0}]
			}
		}`, client)

		if _, err := router.Route(context.Background(), "support", "hi", 0.7, 50, RouteOptions{}); err != nil {
			t.Fatalf("Route() error = %v", err)
		}
		router.WaitShadows()
	})
}

func TestRouter_ContextCancellationAndConcurrency(t *testing.T) {
	client := &stubLLMClient{
		fn: func(ctx context.Context, prompt, model string, temp float32, maxTokens uint32) (string, uint32, error) {
			if err := ctx.Err(); err != nil {
				return "", 0, err
			}
			return "resp-" + model, 8, nil
		},
	}
	router, evalCh := newTestRouter(t, `{
		"support": {
			"primaries": [
				{"model": "gpt-4o-prod", "weight": 80},
				{"model": "gpt-4o-canary", "weight": 20}
			],
			"shadows": [{"model": "haiku-shadow", "sample_rate": 1.0}]
		}
	}`, client)

	done := make(chan struct{})
	go func() {
		defer close(done)
		for range evalCh {
		}
	}()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := router.Route(ctx, "support", "hi", 0.7, 50, RouteOptions{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("Route() with cancelled context err = %v, want context.Canceled", err)
	}

	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				if _, err := router.Route(context.Background(), "support", "concurrent", 0.7, 50, RouteOptions{}); err != nil {
					t.Errorf("concurrent Route() error = %v", err)
				}
			}
		}()
	}
	wg.Wait()
	router.WaitShadows()
	close(evalCh)
	<-done
}

func TestRouter_EvalDroppedTotal(t *testing.T) {
	const cfg = `{
		"drop-route": {
			"primaries": [
				{"model": "gpt-4o-prod", "weight": 50},
				{"model": "gpt-4o-canary", "weight": 50}
			],
			"shadows": [{"model": "haiku-shadow", "sample_rate": 1.0}]
		}
	}`
	tests := []struct {
		name        string
		client      *stubLLMClient
		wantPrimary float64
		wantShadow  float64
	}{
		{
			name:        "primary success drops primary and shadow evals",
			client:      &stubLLMClient{response: "ok", tokens: 1},
			wantPrimary: 1,
			wantShadow:  1,
		},
		{
			name:        "primary error drops primary eval and skips shadows",
			client:      &stubLLMClient{err: errors.New("backend down")},
			wantPrimary: 1,
			wantShadow:  0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cm, err := NewConfigManager(writeTempConfig(t, cfg))
			if err != nil {
				t.Fatalf("NewConfigManager() error = %v", err)
			}
			// An unbuffered channel with no reader is always full for a non-blocking send.
			router := NewRouter(cm, tc.client, make(chan EvalRequest))

			primary := EvalDroppedTotal.WithLabelValues("drop-route", "primary")
			shadow := EvalDroppedTotal.WithLabelValues("drop-route", "shadow")
			primaryBefore, shadowBefore := testutil.ToFloat64(primary), testutil.ToFloat64(shadow)

			_, _ = router.Route(context.Background(), "drop-route", "hello", 0.7, 10, RouteOptions{})
			router.WaitShadows()

			if got := testutil.ToFloat64(primary) - primaryBefore; got != tc.wantPrimary {
				t.Errorf("primary drops = %v, want %v", got, tc.wantPrimary)
			}
			if got := testutil.ToFloat64(shadow) - shadowBefore; got != tc.wantShadow {
				t.Errorf("shadow drops = %v, want %v", got, tc.wantShadow)
			}
		})
	}
}

func TestRouter_ClientCancelIsNotReportedToController(t *testing.T) {
	client := &stubLLMClient{
		fn: func(ctx context.Context, prompt, model string, temp float32, maxTokens uint32) (string, uint32, error) {
			if err := ctx.Err(); err != nil {
				return "", 0, err
			}
			return "", 0, errors.New("backend 500")
		},
	}
	router, evalCh := newTestRouter(t, `{
		"support": {
			"primaries": [
				{"model": "gpt-4o-prod", "weight": 50},
				{"model": "gpt-4o-canary", "weight": 50}
			]
		}
	}`, client)

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := router.Route(cancelled, "support", "hi", 0.7, 50, RouteOptions{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("Route() with cancelled context err = %v, want context.Canceled", err)
	}
	if len(evalCh) != 0 {
		t.Errorf("a client-cancelled request produced %d eval events, want 0", len(evalCh))
	}

	if _, err := router.Route(context.Background(), "support", "hi", 0.7, 50, RouteOptions{}); err == nil {
		t.Fatal("Route() error = nil, want the backend error")
	}
	if len(evalCh) != 1 {
		t.Errorf("a genuine backend failure produced %d eval events, want 1", len(evalCh))
	}
}
