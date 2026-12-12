package gateway

import (
	"context"
	"errors"
	"fmt"
	"log"
	"math/rand/v2"
	"sync"
	"time"

	"github.com/google/uuid"
)

var (
	// ErrRouteNotFound is returned when a requested route key is not configured.
	ErrRouteNotFound = errors.New("route not found")
	// ErrInvalidModelOverride is returned when X-Model-Version names a model not in the route's primaries.
	ErrInvalidModelOverride = errors.New("invalid model override")
)

// RouteResult encapsulates the output of a routed LLM request.
type RouteResult struct {
	Text      string
	Tokens    uint32
	ModelUsed string
	RequestID string
}

// EvalRequest holds the results of both primary and shadow execution for quality evaluation.
type EvalRequest struct {
	RequestID     string
	RouteKey      string
	Prompt        string
	PrimaryModel  string
	PrimaryText   string
	PrimaryTokens uint32
	PrimaryErr    error
	PrimaryDur    time.Duration

	ShadowModel  string
	ShadowText   string
	ShadowTokens uint32
	ShadowErr    error
	ShadowDur    time.Duration
}

// RouteOptions contains optional per-request routing overrides.
// These are typically populated from HTTP headers or gRPC metadata.
type RouteOptions struct {
	ModelOverride  string // If set, bypass weighted selection and route directly to this model (from X-Model-Version header)
	DisableShadow  bool   // If true, skip all shadow dispatch for this request (from X-Shadow-Disable header)
}

// Router coordinates model requests, traffic splitting, and async shadowing.
type Router struct {
	configManager *ConfigManager
	client        LLMClient
	evalChannel   chan<- EvalRequest // Channel to push evaluations to the controller
	shadowWG      sync.WaitGroup
}

// NewRouter creates a new Router.
func NewRouter(cm *ConfigManager, client LLMClient, evalChan chan<- EvalRequest) *Router {
	return &Router{
		configManager: cm,
		client:        client,
		evalChannel:   evalChan,
	}
}

// WaitShadows blocks until all in-flight asynchronous shadow goroutines complete.
// Call this after stopping ingress servers and before closing evalChannel.
func (r *Router) WaitShadows() {
	r.shadowWG.Wait()
}

// Route selects the primary target, executes it synchronously, and dispatches shadow calls asynchronously.
func (r *Router) Route(ctx context.Context, routeKey string, prompt string, temp float32, maxTokens uint32, opt RouteOptions) (*RouteResult, error) {
	requestID := uuid.New().String()

	rule, exists := r.configManager.GetRouteRule(routeKey)
	if !exists {
		return &RouteResult{RequestID: requestID}, fmt.Errorf("%w: '%s' not configured", ErrRouteNotFound, routeKey)
	}

	// Select Primary Backend: use override if provided, otherwise weighted random selection
	var primaryTarget string
	var err error
	if opt.ModelOverride != "" {
		// Validate that the override model exists in the route's primaries
		found := false
		for _, p := range rule.Primaries {
			if p.Model == opt.ModelOverride {
				found = true
				break
			}
		}
		if !found {
			return &RouteResult{RequestID: requestID}, fmt.Errorf("%w: '%s' not found in primaries for route '%s'", ErrInvalidModelOverride, opt.ModelOverride, routeKey)
		}
		primaryTarget = opt.ModelOverride
		log.Printf("[ROUTE] Request %s: using model override %s", requestID[:8], primaryTarget)
	} else {
		primaryTarget, err = r.selectPrimary(rule.Primaries)
		if err != nil {
			return &RouteResult{RequestID: requestID}, fmt.Errorf("failed to select primary backend: %w", err)
		}
	}

	// Execute Primary LLM Request (Synchronously)
	start := time.Now()
	primaryText, primaryTokens, primaryErr := r.client.Generate(ctx, prompt, primaryTarget, temp, maxTokens)
	primaryDur := time.Since(start)

	// Record telemetry metrics for the primary request
	RecordRequestMetrics(routeKey, primaryTarget, "primary", primaryDur, primaryTokens, primaryErr)

	// If the primary failed, report it to the canary controller and return early.
	// A request the client cancelled says nothing about the backend, so it is not reported:
	// a burst of disconnects must not look like a canary failure.
	if primaryErr != nil {
		if len(rule.Primaries) > 1 && !errors.Is(ctx.Err(), context.Canceled) {
			select {
			case r.evalChannel <- EvalRequest{
				RequestID:    requestID,
				RouteKey:     routeKey,
				Prompt:       prompt,
				PrimaryModel: primaryTarget,
				PrimaryErr:   primaryErr,
				PrimaryDur:   primaryDur,
				ShadowModel:  "", // Empty string signifies primary-only tracking
			}:
			default:
				EvalDroppedTotal.WithLabelValues(routeKey, "primary").Inc()
			}
		}
		return &RouteResult{ModelUsed: primaryTarget, RequestID: requestID}, primaryErr
	}

	// Record success to canary controller if we have active split routing
	if len(rule.Primaries) > 1 {
		select {
		case r.evalChannel <- EvalRequest{
			RequestID:     requestID,
			RouteKey:      routeKey,
			Prompt:        prompt,
			PrimaryModel:  primaryTarget,
			PrimaryText:   primaryText,
			PrimaryTokens: primaryTokens,
			PrimaryDur:    primaryDur,
			ShadowModel:   "",
		}:
		default:
			EvalDroppedTotal.WithLabelValues(routeKey, "primary").Inc()
		}
	}

	// Dispatch Shadow LLM Requests (Asynchronously) — unless disabled via header
	if !opt.DisableShadow {
		for _, shadow := range rule.Shadows {
			// Roll the dice based on SampleRate; rand.Float64() is in [0.0, 1.0)
			if rand.Float64() < shadow.SampleRate {
				r.shadowWG.Add(1)
				go func(shTarget ShadowTarget) {
					defer r.shadowWG.Done()
					defer func() {
						if rec := recover(); rec != nil {
							log.Printf("[RECOVERY] Panic prevented in shadow execution: %v", rec)
						}
					}()

					// We intentionally use context.Background() instead of the request ctx here.
					// Shadow requests are "fire-and-forget": even if the client disconnects and
					// the primary ctx is cancelled, we still want the shadow request to complete
					// so we can collect quality metrics and evaluate the candidate model.
					shadowCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
					defer cancel()

					shadowStart := time.Now()
					shadowText, shadowTokens, shadowErr := r.client.Generate(shadowCtx, prompt, shTarget.Model, temp, maxTokens)
					shadowDur := time.Since(shadowStart)

					// Record metrics for the shadow request
					RecordRequestMetrics(routeKey, shTarget.Model, "shadow", shadowDur, shadowTokens, shadowErr)

					// Push results to evaluation engine
					select {
					case r.evalChannel <- EvalRequest{
						RequestID:     requestID,
						RouteKey:      routeKey,
						Prompt:        prompt,
						PrimaryModel:  primaryTarget,
						PrimaryText:   primaryText,
						PrimaryTokens: primaryTokens,
						PrimaryDur:    primaryDur,
						ShadowModel:   shTarget.Model,
						ShadowText:    shadowText,
						ShadowTokens:  shadowTokens,
						ShadowErr:     shadowErr,
						ShadowDur:     shadowDur,
					}:
					default:
						// Evaluation channel full, drop evaluation to avoid blocking shadow goroutine
						EvalDroppedTotal.WithLabelValues(routeKey, "shadow").Inc()
						log.Printf("[WARN] Eval channel full, dropped shadow eval for request %s", requestID)
					}
				}(shadow)
			}
		}
	}

	return &RouteResult{
		Text:      primaryText,
		Tokens:    primaryTokens,
		ModelUsed: primaryTarget,
		RequestID: requestID,
	}, nil
}

// selectPrimary selects a target based on relative weights.
func (r *Router) selectPrimary(targets []BackendTarget) (string, error) {
	totalWeight := 0
	for _, t := range targets {
		totalWeight += t.Weight
	}

	if totalWeight <= 0 {
		return "", fmt.Errorf("no primary targets with weight > 0")
	}

	// Generate random int in [0, totalWeight)
	roll := rand.IntN(totalWeight)
	currentSum := 0
	for _, t := range targets {
		currentSum += t.Weight
		if roll < currentSum {
			return t.Model, nil
		}
	}

	// Fallback to first if routing math fails
	return targets[0].Model, nil
}
