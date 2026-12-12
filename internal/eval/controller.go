package eval

import (
	"fmt"
	"log"
	"sync"

	"github.com/karizzz/shuttle/internal/gateway"
)

// ModelWindowMetrics tracks sliding window metrics of a candidate model.
type ModelWindowMetrics struct {
	RouteKey       string
	Model          string
	Requests       []gateway.EvalRequest
	JaccardScores  []float64 // Pre-computed jaccard scores, aligned 1:1 with Requests
	MaxSize        int
	ErrorCount     int
	TotalJaccard   float64
}

// errWindow is a fixed-size ring of request outcomes, where true means the request failed.
type errWindow struct {
	failed []bool
	next   int // slot the next outcome overwrites
	n      int // outcomes held, up to len(failed)
}

func newErrWindow(size int) *errWindow {
	return &errWindow{failed: make([]bool, size)}
}

func (w *errWindow) add(failed bool) {
	w.failed[w.next] = failed
	w.next = (w.next + 1) % len(w.failed)
	w.n = min(w.n+1, len(w.failed))
}

// counts returns how many of the most recent k outcomes failed, and how many outcomes
// that covers (fewer than k while the window is still filling).
func (w *errWindow) counts(k int) (errs, n int) {
	n = min(k, w.n)
	for i := 1; i <= n; i++ {
		if w.failed[(w.next-i+len(w.failed))%len(w.failed)] {
			errs++
		}
	}
	return errs, n
}

// RollbackController listens to evaluation results and triggers configuration updates.
//
// Primary traffic (EvalRequest.ShadowModel == "") is judged statistically: a canary rolls back
// when its error rate is probably worse than the other primaries' by more than regressionMargin,
// or immediately when the circuit breaker sees it failing outright. Shadow traffic is judged
// on the simpler fixed thresholds (windowSize, minSamples, maxErrorRate, minSimilarity).
type RollbackController struct {
	mu            sync.Mutex
	configManager *gateway.ConfigManager
	evalChan      <-chan gateway.EvalRequest
	windows       map[string]*ModelWindowMetrics // shadow windows, key: route_key + ":shadow:" + model

	// Shadow thresholds.
	windowSize    int     // Shadow window length
	minSamples    int     // Minimum shadow requests before triggering evaluations
	maxErrorRate  float64 // Shadow error rate threshold for rollback (e.g. 0.10 for 10%)
	minSimilarity float64 // Minimum average shadow similarity for rollback (e.g. 0.75)

	// Primary canary-vs-baseline thresholds.
	primaryWindows     map[string]*errWindow // key: route_key + ":primary:" + model
	primaryWindowSize  int                   // Outcomes kept per primary model
	minCanarySamples   int                   // Canary outcomes required before the Bayesian check
	minBaselineSamples int                   // Pooled baseline outcomes required before the Bayesian check
	regressionMargin   float64               // Absolute error-rate increase the canary may add (e.g. 0.02)
	rollbackProb       float64               // Roll back when P(canary worse by margin) reaches this
	breakerWindow      int                   // Most recent canary outcomes the circuit breaker inspects
	breakerErrorRate   float64               // Roll back immediately at this error rate over breakerWindow
}

// NewRollbackController creates a new controller.
func NewRollbackController(cm *gateway.ConfigManager, evalChan <-chan gateway.EvalRequest) *RollbackController {
	return &RollbackController{
		configManager: cm,
		evalChan:      evalChan,
		windows:       make(map[string]*ModelWindowMetrics),
		windowSize:    20,   // Keep last 20 shadow requests
		minSamples:    5,    // Evaluate shadows after 5 requests to avoid noise
		maxErrorRate:  0.10, // Rollback shadow candidate if error rate >= 10%
		minSimilarity: 0.75, // Rollback if similarity drops < 75%

		primaryWindows:     make(map[string]*errWindow),
		primaryWindowSize:  200,
		minCanarySamples:   20,
		minBaselineSamples: 20,
		regressionMargin:   0.02,
		rollbackProb:       0.999,
		breakerWindow:      10,
		breakerErrorRate:   0.50,
	}
}

// Start runs the controller's listener loop.
func (rc *RollbackController) Start() {
	log.Println("[CONTROLLER] Starting shadow evaluation & rollback loop...")
	go func() {
		for req := range rc.evalChan {
			rc.processRequest(req)
		}
	}()
}

// isInPrimaries checks if a model exists in the primaries list at all (any weight).
func (rc *RollbackController) isInPrimaries(routeKey string, model string) bool {
	rule, exists := rc.configManager.GetRouteRule(routeKey)
	if !exists {
		return false
	}
	for _, p := range rule.Primaries {
		if p.Model == model {
			return true
		}
	}
	return false
}

// processRequest aggregates metrics and performs safety checks.
func (rc *RollbackController) processRequest(req gateway.EvalRequest) {
	rc.mu.Lock()
	defer rc.mu.Unlock()

	if req.ShadowModel == "" {
		rc.processPrimary(req)
		return
	}

	// Case 2: Shadow Model Evaluation
	key := fmt.Sprintf("%s:shadow:%s", req.RouteKey, req.ShadowModel)
	win, exists := rc.windows[key]
	if !exists {
		win = &ModelWindowMetrics{
			RouteKey: req.RouteKey,
			Model:    req.ShadowModel,
			MaxSize:  rc.windowSize,
		}
		rc.windows[key] = win
	}

	// Compute similarity.
	// Only compute when both primary and shadow succeeded. If the shadow errored,
	// we track the error via ErrorCount rather than artificially zeroing the similarity,
	// which would skew the average similarity metric and conflate errors with drift.
	jaccard := 0.0
	levenshtein := 0.0
	shadowErrored := req.ShadowErr != nil
	if req.PrimaryErr == nil && !shadowErrored {
		jaccard, levenshtein = EvaluateSimilarity(req.PrimaryText, req.ShadowText)
	}

	// Record to Prometheus gauges (only meaningful when both succeeded)
	if !shadowErrored {
		gateway.RecordSimilarityMetric(req.RouteKey, req.ShadowModel, jaccard, levenshtein)
	}

	// Add to sliding window. Store the pre-computed jaccard score to avoid expensive
	// recalculation during eviction.
	win.Requests = append(win.Requests, req)
	win.JaccardScores = append(win.JaccardScores, jaccard)
	if !shadowErrored {
		win.TotalJaccard += jaccard
	}
	if shadowErrored {
		win.ErrorCount++
	}

	// Evict oldest if max size exceeded
	if len(win.Requests) > win.MaxSize {
		oldest := win.Requests[0]
		oldJaccard := win.JaccardScores[0]
		win.Requests = win.Requests[1:]
		win.JaccardScores = win.JaccardScores[1:]

		// Subtract from counters using the stored jaccard value instead of recalculating
		if oldest.ShadowErr == nil {
			win.TotalJaccard -= oldJaccard
		}
		if oldest.ShadowErr != nil {
			win.ErrorCount--
		}
	}

	totalSamples := len(win.Requests)
	shortID := req.RequestID
	if len(shortID) > 8 {
		shortID = shortID[:8]
	}
	log.Printf("[SHADOW EVAL] Request %s - Route: %s | Primary (%s) vs Shadow (%s) | Jaccard: %.2f | Levenshtein: %.2f | Samples: %d",
		shortID, req.RouteKey, req.PrimaryModel, req.ShadowModel, jaccard, levenshtein, totalSamples)

	// Check safety if we have minimum samples
	if totalSamples >= rc.minSamples {
		errorRate := float64(win.ErrorCount) / float64(totalSamples)

		// Compute average jaccard only over non-error samples to avoid skew
		successSamples := totalSamples - win.ErrorCount
		avgJaccard := 0.0
		if successSamples > 0 {
			avgJaccard = win.TotalJaccard / float64(successSamples)
		}

		// Rollback Trigger 1: High Error Rate
		if errorRate >= rc.maxErrorRate {
			rc.triggerRollback(win.RouteKey, win.Model, fmt.Sprintf("Shadow High Error Rate (%.1f%% >= %.1f%%)", errorRate*100, rc.maxErrorRate*100))
			rc.resetWindow(key)
			return
		}

		// Rollback Trigger 2: Semantic Drift (low similarity)
		if avgJaccard < rc.minSimilarity {
			rc.triggerRollback(win.RouteKey, win.Model, fmt.Sprintf("Shadow Semantic Drift Detected (avg jaccard %.2f < %.2f)", avgJaccard, rc.minSimilarity))
			rc.resetWindow(key)
			return
		}

		// Promotion Check: If shadow reaches MaxSize requests with low error rate and high similarity.
		// We use a < 2% error rate threshold instead of requiring exactly 0% to tolerate
		// occasional transient errors that shouldn't block promotion indefinitely.
		const promotionErrorThreshold = 0.02
		if totalSamples >= rc.windowSize && errorRate < promotionErrorThreshold && avgJaccard >= 0.85 {
			rc.triggerPromotion(win.RouteKey, win.Model, avgJaccard)
			rc.resetWindow(key)
		}
	}
}

// processPrimary records a primary request outcome and, if the model is a canary, decides
// whether to roll it back. The canaries are all active primaries except the one with the
// highest weight (the first in config order on a tie), which is the stable baseline and is
// never judged. The caller holds rc.mu.
func (rc *RollbackController) processPrimary(req gateway.EvalRequest) {
	rule, exists := rc.configManager.GetRouteRule(req.RouteKey)
	if !exists {
		return
	}
	weight, baselineModel, baselineWeight := 0, "", 0
	for _, p := range rule.Primaries {
		if p.Model == req.PrimaryModel {
			weight = p.Weight
		}
		if p.Weight > baselineWeight {
			baselineModel, baselineWeight = p.Model, p.Weight
		}
	}
	key := fmt.Sprintf("%s:primary:%s", req.RouteKey, req.PrimaryModel)
	if weight == 0 {
		// Not a primary, or a model at weight 0 (reached only through X-Model-Version). Drop
		// any window left from before its weight was set to 0 elsewhere, such as a config
		// reload, so re-enabling it starts clean.
		delete(rc.primaryWindows, key)
		return
	}
	win, exists := rc.primaryWindows[key]
	if !exists {
		win = newErrWindow(rc.primaryWindowSize)
		rc.primaryWindows[key] = win
	}
	win.add(req.PrimaryErr != nil)
	if req.PrimaryModel == baselineModel {
		return
	}

	canaryErrs, canaryN := win.counts(rc.primaryWindowSize)

	// Circuit breaker: judge the most recent outcomes alone, so a canary that was healthy
	// for a long time and then fails outright is not diluted by its history.
	if recentErrs, recentN := win.counts(rc.breakerWindow); recentN >= rc.breakerWindow &&
		float64(recentErrs)/float64(recentN) >= rc.breakerErrorRate {
		rc.triggerRollback(req.RouteKey, req.PrimaryModel,
			fmt.Sprintf("Canary Circuit Breaker (%d/%d recent requests failed)", recentErrs, recentN))
		delete(rc.primaryWindows, key)
		return
	}

	// Baseline: every other primary that is still receiving traffic, pooled.
	baseErrs, baseN := 0, 0
	for _, p := range rule.Primaries {
		if p.Model == req.PrimaryModel || p.Weight == 0 {
			continue
		}
		if peer, ok := rc.primaryWindows[fmt.Sprintf("%s:primary:%s", req.RouteKey, p.Model)]; ok {
			errs, n := peer.counts(rc.primaryWindowSize)
			baseErrs += errs
			baseN += n
		}
	}
	if canaryN < rc.minCanarySamples || baseN < rc.minBaselineSamples {
		return
	}

	prob := ProbCanaryWorse(canaryErrs, canaryN, baseErrs, baseN, rc.regressionMargin)
	log.Printf("[CANARY EVAL] Model: %s | Canary errors: %d/%d | Baseline errors: %d/%d | P(worse by >%.0f%%): %.3f",
		req.PrimaryModel, canaryErrs, canaryN, baseErrs, baseN, rc.regressionMargin*100, prob)
	if prob >= rc.rollbackProb {
		rc.triggerRollback(req.RouteKey, req.PrimaryModel,
			fmt.Sprintf("Canary Error Rate Regression (%d/%d vs baseline %d/%d, P=%.3f >= %.2f)",
				canaryErrs, canaryN, baseErrs, baseN, prob, rc.rollbackProb))
		delete(rc.primaryWindows, key)
	}
}

// triggerRollback sets the candidate's weight back to 0%.
func (rc *RollbackController) triggerRollback(routeKey string, model string, reason string) {
	log.Printf("\n==================================================")
	log.Printf("[ALERT] ROLLBACK TRIGGERED for %s on route %s!", model, routeKey)
	log.Printf("[REASON] %s", reason)
	log.Printf("==================================================\n")

	if !rc.isInPrimaries(routeKey, model) {
		log.Printf("[SYSTEM] Shadow model %s failed evaluation. Deactivating shadowing target.", model)
		return
	}

	// Lock order is rc.mu -> cm.mu: processRequest holds rc.mu for the whole call, and
	// UpdateCanaryWeight takes cm.mu. The order is acyclic because ConfigManager never
	// calls back into RollbackController.
	err := rc.configManager.UpdateCanaryWeight(routeKey, model, 0)
	if err != nil {
		log.Printf("[ERROR] Failed to rollback canary weight: %v", err)
	} else {
		log.Printf("[SYSTEM] Successfully updated weights: model %s set to 0%% weight.", model)
	}
}

// triggerPromotion promotes candidate or logs shadow readiness.
func (rc *RollbackController) triggerPromotion(routeKey string, model string, avgJaccard float64) {
	log.Printf("\n==================================================")
	log.Printf("[SUCCESS] EVALUATION PASSED for %s on route %s!", model, routeKey)
	log.Printf("[METRICS] Avg Jaccard Similarity: %.2f (Stable & Accurate)", avgJaccard)
	log.Printf("==================================================\n")

	if !rc.isInPrimaries(routeKey, model) {
		log.Printf("[SYSTEM] Shadow model %s is verified stable. It can now be safely promoted to active canary.", model)
		return
	}

	// Same lock order as triggerRollback: rc.mu is held, UpdateCanaryWeight takes cm.mu.
	err := rc.configManager.UpdateCanaryWeight(routeKey, model, 100)
	if err != nil {
		log.Printf("[ERROR] Failed to promote candidate: %v", err)
	} else {
		log.Printf("[SYSTEM] Successfully updated weights: model %s promoted to 100%% primary.", model)
	}
}

func (rc *RollbackController) resetWindow(key string) {
	delete(rc.windows, key)
}
