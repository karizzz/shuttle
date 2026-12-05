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

// RollbackController listens to evaluation results and triggers configuration updates.
type RollbackController struct {
	mu            sync.Mutex
	configManager *gateway.ConfigManager
	evalChan      <-chan gateway.EvalRequest
	windows       map[string]*ModelWindowMetrics // key: route_key + ":" + model
	windowSize    int
	minSamples    int     // Minimum requests before triggering evaluations
	maxErrorRate  float64 // Error rate threshold for rollback (e.g. 0.10 for 10%)
	minSimilarity float64 // Minimum average similarity for rollback (e.g. 0.70)
}

// NewRollbackController creates a new controller.
func NewRollbackController(cm *gateway.ConfigManager, evalChan <-chan gateway.EvalRequest) *RollbackController {
	return &RollbackController{
		configManager: cm,
		evalChan:      evalChan,
		windows:       make(map[string]*ModelWindowMetrics),
		windowSize:    20,   // Keep last 20 requests
		minSamples:    5,    // Evaluate after 5 requests to avoid noise
		maxErrorRate:  0.10, // Rollback if error rate >= 10%
		minSimilarity: 0.75, // Rollback if similarity drops < 75%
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

// isPrimaryCandidate checks if a model is currently a canary (weight > 0 and weight < 100) in the given route.
func (rc *RollbackController) isPrimaryCandidate(routeKey string, model string) bool {
	rule, exists := rc.configManager.GetRouteRule(routeKey)
	if !exists {
		return false
	}
	for _, p := range rule.Primaries {
		if p.Model == model && p.Weight > 0 && p.Weight < 100 {
			return true
		}
	}
	return false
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

	// Case 1: Primary Canary/Active split tracking
	if req.ShadowModel == "" {
		if !rc.isPrimaryCandidate(req.RouteKey, req.PrimaryModel) {
			return // Ignore stable production model requests
		}

		key := fmt.Sprintf("%s:canary:%s", req.RouteKey, req.PrimaryModel)
		win, exists := rc.windows[key]
		if !exists {
			win = &ModelWindowMetrics{
				RouteKey: req.RouteKey,
				Model:    req.PrimaryModel,
				MaxSize:  rc.windowSize,
			}
			rc.windows[key] = win
		}

		// Add to sliding window
		win.Requests = append(win.Requests, req)
		if req.PrimaryErr != nil {
			win.ErrorCount++
		}

		// Evict oldest
		if len(win.Requests) > win.MaxSize {
			oldest := win.Requests[0]
			win.Requests = win.Requests[1:]
			if oldest.PrimaryErr != nil {
				win.ErrorCount--
			}
		}

		totalSamples := len(win.Requests)
		errorRate := float64(win.ErrorCount) / float64(totalSamples)
		log.Printf("[CANARY EVAL] Model: %s | Errors: %d/%d (%.1f%%) | Samples: %d", req.PrimaryModel, win.ErrorCount, totalSamples, errorRate*100, totalSamples)

		if totalSamples >= rc.minSamples {
			if errorRate >= rc.maxErrorRate {
				rc.triggerRollback(win.RouteKey, win.Model, fmt.Sprintf("Canary High Error Rate (%.1f%% >= %.1f%%)", errorRate*100, rc.maxErrorRate*100))
				rc.resetWindow(key)
			}
		}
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
