package gateway

import (
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

var (
	// RequestsTotal counts the number of completed inference requests.
	RequestsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "shuttle_requests_total",
			Help: "Total number of LLM inference requests handled.",
		},
		[]string{"route", "backend", "type"}, // type: "primary" or "shadow"
	)

	// RequestDurationSeconds tracks model latencies.
	RequestDurationSeconds = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "shuttle_request_duration_seconds",
			Help:    "Latency of LLM requests in seconds.",
			Buckets: prometheus.DefBuckets,
		},
		[]string{"route", "backend", "type"},
	)

	// TokensUsedTotal tracks cumulative token consumption.
	TokensUsedTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "shuttle_tokens_used_total",
			Help: "Cumulative number of input and output tokens consumed.",
		},
		[]string{"route", "backend", "type"},
	)

	// ErrorsTotal tracks request failures.
	ErrorsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "shuttle_errors_total",
			Help: "Total number of failed LLM requests.",
		},
		[]string{"route", "backend", "type"},
	)

	// ShadowSimilarity Jaccard and Levenshtein scores.
	// Note: We use a Gauge here to track the most recent similarity score for immediate alerting.
	// A Histogram could be used instead to track the distribution of similarity scores over time,
	// but a Gauge is sufficient for point-in-time alerting on drift.
	ShadowSimilarity = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "shuttle_shadow_similarity",
			Help: "Similarity score of the shadow model response compared to the primary model (0.0 to 1.0).",
		},
		[]string{"route", "shadow_backend", "metric"}, // metric: "jaccard" or "levenshtein"
	)

	// EvalDroppedTotal counts EvalRequests dropped because evalChannel was full.
	// Dropped evaluations are invisible to RollbackController, so a rising rate means
	// rollback decisions are based on a partial sample.
	EvalDroppedTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "shuttle_eval_dropped_total",
			Help: "Total number of evaluation requests dropped because the evaluation channel was full.",
		},
		[]string{"route", "type"}, // type: "primary" or "shadow"
	)
)

// RecordRequestMetrics is called by the router after executing an LLM call.
func RecordRequestMetrics(route string, backend string, reqType string, duration time.Duration, tokens uint32, err error) {
	RequestsTotal.WithLabelValues(route, backend, reqType).Inc()
	RequestDurationSeconds.WithLabelValues(route, backend, reqType).Observe(duration.Seconds())
	TokensUsedTotal.WithLabelValues(route, backend, reqType).Add(float64(tokens))

	if err != nil {
		ErrorsTotal.WithLabelValues(route, backend, reqType).Inc()
	}
}

// RecordSimilarityMetric registers computed similarity scores between primary and shadow outputs.
func RecordSimilarityMetric(route string, shadowBackend string, jaccard float64, levenshtein float64) {
	ShadowSimilarity.WithLabelValues(route, shadowBackend, "jaccard").Set(jaccard)
	ShadowSimilarity.WithLabelValues(route, shadowBackend, "levenshtein").Set(levenshtein)
}


