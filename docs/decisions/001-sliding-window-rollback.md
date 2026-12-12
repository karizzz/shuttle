# ADR 001: Sliding-Window Rollback Controller with Error and Drift Separation

- **Status:** Accepted. Primary canary rollback (item 1) is superseded by [ADR 005](005-bayesian-canary-analysis.md).
- **Files:** `internal/eval/controller.go`, `internal/eval/evaluator.go`

## Context

Shuttle needs automated rollback and promotion decisions for canary and shadow LLM models without depending on an external alertmanager webhook loop. Two failure modes matter: hard backend errors (HTTP 5xx, timeouts) and silent output regressions (semantic drift where a model returns `200 OK` with degraded text).

## Decision

Evaluate each candidate model over a bounded in-memory sliding window (`windowSize = 20`, `minSamples = 5`) inside `eval.RollbackController`:

1. **Primary canary rollback:** Originally, active primary canaries (`0 < weight < 100`) rolled back to `0%` when error rate reached `>= 10%` once at least 5 samples existed. ADR 005 replaces this with a canary-versus-baseline comparison.
2. **Shadow rollback and promotion:** Shadow evaluations trigger rollback when error rate reaches `>= 10%` or average Jaccard similarity drops below `0.75` (minimum 5 samples), and trigger promotion after a full 20-sample window with error rate `< 2%` and average Jaccard `>= 0.85`. Models listed in `primaries` have their weight updated (`0%` or `100%`), while shadow-only targets log their verdict without mutating primary weights.
3. **Error and drift separation:** Failed shadow calls increment `ErrorCount` without inserting `0.0` into `TotalJaccard` or `shuttle_shadow_similarity`.
4. **Window reset:** Triggering a rollback or promotion clears that model's window so re-enabling the candidate starts clean.

## Consequences

- **Predictable memory and latency:** Each shadow candidate holds at most 20 `EvalRequest` entries and precomputed Jaccard scores, avoiding recomputation on eviction.
- **No false drift alerts from transient errors:** A single shadow timeout in 11 requests does not pull average similarity below `0.75`.
- **Tradeoff:** Window state is in-memory and resets on server restart. A multi-replica production deployment would need shared state or external Prometheus recording rules.
