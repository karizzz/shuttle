# ADR 005: Bayesian Canary-vs-Baseline Rollback with a Circuit Breaker

- **Status:** Accepted. Supersedes the primary canary rule in [ADR 001](001-sliding-window-rollback.md).
- **Files:** `internal/eval/stats.go`, `internal/eval/controller.go`

## Context

ADR 001 rolled a canary back when its error rate reached 10% over at least 5 requests. That rule has two problems.

- **It ignores the baseline.** If prod itself fails 12% of the time, a healthy canary is rolled back. If prod fails 1% and the canary 8%, the canary stays.
- **It reacts to noise.** With 5 samples, 1 error is already 20%. Two bad requests in a row roll back a healthy canary.

The controller needs to answer one question: is the canary's error rate worse than the baseline's, by an amount that matters?

## Decision

Compare the canary with the baseline. Keep a separate circuit breaker for outright failure.

1. **Who is judged.** The active primary with the highest weight (first in config order on a tie) is the baseline and is never rolled back. Every other primary with `weight > 0` is a canary. A canary's comparison group is all other active primaries, pooled. A model at weight `0` is ignored, so requests pinned to it with `X-Model-Version` do not pollute any window.
2. **Windows.** Each primary keeps its last 200 outcomes as booleans in a ring. The old window stored whole requests, prompts and responses included.
3. **Statistical check.** With a uniform `Beta(1, 1)` prior on each error rate, `ProbCanaryWorse` returns `P(p_canary > p_baseline + 0.02 | data)`. The controller rolls the canary back when that reaches `0.999`, once the canary and the pooled baseline each have at least 20 outcomes. The 0.02 margin means a canary that is worse by a rounding error does not count as a regression.
4. **Circuit breaker.** If at least 5 of the canary's last 10 requests failed, roll back at once. This looks only at recent requests, so a canary that was healthy for 190 requests and then fails outright is not diluted by its history. It ignores the baseline and needs no baseline samples.
5. **Client cancellations are not errors.** The router no longer reports a primary request that failed because the client cancelled. Otherwise a burst of disconnects looks like a canary failure.

`ProbCanaryWorse` integrates numerically over 2000 grid cells, so the result is exact enough to test and identical on every run. Tests compare it with closed-form answers: for example `(1-δ)²/2` with no data, and Evan Miller's formula for peaked posteriors. It takes about 44µs per call and runs once per canary request.

## Why the threshold is 0.999, not 0.95

The first version used `0.95`. The rule runs after every canary request, and each extra look gives a healthy canary another chance to look bad by luck. A posterior threshold of 0.95 does not mean a 5% false-positive rate when you check repeatedly.

I measured this with `TestRollbackController_AAFalseRollbackRate`, an A/A simulation. Canary and baseline have the same true error rate, so every rollback is a false one. Each trial sends 400 canary requests (about 4000 requests at a 10% canary share). At a 5% error rate, `0.95` rolled back **31%** of healthy canaries in a 100-trial run. The 300-trial sweep below measured 27.3% for the same setting, which is the same result within sampling noise.

A one-off parameter sweep, run with a throwaway copy of this test, picked the replacement. Rows below use the 2% margin and 20-sample minimums unless noted. "Power" is the share of canaries at 15% errors, against a 5% baseline, that were rolled back within 400 canary requests.

| Threshold | Margin | False rollbacks at 5% errors | Power | Median canary requests to roll back |
| --- | --- | --- | --- | --- |
| 0.95 | 0.02 | 27.3% | 100% | 24 |
| 0.99 | 0.02 | 8.3% | 100% | 44 |
| 0.95 | 0.05 | 3.0% | 100% | 41 |
| 0.99 | 0.05 | 0.3% | 97.0% | 96 |
| **0.999** | **0.02** | **0.7%** | **98.5%** | **83** |
| 0.999 | 0.05 | 0.0% | 89.0% | 137 |

The sweep, the 44µs timing and the detection medians were measured once on a laptop and are not reproduced by the repo's tests. The A/A test is.

I chose `0.999` with the 2% margin. A 5% margin also kept false rollbacks low, but it misses more of the smaller regressions: at 0.99 it caught only 78.5% of 2% → 10% regressions. That sweep used 300 trials per cell, so treat differences of a percentage point as noise.

The final configuration, measured with `-aa-trials=2000`:

| True error rate (both sides) | False rollbacks | Of those, circuit breaker |
| --- | --- | --- |
| 1% | 0 / 2000 (0.0%) | 0 |
| 5% | 27 / 2000 (1.4%) | 19 |

With the breaker switched off, the Bayesian rule alone gave 8 / 2000 (0.4%) at a 5% error rate.

Reproduce with `go test -run AAFalseRollbackRate -v ./internal/eval -aa-trials=2000` (about 70 seconds). The default of 100 trials runs in `make check`.

## Alternatives

- **Keep the fixed 10% threshold.** Simple, but it cannot tell a bad canary from a bad day for everyone.
- **Fixed-horizon z-test.** Valid only if you look once at a preset sample size. Rollback decisions are made continuously, so its error guarantees do not hold here.
- **Sequential probability ratio test (SPRT).** Built for continuous monitoring, but it needs a specific alternative rate to test against. A posterior with an empirical false-rollback check is easier to explain and tune. I do not claim the posterior rule is sequentially safe. I measured how it behaves instead.

## Consequences

- **A real regression takes time to detect.** A canary at 15% against a 5% baseline rolls back after a median of 83 canary requests. A 2% → 10% regression takes about 105. At the demo's 10% canary share, 83 canary requests is about 830 requests. The circuit breaker covers failures that cannot wait.
- **The windows cover different amounts of time.** A canary at 10% of traffic fills its 200-request window about ten times more slowly than the baseline fills its own. The comparison is valid as a comparison of rates, but the two sides are not time-aligned, so a canary that broke recently is diluted by its older, healthy outcomes. The breaker exists for exactly that case.
- **The breaker does not compare against the baseline.** It accounts for most false rollbacks at a 5% error rate: 19 of 27. During a provider-wide outage it rolls the canary back along with everything else. Reverting to the baseline is the safe state, so I accept this. A higher baseline error rate makes it worse, so raise `breakerErrorRate` if your prod error rate is routinely above 5%.
- **State is in memory.** Windows reset on restart, as in ADR 001. A model whose weight reaches `0` also loses its window, so re-enabling it starts clean.
- **Shadow evaluation is unchanged.** It keeps the 20-request window with the 10% error and 0.75 Jaccard thresholds.
