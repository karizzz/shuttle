# Shuttle Engineering Specification

**Status:** Active Specification  
**Module:** `github.com/karizzz/shuttle` (Go 1.26)  
**Scope:** LLM inference gateway with weighted traffic splitting, asynchronous shadow evaluation, automated canary analysis and shadow sliding-window rollbacks, Prometheus/Grafana observability, and OpenAI-compatible HTTP + gRPC ingress.

---

## 1. System Architecture

Shuttle exposes one stable ingress endpoint (HTTP `:8080` and unary gRPC `:50051`) behind which traffic is split across model versions and evaluated continuously.

```text
Client (curl / SDK / gRPC)
   │
   ├── HTTP :8080 (/v1/chat/completions, /healthz, /readyz, /metrics, /admin/*)
   └── gRPC :50051 (gateway.GatewayService/GenerateResponse)
         │
         ▼
   internal/gateway.Router
     ├── Primary path (sync)  ──► ClientRegistry ──► MockLLMClient | RealOpenAIClient
     └── Shadow path (async)  ──► ClientRegistry ──► MockLLMClient | RealOpenAIClient
                                        │
                                        ▼ (buffered EvalRequest channel)
                             internal/eval.RollbackController
                               ├── Jaccard + Levenshtein similarity
                               ├── Primary: canary vs. baseline error-rate test (N=200) + circuit breaker
                               ├── Shadow: sliding window (N=20, min=5)
                               └── ConfigManager.UpdateCanaryWeight (0% rollback / 100% promote)
```

### Package Boundaries
| Package | Responsibility |
| --- | --- |
| `cmd/server` | Flag parsing, dependency wiring (`ConfigManager`, `ClientRegistry`, `Router`, `RollbackController`), HTTP + gRPC servers, graceful `SIGINT`/`SIGTERM` shutdown. |
| `cmd/client` | Configurable gRPC load generator (`--addr`, `--loop`, `--count`, `--interval-ms`, `--timeout-ms`). |
| `internal/gateway` | Routing (`router.go`), config persistence & weight rebalancing (`config.go`), LLM clients & provider registry (`client.go`), HTTP REST & health handlers (`http.go`), Prometheus metrics (`telemetry.go`). |
| `internal/eval` | Similarity scoring (`evaluator.go`) and canary-analysis and shadow-evaluation rollback/promotion controller (`controller.go`, `stats.go`). |
| `proto` | Protobuf service contract (`gateway.proto`) and generated Go stubs. |

---

## 2. Configuration Contract (`config.json`)

Routes are keyed by virtual route name (for example, `"customer-support"`):

```json
{
	"customer-support": {
		"primaries": [
			{"model": "gpt-4o-prod", "weight": 90, "provider": "mock"},
			{"model": "gpt-4o-canary", "weight": 10, "provider": "mock"}
		],
		"shadows": [
			{"model": "claude-3-haiku-shadow", "sample_rate": 1.0}
		]
	}
}
```

### Rules & Invariants
1. **Default bootstrap:** If `config.json` does not exist at startup, `NewConfigManager` creates the default `"customer-support"` route (90% `gpt-4o-prod`, 10% `gpt-4o-canary`, 100% shadow to `claude-3-haiku-shadow`) and saves it to disk.
2. **Provider defaults & validation:**
   - `provider` is optional; omitting it defaults to `"mock"`.
   - Supported providers: `"mock"`, `"openai"`.
   - An unknown provider value in `config.json` must fail fast at startup with a clear error rather than silently falling back.
   - If `"openai"` is configured for a model and `OPENAI_API_KEY` is unset, startup logs a warning and falls back to `"mock"` (or fails explicitly if strict mode is later added).
3. **Concurrency:** All reads and writes to `ConfigManager` are protected by `sync.RWMutex`. `GetRouteRule` and `GetAllRouteRules` return safe snapshots.
4. **Weight rebalancing (`UpdateCanaryWeight`):**
   - Setting a model weight to `w` (`0 <= w <= 100`) splits `100-w` across the other primaries in proportion to their current weights. Rollback (`w = 0`) and promotion (`w = 100`) are the same rule. `RollbackController` only passes `0` or `100`.
   - Integer rounding leftovers go to the peer with the highest weight (first in config order on a tie), so weights always sum to `100`.
   - A peer at weight `0` stays at `0`. The one exception: if every other primary is at `0`, the first of them in config order receives `100-w`.
   - On a single-primary route, only that model's weight changes. Rolling it back to `0` leaves the route with no routable weight.
   - Unknown `routeKey` or unknown `modelName` returns a non-nil error without mutating state.
   - Weights change in memory before the config is saved. If the save fails, the change still applies and the returned error says it was not persisted.

---

## 3. Routing & Per-Request Control Contract

### Primary Selection
- Default behavior: weighted random selection across `rule.Primaries` proportional to `Weight`.
- If `routeKey` does not exist, `Router.Route` returns a typed/sentinel not-found error (`ErrRouteNotFound`).
- If the sum of primary weights is `<= 0`, `Router.Route` returns an error.
- **Concurrency invariant:** Random number generation inside `Router` MUST be concurrency-safe under `go test -race ./...` (no unsynchronized shared `*math/rand.Rand`).

### Header / Metadata Overrides (`RouteOptions`)
| Control | HTTP Header | gRPC Metadata Key | Behavior |
| --- | --- | --- | --- |
| Model pinning | `X-Model-Version` | `x-model-version` | Bypasses weighted selection and routes directly to the named primary model. If the model is not in `rule.Primaries`, returns a typed invalid-override error (`ErrInvalidModelOverride`) -> HTTP `400 Bad Request`. Shadow traffic still fires normally. |
| Shadow suppression | `X-Shadow-Disable` | `x-shadow-disable` | When case-insensitively equal to `"true"`, skips all shadow goroutine dispatches for that request. Primary routing is unaffected. |

### Asynchronous Shadow Dispatch
- Fires only after a successful primary response and when `DisableShadow` is `false`.
- Each shadow target runs in its own goroutine with panic recovery and an independent 5-second timeout (`context.Background()` so client disconnects do not abort shadow evaluation).
- Results are pushed non-blockingly to `evalChannel`. When the channel buffer is full, the evaluation is dropped and `shuttle_eval_dropped_total` is incremented. Primary evaluations use the same non-blocking send.

---

## 4. API Contracts

### HTTP Endpoints (Port `:8080`, configurable via `--http-port`)

#### `POST /v1/chat/completions`
OpenAI-compatible inference ingress delegating directly to `Router.Route`.
- **Request JSON:**
  ```json
  {
  	"model": "customer-support",
  	"messages": [{"role": "user", "content": "Hello"}],
  	"temperature": 0.7,
  	"max_tokens": 100
  }
  ```
- **Prompt extraction:** Uses the content of the last message with `"role": "user"`.
- **Defaults:** `temperature = 0.7`, `max_tokens = 0`.
- **Response JSON (`200 OK`):**
  ```json
  {
  	"id": "shuttle-<uuid>",
  	"object": "chat.completion",
  	"created": 1700000000,
  	"model": "gpt-4o-prod",
  	"choices": [
  		{
  			"index": 0,
  			"message": {"role": "assistant", "content": "..."},
  			"finish_reason": "stop"
  		}
  	],
  	"usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 33}
  }
  ```
- **Status Codes (OpenAI error envelope `{"error": {"message", "type", "code"}}`):**
  - `200 OK`: inference succeeded.
  - `400 Bad Request`: invalid JSON, missing `model`, empty `messages`, no `user` message, unknown route key, or invalid `X-Model-Version`.
  - `405 Method Not Allowed`: non-POST request.
  - `500 Internal Server Error`: upstream LLM backend failure.

#### `GET /healthz`
- Returns `200 OK` (`Content-Type: application/json`) with `{"status":"ok"}`.

#### `GET /readyz`
- Returns `200 OK` with `{"status":"ready"}` when `ConfigManager.HasRoutes()` is `true`.
- Returns `503 Service Unavailable` with `{"status":"not ready","reason":"no routes configured"}` otherwise.

#### `GET /metrics`
- Exposes Prometheus scrape metrics via `promhttp.Handler()`.

#### Admin Endpoints (Local Dev / Demo Only)
- `POST /admin/mock?model=<name>&error_rate=<0..1>&drift_rate=<0..1>&latency_ms=<int>` mutates mock model fault settings at runtime.
- `POST /admin/reload` reloads `config.json` from disk.
- **Status codes:**
  - `200 OK`: change applied.
  - `400 Bad Request`: missing `model` or an unparseable parameter on `/admin/mock`.
  - `401 Unauthorized` with `WWW-Authenticate: Bearer`: `SHUTTLE_ADMIN_TOKEN` is set and the request has no matching `Authorization: Bearer <token>` header.
  - `405 Method Not Allowed` with `Allow: POST`: any method other than `POST`.
  - `500 Internal Server Error`: `/admin/reload` failed to load or validate `config.json`.
- **Auth:** When `SHUTTLE_ADMIN_TOKEN` is unset, admin endpoints accept unauthenticated requests and the server logs a warning at startup. Tokens are compared in constant time.

### gRPC Service (Port `:50051`, configurable via `--grpc-port`)
- Unary RPC: `gateway.GatewayService/GenerateResponse(InferenceRequest) returns (InferenceResponse)`.
- Reads `x-model-version` and `x-shadow-disable` from incoming gRPC metadata and calls the same `Router.Route` path.
- Server reflection is enabled.

---

## 5. Evaluation & Automated Rollback Contract

### Similarity Scoring (`internal/eval/evaluator.go`)
- `EvaluateSimilarity(s1, s2)` returns `(jaccard, levenshtein)` in `[0.0, 1.0]`.
- Identical strings (including both empty) return `(1.0, 1.0)`.
- One empty and one non-empty return `(0.0, 0.0)`.
- Jaccard tokenizes lowercase words with leading/trailing punctuation stripped.
- Levenshtein operates on `[]rune` (Unicode-safe) using rolling-row O(min(m, n)) memory.

### Primary Canary Controller (`internal/eval/controller.go`, `internal/eval/stats.go`)
The controller compares each canary's error rate with the baseline's. The **baseline** is the active primary with the highest weight (first in config order on a tie). A **canary** is every other primary with `weight > 0`. A canary's comparison group is all other primaries with `weight > 0`, pooled.

| Parameter | Value | Meaning |
| --- | --- | --- |
| `primaryWindowSize` | `200` | Most recent request outcomes kept per primary model. |
| `minCanarySamples`, `minBaselineSamples` | `20`, `20` | Outcomes required from the canary and from the pooled baseline before the statistical check runs. |
| `regressionMargin` | `0.02` | Absolute error-rate increase the canary may add before it counts as a regression. |
| `rollbackProb` | `0.999` | Roll back when `P(p_canary > p_baseline + regressionMargin \| data) >= 0.999`. Each rate has a uniform `Beta(1, 1)` prior (`ProbCanaryWorse`). |
| `breakerWindow`, `breakerErrorRate` | `10`, `0.50` | Circuit breaker: roll back immediately when at least 50% of the canary's last 10 requests failed. It ignores the baseline. |

The probability is computed on every canary request. The threshold is set high because repeated checks inflate false rollbacks: see `docs/decisions/005-bayesian-canary-analysis.md` for the measured rate.

### Shadow Controller (`internal/eval/controller.go`)
| Parameter | Value | Meaning |
| --- | --- | --- |
| `windowSize` | `20` | Maximum requests retained per shadow model sliding window. |
| `minSamples` | `5` | Minimum samples required before evaluating rollback thresholds. |
| `maxErrorRate` | `0.10` | Trigger rollback when `errors / totalSamples >= 0.10`. |
| `minSimilarity` | `0.75` | Trigger rollback when shadow `avgJaccard < 0.75` (averaged over non-error samples only). |
| Promotion criteria | `totalSamples >= 20`, `errorRate < 0.02`, `avgJaccard >= 0.85` | Trigger promotion. |

### Safety Invariants
1. **Canary vs. Baseline:** Primary-only tracking (`ShadowModel == ""`) records every primary with `weight > 0` and judges only the canaries. The highest-weight primary is the baseline and is never rolled back, even when it fails. A model at weight `0` is ignored, so requests pinned to it with `X-Model-Version` do not enter any window.
2. **Error vs. Drift Separation:** Shadow errors increment `ErrorCount` without recording `0.0` similarity into Prometheus or `avgJaccard`.
3. **Shadow-only targets:** If a shadow model is not in `rule.Primaries`, rollback/promotion logs the verdict without mutating primary weights.
4. **Window Reset:** Triggering rollback or promotion resets that model's sliding window.
5. **Safe Logging:** Request ID formatting must never panic on short IDs (`len(id) < 8`).
6. **Client cancellations:** A primary request that fails because the client cancelled (`context.Canceled`) is not sent to the controller. Deadline timeouts and backend errors are.

---

## 6. Telemetry Contract (`internal/gateway/telemetry.go`)

| Metric Name | Type | Labels |
| --- | --- | --- |
| `shuttle_requests_total` | Counter | `route`, `backend`, `type` (`primary` or `shadow`) |
| `shuttle_request_duration_seconds` | Histogram | `route`, `backend`, `type` |
| `shuttle_tokens_used_total` | Counter | `route`, `backend`, `type` |
| `shuttle_errors_total` | Counter | `route`, `backend`, `type` |
| `shuttle_shadow_similarity` | Gauge | `route`, `shadow_backend`, `metric` (`jaccard` or `levenshtein`) |
| `shuttle_eval_dropped_total` | Counter | `route`, `type` (`primary` or `shadow`) |

---

## 7. Containerization, Grafana & Demo Contract

1. **Dockerfiles:**
   - `Dockerfile`: multi-stage static Go build (`CGO_ENABLED=0`) for `cmd/server`, exposing `8080` and `50051`.
   - `Dockerfile.client`: multi-stage static Go build for `cmd/client`, defaulting `--addr` to `shuttle-server:50051` and `--interval-ms` to `200`. The circuit breaker needs about 10 canary requests, so a 10% canary share needs this pacing for the demo rollback to fit in 60 seconds (about 33 seconds in a local run).
2. **Compose Stack (`docker-compose.yml`):**
   - Services: `shuttle-server`, `shuttle-client`, `prometheus`, `grafana`.
   - `shuttle-server` healthcheck polls `/healthz`; `shuttle-client` starts only after `shuttle-server` is healthy.
   - `prometheus.yml` scrapes `shuttle-server:8080` (single active target, no double-counting).
   - Host ports: `8080` (HTTP), `50051` (gRPC), `9090` (Prometheus), `3000` (Grafana).
3. **Grafana Auto-Provisioning:**
   - `grafana/provisioning/datasources/datasources.yml` configures Prometheus (`http://prometheus:9090`).
   - `grafana/provisioning/dashboards/dashboards.yml` loads `grafana/dashboards/shuttle.json` automatically.
   - Panels cover: Request Rate, P50/P95/P99 Latency, Error Rate, Token Usage, Shadow Similarity (threshold line at `0.75`).
4. **Demo Script (`scripts/demo.sh`):**
   - Runs healthy baseline -> injects `error_rate=0.8` on `gpt-4o-canary` -> waits for automatic rollback (the circuit breaker fires after about 10 canary requests) -> resets mock fault config. Supports `SHUTTLE_HOST` and `SHUTTLE_ADMIN_TOKEN` overrides.

---

## 8. Verification & Quality Gates

Every PR targeting `main` must pass:
1. `make check` (`go vet ./...` and `go test -race -count=1 ./...`) with zero failures and zero data races.
2. `make build` producing clean `cmd/server` and `cmd/client` binaries.
3. For Docker/Grafana changes: `docker compose config` validates cleanly and `docker compose up` reaches healthy status.
4. For docs/README changes: all curl commands, flags, file paths, and metric names match the actual codebase.
