# Shuttle

[![CI](https://github.com/karizzz/shuttle/actions/workflows/ci.yml/badge.svg)](https://github.com/karizzz/shuttle/actions/workflows/ci.yml)
![Go 1.26](https://img.shields.io/badge/Go-1.26-00ADD8?logo=go&logoColor=white)

Shuttle is a Go inference gateway for progressive delivery of LLM backends. It exposes an OpenAI-compatible HTTP endpoint and a unary gRPC service, splits traffic across model versions by weight, mirrors requests asynchronously to shadow candidates, and automatically rolls back or promotes models using canary-versus-baseline error analysis and shadow output-drift metrics.

## Architecture

```mermaid
flowchart LR
	Client["Client (curl, SDK, gRPC)"]
	Ingress["HTTP :8080 & gRPC :50051"]
	Router["gateway.Router"]
	Registry["gateway.ClientRegistry"]
	Primary["Primary Backends (mock or openai)"]
	Shadow["Shadow Backends (async, 5s timeout)"]
	EvalCh["EvalRequest channel"]
	Controller["eval.RollbackController"]
	Config["gateway.ConfigManager (config.json)"]
	Prom["Prometheus & Grafana"]

	Client --> Ingress --> Router
	Router -->|sync weighted or header pin| Registry
	Router -->|async sample_rate| Registry
	Registry --> Primary
	Registry --> Shadow
	Router --> EvalCh --> Controller
	Controller -->|rollback 0% or promote 100%| Config
	Config --> Router
	Router --> Prom
	Controller --> Prom
```

## Capabilities

- **OpenAI-compatible REST and unary gRPC ingress:** `POST /v1/chat/completions` and `gateway.GatewayService/GenerateResponse` share one routing path (`Router.Route`). `GET /healthz` and `GET /readyz` provide container liveness and readiness probes.
- **Weighted traffic splitting and per-request controls:** Route traffic by weight across primary models, pin a specific primary with `X-Model-Version`, or suppress shadow mirroring with `X-Shadow-Disable: true` (supported on HTTP headers and gRPC metadata).
- **Non-blocking shadow evaluation:** Mirror a configurable `sample_rate` of requests in isolated goroutines without adding latency to the primary response.
- **Automated canary rollback and promotion:** Compare each primary canary's error rate with the baseline's over the last 200 requests, and roll the canary back when it is almost certainly worse by more than 2 percentage points (Bayesian Beta-Binomial test, `P >= 0.999`). A circuit breaker rolls back at once when at least half of the canary's last 10 requests fail. Shadow candidates are tracked separately: output similarity (Jaccard and Levenshtein) over a 20-request sliding window (minimum 5 samples), rolled back when error rate reaches 10% or average Jaccard drops below 0.75. After a full 20-request shadow window with under 2% errors and at least 0.85 average Jaccard, promote primary-listed candidates to 100% (or log readiness for shadow-only targets).
- **Multi-provider registry:** Route models to `mock` or `openai` (`OPENAI_API_KEY`) via `config.json`, with fail-fast provider validation on startup and reload.
- **Turnkey observability:** Exports 5 Prometheus metric families and ships an auto-provisioned Grafana dashboard loaded as the home page.

## Quickstart

Start the gateway, load generator, Prometheus, and Grafana in three commands:

```bash
git clone https://github.com/karizzz/shuttle.git
cd shuttle
make up
```

Open Grafana at `http://localhost:3000` (credentials: `admin` / `admin`). Live request rate, latency quantiles, error rate, shadow similarity, and token throughput populate within 15 seconds.

To stop the stack:

```bash
make down
```

To run against real OpenAI models alongside mocks, export `OPENAI_API_KEY`, set `"provider": "openai"` on a primary target in `config.json`, and start locally with `make run-server` (or mount `./config.json:/app/config.json` on `shuttle-server` in `docker-compose.yml`).

## Live Rollback Demo

With the stack running (`make up`), run the fault-injection script:

```bash
make demo
```

What happens:
1. `scripts/demo.sh` verifies `/healthz` and `/readyz`, then collects 30 seconds of healthy baseline traffic (`gpt-4o-prod` at 90%, `gpt-4o-canary` at 10%).
2. The script injects an 80% error rate into `gpt-4o-canary` via `POST /admin/mock` while preserving its 120ms latency.
3. Within 60 seconds, the circuit breaker sees at least 5 of the canary's last 10 requests fail, logs the alert, and sets `gpt-4o-canary` weight to `0%` and `gpt-4o-prod` to `100%`.
4. Watch the error spike and traffic shift in Grafana at `http://localhost:3000`, or follow logs with `make logs`. On exit, the script resets the mock fault settings.

## API Reference

### HTTP Endpoints (`:8080`)

| Endpoint | Method | Description |
| --- | --- | --- |
| `/v1/chat/completions` | `POST` | OpenAI-compatible chat completion (`model` selects the route key). Returns `200`, `400` on invalid input or unknown route or model override, `405` on non-POST, `500` on backend failure. |
| `/healthz` | `GET` | Liveness probe (`200 {"status":"ok"}`). |
| `/readyz` | `GET` | Readiness probe (`200` when routes exist, `503` when empty). |
| `/metrics` | `GET` | Prometheus scrape endpoint. |
| `/admin/mock` | `POST` | Local demo fault injection (`model`, `error_rate`, `drift_rate`, `latency_ms`). |
| `/admin/reload` | `POST` | Reloads `config.json`, validates providers, and syncs `ClientRegistry`. |

Admin endpoints return `405` on any method other than `POST`. To require a token, set `SHUTTLE_ADMIN_TOKEN` on the server. Callers then send `Authorization: Bearer <token>` or get `401`. The `make inject-fault`, `make reset-fault`, `make reload-config`, and `make demo` targets send the header when `SHUTTLE_ADMIN_TOKEN` is set in your shell.

### Request Examples

```bash
# Standard weighted request
make curl-chat

# Pin request to the canary backend (X-Model-Version)
make curl-canary

# Suppress shadow mirroring for a sensitive prompt (X-Shadow-Disable: true)
make curl-no-shadow
```

### Configuration (`config.json`)

If `config.json` is absent at startup, Shuttle writes a default `customer-support` route (omitting the optional `provider` field, which defaults to `"mock"`). Here is an example showing explicit providers:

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

Omitted `provider` fields default to `"mock"`. Supported providers are `"mock"` and `"openai"`.

## Prometheus Metrics

| Metric | Type | Labels |
| --- | --- | --- |
| `shuttle_requests_total` | Counter | `route`, `backend`, `type` |
| `shuttle_request_duration_seconds` | Histogram | `route`, `backend`, `type` |
| `shuttle_tokens_used_total` | Counter | `route`, `backend`, `type` |
| `shuttle_errors_total` | Counter | `route`, `backend`, `type` |
| `shuttle_shadow_similarity` | Gauge | `route`, `shadow_backend`, `metric` |
| `shuttle_eval_dropped_total` | Counter | `route`, `type` |

## Development and Testing

Run static analysis, race-checked unit and HTTP tests, and binary builds:

```bash
make check   # go vet ./... && go test -race -count=1 -v ./...
make build   # builds bin/shuttle-server and bin/shuttle-client
make help    # lists all available Make targets
```

## Design and Documentation

- [Engineering Specification](docs/spec.md): Complete API, routing, concurrency, and observability contracts.
- [ADR 001: Sliding-window rollback controller](docs/decisions/001-sliding-window-rollback.md)
- [ADR 002: Fire-and-forget shadows with shutdown draining](docs/decisions/002-fire-and-forget-shadows.md)
- [ADR 003: Config-driven ClientRegistry for multi-provider dispatch](docs/decisions/003-client-registry-providers.md)

## Project Layout

```text
cmd/
  server/       HTTP + gRPC gateway entrypoint and graceful shutdown
  client/       gRPC load generator for local and Docker demos
internal/
  gateway/      Router, HTTPHandler, ConfigManager, ClientRegistry, Prometheus metrics
  eval/         Jaccard and Levenshtein evaluator, RollbackController (canary analysis, shadow windows)
proto/          gRPC service definition (gateway.proto) and generated Go stubs
grafana/        Auto-provisioned Prometheus datasource and Shuttle dashboard JSON
scripts/        Automated fault-injection rollback demo (demo.sh)
docs/           Engineering specification (spec.md) and Architecture Decision Records
```
