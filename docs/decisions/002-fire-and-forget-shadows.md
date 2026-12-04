# ADR 002: Fire-and-Forget Shadow Execution with Shutdown Draining

- **Status:** Accepted
- **Files:** `internal/gateway/router.go`, `cmd/server/main.go`

## Context

Shadow mirroring lets operators evaluate a candidate model on production prompts without exposing users to its output. If shadow calls ran synchronously or inherited the caller's request context, slow shadow models would inflate user latency and client disconnects would abort evaluation telemetry. Conversely, untracked background goroutines can send on a closed `evalChannel` during server shutdown.

## Decision

1. **Decoupled context:** Each shadow call runs in a goroutine with `context.WithTimeout(context.Background(), 5*time.Second)` and panic recovery (`recover()`).
2. **Non-blocking telemetry push:** Shadow results push to `evalChannel` with a `select` `default` branch so a full buffer drops telemetry instead of stalling goroutines.
3. **Ordered graceful shutdown:** `Router` tracks shadow goroutines with a `sync.WaitGroup` exposed via `WaitShadows()`. On `SIGINT` or `SIGTERM`, `cmd/server/main.go` runs `httpServer.Shutdown`, `grpcServer.GracefulStop`, `router.WaitShadows`, and only then `close(evalChan)`.

## Consequences

- **Zero latency impact on callers:** Primary responses return immediately after the synchronous primary call.
- **Race-free shutdown:** No in-flight HTTP, gRPC, or shadow goroutine can write to `evalChannel` after it closes.
- **Tradeoff:** Under heavy load with slow shadow backends, shutdown can wait up to the 5-second shadow timeout before exiting.
