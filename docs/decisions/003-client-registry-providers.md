# ADR 003: Config-Driven ClientRegistry for Multi-Provider Dispatch

- **Status:** Accepted
- **Files:** `internal/gateway/client.go`, `internal/gateway/config.go`, `cmd/server/main.go`

## Context

Shuttle supports local deterministic demos via `MockLLMClient` and live inference via `RealOpenAIClient`. Hardcoding one client in `cmd/server/main.go` prevented mixing real and mock backends within the same route, while letting the router branch on provider names would couple routing logic to provider implementations.

## Decision

Keep `Router` dependent only on the single `LLMClient` interface and introduce `ClientRegistry` implementing `LLMClient`:

1. `ConfigManager.Load()` validates that every primary `provider` is `"mock"` or `"openai"` (defaulting omitted values to `"mock"`) and rejects conflicting providers for the same model name across routes.
2. `cmd/server/main.go` registers `"mock"` unconditionally, registers `"openai"` when `OPENAI_API_KEY` is set, and calls `ClientRegistry.SyncModels` on both startup and `/admin/reload`.
3. `ClientRegistry.Generate` dispatches by model mapping under `sync.RWMutex` and falls back to `MockLLMClient` when an `"openai"` key is not configured.

## Consequences

- **Clean boundary:** Adding another provider (for example, Cohere or Anthropic) requires one new `LLMClient` implementation and one provider name entry, with zero changes to `Router`, `HTTPHandler`, or `RollbackController`.
- **Safe reloads:** `SyncModels` atomically replaces the model map so removed or remapped models never leave stale entries after `/admin/reload`.
- **Tradeoff:** Model names are globally unique across routes in `ClientRegistry`. Two routes cannot bind the same model identifier to different providers.
