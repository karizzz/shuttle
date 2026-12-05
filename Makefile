.PHONY: help check test vet build run-server run-client up down logs clean \
	curl-health curl-chat curl-canary curl-no-shadow inject-fault reset-fault reload-config demo

SHUTTLE_HOST ?= http://localhost:8080
GRPC_ADDR ?= localhost:50051
CONFIG_FILE ?= config.json
# Sent on /admin/* calls only when SHUTTLE_ADMIN_TOKEN is set in the environment.
ADMIN_AUTH = $(if $(SHUTTLE_ADMIN_TOKEN),-H "Authorization: Bearer $(SHUTTLE_ADMIN_TOKEN)")

help: ## Show available Shuttle commands
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

check: vet test ## Run static analysis and race-checked tests

vet: ## Run go vet across all packages
	go vet ./...

test: ## Run all unit tests with the race detector enabled
	go test -race -count=1 -v ./...

build: ## Build server and client binaries into bin/
	mkdir -p bin
	go build -o bin/shuttle-server ./cmd/server
	go build -o bin/shuttle-client ./cmd/client

run-server: ## Run the Shuttle gateway server locally
	go run ./cmd/server --config $(CONFIG_FILE)

run-client: ## Run the gRPC load generator locally
	go run ./cmd/client --addr $(GRPC_ADDR)

up: ## Start the full Docker Compose stack (builds images)
	docker compose up --build -d

down: ## Stop and remove Docker Compose containers
	docker compose down

logs: ## Follow logs from the Docker Compose stack
	docker compose logs -f

curl-health: ## Check HTTP liveness (/healthz) and readiness (/readyz)
	@echo "--- /healthz ---"
	@curl -sf $(SHUTTLE_HOST)/healthz && echo ""
	@echo "--- /readyz ---"
	@curl -sf $(SHUTTLE_HOST)/readyz && echo ""

curl-chat: ## Send a standard OpenAI-compatible chat completion request
	@curl -s -X POST $(SHUTTLE_HOST)/v1/chat/completions \
		-H "Content-Type: application/json" \
		-d '{"model":"customer-support","messages":[{"role":"user","content":"Hello, how can you help me today?"}]}' | python3 -m json.tool

curl-canary: ## Send a request pinned to gpt-4o-canary via X-Model-Version
	@curl -s -X POST $(SHUTTLE_HOST)/v1/chat/completions \
		-H "Content-Type: application/json" \
		-H "X-Model-Version: gpt-4o-canary" \
		-d '{"model":"customer-support","messages":[{"role":"user","content":"Test canary routing override"}]}' | python3 -m json.tool

curl-no-shadow: ## Send a request with shadow mirroring disabled
	@curl -s -X POST $(SHUTTLE_HOST)/v1/chat/completions \
		-H "Content-Type: application/json" \
		-H "X-Shadow-Disable: true" \
		-d '{"model":"customer-support","messages":[{"role":"user","content":"Sensitive prompt without shadowing"}]}' | python3 -m json.tool

inject-fault: ## Inject 80% error rate into gpt-4o-canary to trigger rollback
	@curl -sf -X POST $(ADMIN_AUTH) "$(SHUTTLE_HOST)/admin/mock?model=gpt-4o-canary&error_rate=0.8" && echo ""

reset-fault: ## Reset mock fault injection on gpt-4o-canary
	@curl -sf -X POST $(ADMIN_AUTH) "$(SHUTTLE_HOST)/admin/mock?model=gpt-4o-canary&error_rate=0&drift_rate=0&latency_ms=0" && echo ""

reload-config: ## Reload config.json from disk without restarting
	@curl -sf -X POST $(ADMIN_AUTH) "$(SHUTTLE_HOST)/admin/reload" && echo ""

demo: ## Run the automated fault-injection rollback demo script
	./scripts/demo.sh

clean: ## Remove built binaries
	rm -rf bin
