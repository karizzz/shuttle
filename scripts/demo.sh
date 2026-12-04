#!/usr/bin/env bash
set -euo pipefail

SHUTTLE_HOST="${SHUTTLE_HOST:-http://localhost:8080}"
BASELINE_SECS="${BASELINE_SECS:-30}"
FAULT_SECS="${FAULT_SECS:-60}"
CANARY_MODEL="${CANARY_MODEL:-gpt-4o-canary}"
CANARY_LATENCY_MS="${CANARY_LATENCY_MS:-120}"

cleanup() {
	echo ""
	echo "[demo] Resetting mock fault settings on ${CANARY_MODEL}..."
	curl -sf "${SHUTTLE_HOST}/admin/mock?model=${CANARY_MODEL}&error_rate=0&drift_rate=0&latency_ms=${CANARY_LATENCY_MS}" >/dev/null || true
}

echo "=== Shuttle Automated Rollback Demo ==="
echo "Gateway: ${SHUTTLE_HOST}"
echo "Grafana: http://localhost:3000 (admin / admin)"
echo ""

echo "[1/4] Verifying gateway health..."
curl -sf "${SHUTTLE_HOST}/healthz" >/dev/null
curl -sf "${SHUTTLE_HOST}/readyz" >/dev/null
echo "Gateway is healthy and ready."

echo "[2/4] Collecting healthy baseline metrics for ${BASELINE_SECS}s..."
sleep "${BASELINE_SECS}"

trap cleanup EXIT

echo "[3/4] Injecting 50% error rate into ${CANARY_MODEL}..."
curl -sf "${SHUTTLE_HOST}/admin/mock?model=${CANARY_MODEL}&error_rate=0.5&latency_ms=${CANARY_LATENCY_MS}"
echo ""

echo "[4/4] Waiting ${FAULT_SECS}s for RollbackController to detect errors and roll back..."
sleep "${FAULT_SECS}"

echo ""
echo "Rollback should have triggered (check shuttle-server logs and Grafana at http://localhost:3000)."
