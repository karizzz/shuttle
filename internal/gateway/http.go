package gateway

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"strings"
	"time"
)

// HTTPHandler exposes an OpenAI-compatible REST API that delegates to the Router.
type HTTPHandler struct {
	router        *Router
	configManager *ConfigManager
}

// NewHTTPHandler creates a new handler wired to the given router and config manager.
func NewHTTPHandler(router *Router, cm *ConfigManager) *HTTPHandler {
	return &HTTPHandler{
		router:        router,
		configManager: cm,
	}
}

// --- OpenAI-compatible request/response types ---

// ChatCompletionRequest mirrors the OpenAI Chat Completions API request body.
type ChatCompletionRequest struct {
	Model       string            `json:"model"`                 // Used as the route key (e.g., "customer-support")
	Messages    []ChatMessage     `json:"messages"`              // Conversation messages
	Temperature *float32          `json:"temperature,omitempty"` // Sampling temperature
	MaxTokens   *uint32           `json:"max_tokens,omitempty"`  // Maximum tokens to generate
}

// ChatMessage represents a single message in the conversation.
type ChatMessage struct {
	Role    string `json:"role"`    // "system", "user", or "assistant"
	Content string `json:"content"` // Message content
}

// ChatCompletionResponse mirrors the OpenAI Chat Completions API response body.
type ChatCompletionResponse struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Created int64              `json:"created"`
	Model   string             `json:"model"`
	Choices []ChatChoice       `json:"choices"`
	Usage   ChatUsage          `json:"usage"`
}

// ChatChoice represents a single completion choice.
type ChatChoice struct {
	Index        int         `json:"index"`
	Message      ChatMessage `json:"message"`
	FinishReason string      `json:"finish_reason"`
}

// ChatUsage reports token consumption.
type ChatUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// ChatErrorResponse is the error format matching OpenAI's error schema.
type ChatErrorResponse struct {
	Error ChatError `json:"error"`
}

// ChatError is the inner error object.
type ChatError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    string `json:"code"`
}

// RegisterRoutes registers all HTTP API routes on the provided mux.
// This includes the inference endpoint, health checks, and is designed to be
// called alongside the existing /metrics and /admin/* registrations.
func (h *HTTPHandler) RegisterRoutes(mux *http.ServeMux) {
	mux.HandleFunc("/v1/chat/completions", h.handleChatCompletions)
	mux.HandleFunc("/healthz", h.handleHealthz)
	mux.HandleFunc("/readyz", h.handleReadyz)
}

// handleChatCompletions implements POST /v1/chat/completions (OpenAI-compatible).
func (h *HTTPHandler) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		h.writeError(w, http.StatusMethodNotAllowed, "only POST is supported", "invalid_request_error", "method_not_allowed")
		return
	}

	// Parse request body
	var req ChatCompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		h.writeError(w, http.StatusBadRequest, fmt.Sprintf("invalid request body: %v", err), "invalid_request_error", "invalid_body")
		return
	}

	// Validate required fields
	if req.Model == "" {
		h.writeError(w, http.StatusBadRequest, "model field is required", "invalid_request_error", "missing_model")
		return
	}
	if len(req.Messages) == 0 {
		h.writeError(w, http.StatusBadRequest, "messages field is required and must not be empty", "invalid_request_error", "missing_messages")
		return
	}

	// Extract prompt from the last user message
	prompt := h.extractPrompt(req.Messages)
	if prompt == "" {
		h.writeError(w, http.StatusBadRequest, "no user message found in messages array", "invalid_request_error", "missing_user_message")
		return
	}

	// Set defaults
	temp := float32(0.7)
	if req.Temperature != nil {
		temp = *req.Temperature
	}
	maxTokens := uint32(0)
	if req.MaxTokens != nil {
		maxTokens = *req.MaxTokens
	}

	// Build RouteOptions from headers (Story 7.1 + 7.2)
	opts := RouteOptions{}
	if modelOverride := r.Header.Get("X-Model-Version"); modelOverride != "" {
		opts.ModelOverride = modelOverride
	}
	if disableShadow := r.Header.Get("X-Shadow-Disable"); strings.EqualFold(disableShadow, "true") {
		opts.DisableShadow = true
	}

	// Route the request through the same path as gRPC
	result, err := h.router.Route(r.Context(), req.Model, prompt, temp, maxTokens, opts)
	if err != nil {
		log.Printf("[HTTP] Request failed: %v", err)
		h.writeError(w, http.StatusInternalServerError, err.Error(), "api_error", "inference_failed")
		return
	}

	// Build OpenAI-compatible response
	resp := ChatCompletionResponse{
		ID:      fmt.Sprintf("shuttle-%s", result.RequestID),
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   result.ModelUsed,
		Choices: []ChatChoice{
			{
				Index: 0,
				Message: ChatMessage{
					Role:    "assistant",
					Content: result.Text,
				},
				FinishReason: "stop",
			},
		},
		Usage: ChatUsage{
			TotalTokens: int(result.Tokens),
		},
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	json.NewEncoder(w).Encode(resp)
}

// handleHealthz returns 200 if the process is running (liveness probe).
func (h *HTTPHandler) handleHealthz(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	json.NewEncoder(w).Encode(map[string]string{"status": "ok"})
}

// handleReadyz returns 200 if the gateway is ready to serve traffic (readiness probe).
// It verifies that the config manager has at least one loaded route.
func (h *HTTPHandler) handleReadyz(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	if !h.configManager.HasRoutes() {
		w.WriteHeader(http.StatusServiceUnavailable)
		json.NewEncoder(w).Encode(map[string]string{"status": "not ready", "reason": "no routes configured"})
		return
	}

	w.WriteHeader(http.StatusOK)
	json.NewEncoder(w).Encode(map[string]string{"status": "ready"})
}

// extractPrompt returns the content of the last user message in the messages array.
func (h *HTTPHandler) extractPrompt(messages []ChatMessage) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" {
			return messages[i].Content
		}
	}
	return ""
}

// writeError sends an OpenAI-compatible JSON error response.
func (h *HTTPHandler) writeError(w http.ResponseWriter, status int, message, errType, code string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(ChatErrorResponse{
		Error: ChatError{
			Message: message,
			Type:    errType,
			Code:    code,
		},
	})
}
