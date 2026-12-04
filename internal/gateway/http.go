package gateway

import (
	"encoding/json"
	"errors"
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

type chatCompletionRequest struct {
	Model       string        `json:"model"`
	Messages    []chatMessage `json:"messages"`
	Temperature *float32      `json:"temperature,omitempty"`
	MaxTokens   *uint32       `json:"max_tokens,omitempty"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatCompletionResponse struct {
	ID      string       `json:"id"`
	Object  string       `json:"object"`
	Created int64        `json:"created"`
	Model   string       `json:"model"`
	Choices []chatChoice `json:"choices"`
	Usage   chatUsage    `json:"usage"`
}

type chatChoice struct {
	Index        int         `json:"index"`
	Message      chatMessage `json:"message"`
	FinishReason string      `json:"finish_reason"`
}

type chatUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type chatErrorResponse struct {
	Error chatError `json:"error"`
}

type chatError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    string `json:"code"`
}

// RegisterRoutes registers inference and health endpoints on mux.
func (h *HTTPHandler) RegisterRoutes(mux *http.ServeMux) {
	mux.HandleFunc("/v1/chat/completions", h.handleChatCompletions)
	mux.HandleFunc("GET /healthz", h.handleHealthz)
	mux.HandleFunc("GET /readyz", h.handleReadyz)
}

func (h *HTTPHandler) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeChatError(w, http.StatusMethodNotAllowed, "only POST is supported", "invalid_request_error", "method_not_allowed")
		return
	}

	var req chatCompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeChatError(w, http.StatusBadRequest, fmt.Sprintf("invalid request body: %v", err), "invalid_request_error", "invalid_body")
		return
	}

	if req.Model == "" {
		writeChatError(w, http.StatusBadRequest, "model field is required", "invalid_request_error", "missing_model")
		return
	}
	if len(req.Messages) == 0 {
		writeChatError(w, http.StatusBadRequest, "messages field is required and must not be empty", "invalid_request_error", "missing_messages")
		return
	}

	var prompt string
	foundUser := false
	for i := len(req.Messages) - 1; i >= 0; i-- {
		if req.Messages[i].Role == "user" {
			foundUser = true
			prompt = req.Messages[i].Content
			break
		}
	}
	if !foundUser {
		writeChatError(w, http.StatusBadRequest, "no user message found in messages array", "invalid_request_error", "missing_user_message")
		return
	}
	if prompt == "" {
		writeChatError(w, http.StatusBadRequest, "user message content must not be empty", "invalid_request_error", "empty_user_message")
		return
	}

	temp := float32(0.7)
	if req.Temperature != nil {
		temp = *req.Temperature
	}
	maxTokens := uint32(0)
	if req.MaxTokens != nil {
		maxTokens = *req.MaxTokens
	}

	opts := RouteOptions{
		ModelOverride: r.Header.Get("X-Model-Version"),
		DisableShadow: strings.EqualFold(r.Header.Get("X-Shadow-Disable"), "true"),
	}

	result, err := h.router.Route(r.Context(), req.Model, prompt, temp, maxTokens, opts)
	if err != nil {
		log.Printf("[HTTP] Request failed: %v", err)
		switch {
		case errors.Is(err, ErrRouteNotFound):
			writeChatError(w, http.StatusBadRequest, err.Error(), "invalid_request_error", "route_not_found")
		case errors.Is(err, ErrInvalidModelOverride):
			writeChatError(w, http.StatusBadRequest, err.Error(), "invalid_request_error", "invalid_model_override")
		default:
			writeChatError(w, http.StatusInternalServerError, err.Error(), "api_error", "inference_failed")
		}
		return
	}

	resp := chatCompletionResponse{
		ID:      fmt.Sprintf("shuttle-%s", result.RequestID),
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   result.ModelUsed,
		Choices: []chatChoice{
			{
				Index: 0,
				Message: chatMessage{
					Role:    "assistant",
					Content: result.Text,
				},
				FinishReason: "stop",
			},
		},
		Usage: chatUsage{
			TotalTokens: int(result.Tokens),
		},
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	json.NewEncoder(w).Encode(resp)
}

func (h *HTTPHandler) handleHealthz(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	json.NewEncoder(w).Encode(map[string]string{"status": "ok"})
}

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

func writeChatError(w http.ResponseWriter, status int, message, errType, code string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(chatErrorResponse{
		Error: chatError{
			Message: message,
			Type:    errType,
			Code:    code,
		},
	})
}
