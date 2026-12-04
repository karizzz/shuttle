package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"net/http"
	"strings"
	"sync"
	"time"
)

// Default API error fallback message.
const defaultErrorMessage = "API overloaded or rate limit exceeded"

// LLMClient represents a general interface for communicating with LLM providers.
type LLMClient interface {
	Generate(ctx context.Context, prompt string, model string, temp float32, maxTokens uint32) (string, uint32, error)
}

// MockModelConfig allows dynamic control of the mock model behavior (latency, errors, and output qualities).
type MockModelConfig struct {
	Latency      time.Duration // Time to sleep before returning
	ErrorRate    float64       // Probability of returning an error (0.0 to 1.0)
	DriftRate    float64       // Probability of returning a "drifted" response
	ErrorMessage string        // Custom error message
}

// MockLLMClient implements LLMClient for testing and demo purposes without external keys.
type MockLLMClient struct {
	mu      sync.RWMutex
	configs map[string]*MockModelConfig
	rng     *rand.Rand // Local RNG for thread-safe, non-deterministic generation
}

// NewMockLLMClient creates a MockLLMClient with default configurations.
func NewMockLLMClient() *MockLLMClient {
	c := &MockLLMClient{
		configs: make(map[string]*MockModelConfig),
		rng:     rand.New(rand.NewSource(time.Now().UnixNano())),
	}

	c.configs["gpt-4o-prod"] = &MockModelConfig{
		Latency:   100 * time.Millisecond,
		ErrorRate: 0.0,
		DriftRate: 0.0,
	}
	c.configs["gpt-4o-canary"] = &MockModelConfig{
		Latency:   120 * time.Millisecond,
		ErrorRate: 0.0, // Can be updated dynamically to simulate failure
		DriftRate: 0.0, // Can be updated dynamically to simulate drift
	}
	c.configs["claude-3-haiku-shadow"] = &MockModelConfig{
		Latency:   150 * time.Millisecond,
		ErrorRate: 0.0,
		DriftRate: 0.0,
	}

	return c
}

// SetConfig dynamically updates a mock model's behavior.
func (m *MockLLMClient) SetConfig(model string, config *MockModelConfig) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.configs[model] = config
}

// Generate simulates a response from an LLM.
// Note: temp is ignored in this mock; maxTokens is only used to cap simulated token counts.
func (m *MockLLMClient) Generate(ctx context.Context, prompt string, model string, temp float32, maxTokens uint32) (string, uint32, error) {
	m.mu.RLock()
	config, exists := m.configs[model]
	m.mu.RUnlock()

	if !exists {
		config = &MockModelConfig{
			Latency:   150 * time.Millisecond,
			ErrorRate: 0.0,
			DriftRate: 0.0,
		}
	}

	// Simulate latency outside the mutex to avoid blocking concurrent requests.
	select {
	case <-time.After(config.Latency):
	case <-ctx.Done():
		return "", 0, ctx.Err()
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	// Simulate errors
	if config.ErrorRate > 0.0 && m.rng.Float64() < config.ErrorRate {
		errText := config.ErrorMessage
		if errText == "" {
			errText = defaultErrorMessage
		}
		return "", 0, fmt.Errorf("provider error (model: %s): %s", model, errText)
	}

	// Calculate tokens (word count approximation, not exact BPE tokens)
	promptTokens := uint32(len(strings.Fields(prompt)))
	responseTokens := uint32(20 + m.rng.Intn(30))
	if maxTokens > 0 && responseTokens > maxTokens {
		responseTokens = maxTokens
	}
	totalTokens := promptTokens + responseTokens

	// Simulate drift / quality degradation
	isDrifted := config.DriftRate > 0.0 && m.rng.Float64() < config.DriftRate
	var responseText string
	if isDrifted {
		responseText = fmt.Sprintf("[DRIFTED RESPONSE] Uh... I am not sure what you mean. %s %s...", prompt, prompt)
	} else {
		responseText = m.generateResponseText(prompt, model)
	}

	return responseText, totalTokens, nil
}

// generateResponseText returns deterministic-looking mock responses based on prompt keywords.
func (m *MockLLMClient) generateResponseText(prompt string, model string) string {
	lowerPrompt := strings.ToLower(prompt)
	if strings.Contains(lowerPrompt, "weather") {
		return fmt.Sprintf("Based on current sensor data from %s, the temperature is 72°F with clear, sunny skies.", model)
	}
	if strings.Contains(lowerPrompt, "reset") || strings.Contains(lowerPrompt, "password") {
		return fmt.Sprintf("To reset your password via %s, go to settings, select Security, and click 'Reset Password'. Check your email for a link.", model)
	}
	if strings.Contains(lowerPrompt, "hello") || strings.Contains(lowerPrompt, "hi") {
		return fmt.Sprintf("Hello! I am Shuttle AI Gateway Proxying through model %s. How can I assist you today?", model)
	}

	words := strings.Fields(prompt)
	keyword := "query"
	if len(words) > 0 {
		keyword = words[len(words)-1]
	}
	return fmt.Sprintf("Response from %s: I processed your request regarding '%s' and verified that the operation completed successfully.", model, keyword)
}

// RealOpenAIClient calls the actual OpenAI Chat Completions API.
// It reuses an internal http.Client to prevent connection pool exhaustion.
type RealOpenAIClient struct {
	APIKey     string
	HTTPClient *http.Client
	initOnce   sync.Once
}

// init ensures HTTPClient is initialized once with a default timeout.
func (r *RealOpenAIClient) init() {
	r.initOnce.Do(func() {
		if r.HTTPClient == nil {
			r.HTTPClient = &http.Client{
				Timeout: 15 * time.Second,
			}
		}
	})
}

type openAIRequest struct {
	Model       string          `json:"model"`
	Messages    []openAIMessage `json:"messages"`
	Temperature float32         `json:"temperature"`
	MaxTokens   uint32          `json:"max_tokens,omitempty"`
}

type openAIMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type openAIResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Usage struct {
		TotalTokens uint32 `json:"total_tokens"`
	} `json:"usage"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

func (r *RealOpenAIClient) Generate(ctx context.Context, prompt string, model string, temp float32, maxTokens uint32) (string, uint32, error) {
	r.init()

	if r.APIKey == "" {
		return "", 0, errors.New("API key is empty")
	}

	reqBody := openAIRequest{
		Model:       model,
		Messages:    []openAIMessage{{Role: "user", Content: prompt}},
		Temperature: temp,
		MaxTokens:   maxTokens,
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return "", 0, fmt.Errorf("failed to marshal request: %v", err)
	}

	req, err := http.NewRequestWithContext(ctx, "POST", "https://api.openai.com/v1/chat/completions", bytes.NewBuffer(jsonData))
	if err != nil {
		return "", 0, fmt.Errorf("failed to create http request: %v", err)
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+r.APIKey)

	resp, err := r.HTTPClient.Do(req)
	if err != nil {
		return "", 0, fmt.Errorf("http call failed: %v", err)
	}
	defer resp.Body.Close()

	var apiResp openAIResponse
	if err := json.NewDecoder(resp.Body).Decode(&apiResp); err != nil {
		return "", 0, fmt.Errorf("failed to decode response: %v", err)
	}

	if resp.StatusCode != http.StatusOK {
		if apiResp.Error != nil {
			return "", 0, fmt.Errorf("OpenAI API error: %s (status code: %d)", apiResp.Error.Message, resp.StatusCode)
		}
		return "", 0, fmt.Errorf("OpenAI API returned status code %d", resp.StatusCode)
	}

	if len(apiResp.Choices) == 0 {
		return "", 0, errors.New("OpenAI returned an empty response choices list")
	}

	return apiResp.Choices[0].Message.Content, apiResp.Usage.TotalTokens, nil
}

// ClientRegistry implements LLMClient and delegates to the correct provider-specific client
// based on per-model provider mappings. This allows the Router to use a single LLMClient
// interface while transparently routing to mock, OpenAI, or other backends.
type ClientRegistry struct {
	mu        sync.RWMutex
	providers map[string]LLMClient // provider name -> client instance (e.g., "openai" -> RealOpenAIClient)
	models    map[string]string    // model name -> provider name
	fallback  LLMClient            // fallback client if model is not registered
}

// NewClientRegistry creates a registry with a fallback client (typically MockLLMClient).
func NewClientRegistry(fallback LLMClient) *ClientRegistry {
	return &ClientRegistry{
		providers: make(map[string]LLMClient),
		models:    make(map[string]string),
		fallback:  fallback,
	}
}

// RegisterProvider registers a named provider with its LLMClient implementation.
func (cr *ClientRegistry) RegisterProvider(name string, client LLMClient) {
	cr.mu.Lock()
	defer cr.mu.Unlock()
	cr.providers[name] = client
}

// RegisterModel maps a model name to a provider. The provider must have been registered
// via RegisterProvider, or the fallback client will be used at generation time.
func (cr *ClientRegistry) RegisterModel(model string, provider string) {
	cr.mu.Lock()
	defer cr.mu.Unlock()
	cr.models[model] = provider
}

// SyncModels atomically replaces all model-to-provider mappings, clearing stale entries on config reload.
func (cr *ClientRegistry) SyncModels(models map[string]string) {
	next := make(map[string]string, len(models))
	for m, p := range models {
		next[m] = p
	}
	cr.mu.Lock()
	cr.models = next
	cr.mu.Unlock()
}

// Generate delegates to the appropriate provider client for the given model.
// If the model's provider is not registered, falls back to the default client.
func (cr *ClientRegistry) Generate(ctx context.Context, prompt string, model string, temp float32, maxTokens uint32) (string, uint32, error) {
	cr.mu.RLock()
	providerName, exists := cr.models[model]
	var client LLMClient
	if exists {
		client = cr.providers[providerName]
	}
	cr.mu.RUnlock()

	if client == nil {
		client = cr.fallback
	}
	return client.Generate(ctx, prompt, model, temp, maxTokens)
}

