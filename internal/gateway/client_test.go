package gateway

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"sync"
	"testing"
	"time"
)

type stubLLMClient struct {
	mu            sync.Mutex
	response      string
	tokens        uint32
	err           error
	count         int
	lastPrompt    string
	lastTemp      float32
	lastMaxTokens uint32
	fn            func(ctx context.Context, prompt, model string, temp float32, maxTokens uint32) (string, uint32, error)
}

func (s *stubLLMClient) Generate(ctx context.Context, prompt, model string, temp float32, maxTokens uint32) (string, uint32, error) {
	s.mu.Lock()
	s.count++
	s.lastPrompt = prompt
	s.lastTemp = temp
	s.lastMaxTokens = maxTokens
	fn := s.fn
	resp, tok, err := s.response, s.tokens, s.err
	s.mu.Unlock()

	if fn != nil {
		return fn(ctx, prompt, model, temp, maxTokens)
	}
	return resp, tok, err
}

func (s *stubLLMClient) callCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.count
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestClientRegistry_DispatchFallbackAndSync(t *testing.T) {
	fallback := &stubLLMClient{response: "from-fallback", tokens: 10}
	openai := &stubLLMClient{response: "from-openai", tokens: 25}
	mock := &stubLLMClient{response: "from-mock", tokens: 5}

	reg := NewClientRegistry(fallback)
	reg.RegisterProvider("mock", mock)
	reg.RegisterProvider("openai", openai)
	reg.RegisterModel("gpt-4o", "openai")
	reg.RegisterModel("gpt-4o-canary", "mock")
	reg.RegisterModel("orphan-model", "unregistered-provider")

	tests := []struct {
		name     string
		model    string
		wantText string
		wantTok  uint32
	}{
		{"dispatches registered openai model", "gpt-4o", "from-openai", 25},
		{"dispatches registered mock model", "gpt-4o-canary", "from-mock", 5},
		{"falls back when provider is not registered", "orphan-model", "from-fallback", 10},
		{"falls back when model is unknown", "unknown-model", "from-fallback", 10},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			text, tok, err := reg.Generate(context.Background(), "hi", tc.model, 0.7, 50)
			if err != nil {
				t.Fatalf("Generate() error = %v", err)
			}
			if text != tc.wantText || tok != tc.wantTok {
				t.Errorf("Generate() = (%q, %d), want (%q, %d)", text, tok, tc.wantText, tc.wantTok)
			}
		})
	}

	// SyncModels atomically replaces all mappings, clearing stale entries.
	reg.SyncModels(map[string]string{"gpt-4o-canary": "openai"})

	text, _, err := reg.Generate(context.Background(), "hi", "gpt-4o", 0.7, 50)
	if err != nil || text != "from-fallback" {
		t.Fatalf("after SyncModels, removed model got (%q, %v), want from-fallback", text, err)
	}
	text, _, err = reg.Generate(context.Background(), "hi", "gpt-4o-canary", 0.7, 50)
	if err != nil || text != "from-openai" {
		t.Fatalf("after SyncModels, remapped model got (%q, %v), want from-openai", text, err)
	}
}

func TestClientRegistry_PropagatesErrorsAndConcurrency(t *testing.T) {
	wantErr := errors.New("upstream timeout")
	failing := &stubLLMClient{err: wantErr}
	reg := NewClientRegistry(failing)

	if _, _, err := reg.Generate(context.Background(), "hi", "any", 0.5, 10); !errors.Is(err, wantErr) {
		t.Fatalf("Generate() err = %v, want %v", err, wantErr)
	}

	okClient := &stubLLMClient{response: "ok", tokens: 1}
	reg.RegisterProvider("mock", okClient)

	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := 0; j < 25; j++ {
				if id%4 == 0 {
					reg.SyncModels(map[string]string{"m1": "mock"})
				} else {
					_, _, _ = reg.Generate(context.Background(), "hi", "m1", 0.5, 10)
				}
			}
		}(i)
	}
	wg.Wait()
}

func TestMockLLMClient_FaultsAndCancellation(t *testing.T) {
	mock := NewMockLLMClient()
	mock.SetConfig("failing-model", &MockModelConfig{ErrorRate: 1.0})
	if _, _, err := mock.Generate(context.Background(), "hello", "failing-model", 0.7, 50); err == nil {
		t.Fatal("expected error when ErrorRate=1.0, got nil")
	}

	mock.SetConfig("slow-model", &MockModelConfig{Latency: 500 * time.Millisecond})
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()
	if _, _, err := mock.Generate(ctx, "hello", "slow-model", 0.7, 50); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected context.DeadlineExceeded, got %v", err)
	}
}

func TestRealOpenAIClient_ResponsesAndErrors(t *testing.T) {
	t.Run("empty API key returns error", func(t *testing.T) {
		c := &RealOpenAIClient{}
		if _, _, err := c.Generate(context.Background(), "hi", "gpt-4o", 0.7, 50); err == nil {
			t.Fatal("expected error for empty API key")
		}
	})

	tests := []struct {
		name       string
		statusCode int
		body       string
		wantText   string
		wantTok    uint32
		wantErr    bool
	}{
		{
			name:       "200 valid completion",
			statusCode: http.StatusOK,
			body:       `{"choices":[{"message":{"role":"assistant","content":"hi there"}}],"usage":{"total_tokens":19}}`,
			wantText:   "hi there",
			wantTok:    19,
		},
		{
			name:       "200 empty choices returns error",
			statusCode: http.StatusOK,
			body:       `{"choices":[],"usage":{"total_tokens":0}}`,
			wantErr:    true,
		},
		{
			name:       "429 API error body decoded",
			statusCode: http.StatusTooManyRequests,
			body:       `{"error":{"message":"rate limit exceeded"}}`,
			wantErr:    true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			c := &RealOpenAIClient{
				APIKey: "test-key",
				HTTPClient: &http.Client{
					Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
						return &http.Response{
							StatusCode: tc.statusCode,
							Body:       io.NopCloser(bytes.NewBufferString(tc.body)),
							Header:     make(http.Header),
						}, nil
					}),
				},
			}
			text, tok, err := c.Generate(context.Background(), "hi", "gpt-4o", 0.7, 50)
			if (err != nil) != tc.wantErr {
				t.Fatalf("Generate() err = %v, wantErr = %v", err, tc.wantErr)
			}
			if !tc.wantErr && (text != tc.wantText || tok != tc.wantTok) {
				t.Errorf("Generate() = (%q, %d), want (%q, %d)", text, tok, tc.wantText, tc.wantTok)
			}
		})
	}
}
