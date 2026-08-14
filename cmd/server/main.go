package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/prometheus/client_golang/prometheus/promhttp"
	"google.golang.org/grpc"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/reflection"

	"github.com/karizzz/shuttle/internal/eval"
	"github.com/karizzz/shuttle/internal/gateway"
	pb "github.com/karizzz/shuttle/proto"
)

// server implements the gRPC GatewayService interface.
type server struct {
	pb.UnimplementedGatewayServiceServer
	router *gateway.Router
}

func (s *server) GenerateResponse(ctx context.Context, req *pb.InferenceRequest) (*pb.InferenceResponse, error) {
	// Extract routing overrides from gRPC metadata (Story 7.1 + 7.2)
	opts := gateway.RouteOptions{}
	if md, ok := metadata.FromIncomingContext(ctx); ok {
		if vals := md.Get("x-model-version"); len(vals) > 0 {
			opts.ModelOverride = vals[0]
		}
		if vals := md.Get("x-shadow-disable"); len(vals) > 0 && strings.EqualFold(vals[0], "true") {
			opts.DisableShadow = true
		}
	}

	result, err := s.router.Route(ctx, req.RouteKey, req.Prompt, req.Temperature, req.MaxTokens, opts)
	if err != nil {
		return nil, err
	}
	return &pb.InferenceResponse{
		Text:       result.Text,
		TokensUsed: result.Tokens,
		ModelUsed:  result.ModelUsed,
		RequestId:  result.RequestID,
		Cached:     false,
	}, nil
}

func main() {
	grpcPort := flag.String("grpc-port", "50051", "gRPC server port")
	httpPort := flag.String("http-port", "8080", "HTTP metrics & admin port")
	configFile := flag.String("config", "config.json", "Path to routing config file")
	evalChanSize := flag.Int("eval-chan-size", 1000, "Buffer size for the evaluation channel")
	flag.Parse()

	fmt.Println("==================================================")
	fmt.Println("          SHUTTLE: LLM API GATEWAY                ")
	fmt.Println("==================================================")

	// 1. Initialize Configuration Manager
	configManager, err := gateway.NewConfigManager(*configFile)
	if err != nil {
		log.Fatalf("Failed to initialize config manager: %v", err)
	}
	log.Printf("[SYSTEM] Loaded routing configuration from %s", *configFile)

	// 2. Initialize LLM Clients via ClientRegistry (Story 6.1 + 6.2)
	mockLLM := gateway.NewMockLLMClient()
	clientRegistry := gateway.NewClientRegistry(mockLLM)
	clientRegistry.RegisterProvider("mock", mockLLM)
	log.Println("[SYSTEM] Registered provider: mock")

	// If OPENAI_API_KEY is set, register the real OpenAI provider
	if apiKey := os.Getenv("OPENAI_API_KEY"); apiKey != "" {
		openaiClient := &gateway.RealOpenAIClient{APIKey: apiKey}
		clientRegistry.RegisterProvider("openai", openaiClient)
		log.Println("[SYSTEM] Registered provider: openai (OPENAI_API_KEY detected)")
	} else {
		log.Println("[SYSTEM] OPENAI_API_KEY not set — all backends will use mock client")
	}

	// Auto-register model-to-provider mappings from config
	for routeKey, rule := range configManager.GetAllRouteRules() {
		for _, primary := range rule.Primaries {
			provider := primary.GetProvider()
			clientRegistry.RegisterModel(primary.Model, provider)
			log.Printf("[SYSTEM] Route '%s': model '%s' → provider '%s'", routeKey, primary.Model, provider)
		}
		for _, shadow := range rule.Shadows {
			// Shadow targets don't have a provider field — they always use mock by default.
			// If a shadow model name matches a registered provider model, the registry fallback handles it.
			clientRegistry.RegisterModel(shadow.Model, "mock")
		}
	}

	// 3. Create Evaluation Channel (buffer size configurable via --eval-chan-size flag)
	evalChan := make(chan gateway.EvalRequest, *evalChanSize)

	// 4. Create Router (uses ClientRegistry as the LLMClient)
	router := gateway.NewRouter(configManager, clientRegistry, evalChan)

	// 5. Initialize & Start Rollback Controller
	rollbackController := eval.NewRollbackController(configManager, evalChan)
	rollbackController.Start()

	// 6. Set up HTTP server with all endpoints
	mux := http.NewServeMux()

	// Prometheus metrics endpoint
	mux.Handle("/metrics", promhttp.Handler())

	// OpenAI-compatible REST API + health checks (Story 1.1 + 1.2)
	httpHandler := gateway.NewHTTPHandler(router, configManager)
	httpHandler.RegisterRoutes(mux)

	// WARNING: Admin endpoints have no authentication. These are intended for local
	// development and testing only. Do NOT expose these in production without adding
	// proper authentication/authorization middleware.
	//
	// Admin endpoint to inject error rates to test rollbacks
	// Example: http://localhost:8080/admin/mock?model=gpt-4o-canary&error_rate=0.5&drift_rate=0.8&latency_ms=200
	mux.HandleFunc("/admin/mock", func(w http.ResponseWriter, r *http.Request) {
		model := r.URL.Query().Get("model")
		if model == "" {
			http.Error(w, "model parameter is required", http.StatusBadRequest)
			return
		}

		errRateStr := r.URL.Query().Get("error_rate")
		driftRateStr := r.URL.Query().Get("drift_rate")
		latencyStr := r.URL.Query().Get("latency_ms")

		// Retrieve current configuration or apply default
		config := &gateway.MockModelConfig{}

		if errRateStr != "" {
			val, err := strconv.ParseFloat(errRateStr, 64)
			if err != nil {
				http.Error(w, "invalid error_rate value", http.StatusBadRequest)
				return
			}
			config.ErrorRate = val
		}

		if driftRateStr != "" {
			val, err := strconv.ParseFloat(driftRateStr, 64)
			if err != nil {
				http.Error(w, "invalid drift_rate value", http.StatusBadRequest)
				return
			}
			config.DriftRate = val
		}

		if latencyStr != "" {
			val, err := strconv.Atoi(latencyStr)
			if err != nil {
				http.Error(w, "invalid latency_ms value", http.StatusBadRequest)
				return
			}
			config.Latency = time.Duration(val) * time.Millisecond
		}

		mockLLM.SetConfig(model, config)

		log.Printf("[ADMIN] Updated configuration for mock model %s: latency=%v error_rate=%.2f drift_rate=%.2f",
			model, config.Latency, config.ErrorRate, config.DriftRate)

		w.WriteHeader(http.StatusOK)
		fmt.Fprintf(w, "Successfully updated mock settings for %s:\nLatency: %v\nError Rate: %.2f\nDrift Rate: %.2f\n",
			model, config.Latency, config.ErrorRate, config.DriftRate)
	})

	// Add dynamic config reload endpoint.
	// Note: This reloads the ConfigManager's in-memory config from disk but does NOT reset
	// in-flight routing state or sliding windows in the rollback controller. Existing window
	// metrics will continue to accumulate against the new configuration.
	mux.HandleFunc("/admin/reload", func(w http.ResponseWriter, r *http.Request) {
		if err := configManager.Load(); err != nil {
			http.Error(w, fmt.Sprintf("failed to reload config: %v", err), http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusOK)
		w.Write([]byte("Successfully loaded config.json from disk"))
	})

	go func() {
		addr := ":" + *httpPort
		log.Printf("[HTTP] API & Metrics server listening on http://localhost%s", addr)
		log.Printf("[HTTP] Endpoints: /v1/chat/completions, /healthz, /readyz, /metrics, /admin/*")
		if err := http.ListenAndServe(addr, mux); err != nil {
			log.Printf("[HTTP] Error running server: %v", err)
		}
	}()

	// 7. Start gRPC Server
	lis, err := net.Listen("tcp", ":"+*grpcPort)
	if err != nil {
		log.Fatalf("Failed to listen on gRPC port: %v", err)
	}

	grpcServer := grpc.NewServer()
	pb.RegisterGatewayServiceServer(grpcServer, &server{router: router})
	reflection.Register(grpcServer)

	// 8. Graceful Shutdown: Listen for SIGINT/SIGTERM and drain connections cleanly
	go func() {
		sigChan := make(chan os.Signal, 1)
		signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)
		sig := <-sigChan
		log.Printf("[SYSTEM] Received signal %v, initiating graceful shutdown...", sig)
		grpcServer.GracefulStop()
		close(evalChan)
		log.Println("[SYSTEM] Shutdown complete.")
	}()

	log.Printf("[gRPC] Shuttle gateway server listening on :%s", *grpcPort)
	if err := grpcServer.Serve(lis); err != nil {
		log.Fatalf("Failed to serve gRPC: %v", err)
	}
}
