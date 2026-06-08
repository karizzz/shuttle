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
	"syscall"
	"time"

	"github.com/prometheus/client_golang/prometheus/promhttp"
	"google.golang.org/grpc"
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
	result, err := s.router.Route(ctx, req.RouteKey, req.Prompt, req.Temperature, req.MaxTokens)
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

	// 2. Initialize Mock LLM Client
	mockLLM := gateway.NewMockLLMClient()
	log.Println("[SYSTEM] Initialized Mock LLM client")

	// 3. Create Evaluation Channel (buffer size configurable via --eval-chan-size flag)
	evalChan := make(chan gateway.EvalRequest, *evalChanSize)

	// 4. Create Router
	router := gateway.NewRouter(configManager, mockLLM, evalChan)

	// 5. Initialize & Start Rollback Controller
	rollbackController := eval.NewRollbackController(configManager, evalChan)
	rollbackController.Start()

	// 6. Expose HTTP endpoints (Prometheus /metrics + Admin control endpoints for the mock)
	http.Handle("/metrics", promhttp.Handler())

	// WARNING: Admin endpoints have no authentication. These are intended for local
	// development and testing only. Do NOT expose these in production without adding
	// proper authentication/authorization middleware.
	//
	// Admin endpoint to inject error rates to test rollbacks
	// Example: http://localhost:8080/admin/mock?model=gpt-4o-canary&error_rate=0.5&drift_rate=0.8&latency_ms=200
	http.HandleFunc("/admin/mock", func(w http.ResponseWriter, r *http.Request) {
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
	http.HandleFunc("/admin/reload", func(w http.ResponseWriter, r *http.Request) {
		if err := configManager.Load(); err != nil {
			http.Error(w, fmt.Sprintf("failed to reload config: %v", err), http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusOK)
		w.Write([]byte("Successfully loaded config.json from disk"))
	})

	go func() {
		addr := ":" + *httpPort
		log.Printf("[HTTP] Admin & Metrics server listening on http://localhost%s", addr)
		if err := http.ListenAndServe(addr, nil); err != nil {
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
