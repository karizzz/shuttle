package main

import (
	"context"
	"flag"
	"fmt"
	"net"
	"net/http"
	"strconv"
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
	flag.Parse()

	fmt.Println("==================================================")
	fmt.Println("          SHUTTLE: LLM API GATEWAY                ")
	fmt.Println("==================================================")

	// 1. Initialize Configuration Manager
	configManager, err := gateway.NewConfigManager(*configFile)
	if err != nil {
		panic(fmt.Sprintf("Failed to initialize config manager: %v", err))
	}
	fmt.Printf("[SYSTEM] Loaded routing configuration from %s\n", *configFile)

	// 2. Initialize Mock LLM Client
	mockLLM := gateway.NewMockLLMClient()
	fmt.Println("[SYSTEM] Initialized Mock LLM client")

	// 3. Create Evaluation Channel
	evalChan := make(chan gateway.EvalRequest, 1000)

	// 4. Create Router
	router := gateway.NewRouter(configManager, mockLLM, evalChan)

	// 5. Initialize & Start Rollback Controller
	rollbackController := eval.NewRollbackController(configManager, evalChan)
	rollbackController.Start()

	// 6. Expose HTTP endpoints (Prometheus /metrics + Admin control endpoints for the mock)
	http.Handle("/metrics", promhttp.Handler())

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

		fmt.Printf("[ADMIN] Updated configuration for mock model %s: latency=%v error_rate=%.2f drift_rate=%.2f\n",
			model, config.Latency, config.ErrorRate, config.DriftRate)

		w.WriteHeader(http.StatusOK)
		fmt.Fprintf(w, "Successfully updated mock settings for %s:\nLatency: %v\nError Rate: %.2f\nDrift Rate: %.2f\n",
			model, config.Latency, config.ErrorRate, config.DriftRate)
	})

	// Add dynamic config load endpoint to easily test manually triggering config updates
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
		fmt.Printf("[HTTP] Admin & Metrics server listening on http://localhost%s\n", addr)
		if err := http.ListenAndServe(addr, nil); err != nil {
			fmt.Printf("[HTTP] Error running server: %v\n", err)
		}
	}()

	// 7. Start gRPC Server
	lis, err := net.Listen("tcp", ":"+*grpcPort)
	if err != nil {
		panic(fmt.Sprintf("Failed to listen on gRPC port: %v", err))
	}

	grpcServer := grpc.NewServer()
	pb.RegisterGatewayServiceServer(grpcServer, &server{router: router})
	reflection.Register(grpcServer)

	fmt.Printf("[gRPC] Shuttle gateway server listening on :%s\n", *grpcPort)
	if err := grpcServer.Serve(lis); err != nil {
		panic(fmt.Sprintf("Failed to serve gRPC: %v", err))
	}
}
