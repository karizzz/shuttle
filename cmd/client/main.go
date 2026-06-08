package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"

	pb "github.com/karizzz/shuttle/proto"
)

var prompts = []string{
	"Hello, how are you?",
	"Can you help me reset my password?",
	"What is the weather outside today?",
	"How do I change my security questions?",
	"Tell me about your services.",
}

func main() {
	serverAddr := flag.String("addr", "localhost:50051", "Shuttle gRPC server address")
	loop := flag.Bool("loop", true, "Send requests continuously in a loop")
	count := flag.Int("count", 30, "Number of requests to send if loop is false")
	intervalMs := flag.Int("interval-ms", 800, "Interval between requests in milliseconds (acts as a basic rate limiter)")
	timeoutMs := flag.Int("timeout-ms", 2000, "Per-request timeout in milliseconds")
	flag.Parse()

	// Set up connection to server
	conn, err := grpc.Dial(*serverAddr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		log.Fatalf("did not connect: %v", err)
	}
	defer conn.Close()

	client := pb.NewGatewayServiceClient(conn)

	fmt.Println("==================================================")
	fmt.Println("          SHUTTLE: LLM CLIENT TESTER              ")
	fmt.Println("==================================================")
	fmt.Printf("[CLIENT] Connecting to Shuttle gRPC at %s\n", *serverAddr)
	fmt.Printf("[CLIENT] Mode: loop=%t, interval=%dms, timeout=%dms\n", *loop, *intervalMs, *timeoutMs)
	fmt.Println("--------------------------------------------------")

	// Note: In Go 1.20+, the global rand is automatically seeded.
	// No need to call rand.Seed() manually.

	reqNum := 1
	for {
		prompt := prompts[rand.Intn(len(prompts))]
		timeout := time.Duration(*timeoutMs) * time.Millisecond
		ctx, cancel := context.WithTimeout(context.Background(), timeout)

		start := time.Now()
		resp, err := client.GenerateResponse(ctx, &pb.InferenceRequest{
			RouteKey:    "customer-support",
			Prompt:      prompt,
			Temperature: 0.7,
			MaxTokens:   50,
		})
		duration := time.Since(start)
		cancel()

		if err != nil {
			fmt.Printf("Request #%d - [ERROR] Request failed: %v (took %v)\n", reqNum, err, duration)
		} else {
			fmt.Printf("Request #%d - [SUCCESS] Route: customer-support | Model Used: %s | Text: %q | Tokens: %d | Time: %v\n",
				reqNum, resp.ModelUsed, resp.Text, resp.TokensUsed, duration)
		}

		if !*loop && reqNum >= *count {
			fmt.Println("[CLIENT] Finished sending requests.")
			break
		}

		reqNum++
		time.Sleep(time.Duration(*intervalMs) * time.Millisecond)
	}
}
