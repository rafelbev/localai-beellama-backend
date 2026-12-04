package main

import (
    "context"
    "fmt"
    "testing"

    "github.com/rafelbev/localai-beellama-backend/backend/pb"
)

func TestPredictRepro(t *testing.T) {
    b := newCgoBackend()
    _, err := b.LoadModel(context.Background(), &pb.ModelOptions{Model: "/tmp/qwen2.gguf", ContextSize: 2048})
    if err != nil { t.Fatalf("load: %v", err) }
    r, err := b.Predict(context.Background(), &pb.PredictOptions{
        Messages: []*pb.Message{{Role: "user", Content: "What is the capital of France?"}},
        Tokens: 64,
    })
    if err != nil { t.Fatalf("predict: %v", err) }
    fmt.Printf("completion: %q prompt_tokens=%d completion_tokens=%d\n", string(r.Message), r.PromptTokens, r.Tokens)
}
