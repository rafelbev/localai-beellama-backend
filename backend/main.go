package main

import (
    "context"
    "flag"
    "fmt"
    "net"
    "os"
    "os/signal"
    "syscall"

    "google.golang.org/grpc"
    "google.golang.org/grpc/reflection"

    "github.com/rafelbev/localai-beellama-backend/backend/pb"
)

func main() {
    addr := flag.String("addr", "127.0.0.1:50051", "listen address")
    flag.Parse()

    b := newCgoBackend()

    lis, err := net.Listen("tcp", *addr)
    if err != nil {
        fmt.Fprintln(os.Stderr, "listen:", err)
        os.Exit(1)
    }

    s := grpc.NewServer()
    pb.RegisterBackendServer(s, b)
    reflection.Register(s)

    ctx, cancel := context.WithCancel(context.Background())
    defer cancel()
    go func() {
        sig := make(chan os.Signal, 1)
        signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
        <-sig
        cancel()
    }()

    go func() {
        <-ctx.Done()
        s.GracefulStop()
    }()

    if err := s.Serve(lis); err != nil {
        fmt.Fprintln(os.Stderr, "serve:", err)
        os.Exit(1)
    }
}
