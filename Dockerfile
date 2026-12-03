# syntax=docker/dockerfile:1

# beellama LocalAI backend image.
#
# Stage 1 builds libllama.so from the beellama fork (anbeeld/beellama.cpp,
# v0.5.0) and the Go backend (CGO, links libllama). Stage 2 drops the binary +
# libllama.so + run.sh + metadata.json into the published beellama server image.

# --- Stage 1a: build libllama.so from the fork ---
FROM debian:bookworm AS libllama
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch v0.5.0 https://github.com/anbeeld/beellama.cpp /src/fork
WORKDIR /src/fork
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DBUILD_TESTS=OFF -DBUILD_TOOLS=OFF -DBUILD_EXAMPLES=OFF \
    -DBUILD_SERVER=OFF -DBUILD_APP=OFF -DBUILD_UI=OFF -DBUILD_COMMON=OFF \
    -DBUILD_CUDA=OFF -DBUILD_VULKAN=OFF \
    -DUSE_OPENSSL=OFF \
    -DCMAKE_INSTALL_PREFIX=/install \
 && cmake --build build --target llama -j"$(nproc)"

# --- Stage 1b: build the Go backend ---
FROM golang:1.27-bookworm AS builder
RUN apt-get update && apt-get install -y --no-install-recommends protobuf-compiler gcc g++ make && rm -rf /var/lib/apt/lists/*
RUN go install google.golang.org/protobuf/cmd/protoc-gen-go@v1.34.1 \
 && go install google.golang.org/grpc/cmd/protoc-gen-go-grpc@v1.4.0
ENV PATH=/root/go/bin:$PATH

WORKDIR /src
COPY backend/ ./
COPY --from=libllama /src/fork/include/ ./beellama/include/
COPY --from=libllama /src/fork/ggml/include/ ./beellama/include/
COPY --from=libllama /src/fork/build/bin/libllama.so* ./beellama/build/lib/
RUN mkdir -p /gen \
 && protoc --go_out=/gen --go-grpc_out=/gen backend.proto \
 && mkdir -p pb \
 && find /gen -name '*.go' -exec cp {} pb/ \; \
 && go mod tidy \
 && go build -ldflags="-s -w" -o /beellama-shim .

# --- Stage 2: drop the binary into the beellama server image ---
FROM ghcr.io/anbeeld/beellama.cpp:server-cuda13-v0.5.0

COPY --from=builder /beellama-shim /beellama-shim
COPY --from=libllama /src/fork/build/bin/libllama.so* /usr/local/lib/
RUN ldconfig && chmod +x /beellama-shim
COPY run.sh /run.sh
COPY metadata.json /metadata.json
RUN chmod +x /run.sh

ENTRYPOINT ["/run.sh"]
