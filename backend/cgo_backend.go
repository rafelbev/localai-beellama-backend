package main

import (
    "context"
    "fmt"
    "path/filepath"
    "sync"

    "github.com/rafelbev/localai-beellama-backend/backend/pb"
)

// cgoBackend is a LocalAI Backend implementation backed by libllama directly (no llama-server subprocess).
type cgoBackend struct {
    pb.UnimplementedBackendServer

    mu    sync.Mutex
    model LlamaModel
    ctx   LlamaContext
    vocab LlamaVocab
    nCtx  int32
    embed bool
}

func newCgoBackend() *cgoBackend {
    return &cgoBackend{}
}

func (b *cgoBackend) freeLocked() {
    if b.ctx != nil {
        llamaContextFree(b.ctx)
        b.ctx = nil
    }
    if b.model != nil {
        llamaModelFree(b.model)
        b.model = nil
    }
    b.vocab = nil
    b.embed = false
}

func (b *cgoBackend) Health(ctx context.Context, req *pb.HealthMessage) (*pb.Reply, error) {
    return &pb.Reply{Message: []byte("OK")}, nil
}

func (b *cgoBackend) Free(ctx context.Context, req *pb.HealthMessage) (*pb.Result, error) {
    b.mu.Lock()
    defer b.mu.Unlock()
    b.freeLocked()
    return &pb.Result{Message: "freed", Success: true}, nil
}

func (b *cgoBackend) LoadModel(ctx context.Context, req *pb.ModelOptions) (*pb.Result, error) {
    b.mu.Lock()
    defer b.mu.Unlock()

    b.freeLocked()

    modelPath := req.ModelFile
    if modelPath == "" {
        modelPath = req.Model
        if !filepath.IsAbs(modelPath) && req.ModelPath != "" {
            modelPath = filepath.Join(req.ModelPath, modelPath)
        }
    }
    if modelPath == "" {
        return &pb.Result{Message: "no model specified", Success: false}, nil
    }

    model, err := llamaModelLoadFromFile(modelPath)
    if err != nil {
        return &pb.Result{Message: fmt.Sprintf("load model failed: %v", err), Success: false}, nil
    }

    nCtx := req.ContextSize
    if nCtx <= 0 {
        nCtx = 4096
    }

    ctxPtr, err := llamaContextInitFromModel(model, nCtx)
    if err != nil {
        llamaModelFree(model)
        return &pb.Result{Message: fmt.Sprintf("init context failed: %v", err), Success: false}, nil
    }

    b.model = model
    b.ctx = ctxPtr
    b.vocab = llamaModelGetVocab(model)
    b.nCtx = nCtx
    b.embed = req.Embeddings

    if b.embed {
        llamaSetEmbeddings(ctxPtr, true)
    }

    return &pb.Result{
        Message: fmt.Sprintf("loaded %s (n_ctx=%d)", modelPath, nCtx),
        Success: true,
    }, nil
}

func (b *cgoBackend) Status(ctx context.Context, req *pb.HealthMessage) (*pb.StatusResponse, error) {
    b.mu.Lock()
    defer b.mu.Unlock()

    state := pb.StatusResponse_UNINITIALIZED
    if b.model != nil && b.ctx != nil {
        state = pb.StatusResponse_READY
    }

    return &pb.StatusResponse{State: state}, nil
}

func (b *cgoBackend) Predict(ctx context.Context, req *pb.PredictOptions) (*pb.Reply, error) {
    b.mu.Lock()
    defer b.mu.Unlock()

    if b.model == nil || b.ctx == nil {
        return &pb.Reply{Message: []byte("no model loaded")}, nil
    }

    prompt := req.Prompt
    if len(req.Messages) > 0 {
        prompt = b.buildChatPrompt(req.Messages)
    }

    tokens, err := llamaTokenize(b.vocab, prompt, true, true)
    if err != nil {
        return &pb.Reply{Message: []byte(fmt.Sprintf("tokenize failed: %v", err))}, nil
    }
    if len(tokens) == 0 {
        return &pb.Reply{Message: []byte("empty prompt")}, nil
    }

    maxTokens := int(req.Tokens)
    if maxTokens <= 0 {
        maxTokens = 128
    }
    maxTokens = minInt(maxTokens, int(b.nCtx)-len(tokens))
    if maxTokens <= 0 {
        return &pb.Reply{Message: []byte("prompt exceeds context size")}, nil
    }

    batch := llamaBatchAlloc(int32(len(tokens)), 0, 1)
    defer llamaBatchFree(batch)
    llamaBatchSetTokens(batch, tokens, makePositions(len(tokens)))
    if err := llamaDecode(b.ctx, batch); err != nil {
        return &pb.Reply{Message: []byte(fmt.Sprintf("decode prompt failed: %v", err))}, nil
    }

    chain := llamaSamplerChainInit()
    defer llamaSamplerChainFree(chain)

    if req.Temperature > 0 {
        smpl := llamaSamplerInitTemp(req.Temperature)
        llamaSamplerChainAdd(chain, smpl)
        llamaSamplerFree(smpl)
    }
    if req.TopK > 0 {
        smpl := llamaSamplerInitTopK(int32(req.TopK))
        llamaSamplerChainAdd(chain, smpl)
        llamaSamplerFree(smpl)
    }
    if req.TopP > 0 && req.TopP < 1.0 {
        smpl := llamaSamplerInitTopP(req.TopP, 1)
        llamaSamplerChainAdd(chain, smpl)
        llamaSamplerFree(smpl)
    }
    if req.MinP > 0 {
        smpl := llamaSamplerInitMinP(req.MinP, 1)
        llamaSamplerChainAdd(chain, smpl)
        llamaSamplerFree(smpl)
    }
    distSmpl := llamaSamplerInitDist(uint32(req.Seed))
    llamaSamplerChainAdd(chain, distSmpl)
    llamaSamplerFree(distSmpl)

    output := make([]int32, 0, maxTokens)
    eos := llamaVocabEos(b.vocab)
    curPos := int32(len(tokens))

    for i := 0; i < maxTokens; i++ {
        idx := int32(len(tokens) - 1)
        if i > 0 {
            idx = curPos - 1
        }

        token := llamaSamplerSample(chain, b.ctx, idx)
        if !req.IgnoreEOS && token == eos {
            break
        }

        output = append(output, token)

        feedBatch := llamaBatchAlloc(1, 0, 1)
        llamaBatchSetSingleToken(feedBatch, token, curPos)
        if err := llamaDecode(b.ctx, feedBatch); err != nil {
            llamaBatchFree(feedBatch)
            return &pb.Reply{Message: []byte(fmt.Sprintf("decode feed failed: %v", err))}, nil
        }
        llamaBatchFree(feedBatch)
        curPos++
    }

    text, err := llamaDetokenize(b.vocab, output, true, true)
    if err != nil {
        return &pb.Reply{Message: []byte(fmt.Sprintf("detokenize failed: %v", err))}, nil
    }

    return &pb.Reply{
        Message:      []byte(text),
        Tokens:       int32(len(output)),
        PromptTokens: int32(len(tokens)),
    }, nil
}

func (b *cgoBackend) Embedding(ctx context.Context, req *pb.PredictOptions) (*pb.EmbeddingResult, error) {
    b.mu.Lock()
    defer b.mu.Unlock()

    if b.model == nil || b.ctx == nil {
        return &pb.EmbeddingResult{}, nil
    }

    tokens, err := llamaTokenize(b.vocab, req.Prompt, true, true)
    if err != nil {
        return &pb.EmbeddingResult{}, nil
    }
    if len(tokens) == 0 {
        return &pb.EmbeddingResult{}, nil
    }

    llamaSetEmbeddings(b.ctx, true)

    batch := llamaBatchAlloc(int32(len(tokens)), 1, 1)
    defer llamaBatchFree(batch)
    llamaBatchSetTokens(batch, tokens, makePositions(len(tokens)))
    if err := llamaDecode(b.ctx, batch); err != nil {
        llamaSetEmbeddings(b.ctx, false)
        return &pb.EmbeddingResult{}, nil
    }

    idx := int32(len(tokens) - 1)
    emb := llamaGetEmbeddingsSlice(b.model, b.ctx, idx)

    llamaSetEmbeddings(b.ctx, false)

    return &pb.EmbeddingResult{
        Embeddings: emb,
        Dim:        int32(len(emb)),
        Tokens:     int32(len(tokens)),
        Layout:     pb.EmbeddingLayout_EMBEDDING_LAYOUT_FINAL,
    }, nil
}

func (b *cgoBackend) ModelMetadata(ctx context.Context, req *pb.ModelOptions) (*pb.ModelMetadataResponse, error) {
    b.mu.Lock()
    defer b.mu.Unlock()

    if b.model == nil {
        return &pb.ModelMetadataResponse{}, nil
    }

    tmpl := llamaModelGetChatTemplateString(b.model, "")

    return &pb.ModelMetadataResponse{
        RenderedTemplate: tmpl,
    }, nil
}

func (b *cgoBackend) buildChatPrompt(messages []*pb.Message) string {
    if b.model == nil {
        return ""
    }

    tmpl := llamaModelGetChatTemplateString(b.model, "")
    if tmpl == "" {
        out := ""
        for _, m := range messages {
            out += fmt.Sprintf("[%s] %s\n", m.Role, m.Content)
        }
        return out
    }

    msgs := make([]chatMessage, len(messages))
    for i, m := range messages {
        msgs[i] = chatMessage{Role: m.Role, Content: m.Content}
    }

    buf := make([]byte, 16384)
    n, err := llamaChatApplyTemplateString(tmpl, msgs, true, buf)
    if err != nil {
        return ""
    }
    return string(buf[:n])
}

func makePositions(n int) []int32 {
    pos := make([]int32, n)
    for i := 0; i < n; i++ {
        pos[i] = int32(i)
    }
    return pos
}

func minInt(a, b int) int {
    if a < b {
        return a
    }
    return b
}
