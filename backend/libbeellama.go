package main

/*
#cgo CFLAGS: -I${SRCDIR}/beellama/include
#cgo LDFLAGS: -L${SRCDIR}/beellama/build/lib -lggml -lggml-base -lggml-cpu -lllama -lm -lpthread
#include "llama.h"
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include "ggml-backend.h"

static void ggml_backends_init(void) { ggml_backend_load_all(); }

// Use C's default-params constructors to avoid CGO struct-layout bugs.
static struct llama_model_params* model_default_params_copy(void) {
    struct llama_model_params * p = (struct llama_model_params *)malloc(sizeof(struct llama_model_params));
    *p = llama_model_default_params();
    return p;
}
static struct llama_context_params* ctx_default_params_copy(void) {
    struct llama_context_params * p = (struct llama_context_params *)malloc(sizeof(struct llama_context_params));
    *p = llama_context_default_params();
    return p;
}
static struct llama_sampler_chain_params* sampler_chain_default_params_copy(void) {
    struct llama_sampler_chain_params * p = (struct llama_sampler_chain_params *)malloc(sizeof(struct llama_sampler_chain_params));
    *p = llama_sampler_chain_default_params();
    return p;
}

// batch helper: heap-allocate the struct returned by llama_batch_init
static struct llama_batch* batch_alloc(int32_t n_tokens, int32_t embd, int32_t n_seq_max) {
    struct llama_batch * b = (struct llama_batch *)malloc(sizeof(struct llama_batch));
    *b = llama_batch_init(n_tokens, embd, n_seq_max);
    return b;
}
static void batch_free(struct llama_batch * b) {
    if (b == NULL) return;
    llama_batch_free(*b);
    free(b);
}

// chat message array helper
static struct llama_chat_message* chat_messages_alloc(void * roles, void * contents, size_t n) {
    const char ** r = (const char **)roles;
    const char ** c = (const char **)contents;
    struct llama_chat_message * msgs = (struct llama_chat_message *)malloc(sizeof(struct llama_chat_message) * n);
    for (size_t i = 0; i < n; i++) {
        msgs[i].role = r[i];
        msgs[i].content = c[i];
    }
    return msgs;
}
static void chat_messages_free(void * msgs) {
    if (msgs == NULL) return;
    free(msgs);
}
*/
import "C"
import (
    "fmt"
    "unsafe"
)

// Go-side type aliases so cgo_backend.go can reference CGO types without importing "C".
type LlamaModel = *C.struct_llama_model
type LlamaContext = *C.struct_llama_context
type LlamaVocab = *C.struct_llama_vocab
type LlamaSampler = *C.struct_llama_sampler
type LlamaBatch = *C.struct_llama_batch

func errf(format string, args ...any) error {
    return fmt.Errorf(format, args...)
}

// ---- default-params constructors (avoid CGO struct-layout bugs) ----

func llamaDefaultModelParams() *C.struct_llama_model_params {
    return (*C.struct_llama_model_params)(C.model_default_params_copy())
}
func freeModelParams(p *C.struct_llama_model_params) {
    C.free(unsafe.Pointer(p))
}
func llamaDefaultContextParams() *C.struct_llama_context_params {
    return (*C.struct_llama_context_params)(C.ctx_default_params_copy())
}
func freeContextParams(p *C.struct_llama_context_params) {
    C.free(unsafe.Pointer(p))
}
func llamaDefaultSamplerChainParams() *C.struct_llama_sampler_chain_params {
    return (*C.struct_llama_sampler_chain_params)(C.sampler_chain_default_params_copy())
}
func freeSamplerChainParams(p *C.struct_llama_sampler_chain_params) {
    C.free(unsafe.Pointer(p))
}

// ---- model ----

func init() { C.ggml_backends_init() }

func llamaModelLoadFromFile(path string) (*C.struct_llama_model, error) {
    cPath := C.CString(path)
    defer C.free(unsafe.Pointer(cPath))
    params := llamaDefaultModelParams()
    defer freeModelParams(params)
    model := C.llama_model_load_from_file(cPath, *params)
    if model == nil {
        return nil, errf("llama_model_load_from_file failed for %s", path)
    }
    return model, nil
}

func llamaModelFree(model *C.struct_llama_model) {
    C.llama_model_free(model)
}

func llamaModelGetVocab(model *C.struct_llama_model) *C.struct_llama_vocab {
    return C.llama_model_get_vocab(model)
}

func llamaModelNCtxTrain(model *C.struct_llama_model) int32 {
    return int32(C.llama_model_n_ctx_train(model))
}

func llamaModelRopeType(model *C.struct_llama_model) int32 {
    return int32(C.llama_model_rope_type(model))
}

func llamaModelNEmbd(model *C.struct_llama_model) int32 {
    return int32(C.llama_model_n_embd(model))
}

func llamaModelNLayer(model *C.struct_llama_model) int32 {
    return int32(C.llama_model_n_layer(model))
}

func llamaModelNParams(model *C.struct_llama_model) uint64 {
    return uint64(C.llama_model_n_params(model))
}

// ---- vocab ----

func llamaVocabBos(vocab *C.struct_llama_vocab) int32 {
    return int32(C.llama_vocab_bos(vocab))
}
func llamaVocabEos(vocab *C.struct_llama_vocab) int32 {
    return int32(C.llama_vocab_eos(vocab))
}
func llamaVocabEot(vocab *C.struct_llama_vocab) int32 {
    return int32(C.llama_vocab_eot(vocab))
}

// ---- context ----

func llamaContextInitFromModel(model *C.struct_llama_model, nCtx int32) (*C.struct_llama_context, error) {
    params := llamaDefaultContextParams()
    defer freeContextParams(params)
    params.n_ctx = C.uint32_t(nCtx)
    ctx := C.llama_init_from_model(model, *params)
    if ctx == nil {
        return nil, errf("llama_init_from_model failed (n_ctx=%d)", nCtx)
    }
    return ctx, nil
}

func llamaContextFree(ctx *C.struct_llama_context) {
    C.llama_free(ctx)
}

// ---- batch ----

func llamaBatchAlloc(nTokens, embd, nSeqMax int32) *C.struct_llama_batch {
    return (*C.struct_llama_batch)(C.batch_alloc(C.int32_t(nTokens), C.int32_t(embd), C.int32_t(nSeqMax)))
}

func llamaBatchFree(b *C.struct_llama_batch) {
    C.batch_free(b)
}

func llamaBatchGetOne(tokens []int32) *C.struct_llama_batch {
    n := len(tokens)
    tokSlice := make([]C.llama_token, n)
    for i, t := range tokens {
        tokSlice[i] = C.llama_token(t)
    }
    b := C.llama_batch_get_one((*C.llama_token)(unsafe.Pointer(&tokSlice[0])), C.int32_t(n))
    bp := (*C.struct_llama_batch)(C.malloc(C.sizeof_struct_llama_batch))
    *bp = b
    return bp
}

func llamaBatchSetTokens(b *C.struct_llama_batch, tokens []int32, positions []int32) {
    n := len(tokens)
    tokSlice := unsafe.Slice((*C.llama_token)(b.token), n)
    posSlice := unsafe.Slice((*C.llama_pos)(b.pos), n)
    nSeqIdSlice := unsafe.Slice((*C.int32_t)(b.n_seq_id), n)
    logitsSlice := unsafe.Slice((*C.int8_t)(b.logits), n)
    for i := 0; i < n; i++ {
        tokSlice[i] = C.llama_token(tokens[i])
        posSlice[i] = C.llama_pos(positions[i])
        nSeqIdSlice[i] = C.int32_t(1)
        seqIdArray := unsafe.Slice(b.seq_id, n)
        seqIdPtr := seqIdArray[i]
        unsafe.Slice(seqIdPtr, 1)[0] = C.llama_seq_id(0)
        logitsSlice[i] = C.int8_t(0)
    }
    // only the last token needs logits/embeddings output
    logitsSlice[n-1] = C.int8_t(1)
    b.n_tokens = C.int32_t(n)
}

func llamaBatchSetSingleToken(b *C.struct_llama_batch, token int32, pos int32) {
    tokSlice := unsafe.Slice((*C.llama_token)(b.token), 1)
    posSlice := unsafe.Slice((*C.llama_pos)(b.pos), 1)
    nSeqIdSlice := unsafe.Slice((*C.int32_t)(b.n_seq_id), 1)
    tokSlice[0] = C.llama_token(token)
    posSlice[0] = C.llama_pos(pos)
    nSeqIdSlice[0] = C.int32_t(1)
    seqIdArray := unsafe.Slice(b.seq_id, 1)
    seqIdPtr := seqIdArray[0]
    unsafe.Slice(seqIdPtr, 1)[0] = C.llama_seq_id(0)
    unsafe.Slice((*C.int8_t)(b.logits), 1)[0] = C.int8_t(1)
    b.n_tokens = C.int32_t(1)
}

func llamaBatchClear(b *C.struct_llama_batch) {
    // reset token count to 0; tokens are heap-allocated by llama_batch_init
    b.n_tokens = 0
}

func llamaBatchNTokens(b *C.struct_llama_batch) int32 {
    return int32(b.n_tokens)
}

func llamaBatchNSeq(b *C.struct_llama_batch) int32 {
    return int32(b.n_tokens)
}

func llamaBatchTokenIds(b *C.struct_llama_batch) []int32 {
    n := int(b.n_tokens)
    if n <= 0 || b.token == nil {
        return nil
    }
    tokSlice := unsafe.Slice(b.token, n)
    out := make([]int32, n)
    for i := 0; i < n; i++ {
        out[i] = int32(tokSlice[i])
    }
    return out
}

// ---- decode ----

func llamaDecode(ctx *C.struct_llama_context, batch *C.struct_llama_batch) error {
    rc := C.llama_decode(ctx, *batch)
    if rc != 0 {
        return errf("llama_decode returned %d", int(rc))
    }
    return nil
}

func llamaGetLogits(ctx *C.struct_llama_context, idx int32) *C.float {
    return C.llama_get_logits_ith(ctx, C.int32_t(idx))
}

// llamaGetLogitsSlice returns a Go []float32 slice of the logits for the given position.
func llamaGetLogitsSlice(model *C.struct_llama_model, ctx *C.struct_llama_context, idx int32) []float32 {
    ptr := C.llama_get_logits_ith(ctx, C.int32_t(idx))
    if ptr == nil {
        return nil
    }
    n := int(llamaModelNTokens(model))
    return unsafe.Slice((*float32)(unsafe.Pointer(ptr)), n)
}

// llamaGetEmbeddingsSlice returns a Go []float32 slice of the embeddings for the given position.
func llamaGetEmbeddingsSlice(model *C.struct_llama_model, ctx *C.struct_llama_context, idx int32) []float32 {
    ptr := C.llama_get_embeddings_ith(ctx, C.int32_t(idx))
    if ptr == nil {
        return nil
    }
    n := int(llamaModelNEmbd(model))
    return unsafe.Slice((*float32)(unsafe.Pointer(ptr)), n)
}

// llamaChatApplyTemplateString is a Go-side wrapper that takes a string template.
func llamaChatApplyTemplateString(tmpl string, messages []chatMessage, addAssistant bool, buf []byte) (int, error) {
    cTmpl := C.CString(tmpl)
    defer C.free(unsafe.Pointer(cTmpl))
    return llamaChatApplyTemplate(cTmpl, messages, addAssistant, buf)
}

// ---- sampler chain ----

func llamaSamplerChainInit() *C.struct_llama_sampler {
    params := llamaDefaultSamplerChainParams()
    defer freeSamplerChainParams(params)
    return C.llama_sampler_chain_init(*params)
}

func llamaSamplerChainFree(chain *C.struct_llama_sampler) {
    C.llama_sampler_free(chain)
}

func llamaSamplerChainAdd(chain *C.struct_llama_sampler, sampler *C.struct_llama_sampler) {
    C.llama_sampler_chain_add(chain, sampler)
}

func llamaSamplerSample(chain *C.struct_llama_sampler, ctx *C.struct_llama_context, idx int32) int32 {
    return int32(C.llama_sampler_sample(chain, ctx, C.int32_t(idx)))
}

func llamaSamplerAccept(chain *C.struct_llama_sampler, token int32) {
    C.llama_sampler_accept(chain, C.llama_token(token))
}

// ---- samplers ----

func llamaSamplerInitTemp(temp float32) *C.struct_llama_sampler {
    return C.llama_sampler_init_temp(C.float(temp))
}
func llamaSamplerInitTopK(k int32) *C.struct_llama_sampler {
    return C.llama_sampler_init_top_k(C.int32_t(k))
}
func llamaSamplerInitTopP(p float32, minKeep int) *C.struct_llama_sampler {
    return C.llama_sampler_init_top_p(C.float(p), C.size_t(minKeep))
}
func llamaSamplerInitMinP(p float32, minKeep int) *C.struct_llama_sampler {
    return C.llama_sampler_init_min_p(C.float(p), C.size_t(minKeep))
}
func llamaSamplerInitDist(seed uint32) *C.struct_llama_sampler {
    return C.llama_sampler_init_dist(C.uint32_t(seed))
}
func llamaSamplerInitGreedy() *C.struct_llama_sampler {
    return C.llama_sampler_init_greedy()
}
func llamaSamplerFree(smpl *C.struct_llama_sampler) {
    C.llama_sampler_free(smpl)
}
func llamaSamplerReset(smpl *C.struct_llama_sampler) {
    C.llama_sampler_reset(smpl)
}

// ---- chat ----

func llamaChatApplyTemplate(tmpl *C.char, messages []chatMessage, addAssistant bool, buf []byte) (int, error) {
    // build C arrays
    roles := make([]*C.char, len(messages))
    contents := make([]*C.char, len(messages))
    for i, m := range messages {
        roles[i] = C.CString(m.Role)
        contents[i] = C.CString(m.Content)
    }
    defer func() {
        for _, r := range roles { C.free(unsafe.Pointer(r)) }
        for _, c := range contents { C.free(unsafe.Pointer(c)) }
    }()
    n := len(messages)
    msgs := (*C.struct_llama_chat_message)(C.chat_messages_alloc(
        unsafe.Pointer(&roles[0]),
        unsafe.Pointer(&contents[0]),
        C.size_t(n),
    ))
    defer C.chat_messages_free(unsafe.Pointer(msgs))
    cbuf := make([]C.char, len(buf))
    rc := C.llama_chat_apply_template(tmpl, msgs, C.size_t(n), C.bool(addAssistant), &cbuf[0], C.int32_t(len(buf)))
    if rc < 0 {
        return int(rc), errf("llama_chat_apply_template failed (%d)", int(rc))
    }
    // copy buffer
    nOut := 0
    for i := 0; i < len(buf); i++ {
        if cbuf[i] == 0 { break }
        buf[i] = byte(cbuf[i])
        nOut++
    }
    return nOut, nil
}

type chatMessage struct {
    Role    string
    Content string
}

// ---- tokenize / detokenize / token_to_piece ----

func llamaTokenize(vocab *C.struct_llama_vocab, text string, addSpecial, parseSpecial bool) ([]int32, error) {
    nText := len(text)
    cText := C.CString(text)
    defer C.free(unsafe.Pointer(cText))
    // first pass: determine n_tokens
    nTokens := C.llama_tokenize(vocab, cText, C.int32_t(nText), nil, 0, C.bool(addSpecial), C.bool(parseSpecial))
    if nTokens < 0 {
        // llama_tokenize returns the required token count as a negative value
        // when the output buffer is too small / nil.
        nTokens = -nTokens
    }
    if nTokens == 0 {
        return nil, nil
    }
    nTok := int(nTokens)
    tokSlice := make([]C.llama_token, nTok)
    rc := C.llama_tokenize(vocab, cText, C.int32_t(nText), (*C.llama_token)(unsafe.Pointer(&tokSlice[0])), C.int32_t(nTok), C.bool(addSpecial), C.bool(parseSpecial))
    if rc != nTokens {
        return nil, errf("llama_tokenize second pass mismatch (got %d, want %d)", int(rc), int(nTokens))
    }
    out := make([]int32, nTok)
    for i := 0; i < nTok; i++ {
        out[i] = int32(tokSlice[i])
    }
    return out, nil
}

func llamaDetokenize(vocab *C.struct_llama_vocab, tokens []int32, removeSpecial, unparseSpecial bool) (string, error) {
    n := len(tokens)
    tokSlice := make([]C.llama_token, n)
    for i, t := range tokens {
        tokSlice[i] = C.llama_token(t)
    }
    // first pass: determine buffer size
    nText := C.llama_detokenize(vocab, (*C.llama_token)(unsafe.Pointer(&tokSlice[0])), C.int32_t(n), nil, 0, C.bool(removeSpecial), C.bool(unparseSpecial))
    if nText < 0 {
        // negative means it would have been nText bytes
        nText = -nText
    }
    cText := make([]C.char, nText+1)
    rc := C.llama_detokenize(vocab, (*C.llama_token)(unsafe.Pointer(&tokSlice[0])), C.int32_t(n), &cText[0], C.int32_t(nText+1), C.bool(removeSpecial), C.bool(unparseSpecial))
    if rc < 0 {
        return "", errf("llama_detokenize second pass failed (%d)", int(rc))
    }
    text := make([]byte, 0, rc)
    for i := 0; i < int(rc); i++ {
        if cText[i] == 0 { break }
        text = append(text, byte(cText[i]))
    }
    return string(text), nil
}

func llamaTokenToPiece(vocab *C.struct_llama_vocab, token int32, lstrip, special bool) (string, error) {
    // first pass: determine size
    n := C.llama_token_to_piece(vocab, C.llama_token(token), nil, 0, C.int32_t(0), C.bool(special))
    if n < 0 {
        n = -n
    }
    buf := make([]C.char, n+1)
    rc := C.llama_token_to_piece(vocab, C.llama_token(token), &buf[0], C.int32_t(n+1), C.int32_t(0), C.bool(special))
    if rc < 0 {
        return "", errf("llama_token_to_piece second pass failed (%d)", int(rc))
    }
    out := make([]byte, 0, rc)
    for i := 0; i < int(rc); i++ {
        if buf[i] == 0 { break }
        out = append(out, byte(buf[i]))
    }
    return string(out), nil
}

// ---- embeddings ----

func llamaGetEmbeddings(ctx *C.struct_llama_context, idx int32) *C.float {
    return C.llama_get_embeddings_ith(ctx, C.int32_t(idx))
}

func llamaGetEmbeddingsIth(ctx *C.struct_llama_context, idx int32) *C.float {
    return C.llama_get_embeddings_ith(ctx, C.int32_t(idx))
}

func llamaSetEmbeddings(ctx *C.struct_llama_context, embeddings bool) {
    C.llama_set_embeddings(ctx, C.bool(embeddings))
}

// ---- model info ----

func llamaVocabNTokens(vocab *C.struct_llama_vocab) int32 {
    return int32(C.llama_vocab_n_tokens(vocab))
}

func llamaModelNHead(model *C.struct_llama_model) int32 {
    return int32(C.llama_model_n_head(model))
}

func llamaModelNHeadKv(model *C.struct_llama_model) int32 {
    return int32(C.llama_model_n_head_kv(model))
}

func llamaModelNEmbdInp(model *C.struct_llama_model) int32 {
    return int32(C.llama_model_n_embd_inp(model))
}

func llamaModelNEmbdOut(model *C.struct_llama_model) int32 {
    return int32(C.llama_model_n_embd_out(model))
}

func llamaModelNSeqMax(model *C.struct_llama_model) int32 {
    return int32(C.llama_model_n_ctx_train(model))
}

func llamaModelNTokens(model *C.struct_llama_model) int32 {
    vocab := C.llama_model_get_vocab(model)
    return int32(C.llama_vocab_n_tokens(vocab))
}

func llamaModelNEmbdHead(model *C.struct_llama_model) int32 {
    nEmbd := int32(C.llama_model_n_embd(model))
    nHead := int32(C.llama_model_n_head(model))
    if nHead <= 0 {
        return nEmbd
    }
    return nEmbd / nHead
}

func llamaModelNVocab(model *C.struct_llama_model) int32 {
    return llamaModelNTokens(model)
}

func llamaModelGetChatTemplate(model *C.struct_llama_model, name *C.char) string {
    tmpl := C.llama_model_chat_template(model, name)
    if tmpl == nil {
        return ""
    }
    return C.GoString(tmpl)
}

// llamaModelGetChatTemplateString is a Go-side wrapper that takes a string name.
func llamaModelGetChatTemplateString(model *C.struct_llama_model, name string) string {
    cName := C.CString(name)
    defer C.free(unsafe.Pointer(cName))
    return llamaModelGetChatTemplate(model, cName)
}
