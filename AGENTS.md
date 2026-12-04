# localai-beellama-backend — learnings

- Docker unavailable (permission denied on docker.sock). Reproduce locally: build libllama (/tmp/beellama-build, commit 84b6530), copy headers+libs into `backend/beellama/{include,build/lib}` (+ symlink libllama.so), protoc-generate pb, `go build -o /tmp/beellama-shim .`, download model to /tmp, run shim + smokeclient / `go test`.
- Root cause: `llama_batch_init` mallocs `batch.logits` uninitialized; sampler aborts (`batch.logits[idx] != true`). Fix (committed, dcf2908): set `logits[n-1]=1` (last token) in `llamaBatchSetTokens`, `logits[0]=1` in `llamaBatchSetSingleToken` in backend/libbeellama.go.
- Status: Predict fix verified — idx into output_ids (not batch position); use -1 (last output) and llama_sampler_accept after each sample. Local repro passes (TestPredictRepro); Docker smoke blocked.
- Smoke flow: Health → LoadModel → Predict → Status → Free; exit 0 on SMOKE PASS.
- pb/ generated at build time, not committed.
