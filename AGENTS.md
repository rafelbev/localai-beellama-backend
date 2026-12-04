# localai-beellama-backend — learnings

- Docker unavailable (permission denied on docker.sock). Reproduce locally: build libllama (/tmp/beellama-build, commit 84b6530), copy headers+libs into `backend/beellama/{include,build/lib}` (+ symlink libllama.so), protoc-generate pb, `go build -o /tmp/beellama-shim .`, download model to /tmp, run shim + smokeclient / `go test`.
- Root cause: `llama_batch_init` mallocs `batch.logits` uninitialized; sampler aborts (`batch.logits[idx] != true`). Fix (committed, dcf2908): set `logits[n-1]=1` (last token) in `llamaBatchSetTokens`, `logits[0]=1` in `llamaBatchSetSingleToken` in backend/libbeellama.go.
- Status: Predict STILL crashes — `get_logits_ith: invalid logits id 9, reason: batch.logits[9] != true` (context's output_ids does not map token 9; out_ids built from logits flags may not be applied to the stored batch). Fix not verified; not a clean pass.
- Smoke flow: Health → LoadModel → Predict → Status → Free; exit 0 on SMOKE PASS.
- pb/ generated at build time, not committed.
