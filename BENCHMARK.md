# RTX inference benchmark

`bench_rtx.py` evaluates batch-one greedy generation with seven workloads, including 2,048- and 4,096-token retrieval contexts. The 1,008-token case generates across the 1,024-token sliding-window boundary. The suite requests 128–256 output tokens per timed workload. It preserves the `engine/infer.py` interface and runs alongside the historical four-workload referee.

## Run a comparison

Use the same GPU, checkpoint revision, Python environment and seed. Run each checkout in its own process so it loads a single copy of the model.

```bash
# Run from the control checkout containing this benchmark
python bench_rtx.py --output /tmp/inkling-control.json --engine-commit "$(git rev-parse HEAD)"

# Run from the candidate checkout containing the identical benchmark
python bench_rtx.py --output /tmp/inkling-candidate.json --control /tmp/inkling-control.json --engine-commit "$(git rev-parse HEAD)"
```

For an independent fixture, run both versions again with a different `--seed`. Keep the seed and repeat count the same within each comparison. Pass `--checkpoint-revision` on both runs to record the pinned weights.

Pass `--chat-template /tmp/inkling/chat_template.jinja` to render the official chat format. The default direct-answer mode explicitly starts the assistant's visible response. `--chat-mode reasoning` instead measures unrestricted reasoning and grades only the final response. The suite fingerprints the input format and refuses to compare different modes. Set `--objective prefill` to judge a change on the geometric mean of prompt tokens divided by TTFT for the three long cases, while retaining the latency and quality guards.

## Try tiled prefill

Set `INKLING_TILED_PREFILL=1` for the native candidate run. This enables tiled attention for prompts of at least 512 tokens and computes only the last prompt position's logits during generation. The held-out run passed the quality checks with some changes to greedy token sequences, so enable this mode where exact output parity is unnecessary.

## Measure cached tool follow-ups

`engine.infer.generate_turn` takes the full tokenized conversation and reuses its exact committed prefix. Give one conversation exclusive access to the engine state. Use `reset_session` before handing the state to another caller. The optional `on_tokens` callback receives the first token and each subsequent accepted group of tokens as decoding progresses.

For several resident conversations, `engine.session_pool.SessionPool` loads the weights once and gives each handle its own KV cache, convolution state and decode graphs. Concurrent callers alternate at prefill chunk and decode step boundaries. Set the session and context limits when constructing the pool. Close idle handles to release their state.

```bash
INKLING_TILED_PREFILL=1 python bench_agentic.py --contexts 8000 32000 64000 \
  --pairs 3 --output /tmp/inkling-session-results.json
```

Each synthetic tool follow-up measures a warm continuation and a full replay of the same prompt. The report includes raw samples, retrieval outcomes and exact output agreement. Use at least 20 pairs to emit p95 values. Run `PYTHONPATH=. python tests/test_sessions.py` to exercise cache growth, the sliding-window boundary and replay after editing a prefix.

Run `PYTHONPATH=. python tests/test_session_pool.py` to verify three simultaneous 8K conversations, cancellation, cache isolation and session admission.

Use the streaming comparison to measure the same synthetic tool follow-ups on each backend.

```bash
INKLING_TILED_PREFILL=1 python bench_agentic_compare.py --backend native \
  --contexts 8000 --concurrency 3 --waves 7 --output /tmp/native-agentic.json
python bench_agentic_compare.py --backend vllm \
  --contexts 8000 --concurrency 3 --waves 7 --output /tmp/vllm-agentic.json
```

Run the backends in separate processes on the same GPU. The vLLM adapter enables prefix caching and reports the observed cached-token count when the runtime exposes it. The report lists the first wave separately from the steady waves and includes retrieval outcomes.

On one RTX PRO 6000 Blackwell Server Edition, both backends reused the full prefix and passed 21 of 21 steady retrieval checks at each length. Each turn requested 12 output tokens, with three concurrent requests.

| Cached prefix | Native p95 first token | vLLM p95 first token | Native p95 full turn | vLLM p95 full turn |
|---|---:|---:|---:|---:|
| 8K | 593 ms | 54 ms | 853 ms | 125 ms |
| 32K | 587 ms | 71 ms | 947 ms | 153 ms |
| 64K | 601 ms | 95 ms | 1,029 ms | 187 ms |

The 32K and 64K native runs used split-key decode. The vLLM runs used DSpark and enabled prefix caching. The numbers measure synthetic tool follow-ups in process.

Set `INKLING_TILED_DECODE=1` to try split-key global attention during speculative verification. Compare the first wave across several nearby context lengths to expose new decode graph buckets. The first bucket still initializes the fixed-shape projections. Later buckets can reuse the compiled projections.

Set `INKLING_COMPACT_DRAFT_FEATS=1` to retain just the drafter's last committed target feature. In the held-out native comparison this matched all seven timed output sequences, passed all 12 regression checks, and lowered reported resident memory from 77.22 GB to 76.91 GB. Decode throughput was 147.89 versus 147.85 tok/s.

For the workspace task eval, run `bench_agentic_tasks.py` with the same backend and concurrency arguments. The agent uses Inkling's tool protocol to edit `query.sql` in a fresh workspace. The grader checks the saved query on additional data and records task time, post-tool latency and the tool transcript.

```bash
INKLING_TILED_PREFILL=1 INKLING_TILED_DECODE=1 python bench_agentic_tasks.py \
  --backend native --contexts 8000 --concurrency 3 --output /tmp/native-tasks.json
python bench_agentic_tasks.py --backend vllm \
  --contexts 8000 --concurrency 3 --output /tmp/vllm-tasks.json
```

## Exercise the streaming service

```bash
INKLING_TILED_PREFILL=1 INKLING_TILED_DECODE=1 python serve_agentic.py \
  --max-sessions 3 --max-context-tokens 68100 --port 8000
```

The service binds to loopback. Create a handle with `POST /v1/sessions` and submit the first conversation using `prompt_token_ids`, `max_tokens`, and an optional `stop_token_id` to `POST /v1/sessions/{id}/turns`.

The response streams `tokens` events followed by `done` with the committed revision, cache hit count, and finish reason. The committed conversation includes the generated token IDs. For the next tool result, pass only the new `append_token_ids`, the `expected_revision` from the previous turn, and `max_tokens`. A stale retry or a second in-flight turn receives HTTP 409. Use `GET /v1/sessions/{id}` to check the revision, committed token count, and busy status after a transport interruption.

Closing the connection or sending `POST /v1/sessions/{id}/cancel` signals cancellation at the next scheduling boundary. A cancelled turn preserves the last committed revision. Release the cache with `DELETE /v1/sessions/{id}` once the turn has unwound.

Run the workspace benchmark over HTTP in a second terminal. Its report includes `wire_input_tokens` so you can confirm which tool follow-ups sent only a delta, and it times first token and completion over the connection.

```bash
python bench_agentic_tasks.py --backend native-http --service-url http://127.0.0.1:8000 \
  --contexts 8000 32000 64000 --concurrency 3 --repeats 3 --output /tmp/native-http-tasks.json
```

Use `PYTHONPATH=. python tests/test_session_http.py` to check the HTTP protocol and actual loopback disconnect handling with a deterministic engine double. Use `PYTHONPATH=. python tests/test_session_gpu_http.py --output /tmp/gpu-http.json` against the running server to check GPU-backed retrieval and cancellation.

For a wire-to-wire comparison, stop the native server and start the pinned Inkling-compatible vLLM runtime with the same checkpoint and server context limit.

```bash
vllm serve /tmp/inkling --served-model-name inkling-2-mini --host 127.0.0.1 \
  --port 8000 --max-model-len 68100 --max-num-seqs 3 --gpu-memory-utilization 0.95 \
  --enable-prefix-caching --enable-prompt-tokens-details --limit-mm-per-prompt '{"image":0}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7}'
python bench_agentic_tasks.py --backend vllm-http --service-url http://127.0.0.1:8000 \
  --contexts 8000 32000 64000 --concurrency 3 --repeats 3 --output /tmp/vllm-http-tasks.json
```

The vLLM adapter sends the full tokenized request to its completions endpoint and records the prefix hits reported by the server. Match contexts, concurrency, and token budgets on both HTTP runs. [vLLM streaming token IDs](https://docs.vllm.ai/en/stable/api/vllm/entrypoints/openai/completion/protocol/) · [vLLM serve options](https://docs.vllm.ai/en/latest/cli/serve/)

## What the report measures

- Cold model load and workload warm-ups are reported separately. CUDA-synchronized medians report time to first token, full-response latency, and decode throughput. Decode time is estimated by subtracting the paired first-token measurement from the full-response measurement. Each workload retains five timing pairs by default.
- The frozen regression suite uses the 12 existing must-pass checks from `prepare_gpu.py`. The performance gate also requires reproducible timed outputs, exact output lengths, and teacher-forced loss within 1% on average and 3% in each of six domains.
- The separate capability suite reports 27 development cases covering arithmetic, typed JSON, identifier lookup, and long-context retrieval. Record its pass rate and per-case outcomes. When cases repeatedly pass and represent required behavior, freeze them in the regression suite after reviewing the transcripts.
- The candidate must beat the control's geometric-mean decode throughput by more than the larger of 1.5% or twice the measured noise. It must also stay within 10% on each workload for decode, first-token latency, and full-response latency, with peak allocated memory below 95% of GPU capacity.
- The JSON includes each raw timing sample, per-case quality outcomes, exact output agreement with the control, and both allocated and reserved VRAM. Use interleaved control and candidate runs to confirm a speedup before promoting it.

This suite measures one request at a time on a single GPU. A serving release also needs representative traffic replay, concurrency and tail-latency targets, and recovery tests against its serving interface.

For a held-out comparison, provide the same evaluator-only `--holdout` JSON file to the control and candidate. It takes an integer `seed`, a `prompts` mapping with `chat`, `code`, `reasoning`, and `structured` entries, and `cases` rows of `[name, prompt, grader, expected]`. Graders support `int`, `word`, and `json`. Keep held-out fixtures and `--transcripts` outputs outside the optimizer's workspace. The result reports pass rates with Wilson intervals to show the uncertainty of a small test set. Use timing results from both the development and held-out distributions when selecting a speed change.

## Compare another engine

Run the same fixtures under an Inkling-compatible vLLM nightly on the same GPU. Pass the same checkpoint revision, repeats and seed used for the native result. The vLLM adapter sends the exact token IDs, disables prefix caching, uses greedy sampling, and requests the same fixed number of tokens. Use separate vLLM processes for plain decoding and DSpark.

```bash
python bench_rtx.py --backend vllm --draft-tokens 7 --model-dir /tmp/inkling \
  --checkpoint-revision "$CHECKPOINT_REVISION" --control /tmp/inkling-control.json \
  --output /tmp/inkling-vllm-dspark.json
```

This comparison uses an offline engine interface. For a streaming server, run the vLLM recipe's SPEED-Bench serving workload and record aggregate throughput, TTFT and per-token tail latencies. The public vLLM figures use a temperature of 1.0 and multiple users, so record them separately from this greedy suite. [vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini) · [Hugging Face RTX benchmark](https://huggingface.co/blog/inkling-2-mini-inference-hillclimb)

## Published single-GPU reference points

| Engine | Reported result | Conditions |
|---|---|---|
| vLLM nightly + DSpark | 190.6 tok/s solo, 716 tok/s across eight users, 20.7K/20.6K tok/s prefill at 4K/32K | Temperature 1, thinking enabled, 512 output tokens, 12 repetitions for the solo result. [Hugging Face measurements](https://huggingface.co/blog/inkling-2-mini-inference-hillclimb) |
| NInfer-all + DSpark | 207.0 tok/s | RTX PRO 6000 Server Edition, greedy essay, different GGUF weights. [Maintainer's benchmark](https://github.com/iamwavecut/ninfer-all/blob/master/docs/inkling2.md) |
| Inkling 2 Mini Turbo | Up to 252.5 tok/s solo and 719.4 tok/s across eight streams | Hyperflare and Helios recipe on one RTX PRO 6000, benchmark as published by the authors. [Model card](https://huggingface.co/Frosty40/Inkling-2-Mini-Turbo) |

For promotion, pin the runtime and model, use the same prompts and token budgets, run interleaved controls, and check retrieval and output equivalence. Hugging Face's deployment also checked retrieval at 126K and 250K and ran a four-request long-context soak. [Acceptance tests](https://github.com/NielsRogge/inkling-2-mini-hillclimb)
