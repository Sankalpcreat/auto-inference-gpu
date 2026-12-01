"""vLLM adapter for the same pre-tokenized, greedy batch-one referee."""

import math


def load(model, draft_tokens):
    from vllm import LLM

    options = dict(
        model=model,
        max_model_len=8192,
        max_num_seqs=8,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0},
    )
    if draft_tokens:
        options["speculative_config"] = dict(method="dspark", num_speculative_tokens=draft_tokens)
    return LLM(**options)


def request(engine, ids, tokens, **extra):
    from vllm import SamplingParams

    prompt = {"prompt_token_ids": ids}
    sampling = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=tokens, detokenize=False, **extra)
    return engine.generate([prompt], sampling, use_tqdm=False)[0]


def generate(engine, ids, tokens):
    return list(request(engine, ids, tokens).outputs[0].token_ids)


def nll(engine, ids):
    logprobs = request(engine, ids, 1, prompt_logprobs=1).prompt_logprobs
    if len(logprobs) != len(ids):
        raise ValueError("vLLM did not return a log probability for each input position")
    return -math.fsum(logprobs[i][token].logprob for i, token in enumerate(ids) if i) / (len(ids) - 1)
