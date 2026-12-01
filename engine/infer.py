"""THE AGENT'S FILE (plus anything else under engine/ it creates).

Contract with prepare_gpu.py (do not change the signatures):
    load() -> state                                   called once
    generate(state, prompt_ids: list[int], max_tokens: int) -> list[int]
        greedy; must return exactly max_tokens ids (ignore EOS); deterministic across repeats
    nll(state, ids: list[int]) -> float               mean next-token NLL (teacher forcing) over ids, for the quality gate
Decode = graphed speculative step (engine/spec.py): DSpark draft K tokens + T=K+1 verify + on-device accept/commit.
"""
import os

import torch
import torch.nn.functional as F

from engine.model_v1 import InklingV1
from engine.dspark import DSpark
from engine.spec import Spec

K = 3


def load():
    m = InklingV1(
        tiled_prefill=os.environ.get("INKLING_TILED_PREFILL") == "1",
        tiled_decode=os.environ.get("INKLING_TILED_DECODE") == "1",
        split_suffix=os.environ.get("INKLING_SPLIT_SUFFIX") == "1",
        fused_prefill_reduce=os.environ.get("INKLING_FUSED_PREFILL_REDUCE") == "1",
        packed_prefill=os.environ.get("INKLING_PACKED_PREFILL") == "1",
        fused_prefill_conv=os.environ.get("INKLING_FUSED_PREFILL_CONV") == "1",
    )
    d = DSpark(
        m,
        grouped_kv=os.environ.get("INKLING_GQA_DRAFT") == "1",
        compact_features=os.environ.get("INKLING_COMPACT_DRAFT_FEATS") == "1",
    )
    return {"m": m, "s": Spec(m, d)}


@torch.inference_mode()
def generate(state, prompt_ids, max_tokens):
    ids = torch.tensor(prompt_ids, device="cuda")
    return [int(t) for t in state["s"].generate(ids, max_tokens, K)]


def generate_turn(state, prompt_ids, max_tokens, *, on_tokens=None):
    """Generate one turn on an engine owned exclusively by a conversation."""
    return state["s"].generate_turn(prompt_ids, max_tokens, K, on_tokens)


def reset_session(state):
    """Invalidate the cached conversation before assigning the engine to another caller."""
    state["s"].cached_prefix = ()


@torch.inference_mode()
def nll(state, ids):
    reset_session(state)
    m = state["m"]
    t = torch.tensor(ids, device="cuda")
    logits, _ = m.forward(t)
    return F.cross_entropy(logits[:-1].float(), t[1:]).item()
