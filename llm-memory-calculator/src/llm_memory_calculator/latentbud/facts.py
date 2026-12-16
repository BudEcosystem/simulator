"""What a checkpoint's ``config.json`` says about its cost on LatentBud (Bud FRD-027 §21.15.2 step 1).

LatentBud serves encoders (BERT, XLM-R, RoBERTa, ModernBERT, ...) and bidirectional decoders turned embedders
(Gemma3-based harrier) for three tasks: ``embed``, ``rerank`` (a sequence classifier with one label, or a chosen
label) and ``classify``. A request is prefill only: there is no decode and no KV cache. The cost of one forward pass of
``n`` inputs padded to ``L`` tokens is

    matmul FLOPs     n x L x 2 x linear MACs per token
    attention FLOPs  n x L x 4 x q_dim x min(window, L) x local layers     (sliding-window layers)
                   + n x L^2 x 4 x q_dim x global layers                    (full-attention layers)

which ``plan`` turns into time with a measured efficiency per device and family.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional

EMBED, RERANK, CLASSIFY = "embed", "rerank", "classify"
TASKS = (EMBED, RERANK, CLASSIFY)

#: calibration families: models whose memory and pass time follow the same measured constants (E0, 2026-12-15)
BERT, MODERNBERT, GEMMA3, DECODER = "bert", "modernbert", "gemma3", "decoder"

#: ``model_type`` -> calibration family. A type not listed here is not sized (the plan says so).
FAMILY_OF_TYPE = {
    "bert": BERT, "roberta": BERT, "xlm-roberta": BERT, "camembert": BERT, "distilbert": BERT, "mpnet": BERT,
    "electra": BERT, "deberta": BERT, "deberta-v2": BERT, "nomic_bert": BERT, "new": BERT, "t5": BERT,
    "modernbert": MODERNBERT,
    "gemma3_text": GEMMA3, "gemma3": GEMMA3, "gemma2": GEMMA3, "gemma": GEMMA3,
    "qwen2": DECODER, "qwen3": DECODER, "llama": DECODER, "mistral": DECODER,
}
#: families whose MLP is gated (three matrices of hidden x intermediate rather than two)
_GLU_TYPES = {"modernbert", "gemma3_text", "gemma3", "gemma2", "gemma", "qwen2", "qwen3", "llama", "mistral"}
#: types whose position embedding is a learned table of max_position x hidden
_ABSOLUTE_POSITION_TYPES = {"bert", "roberta", "xlm-roberta", "camembert", "distilbert", "mpnet", "electra",
                            "nomic_bert", "new", "deberta", "deberta-v2"}
_STORED_BYTES = {"float32": 4.0, "float16": 2.0, "bfloat16": 2.0, "float64": 8.0}


class FactsError(ValueError):
    """The checkpoint cannot be sized; the message says why."""


@dataclass(frozen=True)
class EmbeddingFacts:
    model: str
    model_type: str
    family: str
    task: str
    hidden: int
    layers: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    max_tokens: int
    glu: bool
    #: full-attention layers (all of them unless the model alternates with sliding-window layers)
    global_layers: int
    #: the sliding window of the other layers, tokens (0: none)
    window: int
    params: int
    #: bytes per parameter of the checkpoint as stored (what a CPU load or a ``.bin`` read holds in host memory)
    stored_bytes: float
    labels: int = 0

    @property
    def q_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def local_layers(self) -> int:
        return self.layers - self.global_layers

    @property
    def linear_macs_per_token(self) -> float:
        """Multiply-accumulates per token in the projections and the MLP (the head is negligible)."""
        h, i = self.hidden, self.intermediate
        attn = h * self.q_dim + 2 * h * self.kv_dim + self.q_dim * h
        mlp = (3 if self.glu else 2) * h * i
        return float(self.layers * (attn + mlp))

    def matmul_flops(self, n: int, length: int) -> float:
        return 2.0 * n * length * self.linear_macs_per_token

    def attention_flops(self, n: int, length: int) -> float:
        local = 4.0 * self.q_dim * min(self.window or length, length) * self.local_layers * n * length
        full = 4.0 * self.q_dim * self.global_layers * n * float(length) ** 2
        return local + full

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _labels(config: Mapping[str, Any]) -> int:
    id2label = config.get("id2label")
    if isinstance(id2label, Mapping) and id2label:
        return len(id2label)
    try:
        return int(config.get("num_labels") or 0)
    except (TypeError, ValueError):
        return 0


def task_of(config: Mapping[str, Any]) -> str:
    """``rerank`` for a sequence classifier with one label, ``classify`` for one with more, else ``embed``."""
    archs = [str(a) for a in config.get("architectures") or []]
    if any(a.endswith("ForSequenceClassification") for a in archs):
        return RERANK if _labels(config) <= 1 else CLASSIFY
    return EMBED


def from_config(
    config: Mapping[str, Any], *, model: str = "", task: Optional[str] = None, params: Optional[int] = None,
) -> EmbeddingFacts:
    """Facts from a ``config.json`` dict. ``task`` overrides the head's (a classifier served as a reranker with a
    chosen label); ``params`` overrides the estimate when the registry knows the exact count."""
    cfg = dict(config.get("text_config") or {}, **{k: v for k, v in config.items() if k != "text_config"}) \
        if config.get("model_type") == "gemma3" else dict(config)
    model_type = str(cfg.get("model_type") or "").lower()
    family = FAMILY_OF_TYPE.get(model_type)
    if family is None:
        raise FactsError(f"model type {model_type or '(none)'} is not one LatentBud sizing knows")

    def num(*keys: str, default: Optional[int] = None) -> int:
        for k in keys:
            v = cfg.get(k)
            if isinstance(v, (int, float)) and v > 0:
                return int(v)
        if default is None:
            raise FactsError(f"config.json has no {keys[0]}")
        return default

    hidden = num("hidden_size", "d_model", "dim")
    layers = num("num_hidden_layers", "num_layers", "n_layers")
    heads = num("num_attention_heads", "num_heads", "n_heads")
    intermediate = num("intermediate_size", "d_ff", "hidden_dim", default=4 * hidden)
    kv_heads = num("num_key_value_heads", default=heads)
    head_dim = num("head_dim", default=hidden // heads)
    vocab = num("vocab_size")
    max_tokens = num("max_position_embeddings", "n_positions", default=512)
    if model_type in ("roberta", "xlm-roberta", "camembert"):
        max_tokens -= 2                     # position ids start after the padding index
    max_tokens = min(max_tokens, num("max_seq_length", default=max_tokens))

    global_layers, window = layers, 0
    if model_type == "modernbert":
        every = num("global_attn_every_n_layers", default=1)
        global_layers = (layers + every - 1) // every
        window = num("local_attention", default=0)
    else:
        types = cfg.get("layer_types")
        if isinstance(types, list) and types:
            global_layers = sum(1 for t in types if "sliding" not in str(t))
            window = num("sliding_window", default=0) if global_layers < layers else 0

    glu = model_type in _GLU_TYPES
    if params is None:
        q, kv = heads * head_dim, kv_heads * head_dim
        per_layer = hidden * q + 2 * hidden * kv + q * hidden + (3 if glu else 2) * hidden * intermediate
        per_layer += 4 * hidden                                   # norms and biases, roughly
        emb = vocab * hidden
        if model_type in _ABSOLUTE_POSITION_TYPES or cfg.get("position_embedding_type") == "absolute":
            emb += (max_tokens + 2) * hidden
        params = int(emb + layers * per_layer)
    dtype = str(cfg.get("torch_dtype") or cfg.get("dtype") or "float32").replace("torch.", "")
    chosen = task or task_of(cfg)
    if chosen not in TASKS:
        raise FactsError(f"task {chosen} is not one of {', '.join(TASKS)}")
    return EmbeddingFacts(
        model=model, model_type=model_type, family=family, task=chosen, hidden=hidden, layers=layers,
        intermediate=intermediate, heads=heads, kv_heads=kv_heads, head_dim=head_dim, vocab=vocab,
        max_tokens=max_tokens, glu=glu, global_layers=global_layers, window=window, params=int(params),
        stored_bytes=_STORED_BYTES.get(dtype, 4.0), labels=_labels(cfg),
    )


def from_dir(model_dir: str, *, task: Optional[str] = None, params: Optional[int] = None) -> EmbeddingFacts:
    """Facts from a downloaded checkpoint's ``config.json`` (and ``sentence_bert_config.json``'s length limit)."""
    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            cfg = json.load(f)
    except (OSError, ValueError) as exc:
        raise FactsError(f"config.json is not readable: {exc}") from exc
    try:
        with open(os.path.join(model_dir, "sentence_bert_config.json")) as f:
            seq = json.load(f).get("max_seq_length")
        if isinstance(seq, int) and seq > 0:
            cfg = {**cfg, "max_seq_length": seq}
    except (OSError, ValueError):
        pass
    return from_config(cfg, model=os.path.basename(model_dir.rstrip("/")), task=task, params=params)
