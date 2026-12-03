"""What a decision-only checkpoint is made of, read from its family's files (Bud spec 031 D-45, FRD §5.16.3).

Bud-Decision-Runtime serves a handful of model *families*. Each family keeps its backbone's configuration in its own
place and adds a head of its own; the tables below are copied from the runtime's loaders
(``engine/python/basal_engine/models/*.py``) and must change with them. ``tests/test_decision_runtime.py`` compares the
family list with the runtime's ``FAMILIES`` when ``basal_engine`` is installed, and with a snapshot of it (v0.1.0)
otherwise: the snapshot is typed by hand, so a family renamed in the runtime fails only where the runtime is
installed.

The facts are counted from the configuration alone, so budsim can size a checkpoint from its small JSON files without
downloading the weights. The counts match the checkpoints' safetensors headers within 1% (TC-DO-07).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

#: How a call's questions become rows:
#: - ``per_question``: one row per question, each holding the state and that question (Laya, Julia);
#: - ``one_sequence``: every question of a call and the state in one row (GLiNER);
#: - ``branch``: the state once, each question continuing it (Kev).
PER_QUESTION, ONE_SEQUENCE, BRANCH = "per_question", "one_sequence", "branch"
#: DM5 (Bud spec 031 FRD §5.18.6) adds two layouts whose work grows with the options:
#: - ``fork``: per question a kept prefix (the state, the question and its options listed), then one row per option
#:   continuing it (Sieve's option fork, Wyat, Saif, Sifr);
#: - ``per_option``: one row per option, each holding the state, the question's wording and that option, nothing
#:   kept (Gevva's NLI rows, system-one-gemma, EmbeddingGemma 2).
FORK, PER_OPTION = "fork", "per_option"
LAYOUTS = (PER_QUESTION, ONE_SEQUENCE, BRANCH, FORK, PER_OPTION)
#: the fixed width that gives layer-width work FLOP-like units (any constant: the calibration's eff absorbs it)
LAYER_WIDTH_UNIT = 1024
#: the convolution inputs a DeltaNet state keeps per layer (kernel 4: the last 3), ``ops.reference.WINDOW``
DELTANET_WINDOW = 3


@dataclass(frozen=True)
class Family:
    name: str
    kind: str                       # "encoder" | "decoder": the calibration's fallback group
    layout: str                     # how a call becomes rows (above)
    backbone_config: str            # where the backbone's config.json lives, relative to the checkpoint
    family_config: Optional[str]    # the family's own config file, if any
    required_files: Tuple[str, ...]  # what makes a checkpoint this family's (budmodel's detection reads the same list)
    keeps_state: bool = False       # states kept between calls (needs the runtime's tenant salt, D-40)


FAMILIES: Dict[str, Family] = {
    "laya": Family(
        "laya", "encoder", PER_QUESTION, "encoder/config.json", "rl_agent_config.json",
        ("rl_agent_config.json", "encoder/config.json", "tokenizer/tokenizer.json", "model.safetensors"),
    ),
    "julia": Family(
        "julia", "encoder", PER_QUESTION, "encoder/config.json", "julia_config.json",
        ("julia_config.json", "encoder/config.json", "tokenizer/tokenizer.json", "model.safetensors"),
    ),
    "gliner": Family(
        "gliner", "encoder", ONE_SEQUENCE, "encoder_config/config.json", "config.json",
        ("config.json", "encoder_config/config.json", "tokenizer.json", "model.safetensors"),
    ),
    "kev": Family(
        "kev", "decoder", BRANCH, "config.json", "adapter_config.json",
        ("adapter_config.json", "adapter_model.safetensors", "head.pt", "tokenizer.json"),
        keeps_state=True,
    ),
}

#: Families the runtime serves that Bud does not size: ``instant`` is the runtime's built-in test model.
NOT_SIZED = ("instant",)

#: GLiNER's span, count and label heads, measured on GLiNER2.5-Decide's checkpoint as multiples of hidden² (52.5M at
#: hidden 1024). Its config names the head's kind but not its widths.
_GLINER_HEAD_PER_HIDDEN2 = 50.1
#: GLiNER refuses a request whose questions and state together pass this (basal_engine.models.gliner.MAX_LEN).
_GLINER_MAX_LEN = 4096
#: Laya's default row length (rl_agent_config.json ``max_len``) when the file names none.
_LAYA_MAX_LEN = 512
#: Kev's longest state and the room a question has beyond it (basal_engine.models.kev).
_KEV_MAX_STATE, _KEV_QUESTION_TOKENS = 65536, 8192


@dataclass(frozen=True)
class DecisionFacts:
    """One decision checkpoint, as the sizing needs it."""

    family: str
    kind: str
    layout: str
    backbone: str                 # the backbone config's model_type
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    full_layers: int              # layers attending over the whole row
    window_layers: int            # layers attending over a local window
    window: Optional[int]         # the window's width in tokens (both sides together)
    relative_buckets: int         # DeBERTa's relative-position buckets (its extra c2p / p2c scores); 0 otherwise
    max_len: int                  # the longest row the family serves, in tokens
    embedding_params: int
    layer_params: int             # every backbone layer together
    head_params: int
    lora_params: int = 0
    bidirectional: bool = True
    glu: bool = False             # the MLP's input projection is gated (two halves of 2 x intermediate)
    keeps_state: bool = False
    max_state_tokens: Optional[int] = None     # the longest state the family takes (Kev), beside max_len
    max_question_tokens: Optional[int] = None  # the longest question the family takes (Kev)
    # --- DM5 (FRD §5.18.6): facts the runtime's catalog gives (C11 ``backbone``); defaults keep DM4's families as they were
    backbone_kind: str = ""          # "qwen3_5", "modernbert", "gemma4_e", ... (calibration step 3)
    model: str = ""                  # the repository id (calibration step 1)
    readings: int = 1                # rows read twice (two orders, both ways): 2
    row_overhead: int = 0            # a layout's fixed tokens per row (template, markers)
    question_overhead: int = 0       # per question inside a one_sequence row
    option_overhead: int = 0         # template tokens per option past two, where a row lists its question's options
    linear_layers: int = 0           # Gated DeltaNet layers (Qwen3.5)
    linear_heads: int = 0
    linear_key_dim: int = 0
    linear_value_dim: int = 0
    linear_channels: int = 0         # q, k and v before the short convolution, per token
    kv_layers: Optional[int] = None  # layers that own their keys and values (None: every layer)
    weight_params: Optional[int] = None  # every weight loaded, when it is not the sum of the terms (MoE, unread heads)
    attn_width_full: Optional[int] = None    # heads x head dim of a full layer, when it differs from a window layer's
    attn_width_window: Optional[int] = None
    # --- facts the DM5 spike showed the sizing needs (FRD §5.18.6 step 9, C11)
    rows_packed: bool = True         # False: the family runs each row alone (Gevva): a per-row floor, no batching gain
    #: the runtime's code path per device type: "flops" (the multiplies set the cost) or "layer_width" (per-layer vector
    #: work does: Qwen3.5 on a CPU). Absent: "flops".
    cost_basis: Optional[Mapping[str, str]] = None
    #: per "<device class>/<precision>": the model's own benchmark (peak_bytes, state_cache_mb, tokens_per_second,
    #: t_pass_min_ms, t_row_ms, eff, cost_basis)
    measured: Optional[Mapping[str, Mapping[str, Any]]] = None
    precision_by_device: Optional[Mapping[str, str]] = None   # "cuda>=8.0", "cuda", "cpu-amx", "cpu" -> precision
    limits_by_device: Optional[Mapping[str, Mapping[str, float]]] = None   # "cuda<=8GiB", "cuda", "cpu" -> [limits]
    stored_bytes: float = 2.0        # bytes per parameter as the checkpoint stores them (a CPU loads it whole first)
    row_limit: bool = False          # the runtime takes [limits] max_row_tokens (refuses longer rows): v0.2.0 does not

    def basis_on(self, device_type: str) -> str:
        """The cost basis on ``cuda`` or ``cpu``: the catalog's, else "flops"."""
        return str((self.cost_basis or {}).get(device_type) or "flops")

    def work_scale(self, device_type: str) -> float:
        """What the plan multiplies a call's FLOPs by to get its work on the device type's cost basis. "flops": 1;
        "layer_width": layers x hidden (x a fixed 2 x 1,024, so that the work keeps FLOP-like units) over the
        multiplies' FLOPs per token, so that a token's work follows the per-layer vector work and keeps the attention's
        share of it (FRD §5.18.6 step 9; the spike: d3-mini against d3-lite on the Xeon 3.2x, layers x hidden 3.3x)."""
        if self.basis_on(device_type) != "layer_width":
            return 1.0
        linear = self.linear_flops_per_token()
        width = 2.0 * self.num_layers * self.hidden_size * LAYER_WIDTH_UNIT
        return width / linear if linear > 0 else 1.0

    @property
    def params_total(self) -> int:
        if self.weight_params is not None:
            return int(self.weight_params)
        return int(self.embedding_params + self.layer_params + self.head_params + self.lora_params)

    @property
    def snapshot_bytes(self) -> float:
        """A kept state's fixed part on a hybrid backbone: per DeltaNet layer its float32 recurrent state and last
        convolution inputs (``ops.reference.Snapshot``). 0 for attention-only backbones."""
        if not self.linear_layers:
            return 0.0
        per_layer = self.linear_heads * self.linear_key_dim * self.linear_value_dim + DELTANET_WINDOW * self.linear_channels
        return float(self.linear_layers * per_layer * 4)

    @property
    def linear_params(self) -> int:
        """Parameters every token is multiplied through (the embedding table is a gather)."""
        return int(self.layer_params + self.head_params + self.lora_params)

    def linear_flops_per_token(self) -> float:
        return 2.0 * self.linear_params

    def attention_flops_per_token(self, row: int, context: Optional[float] = None) -> float:
        """Score and value FLOPs of one token of a ``row``-token row.

        An encoder token attends over the whole row (``bidirectional``); a window layer over at most its window. A
        decoder token attends over what precedes it: ``context`` tokens (the mean, row / 2, when not given).
        DeBERTa adds its two relative-position scores (content-to-position and position-to-content), each over at
        most 2 x buckets relative distances.
        """
        width = self.num_heads * self.head_dim
        full_w = self.attn_width_full or width
        window_w = self.attn_width_window or width
        if self.bidirectional:
            ctx = float(max(int(row), 1))
        else:
            ctx = float(context) if context is not None else max(int(row), 1) / 2.0
        window = float(self.window or ctx)
        attn = 4.0 * (full_w * self.full_layers * ctx + window_w * self.window_layers * min(ctx, window))
        if self.relative_buckets:
            attn += 4.0 * width * self.num_layers * min(ctx, 2.0 * self.relative_buckets)
        # Gated DeltaNet: each token reads and updates a fixed [K, V] state per head, whatever the context
        attn += 4.0 * self.linear_layers * self.linear_heads * self.linear_key_dim * self.linear_value_dim
        return attn

    def flops_per_token(self, row: int, context: Optional[float] = None) -> float:
        return self.linear_flops_per_token() + self.attention_flops_per_token(row, context)

    def kv_bytes_per_token(self, compute_bytes: float) -> float:
        """Keys and values of one token over every layer that owns them: what a decoder keeps of a state (Kev's state
        cache). A hybrid backbone's DeltaNet layers keep none per token (their state is ``snapshot_bytes``), nor do
        Gemma 4 E's shared-KV layers."""
        layers = self.num_layers if self.kv_layers is None else self.kv_layers
        return 2.0 * layers * self.num_kv_heads * self.head_dim * compute_bytes

    def activation_bytes_per_token(self, compute_bytes: float) -> float:
        """Live activation bytes per token of a pass, from the backbones' forward (``basal_engine.backbones``).

        The residual stream is float32 between layers; inside a layer the projections are in the compute
        precision: q, k, v and the attention output, the MLP's input (two halves when gated) and its activation.
        DeBERTa also keeps its two relative-position score tensors, ``heads x 2 x buckets`` float32 each. Attention
        itself is fused (never a row x row matrix).
        """
        h, i = self.hidden_size, self.intermediate_size
        mlp = (2 * i + i) if self.glu else (i + i)
        per = 4.0 * 2 * h + compute_bytes * (3 * h + h + mlp)
        if self.relative_buckets:
            per += 2 * 4.0 * self.num_heads * 2 * self.relative_buckets
        if self.linear_layers:
            # the chunked delta rule's float32 workspace per token: q, k, v, and its w and u blocks, per head
            per += 4.0 * self.linear_heads * (3 * self.linear_key_dim + 2 * self.linear_value_dim)
        return per


class FamilyError(ValueError):
    """The checkpoint is not one the family's loader would open."""


def _read(root: str, name: str) -> Dict[str, Any]:
    path = os.path.join(root, name)
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError as exc:
        raise FamilyError(f"{name} is missing: the checkpoint is not a complete {os.path.basename(root)} checkpoint") from exc
    except (OSError, ValueError) as exc:
        raise FamilyError(f"{name} cannot be read: {exc}") from exc
    if not isinstance(data, dict):
        raise FamilyError(f"{name} is not a JSON object")
    return data


def facts(checkpoint_dir: str, family: str, *, base_dir: Optional[str] = None) -> DecisionFacts:
    """Read a checkpoint's facts from its files. Kev also needs ``base_dir``, its base model's directory."""
    fam = _family(family)
    family_config = _read(checkpoint_dir, fam.family_config) if fam.family_config else {}
    if fam.layout == BRANCH:
        if not base_dir:
            raise FamilyError("a Kev checkpoint is sized with its base model's config.json (base_dir)")
        backbone = _read(base_dir, fam.backbone_config)
    else:
        backbone = _read(checkpoint_dir, fam.backbone_config)
    return facts_from_configs(family, backbone, family_config)


def facts_from_configs(
    family: str, backbone: Mapping[str, Any], family_config: Optional[Mapping[str, Any]] = None
) -> DecisionFacts:
    """The facts from configs already read: ``backbone`` is the backbone's config.json, ``family_config`` the
    family's own file (``rl_agent_config.json``, ``julia_config.json``, GLiNER's ``config.json``, Kev's
    ``adapter_config.json``)."""
    fam = _family(family)
    cfg = dict(backbone or {})
    own = dict(family_config or {})
    model_type = str(cfg.get("model_type") or "").lower()
    try:
        h = int(cfg["hidden_size"])
        i = int(cfg["intermediate_size"])
        layers = int(cfg["num_hidden_layers"])
        heads = int(cfg["num_attention_heads"])
        vocab = int(cfg["vocab_size"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FamilyError(f"the {fam.name} backbone config lacks {exc}") from exc
    if min(h, i, layers, heads, vocab) <= 0:
        raise FamilyError(f"the {fam.name} backbone config has a non-positive size")
    head_dim = int(cfg.get("head_dim") or h // heads)

    if model_type == "modernbert":
        every = max(int(cfg.get("global_attn_every_n_layers") or 1), 1)
        full = sum(1 for n in range(layers) if n % every == 0)
        window = int(cfg.get("local_attention") or 0) or None
        layer = 4 * h * h + 3 * h * i
        kw = dict(full_layers=full, window_layers=layers - full, window=window, relative_buckets=0, glu=True,
                  num_kv_heads=heads, bidirectional=True)
        layer_params = layers * (layer + 2 * h)
        embedding = vocab * h + h
    elif model_type in ("deberta-v2", "deberta"):
        buckets = int(cfg.get("position_buckets") or 0) or int(cfg.get("max_relative_positions") or 0)
        buckets = buckets if buckets > 0 else int(cfg.get("max_position_embeddings") or 512)
        layer = 4 * h * h + 4 * h + 2 * h * i + i + h
        kw = dict(full_layers=layers, window_layers=0, window=None, relative_buckets=buckets, glu=False,
                  num_kv_heads=heads, bidirectional=True)
        layer_params = layers * (layer + 4 * h) + 2 * buckets * h + 2 * h
        embedding = vocab * h + 2 * h
    elif model_type in ("qwen2", "qwen3", "llama", "mistral"):
        kv_heads = int(cfg.get("num_key_value_heads") or heads)
        kv = kv_heads * head_dim
        layer = 2 * h * heads * head_dim + 2 * h * kv + 3 * h * i
        bias = (heads * head_dim + 2 * kv) if model_type == "qwen2" else 0
        kw = dict(full_layers=layers, window_layers=0, window=None, relative_buckets=0, glu=True,
                  num_kv_heads=kv_heads, bidirectional=False)
        layer_params = layers * (layer + bias + 2 * h)
        # transformers' Llama, Qwen2, Qwen3 and Mistral configs all default to a separate lm_head
        tied = bool(cfg.get("tie_word_embeddings", False))
        embedding = vocab * h * (1 if tied else 2) + h
    else:
        raise FamilyError(f"the {fam.name} family's backbone '{model_type or 'unknown'}' is not one the runtime serves")

    head, lora, max_len = 0, 0, 0
    limits: Dict[str, int] = {}
    if fam.name in ("laya", "julia"):
        head_layers = int(own.get("head_layers") or 2)
        head = head_layers * 12 * h * h + h * h + 256 * h      # the marker head's layers, scorer and act head
        if fam.name == "laya":
            max_len = int(own.get("max_len") or _LAYA_MAX_LEN)
        else:
            max_len = int(cfg.get("max_position_embeddings") or 8192)
    elif fam.name == "gliner":
        head = int(_GLINER_HEAD_PER_HIDDEN2 * h * h)
        max_len = _GLINER_MAX_LEN
    elif fam.name == "kev":
        r = int(own.get("r") or 0)
        targets = own.get("target_modules") or []
        per_layer = 0
        kv_width = int(kw["num_kv_heads"]) * head_dim
        for name in targets if isinstance(targets, (list, tuple)) else []:
            out = {"q_proj": heads * head_dim, "k_proj": kv_width, "v_proj": kv_width, "o_proj": h,
                   "gate_proj": i, "up_proj": i, "down_proj": h}.get(str(name))
            inp = {"o_proj": heads * head_dim, "down_proj": i}.get(str(name), h)
            if out:
                per_layer += r * (inp + out)
        lora = layers * per_layer
        head = 2 * (h * h + h)                                # the pointer head's q and k projections
        max_len = _KEV_MAX_STATE + _KEV_QUESTION_TOKENS
        limits = {"max_state_tokens": _KEV_MAX_STATE, "max_question_tokens": _KEV_QUESTION_TOKENS}

    return DecisionFacts(
        family=fam.name, kind=fam.kind, layout=fam.layout, backbone=model_type,
        hidden_size=h, intermediate_size=i, num_layers=layers, num_heads=heads, head_dim=head_dim,
        vocab_size=vocab, max_len=max_len, embedding_params=int(embedding), layer_params=int(layer_params),
        head_params=int(head), lora_params=int(lora), keeps_state=fam.keeps_state, **limits, **kw,
    )


def _family(name: str) -> Family:
    fam = FAMILIES.get(str(name or "").lower())
    if fam is None:
        raise FamilyError(f"unknown decision family '{name}': sized families are {', '.join(sorted(FAMILIES))}")
    return fam


def detect(files: Any) -> Optional[str]:
    """The family whose required files are all among ``files`` (relative paths), or None. Families are tried most
    specific first, so a GLiNER checkpoint (whose root config.json any model has) is matched by its other files."""
    present = {str(f).strip("/").replace("\\", "/") for f in files or ()}
    for name in ("laya", "julia", "kev", "gliner"):
        if all(req in present for req in FAMILIES[name].required_files):
            return name
    return None


def facts_from_catalog(entry: Mapping[str, Any], engine: Optional[Mapping[str, Any]] = None) -> DecisionFacts:
    """A model's facts from its catalog entry (Bud spec 031 C11): the runtime counts them from the model it builds, so
    Bud needs no parser per backbone. ``entry`` carries ``repo``, ``family``, ``backbone`` (kind, parameter counts,
    layers by kind, the DeltaNet and attention shapes, ``bidirectional``), ``layout`` (kind, ``readings``,
    ``row_overhead``, ``question_overhead``), ``keeps_state`` and the row and state limits. ``engine`` is the
    catalog's top-level ``engine`` block (its ``features``), when the caller has it."""
    bb = dict(entry.get("backbone") or {})
    lay = dict(entry.get("layout") or {})
    layers = dict(bb.get("layers") or {})
    # the runtime's models.json names the DeltaNet block "deltanet" (C11 first wrote "linear"); either is read
    lin = dict(bb.get("linear") or bb.get("deltanet") or {})
    attn = dict(bb.get("attn") or {})
    layout = str(lay.get("kind") or PER_QUESTION)
    if layout not in LAYOUTS:
        raise FamilyError(f"layout '{layout}' is not one the sizing knows ({', '.join(LAYOUTS)})")
    try:
        total = int(bb["params_total"])
        embedding = int(bb.get("params_embedding") or 0)
        active = int(bb.get("params_active") or (total - embedding))
        hidden = int(bb["hidden"])
        intermediate = int(bb.get("intermediate") or 4 * hidden)
        heads = int(attn.get("heads") or 0)
        head_dim = int(attn.get("head_dim") or (hidden // heads if heads else 0))
    except (KeyError, TypeError, ValueError) as exc:
        raise FamilyError(f"the catalog entry of {entry.get('repo')} lacks {exc}") from exc
    full = int(layers.get("full") or 0)
    sliding = int(layers.get("sliding") or 0)
    linear = int(layers.get("linear") or 0)
    conv = int(layers.get("conv") or 0)
    bidir = bool(bb.get("bidirectional", False))
    max_row = int(entry.get("max_row_tokens") or 0) or 32768
    return DecisionFacts(
        family=str(entry.get("family") or ""), kind="encoder" if bidir else "decoder", layout=layout,
        backbone=str(bb.get("model_type") or bb.get("kind") or ""), hidden_size=hidden,
        intermediate_size=intermediate, num_layers=full + sliding + linear + conv, num_heads=heads,
        num_kv_heads=int(attn.get("kv_heads") or heads), head_dim=head_dim, vocab_size=int(bb.get("vocab") or 0),
        full_layers=full, window_layers=sliding, window=int(layers.get("window") or 0) or None, relative_buckets=0,
        max_len=max_row, embedding_params=embedding, layer_params=active, head_params=0, lora_params=0,
        bidirectional=bidir, glu=True, keeps_state=bool(entry.get("keeps_state", False)),
        max_state_tokens=int(entry["max_state_tokens"]) if entry.get("max_state_tokens") else None,
        backbone_kind=str(bb.get("kind") or ""), model=str(entry.get("repo") or ""),
        readings=max(int(lay.get("readings") or 1), 1), row_overhead=max(int(lay.get("row_overhead") or 0), 0),
        question_overhead=max(int(lay.get("question_overhead") or 0), 0),
        option_overhead=max(int(lay.get("option_overhead") or 0), 0), linear_layers=linear,
        linear_heads=int(lin.get("heads") or 0), linear_key_dim=int(lin.get("key_dim") or 0),
        linear_value_dim=int(lin.get("value_dim") or 0), linear_channels=int(lin.get("channels") or 0),
        kv_layers=int(attn["kv_layers"]) if attn.get("kv_layers") is not None else full + sliding,
        weight_params=total, attn_width_full=int(attn["width_full"]) if attn.get("width_full") else None,
        attn_width_window=int(attn["width_window"]) if attn.get("width_window") else None,
        rows_packed=bool(lay.get("rows_packed", True)),
        cost_basis=dict(entry["cost_basis"]) if isinstance(entry.get("cost_basis"), Mapping) else None,
        measured={str(k): dict(v) for k, v in entry["measured"].items()} if isinstance(entry.get("measured"), Mapping) else None,
        precision_by_device=dict(entry["precision_by_device"]) if isinstance(entry.get("precision_by_device"), Mapping) else None,
        limits_by_device={str(k): dict(v) for k, v in entry["limits_by_device"].items()}
        if isinstance(entry.get("limits_by_device"), Mapping) else None,
        stored_bytes=float(bb.get("stored_bytes") or 2.0),
        # max_row_tokens support is a property of the runtime release: models.json lists it in engine.features
        row_limit=bool(entry.get("row_limit", False)) or "max_row_tokens" in ((engine or {}).get("features") or ()),
    )
