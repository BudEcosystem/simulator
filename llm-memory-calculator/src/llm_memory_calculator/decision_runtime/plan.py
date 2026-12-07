"""Sizing one Bud-Decision-Runtime replica for a decisions workload (Bud spec 031 FRD §5.16.3, C10.1).

A call is ``Q`` questions over a state of ``S`` tokens, each question ``q`` tokens (its options included). The
runtime packs the rows of many calls into passes, so a replica is a queue in front of one throughput:

    work per call          W = the call's tokens (per family layout, ``call_work``)
    throughput             R_tok = eff x peak FLOP/s / FLOPs per token of the call's rows
    one call alone         t_1 = max(W / R_tok, t_pass_min)
    calls within target T  k = floor(0.8 x R_tok x T / W)     (Little's law on a saturated queue; 0.8 keeps it
                                                              out of its knee)

Measured on the RTX 3050: throughput is flat from 16 to 1,024 closed-loop clients and latency is all queue, so a call
with ``C`` calls in flight takes about ``C x W / R_tok``. A device on which one call already takes longer than ``T`` is
refused with the reason.

Memory follows the deployment's own rule (budcluster ``memory_plan``, ``runtime.modules.legacy.cuda_budget``): on a
GPU the replica's demand, its weights, activations and state plus the CUDA context reserve, is at most 94% of the
card, the same in dedicated and shared mode (the engine's HAMi slice is its demand). When that does not hold at the
runtime's defaults, the plan first gives Kev's state cache, when the deployment names none, down to one state, then
lowers ``[limits] max_pass_tokens``, never below the longest row; below that it refuses.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..kv.infra import DEVICE_CTX_BYTES_CUDA, GPU_UTIL_MAX_CENTI, device_model_key
from . import calibration
from .families import BRANCH, FORK, ONE_SEQUENCE, PER_OPTION, DecisionFacts
from .precision import CPU, FLOAT32, HALF16, MIXED16, PRECISIONS, WEIGHT_BYTES, choose, cpu_fast_bf16, device_kind, is_cpu

MIB = 2**20
GIB = 2**30
#: the queue's utilisation ceiling (FRD §5.16.3)
RHO_MAX = 0.8
#: the runtime's pass-size ceiling (``crates/sched`` ``Limits::max_pass_tokens``); a row longer than it raises it
MAX_PASS_TOKENS = 16_384
#: a lowered pass ceiling is a multiple of this, unless the longest row sets it
PASS_STEP = 64
#: CPU compute threads beyond this scale badly (runtime PERFORMANCE.md §4.5): more load gets more replicas
MAX_CPU_THREADS = 16
#: activation memory over the analytic figure until the benchmark measures peak memory (runtime v0.1.1)
ACTIVATION_MARGIN = 1.5
#: the CUDA context budcluster reserves beside every replica's terms (memory_plan DEVICE_CTX_BYTES); a measured
#: context larger than it replaces it
CUDA_CONTEXT_BYTES = DEVICE_CTX_BYTES_CUDA
#: the most of a card a replica's demand may take (budcluster's gpu-memory-utilization ceiling)
GPU_UTIL_MAX = GPU_UTIL_MAX_CENTI / 100.0
#: the Python process, torch, the tokenizer and its 4M-token caches on a CPU replica
DEFAULT_CPU_PROCESS_BYTES = 1536 * MIB
#: Kev's state cache when the deployment names none (basal_engine.models.kev.STATE_CACHE_MB)
DEFAULT_STATE_CACHE_MB = 2048
#: the smallest state cache the plan gives Kev when it has to shrink the default
MIN_STATE_CACHE_MB = 64
#: the runtime's own pass-time ceiling for its automatic target (``max_auto_pass_ms``)
RUNTIME_MAX_AUTO_PASS_MS = 300.0
#: options per question when a workload names none (FRD D-58)
DEFAULT_OPTIONS = 4
#: what a state cache must hold beyond one state: the golden pass's 256 tokens and three snapshots (runtime engine/README.md)
GOLDEN_RESERVE_TOKENS = 256
GOLDEN_RESERVE_SNAPSHOTS = 3
#: hardware.FIT_SHARE: float32 weights may take at most this share of the card (the rest: states and passes)
FIT_SHARE = 0.6
#: the runtime's Triton kernels need this compute capability; below it a GPU is the catalog's gpu_no_kernels
KERNELS_MIN_CC = 7.0


@dataclass
class DecisionPlan:
    precision: str
    precision_reason: str
    tokens_per_second: float
    single_call_ms: float
    call_latency_ms: float
    calls_per_replica: int
    threads: Optional[int]
    weight_bytes: int
    activation_bytes: int
    state_bytes: int
    overhead_bytes: int
    basis: str
    calibration: Optional[str]
    refused: Optional[str]
    call_tokens: int = 0
    row_tokens: int = 0
    max_pass_tokens: int = MAX_PASS_TOKENS
    target_call_latency_ms: Optional[float] = None
    limits: Dict[str, float] = field(default_factory=dict)
    #: the state cache the replica runs with, MiB (families that keep states; None otherwise)
    state_cache_mb: Optional[int] = None
    #: DM5: "measured" when the memory comes from the model's own benchmark peak on this device class, else "estimated"
    memory_basis: str = "estimated"
    #: DM5: the cost basis the throughput was computed on ("flops" or "layer_width")
    cost_basis: str = "flops"
    #: DM5: rows one call computes (a family whose rows run alone pays a floor per row)
    rows_per_call: int = 0

    @property
    def total_bytes(self) -> int:
        return int(self.weight_bytes + self.activation_bytes + self.state_bytes + self.overhead_bytes)

    @property
    def calls_per_second(self) -> float:
        if not self.call_tokens or self.tokens_per_second <= 0:
            return 0.0
        return self.tokens_per_second / self.call_tokens

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["total_bytes"] = self.total_bytes
        out["calls_per_second"] = self.calls_per_second
        return out


def call_work(facts: DecisionFacts, workload: Mapping[str, Any]) -> Tuple[int, float, int, Optional[str]]:
    """(tokens, FLOPs, longest row, refusal) of one call of ``workload`` on the family's layout."""
    q_count = max(int(workload.get("questions_per_call") or 1), 1)
    state = max(int(workload.get("state_tokens") or 0), 0)
    question = max(int(workload.get("question_tokens") or 1), 1)
    reads = max(int(getattr(facts, "readings", 1) or 1), 1)
    over = int(getattr(facts, "row_overhead", 0) or 0)
    q_over = int(getattr(facts, "question_overhead", 0) or 0)
    if facts.layout != PER_OPTION:
        # a template that writes each option with markers of its own (Saina's JSON, d3's codes) grows with the options:
        # the catalog's option_overhead is per option past the two its row_overhead was probed with
        options = max(int(workload.get("options_per_question") or DEFAULT_OPTIONS), 1)
        question += int(getattr(facts, "option_overhead", 0) or 0) * max(options - 2, 0)
    if facts.layout in (FORK, PER_OPTION):
        return _option_rows(facts, workload, q_count, state, question, reads, over)
    if facts.layout == ONE_SEQUENCE:
        row = state + q_count * (question + q_over) + over
        if row > facts.max_len:
            return 0, 0.0, row, (
                f"a {facts.family} call reads its {q_count} questions and the state as one sequence of {row:,} tokens, "
                f"over the family's {facts.max_len:,}-token limit: the runtime refuses it"
            )
        return reads * row, reads * row * facts.flops_per_token(row), row, None
    if facts.layout == BRANCH:
        # max_state bounds the workload's state; the layout's fixed tokens ride on the state row beside it
        if facts.max_state_tokens and state > facts.max_state_tokens:
            return 0, 0.0, state + over + question + q_over, (
                f"a state of {state:,} tokens is over the {facts.family} family's {facts.max_state_tokens:,}-token "
                "state limit: the runtime refuses it"
            )
        state += over                                  # the state row carries the layout's fixed tokens
        question += q_over
        row = state + question
        if facts.max_question_tokens and question > facts.max_question_tokens:
            return 0, 0.0, row, (
                f"a question of {question:,} tokens is over the {facts.family} family's "
                f"{facts.max_question_tokens:,}-token question limit: the runtime refuses it"
            )
        if row > facts.max_len:
            return 0, 0.0, row, (
                f"a state of {state:,} tokens and a question of {question:,} tokens are over the {facts.family} "
                f"family's {facts.max_len:,}-token limit"
            )
        asked = reads * q_count * question
        tokens = state + asked
        flops = facts.linear_flops_per_token() * tokens
        flops += state * facts.attention_flops_per_token(state, context=state / 2.0)
        flops += asked * facts.attention_flops_per_token(row, context=state + question / 2.0)
        return tokens, flops, row, None
    row = min(state + question + over, facts.max_len)
    tokens = reads * q_count * row
    return tokens, tokens * facts.flops_per_token(row), row, None


def option_tokens(question: int, options: int) -> float:
    """An option's own text when only the question's tokens with its options are known: the question's wording counts
    as one more piece (FRD §5.18.6 step 2)."""
    return question / float(max(options, 1) + 1)


def _option_rows(facts, workload, q_count, state, question, reads, over) -> Tuple[int, float, int, Optional[str]]:
    """``fork``: per question a kept prefix ``S + q`` then one row of ``o`` tokens per option continuing it;
    ``per_option``: per option one row of ``S + q - (O - 1) o``, nothing kept."""
    options = max(int(workload.get("options_per_question") or DEFAULT_OPTIONS), 1)
    o = option_tokens(question, options)
    if facts.layout == FORK:
        prefix = state + question + over
        if prefix + o > facts.max_len:
            return 0, 0.0, int(prefix + o), (
                f"a state of {state:,} tokens and a question of {question:,} tokens are over the {facts.family} "
                f"family's {facts.max_len:,}-token limit"
            )
        per_q = prefix + options * o
        tokens = reads * q_count * per_q
        flops = facts.linear_flops_per_token() * tokens
        flops += reads * q_count * prefix * facts.attention_flops_per_token(prefix, context=prefix / 2.0)
        flops += reads * q_count * options * o * facts.attention_flops_per_token(prefix + o, context=prefix + o / 2.0)
        return int(round(tokens)), flops, int(round(prefix + o)), None
    row = min(state + question - (options - 1) * o + over, facts.max_len)
    rows = reads * q_count * options
    tokens = rows * row
    return int(round(tokens)), tokens * facts.flops_per_token(row), int(round(row)), None


def resolve_hardware(device: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """The device's hardware entry, from what budsim passes: ``hardware`` itself, else the hardware manager's match on
    its name (the static table and any hardware added through the DB; matches are cached)."""
    given = device.get("hardware")
    if isinstance(given, Mapping) and given:
        return given
    if is_cpu(device):
        return None
    name = device_model_key(device) or str(device.get("product_name") or "")
    if not name:
        return None
    info: Dict[str, Any] = {"raw_name": name}
    mem = device.get("mem_per_GPU_in_GB") or device.get("mem_per_gpu_in_gb") or device.get("memory_gb")
    try:
        if mem:
            info["memory_mb"] = float(mem) * 1024
    except (TypeError, ValueError):
        pass
    for key in ("pci_vendor", "pci_device"):
        if device.get(key):
            info[key] = device[key]
    try:
        from ..hardware.manager import default_manager

        return default_manager().match_cluster_device(info)
    except Exception:  # noqa: BLE001 - an unmatched name is an unknown device, never a failed plan
        return None


def cpu_threads(device: Mapping[str, Any], threads: Optional[int] = None) -> int:
    """Compute threads for one CPU replica: as asked, else min(16, the physical cores of one NUMA node)."""
    if threads:
        return max(int(threads), 1)
    physical = _int(device.get("physical_cores"))
    if not physical:
        logical = _int(device.get("cores") or device.get("cpu_cores"))
        physical = logical // 2 if logical and logical > 1 else logical
    numa = _int(device.get("numa_nodes")) or 1
    per_node = (physical // max(numa, 1)) if physical else MAX_CPU_THREADS
    return max(1, min(MAX_CPU_THREADS, per_node or 1))


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def admission_limits(target_call_latency_ms: Optional[float]) -> Dict[str, float]:
    """The runtime's ``[limits]`` for a call target T (D-36): queue no call longer than T, and keep passes to T / 2
    when that is under the runtime's own 300 ms ceiling."""
    if not target_call_latency_ms:
        return {}
    t = float(target_call_latency_ms)
    limits = {"interactive_queue_ms": round(t, 3)}
    if t / 2.0 < RUNTIME_MAX_AUTO_PASS_MS:
        limits["max_auto_pass_ms"] = round(t / 2.0, 3)
    return limits


def rows_per_call(facts: DecisionFacts, workload: Mapping[str, Any]) -> int:
    """The rows one call computes on the family's layout (a fork counts its prefix and each option)."""
    q = max(int(workload.get("questions_per_call") or 1), 1)
    o = max(int(workload.get("options_per_question") or DEFAULT_OPTIONS), 1)
    reads = max(int(getattr(facts, "readings", 1) or 1), 1)
    if facts.layout == ONE_SEQUENCE:
        return reads
    if facts.layout == BRANCH:
        return 1 + reads * q
    if facts.layout == FORK:
        return reads * q * (1 + o)
    if facts.layout == PER_OPTION:
        return reads * q * o
    return reads * q


def min_pass_tokens(facts: DecisionFacts, row: int) -> int:
    """The smallest pass ceiling the runtime keeps: the longest row it may be sent (it raises its ceiling to that
    itself). That is the family's limit for a per-question or one-sequence family, and the workload's row for Kev, or
    for any model whose runtime refuses longer rows (``row_limit``: ``[limits] max_row_tokens``)."""
    if facts.layout == BRANCH or getattr(facts, "row_limit", False):
        return max(PASS_STEP, int(row))
    return max(PASS_STEP, int(row), int(facts.max_len))


def size(
    facts: DecisionFacts,
    device: Mapping[str, Any],
    *,
    workload: Mapping[str, Any],
    precision: Optional[str] = None,
    threads: Optional[int] = None,
    state_cache_mb: Optional[float] = None,
    memory_budget_bytes: Optional[float] = None,
) -> DecisionPlan:
    """Size one replica of ``facts`` on ``device`` for ``workload`` (DM3's decisions block). Never raises: a failure
    is a plan with ``refused`` set and ``calls_per_replica`` 0.

    Dedicated and shared mode size alike: the runtime takes no fraction of the card, so its HAMi slice is its demand.

    ``memory_budget_bytes`` is what the caller's memory gate leaves the replica's weights, activations and state; on
    a GPU the card bounds them too (94% of it, less the CUDA context reserve), whichever is smaller. ``state_cache_mb``
    is the state cache the deployment names; when it names none the plan sizes it, at most the runtime's default 2 GiB,
    and reports it as ``state_cache_mb``. A family that keeps states gets at least one state of its ``max_state`` (the
    runtime refuses a smaller cache at start, 0 included), whatever the deployment names.
    """
    try:
        return _size(facts, device, workload=workload, precision=precision, threads=threads,
                     state_cache_mb=state_cache_mb, memory_budget_bytes=memory_budget_bytes)
    except Exception as exc:  # noqa: BLE001 - the planner reports a refusal, it never fails a simulation
        return _refused(precision or FLOAT32, f"the decision plan could not be computed: {exc}")


def _refused(precision: str, reason: str, precision_reason: str = "") -> DecisionPlan:
    return DecisionPlan(
        precision=precision, precision_reason=precision_reason, tokens_per_second=0.0, single_call_ms=0.0,
        call_latency_ms=0.0, calls_per_replica=0, threads=None, weight_bytes=0, activation_bytes=0, state_bytes=0,
        overhead_bytes=0, basis=calibration.ESTIMATED, calibration=None, refused=reason,
    )


def _device_keys(device, hardware, cpu: bool) -> List[str]:
    """The catalog's per-device keys for this device, most specific first: the device class under each name it may
    be recorded by, then "cpu-<isa>" / "cpu_amx" / "cpu", or "gpu_no_kernels" / "cuda>=<cc>" / "cuda>=8.0" or
    "cuda<8.0" / "cuda<=8GiB" / the GPU size class / "cuda"."""
    from .precision import compute_capability, cpu_isa
    keys = list(calibration.class_aliases(calibration.device_class(device, hardware)))
    if cpu:
        isa = cpu_isa(device)
        return keys + [f"cpu-{isa}"] + (["cpu_amx"] if isa == "amx" else []) + ["cpu"]
    cc = compute_capability(device, hardware)
    if cc is not None and cc < KERNELS_MIN_CC:
        # the runtime's Triton kernels need compute capability 7.0; without them it runs the portable operators
        keys.append("gpu_no_kernels")
    if cc is not None:
        keys += [f"cuda>={cc:.1f}", "cuda>=8.0" if cc >= 8.0 else "cuda<8.0"]
    card = _device_bytes(device, hardware)
    if card and card <= 8 * GIB:
        keys.append("cuda<=8GiB")
    return keys + [_gpu_size_class(device, hardware), "cuda"]


def _catalog_precision(facts, device, hardware, cpu: bool) -> Optional[Tuple[str, str]]:
    """The precision the catalog records for the model on this device class (D-57), most specific key first:
    the device class, then "cuda>=8.0" / "cuda" or "cpu-amx" / "cpu"."""
    table = getattr(facts, "precision_by_device", None) or {}
    if not table:
        return None
    for key in _device_keys(device, hardware, cpu):
        value = table.get(key)
        if value in PRECISIONS:
            return value, f"{value}: the runtime's benchmark of this model on {key}"
    return None


def _catalog_limits(facts, device, hardware, cpu: bool) -> Dict[str, float]:
    """The model's own default [limits] on this device (C11 ``limits_by_device``): what the runtime applies where the
    configuration sets none."""
    table = getattr(facts, "limits_by_device", None) or {}
    if not table:
        return {}
    for key in _device_keys(device, hardware, cpu):
        if isinstance(table.get(key), Mapping):
            return dict(table[key])
    return {}


def _gpu_size_class(device, hardware) -> str:
    """The runtime catalog's GPU class (models.json ``precision_by_device`` / ``limits_by_device``): ``gpu_small`` for
    a card of 8 GiB or less, the runtime's own small-GPU line (``hardware.small_gpu``), ``gpu_large`` above it."""
    card = _device_bytes(device, hardware)
    return "gpu_small" if card and card <= 8 * GIB else "gpu_large"


def _own(facts, device, hardware, precision: str) -> Optional[Mapping[str, Any]]:
    """The model's own benchmark on this device class and precision (C11 ``measured``), if the catalog has it."""
    table = getattr(facts, "measured", None) or {}
    for name in calibration.class_aliases(calibration.device_class(device, hardware)):
        if f"{name}/{precision}" in table:
            return table[f"{name}/{precision}"]
    return None


def _size(facts, device, *, workload, precision, threads, state_cache_mb, memory_budget_bytes) -> DecisionPlan:
    hardware = resolve_hardware(device)
    kind = device_kind(device, hardware)
    chosen, reason = choose(device, hardware)
    if kind is not None:
        cat = _catalog_precision(facts, device, hardware, kind == CPU)
        if cat and cat[0] == FLOAT32 and kind != CPU:
            # hardware.exact_precision: float32 only where its weights take at most FIT_SHARE of the card
            card = _device_bytes(device, hardware)
            f32 = float(getattr(facts, "params_total", 0) or 0) * WEIGHT_BYTES[FLOAT32]
            if card and f32 > FIT_SHARE * card:
                cat = (chosen, f"{chosen}: float32, which the catalog lists for this model here, would need "
                               f"{f32 / GIB:.1f} GiB of weights, over {FIT_SHARE:.0%} of the {card / GIB:.0f} GiB card: "
                               f"16 bits it is ({reason})") if chosen != FLOAT32 else cat
        # the catalog's choice replaces the device's only where it differs (or where float32 fell back to 16 bits),
        # so the reason budadmin shows names a change, never the device's usual precision
        if cat and cat[0] != FLOAT32 and cat[0] != chosen:
            # "auto" picks the 16-bit mode a device can run (hardware.choose); the catalog's per-class value is that
            # class's reference device, and the one per-model choice the runtime makes is to prefer float32
            # (hardware.exact_precision). A card that cannot run the catalog's 16 bits keeps the device rule.
            cat = None
        if cat and (cat[0] != chosen or "16 bits it is" in cat[1]):
            chosen, reason = cat
    if precision:
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got '{precision}'")
        if precision != chosen:
            reason = f"{precision} as asked ({chosen} is what the runtime would choose: {reason})"
        chosen = precision
    if kind is None:
        kind_name = str(device.get("type") or device.get("device_type") or "unknown type")
        name = device_model_key(device) or "this device"
        return _refused(chosen, f"Bud-Decision-Runtime serves CUDA GPUs and CPUs: {name} ({kind_name}) cannot run it",
                        reason)
    cpu = kind == CPU
    if cpu and chosen == HALF16:
        return _refused(chosen, "Bud-Decision-Runtime builds half16 for GPUs only: on a CPU it refuses to start", reason)
    if cpu and chosen == MIXED16 and cpu_fast_bf16(device) is False:
        return _refused(chosen, "this CPU has neither AMX nor AVX-512 BF16: Bud-Decision-Runtime refuses mixed16 here, "
                                "since bfloat16 would be emulated (3.3x slower than float32)", reason)
    dtype = "cpu" if cpu else "cuda"
    n_threads = cpu_threads(device, threads) if cpu else None
    target = workload.get("target_call_latency_ms")
    target = float(target) if target not in (None, "", 0) else None

    tokens, flops, row, refusal = call_work(facts, workload)
    basis_kind = facts.basis_on(dtype) if hasattr(facts, "basis_on") else "flops"
    work = flops * (facts.work_scale(dtype) if hasattr(facts, "work_scale") else 1.0)
    entry, eff, basis = calibration.lookup(device, hardware, chosen, facts.family, facts.kind,
                                           model=getattr(facts, "model", ""),
                                           backbone=getattr(facts, "backbone_kind", ""), cost_basis=basis_kind)
    own = _own(facts, device, hardware, chosen)
    entry_basis = basis                                # what the entry is to this device, before the model's own eff
    t_pass_min = entry.t_pass_min_ms if entry is not None else 0.0
    if own:
        if own.get("eff") and (own.get("cost_basis") or "flops") == basis_kind:
            eff, basis = float(own["eff"]), calibration.CALIBRATED
        if own.get("t_pass_min_ms") is not None:
            t_pass_min = float(own["t_pass_min_ms"])
    peak = calibration.peak_flops(device, hardware, chosen, n_threads)
    model_limits = _catalog_limits(facts, device, hardware, cpu)

    memory, per_token, memory_basis = _memory(facts, cpu=cpu, precision=chosen, entry=entry, basis=entry_basis,
                                              state_cache_mb=state_cache_mb, row=row, own=own,
                                              model_limits=model_limits)
    n_rows = rows_per_call(facts, workload)
    plan = DecisionPlan(
        precision=chosen, precision_reason=reason, tokens_per_second=0.0, single_call_ms=0.0, call_latency_ms=0.0,
        calls_per_replica=0, threads=n_threads, basis=basis, calibration=entry.key if entry else None, refused=None,
        call_tokens=int(tokens), row_tokens=int(row), target_call_latency_ms=target,
        limits=admission_limits(target), memory_basis=memory_basis, cost_basis=basis_kind, rows_per_call=n_rows,
        **memory,
    )
    state_floor = _min_state_bytes(facts, workload, chosen)
    if plan.state_bytes < state_floor:
        # the runtime refuses at start a cache that cannot hold one state of max_state tokens (L40S 2026-12-05: Lev1
        # 3.7B with the 2,048 MB default); the default or a named cache below that is raised to it
        plan.state_bytes = int(state_floor)
        plan.state_cache_mb = int(state_floor // MIB)
    if getattr(facts, "row_limit", False) and facts.layout != BRANCH:
        plan.limits["max_row_tokens"] = int(row)
    if refusal:
        plan.refused = refusal
        return plan
    budget, where = _budget(plan, device, hardware, cpu=cpu, memory_budget_bytes=memory_budget_bytes)
    if budget is not None:
        state_min = _min_state_bytes(facts, workload, chosen) if state_cache_mb is None else plan.state_bytes
        fitted = _fit(plan, facts, row, budget, per_token=per_token, state_min=state_min, where=where)
        if fitted:
            plan.refused = fitted
            return plan
    if peak is None or eff <= 0 or (entry is None and not own):
        name = device.get("name") or device.get("device_name") or "this device"
        if peak is None:
            plan.refused = f"{name} is not in the hardware table, so its multiply rate is not known: it cannot be sized"
        else:
            plan.refused = (f"the {getattr(facts, 'backbone_kind', '') or facts.family} backbone has no calibration on "
                            f"{name} ({basis_kind}): it cannot be sized yet")
        return plan

    r_tok = eff * peak / (work / max(tokens, 1))
    if getattr(facts, "rows_packed", True):
        t_1 = max(tokens / r_tok * 1000.0, t_pass_min)
    else:
        # rows that run alone: each pays at least the model's one-row time, and calls do not share passes
        t_row_min = float((own or {}).get("t_row_ms") or t_pass_min)
        per_row = tokens / max(n_rows, 1)
        t_1 = n_rows * max(per_row / r_tok * 1000.0, t_row_min)
        r_tok = tokens / (t_1 / 1000.0)
    plan.tokens_per_second = round(r_tok, 1)
    plan.single_call_ms = round(t_1, 2)

    if target is None:
        plan.refused = "the decisions workload names no target_call_latency_ms: a decision replica is sized to one"
        return plan
    if t_1 > target:
        plan.refused = (
            f"one call of {int(workload.get('questions_per_call') or 1)} questions over "
            f"{int(workload.get('state_tokens') or 0):,} state tokens takes {t_1:.0f} ms on this device ({chosen}), "
            f"over the {target:.0f} ms target"
        )
        plan.call_latency_ms = plan.single_call_ms
        return plan
    k = max(int(math.floor(RHO_MAX * r_tok * (target / 1000.0) / tokens)), 1)
    plan.calls_per_replica = k
    plan.call_latency_ms = round(max(t_1, k * tokens / r_tok * 1000.0), 2)
    return plan


def _device_bytes(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]]) -> float:
    """The card's memory in bytes (GiB as the inventory reports it), else the hardware table's; 0 when unknown."""
    for value in (device.get("mem_per_GPU_in_GB"), device.get("mem_per_gpu_in_gb"), device.get("memory_gb"),
                  (hardware or {}).get("Memory_size")):
        gb = _float(value)
        if gb > 0:
            return gb * GIB
    return 0.0


def _budget(
    plan: DecisionPlan, device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]], *, cpu: bool,
    memory_budget_bytes: Optional[float],
) -> Tuple[Optional[float], str]:
    """(bytes the weights, activations and state may take, what sets it); (None, "") when nothing bounds them."""
    budgets = []
    if memory_budget_bytes is not None:
        budgets.append((float(memory_budget_bytes), "the memory budget"))
    card = 0.0 if cpu else _device_bytes(device, hardware)
    if card:
        budgets.append((
            GPU_UTIL_MAX * card - plan.overhead_bytes,
            f"the {card / GIB:.1f} GiB GPU ({GPU_UTIL_MAX:.0%} of it, less {plan.overhead_bytes / GIB:.1f} GiB of "
            "CUDA context)",
        ))
    if not budgets:
        return None, ""
    return min(budgets, key=lambda b: b[0])


def _min_state_bytes(facts: DecisionFacts, workload: Mapping[str, Any], precision: str) -> float:
    """The smallest state cache the plan gives a family that keeps states. The runtime refuses at start a cache that
    cannot hold one state of ``max_state`` tokens and the golden pass's reserve (DM5 spike: Kev 0.6B at 512 MB), so
    that is the floor where the model names a ``max_state``; one of the workload's states otherwise."""
    if not facts.keeps_state:
        return 0.0
    compute = 4.0 if precision == FLOAT32 else 2.0
    tokens = max(int(workload.get("state_tokens") or 0), 0)
    if facts.layout == FORK:                           # the kept prefix holds the question and its options too
        tokens += max(int(workload.get("question_tokens") or 0), 0)
    if facts.max_state_tokens:
        tokens = max(tokens, int(facts.max_state_tokens))
    state = (tokens + GOLDEN_RESERVE_TOKENS) * facts.kv_bytes_per_token(compute)
    # a hybrid state's snapshot, plus the runtime's three for its golden pass and segments (engine/README.md)
    state += (1 + GOLDEN_RESERVE_SNAPSHOTS) * getattr(facts, "snapshot_bytes", 0.0)
    return float(max(MIN_STATE_CACHE_MB, math.ceil(state / MIB)) * MIB)


def _fit(
    plan: DecisionPlan, facts: DecisionFacts, row: int, budget: float, *, per_token: float, state_min: float,
    where: str,
) -> Optional[str]:
    """Bring weights, activations and state within ``budget``: an unnamed state cache gives way first (down to
    ``state_min``), then the pass ceiling (down to the longest row). The refusal, or None."""
    if plan.weight_bytes + plan.activation_bytes + plan.state_bytes <= budget:
        return None
    if plan.state_bytes > state_min:
        room = budget - plan.weight_bytes - plan.activation_bytes
        plan.state_bytes = int(max(state_min, min(plan.state_bytes, room // MIB * MIB)))
        plan.state_cache_mb = int(plan.state_bytes // MIB)
        if plan.weight_bytes + plan.activation_bytes + plan.state_bytes <= budget:
            return None
    floor = min_pass_tokens(facts, row)
    room = budget - plan.weight_bytes - plan.state_bytes
    allowed = int(room // per_token) if per_token > 0 and room > 0 else 0
    if allowed < floor:
        need = plan.weight_bytes + plan.state_bytes + per_token * floor
        state = f" and a state cache of {plan.state_bytes / MIB:,.0f} MiB" if facts.keeps_state else ""
        return (
            f"one replica needs {need / GIB:.1f} GiB ({plan.precision}) for its weights and activations even with "
            f"passes of {floor:,} tokens{state}, and {where} leaves {max(budget, 0.0) / GIB:.1f} GiB for them"
        )
    ceiling = max(floor, allowed // PASS_STEP * PASS_STEP)
    plan.max_pass_tokens = min(ceiling, plan.max_pass_tokens)
    plan.activation_bytes = int(per_token * plan.max_pass_tokens)
    plan.limits = {**plan.limits, "max_pass_tokens": plan.max_pass_tokens}
    return None


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _memory(
    facts: DecisionFacts, *, cpu: bool, precision: str, entry, basis: str, state_cache_mb, row: int,
    own: Optional[Mapping[str, Any]] = None, model_limits: Optional[Mapping[str, float]] = None,
) -> Tuple[Dict[str, Any], float, str]:
    """The replica's memory terms (FRD §5.16.3, §5.18.6), the activation bytes per pass token, and the memory basis.

    Measured (the model's own benchmark peak on this device class and precision, C11 ``measured.peak_bytes``): the
    peak, with the benchmark's state cache replaced by the plan's; what is not weights, state or the context counts as
    activations. Estimated otherwise: weights, activations at the pass ceiling, the state cache and the process
    overhead. On a CPU a checkpoint stored wider than the precision is first
    loaded whole (``safetensors.load_file`` is eager): that transient is added to the overhead.
    """
    weights = facts.params_total * WEIGHT_BYTES[precision]
    if cpu and precision != FLOAT32:
        # oneDNN keeps a packed bfloat16 copy of each linear weight beside the one it was given
        weights += facts.linear_params * 2.0
    compute = 4.0 if precision == FLOAT32 else 2.0
    pass_tokens = max(MAX_PASS_TOKENS, min_pass_tokens(facts, row))
    default_pass = (model_limits or {}).get("max_pass_tokens")
    if default_pass:
        # the model's own ceiling (Kev on a small GPU: 2,048), which the runtime applies where the plan writes none
        pass_tokens = max(min(pass_tokens, int(default_pass)), min_pass_tokens(facts, row))
    state, cache_mb = 0.0, None
    if facts.keeps_state:
        cache_mb = float(state_cache_mb) if state_cache_mb is not None else float(DEFAULT_STATE_CACHE_MB)
        cache_mb = max(cache_mb, 0.0)
        state = cache_mb * MIB
    if cpu:
        overhead = DEFAULT_CPU_PROCESS_BYTES
        stored = float(getattr(facts, "stored_bytes", 2.0) or 2.0)
        if stored > WEIGHT_BYTES[precision]:
            overhead += facts.params_total * stored
    else:
        context = entry.context_bytes if entry is not None and basis == calibration.CALIBRATED else None
        overhead = max(float(context or 0.0), float(CUDA_CONTEXT_BYTES))

    peak = (own or {}).get("peak_bytes")
    if peak:
        bench_state = float((own or {}).get("state_cache_mb") or 0.0) * MIB if facts.keeps_state else 0.0
        activation = max(float(peak) - weights - overhead - bench_state, 0.0)
        bench_pass = float((own or {}).get("max_pass_tokens") or pass_tokens)
        per_token = activation / max(bench_pass, 1.0)
        # the runtime raises its ceiling to the longest row it is sent, past the benchmark's
        pass_tokens = max(int(bench_pass), min_pass_tokens(facts, row))
        activation = per_token * pass_tokens
        memory_basis = "measured"
    else:
        own_family = entry is not None and entry.family == facts.family and entry.precision == precision
        measured = entry.act_bytes_per_token if own_family and basis != calibration.ESTIMATED else None
        per_token = float(measured) if measured else facts.activation_bytes_per_token(compute) * ACTIVATION_MARGIN
        # no graph-pool term: the runtime captures the graph classes that fit what it is given and skips the rest
        # (engine/README.md "Graphs"), so a pool larger than this is memory it found free, not memory it needs
        activation = per_token * pass_tokens
        memory_basis = "estimated"
    terms = {
        "weight_bytes": int(weights), "activation_bytes": int(activation), "state_bytes": int(state),
        "overhead_bytes": int(overhead), "max_pass_tokens": int(pass_tokens),
        "state_cache_mb": int(cache_mb) if cache_mb is not None else None,
    }
    return terms, per_token, memory_basis
