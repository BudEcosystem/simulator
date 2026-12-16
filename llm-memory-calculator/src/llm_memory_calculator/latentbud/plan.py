"""Sizing one LatentBud replica for an embedding, rerank or classify workload (Bud FRD-027 §21.15).

LatentBud (bounded mode, LatentBud PR #7) admits requests by tokens and forms batches of at most ``batch_size`` inputs
whose padded size ``n x longest`` stays within ``max_batch_tokens``; it warms that largest shape before ready, so the
plan's limits are the replica's memory:

    device  weights + k x hidden x max_batch_tokens (+ s x max_batch_tokens x max_input_tokens) + CUDA context
    host    process + (admission threads + 2) tokenizer copies + the checkpoint as stored (+ on a CPU, the device terms)
            + requests in flight

(``k``, ``s`` measured per family and attention path, E0). One pass of ``n`` inputs padded to ``L`` takes

    t(n, L) = max(floor, matmul(n, L) / (eff(h) x peak) + attention(n, L) / (attn_eff x peak))      GPU
    t(n, L) = floor + matmul(n, L) / (eff(h) x peak) + attention(n, L) / (attn_eff x peak)           CPU

with ``eff(h) = eff x (hidden / 768)^alpha`` and ``floor = floor_a + floor_b x layers``.

Load is ``concurrency`` clients each keeping one request of ``inputs_per_request`` inputs in flight (closed loop, the
way a client pool or a batch job calls an embedding endpoint). Two things serve a request in turn (FRD §21.15.8):

- the model: passes of up to ``n_cap = min(batch_size, max_batch_tokens // L)`` inputs. The engine stages a partial
  batch only when the model is idle, so with two or more clients the requests in flight split into ``g = max(2,
  passes(C x n))`` groups that take turns: one runs while the next gathers;
- the request path: one serial thread (Python's GIL) that parses, admits and answers every request, ``h(n)`` each, and
  also dispatches every pass (its floor, ``t_floor``, is that dispatch).

    R(C) = g x t_floor + blend_k( g x (t - t_floor) + h(n) + net,  C x h(n) )     t = t(ceil(C x n / g), L)
    R(1) = t(n, L) + h(n) + net

The pass's dispatch (``g x t_floor``) holds the serial thread in both chains, so it is counted once. The rest of
the model chain (the passes' device time, the request's own handling, the fixed time) and the other requests'
handling overlap only partly: ``blend_k(a, b) = (a^k + b^k)^(1/k)`` lies between ``max(a, b)`` (k large, perfect
overlap) and ``a + b`` (k = 1). ``k`` is fitted on calibration cells where both chains are of a size.

``h(n) = h0 + n x (h_input + L x h_token + out x h_out)``, ``out`` the floats a result returns, and ``net`` the fixed
time outside both are measured per device class by the request-path calibration (``calibration.json``,
``request_path``). The replica serves ``C / R(C)`` requests per second; the p95 is ``R x P95_FACTOR``. A latency
target sets the most clients one replica holds; a deployment of more clients takes more replicas.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional

from ..decision_runtime.calibration import architecture as _architecture
from ..decision_runtime.calibration import device_class as _device_class
from ..decision_runtime.calibration import peak_flops
from ..decision_runtime.plan import resolve_hardware
from ..decision_runtime.precision import FLOAT32, HALF16, compute_capability, device_kind
from ..kv.infra import DEVICE_CTX_BYTES_CUDA, GPU_UTIL_MAX_CENTI
from . import calibration
from .facts import GEMMA3, MODERNBERT, EmbeddingFacts

#: model types E0 measured (bge/MiniLM/e5 are ``bert``); other types of a family are planned as estimates
MEASURED_TYPES = frozenset({"bert", "xlm-roberta", "roberta", "modernbert", "gemma3_text"})

GIB = 2**30
#: activation over the measured coefficient (E0 fit error is below 1% for every GPU family; CPU RSS is noisier)
ACTIVATION_MARGIN = {"cuda": 1.05, "cpu": 1.10}
GPU_UTIL_MAX = GPU_UTIL_MAX_CENTI / 100.0
#: device memory beyond weights and activations at the smallest shape (cuBLAS workspace, buffers): E0 measured
#: 8-22 MB over the weights for every model (24 MiB covers the largest)
WORKSPACE_BYTES = 24 * 2**20
#: a pass ceiling starts where the pass leaves its floor by this factor, so batching has reached the plateau
PLATEAU_FACTOR = 4.0
MIN_BATCH_TOKENS = 512
MAX_BATCH_TOKENS = 131_072
#: LatentBud caps a request's inputs at 512 (ITEMS_LIMIT); batch_size above it buys nothing
MAX_BATCH_SIZE = 512
#: the queue drains within this share of the client timeout (FRD §21.14.2 rule 1: queue_tokens <= drain x timeout)
QUEUE_DRAIN_SHARE = 0.8
#: host bytes a queued token holds (its text and its ids as Python ints); the queue stays within the under-load
#: headroom of the host plan
QUEUE_BYTES_PER_TOKEN = 40
DEFAULT_CLIENT_TIMEOUT_S = 30.0
#: response encodings an embedding client may ask for (OpenAI's default is float)
ENCODINGS = ("float", "base64")
#: padding inside a length-grouped batch when inputs vary in length (mean < max)
VARIED_PAD_FACTOR = 1.15
P95_FACTOR = 1.15
#: the most clients the capacity search tries per replica
MAX_CLIENTS = 65_536


@dataclass
class LatentBudPlan:
    task: str
    family: str
    precision: str
    attention: str
    device_class: str
    #: engine settings budcluster renders (FRD §21.14.1)
    limits: Dict[str, int]
    envs: Dict[str, str]
    weight_bytes: int = 0
    activation_bytes: int = 0
    context_bytes: int = 0
    host_bytes: int = 0
    #: the device's figures: one pass at the plan's ceiling, the drain at the workload's length
    pass_ms_at_ceiling: float = 0.0
    tokens_per_second: float = 0.0
    single_request_ms: float = 0.0
    #: one request's serial work on the request path (parse, admit, answer), ms
    request_path_ms: float = 0.0
    #: at the workload's concurrency (per replica)
    latency_ms: float = 0.0
    p95_ms: float = 0.0
    requests_per_second: float = 0.0
    #: the most clients one replica holds within the target (0 when the workload names none)
    clients_per_replica: int = 0
    memory_basis: str = calibration.CALIBRATED
    time_basis: str = calibration.CALIBRATED
    calibration_key: Optional[str] = None
    refused: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    @property
    def device_bytes(self) -> int:
        return int(self.weight_bytes + self.activation_bytes + self.context_bytes)

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["device_bytes"] = self.device_bytes
        return out


def admission_threads(cpus: Optional[int]) -> int:
    """LatentBud's admission tokenizer threads: max(2, min(8, cpus / 2))."""
    return max(2, min(8, int(cpus or 4) // 2))


def tokenizer_copy_bytes(facts: EmbeddingFacts) -> float:
    h = calibration.host()
    per = h["tokenizer_bytes_per_entry"]
    if facts.family == GEMMA3:
        return facts.vocab * per["gemma3"]
    return facts.vocab * (per["large_vocab"] if facts.vocab >= h["large_vocab_from"] else per["small_vocab"])


def attention_path(facts: EmbeddingFacts, device_type: str, cc: Optional[float]) -> str:
    """What LatentBud runs (E0): flash_attention_2 for ModernBERT on CUDA with compute capability 8.0 or newer, sdpa
    everywhere else."""
    if device_type == "cuda" and facts.family == MODERNBERT and (cc or 0.0) >= 8.0:
        return "flash_attention_2"
    return "sdpa"


class _Timer:
    def __init__(self, facts: EmbeddingFacts, entry: calibration.TimeEntry, peak: float, cpu: bool):
        self.f, self.e, self.peak, self.cpu = facts, entry, peak, cpu
        self.eff = entry.eff * (facts.hidden / 768.0) ** entry.alpha
        self.floor_s = entry.floor_ms(facts.layers) / 1e3

    def compute_s(self, n: int, length: int) -> float:
        return (self.f.matmul_flops(n, length) / (self.eff * self.peak)
                + self.f.attention_flops(n, length) / (self.e.attn_eff * self.peak))

    def pass_s(self, n: int, length: int) -> float:
        if n <= 0:
            return 0.0
        c = self.compute_s(n, length)
        return self.floor_s + c if self.cpu else max(self.floor_s, c)


def request_path_ms(path: Mapping[str, Any], n: int, mean_tokens: float, out_per_input: int, encoding: str) -> float:
    """One request's serial work on the request path, ms: ``h0 + n x (h_input + L x h_token + out x h_out)``."""
    per_out = path["h_b64_float_us"] if encoding == "base64" else path["h_float_us"]
    return path["h0_ms"] + n * (path["h_input_us"] + mean_tokens * path["h_token_us"] + out_per_input * per_out) / 1e3


def closed_loop_ms(c: int, n: int, length: int, n_cap: int, pass_s: Callable[[int, int], float], floor_s: float,
                   host_ms: float, net_ms: float, overlap_k: float) -> float:
    """Mean latency of ``c`` closed-loop clients of ``n`` inputs each (module docstring): the passes' dispatch, then
    the model chain and the other requests' handling, blended by how far they overlap."""
    if c <= 1:
        return pass_s(n, length) * 1e3 + host_ms + net_ms
    inflight = c * n
    groups = max(2, math.ceil(inflight / n_cap))
    per_pass = min(n_cap, math.ceil(inflight / groups))
    floor_ms = floor_s * 1e3
    device = groups * max(pass_s(per_pass, length) * 1e3 - floor_ms, 0.0) + host_ms + net_ms
    host = c * host_ms
    k = max(float(overlap_k), 1.0)
    return groups * floor_ms + (device ** k + host ** k) ** (1.0 / k)


def _pow2_floor(x: float) -> int:
    return 1 << max(int(math.floor(math.log2(max(x, 1)))), 0)


def _pow2_ceil(x: float) -> int:
    return 1 << max(int(math.ceil(math.log2(max(x, 1)))), 0)


def size(
    facts: EmbeddingFacts,
    device: Mapping[str, Any],
    workload: Mapping[str, Any],
    *,
    hardware: Optional[Mapping[str, Any]] = None,
    cpus: Optional[int] = None,
    threads: Optional[int] = None,
    device_memory_bytes: Optional[float] = None,
    host_memory_bytes: Optional[float] = None,
) -> LatentBudPlan:
    """One replica's plan for ``workload`` on ``device``.

    workload: ``max_input_tokens`` (a rerank pair counts query + document), ``mean_input_tokens`` (default
    max / 2), ``inputs_per_request`` (default 1), ``concurrency`` (clients, default 1), ``target_p95_ms``
    (optional), ``client_timeout_s`` (default 30), ``encoding_format`` (``float``, the OpenAI default, or ``base64``).

    ``cpus``: the pod's cores (admission threads, and on a CPU the compute threads unless ``threads`` says);
    ``device_memory_bytes``: the GPU memory the replica may take (default: the card's, from the hardware table);
    ``host_memory_bytes``: the node memory it may take (checked when given).
    """
    hardware = hardware or resolve_hardware(device)
    kind = device_kind(device, hardware)
    cpu = kind == "cpu"
    dtype = "cpu" if cpu else "cuda"
    precision = FLOAT32 if cpu else HALF16
    dclass = _device_class(device, hardware)
    arch = _architecture(device, hardware)
    cc = compute_capability(device, hardware)
    attention = attention_path(facts, dtype, cc)
    adm = admission_threads(cpus)
    # torch takes every core of the pod (OMP default); the admission threads share them, as they did in E0
    compute_threads = int(threads or (int(cpus or 16) if cpu else 0)) or None

    plan = LatentBudPlan(task=facts.task, family=facts.family, precision=precision, attention=attention,
                         device_class=dclass, limits={}, envs={"TORCHINDUCTOR_COMPILE_THREADS": "1"})
    if kind is None:
        plan.refused = f"{device.get('name') or 'this device'} is not a device LatentBud runs on (CUDA or CPU)"
        return plan

    # -- workload ---------------------------------------------------------------------------------------------------
    asked = int(workload.get("max_input_tokens") or facts.max_tokens)
    max_input = min(asked, facts.max_tokens)
    if asked > facts.max_tokens:
        plan.notes.append(f"max_input_tokens {asked:,} is over the model's {facts.max_tokens:,}: planned at the "
                          "model's limit; longer inputs are truncated or refused per request")
    mean = int(workload.get("mean_input_tokens") or max(max_input // 2, 1))
    mean = max(1, min(mean, max_input))
    pad = 1.0 if mean >= max_input else VARIED_PAD_FACTOR
    length = max(1, min(max_input, int(math.ceil(mean * pad))))
    n_req = max(int(workload.get("inputs_per_request") or 1), 1)
    clients = max(int(workload.get("concurrency") or 1), 1)
    target = workload.get("target_p95_ms")
    target = float(target) if target else None
    timeout = float(workload.get("client_timeout_s") or DEFAULT_CLIENT_TIMEOUT_S)
    encoding = str(workload.get("encoding_format") or "float").lower()
    if encoding not in ENCODINGS:
        encoding = "float"

    # -- calibration ------------------------------------------------------------------------------------------------
    mem, plan.memory_basis = calibration.memory_entry(dtype, precision, facts.family, attention)
    entry, plan.time_basis = calibration.time_entry(dclass, arch, dtype, precision, facts.family)
    peak = peak_flops(device, hardware, precision, compute_threads if cpu else None)
    if mem is None or entry is None or not peak:
        what = "its peak multiply rate" if not peak else "a calibration for this device type"
        plan.refused = f"{dclass} has no {what}: LatentBud cannot be sized on it"
        return plan
    plan.calibration_key = entry.key
    path, path_basis = calibration.request_path_entry(dclass, dtype)
    if path is None:
        plan.refused = f"{dclass} has no request-path calibration: LatentBud cannot be sized on it"
        return plan
    if path_basis != calibration.CALIBRATED:
        plan.time_basis = calibration.ESTIMATED
        plan.notes.append(f"request path estimated from {path['key']} (the slowest measured host): {dclass} has no "
                          "request-path calibration")
    if plan.time_basis != calibration.CALIBRATED:
        plan.notes.append(f"pass time {plan.time_basis} from {entry.key}")
    if plan.memory_basis != calibration.CALIBRATED:
        plan.notes.append(f"activation memory {plan.memory_basis}: {facts.family}/{attention} was not measured on "
                          f"{dtype}; the largest measured coefficient stands in")
    if facts.model_type not in MEASURED_TYPES:
        plan.time_basis = calibration.ESTIMATED
        plan.memory_basis = calibration.ESTIMATED
        plan.notes.append(f"{facts.model_type} was never measured: planned with the {facts.family} family's constants")
    timer = _Timer(facts, entry, float(peak), cpu)

    # -- memory terms -----------------------------------------------------------------------------------------------
    k = float(mem["k_bytes_per_hidden_token"]) * facts.hidden * ACTIVATION_MARGIN[dtype]
    s = float(mem["s_bytes_per_nL2"]) * ACTIVATION_MARGIN[dtype]
    weight_bytes = facts.params * (4.0 if cpu else 2.0)
    context = 0.0 if cpu else float(DEVICE_CTX_BYTES_CUDA)

    def activation(mbt: int) -> float:
        # the largest shape the engine allows: n x L <= mbt with L <= max_input, so n x L^2 <= mbt x max_input
        return k * mbt + s * mbt * max_input + (0.0 if cpu else WORKSPACE_BYTES)

    h = calibration.host()
    copies = (adm + 2) * tokenizer_copy_bytes(facts)
    host_fixed = float(h["process_bytes"][dtype]) + copies + facts.params * facts.stored_bytes + float(
        h["under_load_bytes"])

    # -- pass ceiling -----------------------------------------------------------------------------------------------
    per_token = timer.compute_s(1, length) / length
    plateau = PLATEAU_FACTOR * timer.floor_s / per_token if per_token > 0 else MAX_BATCH_TOKENS
    mbt = int(min(MAX_BATCH_TOKENS, max(_pow2_ceil(plateau), MIN_BATCH_TOKENS, _pow2_ceil(n_req * length))))
    if target is not None:
        # one pass at the ceiling must leave room for the queue ahead of it: at most a third of the target
        while mbt > max_input and timer.pass_s(max(mbt // length, 1), min(length, mbt)) * 1e3 > target / 3:
            mbt //= 2
    if cpu:
        budget, where = (host_memory_bytes - host_fixed if host_memory_bytes else None), "the node's memory"
    else:
        card = device_memory_bytes or float((hardware or {}).get("Memory_size") or 0) * GIB
        budget = GPU_UTIL_MAX * card - context - weight_bytes if card else None
        where = f"the {card / GIB:.1f} GiB GPU ({GPU_UTIL_MAX:.0%} of it, less the CUDA context and weights)"
    if budget is not None:
        if budget <= 0:
            plan.refused = f"the weights alone ({weight_bytes / GIB:.2f} GiB) do not fit {where}"
            return plan
        per = k + s * max_input
        fit = int(budget // per)
        if fit < max_input:
            plan.refused = (
                f"one input of {max_input:,} tokens needs {activation(max_input) / GIB:.2f} GiB of activations and "
                f"{where} leaves {budget / GIB:.2f} GiB: lower max_input_tokens or use a larger device")
            return plan
        if fit < mbt:
            plan.notes.append(f"max_batch_tokens lowered from {mbt:,} to fit {where}")
            mbt = max(_pow2_floor(fit), max_input) if _pow2_floor(fit) >= max_input else fit
    mbt = max(mbt, max_input)
    batch_size = int(min(MAX_BATCH_SIZE, max(n_req, mbt // max(min(length, mean), 1))))
    n_cap = max(1, min(batch_size, mbt // length))

    act = activation(mbt)
    plan.weight_bytes = int(weight_bytes)
    plan.activation_bytes = int(act)
    plan.context_bytes = int(context)
    plan.host_bytes = int(host_fixed + (weight_bytes + act if cpu else 0.0))
    if cpu and host_memory_bytes and plan.host_bytes > host_memory_bytes:
        plan.refused = f"one replica needs {plan.host_bytes / GIB:.1f} GiB and the node has {host_memory_bytes / GIB:.1f}"
        return plan

    # -- performance ------------------------------------------------------------------------------------------------
    t_cap = timer.pass_s(n_cap, length)
    plan.pass_ms_at_ceiling = round(timer.pass_s(max(mbt // max_input, 1), max_input) * 1e3, 2)
    plan.tokens_per_second = round(n_cap * mean / t_cap, 1)
    host_ms = request_path_ms(path, n_req, mean, facts.hidden if facts.task == "embed" else 1,
                              encoding if facts.task == "embed" else "float")
    plan.request_path_ms = round(host_ms, 3)

    def latency_ms(c: int) -> float:
        return closed_loop_ms(c, n_req, length, n_cap, timer.pass_s, timer.floor_s, host_ms, path["net_ms"],
                              path["overlap_k"])

    plan.single_request_ms = round(latency_ms(1), 2)
    r = latency_ms(clients)
    plan.latency_ms = round(r, 2)
    plan.p95_ms = round(r * P95_FACTOR, 2)
    plan.requests_per_second = round(clients / (r / 1e3), 2)

    drain = plan.tokens_per_second
    queue_cap = int(float(h["under_load_bytes"]) // QUEUE_BYTES_PER_TOKEN)
    queue = max(max_input, min(int(drain * timeout * QUEUE_DRAIN_SHARE), queue_cap))
    plan.limits = {"batch_size": batch_size, "max_input_tokens": max_input, "max_batch_tokens": int(mbt),
                   "queue_tokens": queue}

    if target is not None:
        if plan.single_request_ms * P95_FACTOR > target:
            plan.refused = (f"one request of {n_req} input(s) of {mean:,} tokens takes {plan.single_request_ms:.0f} ms "
                            f"on {dclass}, over the {target:.0f} ms p95 target")
            return plan
        lo, hi = 1, 1
        while hi < MAX_CLIENTS and latency_ms(hi * 2) * P95_FACTOR <= target:
            hi *= 2
        lo, hi = hi, min(hi * 2, MAX_CLIENTS)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if latency_ms(mid) * P95_FACTOR <= target:
                lo = mid
            else:
                hi = mid
        plan.clients_per_replica = lo
    return plan
