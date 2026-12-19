"""Sizing sd-server replicas for an image workload (Bud spec 035 FRD §5.5.1, D-6, D-12, D-13, D-14).

A replica is one sd-server process: one image at a time behind one lock, no batching, so it is a single server with
a fixed service time ``t_image`` (measured: throughput is 1 / t_image at any concurrency). Bursty arrivals at rate
``lambda`` over ``R`` replicas, spread evenly by the gateway, are M/D/1 per replica:

    rho     = lambda x t_image / R
    W_q     = t_image x rho / (2 (1 - rho))           mean wait
    T       = t_image + W_q                           what the caller sees; the target is on T
    k       = target / t_image
    rho_max = min(0.85, 2 (k - 1) / (2k - 1))         (k = 1.5 -> 0.5, k = 2 -> 0.67, k = 3 -> 0.8)
    R       = ceil(lambda x t_image / rho_max)

``k < 1`` is refused (one image alone is over the target); ``1 <= k < 1.1`` warns that any queueing breaks it. The
p95 wait is the exact M/D/1 waiting-time distribution (Erlang's formula, evaluated in high precision). Each replica's
synchronous queue is bounded (fork patch F6): ``max_queued_requests = max(1, floor((2 x target - t_image) /
t_image))``, so a request that cannot finish within about twice the target gets a 429 instead.

GPU: the plan takes the cheapest memory level that fits (``memory.py``) and multiplies ``t_image`` by its time factor.
Two replicas share a GPU (D-13) only where the calibration measured it at this device class, family and size, the
second process gained at least 20% images/min, both slices fit the GPU, and the shared ``t_image`` still meets the
target with ``k >= 1.5``; the plan then takes whichever of one or two per GPU needs fewer GPUs (one when equal: it is
faster). CPU (D-12): only few-step profiles (``cpu_ok``); threads are the smallest calibrated count whose
``t_image`` meets the target with ``k >= 1.5``, else the largest that fits one NUMA node.

IG2 (Bud spec 035 CONTRACTS C13): a profile that serves edits (``edit_ok``) is sized with the edit inputs' VRAM unless
the workload says ``edits: False``. A deployment is sized at its default steps; ``t_step_s`` is one more step's time as
planned (level, GPU sharing and thread scaling included), so ``t_image_at(steps)`` is the time of a call at other
steps (``t_encode`` and ``t_decode`` are paid once), and the workload's ``max_steps`` is reported at its time
(``t_image_max_steps_s``), the basis of the gateway's per-image timeout.

IG2.6 (C13.7): a CPU plan for a ``cpu_ok`` profile decodes with TAESD, the tiny autoencoder Bud's sd-server image
carries (``taesd`` for SD 1.x/2.x, ``taesdxl`` for SDXL). Only the decode term changes: it is multiplied by
``TAESD_DECODE_FACTOR``, the decode-time ratio measured on an EPYC 9554 (8 threads, SD-Turbo q8, 512x512: ~1.7 s
against ~14.8 s), which carries to any calibrated CPU because both decoders run the same GEMM/conv kernels. Host
memory is left at the VAE figure: TAESD's decode buffer is not calibrated (the run's peak RSS fell from 3.66 to
2.41 GiB), so the plan stays conservative. The workload's ``taesd: False`` keeps the VAE.

IG3 (D-16, D-17, CONTRACTS C14): a DiT family's plan names its components by engine flag (``layout = "components"``,
``components = {flag: file}``), the load quantization (``weight_type = "q8_0"``), the startup sampler and flow shift,
the samplers and schedulers a caller may pick (C13.2), and ``load_seconds``: the stored bytes read at
``LOAD_READ_MIB_PER_S`` plus the bytes converted at ``LOAD_QUANTIZE_MIB_PER_S``, both conservative placeholders the
IG3.0 diffusers spike measures. DiT families are GPU-only (no CPU run was measured: a CPU plan is refused) and Qwen
Image is planned below ``Family.min_device_gb`` (24 GB) only at a streaming level that meets the target. A UNet plan
carries none of these (``weight_type`` None, ``layout`` None: budsim keeps C2's layout).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from decimal import Decimal, localcontext
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..decision_runtime.plan import resolve_hardware
from ..decision_runtime.precision import CPU
from . import attention, calibration, memory
from .families import FAMILIES, DiffusionFacts

#: the queue's utilisation ceiling (FRD §5.5.1)
RHO_CAP = 0.85
#: k below which the plan warns that any queueing breaks the target
K_WARN = 1.1
#: k a shared GPU (D-13) or a CPU thread count must keep
K_COMFORT = 1.5
#: the smallest images/min gain that earns a second process on a GPU (D-13)
MIN_SHARED_GAIN = 1.2
#: image sides are multiples of this (the VAE's downsampling x the UNet's)
SIZE_STEP = 64
#: TAESD's decode time over the VAE's on a CPU (EPYC 9554, 8 threads, SD-Turbo q8 512x512: ~1.7 s / ~14.8 s)
TAESD_DECODE_FACTOR = round(1.7 / 14.8, 4)
#: the TAESD decoder file per family (madebyollin/taesd for SD 1.x/2.x latents, madebyollin/taesdxl for SDXL's)
TAESD_FILES = {"sd1": "taesd", "sd2": "taesd", "sdxl": "taesdxl"}
#: the decoders a plan names
VAE, TAESD = "vae", "taesd"
#: [MEASURE] the rate a replica reads its stored weights at load, MiB/s: a conservative network-volume figure (the
#: IG3 L40S node's local disk read GGUFs at 30-55 MB/s; a registry PVC is usually faster). The IG3.0 diffusers spike
#: sets it
LOAD_READ_MIB_PER_S = 100.0
#: [MEASURE] the rate the engine converts stored bf16/fp32 tensors to q8_0 at load (``--type``), MiB of stored bytes/s:
#: a conservative single-node CPU figure until the IG3.0 diffusers spike measures it
LOAD_QUANTIZE_MIB_PER_S = 250.0


def taesd_file(family: str) -> Optional[str]:
    """The TAESD decoder file (without extension) for ``family``; None when the family has none."""
    return TAESD_FILES.get(family)


@dataclass
class DiffusionPlan:
    family: str
    profile: str
    precision: str
    device_type: str
    device_class: str
    width: int
    height: int
    steps: int
    cfg: float
    images_per_minute: float
    target_seconds_per_image: Optional[float]
    #: seconds per image a replica takes as planned (level and GPU sharing included)
    t_image_s: float = 0.0
    #: seconds per image alone at the full level; ``measured`` (a calibrated point) or ``model``
    t_image_alone_s: float = 0.0
    t_image_source: str = "model"
    level: Optional[str] = None
    vae_tiling: bool = False
    peak_vram_mib: float = 0.0
    slice_mib: int = 0
    max_vram_gib: Optional[float] = None
    ctx_mib: float = 0.0
    weights_mib: float = 0.0
    #: the pod's memory limit and request, MiB
    host_memory_mib: float = 0.0
    host_memory_request_mib: float = 0.0
    host_memory_basis: str = memory.PROVISIONAL
    #: whether the replica serves edits (img2img + mask): more VRAM and a larger host limit
    edits: bool = False
    #: whether the profile serves edits at all (C13.1 ``limits.edit``)
    edit_ok: bool = False
    #: one more denoising step's time as planned, seconds (the part of ``t_image_s`` that grows with steps)
    t_step_s: float = 0.0
    #: the most steps a call may ask for (the workload's ``max_steps``) and a call's time at them, seconds
    max_steps: Optional[int] = None
    t_image_max_steps_s: Optional[float] = None
    replicas: int = 0
    replicas_per_gpu: int = 1
    gpus: int = 0
    max_queued_requests: int = 0
    threads: Optional[int] = None
    replicas_per_node: Optional[int] = None
    rho: float = 0.0
    rho_max: float = 0.0
    k: float = 0.0
    mean_queue_s: float = 0.0
    p95_queue_s: float = 0.0
    latency_mean_s: float = 0.0
    basis: str = calibration.ESTIMATED
    calibration: Optional[str] = None
    #: the sd.cpp backend that would run on the device (``cuda``, ``cpu``, ``rocm``, ``sycl`` ...; None: none exists)
    engine_backend: Optional[str] = None
    #: whether Bud's IG1 images run on the device today (CUDA GPUs and CPUs); other plans are estimates only
    deployable: bool = False
    refused: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    levels: List[Dict[str, Any]] = field(default_factory=list)
    #: the image decoder: ``vae`` (the model's own) or ``taesd`` (C13.7: CPU plans of ``cpu_ok`` profiles)
    decoder: str = VAE
    #: the TAESD file the engine loads (``taesd`` | ``taesdxl``) when ``decoder`` is ``taesd``
    taesd: Optional[str] = None
    #: whether a CPU plan may decode with TAESD (the workload's ``taesd``, default True)
    allow_taesd: bool = field(default=True, repr=False)
    #: IG3 (C14.1): ``components`` for a DiT (None: budsim keeps C2's layout), {engine flag: file}, ``--type``
    layout: Optional[str] = None
    components: Dict[str, str] = field(default_factory=dict)
    weight_type: Optional[str] = None
    #: the startup sampler and flow shift (``defaults.sampler``, ``defaults.flow_shift``); None leaves the engine's
    sampler: Optional[str] = None
    flow_shift: Optional[float] = None
    #: IG4.3: the engine's ``--model-args`` and ``--extra-sample-args`` the family runs with (None: neither)
    model_args: Optional[str] = None
    sample_args: Optional[str] = None
    #: IG4.3 round 2: ``--sigmas`` and ``--rng`` (None: the engine's)
    sigmas: Optional[str] = None
    rng: Optional[str] = None
    #: C13.2: the names a caller may pick (empty: none)
    samplers: List[str] = field(default_factory=list)
    schedulers: List[str] = field(default_factory=list)
    #: C14.1: the replica's load time, seconds (stored bytes read + quantized at load); None for a UNet plan
    load_seconds: Optional[int] = None
    #: IG4.4 (FR-IG-23): the engine's ``--attn-type`` and why; ``auto`` (flash where supported) sets no flag
    attention: str = attention.AUTO
    attention_basis: str = ""

    @property
    def engine_flags(self) -> List[str]:
        """The memory and queue flags the plan sets on sd-server (D-14, F6)."""
        out: List[str] = []
        if self.max_vram_gib is not None:
            out += ["--max-vram", f"{self.max_vram_gib:g}"]
        if self.vae_tiling:
            out.append("--vae-tiling")
        if self.threads:
            out += ["-t", str(self.threads)]
        if self.max_queued_requests:
            out += ["--max-queued-requests", str(self.max_queued_requests)]
        out += attention.flags(self.attention)
        return out

    def t_image_at(self, steps: int) -> float:
        """Seconds per image as planned at ``steps`` instead of the planned steps: the per-step part scales, the
        text encode and the VAE decode do not."""
        fixed = max(self.t_image_s - self.steps * self.t_step_s, 0.0)
        return round(fixed + max(int(steps), 0) * self.t_step_s, 4)

    @property
    def images_per_minute_capacity(self) -> float:
        """Images/min the planned replicas serve at the plan's utilisation ceiling."""
        if self.t_image_s <= 0:
            return 0.0
        return self.replicas * 60.0 / self.t_image_s * self.rho_max

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["engine_flags"] = self.engine_flags
        out["images_per_minute_capacity"] = self.images_per_minute_capacity
        return out


# --------------------------------------------------------------------------------------------------------------------
# Queueing
# --------------------------------------------------------------------------------------------------------------------

def rho_max(k: float) -> float:
    """The highest utilisation at which the M/D/1 mean latency stays within ``k x t_image`` (capped at 0.85)."""
    if k <= 1.0:
        return 0.0
    return min(RHO_CAP, 2.0 * (k - 1.0) / (2.0 * k - 1.0))


def mean_wait(t_image: float, rho: float) -> float:
    if rho <= 0.0:
        return 0.0
    return t_image * rho / (2.0 * (1.0 - rho))


def wait_cdf(u: float, rho: float) -> float:
    """P(W <= u x D) for M/D/1 with service time D and utilisation ``rho`` (Erlang's formula). The alternating sum
    loses ~0.43 n digits at n terms, so it runs in 60-digit decimals."""
    if rho <= 0.0:
        return 1.0
    with localcontext() as ctx:                      # never the caller's thread-wide context
        ctx.prec = 60
        r, x = Decimal(repr(rho)), Decimal(repr(u))
        total = Decimal(0)
        fact = Decimal(1)
        for n in range(int(math.floor(u)) + 1):
            if n:
                fact *= n
            z = r * (Decimal(n) - x)
            total += (z ** n if n else Decimal(1)) / fact * (-z).exp()
        return float((1 - r) * total)


def wait_quantile(t_image: float, rho: float, q: float = 0.95) -> float:
    """The ``q`` quantile of the M/D/1 wait, seconds."""
    if rho <= 0.0 or 1.0 - rho >= q:
        return 0.0
    hi = 1.0
    while wait_cdf(hi, rho) < q:
        hi *= 2.0
        if hi > 4096:
            return float("inf")
    lo = 0.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if wait_cdf(mid, rho) >= q:
            hi = mid
        else:
            lo = mid
    return hi * t_image


def max_queued_requests(target: float, t_image: float) -> int:
    """F6: the requests a replica lets wait for its lock; one more gets a 429 (FRD §5.5.1)."""
    return max(1, int(math.floor((2.0 * target - t_image) / t_image)))


# --------------------------------------------------------------------------------------------------------------------
# Sizing
# --------------------------------------------------------------------------------------------------------------------

def size(
    facts: DiffusionFacts, device: Mapping[str, Any], workload: Mapping[str, Any], *, threads: Optional[int] = None,
) -> DiffusionPlan:
    """Size ``facts`` on ``device`` (budsim's device dict) for ``workload``: ``width``, ``height``, ``steps``,
    ``cfg`` (or ``guidance_scale``; each defaults to the profile's), ``images_per_minute`` (peak),
    ``target_seconds_per_image`` and ``edits`` (the replica also serves img2img + mask). ``threads`` fixes a CPU
    replica's threads. Never raises: a failure is a plan with ``refused`` set and no replicas."""
    try:
        width = int(workload.get("width") or facts.base_size)
        height = int(workload.get("height") or facts.base_size)
        steps = int(workload.get("steps") or facts.default_steps)
        cfg_value = workload.get("cfg")
        if cfg_value in (None, ""):
            cfg_value = workload.get("guidance_scale")
        cfg = float(cfg_value) if cfg_value not in (None, "") else float(facts.default_cfg)
        target = workload.get("target_seconds_per_image")
        target = float(target) if target not in (None, "", 0) else None
        ipm = max(float(workload.get("images_per_minute") or 0.0), 0.0)
        max_steps = workload.get("max_steps")
        max_steps = int(max_steps) if max_steps not in (None, "") else None
        edits = workload.get("edits")
        edits = facts.edit_ok if edits is None else bool(edits)
        allow_taesd = workload.get("taesd")
        allow_taesd = True if allow_taesd is None else bool(allow_taesd)
    except (TypeError, ValueError) as exc:
        return DiffusionPlan(
            family=facts.family, profile=facts.profile, precision=facts.precision, device_type="", device_class="",
            width=facts.base_size, height=facts.base_size, steps=facts.default_steps, cfg=float(facts.default_cfg),
            images_per_minute=0.0, target_seconds_per_image=None, weights_mib=round(facts.weights_mib, 1),
            refused=f"the image workload is malformed: {exc}",
        )
    plan = DiffusionPlan(
        family=facts.family, profile=facts.profile, precision=facts.precision, device_type="", device_class="",
        width=width, height=height, steps=steps, cfg=cfg, images_per_minute=ipm, target_seconds_per_image=target,
        weights_mib=round(facts.weights_mib, 1), edits=edits, edit_ok=facts.edit_ok, max_steps=max_steps,
        allow_taesd=allow_taesd, layout=facts.layout, components=dict(facts.engine_components),
        weight_type=facts.weight_type, sampler=facts.sampler, flow_shift=facts.flow_shift,
        samplers=list(facts.samplers), schedulers=list(facts.schedulers), load_seconds=load_seconds(facts),
        model_args=facts.model_args, sample_args=facts.sample_args, sigmas=facts.sigmas, rng=facts.rng,
    )
    try:
        _size(plan, facts, device, threads)
        if not plan.refused and plan.max_steps is not None:
            # the longest call a caller may make: at max_steps, never below the default call's own time
            plan.t_image_max_steps_s = round(max(plan.t_image_at(plan.max_steps), plan.t_image_s), 4)
    except Exception as exc:  # noqa: BLE001 - the planner reports a refusal, it never fails a simulation
        plan.refused = f"the image plan could not be computed: {exc}"
    if plan.refused:
        plan.replicas = plan.gpus = 0
    return plan


def load_seconds(facts: DiffusionFacts) -> Optional[int]:
    """C14.1 ``load_seconds``: the stored weights read at ``LOAD_READ_MIB_PER_S`` plus the bytes the engine quantizes
    at ``LOAD_QUANTIZE_MIB_PER_S``, rounded up; None for a UNet family or facts without stored sizes."""
    if not facts.dit or facts.stored_bytes <= 0:
        return None
    mib = 2.0**20
    seconds = facts.stored_bytes / mib / LOAD_READ_MIB_PER_S + facts.converted_bytes / mib / LOAD_QUANTIZE_MIB_PER_S
    return int(math.ceil(seconds))


def _size(plan: DiffusionPlan, facts: DiffusionFacts, device: Mapping[str, Any], threads: Optional[int]) -> None:
    if facts.family not in FAMILIES:
        plan.refused = f"diffusion family '{facts.family}' is not one sd-server serves in IG1"
        return
    if plan.width <= 0 or plan.height <= 0 or plan.width % SIZE_STEP or plan.height % SIZE_STEP:
        plan.refused = f"{plan.width}x{plan.height} is not a size sd-server takes: both sides must be multiples of 64"
        return
    if plan.steps < 1:
        plan.refused = "steps must be at least 1"
        return
    if plan.max_steps is not None and plan.max_steps < 1:
        plan.refused = "max_steps must be at least 1"
        return
    if plan.edits and not facts.edit_ok:
        plan.refused = f"{facts.family} {facts.profile or ''}".strip() + " does not serve edits (img2img)"
        return
    hardware = resolve_hardware(device)
    kind = calibration.device_type(device, hardware)
    plan.device_type = kind
    plan.device_class = calibration.device_class(device, hardware)
    plan.engine_backend = calibration.engine_backend(device, hardware)
    plan.deployable = kind in calibration.DEPLOYABLE
    if kind == CPU and facts.dit and not calibration.has_cpu_runs(facts.time_family):
        # a DiT's time is never carried from a UNet's CPU runs: only a family measured on a CPU plans on one
        plan.refused = (f"{facts.profile or facts.family} runs on GPUs only: no CPU run of {facts.time_family} was "
                        "measured (spec 035 D-18)")
        return
    if kind == calibration.ACCELERATOR:
        if plan.engine_backend is None:
            plan.warnings.append(f"sd.cpp has no backend for {plan.device_class}: this plan is a peak-rate estimate "
                                 "from the measured CUDA GPUs, not something sd-server can run")
        else:
            plan.warnings.append(f"Bud's IG1 sd-server images are built for CUDA GPUs and CPUs: {plan.device_class} "
                                 f"would need sd.cpp's {plan.engine_backend} backend, which is neither built nor "
                                 "measured; times are estimated from the CUDA GPUs by peak rate")
    if kind != CPU and calibration.peak_tflops(hardware) is None:
        plan.warnings.append(f"the peak rate of {plan.device_class} is not in the hardware table: the slowest measured "
                             "GPU's times are used")
    if plan.target_seconds_per_image is None:
        plan.refused = "the image workload names no target_seconds_per_image: an image replica is sized to one"
        return
    if kind == CPU:
        _size_cpu(plan, facts, device, hardware, threads)
    else:
        _size_gpu(plan, facts, device, hardware)


def _describe(plan: DiffusionPlan) -> str:
    return f"one {plan.width}x{plan.height} image at {plan.steps} step{'s' if plan.steps != 1 else ''}"


def _queue(plan: DiffusionPlan, t_image: float) -> bool:
    """Fill the queueing figures for a replica of ``t_image`` seconds; False (with ``refused``) when it cannot meet
    the target."""
    target = float(plan.target_seconds_per_image or 0.0)
    plan.t_image_s = round(t_image, 4)
    plan.k = round(target / t_image, 4) if t_image > 0 else 0.0
    if t_image > target:
        where = "on this CPU" if plan.device_type == CPU else "on this device"
        plan.refused = (f"{_describe(plan)} takes {t_image:.1f} s {where} ({plan.basis}), over the "
                        f"{target:g} s target")
        return False
    r_max = rho_max(target / t_image)
    if r_max <= 0.0:
        plan.refused = (f"{_describe(plan)} takes {t_image:.2f} s, the whole {target:g} s target: no request "
                        "could wait at all")
        return False
    if target / t_image < K_WARN:
        plan.warnings.append(f"k = {target / t_image:.2f}: one image takes nearly the whole target, so any "
                             "queueing breaks it")
    lam = plan.images_per_minute / 60.0
    replicas = max(1, int(math.ceil(lam * t_image / r_max - 1e-9)))
    rho = lam * t_image / replicas
    plan.replicas = replicas
    plan.rho_max = round(r_max, 4)
    plan.rho = round(rho, 4)
    plan.mean_queue_s = round(mean_wait(t_image, rho), 4)
    plan.p95_queue_s = round(wait_quantile(t_image, rho), 4)
    plan.latency_mean_s = round(t_image + plan.mean_queue_s, 4)
    plan.max_queued_requests = max_queued_requests(target, t_image)
    return True


def _device_mib(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]]) -> float:
    for value in (device.get("mem_per_GPU_in_GB"), device.get("mem_per_gpu_in_gb"), device.get("memory_gb"),
                  (hardware or {}).get("Memory_size")):
        try:
            gb = float(value or 0.0)
        except (TypeError, ValueError):
            continue
        if gb > 0:
            return gb * 1024.0
    return 0.0


def _size_gpu(plan: DiffusionPlan, facts: DiffusionFacts, device, hardware) -> None:
    model, why = calibration.lookup(device, hardware, facts.time_family, facts.precision, width=plan.width,
                                    height=plan.height, steps=plan.steps, cfg=plan.cfg)
    if model is None:
        plan.refused = why
        return
    plan.basis, plan.calibration = model.basis, model.key
    plan.attention, plan.attention_basis = attention.choose(device, hardware, facts.time_family)
    if facts.dit:
        plan.threads = memory.GPU_DIT_LOAD_THREADS
    ctx, ctx_measured = calibration.ctx_mib(plan.device_class, plan.device_type)
    plan.ctx_mib = ctx
    if not ctx_measured:
        plan.warnings.append(f"no context term is measured on {plan.device_class}: the largest measured ({ctx:g} "
                             "MiB) is used")
    t_alone, source = model.t_full(plan.width, plan.height, plan.steps, plan.cfg)
    plan.t_image_alone_s, plan.t_image_source = round(t_alone, 4), source
    step_alone = model.step_s(plan.width, plan.height, plan.cfg)
    card = _device_mib(device, hardware)
    if card <= 0:
        plan.refused = f"the memory of {plan.device_class} is not known: its levels cannot be checked"
        return
    options = memory.levels(facts, plan.width, plan.height, plan.cfg, ctx_mib=ctx, device_class=plan.device_class,
                            edits=plan.edits)
    plan.levels = [lv.to_dict() for lv in options]
    alone = next((lv for lv in options if lv.slice_mib <= card), None)
    if alone is None:
        need = min(lv.slice_mib for lv in options)
        plan.refused = (f"{facts.family} at {plan.width}x{plan.height} needs a {need:,} MiB slice even streaming its "
                        f"weights with a tiled VAE, over the {card / 1024:.1f} GiB GPU")
        return

    one = _gpu_option(plan, alone, t_alone * alone.time_factor, 1, step_alone * alone.time_factor)
    two = None
    shared = model.shared(plan.width, plan.height)
    if shared and float(shared["gain"]) >= MIN_SHARED_GAIN:
        half = next((lv for lv in options if 2 * lv.slice_mib <= card), None)
        if half is not None:
            slow = float(shared["shared_over_alone"]) * half.time_factor
            t_shared = t_alone * slow
            if plan.target_seconds_per_image / t_shared >= K_COMFORT:
                two = _gpu_option(plan, half, t_shared, 2, step_alone * slow)
    pick = one
    if two is not None and two.refused is None and (one.refused or two.gpus < one.gpus):
        pick = two
    _copy(pick, plan)
    floor = facts.family_spec.min_device_gb
    if floor and card < floor * 1024.0:
        # Qwen Image (IG3_RESULTS): admitted on >= 24 GB GPUs; below, only a streaming level that meets the target
        where = (f"{facts.profile or facts.family} is planned on GPUs of at least {floor:g} GB; this one has "
                 f"{card / 1024:.0f} GiB")
        if not (plan.level or "").startswith(memory.STREAM):
            plan.refused = f"{where}, and its {plan.level} level is not a streaming one"
        elif plan.refused:
            plan.refused = f"{where}, so it streams its DiT (x{alone.time_factor:.2g}): {plan.refused}"
        else:
            plan.warnings.append(f"{where}: it streams its DiT, x{alone.time_factor:.2g} the full-speed time")
    _time_warning(plan, model, source)
    if plan.host_memory_basis == memory.PROVISIONAL and facts.dit and plan.level not in memory.OFFLOAD_LEVELS:
        plan.warnings.append("host memory is provisional (2 GiB request, 3.5 GiB limit): the IG3 loads were GGUF "
                             "files; a load that quantizes the diffusers weights (--type q8_0) is not measured yet")
    elif plan.host_memory_basis == memory.PROVISIONAL:
        plan.warnings.append(f"host memory at the {plan.level} level is provisional (weights + 2.5 GiB): no evicting "
                             "or streaming replica was measured under load")
    # TODO(NG-7): a GPU shared with another model's pod keeps memory isolated but not compute (L40S, SD1.5 1024^2
    # beside vLLM: images/min -34%, vLLM tokens/s -55%); a co-tenancy slowdown factor would scale t_image here.


def _gpu_option(
    base: DiffusionPlan, level: memory.Level, t_image: float, per_gpu: int, t_step: float,
) -> DiffusionPlan:
    p = DiffusionPlan(**{k: v for k, v in asdict(base).items() if k not in ("warnings", "levels")})
    p.warnings, p.levels = list(base.warnings), list(base.levels)
    p.level, p.vae_tiling = level.name, level.vae_tiling
    p.peak_vram_mib, p.slice_mib, p.max_vram_gib = round(level.peak_mib, 1), level.slice_mib, level.max_vram_gib
    p.host_memory_mib, p.host_memory_basis = round(level.host_mib, 1), level.host_basis
    p.host_memory_request_mib = round(level.host_request_mib, 1)
    p.replicas_per_gpu = per_gpu
    p.t_step_s = round(t_step, 6)
    if _queue(p, t_image):
        p.gpus = int(math.ceil(p.replicas / per_gpu))
    return p


def _copy(src: DiffusionPlan, dst: DiffusionPlan) -> None:
    for k, v in asdict(src).items():
        setattr(dst, k, v)


def _cores_per_node(device: Mapping[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """(physical cores, physical cores of one NUMA node); None where the inventory does not say."""
    def _int(v):
        try:
            return int(v or 0)
        except (TypeError, ValueError):
            return 0
    physical = _int(device.get("physical_cores"))
    if not physical:
        logical = _int(device.get("cores") or device.get("cpu_cores"))
        physical = logical // 2 if logical > 1 else logical
    if not physical:
        return None, None
    numa = max(_int(device.get("numa_nodes")) or 1, 1)
    return physical, max(physical // numa, 1)


def _size_cpu(plan: DiffusionPlan, facts: DiffusionFacts, device, hardware, threads: Optional[int]) -> None:
    physical, per_node = _cores_per_node(device)
    measured = calibration.thread_options(device, hardware, facts.family)
    if not measured:
        plan.refused = "nothing is measured on a CPU for sd-server yet"
        return
    if threads:
        fitting = [int(threads)]
    else:
        # the measured counts that fit one NUMA node; a node smaller than every measured count runs on its own cores
        fitting = [t for t in measured if per_node is None or t <= per_node] or [per_node]
    target = float(plan.target_seconds_per_image)
    tae = taesd_file(facts.family) if facts.cpu_ok and plan.allow_taesd else None
    chosen: Optional[Tuple[int, calibration.TimeModel, float, str, float]] = None
    tried = []
    for t in sorted(fitting):
        # an unmeasured count takes the nearest measured count at or below it (else the smallest), its time scaled
        # by the thread ratio where it has fewer threads (never credited with more)
        base = t if t in measured else max([m for m in measured if m <= t] or [min(measured)])
        model, why = calibration.lookup(device, hardware, facts.family, facts.precision, threads=base,
                                        width=plan.width, height=plan.height, steps=plan.steps, cfg=plan.cfg)
        if model is None:
            plan.refused = why
            return
        t_img, source = model.t_full(plan.width, plan.height, plan.steps, plan.cfg)
        t_step = model.step_s(plan.width, plan.height, plan.cfg)
        if tae:
            # C13.7: only the decode term changes (taken off a measured point or the fitted model alike)
            t_img -= model.decode_s(plan.width, plan.height) * (1.0 - TAESD_DECODE_FACTOR)
        if base != t:
            t_img, source = t_img * max(base / t, 1.0), "model"
            t_step *= max(base / t, 1.0)
            plan.warnings.append(f"no run measured {t} threads (measured: {', '.join(map(str, measured))}): t_image "
                                 f"is the {base}-thread time" + (f" x {base}/{t}" if base > t else ""))
        tried.append((t, model, t_img, source, t_step))
        if target / t_img >= K_COMFORT:
            chosen = tried[-1]
            break
    if chosen is None:
        chosen = tried[-1]                                  # the largest count that fits one NUMA node
    n_threads, model, t_img, source, t_step = chosen
    plan.threads, plan.basis, plan.calibration = n_threads, model.basis, model.key
    plan.t_step_s = round(t_step, 6)
    plan.t_image_alone_s, plan.t_image_source = round(t_img, 4), source
    ram, plan.host_memory_basis = memory.cpu_memory_mib(facts, plan.width, plan.height, plan.cfg, threads=n_threads)
    plan.host_memory_mib = round(ram, 1)
    plan.host_memory_request_mib = float(math.ceil(
        memory.cpu_ram_rule_mib(facts, plan.width, plan.height, plan.cfg, threads=n_threads)))
    if physical:
        plan.replicas_per_node = max(physical // n_threads, 1)
    if not facts.cpu_ok:
        plan.t_image_s = round(t_img, 4)
        plan.refused = (f"{facts.family} {facts.profile or ''}".strip() + " is not a few-step model: CPU deployments "
                        f"are offered only for SD-Turbo, SDXL-Turbo and LCM profiles (D-12); {_describe(plan)} would "
                        f"take {t_img:.0f} s on this CPU ({model.basis}, {n_threads} threads)")
        return
    if tae:
        plan.decoder, plan.taesd = TAESD, tae
    _queue(plan, t_img)
    _time_warning(plan, model, source)


def _time_warning(plan: DiffusionPlan, model: calibration.TimeModel, source: str) -> None:
    if model.basis != calibration.CALIBRATED:
        measured_at, mine = model.key.split("/")[2], plan.precision
        other = "" if measured_at == mine else f"; measured at {measured_at}, this checkpoint is {mine}"
        plan.warnings.append(f"t_image is carried from {model.key} ({model.basis}, x{model.scale:.3g}{other})")
    elif source == "model":
        threads = f" with {plan.threads} threads" if plan.threads else ""
        plan.warnings.append(f"no run measured {plan.width}x{plan.height} at {plan.steps} steps{threads} on "
                             f"{model.device_class}: t_image is the fitted model's")
