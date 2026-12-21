"""sd-server's memory: peak VRAM, the budget levels, the HAMi slice and host RAM (Bud spec 035 FRD §5.5.1, D-14).

The engine runs its stages one after another (text encode -> denoise -> VAE decode) and frees each stage's compute
buffer before the next, so with every weight on the GPU

    peak_vram = weights + max(unet_buf(W x H), vae_buf(W x H)) + ctx(device)

with the buffers linear in pixels (one coefficient per family and cfg on/off for the UNet, one per VAE kind; the
calibration's ``buffers``) and ``ctx`` the device's CUDA context and allocator overhead (its calibrated maximum: 375
MiB on the L40S, 230 MiB on the RTX 3050). One image runs at a time per process (D-6): **memory never depends on
concurrency**, and a deployment's VRAM is replicas x peak.

Budget levels (D-14), cheapest first; the plan takes the first that fits:

    full         weights + max(buf) + ctx                                    --max-vram = slice - ctx
    evict        max over stages of (the stage's weights + its buffer) + ctx  --max-vram = slice - ctx, below full
    tiled        weights + max(unet_buf, tile) + ctx                          --vae-tiling
    tiled+evict  max over stages, with the VAE tiled                         both
    stream       largest buffer + the measured resident set + ctx            --max-vram = peak - ctx (below)
    stream+tiled the same with the VAE tiled

The HAMi slice is the level's peak plus 10%, and it is the hard cap: ``--max-vram`` budgets weights, not compute
buffers, and the engine tiles the VAE only after an allocation fails, so the plan sets ``--vae-tiling`` itself. A
streaming engine fills whatever weight budget it is given (L40S SDXL at ``--max-vram 4``: 4,494 MiB, 38 MiB over
budget + context), so at the stream levels ``--max-vram`` is the level's own budget, ``peak - ctx``, and the slice's
10% covers the overshoot; ``slice - ctx`` there would let the engine fill the slice and overrun it.

Host RAM on a GPU pod (memory under load, L40S, ``master-cuda`` 682da3a, 2026-12-08): the process's own memory is
0.6-1.2 GiB idle, +0.3 GiB at 8 clients and +0.6 GiB with edits (img2img + mask) at 4 clients; the weights pass
through the page cache (reclaimable) and live on the GPU, so they are not counted. With the weights on the GPU the pod
**requests 1.5 GiB and is limited to 2.5 GiB** (3 GiB for SDXL or with edits), ``calibrated``. A level that keeps the
weights in host RAM (evict, stream) takes ``weights + 2.5 GiB``, **provisional**: no evicting or streaming run was
measured under load (the earlier 10.4 GiB SDXL streaming figure included page cache). VRAM does not move with
concurrency or images per call (1, 4, 8 clients; n = 4); edits add 66 MiB at 1024^2 (linear in pixels here).

A CPU replica's RAM is **calibrated** (Xeon 6767P, master-vulkan CPU backend, 2026-12-08, six configs):
``weights + max(CPU UNet buffer, CPU VAE buffer) + 0.4 GiB``, and the pod limit is that + 10%. The CPU compute
buffers are the CPU backend's own (VAE 1664 MiB per 512^2, not CUDA's 704). Measured anonymous peaks sit 64-339 MiB
under the rule (SD-Turbo q8 512^2 3,793; 1024^2 8,850; SD1.5 512^2 3,906; 1024^2 8,968; SDXL 1024^2 13,618 MiB),
including four concurrent clients (<= 110 MiB more) and two images per call (<= 70 MiB more); 4 vs 16 threads made
no difference. The page cache of the model file (up to ~1.9 GiB) is extra and reclaimable, so it is not counted.

IG3 DiT families (spikes/sdcpp/IG3_RESULTS.md, L40S, q8_0/q4 GGUF): the full level is the same rule (peak = idle +
the largest stage buffer, which from 512^2 up is the VAE decode: 704 MiB per 512^2 for the FLUX VAEs, 578 for Qwen
Image's Wan VAE), with the DiT's own buffer in place of the UNet's. Two levels differ:

- **evict** keeps the DiT and the VAE resident and evicts only the text encoders after the encode: ``max(text
  encoders, DiT + VAE + max(DiT buffer, VAE buffer)) + ctx``. That is the level IG3 measured at full speed (FLUX.1
  15.6 GiB +3%, Z-Image 8 GiB +3%, SD3.5 medium 6 GiB +3%, large 11 GiB +1%); a budget below it makes the engine move
  the DiT itself, which is the stream level's cost.
- **stream** keeps the measured share of the DiT on the GPU (``calibration.stream_resident_share``: FLUX.1 0.34,
  FLUX.2 0.53, Qwen Image 0.71) beside the VAE and the largest buffer, at the measured factor (x1.8-2.4); below that
  share the factor is not measured, so the plan never budgets less.

The context term stays the UNet runs' 375 MiB on the L40S: FLUX.1 and SD3.5 idle at weights + 373, Z-Image + 271,
Qwen Image + 247, and FLUX.2 klein 547 MiB *below* its weights (part of its LLM encoder stays off the GPU), so the
weight sum + 375 never counts low. A DiT replica's host memory with every weight on the GPU is **provisional**:
the GGUF loads peaked at 2.0-3.2 GiB anonymous memory (klein 3.2), so the pod requests 2 GiB and is limited to 3.5
GiB, until the IG3.0 diffusers spike measures a load that quantizes at load (``--type q8_0``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import calibration
from .families import DECODE, DENOISE, ENCODE, VAE_NONE, DiffusionFacts

MIB = 2**20
GIB = 2**30
PX512 = 512 * 512

#: the HAMi slice over the level's peak (D-14)
SLICE_HEADROOM = 0.10
#: a GPU replica's host RAM with the weights on the GPU: request and limit (calibrated, module docstring)
HOST_RAM_GPU_REQUEST_MIB = 1.5 * 1024
HOST_RAM_GPU_LIMIT_MIB = 2.5 * 1024
#: the limit for SDXL or a replica serving edits
HOST_RAM_GPU_LARGE_LIMIT_MIB = 3.0 * 1024
#: host RAM when a level keeps the weights in RAM too: weights + this (provisional)
HOST_RAM_OFFLOAD_EXTRA_MIB = 2.5 * 1024
#: VRAM an edit (img2img + mask: the encoded init image and mask) adds, MiB per 512^2 (66 MiB at 1024^2)
EDIT_VRAM_MIB_PER_512SQ = 66.0 / 4.0
#: a CPU replica's process overhead beside its weights and largest CPU buffer: 130-340 MiB measured, 0.4 GiB used
CPU_PROCESS_OVERHEAD_MIB = 0.4 * 1024
#: a CPU replica's pod memory limit = its RAM rule x (1 + this)
CPU_RAM_MARGIN = 0.10
#: a DiT replica's host RAM with the weights on the GPU: request and limit (provisional, module docstring)
HOST_RAM_DIT_REQUEST_MIB = 2.0 * 1024
HOST_RAM_DIT_LIMIT_MIB = 3.5 * 1024
#: Bud spec 035 D-18: a GPU DiT replica converts its weights to q8_0 on the host too, one scratch buffer per loader
#: thread (CPU_DIT_LOAD_THREAD_MIB); sd-server defaults to the node's physical cores, so a GPU plan pins this many
GPU_DIT_LOAD_THREADS = 8

FULL, EVICT, TILED, TILED_EVICT, STREAM, STREAM_TILED = (
    "full", "evict", "tiled", "tiled+evict", "stream", "stream+tiled")
LEVELS = (FULL, EVICT, TILED, TILED_EVICT, STREAM, STREAM_TILED)
#: levels that keep the weights in host RAM as well (the larger host-RAM rule)
OFFLOAD_LEVELS = (EVICT, TILED_EVICT, STREAM, STREAM_TILED)

PROVISIONAL, CALIBRATED_RAM = "provisional", "calibrated"


@dataclass(frozen=True)
class Level:
    """One memory level for one replica (D-14)."""

    name: str
    peak_mib: float
    slice_mib: int
    max_vram_mib: float
    vae_tiling: bool
    time_factor: float
    host_mib: float
    host_basis: str
    host_request_mib: float = 0.0

    @property
    def max_vram_gib(self) -> float:
        """``--max-vram``, GiB, rounded down to 0.01 so the engine's budget never exceeds the plan's."""
        return math.floor(self.max_vram_mib / 1024.0 * 100.0) / 100.0

    @property
    def flags(self) -> List[str]:
        out = ["--max-vram", f"{self.max_vram_gib:g}"]
        if self.vae_tiling:
            out.append("--vae-tiling")
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "peak_mib": round(self.peak_mib, 1), "slice_mib": self.slice_mib,
                "max_vram_gib": self.max_vram_gib, "vae_tiling": self.vae_tiling,
                "time_factor": round(self.time_factor, 4), "host_mib": round(self.host_mib, 1),
                "host_request_mib": round(self.host_request_mib, 1), "host_basis": self.host_basis}


def pixels(width: int, height: int) -> float:
    """The image's pixels over 512^2."""
    return width * height / PX512


def unet_buffer_mib(
    family: str, cfg: float, width: int, height: int, kind: str = "cuda",
) -> Tuple[float, str]:
    """(the UNet stage's compute buffer, MiB; ``measured`` | ``derived``). Under guidance the engine batches the
    conditional and unconditional passes, so a mode measured one way is doubled or halved for the other; a family
    with no measurement takes the largest per-pixel coefficient measured; on a CPU without its own figure, the CUDA
    one times the largest CPU/CUDA ratio measured."""
    mode = "cfg" if calibration.guidance(cfg) == 2 else "nocfg"
    coeff, basis = _unet_coeff(family, mode, calibration.buffers(kind))
    if coeff is None and kind != "cuda":
        cuda = calibration.buffers("cuda")
        coeff, _ = _unet_coeff(family, mode, cuda)
        ratios = [v / cuda["unet_mib_per_512sq"][k] for k, v in calibration.buffers(kind).get(
            "unet_mib_per_512sq", {}).items() if k in cuda.get("unet_mib_per_512sq", {})]
        coeff = coeff * max(ratios) if coeff is not None and ratios else coeff
        basis = "derived"
    if coeff is None:
        raise ValueError(f"no UNet buffer is calibrated for {kind}")
    return coeff * pixels(width, height), basis


def _unet_coeff(family: str, mode: str, table: Mapping[str, Any]) -> Tuple[Optional[float], str]:
    unet = table.get("unet_mib_per_512sq") or {}
    if f"{family}/{mode}" in unet:
        return float(unet[f"{family}/{mode}"]), "measured"
    other = "nocfg" if mode == "cfg" else "cfg"
    if f"{family}/{other}" in unet:
        v = float(unet[f"{family}/{other}"])
        return (v * 2.0 if mode == "cfg" else v / 2.0), "derived"
    same_mode = [float(v) for k, v in unet.items() if k.endswith("/" + mode)]
    if same_mode:
        return max(same_mode), "derived"
    if unet:
        return max(float(v) for v in unet.values()) * (2.0 if mode == "cfg" else 1.0), "derived"
    return None, "derived"


def vae_buffer_mib(vae_kind: str, width: int, height: int, *, tiled: bool = False, kind: str = "cuda") -> float:
    """The VAE decode buffer, MiB: linear in pixels, or the constant tile buffer with ``--vae-tiling`` (never more
    than the untiled one). A model without a VAE (HiDream-O1, pixel space) decodes with no buffer."""
    if vae_kind == VAE_NONE:
        return 0.0
    table = calibration.buffers(kind)
    own = table.get("vae_mib_per_512sq") or {}
    per = own.get(vae_kind)
    if per is None:
        cuda = calibration.buffers("cuda").get("vae_mib_per_512sq") or {}
        if vae_kind not in cuda:
            raise ValueError(f"no VAE buffer is calibrated for {vae_kind}")
        per = float(cuda[vae_kind])
        if kind != "cuda":
            # another backend's VAE buffer differs from CUDA's (CPU 1664 vs 704 MiB per 512^2): the largest ratio
            ratios = [float(v) / float(cuda[k]) for k, v in own.items() if k in cuda]
            if not ratios:
                raise ValueError(f"no VAE buffer is calibrated for {kind}")
            per *= max(ratios)
    full = float(per) * pixels(width, height)
    if not tiled:
        return full
    tile = (table.get("vae_tiled_mib") or calibration.buffers("cuda").get("vae_tiled_mib") or {}).get(vae_kind)
    return min(full, float(tile)) if tile is not None else full


def stage_buffers(
    facts: DiffusionFacts, width: int, height: int, cfg: float, *, tiled: bool = False, kind: str = "cuda",
) -> Dict[str, float]:
    """Each stage's compute buffer, MiB. The text encoders' is a few MB (1.4 MB for SD1.5) and counted as 0."""
    unet, _ = unet_buffer_mib(facts.time_family, cfg, width, height, kind)
    return {ENCODE: 0.0, DENOISE: unet, DECODE: vae_buffer_mib(facts.vae_kind, width, height, tiled=tiled, kind=kind)}


_STAGES = (ENCODE, DENOISE, DECODE)
#: a record counting at least this share of the weights measured for its family and precision is the measured
#: checkpoint (Z-Image L2P's counts 81%: part of its fp32 DiT stays f32 under ``--type bf16``); a smaller one is not
SAME_FILE_SHARE = 0.75


def stage_weights_mib(facts: DiffusionFacts, stage: str) -> float:
    """A stage's weights, MiB: the record's count, or what the engine was measured holding for this family at this
    precision where that is more (``calibration.measured_weights``) and the record is that checkpoint. A bundled file (SD3.5 Large, HiDream-O1: one
    ``model`` component whose encoders and VAE the record counts as the denoiser) takes the measured split, scaled up
    to the file's own total where that is larger."""
    measured = calibration.measured_weights(facts.time_family, facts.precision)
    record = {st: facts.stage_weights_mib(st) for st in _STAGES}
    if sum(record.values()) < SAME_FILE_SHARE * sum(measured.values()):
        return record[stage]                       # a smaller checkpoint of the family than the one measured
    if any(measured.get(st, 0.0) > 0.0 and record[st] == 0.0 for st in _STAGES):
        total = sum(measured.values())
        return measured.get(stage, 0.0) * max(1.0, sum(record.values()) / total) if total else record[stage]
    return max(record[stage], measured.get(stage, 0.0))


def weights_mib(facts: DiffusionFacts) -> float:
    """Every stage's weights, MiB (``stage_weights_mib``)."""
    return sum(stage_weights_mib(facts, stage) for stage in _STAGES)


def peak_vram_mib(facts: DiffusionFacts, width: int, height: int, cfg: float, ctx_mib: float,
                  *, tiled: bool = False) -> float:
    """The full level: every weight resident, the largest stage buffer, the context."""
    bufs = stage_buffers(facts, width, height, cfg, tiled=tiled)
    return weights_mib(facts) + max(bufs.values()) + ctx_mib


def evicted_peak_mib(facts: DiffusionFacts, width: int, height: int, cfg: float, ctx_mib: float,
                     *, tiled: bool = False) -> float:
    """Weights evicted between stages: the busiest stage's own weights and buffer, plus the context (SD1.5 1024^2
    on the L40S: VAE 160 + 2,816 + 373 = 3,349 MiB, measured 3,349). A DiT keeps its DiT and VAE resident and evicts
    only the text encoders (module docstring)."""
    bufs = stage_buffers(facts, width, height, cfg, tiled=tiled)
    if facts.dit:
        resident = (stage_weights_mib(facts, DENOISE) + stage_weights_mib(facts, DECODE)
                    + max(bufs[DENOISE], bufs[DECODE]))
        return max(stage_weights_mib(facts, ENCODE) + bufs[ENCODE], resident) + ctx_mib
    return max(stage_weights_mib(facts, stage) + bufs[stage] for stage in bufs) + ctx_mib


def stream_peak_mib(facts: DiffusionFacts, width: int, height: int, cfg: float, ctx_mib: float,
                    *, tiled: bool = False, device_class: str = "") -> float:
    """Weights streamed layer by layer: the largest buffer, the resident set measured while streaming (SDXL 1024^2 on
    the RTX 3050: 616 MiB), the context. A DiT keeps its measured share of the DiT and its VAE (module docstring)."""
    bufs = stage_buffers(facts, width, height, cfg, tiled=tiled)
    if facts.dit:
        share = calibration.stream_resident_share(device_class, facts.time_family)
        resident = share * stage_weights_mib(facts, DENOISE) + stage_weights_mib(facts, DECODE)
        return max(bufs.values()) + resident + ctx_mib
    return max(bufs.values()) + calibration.stream_resident_mib() + ctx_mib


def slice_mib(peak_mib: float) -> int:
    """The HAMi slice: the level's peak plus 10%, whole MiB."""
    return int(math.ceil(peak_mib * (1.0 + SLICE_HEADROOM)))


def host_memory_mib(facts: DiffusionFacts, level: str, *, edits: bool = False) -> Tuple[float, float, str]:
    """(the GPU replica's pod memory request, its limit, MiB; ``calibrated`` | ``provisional``)."""
    w = facts.weights_mib
    load = CPU_DIT_LOAD_THREAD_MIB * GPU_DIT_LOAD_THREADS if facts.dit else 0.0
    if level in OFFLOAD_LEVELS:
        return w + HOST_RAM_GPU_REQUEST_MIB + load, w + HOST_RAM_OFFLOAD_EXTRA_MIB + load, PROVISIONAL
    if facts.dit:
        return HOST_RAM_DIT_REQUEST_MIB + load, HOST_RAM_DIT_LIMIT_MIB + load, PROVISIONAL
    large = edits or facts.family == "sdxl"
    return (HOST_RAM_GPU_REQUEST_MIB, HOST_RAM_GPU_LARGE_LIMIT_MIB if large else HOST_RAM_GPU_LIMIT_MIB,
            CALIBRATED_RAM)


#: Bud spec 035 D-18: a DiT's CPU process holds ~23 MiB more per thread (FLUX.1-schnell on a Xeon 6767P, idle anon
#: over the weights: 209 MiB at 8 threads, 590 at 16, 738 at 32); the UNet runs' constant overhead does not show it
CPU_DIT_THREAD_MIB = 23.0
#: Bud spec 035 D-18 follow-up: while sd-server converts a DiT's diffusers weights to q8_0 each loader thread holds a
#: scratch (FLUX.1-schnell, Xeon 6767P, anon peak over the weights at load: 1,260 MiB at 8 threads, 2,395 at 16,
#: 4,374 at 32). The first product deploy, sized by the serving rule alone, was killed at load (2026-12-10).
CPU_DIT_LOAD_THREAD_MIB = 130.0


def cpu_ram_rule_mib(
    facts: DiffusionFacts, width: int, height: int, cfg: float, *, threads: Optional[int] = None,
) -> float:
    """A CPU replica's resident RAM, MiB: weights + the largest CPU stage buffer + the process overhead (a DiT's
    grows with its threads), or for a DiT its load peak if larger (weights + the overhead + each loader thread's
    conversion scratch)."""
    bufs = stage_buffers(facts, width, height, cfg, kind="cpu")
    per_thread = CPU_DIT_THREAD_MIB * threads if facts.dit and threads else 0.0
    serving = facts.weights_mib + max(bufs.values()) + CPU_PROCESS_OVERHEAD_MIB + per_thread
    if not (facts.dit and threads):
        return serving
    loading = facts.weights_mib + CPU_PROCESS_OVERHEAD_MIB + CPU_DIT_LOAD_THREAD_MIB * threads
    return max(serving, loading)


def cpu_memory_mib(
    facts: DiffusionFacts, width: int, height: int, cfg: float, *, threads: Optional[int] = None,
) -> Tuple[float, str]:
    """(a CPU replica's pod memory limit, MiB, ``calibrated``): the RAM rule + 10% (module docstring)."""
    rule = cpu_ram_rule_mib(facts, width, height, cfg, threads=threads)
    return math.ceil(rule * (1 + CPU_RAM_MARGIN)), CALIBRATED_RAM


def levels(
    facts: DiffusionFacts, width: int, height: int, cfg: float, *, ctx_mib: float, device_class: str,
    edits: bool = False,
) -> List[Level]:
    """Every GPU memory level for one replica, cheapest in time first; ``edits`` adds the edit inputs' VRAM."""
    extra = EDIT_VRAM_MIB_PER_512SQ * pixels(width, height) if edits else 0.0
    out = []
    for name in LEVELS:
        tiled = name in (TILED, TILED_EVICT, STREAM_TILED)
        if name in (FULL, TILED):
            peak = peak_vram_mib(facts, width, height, cfg, ctx_mib, tiled=tiled)
        elif name in (EVICT, TILED_EVICT):
            peak = evicted_peak_mib(facts, width, height, cfg, ctx_mib, tiled=tiled)
        else:
            peak = stream_peak_mib(facts, width, height, cfg, ctx_mib, tiled=tiled, device_class=device_class)
        peak += extra
        sl = slice_mib(peak)
        budget = peak - ctx_mib if name in (STREAM, STREAM_TILED) else sl - ctx_mib
        request, host, basis = host_memory_mib(facts, name, edits=edits)
        factor = calibration.level_factor(device_class, facts.time_family, name)
        out.append(Level(name, peak, sl, budget, tiled, factor, host, basis, request))
    # a level is worth offering only when it needs less than every faster one
    kept: List[Level] = []
    for lv in sorted(out, key=lambda lv: (lv.time_factor, LEVELS.index(lv.name))):
        if all(lv.peak_mib < k.peak_mib for k in kept):
            kept.append(lv)
    return kept
