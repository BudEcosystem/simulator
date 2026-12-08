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

Host RAM (the pod's memory limit) is **provisional** until the memory-under-load runs are in: ``weights + 2 GiB``
when the weights stay on the GPU (measured cgroup peaks 1.2-6.3 GiB), ``1.6 x weights + 1 GiB`` when a level keeps
them in RAM as well (SDXL streaming peaked at 10.4 GiB, 1.57 x its weights).

A CPU replica's RAM is **calibrated** (Xeon 6767P, master-vulkan CPU backend, 2026-12-08, six configs):
``weights + max(CPU UNet buffer, CPU VAE buffer) + 0.4 GiB``, and the pod limit is that + 10%. The CPU compute
buffers are the CPU backend's own (VAE 1664 MiB per 512^2, not CUDA's 704). Measured anonymous peaks sit 64-339 MiB
under the rule (SD-Turbo q8 512^2 3,793; 1024^2 8,850; SD1.5 512^2 3,906; 1024^2 8,968; SDXL 1024^2 13,618 MiB),
including four concurrent clients (<= 110 MiB more) and two images per call (<= 70 MiB more); 4 vs 16 threads made
no difference. The page cache of the model file (up to ~1.9 GiB) is extra and reclaimable, so it is not counted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import calibration
from .families import DECODE, DENOISE, ENCODE, DiffusionFacts

MIB = 2**20
GIB = 2**30
PX512 = 512 * 512

#: the HAMi slice over the level's peak (D-14)
SLICE_HEADROOM = 0.10
#: host RAM when the weights stay on the GPU: weights + this (provisional)
HOST_RAM_GPU_EXTRA_MIB = 2048.0
#: host RAM when a level keeps the weights in RAM too: this x weights + HOST_RAM_OFFLOAD_EXTRA_MIB (provisional)
HOST_RAM_OFFLOAD_FACTOR = 1.6
HOST_RAM_OFFLOAD_EXTRA_MIB = 1024.0
#: a CPU replica's process overhead beside its weights and largest CPU buffer: 130-340 MiB measured, 0.4 GiB used
CPU_PROCESS_OVERHEAD_MIB = 0.4 * 1024
#: a CPU replica's pod memory limit = its RAM rule x (1 + this)
CPU_RAM_MARGIN = 0.10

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
                "host_basis": self.host_basis}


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
    than the untiled one)."""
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
    unet, _ = unet_buffer_mib(facts.family, cfg, width, height, kind)
    return {ENCODE: 0.0, DENOISE: unet, DECODE: vae_buffer_mib(facts.vae_kind, width, height, tiled=tiled, kind=kind)}


def peak_vram_mib(facts: DiffusionFacts, width: int, height: int, cfg: float, ctx_mib: float,
                  *, tiled: bool = False) -> float:
    """The full level: every weight resident, the largest stage buffer, the context."""
    bufs = stage_buffers(facts, width, height, cfg, tiled=tiled)
    return facts.weights_mib + max(bufs.values()) + ctx_mib


def evicted_peak_mib(facts: DiffusionFacts, width: int, height: int, cfg: float, ctx_mib: float,
                     *, tiled: bool = False) -> float:
    """Weights evicted between stages: the busiest stage's own weights and buffer, plus the context (SD1.5 1024^2
    on the L40S: VAE 160 + 2,816 + 373 = 3,349 MiB, measured 3,349)."""
    bufs = stage_buffers(facts, width, height, cfg, tiled=tiled)
    return max(facts.stage_weights_mib(stage) + bufs[stage] for stage in bufs) + ctx_mib


def stream_peak_mib(facts: DiffusionFacts, width: int, height: int, cfg: float, ctx_mib: float,
                    *, tiled: bool = False) -> float:
    """Weights streamed layer by layer: the largest buffer, the resident set measured while streaming (SDXL 1024^2 on
    the RTX 3050: 616 MiB), the context."""
    bufs = stage_buffers(facts, width, height, cfg, tiled=tiled)
    return max(bufs.values()) + calibration.stream_resident_mib() + ctx_mib


def slice_mib(peak_mib: float) -> int:
    """The HAMi slice: the level's peak plus 10%, whole MiB."""
    return int(math.ceil(peak_mib * (1.0 + SLICE_HEADROOM)))


def host_memory_mib(facts: DiffusionFacts, level: str) -> Tuple[float, str]:
    """(the GPU replica's pod memory limit, MiB, ``provisional``)."""
    w = facts.weights_mib
    if level in OFFLOAD_LEVELS:
        return HOST_RAM_OFFLOAD_FACTOR * w + HOST_RAM_OFFLOAD_EXTRA_MIB, PROVISIONAL
    return w + HOST_RAM_GPU_EXTRA_MIB, PROVISIONAL


def cpu_ram_rule_mib(facts: DiffusionFacts, width: int, height: int, cfg: float) -> float:
    """A CPU replica's resident RAM, MiB: weights + the largest CPU stage buffer + the process overhead."""
    bufs = stage_buffers(facts, width, height, cfg, kind="cpu")
    return facts.weights_mib + max(bufs.values()) + CPU_PROCESS_OVERHEAD_MIB


def cpu_memory_mib(facts: DiffusionFacts, width: int, height: int, cfg: float) -> Tuple[float, str]:
    """(a CPU replica's pod memory limit, MiB, ``calibrated``): the RAM rule + 10% (module docstring)."""
    return math.ceil(cpu_ram_rule_mib(facts, width, height, cfg) * (1 + CPU_RAM_MARGIN)), CALIBRATED_RAM


def levels(
    facts: DiffusionFacts, width: int, height: int, cfg: float, *, ctx_mib: float, device_class: str,
) -> List[Level]:
    """Every GPU memory level for one replica, cheapest in time first."""
    out = []
    for name in LEVELS:
        tiled = name in (TILED, TILED_EVICT, STREAM_TILED)
        if name in (FULL, TILED):
            peak = peak_vram_mib(facts, width, height, cfg, ctx_mib, tiled=tiled)
        elif name in (EVICT, TILED_EVICT):
            peak = evicted_peak_mib(facts, width, height, cfg, ctx_mib, tiled=tiled)
        else:
            peak = stream_peak_mib(facts, width, height, cfg, ctx_mib, tiled=tiled)
        sl = slice_mib(peak)
        budget = peak - ctx_mib if name in (STREAM, STREAM_TILED) else sl - ctx_mib
        host, basis = host_memory_mib(facts, name)
        factor = calibration.level_factor(device_class, facts.family, name)
        out.append(Level(name, peak, sl, budget, tiled, factor, host, basis))
    # a level is worth offering only when it needs less than every faster one
    kept: List[Level] = []
    for lv in sorted(out, key=lambda lv: (lv.time_factor, LEVELS.index(lv.name))):
        if all(lv.peak_mib < k.peak_mib for k in kept):
            kept.append(lv)
    return kept
