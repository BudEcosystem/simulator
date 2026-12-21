"""Measured sd-server time and memory per device class, family and precision (Bud spec 035 FRD §5.5.1, D-11).

``calibration.json`` is written by ``tools/diffusion_calibration.py`` from engine runs kept under
``tools/data/diffusion_runtime_runs/<engine sha>/<device>/<config>/``. An entry holds, for one (device class, family,
precision) and on a CPU one thread count:

    t_image = t_encode + steps x g x a x^b + d x^e        x = W x H / 512^2, g = 2 when cfg > 1

with the points it was fit on (a point the workload matches exactly is used as measured), the two-processes-per-GPU
measurements (D-13) and the closed-loop sweeps. Device-level figures (the context term, the budget levels' time
factors) and the device-independent buffer coefficients sit beside the entries.

A device class is a GPU's hardware-table name or a CPU's model, as in ``decision_runtime``. Lookup, most specific
first, with the same marking as ``decision_runtime`` (FRD §5.5.1):

1. this device class, family and precision (on a CPU, thread count) -> ``calibrated``; this device class and family
   in another precision -> ``estimated`` (x 1/0.8);
2. another device class of the same GPU architecture or CPU instruction set, this family and precision ->
   ``same-architecture``, its times carried by the two devices' peak rates (``carry``, ``cpu_carry``);
3. anything measured on the device type, this family and precision first, then this family, else any family ->
   ``estimated``: carried from the measured device nearest in peak rate, its times divided by 0.8 (DM4's safety
   factor).

Every device is sized, not only the three measured (CUDA GPUs, CPUs). A GPU or accelerator of another vendor (ROCm,
Intel XPU, Gaudi, TPU, other ASICs) is ``estimated`` from the measured CUDA GPUs by its hardware-table peak rate; a
device whose peak rate is not known takes the slowest measured GPU's times. ``engine_backend`` says which sd.cpp
backend would run it (None: sd.cpp has none for it), and only CUDA GPUs and CPUs run Bud's IG1 images today, so only
their plans are ``deployable``.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..decision_runtime import calibration as _dcal
from ..decision_runtime.precision import CPU, CUDA, cpu_isa, device_kind
from .families import is_dit

_PATH = os.path.join(os.path.dirname(__file__), "calibration.json")
#: what an estimate keeps of the measured speed (DM4's lowest-efficiency x 0.8)
ESTIMATE_FACTOR = 0.8
CALIBRATED, SAME_ARCHITECTURE, ESTIMATED = "calibrated", "same-architecture", "estimated"
PX512 = 512 * 512


@lru_cache(maxsize=4)
def load(path: str = _PATH) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def engines(path: str = _PATH) -> List[str]:
    """The engine revisions the calibration was read from, most trusted first."""
    return list(load(path).get("engines") or [])


def guidance(cfg: float) -> int:
    """Denoiser evaluations per step: 2 under classifier-free guidance (cfg > 1), else 1."""
    return 2 if float(cfg) > 1.0 else 1


@dataclass(frozen=True)
class TimeModel:
    """One entry as it applies to the device being sized: its times multiplied by ``scale``."""

    key: str
    device_class: str
    device_type: str
    family: str
    precision: str
    threads: Optional[int]
    t_encode_s: float
    eval_a: float
    eval_b: float
    decode_a: float
    decode_b: float
    points: Tuple[Mapping[str, Any], ...]
    basis: str
    scale: float = 1.0
    two_per_gpu: Mapping[str, Any] = field(default_factory=dict)
    closed_loop: Mapping[str, Any] = field(default_factory=dict)
    engines: Tuple[str, ...] = ()

    def model_s(self, width: int, height: int, steps: int, cfg: float) -> float:
        """The fitted model's full-level time per image, seconds, on this device."""
        x = width * height / PX512
        t = self.t_encode_s + steps * guidance(cfg) * self.eval_a * x**self.eval_b + self.decode_a * x**self.decode_b
        return t * self.scale

    def step_s(self, width: int, height: int, cfg: float) -> float:
        """One denoising step's time, seconds, on this device: the part of ``model_s`` that grows with ``steps``
        (the text encode and the VAE decode are paid once per image)."""
        x = width * height / PX512
        return guidance(cfg) * self.eval_a * x**self.eval_b * self.scale

    def decode_s(self, width: int, height: int) -> float:
        """The VAE decode's time, seconds, on this device: the part of ``model_s`` the decoder pays once per image."""
        x = width * height / PX512
        return self.decode_a * x**self.decode_b * self.scale

    def measured_s(self, width: int, height: int, steps: int, cfg: float) -> Optional[float]:
        """The full-level time measured at exactly this configuration on the entry's device, if there is one."""
        if self.basis != CALIBRATED or self.scale != 1.0:
            return None
        hits = [p for p in self.points
                if (p["width"], p["height"], p["steps"]) == (width, height, steps)
                and guidance(p["cfg"]) == guidance(cfg)]
        full = [p for p in hits if p.get("level") == "full"] or hits
        return float(full[0]["t_full_s"]) if full else None

    def t_full(self, width: int, height: int, steps: int, cfg: float) -> Tuple[float, str]:
        """(seconds per image at the full level, ``measured`` | ``model``)."""
        m = self.measured_s(width, height, steps, cfg)
        if m is not None:
            return m, "measured"
        return self.model_s(width, height, steps, cfg), "model"

    def shared(self, width: int, height: int) -> Optional[Mapping[str, Any]]:
        """D-13: the two-processes-per-GPU measurement at this size, only where it was measured on this device."""
        if self.basis != CALIBRATED or self.scale != 1.0:
            return None
        return (self.two_per_gpu or {}).get(f"{width}x{height}")


def _model(key: str, e: Mapping[str, Any], basis: str, scale: float = 1.0) -> TimeModel:
    return TimeModel(
        key=key, device_class=e["device_class"], device_type=e["device_type"], family=e["family"],
        precision=e["precision"], threads=e.get("threads"), t_encode_s=float(e.get("t_encode_s") or 0.0),
        eval_a=float(e["eval"]["a"]), eval_b=float(e["eval"]["b"]), decode_a=float(e["decode"]["a"]),
        decode_b=float(e["decode"]["b"]), points=tuple(e.get("points") or ()), basis=basis, scale=scale,
        two_per_gpu=e.get("two_per_gpu") or {}, closed_loop=e.get("closed_loop") or {},
        engines=tuple(e.get("engines") or ()),
    )


#: a GPU or accelerator other than NVIDIA's: sized from the CUDA measurements, by peak rate
ACCELERATOR = "accelerator"
#: the device types Bud's IG1 sd-server images are built for (FRD §5.5.1)
DEPLOYABLE = (CUDA, CPU)


def device_type(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]] = None) -> str:
    """``cuda`` | ``cpu`` | ``accelerator`` (every other GPU or accelerator)."""
    return device_kind(device, hardware) or ACCELERATOR


def engine_backend(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """The sd.cpp (ggml) backend that would run on the device: ``cuda``, ``cpu``, ``rocm``, ``sycl``, ``metal``,
    ``vulkan``; None for a device ggml has no backend for (TPU, Gaudi, Inferentia, wafer-scale and dataflow ASICs)."""
    kind = device_type(device, hardware)
    if kind != ACCELERATOR:
        return kind
    reported = str(device.get("type") or device.get("device_type") or "").lower()
    vendor = str((hardware or {}).get("manufacturer") or device.get("manufacturer") or "").lower()
    hw_type = str((hardware or {}).get("type") or "").lower()
    name = " ".join(str(x or "") for x in (device.get("name"), (hardware or {}).get("name"))).lower()
    if reported in ("rocm", "hip") or (vendor == "amd" and hw_type == "gpu"):
        return "rocm"
    if reported in ("metal", "mps") or vendor == "apple":
        return "metal"
    if reported == "vulkan":
        return "vulkan"
    if reported in ("xpu", "sycl") or (vendor == "intel" and hw_type == "gpu" and "gaudi" not in name):
        return "sycl"
    return None


def device_class(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]]) -> str:
    return _dcal.device_class(device, hardware)


def architecture(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]]) -> str:
    return _dcal.architecture(device, hardware)


def _same_class(a: str, b: str) -> bool:
    return _dcal.canonical_class(a) == _dcal.canonical_class(b)


def peak_tflops(hardware: Optional[Mapping[str, Any]]) -> Optional[float]:
    try:
        value = float((hardware or {}).get("Flops") or 0.0)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def carry(ref_flops: Optional[float], here_flops: Optional[float], path: str = _PATH) -> Optional[float]:
    """The factor a reference GPU's times take on another GPU: ``(peak_ref / peak_here)^alpha``, with the measured
    ``alpha`` that predicts the slower time (the smaller one towards a faster GPU, the larger towards a slower)."""
    if not ref_flops or not here_flops:
        return None
    ratio = ref_flops / here_flops
    alpha = load(path).get("flops_exponent") or {"min": 1.0, "max": 1.0}
    return ratio ** (float(alpha["min"]) if ratio < 1.0 else float(alpha["max"]))


#: multiply-adds a core issues per cycle on the vector units ggml's CPU kernels use (float32 lanes x 2 FMA ports):
#: AMX is not counted (ggml takes it for a few quantised types only), so an AMX Xeon counts as AVX-512
_CPU_LANES = {"amx": 32.0, "avx512": 32.0, "avx2": 16.0}


def cpu_carry(ref_architecture: str, device: Mapping[str, Any]) -> float:
    """The factor a measured CPU's times take on another CPU at the same thread count: the ratio of their per-core
    vector rates, at the same clock (``decision_runtime``'s nominal-clock assumption). A wider CPU is not credited
    with more speed than the measured one (the factor stays at least 1): ggml's speed-up with vector width has not
    been measured."""
    ref = _CPU_LANES.get(ref_architecture.removeprefix("cpu-"), _CPU_LANES["avx2"])
    here = _CPU_LANES.get(cpu_isa(device), _CPU_LANES["avx2"])
    return max(ref / here, 1.0)


def has_cpu_runs(family: str, *, path: str = _PATH) -> bool:
    """Whether any CPU entry was measured for ``family`` (a DiT plans on a CPU only then, spec 035 D-18)."""
    return any(e["device_type"] == CPU and e["family"] == family for e in load(path).get("entries", {}).values())


def thread_options(
    device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]], family: str, *, path: str = _PATH,
) -> List[int]:
    """The CPU thread counts measured for the family on this CPU class, else on its instruction set, else anywhere;
    every measured count when the family has none."""
    entries = [e for e in load(path).get("entries", {}).values() if e["device_type"] == CPU and e.get("threads")]
    dclass, arch = device_class(device, hardware), architecture(device, hardware)
    for pick in (
        lambda e: _same_class(e["device_class"], dclass) and e["family"] == family,
        lambda e: e["architecture"] == arch and e["family"] == family,
        lambda e: e["family"] == family,
        lambda e: True,
    ):
        found = sorted({int(e["threads"]) for e in entries if pick(e)})
        if found:
            return found
    return []


def lookup(
    device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]], family: str, precision: str,
    *, threads: Optional[int] = None, path: str = _PATH, width: int = 512, height: int = 512, steps: int = 20,
    cfg: float = 7.0,
) -> Tuple[Optional[TimeModel], str]:
    """(time model, why) for the device; the model is None when nothing measured applies (the reason says why).
    ``width`` ... ``cfg`` choose the slowest candidate where the lookup has to pick one (steps 2 and 3)."""
    kind = device_type(device, hardware)
    entries = load(path).get("entries", {})
    dclass, arch = device_class(device, hardware), architecture(device, hardware)
    measured_kind = CUDA if kind == ACCELERATOR else kind          # another vendor's device carries the CUDA GPUs
    mine = {k: e for k, e in entries.items() if e["device_type"] == measured_kind
            and (kind != CPU or threads is None or int(e.get("threads") or 0) == int(threads))}
    here = {k: e for k, e in mine.items() if _same_class(e["device_class"], dclass)}
    exact = [k for k, e in here.items() if e["family"] == family and e["precision"] == precision]
    if exact:
        return _model(exact[0], entries[exact[0]], CALIBRATED), ""
    other_precision = sorted(k for k, e in here.items() if e["family"] == family)
    if other_precision:
        # another precision of the family on this device: a different kernel mix (f32 GEMMs, dequantisation), so it
        # is an estimate, not a calibration
        return _model(other_precision[0], entries[other_precision[0]], ESTIMATED, 1.0 / ESTIMATE_FACTOR), ""

    here_flops = peak_tflops(hardware)

    def scaled(k: str, e: Mapping[str, Any], basis: str, factor: float = 1.0) -> Optional[TimeModel]:
        if kind == CPU:
            return _model(k, e, basis, factor * cpu_carry(e["architecture"], device))
        if here_flops is None:                         # peak rate unknown: the measured GPU's times, uncredited
            return _model(k, e, basis, factor)
        s = carry(e.get("flops"), here_flops, path)
        return None if s is None else _model(k, e, basis, s * factor)

    def slowest(cands: Dict[str, Mapping[str, Any]], basis: str, factor: float = 1.0) -> Optional[TimeModel]:
        """The candidate carried the shortest way: on a GPU, the measured GPU nearest in peak rate (the carry exponent
        is least uncertain there; the slowest carry put an H100 behind the measured L40S); ties, and CPUs, take the
        slowest prediction."""
        models = [(m, e) for m, e in ((scaled(k, e, basis, factor), e) for k, e in sorted(cands.items()))
                  if m is not None]
        if not models:
            return None

        def distance(e: Mapping[str, Any]) -> float:
            if kind == CPU or not e.get("flops") or not here_flops:
                return 0.0
            return round(abs(math.log(float(e["flops"]) / here_flops)), 6)

        return min(models, key=lambda me: (distance(me[1]), -me[0].model_s(width, height, steps, cfg)))[0]

    if kind != ACCELERATOR:                            # another vendor's architecture never matches a CUDA one
        arch_kin = {k: e for k, e in mine.items()
                    if e["architecture"] == arch and e["family"] == family and e["precision"] == precision}
        found = slowest(arch_kin, SAME_ARCHITECTURE)
        if found:
            return found, ""
    for cands in ({k: e for k, e in mine.items() if e["family"] == family and e["precision"] == precision},
                  {k: e for k, e in mine.items() if e["family"] == family}, mine):
        found = slowest(cands, ESTIMATED, 1.0 / ESTIMATE_FACTOR)
        if found:
            return found, ""
    return None, f"nothing is measured on a {measured_kind.upper()} device for sd-server yet"


# --------------------------------------------------------------------------------------------------------------------
# Device-level figures
# --------------------------------------------------------------------------------------------------------------------

def ctx_mib(device_class_name: str, kind: str, path: str = _PATH) -> Tuple[float, bool]:
    """(the device's context term, MiB; whether it was measured on this class). A GPU never measured takes the
    largest context measured on any GPU; a CPU has none (its process overhead is in the RAM term)."""
    if kind == CPU:
        return 0.0, True
    devices = load(path).get("devices", {})
    for name, d in devices.items():
        if _same_class(name, device_class_name) and d.get("ctx_mib") is not None:
            return float(d["ctx_mib"]), True
    seen = [float(d["ctx_mib"]) for d in devices.values() if d.get("ctx_mib") is not None]
    return (max(seen) if seen else 0.0), False


def level_factor(device_class_name: str, family: str, level: str, path: str = _PATH) -> float:
    """A memory level's time factor (D-14): this device and family's, else this device's largest over families of the
    same kind (UNet or DiT), else the largest of that kind measured anywhere (``level_factors`` /
    ``level_factors_dit``). A combined level (``tiled+evict``) multiplies its parts."""
    if level == "full":
        return 1.0
    if "+" in level:
        out = 1.0
        for part in level.split("+"):
            out *= level_factor(device_class_name, family, part, path)
        return out
    data = load(path)
    for name, d in (data.get("devices") or {}).items():
        if _same_class(name, device_class_name):
            mine = (d.get("level_factors") or {}).get(level) or {}
            if family in mine:
                return float(mine[family])
            kin = [float(v) for f, v in mine.items() if is_dit(f) == is_dit(family)]
            if kin:
                return max(kin)
    key = "level_factors_dit" if is_dit(family) else "level_factors"
    return float((data.get(key) or {}).get(level, 1.0))


#: the engine's ``load_<stage>`` names -> the memory model's stages (``encode`` | ``denoise`` | ``decode``)
_LOAD_STAGES = {"text_encoder": "encode", "dit": "denoise", "unet": "denoise", "vae": "decode"}


def measured_weights(family: str, precision: str, path: str = _PATH) -> Dict[str, float]:
    """The weights the engine reported holding for this family at this precision, MiB per stage (``weights_mib``);
    empty where it was not measured. The engine can hold more than the file's tensors count: Z-Image L2P's fp32 DiT
    loaded with ``--type bf16`` keeps part of it at f32 (11,765 MiB held, 8,166 counted at bf16)."""
    got = (load(path).get("weights_mib") or {}).get(f"{family}/{precision}") or {}
    out: Dict[str, float] = {}
    for name, mib in got.items():
        stage = _LOAD_STAGES.get(name)
        if stage:
            out[stage] = out.get(stage, 0.0) + float(mib)
    return out


def buffers(kind: str, path: str = _PATH) -> Mapping[str, Any]:
    """The buffer coefficients measured on the device type (``cuda`` | ``cpu``)."""
    return (load(path).get("buffers") or {}).get(kind) or {}


def stream_resident_mib(path: str = _PATH) -> float:
    return float(load(path).get("stream_resident_mib") or 0.0)


def stream_resident_share(device_class_name: str, family: str, path: str = _PATH) -> float:
    """The share of a DiT's weights a streaming replica keeps on the GPU, as measured (IG3: FLUX.1 0.33, FLUX.2 0.51,
    Qwen Image 0.70): this device and family's, else the largest measured (the most memory, so never low; the
    level's time factor was measured at that share, not below it)."""
    shares = []
    for name, d in (load(path).get("devices") or {}).items():
        mine = d.get("stream_resident_share") or {}
        if _same_class(name, device_class_name) and family in mine:
            return float(mine[family])
        shares += [float(v) for v in mine.values()]
    return max(shares) if shares else 1.0


def round_up(value: float, step: float) -> float:
    return math.ceil(value / step) * step
