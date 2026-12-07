"""Measured efficiency of Bud-Decision-Runtime per device, precision and family (Bud spec 031 D-45, C10.1).

``calibration.json`` is written by ``tools/decision_calibration.py`` from the runtime's decision benchmark
(``engine/bench/decision_bench/baselines/*.json``). An entry's ``eff`` is the share of the device's peak multiply rate
the runtime reached at saturation: measured tokens/s x FLOPs per token / peak FLOP/s. Sizing another workload on the
same device scales the measured throughput by the workload's FLOPs per token, so the entry carries over to other row
lengths and, through the device's own peak, to devices never measured.

A device class is a GPU's hardware-table name or a CPU's model (``cpu-xeon-6767p``): only the part measured is
``calibrated``. Lookup, most specific first (FRD §5.16.3):

1. the exact device class and precision: the family, else the lowest of its kind (``calibrated``);
2. the same vendor architecture (an Ampere entry for an A10) or CPU instruction set (``same-architecture``), again
   the family, else the lowest of its kind;
3. the lowest efficiency measured on that device type in that precision, then in any precision, x 0.8 (``estimated``);
   only here does an encoder's entry stand in for a decoder or the other way round.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping, Optional, Tuple

from .precision import CPU, FLOAT32, compute_capability, cpu_isa, device_kind, is_cpu

_PATH = os.path.join(os.path.dirname(__file__), "calibration.json")
#: what an estimate keeps of the lowest efficiency measured
ESTIMATE_FACTOR = 0.8
#: the nominal all-core clock a CPU's peak is computed at. A calibrated entry was measured against the same figure, so
#: on the CPU model it was measured on the figure cancels out; on any other CPU (``same-architecture`` or
#: ``estimated``) the plan assumes that CPU sustains the measured one's clock, which a laptop's turbo overstates
CPU_NOMINAL_GHZ = 2.0
#: multiply FLOPs per cycle per core: AMX bfloat16 tiles, AVX-512 (two FMA ports) and AVX2 float32
#: AVX-512 BF16's vdpbf16ps does two bfloat16 products per float32 lane, so twice the float32 rate
_CPU_FLOPS_PER_CYCLE = {("amx", "mixed16"): 1024.0, ("avx512", "mixed16"): 128.0, "avx512": 64.0, "avx2": 32.0}


def _per_cycle(isa: str, precision: str) -> float:
    return _CPU_FLOPS_PER_CYCLE.get((isa, precision)) or _CPU_FLOPS_PER_CYCLE["avx512" if isa != "avx2" else "avx2"]
#: float32 (no TF32) over the dense 16-bit tensor rate the hardware table holds, by compute capability: the
#: data-center dies keep far fewer float32 lanes per tensor FLOP than the GA10x / AD10x parts (0.25).
#: V100 15.7 of 125, T4 8.1 of 65, A100 19.5 of 312, H100 SXM 67 of 989.5, B200 80 of 2250 TFLOPS.
_FP32_SHARE_BY_CC = {7.0: 15.7 / 125, 7.5: 8.1 / 65, 8.0: 19.5 / 312, 9.0: 67 / 989.5, 10.0: 80 / 2250}
_FP32_SHARE_BY_ARCH = {"VOLTA": _FP32_SHARE_BY_CC[7.0], "HOPPER": _FP32_SHARE_BY_CC[9.0]}
#: GA10x / AD10x (RTX 3090 35.6 of 142, L40S 91.6 of 362) and a card without tensor cores (its float16 is 2x)
_FP32_SHARE_TENSOR, _FP32_SHARE_NO_TENSOR = 0.25, 0.5
#: words a CPU's name carries that do not tell one model from another
_CPU_NOISE = re.compile(r"\(r\)|\(tm\)|@.*$|\b\d+(st|nd|rd|th)\s+gen\b|\b(intel|amd|cpu|processor|\d+-core)\b")

CALIBRATED, SAME_ARCHITECTURE, ESTIMATED = "calibrated", "same-architecture", "estimated"
#: DM5 (FRD §5.18.6 step 7): another model of the same backbone kind measured on this device class
SAME_BACKBONE = "same-backbone"


@dataclass(frozen=True)
class Entry:
    key: str                       # "<device class>/<precision>/<family>"
    device_class: str
    device_type: str               # "cuda" | "cpu"
    architecture: str
    precision: str
    family: str
    kind: str
    eff: float
    t_pass_min_ms: float
    act_bytes_per_token: Optional[float]
    context_bytes: Optional[float]
    threads: Optional[int]
    runtime: str
    source: str
    model: str = ""                # DM5: the repository measured, when the entry is a model's own
    backbone: str = ""             # DM5: the backbone kind (``qwen3_5``, ``modernbert``, ...)
    cost_basis: str = "flops"      # DM5: what ``eff`` divides: FLOPs, or the layer-width work (FRD §5.18.6 step 9)


@lru_cache(maxsize=4)
def load(path: str = _PATH) -> Tuple[Entry, ...]:
    with open(path) as f:
        raw = json.load(f)
    entries = []
    for key, e in (raw.get("entries") or {}).items():
        entries.append(Entry(
            key=key, device_class=e["device_class"], device_type=e["device_type"], architecture=e["architecture"],
            precision=e["precision"], family=e["family"], kind=e["kind"], eff=float(e["eff"]),
            t_pass_min_ms=float(e["t_pass_min_ms"]), act_bytes_per_token=e.get("act_bytes_per_token"),
            context_bytes=e.get("context_bytes"), threads=e.get("threads"), runtime=str(e.get("runtime") or ""),
            source=str(e.get("source") or ""), model=str(e.get("model") or ""), backbone=str(e.get("backbone") or ""),
            cost_basis=str(e.get("cost_basis") or "flops"),
        ))
    return tuple(entries)


def runtime_version(path: str = _PATH) -> str:
    """The newest runtime release the calibration was measured on."""
    versions = sorted({e.runtime for e in load(path) if e.runtime}, key=_version_key)
    return versions[-1] if versions else ""


def _version_key(v: str) -> Tuple[int, ...]:
    out = []
    for part in v.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits or 0))
    return tuple(out)


def device_type(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]] = None) -> str:
    """``cuda`` | ``cpu``; ``unsupported`` for a device the runtime does not run on (no entry ever matches it)."""
    return device_kind(device, hardware) or "unsupported"


#: "Intel Family 6 Model 173 CPU": NFD's CPUID family and model, which budcluster reports in place of the marketing name
_CPUID = re.compile(r"\b(intel|amd)\s+family\s+(\d+)\s+model\s+(\d+)", re.I)
#: the CPUs calibrated by marketing name (lscpu), mapped to their CPUID family and model, so a node NFD reports by
#: CPUID matches the measurement of its microarchitecture (pde-ditto 2026-12-05: the PNAP Xeon 6767P never matched)
_SKU_CPUID = {"xeon-6767p": "intel-6-173"}   # Granite Rapids, P-core


def cpu_model(device: Mapping[str, Any]) -> str:
    """A CPU's class: its CPUID family and model where known (``intel-6-173``), else its name (``Intel(R) Xeon(R)
    6767P`` -> ``xeon-6767p``); ``unknown`` when it has neither. Compare classes through ``canonical_class``."""
    for key in ("model", "raw_name", "name", "cpu", "model_name"):
        found = _CPUID.search(str(device.get(key) or ""))
        if found:
            return f"{found.group(1).lower()}-{int(found.group(2))}-{int(found.group(3))}"
    name = str(device.get("raw_name") or device.get("name") or device.get("cpu") or device.get("model_name") or "")
    return "-".join(re.findall(r"[a-z0-9]+", _CPU_NOISE.sub(" ", name.lower()))) or "unknown"


def canonical_class(device_class: str) -> str:
    """A recorded device class in today's naming (``cpu-xeon-6767p`` -> ``cpu-intel-6-173``); GPUs unchanged."""
    if device_class.startswith("cpu-"):
        return "cpu-" + _SKU_CPUID.get(device_class[4:], device_class[4:])
    return device_class


def class_aliases(device_class: str) -> Tuple[str, ...]:
    """Every name a device class may be recorded under: itself, its canonical class, and the marketing names that map
    to it (``cpu-intel-6-173`` -> also ``cpu-xeon-6767p``), so a catalog keyed either way matches."""
    out = [device_class]
    canon = canonical_class(device_class)
    if canon not in out:
        out.append(canon)
    if canon.startswith("cpu-"):
        out += [f"cpu-{sku}" for sku, cpuid in _SKU_CPUID.items() if f"cpu-{cpuid}" == canon and f"cpu-{sku}" not in out]
    return tuple(out)


def device_class(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]]) -> str:
    """A GPU's hardware-table name (``RTX3050_LAPTOP_GPU``); a CPU's model (``cpu-xeon-6767p``)."""
    if is_cpu(device):
        return f"cpu-{cpu_model(device)}"
    return str((hardware or {}).get("name") or device.get("name") or "unknown-gpu")


def architecture(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]]) -> str:
    if is_cpu(device):
        return f"cpu-{cpu_isa(device)}"
    return str((hardware or {}).get("architecture") or "unknown").upper()


def peak_flops(
    device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]], precision: str, threads: Optional[int]
) -> Optional[float]:
    """The device's peak multiply rate in the precision, FLOP/s; None when the hardware table does not know it or the
    runtime does not run on the device.

    GPU: the table's ``Flops`` (dense 16-bit tensor, TFLOPS); float32 runs at half of it on a card without tensor
    cores (its float16 rate is twice its float32) and at the die's float32 share on one with them
    (``_FP32_SHARE_BY_CC``). CPU: compute threads x the nominal clock x the instruction set's multiply FLOPs per cycle.
    """
    kind = device_kind(device, hardware)
    if kind is None:
        return None
    if kind == CPU:
        isa = cpu_isa(device)
        return max(int(threads or 1), 1) * CPU_NOMINAL_GHZ * 1e9 * _per_cycle(isa, precision)
    tflops = (hardware or {}).get("Flops")
    try:
        tflops = float(tflops)
    except (TypeError, ValueError):
        return None
    if tflops <= 0:
        return None
    if precision == FLOAT32:
        return tflops * 1e12 * fp32_share(device, hardware)
    return tflops * 1e12


def fp32_share(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]]) -> float:
    """A GPU's float32 rate over its dense 16-bit tensor rate."""
    cores = str((hardware or {}).get("tensor_cores") or "none").lower()
    if cores == "none":
        return _FP32_SHARE_NO_TENSOR
    cc = compute_capability(device, hardware)
    if cc is not None and cc in _FP32_SHARE_BY_CC:
        return _FP32_SHARE_BY_CC[cc]
    if cc is None:
        arch = str((hardware or {}).get("architecture") or "").upper()
        return _FP32_SHARE_BY_ARCH.get(arch, _FP32_SHARE_TENSOR)
    return _FP32_SHARE_TENSOR


def lookup(
    device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]], precision: str, family: str, kind: str,
    *, path: str = _PATH, model: str = "", backbone: str = "", cost_basis: str = "flops",
) -> Tuple[Optional[Entry], float, str]:
    """(entry, efficiency to use, basis). The entry is None only when the calibration holds nothing for the device
    type at all.

    DM5 order (FRD §5.18.6 step 7), first hit wins: this model on this device class and precision; this family; this
    backbone kind (``same-backbone``); DM4's same-architecture step; the estimate from this backbone kind elsewhere;
    and, for a kind measured nowhere (D-54 as amended 2026-12-05), the estimate from the lowest efficiency measured on
    the device type. The entry is None only when nothing at all is measured on the device type."""
    # an efficiency divides one kind of work: an entry measured on another cost basis says nothing here
    entries = tuple(e for e in load(path) if (e.cost_basis or "flops") == (cost_basis or "flops"))
    dtype = device_type(device, hardware)
    dclass, arch = device_class(device, hardware), architecture(device, hardware)
    here = [
        e for e in entries
        if e.device_type == dtype and canonical_class(e.device_class) == canonical_class(dclass)
        and e.precision == precision
    ]
    if model:
        own = [e for e in here if e.model == model]
        if own:
            return own[0], own[0].eff, CALIBRATED
    # a family entry (DM4's, no model) describes one backbone: a catalog model of another backbone never takes it
    fam = [e for e in here if e.family == family and not e.model and (not backbone or e.backbone == backbone)]
    if fam:
        return fam[0], fam[0].eff, CALIBRATED
    if backbone:
        kin = [e for e in here if e.backbone == backbone]
        if kin:
            low = min(kin, key=lambda e: e.eff)
            return low, low.eff, SAME_BACKBONE
        arch_kin = [e for e in entries if e.device_type == dtype and e.architecture == arch and e.precision == precision
                    and e.backbone == backbone]
        if arch_kin:
            low = min(arch_kin, key=lambda e: e.eff)
            return low, low.eff, SAME_ARCHITECTURE
        any_kin = [e for e in entries if e.device_type == dtype and e.backbone == backbone]
        if any_kin:
            low = min(any_kin, key=lambda e: e.eff)
            return low, _carried(low, dtype, arch, precision, cost_basis) * ESTIMATE_FACTOR, ESTIMATED
        # FRD D-54 as amended 2026-12-05: a backbone kind measured nowhere is sized from its own architecture (the
        # work is its counted FLOPs or layer widths); only the efficiency is borrowed, the lowest measured on this
        # device type and cost basis, of any kind, x the estimate factor. Its memory stays the analytic estimate.
        any_device = [e for e in entries if e.device_type == dtype]
        if any_device:
            low = min(any_device, key=lambda e: e.eff)
            return low, _carried(low, dtype, arch, precision, cost_basis) * ESTIMATE_FACTOR, ESTIMATED
        return None, 0.0, ESTIMATED
    # DM4's families are sized from their configs (no backbone kind): only DM4's per-family entries describe them; a DM5
    # entry is one model's on its own backbone and cost basis (Kev 0.8B is Qwen3.5, Kev 0.5B Qwen2.5)
    return _lookup_dm4(tuple(e for e in entries if not e.model), dtype, dclass, arch, precision, family, kind)


def _carried(entry: Entry, dtype: str, arch: str, precision: str, cost_basis: str) -> float:
    """The entry's efficiency as it applies on this device.

    A ``layer_width`` cost on a CPU is per-token vector arithmetic (norms, the DeltaNet recurrence, activations), not
    the matrix units: on another instruction set the measured rate per thread carries over, not the efficiency of the
    measured CPU's matrix peak. Efficiencies are against ``peak_flops`` (threads x clock x the ISA's multiply FLOPs per
    cycle), so carrying the rate rescales the efficiency by the two ISAs' per-cycle ratio. Without this an AMX Xeon's
    entry sized d3-lite on Zen 4 at 21.65 s a call against ~0.28 s measured (pde-ditto 2026-12-05). A ``flops`` cost is
    matrix-bound and keeps its efficiency of the device's own peak.
    """
    if dtype != CPU or (cost_basis or "flops") != "layer_width" or entry.architecture == arch:
        return entry.eff
    there = str(entry.architecture or "").removeprefix("cpu-") or "avx512"
    here = str(arch or "").removeprefix("cpu-") or "avx512"
    return entry.eff * _per_cycle(there, entry.precision) / _per_cycle(here, precision)


def _lookup_dm4(entries, dtype, dclass, arch, precision, family, kind) -> Tuple[Optional[Entry], float, str]:
    """DM4's lookup for the four families sized from their configs (no backbone kind)."""

    def best(cands, *, lowest: bool = False, any_kind: bool = False) -> Optional[Entry]:
        cands = list(cands)
        same = [e for e in cands if e.family == family]
        if same and not lowest:
            return same[0]
        of_kind = [e for e in cands if e.kind == kind] or (cands if any_kind else [])
        return min(of_kind, key=lambda e: e.eff) if of_kind else None

    exact = best(
        e for e in entries
        if e.device_type == dtype and canonical_class(e.device_class) == canonical_class(dclass)
        and e.precision == precision
    )
    if exact:
        return exact, exact.eff, CALIBRATED
    arch_match = best(e for e in entries if e.device_type == dtype and e.architecture == arch and e.precision == precision)
    if arch_match:
        return arch_match, arch_match.eff, SAME_ARCHITECTURE
    for cands in (
        [e for e in entries if e.device_type == dtype and e.precision == precision],
        [e for e in entries if e.device_type == dtype],
    ):
        low = best(cands, lowest=True, any_kind=True)
        if low:
            return low, low.eff * ESTIMATE_FACTOR, ESTIMATED
    return None, 0.0, ESTIMATED
