"""The precision Bud-Decision-Runtime will run in on a device, from what the cluster reports (Bud spec 031 D-35).

The runtime chooses on the node by timing multiplies (``basal_engine.hardware``); budsim cannot time anything, so this
mirrors the rule from the facts NFD and the hardware table give:

- CUDA, compute capability 8.0 or later: ``mixed16`` (bfloat16 tensor cores);
- CUDA 7.x with tensor cores (T4, V100): ``half16``;
- CUDA without tensor cores (GTX 1650): ``float32``: its float16 path is no faster;
- CPU with AMX, or with AVX-512 BF16 (Zen 4, Cooper Lake; ``cpu_avx512_bf16``): ``mixed16``, where the runtime's "auto"
  measures bfloat16 multiplies at least 1.3x float32; any other CPU: ``float32`` (bfloat16 would be emulated). Arm cores
  with bf16 are left at float32: the node facts do not report them yet.

``int8`` is never sized: it changes answers (D-35). When the runtime finds a faster mode on the node, the plan stays
conservative.

The runtime serves CUDA GPUs and CPUs only: a ROCm, Gaudi, Intel or other accelerator is not a device it runs on
(``device_kind`` is None for it, and the plan refuses it).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

MIXED16, HALF16, FLOAT32 = "mixed16", "half16", "float32"
PRECISIONS = (MIXED16, HALF16, FLOAT32)
#: Bytes of a weight held in each precision.
#:
#: ``mixed16`` is 2 because the runtime HOLDS its weights in bfloat16, not because it autocasts over float32 ones:
#: ``basal_engine.weights.Weights.wide`` maps ``mixed16`` to ``torch.bfloat16``, and ``matrix()`` -- every
#: matrix-multiply weight, its bias and the token embeddings -- casts to it as it loads. ``backbones/modernbert.py``
#: states the policy: "``mixed16`` keeps matrix-multiply weights in bfloat16 and the residual stream, norms and rotary
#: arithmetic in float32". The 32-bit half of that is arithmetic, which the activation term already carries. (The
#: engine's research benchmarks describe the same mode as "16-bit multiplies, 32-bit residual stream", which reads
#: like autocast over stored float32 but is not how the weights are held.)
#:
#: What stays float32 is ``exact()``: the norms (one vector per layer) and the small readout heads (Laya's scorer and
#: act head, GLiNER's ``classifier``). A few MB on a model of hundreds, so it is not modelled -- and the checkpoints'
#: stored dtype (float32 for Laya, Julia and GLiNER; bfloat16 for Kev's Qwen2.5 base) does not enter the term at all.
#:
#: Not modelled, and a CPU-only transient: ``models/*.py`` load with ``safetensors.torch.load_file``, which is eager,
#: so while a replica builds its bfloat16 copies host RAM also holds the whole checkpoint at its stored dtype --
#: about 6 bytes per parameter at the peak against 2 in the steady state. Nothing retains the staging dict (both
#: ``ModernBert`` and ``MarkerProgram`` copy out of it and drop it), so it is freed once the model is built, and on a
#: GPU replica it is host RAM the pod does not request. On a CPU replica it lands inside the cgroup, where
#: budcluster's own CPU transient headroom (``max(1 GiB, 10% of model bytes)``) is what covers it today.
WEIGHT_BYTES = {MIXED16: 2.0, HALF16: 2.0, FLOAT32: 4.0}

CUDA, CPU = "cuda", "cpu"


def _type(device: Mapping[str, Any]) -> str:
    return str(device.get("type") or device.get("device_type") or "").lower()


def is_cpu(device: Mapping[str, Any]) -> bool:
    return _type(device).startswith("cpu")


def device_kind(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """``cuda`` | ``cpu`` | None: what the runtime would run on, None for a device it does not serve.

    ``cuda`` is a device reported as CUDA, or a GPU reported generically (``gpu``) that the hardware table or its
    name says is NVIDIA's. ROCm, HPU, XPU and every other accelerator are None.
    """
    kind = _type(device)
    if kind.startswith("cpu"):
        return CPU
    if kind == CUDA:
        return CUDA
    if kind in ("gpu", ""):
        vendor = str((hardware or {}).get("manufacturer") or "").lower()
        name = str(device.get("raw_name") or device.get("name") or device.get("device_name") or "").lower()
        if vendor == "nvidia" or "nvidia" in name or str(device.get("pci_vendor") or "").lower() == "10de":
            return CUDA
    return None


def compute_capability(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]]) -> Optional[float]:
    for source in (device, hardware or {}):
        value = source.get("compute_capability")
        if value in (None, ""):
            continue
        try:
            return float(str(value).strip())
        except ValueError:
            continue
    return None


def _flag(device: Mapping[str, Any], key: str, feature: str) -> Optional[bool]:
    """NFD's boolean (``cpu_amx``, ``cpu_avx512``), else the CPU's feature list (``amx_bf16``, ``avx512f``)."""
    value = device.get(key)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    features = device.get("cpu_features") or device.get("cpu_flags")
    if isinstance(features, (list, tuple, set)):
        return feature in {str(f).lower() for f in features}
    return None


def cpu_isa(device: Mapping[str, Any]) -> str:
    """``amx`` | ``avx512`` | ``avx2``: the instruction set the CPU's multiplies run on."""
    if _flag(device, "cpu_amx", "amx_bf16"):
        return "amx"
    if _flag(device, "cpu_avx512", "avx512f"):
        return "avx512"
    return "avx2"


def cpu_fast_bf16(device: Mapping[str, Any]) -> Optional[bool]:
    """Whether the CPU multiplies bfloat16 natively (AMX or AVX-512 BF16); None when the node facts do not say."""
    if _flag(device, "cpu_amx", "amx_bf16"):
        return True
    return _flag(device, "cpu_avx512_bf16", "avx512_bf16")


def choose(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]] = None) -> Tuple[str, str]:
    """(precision, reason) for ``device`` (budsim's device dict); ``hardware`` is its hardware-table entry."""
    kind = device_kind(device, hardware)
    if kind is None:
        return FLOAT32, f"Bud-Decision-Runtime does not run on {_type(device) or 'this'} devices: it serves CUDA and CPU"
    if kind == CPU:
        if cpu_isa(device) == "amx":
            return MIXED16, "bfloat16 on the CPU's AMX units"
        if cpu_fast_bf16(device):
            return MIXED16, "bfloat16 on the CPU's AVX-512 BF16 instructions"
        return FLOAT32, "no AMX or AVX-512 BF16 on this CPU: bfloat16 would be emulated, 3.3x slower than float32"
    cc = compute_capability(device, hardware)
    cores = str((hardware or {}).get("tensor_cores") or "").lower()
    if cc is not None and cc >= 8.0:
        return MIXED16, f"bfloat16 tensor cores (compute capability {cc:g})"
    if cc is not None and cc >= 7.0 and cores not in ("", "none"):
        return HALF16, f"float16 tensor cores; no bfloat16 below compute capability 8.0 (this GPU: {cc:g})"
    if cc is not None:
        return FLOAT32, f"no tensor cores (compute capability {cc:g}): float16 is no faster than float32 here"
    if cores.startswith("gen") and cores not in ("gen1", "gen2"):
        return MIXED16, "bfloat16 tensor cores (hardware table)"
    return FLOAT32, "the GPU's compute capability is not known: sized in float32"
