#!/usr/bin/env python3
"""Write ``diffusion_runtime/calibration.json`` from sd-server runs (Bud spec 035 FRD §5.5.1, D-11, D-13, D-14).

    python tools/diffusion_calibration.py tools/data/diffusion_runtime_runs \\
        --engines 682da3a,7e6cd42,master-vulkan-2026-12-08,master-vulkan-2026-12-02,e637c7b

Runs live under ``<runs>/<engine sha>/<device>/<config>/``: ``run.json`` (what was run and measured), ``engine.log``
(the engine's own ``-v`` lines, where kept) and the device's ``device.json``. ``--engines`` lists the revisions to
read, most trusted first: where two revisions measured the same configuration, the first wins. A configuration
measured only on an older revision (the CPU sweeps) is still used, and every entry names the revisions it came from.

What the tool derives (each step is one function below):

- **Memory, from the engine log.** ``load_<component>: X MiB params`` gives the weights; ``<stage> compute buffer
  size: X MB(VRAM|RAM)`` each stage's buffer. Buffers are divided by the image's pixels over 512^2 into one coefficient
  per (family, cfg on/off) for the UNet and one per VAE kind; the tiled VAE buffer is a constant. CUDA and CPU
  buffers are kept apart (a CPU VAE buffer is 2.4x the CUDA one). The device context is
  ``peak - weights - largest buffer`` over the runs that held every weight on the GPU without a budget, and the
  device's figure is the largest seen, rounded up to 5 MiB.
- **The level a run ran at** (D-14): ``stream`` when the log shows segmented execution, ``evict`` when weights moved
  to RAM or the GPU held less than the weights between requests, ``tiled`` with ``--vae-tiling``; a run whose VAE ran
  out of memory and retried is not used for time. Each level's time factor is its run's time over the same
  configuration's full-level time on the device; a device without such a pair takes the largest factor measured.
- **Time per image** (FRD §5.5.1): ``t = t_encode + steps x g x a x^b + d x^e`` with ``x = W x H / 512^2`` and
  ``g = 2`` under guidance. The pixel-only term (VAE decode plus the host's per-image work: PNG, base64, HTTP) is fit
  per device from runs that report a stage split; a device without splits takes, at each one-step point, the share
  of the time that term had on a device with splits (one-step images are mostly decode). ``a``, ``b`` are then fit
  per (device class, family, precision) on what is left per denoiser evaluation, after dividing each run by its
  level's factor. A CPU entry is per thread count.
- **Two processes per GPU** (D-13), from the closed-loop sweeps: ``t_alone`` (one process, one client),
  ``t_shared`` (two processes, one client each) and the gain in saturated images/min.
- **IG3 DiT families** (Bud spec 035 D-16; runs from ``tools/diffusion_ig3_import.py``): the same physics, with three
  differences. Their pixel term and ``t_encode`` are fit per family (each run reports its stage split, and a 7B LLM
  encoder and a CLIP pair share nothing), never per device, so the UNet entries keep theirs. Their level is the run's
  own ``level`` (IG3_RESULTS' "what the engine did"): the log says when weights moved, not whether the DiT streamed.
  Their level-factor fallbacks (a family without its own factor) come from DiT families only, and the UNet ones from
  UNet families only (``level_factors`` and ``level_factors_dit``). The device context stays the UNet runs' (a DiT
  with an LLM encoder keeps part of it off the GPU: FLUX.2 klein's idle VRAM is 547 MiB under its weights), and a
  streamed DiT run gives its family's resident share (``stream_resident_share``: the DiT weights the GPU held while
  streaming, over the DiT's weights).
- **Carrying a device's time to another GPU**: ``t`` scales as ``(peak_ref / peak_here)^alpha``; ``alpha`` is fit
  on the points two calibrated GPUs share (L40S vs RTX 3050: 0.44-0.71, far from 1: small images do not fill a large
  GPU) and the plan takes the end of the range that predicts the slower time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

from llm_memory_calculator.decision_runtime import calibration as dcal
from llm_memory_calculator.decision_runtime.plan import resolve_hardware
from llm_memory_calculator.diffusion_runtime.families import FAMILIES, base_family, is_dit

PX512 = 512 * 512
#: the pixel-only term's exponent where one size was measured (the VAE's buffer is linear in pixels)
DEFAULT_DECODE_EXP = 1.0
#: the denoiser's exponent where one size was measured: 512^2 -> 1024^2 sampling cost 5.1x on the RTX 3050 (FRD §5.5.1)
DEFAULT_EVAL_EXP = 1.17
#: a device's context is reported rounded up to this
CTX_ROUND_MIB = 5

_LOAD = re.compile(r"load_(\w+): ([\d.]+) MiB params")
_BUF = re.compile(r"([\w.-]+) compute buffer size: ([\d.]+) MB\((VRAM|RAM)\)")
_BUDGET = re.compile(r"available weight/compute budget ([\d.]+) MiB")
_MOVED = re.compile(r"moved ([\d.]+) MiB of weights from \S+ to RAM")
#: the engine's stage names for the denoiser (UNet and the DiTs) and the VAE decode
DENOISER_STAGES = ("unet", "flux", "z_image", "mmdit", "qwen_image",
                   # IG4.3: PixArt, ERNIE-Image, Boogu Image, HiDream-O1 (Chroma and LongCat run as ``flux``)
                   "pixart", "ernie_image", "boogu_image", "hidream_o1",
                   # IG4.3 round 2 (Ovis-Image, FLUX.1-dev and Chroma1-Radiance run as ``flux``; P-H3 as ``minimax_h3``)
                   "qwen_image_2_1", "krea2", "flux3", "MOSS-Image", "fibo2", "lens", "MiniT2I", "mage_flow", "anima",
                   "Iris-3B", "ideogram4_6", "z_image_l2p", "minimax_h3", "llada_image", "Nucleus-Image", "ming_image")
VAE_STAGES = ("vae", "wan_vae", "mage_vae", "p_h3_image_vae", "minimax_h3_image_vae")


# --------------------------------------------------------------------------------------------------------------------
# Reading runs
# --------------------------------------------------------------------------------------------------------------------

def read_runs(root: str, engines: List[str]) -> List[Dict[str, Any]]:
    """Every run under ``root`` for the listed revisions, each with its device, revision and parsed log."""
    runs: List[Dict[str, Any]] = []
    seen = set()
    for engine in engines:
        edir = os.path.join(root, engine)
        if not os.path.isdir(edir):
            raise SystemExit(f"no runs for engine revision {engine} under {root}")
        for device in sorted(os.listdir(edir)):
            ddir = os.path.join(edir, device)
            if not os.path.isdir(ddir):
                continue
            with open(os.path.join(ddir, "device.json")) as f:
                dev = json.load(f)
            hw = resolve_hardware(dev)
            for config in sorted(os.listdir(ddir)):
                cdir = os.path.join(ddir, config)
                if not os.path.isfile(os.path.join(cdir, "run.json")):
                    continue
                with open(os.path.join(cdir, "run.json")) as f:
                    run = json.load(f)
                key = (device, _shape_key(run))
                run.update(engine=engine, device_dir=device, config=config, device=dev,
                           device_class=dcal.device_class(dev, hw), architecture=dcal.architecture(dev, hw),
                           device_type="cpu" if str(dev.get("type", "")).startswith("cpu") else "cuda",
                           flops=(hw or {}).get("Flops"), shadowed=key in seen)
                seen.add(key)
                log_path = os.path.join(cdir, "engine.log")
                run["log"] = parse_log(open(log_path).read().splitlines()) if os.path.exists(log_path) else None
                runs.append(run)
    return runs


def _shape_key(run: Dict[str, Any]) -> Tuple:
    return (run["family"], run["precision"], run["width"], run["height"], run["steps"], run["cfg"],
            tuple(run.get("flags") or ()), run.get("processes"), run.get("threads"), run.get("slice_mib"),
            "sweep" if run.get("loads") else "single")


def parse_log(lines: Iterable[str]) -> Dict[str, Any]:
    """The engine's ``-v`` memory lines: weights per component, the largest buffer per stage and memory, the budget,
    and what the engine did to fit (moved weights, segmented execution, an out-of-memory retry)."""
    weights: Dict[str, float] = {}
    buffers: Dict[str, Dict[str, float]] = {"VRAM": {}, "RAM": {}}
    out = {"weights": weights, "buffers": buffers, "budget_mib": None, "moved_mib": 0.0, "segmented": False,
           "oom_retry": False}
    for line in lines:
        m = _LOAD.search(line)
        if m:
            weights[m.group(1)] = float(m.group(2))
            continue
        m = _BUF.search(line)
        if m:
            stage, mib, mem = m.group(1), float(m.group(2)), m.group(3)
            buffers[mem][stage] = max(buffers[mem].get(stage, 0.0), mib)
            continue
        m = _BUDGET.search(line)
        if m:
            out["budget_mib"] = float(m.group(1))
            continue
        m = _MOVED.search(line)
        if m:
            out["moved_mib"] += float(m.group(1))
            continue
        if "segmented execution" in line:
            out["segmented"] = True
        if "retrying with spatial tiling" in line:
            out["oom_retry"] = True
    return out


def pixels(run: Dict[str, Any]) -> float:
    return run["width"] * run["height"] / PX512


def guidance(cfg: float) -> int:
    return 2 if float(cfg) > 1.0 else 1


def level_of(run: Dict[str, Any]) -> str:
    """full | evict | tiled | tiled+evict | stream (D-14): the run's own ``level`` where it names one (IG3), else from
    the flags and the engine log."""
    if run.get("level"):
        return run["level"]
    log = run.get("log") or {}
    if log.get("segmented"):
        return "stream"
    tiled = "--vae-tiling" in (run.get("flags") or []) or log.get("oom_retry")
    weights = sum((log.get("weights") or {}).values())
    held = run.get("gpu_mib_held")
    evicted = bool(log.get("moved_mib")) or (held is not None and weights and held < weights - 1.0)
    if run["device_type"] == "cpu":
        evicted = False
    if tiled and evicted:
        return "tiled+evict"
    return "tiled" if tiled else ("evict" if evicted else "full")


# --------------------------------------------------------------------------------------------------------------------
# Memory
# --------------------------------------------------------------------------------------------------------------------

def fit_buffers(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-pixel buffer coefficients, MiB per 512^2, from every run with a log (streamed runs excluded: their UNet
    runs in segments with a buffer of its own)."""
    out: Dict[str, Any] = {}
    for dtype, mem in (("cuda", "VRAM"), ("cpu", "RAM")):
        unet: Dict[str, List[float]] = {}
        vae: Dict[str, List[float]] = {}
        tiled: Dict[str, List[float]] = {}
        for r in runs:
            log = r.get("log")
            if not log or r["device_type"] != dtype or log["segmented"] or log["oom_retry"] or level_of(r) == "stream":
                continue
            bufs = log["buffers"][mem]
            x = pixels(r)
            vae_kind = FAMILIES[base_family(r["family"])].vae_kind
            mode = "cfg" if guidance(r["cfg"]) == 2 else "nocfg"
            for stage in DENOISER_STAGES:
                if stage in bufs:
                    unet.setdefault(f"{r['family']}/{mode}", []).append(bufs[stage] / x)
            for stage in VAE_STAGES:
                if stage not in bufs:
                    continue
                if "--vae-tiling" in (r.get("flags") or []):
                    tiled.setdefault(vae_kind, []).append(bufs[stage])
                else:
                    vae.setdefault(vae_kind, []).append(bufs[stage] / x)
        if not (unet or vae):
            continue
        out[dtype] = {
            "unet_mib_per_512sq": {k: round(max(v), 2) for k, v in sorted(unet.items())},
            "vae_mib_per_512sq": {k: round(max(v), 2) for k, v in sorted(vae.items())},
            "vae_tiled_mib": {k: round(max(v), 2) for k, v in sorted(tiled.items())},
            "spread": {
                "unet": {k: [round(min(v), 2), round(max(v), 2)] for k, v in sorted(unet.items())},
                "vae": {k: [round(min(v), 2), round(max(v), 2)] for k, v in sorted(vae.items())},
            },
        }
    return out


def fit_weights(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """The engine's own weights per (family, precision) and component, MiB."""
    out: Dict[str, Dict[str, float]] = {}
    for r in runs:
        log = r.get("log")
        if log and log["weights"]:
            out.setdefault(f"{r['family']}/{r['precision']}", dict(log["weights"]))
    return {k: out[k] for k in sorted(out)}


def fit_context(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Each CUDA device's context term: ``peak - weights - largest buffer`` over unbudgeted UNet runs that held every
    weight between requests (a DiT with an LLM text encoder keeps part of it off the GPU, module docstring)."""
    seen: Dict[str, List[float]] = {}
    for r in runs:
        log = r.get("log")
        if not log or r["device_type"] != "cuda" or r.get("gpu_mib_peak") is None or is_dit(r["family"]):
            continue
        if any(f == "--max-vram" for f in r.get("flags") or []) or level_of(r) not in ("full", "tiled"):
            continue
        if r.get("slice_mib") and r["slice_mib"] < 8192:          # a small HAMi slice is a budget too
            continue
        weights = sum(log["weights"].values())
        largest = max(log["buffers"]["VRAM"].values() or [0.0])
        seen.setdefault(r["device_class"], []).append(r["gpu_mib_peak"] - weights - largest)
    return {
        dc: {"ctx_mib": float(math.ceil(max(v) / CTX_ROUND_MIB) * CTX_ROUND_MIB),
             "ctx_observed_mib": [round(min(v), 1), round(max(v), 1)], "ctx_runs": len(v)}
        for dc, v in sorted(seen.items())
    }


def fit_stream_resident(runs: List[Dict[str, Any]], ctx: Dict[str, Dict[str, Any]]) -> Optional[float]:
    """The weights a streamed run kept on the GPU beside its largest buffer, MiB: ``peak - device context - largest
    buffer``, the smallest seen (the engine keeps more when its budget allows), rounded up to 5 MiB."""
    seen = []
    for r in runs:
        log = r.get("log")
        if not log or not log["segmented"] or r.get("gpu_mib_peak") is None or is_dit(r["family"]):
            continue
        device_ctx = ctx.get(r["device_class"], {}).get("ctx_mib")
        if device_ctx is None:
            continue
        seen.append(r["gpu_mib_peak"] - device_ctx - max(log["buffers"]["VRAM"].values() or [0.0]))
    return float(math.ceil(min(seen) / CTX_ROUND_MIB) * CTX_ROUND_MIB) if seen else None


def fit_stream_share(runs: List[Dict[str, Any]], ctx: Dict[str, Dict[str, Any]],
                     buffers: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Per CUDA device and DiT family: the share of the DiT's weights a streamed run kept on the GPU, the larger of
    ``(held VRAM - context - VAE weights) / DiT weights`` and ``(peak VRAM - context - VAE weights - the largest
    buffer) / DiT weights`` (the planner adds that buffer to the share), the smallest seen, rounded up to 0.01
    (FLUX.1 at 8,000 MiB: 0.34)."""
    out: Dict[str, Dict[str, float]] = {}
    cuda = buffers.get("cuda", {})
    for r in runs:
        log = r.get("log")
        if not log or not is_dit(r["family"]) or level_of(r) != "stream" or r.get("gpu_mib_held") is None:
            continue
        device_ctx = ctx.get(r["device_class"], {}).get("ctx_mib")
        dit = log["weights"].get("dit")
        if device_ctx is None or not dit:
            continue
        vae_w = log["weights"].get("vae", 0.0)
        share = (r["gpu_mib_held"] - device_ctx - vae_w) / dit
        px = r["width"] * r["height"] / 512.0**2
        kind = FAMILIES[base_family(r["family"])].vae_kind
        vae_buf = cuda.get("vae_mib_per_512sq", {}).get(kind)
        dit_buf = cuda.get("unet_mib_per_512sq", {}).get(f"{r['family']}/{'cfg' if r['cfg'] > 1 else 'nocfg'}")
        if r.get("gpu_mib_peak") is not None and vae_buf is not None:
            buf = max(vae_buf * px, (dit_buf or 0.0) * px)
            share = max(share, (r["gpu_mib_peak"] - device_ctx - vae_w - buf) / dit)
        cur = out.setdefault(r["device_class"], {})
        cur[r["family"]] = min(cur.get(r["family"], 1.0), math.ceil(share * 100) / 100)
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


# --------------------------------------------------------------------------------------------------------------------
# Time
# --------------------------------------------------------------------------------------------------------------------

def single_runs(runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One-process, one-client times (memory runs, spike runs, and a sweep's one-client load), most trusted revision
    first, one per configuration. A sweep's one-client p50 stands in only where no single run measured it."""
    out: List[Dict[str, Any]] = []
    have = set()
    singles = [r for r in runs if r.get("t_image_s") is not None and not r["shadowed"]]
    sweeps = []
    for r in runs:
        for load in r.get("loads") or []:
            procs = int(r.get("processes") or 1)
            if load.get("clients") == procs and int(load.get("images_per_call") or 1) == 1:
                sweeps.append({**r, "t_image_s": load["p50_s"], "sweep_processes": procs, "loads": None})
    loose = set()
    for r in singles + sweeps:
        shape = (r["device_class"], r["family"], r["precision"], r["width"], r["height"], r["steps"], r["cfg"],
                 tuple(r.get("flags") or ()), _threads(r), r.get("sweep_processes", 1))
        key = shape + (r.get("slice_mib"),)
        if key in have or ("sweep_processes" in r and shape in loose):
            continue
        have.add(key)
        loose.add(shape)
        out.append(r)
    return out


def _threads(r: Dict[str, Any]) -> Optional[int]:
    return int(r["threads"]) if r.get("threads") else None


def fit_level_factors(singles: List[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict]:
    """Per device and family, each level's time over the full level's at the same configuration and precision (a
    family measured at two precisions, PixArt's fp32 and q8_0, is compared with its own precision's full run)."""
    full = {}
    for r in singles:
        if r["device_type"] == "cuda" and r.get("sweep_processes", 1) == 1 and level_of(r) == "full":
            full[(r["device_class"], r["family"], r["precision"], r["width"], r["height"], r["steps"], r["cfg"])] = \
                r["t_image_s"]
    per: Dict[str, Dict[str, Dict[str, float]]] = {}
    for r in singles:
        if r["device_type"] != "cuda" or r.get("sweep_processes", 1) != 1:
            continue
        lvl = level_of(r)
        base = full.get((r["device_class"], r["family"], r["precision"], r["width"], r["height"], r["steps"], r["cfg"]))
        if lvl == "full" or base is None or (r.get("log") or {}).get("oom_retry"):
            continue
        cur = per.setdefault(r["device_class"], {}).setdefault(lvl, {})
        # a level never runs faster than the full one: a ratio under 1 (LongCat, Boogu evicting: 0.996) is noise
        cur[r["family"]] = round(max(cur.get(r["family"], 1.0), r["t_image_s"] / base), 3)
    return per, {"unet": _defaults(per, False), "dit": _defaults(per, True)}


def _defaults(per: Dict[str, Dict[str, Dict[str, float]]], dit: bool) -> Dict[str, float]:
    """The largest factor of each level over the UNet families, or over the DiT families."""
    out: Dict[str, float] = {}
    for dev in per.values():
        for lvl, fams in dev.items():
            mine = [v for f, v in fams.items() if is_dit(f) == dit]
            if mine:
                out[lvl] = max(out.get(lvl, 0.0), max(mine))
    return {k: round(v, 3) for k, v in sorted(out.items())}


def level_factor(per: Dict, defaults: Dict, device_class: str, family: str, level: str) -> float:
    """A level's time factor: the device and family's, else the device's largest over families of the same kind
    (UNet or DiT), else the largest of that kind measured; a combined level multiplies its parts."""
    if level == "full":
        return 1.0
    if "+" in level:
        out = 1.0
        for part in level.split("+"):
            out *= level_factor(per, defaults, device_class, family, part)
        return out
    dev = per.get(device_class, {}).get(level, {})
    if family in dev:
        return dev[family]
    kin = [v for f, v in dev.items() if is_dit(f) == is_dit(family)]
    if kin:
        return max(kin)
    return defaults["dit" if is_dit(family) else "unet"].get(level, 1.0)


def _loglog(points: List[Tuple[float, ...]], default_exp: float) -> Tuple[float, float]:
    """(a, b) of ``y = a x^b`` by weighted least squares in log space; points are ``(x, y)`` or ``(x, y, weight)``.
    One distinct x keeps ``default_exp`` and takes the weighted ratio."""
    pts = [(p[0], p[1], p[2] if len(p) > 2 else 1.0) for p in points if p[0] > 0 and p[1] > 0]
    xs = sorted({x for x, _, _ in pts})
    if not pts:
        return 0.0, default_exp
    if len(xs) == 1:
        return sum(w * y for _, y, w in pts) / sum(w * x**default_exp for x, _, w in pts), default_exp
    sw = sum(w for _, _, w in pts)
    mx = sum(w * math.log(x) for x, _, w in pts) / sw
    my = sum(w * math.log(y) for _, y, w in pts) / sw
    b = sum(w * (math.log(x) - mx) * (math.log(y) - my) for x, y, w in pts) / \
        sum(w * (math.log(x) - mx) ** 2 for x, _, w in pts)
    return math.exp(my - b * mx), b


def term_key(r: Dict[str, Any]) -> Tuple:
    """The pixel term's group: per device and CPU thread count; a DiT family's per device and family (module
    docstring)."""
    return (r["device_class"], _threads(r)) + ((r["family"],) if is_dit(r["family"]) else ())


def fit_pixel_terms(
    singles: List[Dict[str, Any]], runs: List[Dict[str, Any]],
) -> Dict[Tuple, Dict[str, Any]]:
    """Per device (and CPU thread count; a DiT family per device and family): the per-image pixel term ``d x^e`` and
    the fixed ``t_encode``. Stage splits are read from every revision (the 11-27 spike's are the only UNet ones),
    times from the trusted single runs; a split taken off the full level (streaming, tiling) is not used."""
    groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    for r in singles:
        if r.get("sweep_processes", 1) != 1 and r["device_type"] == "cuda":
            continue
        groups.setdefault(term_key(r), []).append(r)
    splits: Dict[Tuple, List[Dict[str, Any]]] = {}
    for r in runs:
        if (r.get("stages") or {}).get("decode_s") is not None and (not r.get("level") or r["level"] == "full"):
            splits.setdefault(term_key(r), []).append(r)
    out: Dict[Tuple[str, Optional[int]], Dict[str, Any]] = {}
    # 1. groups with measured stage splits
    for key in groups:
        split = splits.get(key)
        if not split:
            continue
        a, b = _loglog([(pixels(r), r["stages"]["decode_s"]) for r in split], DEFAULT_DECODE_EXP)
        resid = [r["t_image_s"] - r["stages"]["sample_s"] - r["stages"]["decode_s"]
                 for r in split if r["stages"].get("sample_s") is not None]
        out[key] = {"decode": {"a": a, "b": b}, "t_encode_s": max(statistics.median(resid), 0.0) if resid else 0.0,
                    "basis": "stage split: " + ", ".join(sorted({f"{r['config']}@{r['engine']}" for r in split}))}
    # 2. groups without: the share the pixel term had, at one-step points, on a group with splits
    for key, rs in groups.items():
        if key in out:
            continue
        shares = []
        for r in rs:
            for ref_key, ref in out.items():
                if not ref["basis"].startswith("stage split") or (ref_key[1] is None) != (key[1] is None):
                    continue
                for o in groups[ref_key]:
                    same = (o["family"], o["width"], o["height"], o["steps"], o["cfg"]) == \
                           (r["family"], r["width"], r["height"], r["steps"], r["cfg"])
                    if same and (r["steps"] == 1 or key[1] is not None):
                        d = ref["decode"]["a"] * pixels(o) ** ref["decode"]["b"]
                        shares.append((pixels(r), r["t_image_s"] * d / o["t_image_s"], ref_key))
        if shares:
            a, b = _loglog([(x, d) for x, d, _ in shares], DEFAULT_DECODE_EXP)
            refs = sorted({f"{k[0]}{'/t' + str(k[1]) if k[1] else ''}" for _, _, k in shares})
            out[key] = {"decode": {"a": a, "b": b}, "t_encode_s": 0.0,
                        "basis": "share of one-step time from " + ", ".join(refs)}
        else:
            out[key] = {"decode": {"a": 0.0, "b": DEFAULT_DECODE_EXP}, "t_encode_s": 0.0,
                        "basis": "none: all time counted per denoiser evaluation"}
    return out


def fit_entries(
    singles: List[Dict[str, Any]], runs: List[Dict[str, Any]], terms: Dict, per: Dict, defaults: Dict,
) -> Dict[str, Dict[str, Any]]:
    groups: Dict[Tuple[str, str, str, Optional[int]], List[Dict[str, Any]]] = {}
    for r in singles:
        if r.get("sweep_processes", 1) != 1 and r["device_type"] == "cuda":
            continue
        if (r.get("log") or {}).get("oom_retry"):
            continue
        groups.setdefault((r["device_class"], r["family"], r["precision"], _threads(r)), []).append(r)
    entries: Dict[str, Dict[str, Any]] = {}
    for (dc, fam, prec, threads), rs in sorted(groups.items(), key=lambda kv: tuple(str(k) for k in kv[0])):
        term = terms[term_key(rs[0])]
        points, evals = [], []
        for r in sorted(rs, key=lambda r: (r["width"] * r["height"], r["steps"], r["cfg"], r["config"])):
            lvl = level_of(r) if r["device_type"] == "cuda" else "full"
            factor = level_factor(per, defaults, dc, fam, lvl)
            t_full = r["t_image_s"] / factor
            x, g = pixels(r), guidance(r["cfg"])
            d = term["decode"]["a"] * x ** term["decode"]["b"]
            per_eval = (t_full - term["t_encode_s"] - d) / (r["steps"] * g)
            points.append({
                "width": r["width"], "height": r["height"], "steps": r["steps"], "cfg": r["cfg"],
                "t_image_s": r["t_image_s"], "level": lvl, "t_full_s": round(t_full, 4),
                "flags": r.get("flags") or [], "engine": r["engine"], "config": r["config"],
            })
            if per_eval > 0:
                evals.append((x, per_eval, r["steps"] * g))   # weighted by evaluations: a 20-step run says more
        # the level's own runs share the configuration of a full-level run: the full run alone sets the eval fit
        full_keys = {(p["width"], p["height"], p["steps"], p["cfg"]) for p in points if p["level"] == "full"}
        fit_on = [(x, e, w) for (x, e, w), p in zip(evals, points)
                  if p["level"] == "full" or (p["width"], p["height"], p["steps"], p["cfg"]) not in full_keys]
        a, b = _loglog(fit_on or evals, DEFAULT_EVAL_EXP)
        r0 = rs[0]
        key = f"{dc}/{fam}/{prec}" + (f"/t{threads}" if threads else "")
        entries[key] = {
            "device_class": dc, "device_type": r0["device_type"], "architecture": r0["architecture"],
            "flops": r0.get("flops"), "family": fam, "precision": prec, "threads": threads,
            "t_encode_s": round(term["t_encode_s"], 4),
            "eval": {"a": round(a, 6), "b": round(b, 4)},
            "decode": {"a": round(term["decode"]["a"], 5), "b": round(term["decode"]["b"], 4)},
            "decode_basis": term["basis"],
            "points": points,
            "engines": sorted({p["engine"] for p in points}),
        }
    _two_per_gpu(entries, runs)
    return entries


def _two_per_gpu(entries: Dict[str, Dict[str, Any]], runs: List[Dict[str, Any]]) -> None:
    """D-13 from the closed-loop sweeps: per (device, family, size) one process alone against two on the GPU."""
    sweeps: Dict[Tuple, Dict[int, Dict[str, Any]]] = {}
    for r in runs:
        if not r.get("loads") or r["device_type"] != "cuda" or r["shadowed"]:
            continue
        key = (r["device_class"], r["family"], r["precision"], r["width"], r["height"], r["steps"], r["cfg"])
        sweeps.setdefault(key, {})[int(r.get("processes") or 1)] = r
    for (dc, fam, prec, w, h, steps, cfg), by_procs in sweeps.items():
        entry = entries.get(f"{dc}/{fam}/{prec}")
        if entry is None:
            continue
        one = by_procs.get(1)
        if one is None:
            continue
        alone = next((ld for ld in one["loads"] if ld["clients"] == 1), None)
        if alone is None:
            continue
        if not one.get("burst"):                    # a burst's p50 is not a closed loop's
            loop = [{"clients": ld["clients"], "p50_s": ld["p50_s"], "images_per_min": ld["images_per_min"]}
                    for ld in one["loads"]]
            entry.setdefault("closed_loop", {})[f"{w}x{h}"] = {"steps": steps, "cfg": cfg, "loads": loop}
        two = by_procs.get(2)
        if two is None:
            continue
        shared = next((ld for ld in two["loads"] if ld["clients"] == 2), None)
        if shared is None:
            continue
        best1 = max(ld["images_per_min"] for ld in one["loads"])
        best2 = max(ld["images_per_min"] for ld in two["loads"])
        entry.setdefault("two_per_gpu", {})[f"{w}x{h}"] = {
            "steps": steps, "cfg": cfg, "t_alone_s": alone["p50_s"], "t_shared_s": shared["p50_s"],
            "shared_over_alone": round(shared["p50_s"] / alone["p50_s"], 4), "gain": round(best2 / best1, 4),
            "gpu_util_alone": alone.get("gpu_util"), "gpu_util_shared": shared.get("gpu_util"),
            "more_processes": {str(p): round(max(ld["images_per_min"] for ld in r["loads"]) / best1, 4)
                               for p, r in sorted(by_procs.items()) if p > 2},
        }


def fit_flops_exponent(entries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """``alpha`` in ``t ~ (peak_ref / peak_here)^alpha`` from the full-level points two GPUs share."""
    pts: Dict[Tuple, List[Tuple[str, float, float]]] = {}
    for e in entries.values():
        if e["device_type"] != "cuda" or not e.get("flops"):
            continue
        for p in e["points"]:
            key = (e["family"], e["precision"], p["width"], p["height"], p["steps"], p["cfg"])
            pts.setdefault(key, []).append((e["device_class"], float(e["flops"]), p["t_full_s"]))
    alphas = []
    for key, seen in pts.items():
        by_dev = {}
        for dc, fl, t in seen:
            by_dev.setdefault(dc, (fl, t))
        devs = sorted(by_dev.items())
        for i in range(len(devs)):
            for j in range(i + 1, len(devs)):
                (d1, (f1, t1)), (d2, (f2, t2)) = devs[i], devs[j]
                if f1 != f2:
                    alphas.append({"pair": f"{d1}:{d2}", "point": "/".join(str(k) for k in key),
                                   "alpha": round(math.log(t1 / t2) / math.log(f2 / f1), 4)})
    if not alphas:
        return {"min": 1.0, "max": 1.0, "pairs": []}
    values = [a["alpha"] for a in alphas]
    return {"min": min(values), "max": max(values), "pairs": alphas}


def build(root: str, engines: List[str]) -> Dict[str, Any]:
    runs = read_runs(root, engines)
    singles = single_runs(runs)
    per, defaults = fit_level_factors(singles)
    terms = fit_pixel_terms(singles, runs)
    entries = fit_entries(singles, runs, terms, per, defaults)
    ctx = fit_context(runs)
    shares = fit_stream_share(runs, ctx, fit_buffers(runs))
    devices: Dict[str, Dict[str, Any]] = {}
    for e in entries.values():
        d = devices.setdefault(e["device_class"], {
            "device_type": e["device_type"], "architecture": e["architecture"], "flops": e.get("flops"),
        })
        d.update(ctx.get(e["device_class"], {}))
        if e["device_class"] in per:
            d["level_factors"] = per[e["device_class"]]
        if e["device_class"] in shares:
            d["stream_resident_share"] = shares[e["device_class"]]
    return {
        "about": "sd-server (stable-diffusion.cpp) time and memory per device class / family / precision, from "
                 "tools/diffusion_calibration.py (Bud spec 035 FRD §5.5.1)",
        "engines": engines,
        "buffers": fit_buffers(runs),
        "weights_mib": fit_weights(runs),
        "devices": {k: devices[k] for k in sorted(devices)},
        "level_factors": defaults["unet"],
        "level_factors_dit": defaults["dit"],
        "stream_resident_mib": fit_stream_resident(runs, ctx),
        "flops_exponent": fit_flops_exponent(entries),
        "entries": entries,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", help="tools/data/diffusion_runtime_runs")
    ap.add_argument("--engines", required=True, help="revisions to read, most trusted first, comma-separated")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "src", "llm_memory_calculator",
                                                  "diffusion_runtime", "calibration.json"))
    args = ap.parse_args(argv)
    data = build(args.runs, [e.strip() for e in args.engines.split(",") if e.strip()])
    with open(args.out, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(f"wrote {len(data['entries'])} entries for {len(data['devices'])} device classes to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
