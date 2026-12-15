#!/usr/bin/env python3
"""Turn Bud spec 035's IG3 L40S runs into calibration runs (``tools/data/diffusion_runtime_runs``).

    python tools/diffusion_ig3_import.py \\
        <bud-runtime>/specs/035-image-generation-engine/spikes/sdcpp/raw/ig3-l40s.txt \\
        ~/.cache/bud-sd035/ig3/logs
    python tools/diffusion_calibration.py tools/data/diffusion_runtime_runs --engines 682da3a,...

``ig3-l40s.txt`` (``ig3-bench.py``) holds one JSON object per sd-server run: its args, HAMi slice, and per phase
(load, idle, one size each) the client times and the VRAM and host memory sampled in the pod. The per-stage engine
times and the weights and compute buffers are in each run's ``sd-server -v`` log, kept beside the spike
(``~/.cache/bud-sd035/ig3/logs/<name>.log``), not in git. This reader does what ``ig3-summary.py`` does: it splits a
log into requests at each ``vae_decode completed`` and gives each phase its requests in order. It then writes one
calibration run per (run, size), the shape ``diffusion_calibration.py`` reads (IG1's runs came from ``memcalib.py``):

- ``run.json``: family (the calibration family: ``sd3-medium`` and ``sd3-large`` time apart), precision, size, steps,
  cfg (from the server's startup args, D-5), slice, VRAM peak and held (the idle phase), host anon peak, the client
  times and their median, the median engine ``sample`` and ``vae_decode`` times of the measured requests (the first
  of each size is a warm-up), and ``level``;
- ``engine.log``: that phase's memory and stage lines only (weights, compute buffers, budget, moved weights,
  segmented execution, stage times).

``level`` is taken from IG3_RESULTS' "What the engine did" column (``LEVELS``), not inferred from the log: the log says
when weights moved, not whether the DiT itself had to stream (Qwen Image at 18,000 MiB moved weights without a
segmented graph and ran x2.4). Runs with flags no plan sets (``--clip-on-cpu``, ``--offload-to-cpu``, LoRA, two
clients) are not imported; ``--vae-tiling`` is (the tiled level).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import sys
from typing import Any, Dict, List

ENGINE = "682da3a"
DEVICE_DIR = "l40s"
SOURCE = "spikes/sdcpp/raw/ig3-l40s.txt (ltm, ig3-bench.py, 2026-12-09/10)"
#: run name -> (calibration family, precision); the q4 GGUFs are q4_K (FLUX.1, Z-Image, Qwen Image q4_K_M) or q4_0
RUNS = {
    "flux1-q8": ("flux1", "q8_0"), "flux1-q4": ("flux1", "q4_k"),
    "klein-q8": ("flux2", "q8_0"), "klein-q4": ("flux2", "q4_0"),
    "zimage-q8": ("zimage", "q8_0"), "zimage-q4": ("zimage", "q4_k"),
    "sd35m-q8": ("sd3-medium", "q8_0"), "sd35m-q4": ("sd3-medium", "q4_0"),
    "sd35l-q8": ("sd3-large", "q8_0"), "sd35l-q4": ("sd3-large", "q4_0"),
    "qwen-q8": ("qwenimage", "q8_0"), "qwen-q4": ("qwenimage", "q4_k"),
}
#: IG3_RESULTS "Smallest slice" and "Engine flags" tables: what the engine did at each slice below the full one
LEVELS = {
    "flux1-q8-vae-tiling": "tiled",
    "flux1-q8-slice22700": "full", "flux1-q8-slice15600": "evict", "flux1-q8-slice8000": "stream",
    "klein-q8-slice11700": "full", "klein-q8-slice6000": "stream",
    "zimage-q8-slice15000": "full", "zimage-q8-slice8000": "evict",
    "sd35m-q8-slice14200": "full", "sd35m-q8-slice6000": "evict",
    "sd35l-q8-slice20200": "full", "sd35l-q8-slice11000": "evict",
    "qwen-q8-slice33800": "full", "qwen-q8-slice18000": "stream",
}
_KEEP = re.compile(r"load_\w+: [\d.]+ MiB params|compute buffer size|available weight/compute budget|"
                   r"moved [\d.]+ MiB of weights|segmented execution|(encode_prompt|sample|vae_decode) completed in|"
                   r"commit [0-9a-f]+")
_STAGE = re.compile(r"\[I\] (encode_prompt|sample|vae_decode) completed in ([\d.]+) (ms|s)\b")


def _base(name: str) -> str:
    for suffix in ("-vae-tiling",):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return re.sub(r"-slice\d+$", "", name)


def split_requests(lines: List[str]) -> List[List[str]]:
    """The log's lines per request: everything up to and including each ``vae_decode completed``."""
    reqs: List[List[str]] = [[]]
    for raw in lines:
        for line in raw.replace("\r", "\n").replace("\x1b[K", "\n").split("\n"):
            if not line.strip():
                continue
            reqs[-1].append(line)
            if "vae_decode completed in" in line:
                reqs.append([])
    return [r for r in reqs if r]


def _stage_s(req: List[str], stage: str) -> float:
    total = 0.0
    for line in req:
        m = _STAGE.search(line)
        if m and m.group(1) == stage:
            total += float(m.group(2)) / (1000.0 if m.group(3) == "ms" else 1.0)
    return total


def _arg(args: List[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def convert(raw_path: str, logs: str, out_root: str) -> List[str]:
    records: Dict[str, Dict[str, Any]] = {}
    with open(raw_path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("phases") and not r.get("error"):
                    records[r["name"]] = r                 # a rerun replaces an earlier attempt
    written = []
    for name, r in sorted(records.items()):
        base = _base(name)
        if base not in RUNS or (name != base and name not in LEVELS):
            continue
        family, precision = RUNS[base]
        log_path = os.path.join(logs, f"{name}.log")
        if not os.path.isfile(log_path):
            raise SystemExit(f"no engine log for {name} at {log_path}")
        with open(log_path, errors="replace") as f:
            reqs = split_requests(f.read().splitlines())
        steps, cfg = int(_arg(r["args"], "--steps")), float(_arg(r["args"], "--cfg-scale"))
        idle = next((p for p in r["phases"] if p["label"] == "idle"), None)
        i = 0
        for ph in r["phases"]:
            mine = reqs[i:i + len(ph["reqs"])]
            i += len(ph["reqs"])
            if ph["label"] in ("load", "idle") or not ph["reqs"]:
                continue
            measured = mine[1:] if len(mine) > 1 else mine
            # a truncated log (flux1-q8's ends inside the first load) leaves a phase without its requests: the run
            # keeps its client times and memory, without a stage split or an engine log
            split = len(mine) == len(ph["reqs"]) and all(_stage_s(q, "sample") > 0 for q in measured)
            size = int(ph["w"])
            run = {
                "model": f"IG3 {name} ({r['model']})",
                "family": family, "precision": precision, "width": size, "height": size, "steps": steps, "cfg": cfg,
                "flags": list(r.get("extra") or []), "processes": 1, "threads": None, "clients": 1,
                "slice_mib": r["slice_mib"], "gpu_mib_before": r.get("vram_before") or 0,
                "gpu_mib_peak": ph["vram_max"], "gpu_mib_held": (idle or ph)["vram_min"],
                "ram_peak_mib": ph.get("anon_max_mib"),
                "secs": [q["s"] for q in ph["reqs"]], "t_image_s": ph["median_s"],
                "stages": {
                    "sample_s": round(statistics.median(_stage_s(q, "sample") for q in measured), 4),
                    "decode_s": round(statistics.median(_stage_s(q, "vae_decode") for q in measured), 4),
                    "encode_s": round(statistics.median(_stage_s(q, "encode_prompt") for q in measured), 4),
                } if split else None,
                "level": LEVELS.get(name, "full"),
                "source": SOURCE,
            }
            cdir = os.path.join(out_root, ENGINE, DEVICE_DIR, f"ig3-{name}-{size}")
            os.makedirs(cdir, exist_ok=True)
            with open(os.path.join(cdir, "run.json"), "w") as f:
                json.dump(run, f, indent=2)
                f.write("\n")
            if split:
                with open(os.path.join(cdir, "engine.log"), "w") as f:
                    f.write("\n".join(line for q in mine for line in q if _KEEP.search(line)) + "\n")
            written.append(cdir)
    return written


#: Bud spec 035 D-18: FLUX.1-schnell from its diffusers repository on pnap-infer's Xeon 6767P (``ig3-cpu-bench.py``)
CPU_DEVICE_DIR = "xeon6767p"
CPU_SOURCE = "spikes/sdcpp/raw/ig3-cpu-pnap.jsonl (pnap-infer, ig3-cpu-bench.py, 2026-12-10)"
CPU_RUNS = {"flux1": ("flux1", "q8_0")}
#: (family, precision, steps, model) of each name prefix; IG3's runs are FLUX.1-schnell's diffusers repository at
#: ``--type q8_0``, IG4's (spec 035 IG4.2, ``ig4-cpu-bench.py``) the GGUF files at their stored type, no ``--type``
CPU_SETS = {
    "ig3": (CPU_SOURCE, {"flux1": ("flux1", "q8_0", 4, "FLUX.1-schnell diffusers, --type q8_0")}),
    "ig4": ("spikes/sdcpp/raw/ig4-cpu-pnap.jsonl (pnap-infer, ig4-cpu-bench.py, 2026-12-15)", {
        "klein8": ("flux2", "q8_0", 4, "FLUX.2 klein 4B GGUF q8_0 + Qwen3-4B q8_0"),
        "klein4": ("flux2", "q4_0", 4, "FLUX.2 klein 4B GGUF q4_0 + Qwen3-4B q8_0"),
        "zimage8": ("zimage", "q8_0", 8, "Z-Image-Turbo GGUF q8_0 + Qwen3-4B q8_0"),
        "zimage4": ("zimage", "q4_k", 8, "Z-Image-Turbo GGUF q4_K + Qwen3-4B q8_0"),
    }),
}


def convert_cpu(raw_path: str, logs: str, out_root: str, run_set: str = "ig3") -> List[str]:
    """One calibration run per (thread count, size) of ``ig3-cpu-bench.py``'s records: 4 steps, cfg 1, ``--type q8_0``.

    Each record holds its client times per size (all measured: a CPU has no first-request warm-up beyond the
    engine's own preload image, which runs before ``preloaded model`` and is dropped) and the process's peak
    anonymous memory. The log's requests follow the record's sizes in order.
    """
    written = []
    with open(raw_path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    source, runs = CPU_SETS[run_set]
    for r in records:
        family, precision, steps, model = runs[r["name"].split("-")[0]]
        with open(os.path.join(logs, f"{r['name']}.log"), errors="replace") as f:
            lines = f.read().splitlines()
        start = next((i for i, line in enumerate(lines) if "preloaded model in" in line), -1) + 1
        reqs = split_requests(lines[start:])
        # the preload image's VAE decode can finish after "preloaded model in": that tail is no request of the record
        while reqs and not any("sample completed" in line for line in reqs[0]):
            reqs.pop(0)
        i = 0
        for size, times in r["phases"].items():
            mine = reqs[i:i + len(times)]
            i += len(times)
            secs = [t for t, code in times if code == 200]
            if not secs or len(mine) != len(times):
                continue
            run = {
                "model": f"{run_set.upper()} CPU {r['name']} ({model})",
                "family": family, "precision": precision, "width": int(size), "height": int(size), "steps": steps,
                "cfg": 1.0, "flags": [], "processes": 1, "threads": r["threads"], "clients": 1,
                "load_s": r["load_s"], "secs": secs, "t_image_s": round(statistics.median(secs), 2),
                "stages": {
                    "sample_s": round(statistics.median(_stage_s(q, "sample") for q in mine), 4),
                    "decode_s": round(statistics.median(_stage_s(q, "vae_decode") for q in mine), 4),
                    "encode_s": round(statistics.median(_stage_s(q, "encode_prompt") for q in mine), 4),
                },
                "level": "full",
                "source": source,
            }
            if int(size) == max(int(k) for k in r["phases"]):
                # the process's peak is the whole record's, reached at its largest size
                run["ram"] = {"idle_anon_mib": r["idle_anon_mib"], "peak_anon_mib": r["peak_anon_mib"]}
            cdir = os.path.join(out_root, ENGINE, CPU_DEVICE_DIR, f"{run_set}-{r['name']}-{size}")
            os.makedirs(cdir, exist_ok=True)
            with open(os.path.join(cdir, "run.json"), "w") as f:
                json.dump(run, f, indent=2)
                f.write("\n")
            with open(os.path.join(cdir, "engine.log"), "w") as f:
                f.write("\n".join(line for q in mine for line in q if _KEEP.search(line)) + "\n")
            written.append(cdir)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("raw", help="spikes/sdcpp/raw/ig3-l40s.txt")
    ap.add_argument("logs", help="the directory of <run>.log engine logs")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "data", "diffusion_runtime_runs"))
    ap.add_argument("--cpu", action="store_true", help="the raw file is ig3-cpu-pnap.jsonl (D-18 CPU runs)")
    ap.add_argument("--ig4-cpu", action="store_true", help="the raw file is ig4-cpu-pnap.jsonl (IG4.2 GGUF CPU runs)")
    args = ap.parse_args(argv)
    if args.cpu or args.ig4_cpu:
        run_set = "ig4" if args.ig4_cpu else "ig3"
        ddir = os.path.join(args.out, ENGINE, CPU_DEVICE_DIR)
        for old in [d for d in os.listdir(ddir) if d.startswith(run_set + "-")] if os.path.isdir(ddir) else []:
            shutil.rmtree(os.path.join(ddir, old))
        written = convert_cpu(args.raw, args.logs, args.out, run_set)
        print(f"wrote {len(written)} {run_set.upper()} CPU runs under {ddir}")
        return 0
    ddir = os.path.join(args.out, ENGINE, DEVICE_DIR)
    for old in [d for d in os.listdir(ddir) if d.startswith("ig3-")] if os.path.isdir(ddir) else []:
        shutil.rmtree(os.path.join(ddir, old))
    written = convert(args.raw, args.logs, args.out)
    print(f"wrote {len(written)} IG3 runs under {ddir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
