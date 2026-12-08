#!/usr/bin/env python3
"""Seed ``tools/data/diffusion_runtime_runs/`` from the sd-server spike's raw files (Bud spec 035, spikes/sdcpp/raw/).

    python tools/diffusion_seed_spike.py <bud-runtime>/specs/035-image-generation-engine/spikes/sdcpp/raw

One-off: it converts the spike's formats into the layout ``tools/diffusion_calibration.py`` reads,

    <engine sha>/<device>/device.json                 the device, as budsim describes it
    <engine sha>/<device>/<config>/run.json           what was run and what was measured
    <engine sha>/<device>/<config>/engine.log         the engine's own ``-v`` memory lines, where they were kept

Engine revisions: the 2026-12-08 GPU runs (memory calibration and concurrency sweeps) ran ``master-cuda`` at upstream
``682da3a``; the 2026-11-27 spike ran ``e637c7b``; the CPU runs used ``master-vulkan`` at revisions nobody recorded,
kept under the date they ran. The 11-27 per-stage splits (sampling vs VAE decode) are copied from RESULTS.md's table,
since the 11-27 raw JSON files are partly unreadable (unescaped control characters) and hold no stage times.
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "diffusion_runtime_runs")

DEVICES = {
    "l40s": {"type": "cuda", "name": "NVIDIA L40S", "mem_per_GPU_in_GB": 46},
    "rtx3050": {"type": "cuda", "name": "NVIDIA GeForce RTX 3050 Laptop GPU", "mem_per_GPU_in_GB": 4},
    "xeon6767p": {"type": "cpu", "name": "Intel(R) Xeon(R) 6767P", "cpu_amx": True, "cpu_avx512": True,
                  "physical_cores": 64, "numa_nodes": 1},
}
#: config name prefix -> (model, family, precision)
MODELS = {
    "turbo": ("Green-Sky/SD-Turbo-GGUF sd_turbo-f16-q8_0.gguf", "sd2", "q8_0"),
    "sd15": ("stable-diffusion-v1-5/stable-diffusion-v1-5 (fp16 diffusers)", "sd1", "f16"),
    "sdxl": ("sd_xl_base_1.0.safetensors + sdxl-vae-fp16-fix", "sdxl", "f16"),
}


def _write(sha: str, device: str, config: str, run: dict, log=None) -> None:
    ddir = os.path.join(OUT, sha, device)
    os.makedirs(os.path.join(ddir, config), exist_ok=True)
    with open(os.path.join(ddir, "device.json"), "w") as f:
        json.dump(DEVICES[device], f, indent=2)
        f.write("\n")
    with open(os.path.join(ddir, config, "run.json"), "w") as f:
        json.dump(run, f, indent=2)
        f.write("\n")
    if log:
        with open(os.path.join(ddir, config, "engine.log"), "w") as f:
            for line in log:
                if "MB/s" in line and "|" in line:          # download progress bars, not engine lines
                    continue
                f.write(line.replace("\x1b[K", "") + "\n")


def _model(name: str) -> dict:
    model, family, precision = MODELS[name.split("-")[0]]
    return {"model": model, "family": family, "precision": precision}


def memcalib(raw: str, fname: str, device: str) -> None:
    with open(os.path.join(raw, fname)) as f:
        for line in f:
            r = json.loads(line)
            run = {
                **_model(r["name"]), "width": r["size"], "height": r["size"], "steps": r["steps"], "cfg": r["cfg"],
                "flags": r["extra"], "processes": 1, "threads": None, "clients": 1,
                "slice_mib": r["gpumem_slice"], "gpu_mib_before": r["gpu_mib_before"],
                "gpu_mib_peak": r["gpu_mib_peak"], "gpu_mib_held": r["gpu_mib_idle_after"],
                "ram_peak_mib": r["ram_peak_mib"], "secs": r["secs"], "t_image_s": r["warm_s"],
                "source": f"spikes/sdcpp/raw/{fname} ({r['cluster']}, memcalib.py, 2026-12-08)",
            }
            _write("682da3a", device, r["name"], run, r.get("engine_mem_log"))


def gpu_sweep(raw: str, fname: str, device: str, prefix: str) -> None:
    """``gpu-*-concurrency.txt``: one JSON line per load, each followed by its GPU utilisation line."""
    loads = {}
    last = None
    with open(os.path.join(raw, fname)) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                last = json.loads(line)
                label = last["label"]
                loads.setdefault(label, []).append({
                    "clients": last["C"], "requests": last["N"], "images_per_min": last["images_per_min"],
                    "p50_s": last["p50_s"], "p95_s": last["p95_s"], "status": last["status"],
                })
            elif line.startswith("gpu_util_mean") and last is not None:
                util = line.split()[0].split("=")[1].rstrip("%")
                loads[last["label"]][-1]["gpu_util"] = float(util) / 100.0
    for label, rows in loads.items():
        parts = label.split("-")                       # l40s-2x-sd15-512 | gpu-sd15-768
        procs = int(parts[1].rstrip("x")) if parts[1].endswith("x") else 1
        name = "-".join(parts[2:] if parts[1].endswith("x") else parts[1:])
        size = int(name.split("-")[1])
        steps, cfg = (1, 1) if name.startswith("turbo") else (20, 7)
        run = {
            **_model(name), "width": size, "height": size, "steps": steps, "cfg": cfg, "flags": [],
            "processes": procs, "threads": None, "loads": rows,
            "source": f"spikes/sdcpp/raw/{fname} (closed-loop sweep, 2026-12-08)",
        }
        _write("682da3a", device, f"sweep-{name}-{procs}proc", run)


def cpu_sweep(raw: str) -> None:
    rows = {}
    with open(os.path.join(raw, "cpu-concurrency.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            rows.setdefault(r["label"].replace("-qfull", ""), []).append(r)
    for label, loads in rows.items():
        procs, threads = (int(x) for x in label.split("-")[1].split("x"))
        run = {
            **_model("turbo"), "width": 512, "height": 512, "steps": 1, "cfg": 1, "flags": [],
            "processes": procs, "threads": threads,
            "loads": [{"clients": r["C"], "requests": r["N"], "images_per_min": r["images_per_min"],
                       "p50_s": r["p50_s"], "p95_s": r["p95_s"], "status": r["status"]} for r in loads],
            "source": "spikes/sdcpp/raw/cpu-concurrency.jsonl (closed-loop sweep, 2026-12-02; shared node, load ~21)",
        }
        _write("master-vulkan-2026-12-02", "xeon6767p", f"sweep-turbo-512-{procs}x{threads}", run)


def cpu_memshare(raw: str) -> None:
    path = os.path.join(raw, "memshare-cpu.jsonl")
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            idle = r["idle_after_warm"]["srv-0"]
            phases = r["phases"]
            one = next(p for p in phases if p["C"] == 1 and p["n"] == 1)
            run = {
                **_model(r["name"].removeprefix("cpu-")), "width": r["size"], "height": r["size"],
                "steps": r["steps"], "cfg": r["cfg"], "flags": r["extra"], "processes": r["pods"],
                "threads": r["threads"], "clients": 1,
                "t_image_s": one["p50"],
                "ram": {"idle_anon_mib": idle["anon_mib"], "idle_file_mib": idle["file_mib"],
                        "peak_anon_mib": max(p["mem"]["srv-0"]["anon_mib"] for p in phases),
                        "peak_file_mib": max(p["mem"]["srv-0"]["file_mib"] for p in phases)},
                "loads": [{"clients": p["C"], "images_per_call": p["n"], "images_per_min": p["images_per_min"],
                           "p50_s": p["p50"], "p95_s": p["p95"]} for p in phases],
                "source": "spikes/sdcpp/raw/memshare-cpu.jsonl (memshare.py, 2026-12-08)",
            }
            _write("master-vulkan-2026-12-08", "xeon6767p", f"memshare-{r['name']}-{r['threads']}t", run,
                   r.get("engine_log", {}).get("srv-0"))


def gpu_memshare(raw: str) -> None:
    """``memshare-l40s.jsonl``: VRAM and host process memory per pod under load (1-8 clients, 4 images per call,
    edits), and two SD1.5 1024^2 replicas on one L40S (D-13). Text-to-image phases with one image per call become
    the closed-loop loads; the host figures are the pod's anonymous memory (page cache excluded). Engine logs are not
    kept: they are the last 30 lines and mix edit and text-to-image buffers. The co-tenant and slice-below-peak runs
    are not seeded (out of IG1, and a deliberately broken slice)."""
    path = os.path.join(raw, "memshare-l40s.jsonl")
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "error" in r or not r["name"].startswith(("turbo", "sd15", "sdxl", "pair-")):
                continue
            name = r["name"].removeprefix("pair-")
            txt = [p for p in r["phases"] if p["route"] == "txt" and p["n"] == 1]
            edits = [p for p in r["phases"] if p["route"] != "txt"]
            pods = sorted(r["idle_after_warm"])
            run = {
                **_model(name), "width": r["size"], "height": r["size"], "steps": r["steps"], "cfg": r["cfg"],
                "flags": r["extra"], "processes": r["pods"], "threads": None, "slice_mib": r["gpumem_slice"],
                # each phase is one burst of C..8 requests, not a steady closed loop: its p50 is not C x t_image
                "burst": True,
                "loads": [{"clients": p["C"], "requests": p["images"], "images_per_min": p["images_per_min"],
                           "p50_s": p["p50"], "p95_s": p["p95"]} for p in txt],
                "under_load": {
                    "gpu_mib": max(p["mem"][s]["gpu_mib"] for p in r["phases"] if p["route"] == "txt" for s in pods),
                    "host_idle_anon_mib": max(r["idle_after_warm"][s]["anon_mib"] for s in pods),
                    "host_peak_anon_mib": max(p["mem"][s]["anon_mib"] for p in r["phases"]
                                              if p["route"] == "txt" for s in pods),
                    "host_peak_file_mib": max(p["mem"][s]["file_mib"] for p in r["phases"] for s in pods),
                },
                "source": "spikes/sdcpp/raw/memshare-l40s.jsonl (ltm, memshare.py, 2026-12-08)",
            }
            if edits:
                run["under_load"]["edits"] = {
                    "gpu_mib": max(p["mem"][s]["gpu_mib"] for p in edits for s in pods),
                    "host_peak_anon_mib": max(p["mem"][s]["anon_mib"] for p in edits for s in pods),
                    "loads": [{"clients": p["C"], "images_per_min": p["images_per_min"], "p50_s": p["p50"]}
                              for p in edits],
                }
            _write("682da3a", "l40s", f"memshare-{r['name']}", run)


def spike_1127() -> None:
    """RESULTS.md, "Results (seconds per image, warm)", engine e637c7b."""
    src = "spikes/sdcpp/RESULTS.md, results table (2026-11-27, engine e637c7b)"
    gpu = [
        ("spike-turbo-512", "turbo", 512, 1, 1, 0.70, None),
        ("spike-sd15-512", "sd15", 512, 20, 7, 6.6, {"sample_s": 6.0, "decode_s": 0.5}),
        ("spike-sd15-1024", "sd15", 1024, 20, 7, 32.9, {"decode_s": 2.3}),
    ]
    for name, m, size, steps, cfg, t, stages in gpu:
        run = {**_model(m), "width": size, "height": size, "steps": steps, "cfg": cfg, "flags": [], "processes": 1,
               "threads": None, "clients": 1, "t_image_s": t, "source": src}
        if stages:
            run["stages"] = stages
        _write("e637c7b", "rtx3050", name, run)
    cpu = [
        ("spike-turbo-512-16t", "turbo", 1, 1, 16, 12.1, {"sample_s": 2.5, "decode_s": 9.2}),
        ("spike-sd15-512-16t", "sd15", 20, 7, 16, 88.0, {"sample_s": 78.0, "decode_s": 9.5}),
        ("spike-sd15-512-32t-10steps", "sd15", 10, 7, 32, 46.0, {"sample_s": 31.0, "decode_s": 15.0}),
        ("spike-sd15-512-64t-10steps", "sd15", 10, 7, 64, 38.0, {"sample_s": 22.0, "decode_s": 16.0}),
    ]
    for name, m, steps, cfg, threads, t, stages in cpu:
        run = {**_model(m), "width": 512, "height": 512, "steps": steps, "cfg": cfg, "flags": [], "processes": 1,
               "threads": threads, "clients": 1, "t_image_s": t, "stages": stages,
               "source": src + "; shared node, load average 5-8"}
        _write("e637c7b", "xeon6767p", name, run)


def main(raw: str) -> None:
    memcalib(raw, "memcalib-l40s.jsonl", "l40s")
    memcalib(raw, "memcalib-rtx3050.jsonl", "rtx3050")
    gpu_sweep(raw, "gpu-l40s-concurrency.txt", "l40s", "l40s")
    gpu_sweep(raw, "gpu-rtx3050-concurrency.txt", "rtx3050", "gpu")
    cpu_sweep(raw)
    cpu_memshare(raw)
    gpu_memshare(raw)
    spike_1127()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
