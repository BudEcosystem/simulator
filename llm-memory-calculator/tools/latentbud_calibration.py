"""Fit LatentBud's sizing calibration from E0 measurements (Bud FRD-027 §21.15.5, study/embedding-memory).

Each E0 line is one fresh engine process at one (batch n, padded length L): its warmup peak (device bytes on a GPU,
RSS on a CPU) and the median forward-pass time. This tool fits, per family:

- memory per padded token on the device, as ``k x hidden`` bytes (+ ``s`` bytes per n·L² where the attention path
  stores scores or a mask): the largest per-model coefficient, so a plan never undercounts a calibrated family;
- pass time per (device class, precision, family): GPU ``max(floor, matmul/(eff(h)·peak) + attention/(attn_eff·peak))``,
  CPU the sum ``floor + ...`` (a CPU has no free parallelism), with ``eff(h) = eff · (hidden/768)^alpha`` and
  ``floor = floor_a + floor_b · layers`` ms; fitted on log error.

It prints each family's leave-one-model-out error (the hold-out check, T-EMB-19/20) and writes
``src/llm_memory_calculator/latentbud/calibration.json``.

usage: python tools/latentbud_calibration.py [--write]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from llm_memory_calculator.decision_runtime.calibration import peak_flops  # noqa: E402
from llm_memory_calculator.hardware.configs import HARDWARE_CONFIGS  # noqa: E402
from llm_memory_calculator.latentbud.facts import from_config  # noqa: E402

DATA = os.path.join(HERE, "data", "latentbud_e0")
FIXTURES = os.path.join(HERE, "..", "tests", "fixtures", "latentbud")
OUT = os.path.join(HERE, "..", "src", "llm_memory_calculator", "latentbud", "calibration.json")

#: what each E0 run's device was, as the plan sees it
DEVICES = {
    "NVIDIA L40S": ("L40S_48GB_GPU", "cuda", "half16", {"type": "cuda", "name": "L40S_48GB_GPU"}),
    "NVIDIA GeForce RTX 3060 Laptop GPU": (
        "RTX3060_LAPTOP_GPU", "cuda", "half16", {"type": "cuda", "name": "RTX3060_LAPTOP_GPU"}),
    # pnap: Xeon 6767P (Granite Rapids), 16 cores pinned in docker, float32; the host was shared (load 90-137 of 96)
    "cpu": ("cpu-intel-6-173", "cpu", "float32",
            {"type": "cpu", "name": "Intel(R) Xeon(R) 6767P", "cpu_flags": ["avx512f", "amx_bf16"]}),
}
CPU_THREADS = 16


def load():
    cells = []
    for name in sorted(os.listdir(DATA)):
        for line in open(os.path.join(DATA, name), errors="replace"):
            if line.startswith("E0 "):
                d = json.loads(line[3:])
                if d.get("ok"):
                    cells.append(d)
    out = {}
    for c in cells:  # a cell measured twice keeps its last run
        out[(c["model"], c.get("gpu") or "cpu", c["batch"], c["length"])] = c
    return list(out.values())


def facts_for(model, cache={}):
    if model not in cache:
        with open(os.path.join(FIXTURES, model.replace("/", "__"), "config.json")) as f:
            cache[model] = from_config(json.load(f), model=model)
    return cache[model]


def peak(device_key):
    cls, dtype, precision, device = DEVICES[device_key]
    hw = HARDWARE_CONFIGS.get(cls) if dtype == "cuda" else None
    return float(peak_flops(device, hw, precision, CPU_THREADS))


# ---- memory -------------------------------------------------------------------------------------------------------

def fit_memory(cells):
    """Per model and device: bytes per padded token and per n·L² (relative least squares, base free)."""
    by = defaultdict(list)
    for c in cells:
        by[(c["model"], c.get("gpu") or "cpu")].append(c)
    rows = []
    for (model, dev), cs in by.items():
        f = facts_for(model)
        tok = np.array([c["padded_tokens"] for c in cs], float)
        sq = np.array([c["batch"] * c["exact_length"] ** 2 for c in cs], float)
        key = "peak_device_bytes" if dev != "cpu" else "peak_rss_bytes"
        mem = np.array([c["warmup"][key] for c in cs], float)
        best = None
        for cols in ((np.ones_like(tok), tok), (np.ones_like(tok), tok, sq)):
            X = np.c_[cols]
            w = 1 / mem
            coef, *_ = np.linalg.lstsq(X * w[:, None], mem * w, rcond=None)
            err = float(np.max(np.abs(X @ coef / mem - 1)))
            if best is None or (len(coef) == 3 and coef[2] > 0 and best[1] - err > 0.02):
                best = (coef, err)
        coef, err = best
        rows.append(dict(model=model, device=dev, family=f.family, attn=sorted(set(sum((c["attn"] for c in cs), []))),
                         k=float(coef[1] / f.hidden), s=float(coef[2]) if len(coef) == 3 else 0.0, err=err))
    groups = defaultdict(list)
    for r in rows:
        dtype = DEVICES[r["device"]][1]
        groups[(dtype, DEVICES[r["device"]][2], r["family"], ",".join(r["attn"]))].append(r)
    memory = {}
    for (dtype, precision, family, attn), rs in sorted(groups.items()):
        ks = [r["k"] for r in rs]
        memory[f"{dtype}/{precision}/{family}/{attn}"] = {
            "k_bytes_per_hidden_token": round(max(ks), 2),
            "s_bytes_per_nL2": round(max(r["s"] for r in rs), 3),
            "k_spread": [round(min(ks), 2), round(max(ks), 2)],
            "fit_err_max": round(max(r["err"] for r in rs), 4),
            "models": sorted({r["model"] for r in rs}),
        }
    return memory, rows


# ---- time ---------------------------------------------------------------------------------------------------------

#: attention efficiency over matmul efficiency, where the data cannot separate them (no sequence long enough for the
#: n·L² term to matter): the ratio measured where it can (L40S, BERT family, bge-m3 to 8,192 tokens)
DEFAULT_ATTN_RATIO = 1.39
#: the attention term is identifiable when some cell spends at least this share of its FLOPs in attention
ATTN_IDENTIFIABLE_SHARE = 0.25


def _predict(p, X, cpu, alpha_fixed, attn_ratio=None):
    eff, a, b, attn_eff = p[0], p[1], p[2], p[3]
    if attn_ratio is not None:
        attn_eff = attn_ratio * eff
    alpha = alpha_fixed if alpha_fixed is not None else p[4]
    h, layers, mm, at, pk = X.T
    lin = mm / (eff * (h / 768.0) ** alpha * pk) + at / (attn_eff * pk)
    floor = (a + b * layers) / 1e3
    return floor + lin if cpu else np.maximum(floor, lin)


def _design(cs, device_key):
    pk = peak(device_key)
    X, t = [], []
    for c in cs:
        f = facts_for(c["model"])
        n, length = c["batch"], c["exact_length"]
        X.append([f.hidden, f.layers, f.matmul_flops(n, length), f.attention_flops(n, length), pk])
        t.append(c["pass_median_s"])
    return np.array(X, float), np.array(t, float)


def _fit_time(X, t, cpu, alpha_fixed, attn_ratio=None):
    p0 = [0.3, 0.5, 0.4, 0.4] + ([0.5] if alpha_fixed is None else [])
    lo = [1e-4, 0.0, 0.0, 1e-4] + ([0.0] if alpha_fixed is None else [])
    hi = [1.0, 500.0, 100.0, 2.0] + ([1.5] if alpha_fixed is None else [])
    r = least_squares(lambda p: np.log(_predict(p, X, cpu, alpha_fixed, attn_ratio) / t), p0, bounds=(lo, hi))
    p = r.x
    if attn_ratio is not None:
        p[3] = attn_ratio * p[0]
    return p


def _attn_ratio(X):
    """None when the cells identify the attention term; else the ratio to fix it at."""
    share = X[:, 3] / (X[:, 2] + X[:, 3])
    return None if share.max() >= ATTN_IDENTIFIABLE_SHARE else DEFAULT_ATTN_RATIO


def fit_time(cells, bert_alpha=None):
    by = defaultdict(list)
    for c in cells:
        by[(c.get("gpu") or "cpu", facts_for(c["model"]).family)].append(c)
    out, alphas = {}, {}
    # BERT first on each device: its spread of hidden sizes sets alpha, which the single-width families reuse
    for (dev, family), cs in sorted(by.items(), key=lambda kv: kv[0][1] != "bert"):
        cpu = DEVICES[dev][1] == "cpu"
        X, t = _design(cs, dev)
        widths = {facts_for(c["model"]).hidden for c in cs}
        layer_counts = {facts_for(c["model"]).layers for c in cs}
        alpha_fixed = None if len(widths) > 1 else alphas.get(dev, 0.5)
        ratio = _attn_ratio(X)
        p = _fit_time(X, t, cpu, alpha_fixed, ratio)
        if len(layer_counts) == 1:          # floor_a and floor_b are not separable: put it all per layer
            layers = next(iter(layer_counts))
            p[2] = (p[1] + p[2] * layers) / layers
            p[1] = 0.0
        alpha = float(p[4]) if alpha_fixed is None else float(alpha_fixed)
        if family == "bert":
            alphas[dev] = alpha
        err = np.abs(_predict(p, X, cpu, alpha) / t - 1)  # p[3] already holds the fixed-ratio value
        # leave one model out: refit without it, predict it
        loo = {}
        models = sorted({c["model"] for c in cs})
        if len(models) > 1:
            for m in models:
                keep = [c for c in cs if c["model"] != m]
                hold = [c for c in cs if c["model"] == m]
                Xk, tk = _design(keep, dev)
                kw = {facts_for(c["model"]).hidden for c in keep}
                pk = _fit_time(Xk, tk, cpu, None if len(kw) > 1 else alpha, _attn_ratio(Xk))
                ak = float(pk[4]) if len(kw) > 1 else alpha
                Xh, th = _design(hold, dev)
                e = np.abs(_predict(pk, Xh, cpu, ak) / th - 1)
                loo[m] = [round(float(np.median(e)) * 100, 1), round(float(e.max()) * 100, 1)]
        cls, dtype, precision, _ = DEVICES[dev]
        hw = HARDWARE_CONFIGS.get(cls, {}) if dtype == "cuda" else {}
        out[f"{cls}/{precision}/{family}"] = {
            "device_class": cls, "device_type": dtype, "precision": precision, "family": family,
            "architecture": str(hw.get("architecture") or ("cpu-avx512" if dtype == "cpu" else "unknown")).upper()
            if dtype == "cuda" else "cpu-avx512",
            "eff": round(float(p[0]), 4), "alpha": round(alpha, 3), "floor_a_ms": round(float(p[1]), 3),
            "floor_b_ms": round(float(p[2]), 4), "attn_eff": round(float(p[3]), 4),
            "threads": CPU_THREADS if dtype == "cpu" else None,
            "attn_basis": "fitted" if ratio is None else f"fixed at {ratio} x eff (no long sequences measured)",
            "cells": len(cs), "err_median_pct": round(float(np.median(err)) * 100, 1),
            "err_max_pct": round(float(err.max()) * 100, 1), "leave_one_out_pct": loo, "models": models,
            "contended": dtype == "cpu",
        }
    return out


HOST = {
    "about": "host memory: process + (admission threads + 2) tokenizer copies + the checkpoint as stored; "
             "E0 2026-12-15, every model over-predicted by 0-25% (CPU: activations are added on top)",
    "process_bytes": {"cuda": 1.5e9, "cpu": 1.0e9},
    # per vocabulary entry of one tokenizer copy: WordPiece/BPE below 120K entries, SentencePiece (XLM-R 250K: 269 MB),
    # Gemma3's 262K byte-fallback BPE (the engine's copies measured ~257 MB each; with the process, 450 MB fits both)
    "tokenizer_bytes_per_entry": {"small_vocab": 280, "large_vocab": 1080, "gemma3": 1720},
    "large_vocab_from": 120000,
    "under_load_bytes": 0.5e9,
}


# ---- request path (FRD §21.15.8) ------------------------------------------------------------------------------------

#: request-path runs: one file per device key of DEVICES, RT lines of the closed-loop load generator against a server
#: started with PATH_LIMITS (study/embedding-memory/retest/calib_path.json)
PATH_DATA = os.path.join(HERE, "data", "latentbud_path")
PATH_LIMITS = {"batch_size": 512, "max_batch_tokens": 32768}
PATH_PARAMS = ("h0_ms", "h_input_us", "h_token_us", "h_float_us", "h_b64_float_us", "net_ms", "overlap_k")


def _path_cells(device_key):
    f = os.path.join(PATH_DATA, f"{device_key.replace(' ', '_')}.log")
    if not os.path.exists(f):
        return []
    cells, limits = [], None
    for line in open(f):
        if line.startswith("SRV "):
            limits = json.loads(line[4:]).get("limits")
        elif line.startswith("RT ") and '"mean_ms": null' not in line:
            cells.append({**json.loads(line[3:]), "limits": limits})
    return cells


def _path_predict(p, cells, timer_for):
    from llm_memory_calculator.latentbud.plan import closed_loop_ms, request_path_ms

    path = dict(zip(PATH_PARAMS, p))
    out = []
    for c in cells:
        f = facts_for(c["model"])
        timer = timer_for(f)
        L = int(c["L"])
        lim = c.get("limits") or PATH_LIMITS
        n_cap = max(1, min(lim["batch_size"], lim["max_batch_tokens"] // L))
        out_per = f.hidden if c.get("task", "embed") == "embed" else 1
        h = request_path_ms(path, int(c["n"]), L, out_per, c.get("encoding", "float"))
        out.append(closed_loop_ms(int(c["C"]), int(c["n"]), L, n_cap, timer.pass_s, timer.floor_s, h, path["net_ms"],
                                  path["overlap_k"]))
    return np.array(out)


def fit_request_path(time):
    """Per device: h0, h_input, h_token, h_float, h_b64_float and net, least squares on log error of the mean latency,
    with the pass time from the device's own time calibration (bert family)."""
    from llm_memory_calculator.latentbud.calibration import TimeEntry
    from llm_memory_calculator.latentbud.plan import _Timer

    out = {}
    for device_key, (cls, dtype, precision, device) in DEVICES.items():
        cells = _path_cells(device_key)
        if not cells:
            continue
        e = time.get(f"{cls}/{precision}/bert")
        entry = TimeEntry(key="fit", device_class=cls, device_type=dtype, architecture=str(e.get("architecture") or ""),
                          precision=precision, family="bert", eff=e["eff"], alpha=e["alpha"],
                          floor_a_ms=e["floor_a_ms"], floor_b_ms=e["floor_b_ms"], attn_eff=e["attn_eff"],
                          threads=e.get("threads"))
        pk = peak(device_key)

        def timer_for(f, entry=entry, pk=pk, cpu=(dtype == "cpu")):
            return _Timer(f, entry, pk, cpu)

        meas = np.array([c["mean_ms"] for c in cells])
        res = least_squares(lambda p: np.log(_path_predict(p, cells, timer_for) / meas),
                            x0=[1.0, 100.0, 0.5, 0.02, 0.01, 2.0, 2.0],
                            bounds=([0, 0, 0, 0, 0, 0, 1.0], [np.inf] * 6 + [20.0]))
        pred = _path_predict(res.x, cells, timer_for)
        err = np.abs(pred / meas - 1)
        out[cls] = {"device_class": cls, "device_type": dtype,
                    **{k: round(float(v), 4) for k, v in zip(PATH_PARAMS, res.x)},
                    "cells": len(cells), "err_median_pct": round(float(np.median(err)) * 100, 1),
                    "err_max_pct": round(float(err.max()) * 100, 1)}
        for c, p_ in zip(cells, pred):
            print(f"    path {cls:22s} n={c['n']:>3} L={c['L']:>4} C={c['C']:>3} {c.get('encoding','float'):6s} "
                  f"meas {c['mean_ms']:8.2f} pred {p_:8.2f} ratio {c['mean_ms']/p_:.2f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    cells = load()
    memory, rows = fit_memory(cells)
    time = fit_time(cells)
    request_path = fit_request_path(time)
    print("== memory (bytes per hidden per padded token; per n·L²)")
    for k, v in memory.items():
        print(f"  {k:48s} k={v['k_bytes_per_hidden_token']:6.2f} spread={v['k_spread']} s={v['s_bytes_per_nL2']:.3f} "
              f"err<={v['fit_err_max']*100:.1f}%  {len(v['models'])} models")
    print("== pass time")
    for k, v in time.items():
        print(f"  {k:44s} eff={v['eff']:.3f} alpha={v['alpha']:.2f} floor={v['floor_a_ms']:.2f}+{v['floor_b_ms']:.3f}/layer"
              f" attn_eff={v['attn_eff']:.3f} err med/max {v['err_median_pct']}/{v['err_max_pct']}%")
        for m, e in v["leave_one_out_pct"].items():
            print(f"      hold-out {m:45s} med/max {e[0]}/{e[1]}%")
    print("== request path")
    for k, v in request_path.items():
        print(f"  {k:24s} " + " ".join(f"{p}={v[p]}" for p in PATH_PARAMS)
              + f" err med/max {v['err_median_pct']}/{v['err_max_pct']}% ({v['cells']} cells)")
    if a.write:
        doc = {
            "about": "LatentBud sizing calibration, fitted by tools/latentbud_calibration.py from E0 "
                     "(Bud FRD-027 §21.15.5; LatentBud PR #7, bounded mode)",
            "measured": "2026-12-15", "memory": memory, "time": time, "host": HOST, "request_path": request_path,
        }
        with open(OUT, "w") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
            f.write("\n")
        print("wrote", OUT)


if __name__ == "__main__":
    main()
