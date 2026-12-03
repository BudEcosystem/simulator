#!/usr/bin/env python3
"""Write ``decision_runtime/calibration.json`` from Bud-Decision-Runtime's decision-benchmark results (Bud spec 031 D-45).

    python tools/decision_calibration.py --runtime 0.1.0 \\
        <runtime>/engine/bench/decision_bench/baselines/{rtx3050,xeon6767p-16t,gtx1650,i7-11370h-4t}-*-new.json

For each result file: the family (``model``), the machine (its GPU, or its CPU's features and the engine's
``threads=``), the precision the engine ran in (``auto`` is resolved by the same rule as the sizing), and the
saturated throughput of the ``typical`` load (16 closed-loop clients, 3 questions of 60 words). The efficiency is
tokens/s x FLOPs per token / the device's peak; ``t_pass_min_ms`` is the one-question latency at one client.

A load the runtime mostly shed (503) is not a measurement of its saturated throughput: the rejected requests' handling
competes for the same cores (on a CPU replica, its compute threads), and the few requests that succeed are too small
a sample. Such a result makes no entry (``unclean``); the tests apply the same rule to the loads they compare against.

Peak memory (``memory``, recorded from runtime v0.1.1) becomes ``act_bytes_per_token`` and ``context_bytes`` when a
result carries it; without it the sizing keeps its analytic activation figure.

DM5 (Bud spec 031 FRD §5.18.6): ``--runs DIR`` adds one entry per model and device class from sizing runs laid out as
``DIR/<machine>/<model>/{facts.json, measured.json, run.txt}`` (the DM5 spike's ``measure.py``: a probe P and the
workloads W1-W4, each with single calls and a closed-loop curve; ``facts.json`` is the model's catalog entry, C11).
An entry carries the model, its backbone kind and the cost basis its ``eff`` divides, so the sizing uses it for that
model (calibration step 1) and, at the lowest efficiency of the kind, for other models of the backbone (step 3):

    python tools/decision_calibration.py --runtime 0.2.0 --keep \
        --runs tools/data/decision_runtime_runs/0.2.0 --cost-basis qwen3_5:cpu=layer_width --rows-alone gevva

``eff`` = W1's best calls/s x the call's work (its FLOPs, x the layer-width scale where the basis says so) / the
device's peak; ``t_pass_min_ms`` = the probe's single-call median (per row for a family whose rows run alone). The
probe also sets the layout's per-row template tokens, and W1 a one_sequence model's per-question ones, before the
call's work is counted: the same facts the runtime's catalog will carry.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

from llm_memory_calculator.decision_runtime import calibration, families
from llm_memory_calculator.decision_runtime.families import BRANCH, ONE_SEQUENCE
from llm_memory_calculator.decision_runtime.plan import (
    MAX_PASS_TOKENS,
    call_work,
    resolve_hardware,
)
from llm_memory_calculator.decision_runtime.precision import PRECISIONS, choose

#: question tokens assumed per question of a branch (Kev) benchmark call, to split its tokens between state and questions
_BRANCH_QUESTION_TOKENS = 10
#: a load is a clean measurement when at least this share of its requests succeeded, and at least this many did
MIN_OK_SHARE = 0.9
MIN_OK_REQUESTS = 100


def _device(machine: Dict[str, Any], engine: str) -> Dict[str, Any]:
    gpu = str(machine.get("gpu") or "").split(",")[0].strip()
    if gpu and "device=cpu" not in engine:
        return {"type": "cuda", "name": gpu}
    features = [str(f).lower() for f in machine.get("cpu_features") or []]
    return {"type": "cpu", "name": machine.get("cpu"), "cpu_features": features}


def _threads(engine: str) -> Optional[int]:
    m = re.search(r"threads=(\d+)", engine)
    return int(m.group(1)) if m else None


def _precision(engine: str, device: Dict[str, Any], hardware) -> str:
    """The precision the engine ran in: the first bare word after the engine's name (``basal half16 device=cuda``),
    ``auto`` resolved by the sizing's own rule. Raises on a precision the sizing does not know (``int8`` included)."""
    words = [w for w in engine.split()[1:] if "=" not in w]
    asked = words[0].lower() if words else "auto"
    if asked == "auto":
        return choose(device, hardware)[0]
    if asked not in PRECISIONS:
        raise ValueError(f"the engine ran in '{asked}', not one of {', '.join(PRECISIONS)} or auto")
    return asked


def unclean(load: Dict[str, Any]) -> Optional[str]:
    """Why a benchmark load's throughput is not a clean saturated measurement, or None when it is."""
    statuses = load.get("statuses") or {}
    if statuses:
        ok = int(statuses.get("200") or 0)
        total = sum(int(v or 0) for v in statuses.values())
    else:
        ok = total = int(load.get("n") or 0)
    total += int(load.get("failed") or 0)
    if ok < MIN_OK_REQUESTS:
        return f"only {ok:,} of {total:,} requests succeeded (at least {MIN_OK_REQUESTS} are needed)"
    if ok < MIN_OK_SHARE * total:
        return f"{total - ok:,} of {total:,} requests failed or were shed (at most {1 - MIN_OK_SHARE:.0%})"
    return None


def _workload(facts, load: Dict[str, Any]) -> Dict[str, Any]:
    q = max(int(load.get("questions") or 1), 1)
    tokens = int(load["input_tokens"])
    if facts.layout == ONE_SEQUENCE:
        return {"questions_per_call": q, "state_tokens": tokens - q, "question_tokens": 1}
    if facts.layout == BRANCH:
        return {"questions_per_call": q, "state_tokens": max(tokens - q * _BRANCH_QUESTION_TOKENS, 1),
                "question_tokens": _BRANCH_QUESTION_TOKENS}
    row = max(tokens // q, 2)
    return {"questions_per_call": q, "state_tokens": row - 1, "question_tokens": 1}


def entry_from_result(result: Dict[str, Any], source: str, runtime: str, configs: Dict[str, Any]) -> Optional[tuple]:
    family = str(result.get("model") or "").lower()
    if family not in families.FAMILIES:
        return None
    throughput = (result.get("throughput") or {}).get("typical")
    latency = result.get("latency") or {}
    if not throughput or not latency.get("typical"):
        return None
    why = unclean(throughput)
    if why:
        print(f"skip {source}: its typical load is not a clean measurement: {why}", file=sys.stderr)
        return None
    facts = configs[family]
    engine = str(result.get("engine") or "")
    device = _device(result.get("machine") or {}, engine)
    hardware = resolve_hardware(device)
    try:
        precision = _precision(engine, device, hardware)
    except ValueError as exc:
        print(f"skip {source}: {exc}", file=sys.stderr)
        return None
    threads = _threads(engine) if device["type"] == "cpu" else None
    peak = calibration.peak_flops(device, hardware, precision, threads)
    if not peak:
        print(f"skip {source}: no peak for {device}", file=sys.stderr)
        return None
    tokens, flops, _, refused = call_work(facts, _workload(facts, latency["typical"]))
    if refused:
        print(f"skip {source}: {refused}", file=sys.stderr)
        return None
    eff = float(throughput["tokens_per_s"]) * (flops / tokens) / peak
    short = latency.get("short") or latency["typical"]
    entry: Dict[str, Any] = {
        "device_class": calibration.device_class(device, hardware),
        "device_type": calibration.device_type(device, hardware),
        "architecture": calibration.architecture(device, hardware),
        "precision": precision,
        "family": family,
        "kind": facts.kind,
        "eff": round(eff, 4),
        "t_pass_min_ms": float(short["p50_ms"]),
        "measured_tokens_per_s": float(throughput["tokens_per_s"]),
        "act_bytes_per_token": None,
        "context_bytes": None,
        "threads": threads,
        "runtime": runtime,
        "source": os.path.basename(source),
    }
    memory = result.get("memory") or {}
    peak_bytes = memory.get("peak_bytes")
    if peak_bytes:
        weights = memory.get("weight_bytes") or 0
        context = memory.get("context_bytes") or 0
        pass_tokens = memory.get("max_pass_tokens") or MAX_PASS_TOKENS
        entry["act_bytes_per_token"] = round(max(peak_bytes - weights - context, 0) / pass_tokens, 1)
        entry["context_bytes"] = context or None
    key = f"{entry['device_class']}/{precision}/{family}"
    return key, entry


def _run_device(run_txt: str) -> tuple:
    """(device, precision, threads) from a run's ``run.txt``: nvidia-smi's GPU line or lscpu's model name, and the
    engine's ``precision`` and ``executors of N threads`` lines."""
    gpu = re.search(r"^(NVIDIA [^,]+), \d+ MiB", run_txt, re.M)
    cpu = re.search(r"^Model name:\s+(.+)$", run_txt, re.M)
    prec = re.search(r"basal-engine: precision (\w+)", run_txt)
    threads = re.search(r"executors of (\d+) threads", run_txt)
    precision = prec.group(1) if prec else None
    if gpu:
        return {"type": "cuda", "name": gpu.group(1).strip()}, precision, None
    name = cpu.group(1).strip() if cpu else "cpu"
    # the runtime takes mixed16 on a CPU only where its bfloat16 multiply is native (AMX: D-35)
    features = ["amx_bf16", "avx512f"] if precision == "mixed16" else ["avx512f"]
    device = {"type": "cpu", "name": name, "cpu_features": features, "cpu_amx": precision == "mixed16"}
    return device, precision, int(threads.group(1)) if threads else None


def _shape_workload(shape: Dict[str, Any], prefix: int) -> Dict[str, Any]:
    return {"calls": 1, "questions_per_call": shape["questions"], "state_tokens": shape["state_tokens"] + prefix,
            "question_tokens": shape["question_tokens"], "options_per_question": shape["options"]}


#: the unique number measure.py writes before each state (so that no kept state or remembered answer serves it)
RUN_PREFIX_TOKENS = 3


def entries_from_runs(root: str, runtime: str, cost_basis: Dict[str, Dict[str, str]], rows_alone: List[str]) -> Dict[str, Any]:
    """One entry per model and device class from DM5 sizing runs (see the module docstring)."""
    from llm_memory_calculator.decision_runtime.families import facts_from_catalog
    from llm_memory_calculator.decision_runtime.plan import rows_per_call

    out: Dict[str, Any] = {}
    for machine in sorted(os.listdir(root)):
        for model in sorted(os.listdir(os.path.join(root, machine))):
            d = os.path.join(root, machine, model)
            try:
                with open(os.path.join(d, "facts.json")) as f:
                    entry = json.load(f)
                with open(os.path.join(d, "measured.json")) as f:
                    meas = json.load(f)["workloads"]
                with open(os.path.join(d, "run.txt")) as f:
                    run_txt = f.read()
            except (OSError, ValueError) as exc:
                print(f"skip {d}: {exc}", file=sys.stderr)
                continue
            if "P" not in meas or "W1" not in meas or not meas["W1"].get("curve"):
                print(f"skip {d}: no probe or no W1 curve", file=sys.stderr)
                continue
            device, precision, threads = _run_device(run_txt)
            hardware = resolve_hardware(device)
            dtype = calibration.device_type(device, hardware)
            kind = entry["backbone"]["kind"]
            entry["cost_basis"] = cost_basis.get(kind)
            entry.setdefault("layout", {})
            if entry.get("family") in rows_alone:
                entry["layout"]["rows_packed"] = False
            probe = meas["P"]["singles"]
            facts = facts_from_catalog(entry)
            w0, _, _, _ = call_work(facts, _shape_workload(probe["shape"], RUN_PREFIX_TOKENS))
            rows = rows_per_call(facts, _shape_workload(probe["shape"], RUN_PREFIX_TOKENS))
            over_rows = 1 if facts.layout == BRANCH else rows
            entry["layout"]["row_overhead"] = max(int(round((probe["tokens_per_call"] - w0) / over_rows)), 0)
            if facts.layout == ONE_SEQUENCE:
                f1 = facts_from_catalog(entry)
                s1 = meas["W1"]["singles"]
                w1, _, _, _ = call_work(f1, _shape_workload(s1["shape"], RUN_PREFIX_TOKENS))
                entry["layout"]["question_overhead"] = max(
                    int(round((s1["tokens_per_call"] - w1) / s1["shape"]["questions"])), 0)
            facts = facts_from_catalog(entry)
            w1 = meas["W1"]
            best = max(c["calls_per_s"] for c in w1["curve"])
            _, flops, _, refused = call_work(facts, _shape_workload(w1["singles"]["shape"], RUN_PREFIX_TOKENS))
            peak = calibration.peak_flops(device, hardware, precision, threads)
            if refused or not peak or not precision:
                print(f"skip {d}: {refused or 'no peak or precision for ' + str(device)}", file=sys.stderr)
                continue
            basis = facts.basis_on(dtype)
            eff = best * flops * facts.work_scale(dtype) / peak
            t_min = float(probe["median_ms"])
            if not facts.rows_packed:
                t_min /= max(rows, 1)                    # one row: what each row of a call pays at least
            cls = calibration.device_class(device, hardware)
            key = f"{cls}/{precision}/{entry['repo']}"
            out[key] = {
                "device_class": cls, "device_type": dtype, "architecture": calibration.architecture(device, hardware),
                "precision": precision, "family": entry.get("family") or "", "kind": facts.kind,
                "eff": round(eff, 5), "t_pass_min_ms": round(t_min, 2),
                "measured_tokens_per_s": round(max(c.get("tokens_per_s", 0.0) for c in w1["curve"]), 1),
                "act_bytes_per_token": None, "context_bytes": None, "threads": threads, "runtime": runtime,
                "source": f"{machine}/{model}", "model": entry["repo"], "backbone": kind, "cost_basis": basis,
            }
    return out


def _parse_basis(items: List[str]) -> Dict[str, Dict[str, str]]:
    """``qwen3_5:cpu=layer_width`` -> {"qwen3_5": {"cpu": "layer_width"}}."""
    out: Dict[str, Dict[str, str]] = {}
    for item in items:
        kind, _, rest = item.partition(":")
        dev, _, basis = rest.partition("=")
        out.setdefault(kind, {})[dev] = basis
    return out


def main(argv: Optional[List[str]] = None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", nargs="*", help="decision_bench result files")
    ap.add_argument("--runs", help="DM5 sizing runs: DIR/<machine>/<model>/{facts.json, measured.json, run.txt}")
    ap.add_argument("--cost-basis", nargs="*", default=[], help="backbone:device_type=basis, e.g. qwen3_5:cpu=layer_width")
    ap.add_argument("--rows-alone", nargs="*", default=[], help="families whose rows run alone (gevva)")
    ap.add_argument("--keep", action="store_true", help="keep the output file's entries this run does not rewrite")
    ap.add_argument("--runtime", required=True, help="the runtime release the results were measured on")
    ap.add_argument("--configs", default=os.path.join(here, "..", "tests", "fixtures", "decision_runtime"),
                    help="a directory with one checkpoint's config files per family (laya/, julia/, gliner/, kev/ and "
                         "qwen2.5-0.5b/ as Kev's base)")
    ap.add_argument("--out", default=os.path.join(here, "..", "src", "llm_memory_calculator", "decision_runtime",
                                                  "calibration.json"))
    args = ap.parse_args(argv)
    configs = {
        "laya": families.facts(os.path.join(args.configs, "laya"), "laya"),
        "julia": families.facts(os.path.join(args.configs, "julia"), "julia"),
        "gliner": families.facts(os.path.join(args.configs, "gliner"), "gliner"),
        "kev": families.facts(os.path.join(args.configs, "kev"), "kev", base_dir=os.path.join(args.configs, "qwen2.5-0.5b")),
    }
    entries: Dict[str, Any] = {}
    if args.keep and os.path.exists(args.out):
        with open(args.out) as f:
            entries.update(json.load(f).get("entries") or {})
    if args.runs:
        entries.update(entries_from_runs(args.runs, args.runtime, _parse_basis(args.cost_basis), args.rows_alone))
    for path in args.results:
        with open(path) as f:
            made = entry_from_result(json.load(f), path, args.runtime, configs)
        if made:
            key, entry = made
            entries[key] = entry
    out = {
        "about": "Bud-Decision-Runtime efficiency per device class / precision / family, from its decision benchmark "
                 "(tools/decision_calibration.py; Bud spec 031 D-45)",
        "entries": dict(sorted(entries.items())),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"wrote {len(entries)} entries to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
