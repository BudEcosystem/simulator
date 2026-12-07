"""Every model of the runtime's catalog, on every device class Bud serves and some it does not (Bud spec 031 DM5).

``catalog_full/models.json`` is runtime v0.2.1's released ``models.json`` (250 models, 74 families, 19 backbone kinds, 5
layouts), as bud-connect seeds it. For each model, device and workload the plan either sizes the replica with
positive, finite figures or refuses with a reason. Never an exception, never a refusal without words, never a
sized plan with no calls. Facts are read as budsim reads them: with the catalog's engine features.
"""

from __future__ import annotations

import json
import math
import os

import pytest

from llm_memory_calculator.decision_runtime import plan
from llm_memory_calculator.decision_runtime.families import facts_from_catalog

HERE = os.path.join(os.path.dirname(__file__), "fixtures", "decision_runtime", "catalog_full", "models.json")
with open(HERE) as f:
    CATALOG = json.load(f)

DEVICES = {
    "xeon-amx": {"type": "cpu", "name": "Intel(R) Xeon(R) 6767P", "cpu_amx": True, "cpu_avx512": True,
                 "physical_cores": 16, "cores": 16, "numa_nodes": 1},
    "zen4": {"type": "cpu", "name": "AMD Ryzen 7 7700 8-Core Processor", "cpu_amx": False, "cpu_avx512": True,
             "cpu_avx512_bf16": True, "physical_cores": 8, "cores": 16, "numa_nodes": 1},
    "icelake": {"type": "cpu", "name": "Intel(R) Xeon(R) Gold 6338", "cpu_amx": False, "cpu_avx512": True,
                "cpu_avx512_bf16": False, "physical_cores": 32, "cores": 64, "numa_nodes": 2},
    "avx2": {"type": "cpu", "name": "AMD EPYC 7302 16-Core Processor", "cpu_amx": False, "cpu_avx512": False,
             "cpu_avx512_bf16": False, "physical_cores": 16, "cores": 32, "numa_nodes": 1},
    "rtx3050": {"type": "cuda", "name": "NVIDIA GeForce RTX 3050 Laptop GPU", "mem_per_GPU_in_GB": 4},
    "gtx1650": {"type": "cuda", "name": "NVIDIA GeForce GTX 1650", "mem_per_GPU_in_GB": 4, "compute_capability": "7.5"},
    "t4": {"type": "cuda", "name": "Tesla-T4", "mem_per_GPU_in_GB": 16},
    "l4": {"type": "cuda", "name": "NVIDIA-L4", "mem_per_GPU_in_GB": 24},
    "l40s": {"type": "cuda", "name": "NVIDIA L40S", "mem_per_GPU_in_GB": 46},
    "h100": {"type": "cuda", "name": "NVIDIA H100 80GB HBM3", "mem_per_GPU_in_GB": 80},
    "mi300": {"type": "rocm", "name": "AMD Instinct MI300X", "mem_per_GPU_in_GB": 192},
}
WORKLOADS = {
    "small": {"calls": 1, "questions_per_call": 1, "state_tokens": 16, "question_tokens": 8,
              "options_per_question": 2, "target_call_latency_ms": 2000},
    "typical": {"calls": 1, "questions_per_call": 4, "state_tokens": 512, "question_tokens": 64,
                "options_per_question": 4, "target_call_latency_ms": 2000},
    "large": {"calls": 4, "questions_per_call": 16, "state_tokens": 8192, "question_tokens": 128,
              "options_per_question": 16, "target_call_latency_ms": 10000},
}
PRECISIONS = ("mixed16", "half16", "float32")


def _facts(entry):
    return facts_from_catalog({**entry}, CATALOG["engine"])


def test_the_fixture_is_the_whole_catalog():
    assert len(CATALOG["models"]) == 250 and len(CATALOG["families"]) == 74


@pytest.mark.parametrize("device", sorted(DEVICES))
def test_every_model_sizes_or_refuses_with_a_reason(device):
    d = DEVICES[device]
    threads = 8 if d["type"] == "cpu" else None
    problems = []
    for entry in CATALOG["models"]:
        f = _facts(entry)
        for name, w in WORKLOADS.items():
            p = plan.size(f, d, workload=w, threads=threads)
            where = f"{entry['repo']} / {name}"
            if p.refused:
                if not str(p.refused).strip() or p.calls_per_replica:
                    problems.append(f"{where}: refused without a reason or with calls")
                continue
            figures = (p.single_call_ms, p.tokens_per_second, p.total_bytes)
            if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in figures):
                problems.append(f"{where}: {figures}")
            if p.calls_per_replica < 1 or p.precision not in PRECISIONS:
                problems.append(f"{where}: {p.calls_per_replica} calls in {p.precision}")
    assert not problems, problems[:10]


def test_a_device_the_runtime_does_not_serve_is_refused_for_every_model():
    for entry in CATALOG["models"]:
        p = plan.size(_facts(entry), DEVICES["mi300"], workload=WORKLOADS["small"])
        assert p.refused and "CUDA GPUs and CPUs" in p.refused


@pytest.mark.parametrize("device", ["t4", "l4", "l40s", "h100", "rtx3050", "gtx1650"])
def test_every_listed_gpu_is_in_the_hardware_table(device):
    for entry in CATALOG["models"][:20]:
        p = plan.size(_facts(entry), DEVICES[device], workload=WORKLOADS["small"])
        assert not (p.refused and "not in the hardware table" in p.refused), (device, p.refused)


@pytest.mark.parametrize("device", ["h100", "l40s", "l4", "xeon-amx", "zen4"])
def test_no_catalogued_model_is_refused_for_want_of_a_calibration(device):
    """FRD D-54 as amended 2026-12-05: an unmeasured backbone is estimated from its architecture, never refused."""
    d = DEVICES[device]
    for entry in CATALOG["models"]:
        p = plan.size(_facts(entry), d, workload=WORKLOADS["small"], threads=8 if d["type"] == "cpu" else None)
        assert not (p.refused and "no calibration" in p.refused), (entry["repo"], p.refused)


@pytest.mark.parametrize("device", ["l40s", "h100", "xeon-amx", "zen4"])
@pytest.mark.parametrize("named", [None, 512])
def test_a_state_cache_always_holds_one_state_of_max_state(device, named):
    """L40S calibration 2026-12-05: Lev1 3.7B (max_state 16,384) refused to start with the 2,048 MB default cache:
    "states of up to 16,384 tokens need 2,340 MB". A plan's cache, default or named, is never below one state of the
    model's max_state plus the golden pass's reserve, or the runtime refuses at start."""
    d = DEVICES[device]
    for entry in CATALOG["models"]:
        f = _facts(entry)
        if not f.keeps_state:
            continue
        p = plan.size(f, d, workload=WORKLOADS["small"], threads=8 if d["type"] == "cpu" else None,
                      state_cache_mb=named)
        if p.refused:
            continue
        floor = plan._min_state_bytes(f, WORKLOADS["small"], p.precision)
        assert p.state_bytes >= floor, (entry["repo"], p.state_cache_mb, floor / 2**20)
