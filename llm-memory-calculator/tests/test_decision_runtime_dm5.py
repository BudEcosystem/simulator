"""DM5 sizing (Bud spec 031 FRD §5.18.6, C11): catalog facts, five layouts, cost basis per device type, rows that run
alone, measured memory, the CPU load transient and the state-cache floor. Fixtures are the facts the DM5 spike counted
from the checkpoints (specs/031-decision-models/spikes/dm5-sizing/results/facts)."""

from __future__ import annotations

import json
import os
from dataclasses import replace

import pytest

from llm_memory_calculator.decision_runtime import calibration, plan
from llm_memory_calculator.decision_runtime.families import (
    BRANCH, FORK, ONE_SEQUENCE, PER_OPTION, PER_QUESTION, FamilyError, facts_from_catalog,
)

HERE = os.path.join(os.path.dirname(__file__), "fixtures", "decision_runtime", "catalog")
GIB = 2**30
L40S = {"type": "cuda", "name": "NVIDIA L40S", "mem_per_GPU_in_GB": 46}
RTX3050 = {"type": "cuda", "name": "NVIDIA GeForce RTX 3050 Laptop GPU", "mem_per_GPU_in_GB": 4}
XEON = {"type": "cpu", "name": "Intel(R) Xeon(R) 6767P", "cpu_amx": True, "cpu_avx512": True, "physical_cores": 16,
        "cores": 16, "numa_nodes": 1}


def entry(name: str, **over) -> dict:
    with open(os.path.join(HERE, f"{name}.json")) as f:
        e = json.load(f)
    for k, v in over.items():
        if k in ("layout", "backbone") and isinstance(v, dict):
            e[k] = {**e[k], **v}
        else:
            e[k] = v
    return e


def facts(name: str, **over):
    return facts_from_catalog(entry(name, **over))


def wl(**kw):
    return {"calls": 1, "questions_per_call": 4, "state_tokens": 512, "question_tokens": 64,
            "options_per_question": 4, "target_call_latency_ms": 2000, **kw}


@pytest.fixture
def cal(monkeypatch):
    """One flops entry and one layer_width entry per machine, as the spike calibrated them."""
    def make(device, kind, eff, basis="flops", t_min=5.0):
        hw = plan.resolve_hardware(device)
        return calibration.Entry(
            key=f"{calibration.device_class(device, hw)}/mixed16/{kind}/{basis}",
            device_class=calibration.device_class(device, hw), device_type=calibration.device_type(device, hw),
            architecture=calibration.architecture(device, hw), precision="mixed16", family="", kind="decoder",
            eff=eff, t_pass_min_ms=t_min, act_bytes_per_token=None, context_bytes=None, threads=16 if device is XEON else None,
            runtime="0.2.0", source="test", backbone=kind, cost_basis=basis)
    entries = (make(L40S, "qwen3_5", 0.2), make(XEON, "qwen3_5", 0.02, "layer_width"), make(XEON, "qwen3_5", 0.05),
               make(L40S, "gemma4_e", 0.1), make(L40S, "modernbert", 0.3), make(RTX3050, "qwen3_5", 0.3))
    monkeypatch.setattr(calibration, "load", lambda path=None: entries)
    return entries


# --- facts -------------------------------------------------------------------------------------------------------

def test_catalog_facts_carry_the_counts():
    f = facts("d3lite")
    assert f.backbone_kind == "qwen3_5" and f.layout == PER_QUESTION
    assert (f.full_layers, f.linear_layers, f.kv_layers) == (6, 18, 6)
    assert f.params_total == 752_654_144 and f.linear_params == 498_374_464


def test_qwen35_snapshot_matches_the_runtime():
    """18 DeltaNet layers of 16 heads x 128 x 128 plus 3 x 6,144 convolution inputs, float32: the runtime's 20 MB."""
    assert facts("kev08").snapshot_bytes == 20_201_472


def test_deltanet_cost_does_not_grow_with_the_context():
    f = replace(facts("d3lite"), full_layers=0)                # the DeltaNet layers alone
    assert f.attention_flops_per_token(512) == f.attention_flops_per_token(8192)
    g = replace(facts("d3lite"), linear_layers=0)              # the full layers alone grow with the row
    assert g.attention_flops_per_token(8192) == pytest.approx(16 * g.attention_flops_per_token(512))


def test_only_layers_that_own_their_keys_count_for_a_kept_state():
    f = facts("kev08")
    assert f.kv_bytes_per_token(2.0) == 2 * 6 * 2 * 256 * 2.0


def test_an_unknown_layout_is_refused():
    with pytest.raises(FamilyError):
        facts("d3lite", layout={"kind": "spiral"})


# --- layouts -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("layout,expected", [
    (PER_QUESTION, 4 * (512 + 64)),
    (ONE_SEQUENCE, 512 + 4 * 64),
    (BRANCH, 512 + 4 * 64),
    (FORK, 4 * (512 + 64 + 4 * 64 / 5)),
    (PER_OPTION, 4 * 4 * (512 + 64 - 3 * 64 / 5)),
])
def test_each_layout_counts_the_tokens_of_a_call(layout, expected):
    f = facts("d3lite", layout={"kind": layout})
    tokens, _, _, refusal = plan.call_work(f, wl())
    assert refusal is None and tokens == pytest.approx(expected, abs=1)


def test_reading_twice_doubles_the_work():
    once, _, _, _ = plan.call_work(facts("d3lite"), wl())
    twice, _, _, _ = plan.call_work(facts("d3lite", layout={"kind": PER_QUESTION, "readings": 2}), wl())
    assert twice == 2 * once


def test_template_tokens_count_per_row_and_per_question():
    base, _, _, _ = plan.call_work(facts("d3lite", layout={"kind": ONE_SEQUENCE}), wl())
    over, _, _, _ = plan.call_work(facts("d3lite", layout={"kind": ONE_SEQUENCE, "row_overhead": 30,
                                                           "question_overhead": 12}), wl())
    assert over - base == 30 + 4 * 12


def test_per_option_work_grows_with_the_options():
    f = facts("gevvae2b")
    few, _, _, _ = plan.call_work(f, wl(options_per_question=2))
    many, _, _, _ = plan.call_work(f, wl(options_per_question=8))
    assert many > 3 * few


# --- cost basis --------------------------------------------------------------------------------------------------

def test_layer_width_basis_scales_by_layers_times_width():
    f = facts("d3lite", cost_basis={"cpu": "layer_width"})
    assert f.basis_on("cpu") == "layer_width" and f.basis_on("cuda") == "flops"
    assert f.work_scale("cuda") == 1.0
    assert f.work_scale("cpu") == pytest.approx(2 * 24 * 1024 * 1024 / f.linear_flops_per_token())   # L x H x unit


def test_a_wider_model_costs_by_width_on_the_cpu_and_by_flops_on_the_gpu(cal):
    """The spike's d3-lite (0.8B) and d3-mini (4B): on the Xeon a token's time followed layers x hidden, on the L40S
    the multiplies. A 4B model with the same layout is slower per token on both, by different factors."""
    small = facts("d3lite", cost_basis={"cpu": "layer_width"})
    big = replace(small, num_layers=32, hidden_size=2560, layer_params=3_570_704_896, weight_params=4_206_404_096,
                  full_layers=8, linear_layers=24, model="vllm-sr/d3-mini")
    cpu_ratio = plan.size(small, XEON, workload=wl(), threads=16).tokens_per_second / \
        plan.size(big, XEON, workload=wl(), threads=16).tokens_per_second
    gpu_ratio = plan.size(small, L40S, workload=wl()).tokens_per_second / \
        plan.size(big, L40S, workload=wl()).tokens_per_second
    assert cpu_ratio == pytest.approx((32 * 2560) / (24 * 1024), rel=0.15)   # measured 3.2x in the spike
    assert gpu_ratio > cpu_ratio * 1.5


def test_an_entry_on_another_basis_is_not_used(cal):
    """Only the layer_width entry may size a layer_width model on the Xeon (its eff divides other work)."""
    p = plan.size(facts("d3lite", cost_basis={"cpu": "layer_width"}), XEON, workload=wl(), threads=16)
    assert p.cost_basis == "layer_width" and p.calibration.endswith("layer_width")


def test_a_backbone_measured_nowhere_is_refused(cal):
    p = plan.size(facts("crivo1b", backbone={"kind": "t5"}), L40S, workload=wl())
    assert p.calls_per_replica == 0 and "no calibration" in p.refused


# --- rows that run alone -----------------------------------------------------------------------------------------

def test_rows_that_run_alone_pay_a_floor_each_and_gain_nothing_from_concurrency(cal):
    packed = facts("gevvae2b", layout={"kind": PER_OPTION, "rows_packed": True})
    alone = replace(packed, rows_packed=False, measured={"L40S_48GB_GPU/mixed16": {"t_row_ms": 35.0}})
    w = wl(questions_per_call=1, options_per_question=2, state_tokens=48, question_tokens=16, target_call_latency_ms=500)
    a = plan.size(alone, L40S, workload=w)
    assert a.rows_per_call == 2 and a.single_call_ms >= 2 * 35.0
    assert a.calls_per_second == pytest.approx(1000 / a.single_call_ms, rel=0.01)
    assert plan.size(packed, L40S, workload=w).calls_per_second > 2 * a.calls_per_second


# --- memory ------------------------------------------------------------------------------------------------------

def test_a_measured_peak_replaces_the_estimate(cal):
    measured = {"L40S_48GB_GPU/mixed16": {"peak_bytes": 6 * GIB, "state_cache_mb": 2048, "max_pass_tokens": 16384}}
    f = facts("kev08", measured=measured)
    p = plan.size(f, L40S, workload=wl(), state_cache_mb=1024)
    assert p.memory_basis == "measured"
    assert p.total_bytes == pytest.approx(6 * GIB - 1024 * 2**20, rel=0.001)


def test_a_float32_checkpoint_is_loaded_whole_on_a_cpu(cal):
    """Crivo-1B (float32 safetensors) peaked at 10.9 GiB on the Xeon against 7.5 estimated without the transient."""
    wide = facts("crivo1b", backbone={"stored_bytes": 4.0})
    narrow = facts("crivo1b")
    gap = plan.size(wide, XEON, workload=wl(), threads=16).total_bytes - \
        plan.size(narrow, XEON, workload=wl(), threads=16).total_bytes
    assert gap == pytest.approx(wide.params_total * 4.0, rel=0.001)


def test_the_state_cache_holds_one_max_state_state(cal):
    """The runtime refuses at start a cache smaller than one max_state state (Kev 0.6B at 512 MB in the spike)."""
    f = facts("kev08", max_state_tokens=8192)
    floor = plan._min_state_bytes(f, wl(state_tokens=100), "mixed16")
    assert floor >= (8192 + plan.GOLDEN_RESERVE_TOKENS) * f.kv_bytes_per_token(2.0) + 4 * f.snapshot_bytes


def test_without_a_row_limit_the_activations_cover_the_longest_row_and_with_one_the_workloads(cal):
    worst = plan.size(facts("d3lite", max_row_tokens=32768), RTX3050, workload=wl())
    bounded = plan.size(facts("d3lite", max_row_tokens=32768, row_limit=True), RTX3050, workload=wl())
    assert bounded.activation_bytes < worst.activation_bytes
    assert bounded.limits.get("max_row_tokens") == bounded.row_tokens and "max_row_tokens" not in worst.limits


# --- precision and model limits ----------------------------------------------------------------------------------

def test_the_catalogs_precision_wins_over_the_rule(cal):
    f = facts("d3lite", precision_by_device={"cuda>=8.9": "float32"})
    assert plan.size(f, L40S, workload=wl()).precision == "float32"
    assert plan.size(facts("d3lite"), L40S, workload=wl()).precision == "mixed16"


def test_a_models_own_pass_ceiling_bounds_a_branch_on_a_small_gpu(cal):
    f = facts("kev08", limits_by_device={"cuda<=8GiB": {"max_pass_tokens": 2048}}, max_state_tokens=8192)
    p = plan.size(f, RTX3050, workload=wl(), state_cache_mb=1024)
    assert p.max_pass_tokens <= 2048


# --- the shipped calibration (runtime 0.2.0 sizing runs, tools/data/decision_runtime_runs) ------------------------

def _shipped():
    calibration.load.cache_clear()


def test_a_measured_model_is_sized_from_its_own_entry():
    _shipped()
    p = plan.size(facts("d3lite"), L40S, workload=wl(target_call_latency_ms=1000))
    assert p.basis == calibration.CALIBRATED and p.calibration.endswith("vllm-sr/d3-lite")


def test_an_unmeasured_model_takes_the_lowest_of_its_backbone_on_the_card():
    _shipped()
    other = facts("d3lite", repo="example/unmeasured-qwen35")
    p = plan.size(other, L40S, workload=wl(target_call_latency_ms=1000))
    entries = [e for e in calibration.load() if e.backbone == "qwen3_5" and e.device_class == "L40S_48GB_GPU"]
    assert p.basis == calibration.SAME_BACKBONE and len(entries) >= 4
    assert p.calibration == min(entries, key=lambda e: e.eff).key


def test_qwen35_on_the_xeon_is_sized_on_layer_width_from_the_shipped_entries():
    _shipped()
    other = facts("d3lite", repo="example/unmeasured-qwen35", cost_basis={"cpu": "layer_width"})
    p = plan.size(other, XEON, workload=wl(target_call_latency_ms=5000), threads=16)
    assert p.refused is None and p.cost_basis == "layer_width" and p.basis == calibration.SAME_BACKBONE


def test_a_backbone_with_no_shipped_entry_is_refused_not_estimated_from_another():
    _shipped()
    p = plan.size(facts("crivo1b", backbone={"kind": "t5"}, repo="example/t5"), L40S, workload=wl())
    assert p.calls_per_replica == 0 and "no calibration" in p.refused


def test_the_tool_regenerates_the_shipped_entries():
    """tools/decision_calibration.py --runs reproduces every DM5 entry of calibration.json from the committed runs."""
    import importlib.util
    here = os.path.dirname(os.path.dirname(__file__))
    spec = importlib.util.spec_from_file_location("decision_calibration", os.path.join(here, "tools", "decision_calibration.py"))
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    made = tool.entries_from_runs(os.path.join(here, "tools", "data", "decision_runtime_runs", "0.2.0"), "0.2.0",
                                  {"qwen3_5": {"cpu": "layer_width"}}, ["gevva"])
    with open(os.path.join(here, "src", "llm_memory_calculator", "decision_runtime", "calibration.json")) as f:
        shipped = {k: v for k, v in json.load(f)["entries"].items() if v.get("model")}
    assert made == shipped and len(made) == 25


# --- the runtime's own models.json (Bud-Decision-Runtime PR #15's format) -----------------------------------------

def _runtime_entry():
    with open(os.path.join(HERE, "runtime-models-json-d3lite.json")) as f:
        doc = json.load(f)
    return doc["model"], doc["engine"]


def test_the_runtimes_deltanet_block_is_read():
    """models.json names the DeltaNet block "deltanet" (C11 first wrote "linear"): the snapshot is the runtime's 20 MB."""
    m, engine = _runtime_entry()
    f = facts_from_catalog(m, engine)
    assert f.linear_layers == 18 and f.snapshot_bytes == 20_201_472
    assert f.num_layers == 24                               # layers.total is not counted twice


def test_row_limit_support_comes_from_the_engine_features():
    m, engine = _runtime_entry()
    assert facts_from_catalog(m, engine).row_limit is True
    assert facts_from_catalog(m, {"version": "0.2.0", "features": []}).row_limit is False
    assert facts_from_catalog(m).row_limit is False


def test_the_runtimes_device_class_keys_are_read(cal):
    m, engine = _runtime_entry()
    m = {**m, "precision_by_device": {"gpu_small": "float32", "gpu_large": "mixed16", "cpu_amx": "mixed16"}}
    f = facts_from_catalog(m, engine)
    assert plan.size(f, RTX3050, workload=wl()).precision == "float32"     # 4 GiB: gpu_small
    assert plan.size(f, L40S, workload=wl()).precision == "mixed16"        # 46 GiB: gpu_large


def test_a_models_small_gpu_limit_in_the_runtimes_key_is_applied(cal):
    m, engine = _runtime_entry()
    kev = facts("kev08", max_state_tokens=8192, limits_by_device={"gpu_small": {"max_pass_tokens": 2048}})
    assert plan.size(kev, RTX3050, workload=wl(), state_cache_mb=1024).max_pass_tokens <= 2048


def test_option_template_tokens_count_per_option_past_two():
    """Saina's template writes each option as JSON: the DM5 spike measured 50 per row + 49 per question + 11 per option
    past two, reproducing all four workloads (1-8 questions, 2-8 options) exactly."""
    f = facts("d3lite", layout={"kind": ONE_SEQUENCE, "row_overhead": 50, "question_overhead": 49, "option_overhead": 11})
    for q, o, state, qt, measured_overhead in ((1, 2, 19, 9, 99), (3, 3, 259, 33, 230), (8, 4, 1539, 41, 618), (2, 8, 259, 65, 280)):
        tokens, _, _, _ = plan.call_work(f, wl(questions_per_call=q, options_per_question=o, state_tokens=state, question_tokens=qt))
        assert tokens - (state + q * qt) == pytest.approx(measured_overhead, abs=1)
    per_option = facts("gevvae2b", layout={"kind": PER_OPTION, "option_overhead": 11})
    plain = facts("gevvae2b")
    assert plan.call_work(per_option, wl())[0] == plan.call_work(plain, wl())[0]   # one option a row: nothing to add
