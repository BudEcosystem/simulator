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


def test_a_backbone_measured_nowhere_is_estimated_from_its_architecture(cal):
    """FRD D-54 as amended 2026-12-05 (owner: "don't we have arch based calculation even there is no real run? real
    run value is only for calibration"). The work comes from the backbone's own counts; a calibration only supplies
    the efficiency, so an unmeasured kind borrows the lowest efficiency measured on the device type, x the estimate
    factor, and is labelled estimated."""
    p = plan.size(facts("crivo1b", backbone={"kind": "t5"}), L40S, workload=wl(target_call_latency_ms=60000))
    assert p.refused is None and p.calls_per_replica >= 1 and p.basis == calibration.ESTIMATED
    cuda_flops = [e for e in cal if e.device_type == "cuda" and (e.cost_basis or "flops") == "flops"]
    assert p.calibration == min(cuda_flops, key=lambda e: e.eff).key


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


def test_a_backbone_with_no_shipped_entry_is_estimated_conservatively():
    """Its estimate is never faster than the same model would be with the slowest measured backbone's efficiency."""
    _shipped()
    unmeasured = facts("crivo1b", backbone={"kind": "t5"}, repo="example/t5")
    p = plan.size(unmeasured, L40S, workload=wl(target_call_latency_ms=60000))
    assert p.refused is None and p.basis == calibration.ESTIMATED
    measured = plan.size(facts("crivo1b"), L40S, workload=wl(target_call_latency_ms=60000))
    assert p.tokens_per_second <= measured.tokens_per_second


def test_a_device_type_with_no_measurement_at_all_is_still_refused(monkeypatch):
    """Nothing measured on the device type: there is no efficiency to borrow."""
    monkeypatch.setattr(calibration, "load", lambda path=None: ())
    p = plan.size(facts("crivo1b", backbone={"kind": "t5"}), L40S, workload=wl())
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
    assert made == shipped and len(made) == 36   # 25 from the DM5 spike + 11 backbone kinds on the L40S (2026-12-05)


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
    m = {**m, "precision_by_device": {"gpu_small": "mixed16", "gpu_large": "float32", "cpu_amx": "mixed16"}}
    f = facts_from_catalog(m, engine)
    assert plan.size(f, RTX3050, workload=wl()).precision == "mixed16"     # 4 GiB: gpu_small
    assert plan.size(f, L40S, workload=wl()).precision == "float32"        # 46 GiB: gpu_large


def test_a_catalog_float32_falls_back_to_16_bits_when_its_weights_take_over_60_percent(cal):
    """TC-DO-27 / FRD §5.18.6 step 6: the runtime's hardware.exact_precision keeps 16 bits when the float32 weights
    exceed FIT_SHARE (0.6) of the card, and so does the plan, saying why."""
    f = facts("d3lite", precision_by_device={"gpu_small": "float32", "gpu_large": "float32"})
    small = plan.size(f, RTX3050, workload=wl())        # 0.75B x 4 B = 2.8 GiB > 0.6 x 4 GiB
    assert small.precision == "mixed16"
    assert "float32" in small.precision_reason and "16 bits" in small.precision_reason
    assert plan.size(f, L40S, workload=wl()).precision == "float32"


def test_a_gpu_without_the_runtimes_kernels_reads_gpu_no_kernels():
    """The runtime's Triton kernels need compute capability 7.0; below it the catalog's gpu_no_kernels key is read."""
    pascal = {"type": "cuda", "name": "Tesla P40", "mem_per_GPU_in_GB": 24, "compute_capability": "6.1"}
    f = facts("d3lite", precision_by_device={"gpu_no_kernels": "float32", "gpu_large": "mixed16"})
    hw = plan.resolve_hardware(pascal)
    value, reason = plan._catalog_precision(f, pascal, hw, cpu=False)
    assert value == "float32" and "gpu_no_kernels" in reason
    # and a 16-bit value is never imposed on a card that runs float32 under "auto"
    g = facts("d3lite", precision_by_device={"gpu_no_kernels": "half16"})
    assert plan.size(g, pascal, workload=wl()).precision == "float32"


def test_a_models_own_pass_default_bounds_every_layout(cal):
    """FRD §5.18.6 step 5: never above the model's own default in limits_by_device, whatever the layout."""
    f = facts("d3lite", row_limit=True, limits_by_device={"gpu_small": {"max_pass_tokens": 2048}})
    p = plan.size(f, RTX3050, workload=wl())
    assert p.refused is None, p.refused
    assert p.max_pass_tokens <= 2048
    assert p.limits.get("max_pass_tokens", 2048) <= 2048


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


def test_a_catalog_precision_equal_to_the_devices_keeps_the_devices_reason(cal):
    """budadmin shows the reason only when the catalog changed the choice; naming the same precision changes nothing."""
    f = facts("d3lite", precision_by_device={"gpu_small": "mixed16"})
    p = plan.size(f, RTX3050, workload=wl())
    assert p.precision == "mixed16"
    assert "catalog" not in p.precision_reason and "benchmark of this model" not in p.precision_reason


GTX1650 = {"type": "cuda", "name": "NVIDIA GeForce GTX 1650", "mem_per_GPU_in_GB": 4, "compute_capability": "7.5"}


def test_a_catalog_16_bit_precision_never_overrides_a_card_that_cannot_run_it(cal):
    """The catalog's gpu_small is the runtime's reference small GPU (bf16). A GTX 1650 (no tensor cores) runs float32
    under "auto" whatever the class says: the only per-model choice the runtime makes is to prefer float32."""
    f = facts("d3lite", precision_by_device={"gpu_small": "mixed16", "gpu_large": "mixed16"})
    p = plan.size(f, GTX1650, workload=wl())
    assert p.precision == "float32"
    assert "catalog" not in p.precision_reason


def test_a_catalog_float32_preference_is_still_honoured_where_it_fits(cal):
    f = facts("d3lite", precision_by_device={"gpu_large": "float32"})
    assert plan.size(f, L40S, workload=wl()).precision == "float32"


# --- CPUs without AMX (pde-ditto 2026-12-05: d3-lite on Zen 4 planned at 21.65 s, measured ~0.28 s) -------------------

ZEN4 = {"type": "cpu", "name": "AMD Ryzen 7 7700 8-Core Processor", "cpu_amx": False, "cpu_avx512": True,
        "cpu_avx512_bf16": True, "physical_cores": 8, "cores": 16, "numa_nodes": 1}
ICELAKE = {**ZEN4, "name": "Intel(R) Xeon(R) Gold 6338", "cpu_avx512_bf16": False}


def test_a_cpu_with_avx512_bf16_runs_bfloat16_as_the_runtime_does():
    """hardware.choose: "auto" takes mixed16 where bfloat16 multiplies at least 1.3x float32: AMX, and AVX-512 cores
    with fast bf16 (Zen 4, Cooper Lake)."""
    precision, reason = plan.choose(ZEN4, None)
    assert precision == "mixed16" and "AVX-512 BF16" in reason


@pytest.mark.parametrize("device", [ICELAKE, {**ZEN4, "cpu_avx512_bf16": None}, {**ZEN4, "cpu_avx512_bf16": "false"}])
def test_a_cpu_without_fast_bf16_keeps_float32(device):
    assert plan.choose(device, None)[0] == "float32"


def test_amx_still_wins_over_avx512_bf16():
    assert plan.choose({**XEON, "cpu_avx512_bf16": True}, None) == plan.choose(XEON, None)


def test_the_cpu_bf16_peak_on_avx512_is_twice_float32():
    """vdpbf16ps does two bfloat16 products per float32 lane."""
    bf16 = calibration.peak_flops(ZEN4, None, "mixed16", 8)
    f32 = calibration.peak_flops(ZEN4, None, "float32", 8)
    assert bf16 == pytest.approx(2 * f32)


def test_half16_on_a_cpu_is_refused_as_the_runtime_refuses_it():
    p = plan.size(facts("d3lite"), ZEN4, workload=wl(), threads=8, precision="half16")
    assert p.calls_per_replica == 0 and "GPU" in p.refused


def test_mixed16_on_a_cpu_known_to_lack_fast_bf16_is_refused():
    """The runtime refuses a mode it would emulate (3.3x slower than float32)."""
    p = plan.size(facts("d3lite"), ICELAKE, workload=wl(), threads=8, precision="mixed16")
    assert p.calls_per_replica == 0 and "emulated" in p.refused


def test_a_layer_width_estimate_carries_the_measured_rate_per_thread_across_instruction_sets():
    """layer_width work is per-token vector arithmetic, not the matrix units: an AMX Xeon's entry predicts an AVX-512
    CPU at its rate per thread (times the estimate factor), not at its efficiency of the AMX peak."""
    _shipped()
    # an unmeasured Qwen3.5: both plans borrow the lowest shipped entry, so only the instruction set differs
    f = facts("d3lite", repo="example/unmeasured-qwen35", cost_basis={"cpu": "layer_width"})
    xeon = plan.size(f, XEON, workload=wl(target_call_latency_ms=60000), threads=16)
    zen4 = plan.size(f, ZEN4, workload=wl(target_call_latency_ms=60000), threads=8)
    assert zen4.refused is None and zen4.precision == "mixed16" and zen4.basis == calibration.ESTIMATED
    per_thread = (zen4.tokens_per_second / 8) / (xeon.tokens_per_second / 16)
    assert per_thread == pytest.approx(calibration.ESTIMATE_FACTOR, rel=0.02)


def test_a_flops_estimate_across_instruction_sets_keeps_its_efficiency():
    """A matrix-bound (flops) cost keeps efficiency x the device's own peak: AMX's multiply rate does not carry over."""
    _shipped()
    f = facts("crivo1b", repo="example/unmeasured-modernbert")
    zen4 = plan.size(f, ZEN4, workload=wl(target_call_latency_ms=60000), threads=8)
    assert zen4.refused is None and zen4.cost_basis == "flops"
    xeon = plan.size(f, XEON, workload=wl(target_call_latency_ms=60000), threads=16)
    assert zen4.tokens_per_second < xeon.tokens_per_second / 4


# --- common inference cards the hardware table lacked (catalog sweep 2026-12-05) -------------------------------------

@pytest.mark.parametrize(
    "name, precision",
    [("Tesla-T4", "half16"), ("NVIDIA T4", "half16"), ("NVIDIA-L4", "mixed16"), ("NVIDIA L4", "mixed16")],
)
def test_t4_and_l4_are_known_and_sized_in_their_16_bit_mode(name, precision):
    """A T4 (Turing, compute capability 7.5, float16 tensor cores) runs half16; an L4 (Ada, 8.9) runs mixed16. Both
    used to be refused: "not in the hardware table, so its multiply rate is not known"."""
    device = {"type": "cuda", "name": name, "mem_per_GPU_in_GB": 16 if "T4" in name else 24}
    hw = plan.resolve_hardware(device)
    assert hw and hw.get("Flops")
    assert plan.choose(device, hw)[0] == precision
    _shipped()
    p = plan.size(facts("d3lite"), device, workload=wl(target_call_latency_ms=5000))
    assert p.refused is None and p.precision == precision and p.calls_per_replica >= 1


# --- a CPU as NFD reports it (CPUID family and model, no marketing name) ------------------------------------------------

PNAP_NFD = {"type": "cpu_high", "name": "CPU", "model": "Intel Family 6 Model 173 CPU",
            "raw_name": "Intel Family 6 Model 173 CPU Xeon 6 (Granite Rapids, P-core)", "cpu_amx": True,
            "cpu_avx512": True, "cpu_avx512_bf16": True, "cores": 128, "numa_nodes": 1}


def test_a_cpu_reported_by_cpuid_matches_the_calibration_of_its_microarchitecture():
    """pde-ditto 2026-12-05: the PNAP Xeon 6767P arrives from NFD as "Intel Family 6 Model 173" (Granite Rapids), so
    its calibration (recorded from lscpu's "Intel(R) Xeon(R) 6767P") never matched and the plan fell back to the
    same-architecture estimate. CPUs are classed by their CPUID family and model, which both names map to."""
    _shipped()
    assert calibration.canonical_class(calibration.device_class(PNAP_NFD, None)) == calibration.canonical_class(
        calibration.device_class(XEON, None)
    )
    d3lite = facts("d3lite", cost_basis={"cpu": "layer_width"})   # as the catalog lists it
    p = plan.size(d3lite, PNAP_NFD, workload=wl(target_call_latency_ms=5000), threads=16)
    assert p.refused is None and p.basis == calibration.CALIBRATED and p.calibration.endswith("vllm-sr/d3-lite")


def test_an_unknown_cpuid_keeps_its_own_class():
    zen4 = {"type": "cpu", "name": "CPU", "model": "AMD Family 25 Model 97 CPU", "cpu_avx512_bf16": True}
    assert calibration.device_class(zen4, None) == "cpu-amd-25-97"
