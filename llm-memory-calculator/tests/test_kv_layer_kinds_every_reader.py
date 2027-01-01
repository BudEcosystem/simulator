"""Every reader of "how many layers hold a KV cache" asks the one layer plan.

The over-count: a hybrid stack such as Qwen3.5 spells its Gated-DeltaNet layers
``"linear_attention"`` in ``layer_types``. Readers that decided "is this an
attention layer" by testing the string for ``"attention"`` -- the calculator's
hybrid layer count, the parameter counter -- or that never looked at the layer
kinds at all -- GenZ's model config, the serving memory model, the prefix cache
and the disaggregation transfer -- charged a KV cache on every layer: 4x on
Qwen3.5 (8 of 32 layers hold KV), 13x on Nemotron-H.

The fix is one table, ``layer_plan.kv_layer_counts``, over four kinds -- full,
sliding, cross and none -- read from whichever per-layer dialect the config
speaks, with no model names. These cases pin each reader to it, and pin the
plain dense and sliding-window figures so they cannot move.
"""

import copy
import inspect
import json
import warnings
from pathlib import Path

import pytest

from llm_memory_calculator import kv_layer_counts
from llm_memory_calculator.calculator import ModelMemoryCalculator
from llm_memory_calculator.genz.Models.get_language_model import (
    create_full_prefill_model,
    huggingface_config_to_model_config,
)
from llm_memory_calculator.genz.serving.constants import MemoryTier
from llm_memory_calculator.genz.serving.memory_model import MemoryModel, MemoryTierConfig
from llm_memory_calculator.genz.serving.prefix_cache import PrefixCacheAnalyzer
from llm_memory_calculator.layer_plan import cross_attention_tokens, resolve_layer_plan

FIXTURES = Path(__file__).parent / "fixtures"
BF16 = 2


def fixture(path):
    return json.loads((FIXTURES / path).read_text())


def serving_bytes_per_token(cfg):
    mc = huggingface_config_to_model_config(copy.deepcopy(cfg), "case")
    tier = MemoryTierConfig(tier=MemoryTier.DEVICE_HBM, capacity_bytes=80 * 2**30)
    return mc, MemoryModel(model_config=mc, tier_configs=[tier], precision_bytes=BF16)


def genz_kv_bytes(mc, seq):
    """The KV the GenZ op graph charges at prefill (what decode's fit check reads)."""
    from llm_memory_calculator.genz.analyse_model import get_model_df, get_summary_table
    from llm_memory_calculator.genz.system import System

    path = create_full_prefill_model(name=mc, input_sequence_length=seq)
    df = get_model_df(path, System(bits="bf16"), batch_size=1, intermediate_on_chip=True)
    table = get_summary_table(df)
    return float(table["KV Cache (MB)"].values[0]), float(table["Total Weights (MB)"].values[0])


# --------------------------------------------------------------- the hybrid case
# Qwen3.5-4B as shipped: 32 layers, `layer_types` 3 x linear_attention then 1 x
# full_attention, 4 KV heads of 256. Only the 8 full-attention layers hold KV.
QWEN35 = "hybrid_configs/Qwen_Qwen3.5-4B.json"
QWEN35_KV_PER_TOKEN = 2 * 4 * 256 * 8 * BF16  # K+V x heads x head_dim x layers x bytes


def test_the_hybrid_table_counts_only_full_attention_layers():
    counts = kv_layer_counts(fixture(QWEN35))
    assert (counts["full"], counts["sliding"], counts["cross"], counts["none"]) == (8, 0, 0, 24)


def test_the_calculator_kv_is_the_eight_full_layers():
    kv = ModelMemoryCalculator().calculate_kv_cache(fixture(QWEN35), 1, 32768, "bf16")
    assert kv * 1e9 == pytest.approx(QWEN35_KV_PER_TOKEN * 32768)


@pytest.mark.parametrize("cfg_of", [lambda c: c["text_config"], lambda c: c])
def test_the_hybrid_layer_count_no_longer_tests_for_the_word_attention(cfg_of):
    calc = ModelMemoryCalculator()
    calc.model_type = "hybrid"
    assert calc._count_attention_layers(cfg_of(fixture(QWEN35)), 32) == 8
    # The pinning check of the fix: no reader decides a layer kind by substring.
    src = inspect.getsource(ModelMemoryCalculator)
    assert '"attention" in str(lt).lower()' not in src


def test_a_bare_text_config_is_sized_the_same_through_every_attention_kernel():
    """The uniform kernels (MHA/GQA/MQA/MLA) read `_count_attention_layers` for a
    model marked hybrid; a bare text config reaches them."""
    tc = fixture(QWEN35)["text_config"]
    calc = ModelMemoryCalculator()
    calc.model_type = "hybrid"
    gqa = calc._calculate_kv_cache_gqa(tc, 1, 32768, BF16)
    assert gqa * 1e9 == pytest.approx(QWEN35_KV_PER_TOKEN * 32768)


def test_genz_and_every_serving_reader_charge_the_same_eight_layers():
    mc, mm = serving_bytes_per_token(fixture(QWEN35))
    assert mc.num_kv_layers() == 8
    assert mc.get_kv_size() * BF16 == QWEN35_KV_PER_TOKEN
    assert mm.bytes_per_token_kv == QWEN35_KV_PER_TOKEN
    assert PrefixCacheAnalyzer(mc, 0, cache_capacity_gb=1)._kv_bytes_per_token == QWEN35_KV_PER_TOKEN


def test_genz_s_op_graph_holds_kv_only_on_the_full_layers_and_keeps_the_weights():
    cfg = fixture(QWEN35)
    mc = huggingface_config_to_model_config(copy.deepcopy(cfg), "qwen35-case")
    kinds = [lc.attention_type for lc in mc.layer_configs]
    assert kinds.count("MHA-global") == 8 and kinds.count("Recurrent") == 24
    kv_mb, weights_mb = genz_kv_bytes(mc, 4096)
    assert kv_mb * 2**20 == pytest.approx(QWEN35_KV_PER_TOKEN * 4096)
    # The linear-attention layers keep their projection weights: only the KV
    # reads are gone. Same weights as a stack modelled all-attention.
    dense = huggingface_config_to_model_config(copy.deepcopy(cfg), "qwen35-all-attn")
    dense.layer_configs, dense.kv_layers = None, None
    dense.unique_layers, dense.layer_type = 1, [["MHA-global", "Dense"]]
    all_kv_mb, all_weights_mb = genz_kv_bytes(dense, 4096)
    assert weights_mb == pytest.approx(all_weights_mb)
    assert all_kv_mb == pytest.approx(4 * kv_mb)


@pytest.mark.parametrize(
    "name,full",
    [
        ("hybrid_configs/Qwen_Qwen3.6-27B.json", 16),  # layer_types, GDN
        ("hybrid_configs/Qwen_Qwen3-Next-80B-A3B-Instruct.json", 12),  # interval only
        ("hybrid_configs/nvidia_Nemotron-H-8B-Base-8K.json", 4),  # pattern string
        ("hybrid_configs/ai21labs_Jamba-v0.1.json", 4),  # period/offset
        ("hybrid_configs/LiquidAI_LFM2-2.6B.json", 8),  # short convolutions
        ("hybrid_configs/MiniMaxAI_MiniMax-Text-01.json", 10),  # lightning attention
    ],
)
def test_serving_kv_follows_the_layer_plan_whatever_the_dialect(name, full):
    cfg = fixture(name)
    plan = resolve_layer_plan(cfg)
    assert plan["num_full_layers"] == full
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mc, mm = serving_bytes_per_token(cfg)
    assert mc.num_kv_layers() == full
    per_layer = 2 * mc.num_key_value_heads * mc.head_dim * BF16
    assert mm.bytes_per_token_kv == per_layer * full


def test_genz_built_in_jamba_charges_its_attention_layers_only():
    from llm_memory_calculator.genz.Models import get_configs

    jamba = get_configs("ai21labs/Jamba-v0.1")  # attention every 8 layers at offset 4
    assert jamba.num_kv_layers() == 4


def test_a_layer_whose_attention_is_replaced_holds_no_kv():
    """DeciLM / Nemotron-51B: `replace_with_linear` and `no_op` attention layers."""
    from llm_memory_calculator.genz.Models import get_configs

    m = get_configs("nvidia/Llama-3_1-Nemotron-51B-Instruct")
    attn = [lc.attention_type for lc in m.layer_configs]
    assert "linear" in attn or "no_op" in attn
    held = [i for i, a in enumerate(attn) if a in ("MHA-global", "MHA-local")]
    assert m.num_kv_layers() == len(held) < m.num_decoder_layers
    assert m.get_kv_size() == sum(
        2 * m.get_layer_view(i).head_dim * m.get_layer_view(i).num_key_value_heads for i in held
    )


# -------------------------------------------------------- the sliding-window case
GPT_OSS = "hybrid_configs/openai_gpt-oss-120b.json"  # 18 sliding (128) + 18 full


def test_the_sliding_window_table_splits_windowed_and_full_layers():
    counts = kv_layer_counts(fixture(GPT_OSS))
    assert (counts["full"], counts["sliding"], counts["none"]) == (18, 18, 0)


def test_sliding_window_kv_figures_are_unchanged():
    """Pinned from main before this change: windowed layers are charged the full
    context by default (vLLM rewrites them in a mixed stack), the window only
    with an engine that allocates per layer."""
    calc = ModelMemoryCalculator()
    cfg = fixture(GPT_OSS)
    assert round(calc.calculate_kv_cache(cfg, 1, 32768, "bf16") * 1e9) == 2415919104
    per_layer_token = 2 * 8 * 64 * BF16
    saved = calc.calculate_kv_cache(cfg, 1, 32768, "bf16", {"heterogeneous_kv_layout": True})
    assert saved * 1e9 == pytest.approx(per_layer_token * (18 * 32768 + 18 * 128))


def test_a_uniform_window_is_a_sliding_stack_in_the_table():
    cfg = dict(model_type="mistral", num_hidden_layers=32, hidden_size=4096, num_attention_heads=32,
               num_key_value_heads=8, sliding_window=4096)
    assert kv_layer_counts(cfg)["sliding"] == 32
    assert kv_layer_counts(dict(cfg, use_sliding_window=False))["full"] == 32


def test_genz_models_windowed_layers_as_local_attention():
    mc, mm = serving_bytes_per_token(fixture(GPT_OSS))
    kinds = [lc.attention_type for lc in mc.layer_configs]
    assert kinds.count("MHA-local") == 18 and kinds.count("MHA-global") == 18
    assert mc.num_kv_layers() == 36  # both kinds hold KV


# ---------------------------------------------------------- the cross-attention case
# Mllama: 40 layers, 8 of them (`cross_attention_layers`) attend to the vision
# tower's output -- (448/14)^2 + 1 class token, per tile, 4 tiles = 4,100 tokens.
MLLAMA = "cross_attention/mllama_transformers-5.12-default.json"
MLLAMA_PER_LAYER_TOKEN = 2 * 8 * 128 * BF16


def test_cross_attention_layers_are_their_own_kind():
    counts = kv_layer_counts(fixture(MLLAMA))
    assert (counts["full"], counts["cross"], counts["none"]) == (32, 8, 0)
    assert cross_attention_tokens(fixture(MLLAMA)) == 4100


def test_cross_attention_layers_cache_the_tower_output_not_the_sequence():
    calc = ModelMemoryCalculator()
    kv = calc.calculate_kv_cache(fixture(MLLAMA), 1, 32768, "bf16")
    assert kv * 1e9 == pytest.approx(MLLAMA_PER_LAYER_TOKEN * (32 * 32768 + 8 * 4100))
    # The caller's encoder length wins over what the config states.
    kv = calc.calculate_kv_cache(fixture(MLLAMA), 1, 32768, "bf16", encoder_seq_length=1601)
    assert kv * 1e9 == pytest.approx(MLLAMA_PER_LAYER_TOKEN * (32 * 32768 + 8 * 1601))


def test_the_cross_cache_does_not_grow_with_the_sequence():
    calc = ModelMemoryCalculator()
    b = calc.kv_cache_breakdown(fixture(MLLAMA), seq_length=2048)
    assert b["num_cross_layers"] == 8 and b["cross_attention_tokens"] == 4100
    assert b["marginal_bytes_per_token"] == MLLAMA_PER_LAYER_TOKEN * 32


def test_an_unstated_encoder_length_charges_the_sequence_and_says_so():
    cfg = fixture(MLLAMA)
    del cfg["vision_config"]
    plan = ModelMemoryCalculator().resolve_kv_layer_plan(cfg, 8192)
    cross = [g for g in plan["groups"] if g["kind"] == "cross"][0]
    assert cross["effective_seq"] == 8192
    assert any("cross-attention" in n for n in plan["notes"])


def test_the_cross_layers_keep_their_attention_weights():
    plan = resolve_layer_plan(fixture(MLLAMA))
    assert plan["num_attention_param_layers"] == 40


def test_model_facts_read_the_same_cross_layers():
    """ModelFacts' per-token KV is the self-attention layers; a context's KV adds
    the cross layers over the tower's tokens -- the calculator's figure. Its
    parameter count (pinned from main) keeps the cross layers' weights."""
    from llm_memory_calculator.model.facts import ModelFacts

    facts = ModelFacts.from_config(fixture(MLLAMA))
    assert (facts.layers.full, facts.layers.cross, facts.layers.cross_tokens) == (32, 8, 4100)
    assert facts.kv_bytes_per_token() == MLLAMA_PER_LAYER_TOKEN * 32
    assert facts.kv_bytes_for_context(32768) == MLLAMA_PER_LAYER_TOKEN * (32 * 32768 + 8 * 4100)
    assert facts.params_total == 9775157248


# ------------------------------------------------------------ the plain dense case
LLAMA_8B = dict(model_type="llama", architectures=["LlamaForCausalLM"], hidden_size=4096,
                intermediate_size=14336, num_hidden_layers=32, num_attention_heads=32,
                num_key_value_heads=8, vocab_size=128256, max_position_embeddings=131072,
                hidden_act="silu", tie_word_embeddings=False)


def test_a_dense_model_s_figures_do_not_move():
    """Pinned from main before this change."""
    calc = ModelMemoryCalculator()
    assert kv_layer_counts(LLAMA_8B) == {"full": 32, "sliding": 0, "cross": 0, "none": 0,
                                         "depth": 32, "source": "uniform", "notes": []}
    assert round(calc.calculate_kv_cache(copy.deepcopy(LLAMA_8B), 1, 4096, "bf16") * 1e9) == 536870912
    assert round(calc.calculate_kv_cache(copy.deepcopy(LLAMA_8B), 1, 32768, "bf16") * 1e9) == 4294967296
    report = calc.calculate_total_memory(copy.deepcopy(LLAMA_8B), batch_size=1, seq_length=8192,
                                         precision="bf16")
    assert round(report.total_memory_gb * 1e9) == 19389122150
    assert round(report.kv_cache_gb * 1e9) == 1073741824
    assert report.parameter_count == 8567132160
    mc, mm = serving_bytes_per_token(LLAMA_8B)
    assert mc.layer_configs is None and mc.kv_layers is None
    assert mc.num_kv_layers() == 32
    assert mm.bytes_per_token_kv == 2 * 8 * 128 * 32 * BF16


# ------------------------------------------- cross-attention through GenZ and serving
# The Mllama fixture as transformers serialises the default config has
# `architectures: null`; the hub's copies say MllamaForConditionalGeneration.
# Both must be read, and every reader must charge the 8 cross layers over the
# tower's 4,100 tokens on top of the 32 self-attention layers over the sequence.


def mllama_truth(seq):
    return MLLAMA_PER_LAYER_TOKEN * (32 * seq + 8 * 4100)


@pytest.fixture(params=[None, ["MllamaForConditionalGeneration"]], ids=["arch-null", "arch-set"])
def mllama(request):
    cfg = fixture(MLLAMA)
    cfg["architectures"] = request.param
    return cfg


def test_genz_reads_mllama_whatever_its_architectures_say(mllama):
    mc = huggingface_config_to_model_config(copy.deepcopy(mllama), "mllama-case")
    kinds = [lc.attention_type for lc in mc.layer_configs]
    assert kinds.count("MHA-cross") == 8 and kinds.count("MHA-global") == 32
    assert (mc.num_kv_layers(), mc.num_cross_layers(), mc.cross_kv_tokens) == (32, 8, 4100)


@pytest.mark.parametrize("seq", [1024, 4096, 32768])
def test_genz_s_op_graph_charges_the_cross_layers_over_the_tower(mllama, seq):
    mc = huggingface_config_to_model_config(copy.deepcopy(mllama), "mllama-case")
    kv_mb, _ = genz_kv_bytes(mc, seq)
    assert kv_mb * 2**20 == pytest.approx(mllama_truth(seq))
    # ... and the per-token and per-request sizes say the same as the graph.
    assert (mc.get_kv_size() * seq + mc.get_cross_kv_size(seq)) * BF16 == mllama_truth(seq)
    calc = ModelMemoryCalculator().calculate_kv_cache(copy.deepcopy(mllama), 1, seq, "bf16")
    assert calc * 1e9 == pytest.approx(mllama_truth(seq))


@pytest.mark.parametrize("seq", [1024, 4096, 32768])
def test_serving_charges_the_cross_cache_once_per_request(mllama, seq):
    mc, mm = serving_bytes_per_token(mllama)
    assert mm.bytes_per_token_kv == MLLAMA_PER_LAYER_TOKEN * 32
    assert mm.cross_kv_bytes(seq) == MLLAMA_PER_LAYER_TOKEN * 8 * 4100
    assert mm.kv_bytes_for_request(seq) == mllama_truth(seq)
    blocks, tier = mm.allocate_kv_blocks("r1", seq)
    held = blocks * mm.bytes_per_block
    assert mllama_truth(seq) <= held < mllama_truth(seq) + 2 * mm.bytes_per_block
    # A second allocation for the same request adds tokens, not another cross cache.
    more, _ = mm.allocate_kv_blocks("r1", mm._block_size)
    assert more == 1


def test_the_scheduler_refuses_a_request_whose_cross_cache_can_never_fit(mllama):
    """Admission's can-it-ever-fit check counts the cross cache, as allocation does."""
    from llm_memory_calculator.genz.serving.batch_scheduler import BatchScheduler, SchedulerConfig
    from llm_memory_calculator.genz.serving.request import Request

    mc = huggingface_config_to_model_config(copy.deepcopy(mllama), "mllama-case")
    probe = MemoryModel(model_config=mc, tier_configs=[
        MemoryTierConfig(tier=MemoryTier.DEVICE_HBM, capacity_bytes=1)], precision_bytes=BF16)
    tokens_only = probe.bytes_per_block * (1024 // probe._block_size)
    # Room for the request's tokens, not for its tokens and its cross cache.
    cap = tokens_only + probe.bytes_per_block
    mm = MemoryModel(model_config=mc, tier_configs=[
        MemoryTierConfig(tier=MemoryTier.DEVICE_HBM, capacity_bytes=cap)], precision_bytes=BF16)
    sched = BatchScheduler("mllama-case", "A100_80GB_GPU", mm, SchedulerConfig())
    req = Request(request_id=1, model="mllama-case", input_tokens=1024,
                  max_output_tokens=8, arrival_time_ns=0)
    sched.add_request(req)
    sched.schedule(0)
    assert req in sched._failed
    with pytest.raises(MemoryError):
        mm.allocate_kv_blocks("r", 1024)


def test_the_disaggregation_transfer_carries_the_cross_cache(mllama):
    from llm_memory_calculator.genz.serving.disaggregation import DisaggregationAnalyzer

    mc = huggingface_config_to_model_config(copy.deepcopy(mllama), "mllama-case")
    moved = DisaggregationAnalyzer(mc, "A100_80GB_GPU")._estimate_kv_bytes(4000, 96)
    assert moved == mllama_truth(4096)


def test_a_model_without_cross_layers_has_no_cross_term():
    mc, mm = serving_bytes_per_token(LLAMA_8B)
    assert mc.num_cross_layers() == 0 and mm.cross_kv_bytes(4096) == 0
    assert mm.kv_bytes_for_request(4096) == mm.bytes_per_token_kv * 4096


# ------------------------------------------------ a layer kind nobody knows: one rule
# A kind the plan does not recognise, or a layer the list leaves unstated, is
# charged full attention everywhere -- calculator, GenZ, serving and ModelFacts
# -- and each says so. Charging it nothing under-sizes the cache if it attends.
UNKNOWN = "planner/models/unknown-arch.json"  # 28 x "frob_mixer", 8 KV heads of 128


def test_an_unknown_layer_kind_is_charged_dense_by_every_reader_and_noted():
    from llm_memory_calculator.model.facts import ModelFacts

    cfg = fixture(UNKNOWN)
    truth = 2 * 8 * 128 * BF16 * 28 * 4096
    calc = ModelMemoryCalculator()
    assert calc.calculate_kv_cache(copy.deepcopy(cfg), 1, 4096, "bf16") * 1e9 == pytest.approx(truth)
    notes = calc.resolve_kv_layer_plan(copy.deepcopy(cfg), 4096)["notes"]
    assert any("does not know" in n and "full attention" in n for n in notes)
    mc, mm = serving_bytes_per_token(cfg)
    assert mc.get_kv_size() * BF16 * 4096 == truth == mm.bytes_per_token_kv * 4096
    facts = ModelFacts.from_config(copy.deepcopy(cfg))
    assert facts.kv_bytes_for_context(4096) == truth
    assert "layer kinds: unknown, charged full attention" in facts.flags


def test_layers_a_short_layer_types_list_leaves_unstated_are_charged_dense():
    cfg = dict(LLAMA_8B, model_type="qwen3", layer_types=["full_attention"])
    counts = kv_layer_counts(cfg)
    assert counts["full"] == 32 and any("no `layer_types` entry" in n for n in counts["notes"])
    kv = ModelMemoryCalculator().calculate_kv_cache(copy.deepcopy(cfg), 1, 4096, "bf16")
    assert kv * 1e9 == pytest.approx(2 * 8 * 128 * BF16 * 32 * 4096)
    mc, _ = serving_bytes_per_token(cfg)
    assert mc.num_kv_layers() == 32


def test_an_mlp_only_slot_still_pays_nothing():
    cfg = dict(LLAMA_8B, layer_types=["full_attention", "mlp"] * 16)
    assert kv_layer_counts(cfg)["full"] == 16
    kv = ModelMemoryCalculator().calculate_kv_cache(copy.deepcopy(cfg), 1, 4096, "bf16")
    assert kv * 1e9 == pytest.approx(2 * 8 * 128 * BF16 * 16 * 4096)
