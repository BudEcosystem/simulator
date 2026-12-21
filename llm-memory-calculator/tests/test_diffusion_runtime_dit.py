"""Bud spec 035 IG3 (D-16, D-17, CONTRACTS C14): the DiT families in ``llm_memory_calculator.diffusion_runtime``.

FLUX.1-schnell, FLUX.2 klein 4B, Z-Image-Turbo, Qwen Image and SD3.5 medium/large, sized from their vendor diffusers
folders quantized to q8_0 at load, with time and memory calibrated on the L40S runs of spikes/sdcpp/IG3_RESULTS.md.
Fixtures: header-only copies of the ungated vendor repositories (``tools/diffusion_header_fixtures.py``) and
synthetic tables for the gated ones (``diffusion_dit_synthetic.py``).
"""

import functools
import importlib.util
import json
import math
import os
import sys

import pytest

from llm_memory_calculator import diffusion_runtime as dr
from llm_memory_calculator.diffusion_runtime import calibration, families, memory, plan

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import diffusion_dit_synthetic as synthetic  # noqa: E402

FIX = os.path.join(HERE, "fixtures", "diffusion_runtime")
RUNS = os.path.join(HERE, "..", "tools", "data", "diffusion_runtime_runs")
L40S = {"type": "cuda", "name": "NVIDIA L40S", "mem_per_GPU_in_GB": 46}
H100 = {"type": "cuda", "name": "NVIDIA H100 80GB HBM3", "mem_per_GPU_in_GB": 80}
XEON = {"type": "cpu", "name": "Intel(R) Xeon(R) 6767P", "cpu_amx": True, "cpu_avx512": True, "physical_cores": 64,
        "numa_nodes": 1}
DIT = ("flux1", "flux2", "zimage", "qwenimage", "sd3")
#: IG3_RESULTS per-family table (L40S, q8_0, full slice): s/step at 1024^2 (cfg > 1 runs two evaluations a step)
IG3_S_PER_STEP_1024 = {"flux1": 0.62, "flux2": 0.27, "zimage": 0.37, "sd3-medium": 0.27, "sd3-large": 0.60,
                       "qwenimage": 1.35}
#: the engine's q8_0 weights (DiT / text encoders / VAE), IG3_RESULTS
ENGINE_Q8 = {"flux1": (12208.62, 5061.17, 160.0), "flux2": (4101.4, 4076.43, 160.43),
             "zimage": (6272.71, 4076.43, 160.0), "qwenimage": (20753.55, 7165.44, 242.1),
             "sd3-medium": (3185.8, 6390.47, 160.0), "sd3-large": (8601.29, 6390.47, 160.0)}


@functools.lru_cache(maxsize=None)
def _facts(name):
    return dr.facts(os.path.join(FIX, name))


@pytest.fixture(scope="module")
def gated(tmp_path_factory):
    root = tmp_path_factory.mktemp("gated")
    return {
        "flux1-schnell": dr.facts(synthetic.flux1_repo(str(root / "FLUX.1-schnell"))),
        "sd35-medium": dr.facts(synthetic.sd35_repo(str(root / "stable-diffusion-3.5-medium"), False)),
        "sd35-large": dr.facts(synthetic.sd35_repo(str(root / "stable-diffusion-3.5-large"), True)),
        "root": str(root),
    }


def _engine_facts(cal_family, profile=None):
    """Facts carrying the engine's own q8_0 weights (IG3 log), for the memory model against the measured runs."""
    fam = families.base_family(cal_family)
    dit, enc, vae = ENGINE_Q8[cal_family]
    comps = {}
    encoders = [c for c in dr.FAMILIES[fam].components if c.role == families.TEXT_ENCODER]
    comps["transformer"] = {"params": 1, "q8_0_bytes": int(dit * 2**20)}
    for i, c in enumerate(encoders):
        comps[c.name] = {"params": 1, "q8_0_bytes": int(enc * 2**20) if i == 0 else 1}
    comps["vae"] = {"params": 1, "bytes": int(vae * 2**20)}
    names = {"flux1": "flux1-schnell", "flux2": "flux2-klein-4b", "zimage": "z-image-turbo", "qwenimage": "qwen-image",
             "sd3-medium": "sd35-medium", "sd3-large": "sd35-large"}
    return dr.facts_from_components(fam, comps, profile=profile or names[cal_family])


def _ig3_runs():
    base = os.path.join(RUNS, "682da3a", "l40s")
    out = []
    for config in sorted(os.listdir(base)):
        if config.startswith("ig3-"):
            with open(os.path.join(base, config, "run.json")) as f:
                out.append({**json.load(f), "config": config})
    return out


def _size(facts, device, **workload):
    return dr.size(facts, device, workload)


# --------------------------------------------------------------------------------------------------------------------
# Families, profiles and facts (D-16, D-17, C14.1, C14.3)
# --------------------------------------------------------------------------------------------------------------------

def test_the_dit_families_and_their_engine_flags():
    flags = {name: {c.name: c.flag for c in dr.FAMILIES[name].components} for name in DIT}
    assert flags == {
        "flux1": {"transformer": "diffusion_model", "text_encoder": "clip_l", "text_encoder_2": "t5xxl", "vae": "vae"},
        "flux2": {"transformer": "diffusion_model", "text_encoder": "llm", "vae": "vae"},
        "zimage": {"transformer": "diffusion_model", "text_encoder": "llm", "vae": "vae"},
        "qwenimage": {"transformer": "diffusion_model", "text_encoder": "llm", "vae": "vae"},
        "sd3": {"transformer": "diffusion_model", "text_encoder": "clip_l", "text_encoder_2": "clip_g",
                "text_encoder_3": "t5xxl", "vae": "vae"},
    }
    pipelines = {name: dr.FAMILIES[name].pipelines for name in DIT}
    assert pipelines == {"flux1": ("FluxPipeline",), "flux2": ("Flux2KleinPipeline",), "zimage": ("ZImagePipeline",),
                         "qwenimage": ("QwenImagePipeline",), "sd3": ("StableDiffusion3Pipeline",)}
    for name in DIT:
        fam = dr.FAMILIES[name]
        assert fam.dit and not fam.edit_ok and fam.weight_type == "q8_0" and fam.sampler == "euler"
        assert all(c.flag in families.ENGINE_FLAGS for c in fam.components)
    assert {dr.FAMILIES[n].vae_kind for n in DIT} == {"flux-16ch", "flux2-32ch", "wan"}
    assert dr.FAMILIES["qwenimage"].flow_shift == 3.0 and dr.FAMILIES["qwenimage"].min_device_gb == 24.0
    # the UNet families keep their IG1/IG2 shape: no flags, no load quantization, every one edits
    for name in ("sd1", "sd2", "sdxl"):
        fam = dr.FAMILIES[name]
        assert not fam.dit and fam.weight_type is None and fam.edit_ok and all(c.flag is None for c in fam.components)


@pytest.mark.parametrize("name,family,profile", [
    ("flux2-klein-4b", "flux2", "flux2-klein-4b"),
    ("z-image-turbo", "zimage", "z-image-turbo"),
    ("qwen-image", "qwenimage", "qwen-image"),
])
def test_detects_the_ungated_vendor_repositories(name, family, profile):
    assert dr.detect(os.path.join(FIX, name)) == family
    assert _facts(name).profile == profile and _facts(name).layout == "components"


def test_profiles_are_ig3_results_recommended_ones(gated):
    """IG3_RESULTS "Recommended family profiles", SD3.5 large at the model card's cfg 3.5 (D-16); every default size is
    1024^2, a multiple of 64 (D-7), Qwen Image's native 1328^2 included."""
    got = {f.profile: (f.default_steps, f.default_cfg, f.base_size, f.sampler, f.flow_shift, f.time_family)
           for f in (_facts("flux2-klein-4b"), _facts("z-image-turbo"), _facts("qwen-image"),
                     gated["flux1-schnell"], gated["sd35-medium"], gated["sd35-large"])}
    assert got == {
        "flux1-schnell": (4, 1.0, 1024, "euler", None, "flux1"),
        "flux2-klein-4b": (4, 1.0, 1024, "euler", None, "flux2"),
        "z-image-turbo": (8, 1.0, 1024, "euler", None, "zimage"),
        "qwen-image": (20, 2.5, 1024, "euler", 3.0, "qwenimage"),
        "sd35-medium": (40, 4.5, 1024, "euler", None, "sd3-medium"),
        "sd35-large": (28, 3.5, 1024, "euler", None, "sd3-large"),
    }
    for f in got:
        assert dr.PROFILES[f].base_size % 64 == 0
    for f in (_facts("qwen-image"), gated["sd35-large"]):
        assert not f.cpu_ok and not f.edit_ok
    # D-18 / IG4.2: the few-step DiTs measured on the Xeon 6767P run on CPUs
    for f in (gated["flux1-schnell"], _facts("flux2-klein-4b"), _facts("z-image-turbo")):
        assert f.cpu_ok and not f.edit_ok


def test_samplers_and_schedulers_a_caller_may_pick():
    """C13.2: flow DiTs take Euler and Euler ancestral (one evaluation a step, flow-aware); the engine picks their
    schedule itself, so none is offered. UNet families keep the k-diffusion lists."""
    klein = _facts("flux2-klein-4b")
    assert klein.samplers == ("euler", "euler_a") and klein.schedulers == ()
    sd15 = dr.facts(os.path.join(FIX, "sd15"))
    assert "dpm++2m" in sd15.samplers and "karras" in sd15.schedulers and sd15.sampler is None


def test_sharded_components_sum_their_shards_and_name_the_index():
    z = _facts("z-image-turbo")
    files = z.engine_components
    assert files == {"diffusion_model": "transformer/diffusion_pytorch_model.safetensors.index.json",
                     "llm": "text_encoder/model.safetensors.index.json",
                     "vae": "vae/diffusion_pytorch_model.safetensors"}
    dit = next(c for c in z.components if c.flag == "diffusion_model")
    shards = [os.path.join(FIX, "z-image-turbo", "transformer", n) for n in sorted(os.listdir(
        os.path.join(FIX, "z-image-turbo", "transformer"))) if n.endswith(".safetensors")]
    assert len(shards) == 3
    tensors = [t for s in shards for t in families.read_safetensors_header(s)]
    assert dit.params == sum(t.numel for t in tensors) and dit.params == pytest.approx(6.155e9, rel=1e-3)
    assert dit.stored_bytes == sum(families.stored_bytes(t) for t in tensors)    # fp32: 4 bytes a parameter
    assert dit.stored_bytes == 4 * dit.params
    qwen = _facts("qwen-image")
    assert next(c for c in qwen.components if c.role == "denoiser").params == pytest.approx(20.43e9, rel=1e-3)


def test_a_missing_shard_is_an_error(tmp_path):
    import shutil
    shutil.copytree(os.path.join(FIX, "z-image-turbo"), tmp_path / "z-image-turbo")
    os.remove(tmp_path / "z-image-turbo" / "transformer" / "diffusion_pytorch_model-00002-of-00003.safetensors")
    with pytest.raises(dr.FamilyError, match="shards missing"):
        dr.facts(str(tmp_path / "z-image-turbo"))


def _t(name, shape, dtype="bf16"):
    numel = math.prod(shape)
    return families.Tensor(name, tuple(shape), dtype, numel * (2 if dtype in ("bf16", "f16", "f32") else 0))


def test_the_load_quantization_rule_is_the_engines():
    """``tensor_should_be_converted``: innermost dim a multiple of 32, more than one row, no bias/scale, none of the
    kept layers; q8_0 is 34 bytes per 32 elements."""
    q = families.converts_at_load
    assert q(_t("transformer_blocks.0.attn.to_q.weight", (3072, 3072)), "q8_0")
    assert not q(_t("transformer_blocks.0.attn.to_q.bias", (3072,)), "q8_0")
    assert not q(_t("transformer_blocks.0.attn.norm_q.weight", (128,)), "q8_0")            # one row
    assert not q(_t("conv.weight", (512, 512, 3, 3)), "q8_0")                               # innermost 3
    assert not q(_t("x.weight", (64, 1, 48)), "q8_0")                                       # 48 % 32
    for kept in ("x_embedder.weight", "context_embedder.weight", "time_text_embed.text_embedder.linear_1.weight",
                 "text_model.embeddings.token_embedding.weight", "pos_embed.pos_embed", "norm_out.linear.weight",
                 "proj_out.weight", "img_in.weight", "txt_in.weight", "final_layer.linear.weight",
                 "adaln.scale_shift_table", "blocks.0.mod.scale", "w.weight_scale"):
        assert not q(_t(kept, (3072, 3072)), "q8_0"), kept
    assert q(_t("single_transformer_blocks.0.proj_out.weight", (3072, 15360)), "q8_0")     # not the top-level one
    assert not q(_t("a.weight", (64, 64)), None)
    with pytest.raises(dr.FamilyError):
        q(_t("a.weight", (64, 64)), "q4_0")
    held, stored, converted = families.held_at_load(
        [_t("a.weight", (64, 64)), _t("a.bias", (64,), "f32"), _t("pos", (2,), "i64")], families.DENOISER, "q8_0")
    assert [h.held_bytes for h in held] == [64 * 64 // 32 * 34, 64 * 4, 0] and held[0].dtype == "q8_0"
    assert (stored, converted) == (64 * 64 * 2 + 64 * 4, 64 * 64 * 2)
    # a VAE's float32 that is not converted is held at 16 bits; a DiT's at 32
    vae, _, _ = families.held_at_load([_t("conv.weight", (8, 8, 3, 3), "f32")], families.VAE, "q8_0")
    dit, _, _ = families.held_at_load([_t("conv.weight", (8, 8, 3, 3), "f32")], families.DENOISER, "q8_0")
    assert vae[0].held_bytes == 8 * 8 * 9 * 2 and dit[0].held_bytes == 8 * 8 * 9 * 4


def test_weights_after_load_quantization_against_the_engines_q8_gguf_runs(gated):
    """The diffusers weights quantized at load against the q8_0 GGUFs IG3 ran: Z-Image's DiT and the shared Qwen3-4B
    exactly, Qwen Image's DiT and FLUX.1's within 1%. Qwen Image's diffusers text encoder carries the vision tower and
    the LM head the GGUF dropped, so it counts more, never less (IG3.0 checks what the engine loads)."""
    def mib(f):
        return {key: sum(c.bytes for c in f.components if c.role == role) / 2**20
                for key, role in (("dit", "denoiser"), ("te", "text_encoder"), ("vae", "vae"))}
    z, q, k, f1 = mib(_facts("z-image-turbo")), mib(_facts("qwen-image")), mib(_facts("flux2-klein-4b")), \
        mib(gated["flux1-schnell"])
    assert z["dit"] == pytest.approx(ENGINE_Q8["zimage"][0], rel=0.001)
    assert z["te"] == pytest.approx(ENGINE_Q8["zimage"][1], rel=0.001)
    assert k["te"] == pytest.approx(ENGINE_Q8["flux2"][1], rel=0.001)
    assert q["dit"] == pytest.approx(ENGINE_Q8["qwenimage"][0], rel=0.005)
    assert f1["dit"] == pytest.approx(ENGINE_Q8["flux1"][0], rel=0.01)
    assert q["te"] > ENGINE_Q8["qwenimage"][1]
    assert k["dit"] == pytest.approx(ENGINE_Q8["flux2"][0], rel=0.04)      # the GGUF keeps more layers at f16
    for facts in (_facts("z-image-turbo"), _facts("qwen-image"), _facts("flux2-klein-4b")):
        assert facts.precision == "q8_0"
    assert z["vae"] == pytest.approx(158, abs=3) and q["vae"] == pytest.approx(ENGINE_Q8["qwenimage"][2], abs=1)


def test_facts_from_components_as_budmodel_sends_them():
    """C14.3: stored params/bytes with flag and file; held at params x 1.08 (never under the header rule), or exactly
    at ``q8_0_bytes`` when budmodel sends it."""
    z = _facts("z-image-turbo")
    comps = {c.name: {"params": c.params, "bytes": c.stored_bytes, "dtype": "f32" if c.role == "denoiser" else "bf16",
                      "flag": c.flag, "file": c.file} for c in z.components}
    comps["vae"]["bytes"] = next(c.bytes for c in z.components if c.role == "vae")
    est = dr.facts_from_components("zimage", comps, name="Tongyi-MAI/Z-Image-Turbo")
    assert est.profile == "z-image-turbo" and est.precision == "q8_0" and est.layout == "components"
    assert est.engine_components == z.engine_components
    assert z.weights_mib <= est.weights_mib <= z.weights_mib * 1.02
    exact = {k: dict(v, q8_0_bytes=c.bytes) for (k, v), c in zip(comps.items(), z.components)}
    assert dr.facts_from_components("zimage", exact, name="Tongyi-MAI/Z-Image-Turbo").weights_mib == \
        pytest.approx(z.weights_mib)
    bad = dict(comps, text_encoder=dict(comps["text_encoder"], flag="t5xxl"))
    with pytest.raises(dr.FamilyError, match="--llm"):
        dr.facts_from_components("zimage", bad, name="Tongyi-MAI/Z-Image-Turbo")
    with pytest.raises(dr.FamilyError, match="text_encoder"):
        dr.facts_from_components("zimage", {"transformer": comps["transformer"], "vae": comps["vae"]},
                                 name="Tongyi-MAI/Z-Image-Turbo")


def test_the_estimate_from_parameters_never_counts_low(gated):
    for facts in (_facts("flux2-klein-4b"), _facts("z-image-turbo"), _facts("qwen-image"), gated["flux1-schnell"],
                  gated["sd35-medium"], gated["sd35-large"]):
        for c in facts.components:
            if c.role != "vae":
                assert c.bytes <= c.params * families.held_per_param(facts.family, c.flag), (facts.profile, c.name)


def test_refused_models_and_profiles(gated):
    """D-16: FLUX.1-dev from diffusers (served only from its GGUF, as flux1dev) by name or by its guidance embedding, SD3.5 Large Turbo, and a DiT that is
    none of the admitted profiles (FLUX.2 klein 9B, Z-Image base)."""
    root = gated["root"]
    with pytest.raises(dr.FamilyError, match="flux1dev family"):
        dr.facts(synthetic.flux1_repo(os.path.join(root, "FLUX.1-renamed"), guidance=True))
    comps = {c.name: {"params": c.params, "bytes": c.stored_bytes, "flag": c.flag, "file": c.file}
             for c in gated["flux1-schnell"].components}
    with pytest.raises(dr.FamilyError, match="flux1dev family"):
        dr.facts_from_components("flux1", comps, name="black-forest-labs/FLUX.1-dev")
    with pytest.raises(dr.FamilyError, match="flux1dev family"):
        dr.facts_from_components("flux1", dict(comps, transformer=dict(comps["transformer"],
                                                                         config={"guidance_embeds": True})),
                                 name="someone/my-flux")
    with pytest.raises(dr.FamilyError, match="admitted profiles"):
        dr.facts_from_components("flux1", comps, name="someone/my-flux")       # cannot tell schnell from dev
    assert dr.facts_from_components("flux1", comps, name="black-forest-labs/FLUX.1-schnell").profile == "flux1-schnell"
    sd3 = {c.name: {"params": c.params, "bytes": c.stored_bytes} for c in gated["sd35-large"].components}
    with pytest.raises(dr.FamilyError, match="Turbo"):
        dr.facts_from_components("sd3", sd3, name="stabilityai/stable-diffusion-3.5-large-turbo")
    # SD3.5 medium against large by the transformer's size where the name does not say
    assert dr.facts_from_components("sd3", sd3, name="acme/sd35").profile == "sd35-large"
    sd3m = {c.name: {"params": c.params, "bytes": c.stored_bytes} for c in gated["sd35-medium"].components}
    assert dr.facts_from_components("sd3", sd3m, name="acme/sd35").profile == "sd35-medium"
    k = _facts("flux2-klein-4b")
    big = {c.name: {"params": c.params * (3 if c.role == "denoiser" else 1), "bytes": c.stored_bytes}
           for c in k.components}
    with pytest.raises(dr.FamilyError, match="admitted profiles"):
        dr.facts_from_components("flux2", big, name="black-forest-labs/FLUX.2-klein-9B")
    zc = {c.name: {"params": c.params, "bytes": c.stored_bytes} for c in _facts("z-image-turbo").components}
    with pytest.raises(dr.FamilyError, match="admitted profiles"):
        dr.facts_from_components("zimage", zc, name="Tongyi-MAI/Z-Image")


# --------------------------------------------------------------------------------------------------------------------
# Calibration (spikes/sdcpp/IG3_RESULTS.md, raw/ig3-l40s.txt)
# --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fam", sorted(IG3_S_PER_STEP_1024))
def test_l40s_entries_reproduce_ig3_seconds_per_step(fam):
    e = calibration.load()["entries"][f"L40S_48GB_GPU/{fam}/q8_0"]
    m = calibration._model(f"L40S_48GB_GPU/{fam}/q8_0", e, calibration.CALIBRATED)
    cfg = {"sd3-medium": 4.5, "sd3-large": 4.5, "qwenimage": 2.5}.get(fam, 1.0)
    # Qwen Image's fit spans 1024^2 and 1328^2, so its 1024^2 step sits 5.5% over the measured one (never under)
    assert m.step_s(1024, 1024, cfg) == pytest.approx(IG3_S_PER_STEP_1024[fam], rel=0.06)
    decode = 0.42 if fam == "qwenimage" else 0.34
    assert m.decode_s(1024, 1024) == pytest.approx(decode, rel=0.05)
    assert m.decode_s(512, 512) == pytest.approx(0.09 if fam == "qwenimage" else 0.08, abs=0.01)


def test_dit_buffers_are_ig3s():
    cuda = calibration.buffers("cuda")
    assert cuda["vae_mib_per_512sq"]["flux-16ch"] == pytest.approx(704.0)
    assert cuda["vae_mib_per_512sq"]["flux2-32ch"] == pytest.approx(704.0)
    assert memory.vae_buffer_mib("wan", 1024, 1024) == pytest.approx(2308.5, rel=0.005)
    assert memory.vae_buffer_mib("wan", 1328, 1328) == pytest.approx(3880.9, rel=0.005)
    assert memory.vae_buffer_mib("flux-16ch", 1024, 1024, tiled=True) == pytest.approx(176.0)
    # the DiT's own buffer never sets the peak from 512^2 up (IG3: 819 / 928 / 646 / 270 / 386 / 653 MiB at 1024^2)
    for fam in ("flux1", "flux2", "zimage", "sd3-medium", "sd3-large", "qwenimage"):
        dit, _ = memory.unet_buffer_mib(fam, 2.5 if fam in ("qwenimage",) else 4.5 if fam.startswith("sd3") else 1.0,
                                        1024, 1024)
        vae = memory.vae_buffer_mib(dr.FAMILIES[families.base_family(fam)].vae_kind, 1024, 1024)
        assert dit < vae, fam


def test_ig3_level_factors_and_the_unet_ones_untouched():
    f = calibration.level_factor
    for fam in ("flux1", "zimage", "sd3-medium", "sd3-large"):
        assert 1.0 <= f("L40S_48GB_GPU", fam, "evict") <= 1.05, fam
    assert f("L40S_48GB_GPU", "flux1", "stream") == pytest.approx(2.15, abs=0.02)
    assert f("L40S_48GB_GPU", "flux2", "stream") == pytest.approx(1.76, abs=0.02)
    assert f("L40S_48GB_GPU", "qwenimage", "stream") == pytest.approx(2.375, abs=0.01)
    assert f("L40S_48GB_GPU", "flux1", "tiled") == pytest.approx(3.81 / 3.08, abs=0.01)
    # a DiT without its own factor takes the largest DiT one (IG4.3 round 2: P-H3-Image at 14 GB, its DiT streamed,
    # x4.2); a UNet keeps the UNet ones
    assert f("L40S_48GB_GPU", "sd3-large", "stream") == pytest.approx(4.205, abs=0.01)
    assert f("L40S_48GB_GPU", "sd1", "stream") == pytest.approx(2.205, abs=0.01)
    assert f("RTX3050_LAPTOP_GPU", "sdxl", "stream") == pytest.approx(2.205, abs=0.01)
    assert f("RTX3050_LAPTOP_GPU", "qwenimage", "stream") == pytest.approx(4.205, abs=0.01)
    assert calibration.stream_resident_share("L40S_48GB_GPU", "flux1") == pytest.approx(0.34)
    assert calibration.stream_resident_share("L40S_48GB_GPU", "zimage") == pytest.approx(0.75)   # largest: Z-Image L2P


def test_every_full_dit_run_is_within_the_peak_model():
    """Peak = weights + max(DiT buffer, VAE buffer) + 375 MiB never counts low; FLUX.1 and SD3.5 land within 10 MiB,
    Z-Image and Qwen Image within ~130 (their context is smaller) and FLUX.2 klein within ~920 (its encoder stays
    partly off the GPU)."""
    checked = 0
    for r in _ig3_runs():
        if r["level"] != "full" or r["precision"] != "q8_0" or r["flags"]:
            continue
        facts = _engine_facts(r["family"])
        predicted = memory.peak_vram_mib(facts, r["width"], r["height"], r["cfg"], 375.0)
        bound = 950 if r["family"] == "flux2" else 150
        assert r["gpu_mib_peak"] <= predicted <= r["gpu_mib_peak"] + bound, r["config"]
        checked += 1
    assert checked >= 17


def test_the_lower_levels_cover_what_ig3_measured_at_each_slice():
    """The evict level (text encoders evicted, DiT + VAE resident) and the stream level (the measured DiT share) never
    under-count the VRAM the engine used at the slices where it did that."""
    seen = set()
    for r in _ig3_runs():
        if r["level"] not in ("evict", "stream"):
            continue
        facts = _engine_facts(r["family"])
        if r["level"] == "evict":
            predicted = memory.evicted_peak_mib(facts, r["width"], r["height"], r["cfg"], 375.0)
        else:
            predicted = memory.stream_peak_mib(facts, r["width"], r["height"], r["cfg"], 375.0,
                                               device_class="L40S_48GB_GPU")
        assert predicted >= r["gpu_mib_peak"], r["config"]
        seen.add(r["level"])
    assert seen == {"evict", "stream"}


# --------------------------------------------------------------------------------------------------------------------
# Plans (C14.1, D-16)
# --------------------------------------------------------------------------------------------------------------------

def test_dit_plans_on_the_l40s_carry_c14(gated):
    for facts in (_facts("flux2-klein-4b"), _facts("z-image-turbo"), _facts("qwen-image"), gated["flux1-schnell"],
                  gated["sd35-medium"], gated["sd35-large"]):
        p = _size(facts, L40S, images_per_minute=6, target_seconds_per_image=120)
        assert p.refused is None, (facts.profile, p.refused)
        assert (p.width, p.height) == (1024, 1024) and p.level == "full" and p.basis == "calibrated"
        assert p.layout == "components" and p.weight_type == "q8_0" and p.sampler == "euler"
        assert set(p.components) <= set(families.ENGINE_FLAGS) and "diffusion_model" in p.components
        assert p.samplers == ["euler", "euler_a"] and p.schedulers == []
        assert p.load_seconds and p.load_seconds > 0
        assert not p.edit_ok and not p.edits
        d = p.to_dict()
        assert d["components"] == p.components and d["load_seconds"] == p.load_seconds
    klein = _size(_facts("flux2-klein-4b"), L40S, images_per_minute=6, target_seconds_per_image=10)
    assert klein.t_image_s == 1.73 and klein.t_image_source == "measured"
    assert klein.components == {"diffusion_model": "transformer/diffusion_pytorch_model.safetensors",
                                "llm": "text_encoder/model.safetensors.index.json",
                                "vae": "vae/diffusion_pytorch_model.safetensors"}
    qwen = _size(_facts("qwen-image"), L40S, images_per_minute=2, target_seconds_per_image=60)
    assert qwen.flow_shift == 3.0 and qwen.t_image_s == 27.65 and qwen.cfg == 2.5
    large = _size(gated["sd35-large"], L40S, images_per_minute=2, target_seconds_per_image=60)
    assert large.calibration == "L40S_48GB_GPU/sd3-large/q8_0" and large.cfg == 3.5
    assert large.t_image_s == pytest.approx(17.42, rel=0.01)        # cfg 3.5 and 4.5 both run two evaluations


def test_load_seconds_is_the_stored_read_plus_the_quantization():
    z = _facts("z-image-turbo")
    mib = 2**20
    expect = z.stored_bytes / mib / plan.LOAD_READ_MIB_PER_S + z.converted_bytes / mib / plan.LOAD_QUANTIZE_MIB_PER_S
    assert plan.load_seconds(z) == math.ceil(expect)
    assert z.converted_bytes <= z.stored_bytes
    assert plan.load_seconds(dr.facts(os.path.join(FIX, "sd15"))) is None


def test_unet_plans_are_unchanged_by_ig3():
    p = _size(dr.facts(os.path.join(FIX, "sd15")), L40S, width=512, height=512, images_per_minute=6,
              target_seconds_per_image=10)
    assert p.layout is None and p.weight_type is None and p.components == {} and p.load_seconds is None
    assert p.sampler is None and p.flow_shift is None and "dpm++2m" in p.samplers


def test_flux1_schnell_plans_on_a_measured_cpu(gated):
    """Bud spec 035 D-18: FLUX.1-schnell (4 steps) ran on Pnap's Xeon 6767P from its diffusers repository, so a CPU
    plan is offered like SD-Turbo's (D-12), sized from those runs; its 16-channel VAE has no TAESD in the image."""
    p = _size(gated["flux1-schnell"], XEON, width=1024, height=1024, images_per_minute=0.5, target_seconds_per_image=300)
    assert p.refused is None and p.device_type == "cpu" and p.gpus == 0 and p.replicas >= 1
    assert p.threads in (8, 16, 32) and p.basis == "calibrated"
    assert "/flux1/q8_0/t" in p.calibration
    assert p.decoder == "vae" and p.taesd is None
    assert p.weight_type == "q8_0" and p.load_seconds is not None and "diffusion_model" in p.components
    assert p.host_memory_mib > 12 * 1024                       # the q8_0 DiT alone is ~12 GiB


def test_flux1_on_cpu_refuses_a_target_it_cannot_meet(gated):
    p = _size(gated["flux1-schnell"], XEON, width=1024, height=1024, images_per_minute=1, target_seconds_per_image=10)
    assert p.refused and "on this CPU" in p.refused and p.replicas == 0


def test_more_threads_make_flux1_faster_on_cpu(gated):
    f = gated["flux1-schnell"]
    load = {"width": 512, "height": 512, "images_per_minute": 1, "target_seconds_per_image": 600}
    t8, t32 = (dr.size(f, XEON, load, threads=t).t_image_alone_s for t in (8, 32))
    assert t32 < t8


@pytest.mark.parametrize("name", ["qwen-image"])
def test_other_dit_families_stay_off_cpus(name):
    """Qwen Image takes 20 steps (D-12) and has no CPU run."""
    p = _size(_facts(name), XEON, width=1024, height=1024, images_per_minute=1, target_seconds_per_image=3600)
    assert p.refused and p.replicas == 0


def test_an_unmeasured_gpu_carries_the_l40s_at_the_same_precision():
    p = _size(_facts("z-image-turbo"), H100, images_per_minute=6, target_seconds_per_image=30)
    assert p.refused is None and p.calibration == "L40S_48GB_GPU/zimage/q8_0" and p.basis == "estimated"
    assert p.t_image_s < 3.54 / 0.8 * 1.01


def test_qwen_image_below_24_gb_only_streams_within_the_target():
    """IG3_RESULTS: Qwen Image needs 33.8 GiB (q8) for full speed; below 24 GB it is planned only at a streaming level
    that meets the target (x2.4), otherwise refused with the reason."""
    qwen = _facts("qwen-image")
    small = dict(L40S, mem_per_GPU_in_GB=20)                         # a 20 GiB share of the card (budsim shared mode)
    ok = _size(qwen, small, images_per_minute=1, target_seconds_per_image=120)
    assert ok.refused is None and ok.level == "stream" and ok.t_image_s == pytest.approx(27.65 * 2.375, rel=0.01)
    assert any("at least 24 GB" in w for w in ok.warnings)
    slow = _size(qwen, small, images_per_minute=1, target_seconds_per_image=60)
    assert slow.refused and "at least 24 GB" in slow.refused and "streams its DiT" in slow.refused
    tiny = _size(qwen, dict(L40S, mem_per_GPU_in_GB=12), images_per_minute=1, target_seconds_per_image=600)
    assert tiny.refused and "slice" in tiny.refused
    # a (hypothetical) Qwen Image small enough to fit fully below the floor is still refused there
    comps = {c.name: {"params": c.params // 8, "bytes": c.stored_bytes // 8} for c in qwen.components}
    shrunk = dr.facts_from_components("qwenimage", comps, name="Qwen/Qwen-Image")
    p = _size(shrunk, small, images_per_minute=1, target_seconds_per_image=600)
    assert p.refused and "not a streaming one" in p.refused
    assert _size(qwen, dict(L40S, mem_per_GPU_in_GB=24), images_per_minute=1,
                 target_seconds_per_image=120).refused is None


def test_ig3_import_reproduces_the_committed_runs(tmp_path):
    """The IG3 runs are generated by tools/diffusion_ig3_import.py from the spike's raw file and engine logs. Runs
    where IG3_RAW (spikes/sdcpp/raw/ig3-l40s.txt) and IG3_LOGS (the engine-log directory) are set; skipped
    otherwise."""
    raw, logs = os.environ.get("IG3_RAW"), os.environ.get("IG3_LOGS")
    if not (raw and logs):
        pytest.skip("IG3_RAW / IG3_LOGS are not set")
    spec = importlib.util.spec_from_file_location("ig3", os.path.join(HERE, "..", "tools", "diffusion_ig3_import.py"))
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    written = tool.convert(raw, logs, str(tmp_path))
    assert len(written) == len(_ig3_runs())
    for d in written:
        name = os.path.basename(d)
        committed = os.path.join(RUNS, "682da3a", "l40s", name)
        for f in ("run.json", "engine.log"):
            mine, theirs = os.path.join(d, f), os.path.join(committed, f)
            assert os.path.isfile(mine) == os.path.isfile(theirs), (name, f)
            if os.path.isfile(mine):
                assert open(mine).read() == open(theirs).read(), (name, f)


def test_the_cpu_memory_rule_covers_flux1s_cpu_runs():
    """D-18 Pnap runs: weights (the engine's diffusers q8_0 load) + the largest CPU buffer + the process overhead, which
    for a DiT grows by ~23 MiB a thread (idle anon over the weights: 209 MiB at 8 threads, 738 at 32), sits over each
    run's anonymous peak (reached at 1024^2) by at most 0.4 GiB."""
    comps = {"transformer": {"params": 1, "q8_0_bytes": int(12105.87 * 2**20)},
             "text_encoder": {"params": 1, "bytes": 1}, "text_encoder_2": {"params": 1, "q8_0_bytes": int(4985.24 * 2**20)},
             "vae": {"params": 1, "bytes": int(158.12 * 2**20)}}
    f = dr.facts_from_components("flux1", comps, profile="flux1-schnell")
    base = os.path.join(RUNS, "682da3a", "xeon6767p")
    seen = set()
    for config in sorted(os.listdir(base)):
        if not config.startswith("ig3-flux1-cpu-"):
            continue
        with open(os.path.join(base, config, "run.json")) as fh:
            r = json.load(fh)
        if "ram" not in r:
            continue
        rule = memory.cpu_ram_rule_mib(f, r["width"], r["height"], r["cfg"], threads=r["threads"])
        peak = r["ram"]["peak_anon_mib"]
        assert peak <= rule <= peak + 0.4 * 1024, (config, rule, peak)
        seen.add(r["threads"])
    assert seen == {8, 16, 32}


#: Bud spec 035 D-18 follow-up (2026-12-10): FLUX.1-schnell's anonymous peak while sd-server loads its diffusers repo
#: as q8_0 on the Pnap Xeon 6767P (sdcpp-cpu 0.2.0-sd035-2, cgroup v2 memory.stat anon every 0.5-1 s). The first
#: product deploy (pod limit 22,261 MiB at 32 threads) was killed at load: the bf16 -> q8_0 conversion holds a
#: scratch per loader thread that the serving rule did not count.
FLUX1_CPU_LOAD_PEAKS = {8: 18509, 16: 19644, 32: 21623}


def test_the_cpu_memory_rule_covers_flux1s_load_peak():
    """A CPU DiT replica's RAM is the larger of its serving peak and its load peak (weights + the process overhead +
    ~130 MiB per loader thread): it covers each measured load peak, and where the load dominates (32 threads at 512^2,
    the deploy that was killed) it overshoots by at most 0.4 GiB."""
    comps = {"transformer": {"params": 1, "q8_0_bytes": int(12105.87 * 2**20)},
             "text_encoder": {"params": 1, "bytes": 1}, "text_encoder_2": {"params": 1, "q8_0_bytes": int(4985.24 * 2**20)},
             "vae": {"params": 1, "bytes": int(158.12 * 2**20)}}
    f = dr.facts_from_components("flux1", comps, profile="flux1-schnell")
    for threads, peak in FLUX1_CPU_LOAD_PEAKS.items():
        rule = memory.cpu_ram_rule_mib(f, 512, 512, 1.0, threads=threads)
        assert peak <= rule, (threads, rule, peak)
        if threads == 32:
            assert rule <= peak + 0.4 * 1024, (threads, rule, peak)
        limit, _ = memory.cpu_memory_mib(f, 512, 512, 1.0, threads=threads)
        assert limit >= peak + 1024, (threads, limit, peak)    # kernel memory and reclaim room above the anon peak


def test_a_unet_cpu_rule_has_no_load_term():
    """The load scratch is measured for DiT conversions only; UNet CPU rules (IG1 calibration) are unchanged."""
    f = dr.facts_from_components("sd2", {"unet": {"params": 1, "bytes": int(1650 * 2**20)},
                                          "text_encoder": {"params": 1, "bytes": int(650 * 2**20)},
                                          "vae": {"params": 1, "bytes": int(160 * 2**20)}}, profile="sd-turbo") \
        if hasattr(dr, "facts_from_components") else None
    if f is None or f.dit:
        pytest.skip("no UNet facts from components")
    assert memory.cpu_ram_rule_mib(f, 512, 512, 1.0, threads=32) == memory.cpu_ram_rule_mib(f, 512, 512, 1.0)


def test_a_gpu_dit_replica_pins_its_loader_threads_and_counts_their_scratch(gated):
    """The q8_0 conversion runs on the host on a GPU too. sd-server defaults to the node's physical cores, which a pod's
    host limit cannot follow, so a GPU DiT plan pins its loader threads and adds each one's measured scratch."""
    for facts in (gated["flux1-schnell"], _facts("qwen-image")):
        p = _size(facts, L40S, images_per_minute=2, target_seconds_per_image=120)
        assert p.refused is None, (facts.profile, p.refused)
        assert p.threads == memory.GPU_DIT_LOAD_THREADS
        assert "-t" in p.engine_flags
        scratch = memory.CPU_DIT_LOAD_THREAD_MIB * memory.GPU_DIT_LOAD_THREADS
        assert p.host_memory_mib >= memory.HOST_RAM_DIT_LIMIT_MIB + scratch
        assert p.host_memory_request_mib >= memory.HOST_RAM_DIT_REQUEST_MIB + scratch


def test_a_gpu_unet_plan_sets_no_threads():
    """UNet plans load without conversion scratch (IG1 calibration): unchanged, no -t."""
    p = _size(dr.facts(os.path.join(FIX, "sd15")), L40S, width=512, height=512, images_per_minute=6,
              target_seconds_per_image=10)
    assert p.threads is None and "-t" not in p.engine_flags


# --------------------------------------------------------------------------------------------------------------------
# IG4.2 (spec 035 D-20): a DiT published as GGUF, with its pinned companions, held as stored
# --------------------------------------------------------------------------------------------------------------------

MIB = 2**20
#: budmodel's C2 entries for leejet/FLUX.2-klein-4B-GGUF q8_0 + unsloth Qwen3-4B q8_0 + the FLUX.2 VAE (2026-12-15)
KLEIN_GGUF = {
    "transformer": {"params": 3_875_000_000, "bytes": int(4101.4 * MIB), "dtype": "q8_0",
                    "flag": "diffusion_model", "file": "flux-2-klein-4b-Q8_0.gguf"},
    "text_encoder": {"params": 4022468096, "bytes": 4274448384, "dtype": "q8_0", "flag": "llm",
                     "file": "components/unsloth--Qwen3-4B-GGUF/Qwen3-4B-Q8_0.gguf"},
    "vae": {"params": 84046371, "bytes": 168092742, "dtype": "f32", "flag": "vae",
            "file": "components/Comfy-Org--flux2-klein-4B/split_files/vae/flux2-vae.safetensors"},
}


def test_gguf_components_are_held_as_stored_and_load_without_type():
    f = dr.facts_from_components("flux2", KLEIN_GGUF, name="leejet/FLUX.2-klein-4B-GGUF")
    assert (f.profile, f.precision, f.weight_type, f.layout) == ("flux2-klein-4b", "q8_0", None, "components")
    assert f.weight_bytes == sum(v["bytes"] for v in KLEIN_GGUF.values())
    assert f.converted_bytes == 0
    assert f.engine_components == {v["flag"]: v["file"] for v in KLEIN_GGUF.values()}
    # the engine's own figures for these files (IG3 L40S, weights_mib flux2/q8_0) within 1%
    w = calibration.load()["weights_mib"]["flux2/q8_0"]
    assert f.weights_mib == pytest.approx(w["dit"] + w["text_encoder"] + w["vae"], rel=0.01)


def test_a_q4_gguf_times_from_its_own_calibration():
    q4 = dict(KLEIN_GGUF, transformer=dict(KLEIN_GGUF["transformer"], dtype="q4_0", bytes=int(2346.4 * MIB),
                                           file="flux-2-klein-4b-Q4_0.gguf"))
    f = dr.facts_from_components("flux2", q4, name="leejet/FLUX.2-klein-4B-GGUF")
    assert f.precision == "q4_0" and f.weight_type is None
    p = _size(f, L40S, width=1024, height=1024, images_per_minute=6, target_seconds_per_image=120)
    assert p.refused is None, p.refused
    assert (p.calibration, p.basis) == ("L40S_48GB_GPU/flux2/q4_0", calibration.CALIBRATED)
    assert p.weight_type is None and p.components["diffusion_model"] == "flux-2-klein-4b-Q4_0.gguf"


def test_a_diffusers_dit_still_quantizes_at_load():
    z = _facts("z-image-turbo")
    assert z.weight_type == "q8_0"


def test_a_gguf_klein_plans_on_the_measured_xeon():
    """IG4.2: klein's GGUF CPU runs (Xeon 6767P) admit it on a CPU, timed by its own entry, RAM over the 14.2 GiB peak."""
    f = dr.facts_from_components("flux2", KLEIN_GGUF, name="leejet/FLUX.2-klein-4B-GGUF")
    p = _size(f, XEON, width=1024, height=1024, images_per_minute=0.2, target_seconds_per_image=300)
    assert p.refused is None, p.refused
    assert p.calibration.startswith("cpu-xeon-6767p/flux2/q8_0/t") and p.basis == calibration.CALIBRATED
    assert p.weight_type is None and p.t_image_alone_s <= 300
    # the measured 1024^2 peak (ig4-cpu-pnap.jsonl klein8-t32: 14,582 MiB anonymous), never under it
    assert 14582 <= p.host_memory_request_mib <= 14582 * 1.15
