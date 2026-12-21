"""Bud spec 035 FRD §5.5.1: sizing sd-server replicas (``llm_memory_calculator.diffusion_runtime``).

The numbers the FRD checks (§2.8, §5.5.1) must come out of the package: weights from the checkpoint headers against
the engine's log, peak VRAM within the context bound of every measured configuration, the evicted SD1.5 peak, the
budget levels' time factors, the two-processes-per-GPU gains, the queueing rule's examples and the refusals.
The fixtures under ``fixtures/diffusion_runtime`` are header-only copies of the published checkpoints (no weights).
"""

import dataclasses
import functools
import importlib.util
import json
import math
import os

import pytest

from llm_memory_calculator import diffusion_runtime as dr
from llm_memory_calculator.diffusion_runtime import calibration, families, memory, plan

HERE = os.path.dirname(__file__)
FIX = os.path.join(HERE, "fixtures", "diffusion_runtime")
RUNS = os.path.join(HERE, "..", "tools", "data", "diffusion_runtime_runs")
ENGINES = ["682da3a", "7e6cd42", "master-vulkan-2026-12-08", "master-vulkan-2026-12-02", "e637c7b"]

L40S = {"type": "cuda", "name": "NVIDIA L40S", "mem_per_GPU_in_GB": 46}
RTX3050 = {"type": "cuda", "name": "NVIDIA GeForce RTX 3050 Laptop GPU", "mem_per_GPU_in_GB": 4}
A100 = {"type": "cuda", "name": "NVIDIA A100-SXM4-40GB", "mem_per_GPU_in_GB": 40}
T4 = {"type": "cuda", "name": "NVIDIA Tesla T4", "mem_per_GPU_in_GB": 16}
XEON = {"type": "cpu", "name": "Intel(R) Xeon(R) 6767P", "cpu_amx": True, "cpu_avx512": True, "physical_cores": 64,
        "numa_nodes": 1}
MI300 = {"type": "rocm", "name": "AMD Instinct MI300X", "mem_per_GPU_in_GB": 192}


@functools.lru_cache(maxsize=1)
def _tool():
    spec = importlib.util.spec_from_file_location(
        "diffusion_calibration", os.path.join(HERE, "..", "tools", "diffusion_calibration.py"))
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


@functools.lru_cache(maxsize=None)
def _facts(name):
    if name == "sd15":
        return dr.facts(os.path.join(FIX, "sd15"))
    if name == "turbo":
        return dr.facts(os.path.join(FIX, "sd-turbo-gguf", "sd_turbo-f16-q8_0.gguf"))
    if name == "sdxl":
        return dr.facts(os.path.join(FIX, "sdxl", "sd_xl_base_1.0.safetensors"),
                        vae=os.path.join(FIX, "sdxl", "sdxl_vae.safetensors"))
    raise KeyError(name)


_PREFIX = {"sd1": "sd15", "sd2": "turbo", "sdxl": "sdxl"}


def _runs():
    """Every seeded run with its device directory and revision."""
    out = []
    for engine in sorted(os.listdir(RUNS)):
        if not os.path.isdir(os.path.join(RUNS, engine)):              # the folder's .gitignore
            continue
        for device in sorted(os.listdir(os.path.join(RUNS, engine))):
            ddir = os.path.join(RUNS, engine, device)
            for config in sorted(os.listdir(ddir)):
                path = os.path.join(ddir, config, "run.json")
                if os.path.isfile(path):
                    with open(path) as f:
                        out.append({**json.load(f), "engine": engine, "device_dir": device, "config": config})
    return out


def _size(facts, device, **workload):
    return dr.size(facts, device, workload)


# --------------------------------------------------------------------------------------------------------------------
# Families and facts (FRD §5.3, §5.5.1 "Model facts")
# --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("path,family", [
    ("sd15", "sd1"),
    ("sd-turbo", "sd2"),
    ("sdxl-diffusers", "sdxl"),
    ("sd-turbo-gguf/sd_turbo-f16-q8_0.gguf", "sd2"),
    ("sdxl/sd_xl_base_1.0.safetensors", "sdxl"),
    ("sdxl-turbo/sd_xl_turbo_1.0_fp16.safetensors", "sdxl"),
    ("sdxl-gguf/stable-diffusion-xl-base-1.0-Q4_0.gguf", "sdxl"),
    ("sd15-fp32/v1-5-pruned-emaonly.safetensors", "sd1"),
])
def test_detects_the_family_of_diffusers_and_single_files(path, family):
    assert dr.detect(os.path.join(FIX, path)) == family


def test_a_non_unet_checkpoint_is_not_a_family(tmp_path):
    with open(tmp_path / "model_index.json", "w") as f:
        json.dump({"_class_name": "FluxKontextPipeline"}, f)
    with pytest.raises(dr.FamilyError, match="FluxKontextPipeline"):
        dr.detect(str(tmp_path))
    with pytest.raises(dr.FamilyError, match="not sd2"):
        dr.facts(os.path.join(FIX, "sd15"), "sd2")


def test_weights_from_headers_match_the_engine_log():
    """FRD §5.5.1: SD1.5 2,035 MiB (files 2,034), SD-Turbo q8 1,930, SDXL 6,624 (UNet 4,900 + text encoders 1,564 +
    VAE 160). The headers count 0.1-0.3% under the engine's own figures (per-tensor overhead the engine adds)."""
    logged = calibration.load()["weights_mib"]
    for name, key in (("sd15", "sd1/f16"), ("turbo", "sd2/q8_0"), ("sdxl", "sdxl/f16")):
        facts = _facts(name)
        engine = logged[key]
        assert facts.weights_mib == pytest.approx(sum(engine.values()), rel=0.005), name
        assert facts.stage_weights_mib("denoise") == pytest.approx(engine["unet"], rel=0.005)
        assert facts.stage_weights_mib("encode") == pytest.approx(engine["text_encoder"], rel=0.005)
        assert facts.stage_weights_mib("decode") == pytest.approx(engine["vae"], rel=0.005)
    assert round(sum(logged["sd1/f16"].values())) == 2035
    assert abs(sum(logged["sd2/q8_0"].values()) - 1930) < 1
    assert round(sum(logged["sdxl/f16"].values())) == 6624
    assert abs(_facts("sd15").weights_mib - 2035) < 2
    assert abs(_facts("turbo").weights_mib - 1930) < 1
    # SDXL's fp32 VAE file (319 MiB on disk) is held at 16 bits, as the engine logged
    assert _facts("sdxl").component_mib()["vae"] == pytest.approx(159.7, abs=0.2)


def test_precision_profile_and_cpu_eligibility():
    sd15, turbo, sdxl = _facts("sd15"), _facts("turbo"), _facts("sdxl")
    assert (sd15.precision, turbo.precision, sdxl.precision) == ("f16", "q8_0", "f16")
    assert (sd15.profile, sd15.cpu_ok, sd15.default_steps, sd15.default_cfg) == ("", False, 20, 7.0)
    assert (turbo.profile, turbo.cpu_ok, turbo.default_steps, turbo.default_cfg) == ("sd-turbo", True, 1, 1.0)
    assert turbo.base_size == 512 and sdxl.base_size == 1024
    named = dr.facts(os.path.join(FIX, "sdxl", "sd_xl_base_1.0.safetensors"), name="stabilityai/sdxl-turbo")
    assert named.profile == "sdxl-turbo" and named.cpu_ok
    assert dr.facts(os.path.join(FIX, "sd15"), profile="lcm").default_steps == 4
    with pytest.raises(dr.FamilyError):
        dr.facts(os.path.join(FIX, "sd15"), profile="sd-turbo")
    assert set(dr.FAMILIES) == {"sd1", "sd2", "sdxl", "flux1", "flux2", "zimage", "qwenimage", "sd3",
                                "pixart", "longcat", "ernie", "chroma", "boogu", "hidream",
                                # IG4.3 round 2
                                "flux1dev", "ovis", "qwenimage21", "krea2", "sd35", "flux3", "moss", "fibo2", "lens",
                                "radiance", "l2p", "minit2i", "ph3", "minimaxh3", "anima", "mage", "ideogram4", "llada",
                                "ming", "iris", "nucleus"}
    assert not any(f.cpu_ok for f in dr.FAMILIES.values())


def test_checkpoints_never_run_are_read_as_the_engine_would_hold_them():
    """Headers of public checkpoints no run has used (header-only fixtures)."""
    # Stability's own file name spells sd_xl: still SDXL-Turbo's one step at 512^2, CPU-eligible
    xl_turbo = dr.facts(os.path.join(FIX, "sdxl-turbo", "sd_xl_turbo_1.0_fp16.safetensors"))
    assert (xl_turbo.profile, xl_turbo.default_steps, xl_turbo.base_size) == ("sdxl-turbo", 1, 512)
    assert xl_turbo.cpu_ok
    assert xl_turbo.weights_mib == pytest.approx(_facts("sdxl").weights_mib, abs=1)
    # sd.cpp's converter names SDXL's text encoders cond_stage_model.* in GGUF
    q4 = dr.facts(os.path.join(FIX, "sdxl-gguf", "stable-diffusion-xl-base-1.0-Q4_0.gguf"))
    mib = {c.name: c.bytes / 2 ** 20 for c in q4.components}
    assert q4.precision == "q4_0" and mib["text_encoder"] == pytest.approx(235, abs=1)
    assert mib["text_encoder_2"] == pytest.approx(1325, abs=1)
    # an fp32 checkpoint: its UNet and text encoder have not been run in fp32, so they count at 4 bytes; its VAE at
    # 16 bits, as the fp32 SDXL VAE measured
    fp32 = dr.facts(os.path.join(FIX, "sd15-fp32", "v1-5-pruned-emaonly.safetensors"))
    mib = {c.name: c.bytes / 2 ** 20 for c in fp32.components}
    assert fp32.precision == "f32"
    assert mib["unet"] == pytest.approx(2 * _facts("sd15").stage_weights_mib("denoise"), rel=0.001)
    assert mib["vae"] == pytest.approx(159.6, abs=0.5)


def test_another_precision_on_a_calibrated_device_is_an_estimate():
    fp32 = dr.facts(os.path.join(FIX, "sd15-fp32", "v1-5-pruned-emaonly.safetensors"))
    p = _size(fp32, L40S, width=512, height=512, images_per_minute=6, target_seconds_per_image=60)
    assert p.basis == "estimated" and p.calibration == "L40S_48GB_GPU/sd1/f16"
    assert p.t_image_alone_s == pytest.approx(1.09 / 0.8, rel=0.02)
    assert any("measured at f16, this checkpoint is f32" in w for w in p.warnings)


def test_an_unmeasured_gpu_is_carried_from_the_nearest_measured_one():
    """An H100 carried from the L40S (nearest in peak rate) is faster than the L40S; the slowest carry (from the RTX
    3050) put it behind."""
    h100 = {"type": "cuda", "name": "NVIDIA H100 80GB HBM3", "mem_per_GPU_in_GB": 80}
    p = _size(_facts("sd15"), h100, width=512, height=512, images_per_minute=6, target_seconds_per_image=60)
    assert p.calibration == "L40S_48GB_GPU/sd1/f16" and p.t_image_alone_s < 1.09


def test_facts_from_components_as_budmodel_reads_them():
    facts = dr.facts_from_components("sd1", {
        "unet": {"params": 859_520_964, "dtype": "f16"},
        "text_encoder": {"params": 123_060_480},
        "vae": {"params": 83_653_863},
    }, name="stable-diffusion-v1-5/stable-diffusion-v1-5")
    assert facts.weights_mib == pytest.approx(_facts("sd15").weights_mib, rel=1e-6)
    with pytest.raises(dr.FamilyError, match="text_encoder"):
        dr.facts_from_components("sd1", {"unet": {"params": 1}, "vae": {"params": 1}})


def test_engine_version_detection_list_matches_when_the_engine_source_is_present():
    """FRD §5.3: the single-file signatures follow sd.cpp's own version detection. Runs against a checkout named by
    SDCPP_SOURCE (the fork's root); skipped otherwise."""
    root = os.environ.get("SDCPP_SOURCE")
    if not root:
        pytest.skip("SDCPP_SOURCE is not set")
    sources = []
    for dirpath, _, names in os.walk(os.path.join(root, "src")):
        sources += [os.path.join(dirpath, n) for n in names if n.endswith((".cpp", ".h", ".hpp"))]
    text = "".join(open(p, errors="replace").read() for p in sources)
    for signature in families.SDXL_SIGNATURES + (families.CONTEXT_SIGNATURE, "model.diffusion_model.input_blocks.",
                                                 "first_stage_model.", "cond_stage_model."):
        assert signature.rstrip(".") in text, signature


# --------------------------------------------------------------------------------------------------------------------
# Memory (FRD §2.8, §5.5.1 "Memory", D-14)
# --------------------------------------------------------------------------------------------------------------------

def test_buffer_coefficients_are_the_frds():
    cuda = calibration.buffers("cuda")
    assert cuda["vae_mib_per_512sq"]["sd-4ch"] == pytest.approx(704.0)
    assert cuda["vae_tiled_mib"]["sd-4ch"] == pytest.approx(176.0)
    assert cuda["unet_mib_per_512sq"]["sd1/cfg"] == pytest.approx(188.6, abs=0.05)
    assert cuda["unet_mib_per_512sq"]["sd2/nocfg"] == pytest.approx(87.9, abs=0.05)
    assert cuda["unet_mib_per_512sq"]["sdxl/cfg"] == pytest.approx(123.2, abs=0.05)
    # linear in pixels: 4.00x from 512^2 to 1024^2, 2.25x at 768^2
    assert memory.vae_buffer_mib("sd-4ch", 1024, 1024) == pytest.approx(2816.0)
    assert memory.unet_buffer_mib("sdxl", 7, 1024, 1024)[0] == pytest.approx(492.7, abs=1.0)
    assert memory.vae_buffer_mib("sd-4ch", 1024, 1024, tiled=True) == pytest.approx(176.0)
    assert memory.vae_buffer_mib("sd-4ch", 256, 256, tiled=True) == pytest.approx(176.0)   # never above untiled
    assert memory.unet_buffer_mib("sd1", 1, 512, 512) == (pytest.approx(188.58 / 2), "derived")


def test_device_context_is_the_calibrated_maximum():
    """FRD §5.5.1: 360-373 MiB on the L40S over 9 unbudgeted configurations, 162-228 on the RTX 3050; the plan uses
    375 and 230."""
    devices = calibration.load()["devices"]
    assert devices["L40S_48GB_GPU"]["ctx_mib"] == 375.0 and devices["L40S_48GB_GPU"]["ctx_runs"] == 9
    lo, hi = devices["L40S_48GB_GPU"]["ctx_observed_mib"]
    assert lo == pytest.approx(359.9, abs=0.2) and hi == pytest.approx(373.0, abs=0.2)
    assert devices["RTX3050_LAPTOP_GPU"]["ctx_mib"] == 230.0
    lo, hi = devices["RTX3050_LAPTOP_GPU"]["ctx_observed_mib"]
    assert 160 <= lo and hi <= 230


def test_frd_peaks_reproduce():
    """SD1.5 1024^2 on the L40S: 5,224 MiB measured, within the context bound; evicted 3,349 (VAE 160 + 2,816 + 373);
    SDXL 1024^2 9,800; tiled 3,161 and 7,476."""
    sd15, sdxl = _facts("sd15"), _facts("sdxl")
    ctx = 375.0
    full = memory.peak_vram_mib(sd15, 1024, 1024, 7, ctx)
    assert 5224 <= full <= 5224 + 70
    assert round(memory.evicted_peak_mib(sd15, 1024, 1024, 7, 373.0)) == 3349
    assert 3349 <= memory.evicted_peak_mib(sd15, 1024, 1024, 7, ctx) <= 3349 + 70
    assert 9800 <= memory.peak_vram_mib(sdxl, 1024, 1024, 7, ctx) <= 9800 + 70
    assert 3161 <= memory.peak_vram_mib(sd15, 1024, 1024, 7, ctx, tiled=True) <= 3161 + 70
    assert 7476 <= memory.peak_vram_mib(sdxl, 1024, 1024, 7, ctx, tiled=True) <= 7476 + 70


def test_every_unbudgeted_run_that_fit_is_within_the_context_bound():
    """The plan never under-predicts and over-predicts by at most ~70 MiB (FRD §5.5.1), on every run that held its
    weights without a budget: 9 on the L40S, 3 on the RTX 3050."""
    ctx = {"l40s": 375.0, "rtx3050": 230.0}
    checked = 0
    for r in _runs():
        if r["engine"] != "682da3a" or r.get("gpu_mib_peak") is None or r.get("loads"):
            continue
        if r["family"] not in _PREFIX:                          # IG3 DiT runs: tests/test_diffusion_runtime_dit.py
            continue
        if "--max-vram" in r["flags"] or (r.get("slice_mib") or 1e9) < 8192:
            continue
        facts = _facts(_PREFIX[r["family"]])
        if r["gpu_mib_held"] < facts.weights_mib - 1:           # the engine evicted to fit the card
            continue
        tiled = "--vae-tiling" in r["flags"]
        predicted = memory.peak_vram_mib(facts, r["width"], r["height"], r["cfg"], ctx[r["device_dir"]], tiled=tiled)
        assert r["gpu_mib_peak"] <= predicted <= r["gpu_mib_peak"] + 70, r["config"]
        checked += 1
    assert checked == 12


def test_streamed_runs_stay_within_the_stream_level():
    """SDXL 1024^2 on the 4 GiB RTX 3050 streams its weights: 3,662 MiB measured, with or without --max-vram 3."""
    sdxl = _facts("sdxl")
    peak = memory.stream_peak_mib(sdxl, 1024, 1024, 7, 230.0)
    assert 3662 <= peak <= 3662 + 70
    levels = {lv.name: lv for lv in memory.levels(sdxl, 1024, 1024, 7, ctx_mib=230.0,
                                                  device_class="RTX3050_LAPTOP_GPU")}
    stream = levels["stream"]
    assert stream.max_vram_mib == pytest.approx(stream.peak_mib - 230.0)      # its own budget, not slice - ctx
    assert stream.max_vram_mib < sdxl.stage_weights_mib("denoise")            # below the UNet: it streams


def test_levels_slice_and_max_vram():
    sd15 = _facts("sd15")
    lv = {x.name: x for x in memory.levels(sd15, 1024, 1024, 7, ctx_mib=375.0, device_class="L40S_48GB_GPU")}
    # stream needs more than tiled+evict, so it is not offered; tiled needs less than evict at 1024^2
    assert list(lv) == ["full", "evict", "tiled", "tiled+evict", "stream+tiled"]
    full, evict = lv["full"], lv["evict"]
    assert full.slice_mib == math.ceil(full.peak_mib * 1.1)
    assert full.max_vram_gib == math.floor((full.slice_mib - 375.0) / 1024 * 100) / 100
    # --max-vram at the evict level stays below what the full level needs, so the engine evicts
    assert evict.max_vram_mib < sd15.weights_mib + 2816.0
    assert full.time_factor == 1.0 and evict.time_factor == pytest.approx(1.034, abs=0.002)
    assert full.flags == ["--max-vram", f"{full.max_vram_gib:g}"]
    assert lv["tiled+evict"].vae_tiling and "--vae-tiling" in lv["tiled+evict"].flags


def test_gpu_host_memory_and_vram_under_load():
    """L40S memory under load: VRAM per pod is the single-request figure at 1-8 clients and 4 images per call, and
    the pod's own host memory stays inside the weights-on-GPU limit (1.5 GiB request, 2.5 GiB limit, 3 GiB for SDXL or
    edits); the evicting and streaming levels keep weights + 2.5 GiB, provisional."""
    seen = 0
    for r in _runs():
        load = r.get("under_load")
        if not load:
            continue
        facts = _facts(_PREFIX[r["family"]])
        request, limit, basis = memory.host_memory_mib(facts, "full")
        assert basis == "calibrated" and request == 1536.0
        assert load["host_peak_anon_mib"] <= limit, r["config"]
        assert load["host_idle_anon_mib"] <= request, r["config"]
        if r["processes"] == 1:
            peak = memory.peak_vram_mib(facts, r["width"], r["height"], r["cfg"], 375.0)
            assert 0.98 * peak <= load["gpu_mib"] <= peak + 1, (r["config"], peak, load["gpu_mib"])  # flat, as single
        if "edits" in load:
            _, edit_limit, _ = memory.host_memory_mib(facts, "full", edits=True)
            assert load["edits"]["host_peak_anon_mib"] <= edit_limit
            lv = {x.name: x for x in memory.levels(facts, r["width"], r["height"], r["cfg"], ctx_mib=375.0,
                                                   device_class="L40S_48GB_GPU", edits=True)}
            assert lv["full"].peak_mib >= load["edits"]["gpu_mib"]
        seen += 1
    assert seen >= 6
    sd15 = _facts("sd15")
    assert memory.host_memory_mib(sd15, "full")[1:] == (2560.0, "calibrated")
    assert memory.host_memory_mib(_facts("sdxl"), "tiled")[1] == 3072.0
    assert memory.host_memory_mib(sd15, "stream") == (sd15.weights_mib + 1536.0, sd15.weights_mib + 2560.0,
                                                      "provisional")


def test_a_second_sd15_replica_at_1024_is_under_the_d13_bar():
    """Two SD1.5 1024^2 replicas on one L40S gained +10% images/min: one per GPU at 1024^2; 512^2 still shares."""
    big = _size(_facts("sd15"), L40S, width=1024, height=1024, steps=4, images_per_minute=200,
                target_seconds_per_image=10)
    assert big.refused is None and big.replicas_per_gpu == 1
    small = _size(_facts("sd15"), L40S, width=512, height=512, images_per_minute=200, target_seconds_per_image=10)
    assert small.replicas_per_gpu == 2


def test_a_slice_below_the_full_peak_gets_a_level_that_fits():
    """A 3,000 MiB slice under SD1.5 1024^2's 5,224 MiB peak made the engine OOM the VAE and retry tiled on every
    image (x2.4): the plan picks the level itself, so its slice always fits."""
    small = {"type": "cuda", "name": "NVIDIA L40S", "mem_per_GPU_in_GB": 3000 / 1024}
    p = _size(_facts("sd15"), small, width=1024, height=1024, images_per_minute=1, target_seconds_per_image=60)
    assert p.refused is None and p.level != "full" and p.slice_mib <= 3000


def test_cpu_memory_rule_covers_the_cpu_runs():
    """weights + max(CPU UNet, CPU VAE buffer) + 0.4 GiB sits over every measured anonymous peak (concurrent
    clients and two-image calls included) by at most 0.4 GiB; the pod limit adds 10%."""
    seen = set()
    for r in _runs():
        if "ram" not in r or r["family"] not in _PREFIX:      # DiT CPU runs: test_diffusion_runtime_dit
            continue
        facts = _facts(_PREFIX[r["family"]])
        rule = memory.cpu_ram_rule_mib(facts, r["width"], r["height"], r["cfg"])
        peak = r["ram"]["peak_anon_mib"]
        assert peak <= rule <= peak + 0.4 * 1024, (r["config"], rule, peak)
        limit, basis = memory.cpu_memory_mib(facts, r["width"], r["height"], r["cfg"])
        assert basis == "calibrated" and limit == math.ceil(rule * 1.1)
        seen.add((r["family"], r["width"]))
    assert {("sd1", 512), ("sd1", 1024), ("sd2", 512), ("sd2", 1024), ("sdxl", 1024)} <= seen


def test_cpu_buffers_are_the_cpu_backends():
    """The engine -v log's CPU compute buffers, not the CUDA ones (FRD spike memshare-cpu)."""
    assert memory.vae_buffer_mib("sd-4ch", 512, 512, kind="cpu") == pytest.approx(1664.06, abs=0.01)
    assert memory.vae_buffer_mib("sd-4ch", 1024, 1024, kind="cpu") == pytest.approx(6656.25, abs=0.1)
    assert memory.unet_buffer_mib("sd1", 7, 1024, 1024, kind="cpu") == (pytest.approx(983.20, rel=0.002), "measured")
    assert memory.unet_buffer_mib("sd2", 1, 1024, 1024, kind="cpu") == (pytest.approx(491.68, rel=0.002), "measured")
    assert memory.unet_buffer_mib("sdxl", 7, 1024, 1024, kind="cpu") == (pytest.approx(983.97, rel=0.002), "measured")


def test_memory_does_not_depend_on_concurrency():
    sd15 = _facts("sd15")
    low = _size(sd15, L40S, width=1024, height=1024, images_per_minute=1, target_seconds_per_image=20)
    high = _size(sd15, L40S, width=1024, height=1024, images_per_minute=600, target_seconds_per_image=20)
    assert (low.peak_vram_mib, low.slice_mib, low.max_vram_gib) == (high.peak_vram_mib, high.slice_mib,
                                                                    high.max_vram_gib)
    assert high.replicas > low.replicas


# --------------------------------------------------------------------------------------------------------------------
# Calibration (the tool and its data)
# --------------------------------------------------------------------------------------------------------------------

def test_tool_reproduces_calibration_json():
    built = json.loads(json.dumps(_tool().build(RUNS, ENGINES)))
    assert built == calibration.load()


def test_engine_log_parsing():
    tool = _tool()
    log = tool.parse_log([
        "[V]   load_unet: 1640.25 MiB params, compute CUDA0, params CUDA0 --- run_plan.cpp:85",
        "[V]   CUDA0: available weight/compute budget 3072.00 MiB --- run_plan.cpp:79",
        "[V] unet compute buffer size: 752.95 MB(VRAM) on CUDA0 (peak across 1 segment) --- execution_engine.cpp:814",
        "[V] vae compute buffer size: 2816.00 MB(VRAM) on CUDA0 (peak across 1 segment) --- execution_engine.cpp:814",
        "[V] vae compute buffer size: 0.25 MB(RAM) on CPU (peak across 1 segment) --- execution_engine.cpp:814",
        "[V] model manager moved 1001.98 MiB of weights from CUDA0 to RAM --- model_manager_reclaim.cpp:291",
        "[W] VAE decode ran out of memory; retrying with spatial tiling --- backend_fit.cpp:244",
    ])
    assert log["weights"] == {"unet": 1640.25}
    assert log["buffers"]["VRAM"] == {"unet": 752.95, "vae": 2816.0}
    assert log["buffers"]["RAM"] == {"vae": 0.25}
    assert log["budget_mib"] == 3072.0 and log["moved_mib"] == pytest.approx(1001.98)
    assert log["oom_retry"] and not log["segmented"]


def test_level_time_factors_are_the_frds():
    """L40S 1024^2: evicting +2-3%, tiling +14-19%, streaming x2.2 (FRD §5.5.1 levels table)."""
    f = calibration.level_factor
    assert f("L40S_48GB_GPU", "sd1", "evict") == pytest.approx(1.03, abs=0.005)
    assert f("L40S_48GB_GPU", "sdxl", "evict") == pytest.approx(1.02, abs=0.005)
    assert f("L40S_48GB_GPU", "sd1", "tiled") == pytest.approx(1.19, abs=0.005)
    assert f("L40S_48GB_GPU", "sdxl", "tiled") == pytest.approx(1.14, abs=0.01)
    assert f("L40S_48GB_GPU", "sdxl", "stream") == pytest.approx(2.2, abs=0.01)
    # a device with no pair of its own takes the largest measured; combined levels multiply
    assert f("RTX3050_LAPTOP_GPU", "sd1", "tiled") == pytest.approx(f("L40S_48GB_GPU", "sd1", "tiled"))
    assert f("L40S_48GB_GPU", "sd1", "tiled+evict") == pytest.approx(1.187 * 1.034, abs=0.002)


def test_two_processes_per_gpu_are_calibrated_from_the_sweep():
    """D-13: L40S SD1.5 512^2 1.09 s alone, 1.55 s shared, 55 -> 77 images/min (1.41x); SD-Turbo 1.63-1.69x;
    four processes no better than two."""
    entries = calibration.load()["entries"]
    sd15 = entries["L40S_48GB_GPU/sd1/f16"]["two_per_gpu"]["512x512"]
    assert (sd15["t_alone_s"], sd15["t_shared_s"]) == (1.09, 1.55)
    assert sd15["gain"] == pytest.approx(1.41, abs=0.01)
    assert sd15["more_processes"]["4"] <= sd15["gain"]
    turbo = entries["L40S_48GB_GPU/sd2/q8_0"]["two_per_gpu"]["512x512"]
    assert 1.6 <= turbo["gain"] <= 1.7 and turbo["more_processes"]["4"] <= turbo["gain"]
    assert "two_per_gpu" not in entries["RTX3050_LAPTOP_GPU/sd1/f16"]


def test_closed_loop_latency_is_queue_depth_times_t_image():
    """One process: p50 = C x t_image within 5% at every concurrency swept (FRD §2.7)."""
    checked = 0
    for entry in calibration.load()["entries"].values():
        for loop in (entry.get("closed_loop") or {}).values():
            t1 = next(ld["p50_s"] for ld in loop["loads"] if ld["clients"] == 1)
            for ld in loop["loads"]:
                assert ld["p50_s"] == pytest.approx(ld["clients"] * t1, rel=0.05)
                checked += 1
    assert checked >= 10


def test_time_model_reproduces_the_measured_points():
    """The fitted model stays within 12% of every full-level point it was fit on; the plan uses a point as measured
    where the workload matches it."""
    for key, e in calibration.load()["entries"].items():
        m = calibration._model(key, e, calibration.CALIBRATED)
        for p in e["points"]:
            if p["level"] != "full":
                continue
            assert m.model_s(p["width"], p["height"], p["steps"], p["cfg"]) == pytest.approx(p["t_full_s"], rel=0.12), \
                (key, p["config"])
            # IG3 measured some shapes twice at full level (unsliced and at a full-speed slice): either is measured
            same = {q["t_full_s"] for q in e["points"] if q["level"] == "full" and (q["width"], q["height"],
                    q["steps"], q["cfg"]) == (p["width"], p["height"], p["steps"], p["cfg"])}
            t, source = m.t_full(p["width"], p["height"], p["steps"], p["cfg"])
            assert source == "measured" and t in same


# --------------------------------------------------------------------------------------------------------------------
# Plans (FRD §5.5.1 "Replicas", "Queue bound", D-12, D-13, D-14)
# --------------------------------------------------------------------------------------------------------------------

def test_rho_max_examples():
    assert plan.rho_max(1.5) == pytest.approx(0.5)
    assert plan.rho_max(2.0) == pytest.approx(2 / 3)
    assert plan.rho_max(3.0) == pytest.approx(0.8)
    assert plan.rho_max(10.0) == 0.85
    assert plan.rho_max(1.0) == 0.0


def test_queue_bound_examples():
    assert plan.max_queued_requests(3.0, 1.09) == 4          # floor((6 - 1.09) / 1.09)
    assert plan.max_queued_requests(10.0, 3.86) == 4
    assert plan.max_queued_requests(1.0, 0.9) == 1           # never below one


def test_md1_wait_distribution():
    t, rho = 2.0, 0.7
    assert plan.wait_cdf(0.0, rho) == pytest.approx(1 - rho)
    # the mean of the distribution is the Pollaczek-Khinchine mean
    du = 0.01
    mean = sum((1 - plan.wait_cdf(i * du, rho)) * du for i in range(4000)) * t
    assert mean == pytest.approx(plan.mean_wait(t, rho), rel=0.01)
    p95 = plan.wait_quantile(t, rho)
    assert plan.wait_cdf(p95 / t, rho) == pytest.approx(0.95, abs=1e-6)
    assert p95 > plan.mean_wait(t, rho)
    assert plan.wait_quantile(t, 0.04) == 0.0                # 96% never wait


def test_replica_example_l40s_sd15():
    """L40S SD1.5 512^2, 120 images/min peak, 3 s target: t 1.09 s, k 2.75, rho_max 0.78, 3 replicas (sized without
    edits, as the measured 3,112 MiB was)."""
    p = _size(_facts("sd15"), L40S, width=512, height=512, images_per_minute=120, target_seconds_per_image=3,
              edits=False)
    assert p.refused is None and p.basis == "calibrated"
    assert (p.t_image_s, p.t_image_source, p.level) == (1.09, "measured", "full")
    assert p.rho_max == pytest.approx(2 * (3 / 1.09 - 1) / (2 * 3 / 1.09 - 1), abs=1e-4)
    assert p.replicas == 3 and p.gpus == 3
    assert p.rho == pytest.approx(2 * 1.09 / 3, abs=1e-4)
    assert p.latency_mean_s <= 3.0 and p.p95_queue_s > p.mean_queue_s
    assert p.max_queued_requests == 4
    assert p.peak_vram_mib == pytest.approx(3112, abs=5) and p.slice_mib == math.ceil(p.peak_vram_mib * 1.1)
    assert p.to_dict()["engine_flags"][:2] == ["--max-vram", f"{p.max_vram_gib:g}"]


def test_slow_device_is_refused_with_the_measured_time():
    """'one 1024x1024 image at 20 steps takes 33.2 s on this device, over the 10 s target' (FRD §5.5.1)."""
    p = _size(_facts("sd15"), RTX3050, width=1024, height=1024, images_per_minute=1, target_seconds_per_image=10)
    assert p.replicas == 0
    assert "one 1024x1024 image at 20 steps takes 33.2 s on this device" in p.refused
    assert "10 s target" in p.refused


def test_budget_levels_on_a_small_gpu():
    """The 4 GiB RTX 3050: SD1.5 1024^2 evicts (3,536 MiB budget-bound in the spike); SDXL 1024^2 streams at
    52.7 s an image (as measured: without edits)."""
    sd = _size(_facts("sd15"), RTX3050, width=1024, height=1024, images_per_minute=1, target_seconds_per_image=60)
    assert sd.refused is None and sd.level == "evict" and not sd.vae_tiling
    assert sd.t_image_s == pytest.approx(33.16) and sd.slice_mib <= 4096
    assert sd.host_memory_mib == pytest.approx(_facts("sd15").weights_mib + 2560, abs=0.2)
    assert sd.host_memory_basis == "provisional" and any("provisional" in w for w in sd.warnings)
    xl = _size(_facts("sdxl"), RTX3050, width=1024, height=1024, images_per_minute=1, target_seconds_per_image=120,
               edits=False)
    assert xl.refused is None and xl.level == "stream"
    assert xl.t_image_s == pytest.approx(52.65, abs=0.01)
    xl_fast = _size(_facts("sdxl"), RTX3050, width=1024, height=1024, images_per_minute=1,
                    target_seconds_per_image=30, edits=False)
    assert "takes 52.7 s" in xl_fast.refused                  # streaming only when the slower time meets the target


def test_two_replicas_per_gpu_only_where_measured_and_worth_it():
    turbo = _facts("turbo")
    busy = _size(turbo, L40S, images_per_minute=1000, target_seconds_per_image=1)
    assert busy.replicas_per_gpu == 2 and busy.t_image_s == pytest.approx(0.22)
    assert busy.gpus < busy.replicas
    # one per GPU: the shared time misses k >= 1.5 (0.22 s against 0.3 s)
    tight = _size(turbo, L40S, images_per_minute=1000, target_seconds_per_image=0.3)
    assert tight.replicas_per_gpu == 1 and tight.t_image_s == pytest.approx(0.19)
    # one per GPU: nothing measured two to a GPU at 1024^2, nor on the RTX 3050
    big = _size(_facts("sd15"), L40S, width=1024, height=1024, images_per_minute=600, target_seconds_per_image=20)
    assert big.replicas_per_gpu == 1
    small = _size(turbo, RTX3050, images_per_minute=600, target_seconds_per_image=5)
    assert small.replicas_per_gpu == 1
    # a single replica runs alone: a second process would only slow it
    light = _size(turbo, L40S, images_per_minute=10, target_seconds_per_image=1)
    assert light.replicas == 1 and light.replicas_per_gpu == 1


def test_cpu_threads_and_d12():
    """The measured VAE times (``taesd=False``); TAESD's are below (C13.7)."""
    turbo = _facts("turbo")
    relaxed = _size(turbo, XEON, images_per_minute=6, target_seconds_per_image=45, taesd=False)
    assert relaxed.refused is None and relaxed.threads == 4 and relaxed.t_image_s == pytest.approx(27.24)
    assert relaxed.replicas_per_node == 16 and relaxed.gpus == 0 and relaxed.max_vram_gib is None
    assert relaxed.host_memory_basis == "calibrated"
    assert relaxed.host_memory_mib == math.ceil((1929.5 + 1664.06 + 409.6) * 1.1)
    tighter = _size(turbo, XEON, images_per_minute=6, target_seconds_per_image=20, taesd=False)
    assert tighter.threads == 16 and tighter.t_image_s == pytest.approx(12.78)
    assert "-t" in tighter.engine_flags
    too_tight = _size(turbo, XEON, images_per_minute=6, target_seconds_per_image=10, taesd=False)
    assert too_tight.threads == 16 and "takes 12.8 s on this CPU" in too_tight.refused
    sd15 = _size(_facts("sd15"), XEON, width=512, height=512, images_per_minute=1, target_seconds_per_image=200)
    assert "not a few-step model" in sd15.refused and "88 s" in sd15.refused     # D-12, with the measured time


def test_lookup_marks_carried_and_estimated_devices():
    sd15 = _facts("sd15")
    a100 = _size(sd15, A100, width=512, height=512, images_per_minute=60, target_seconds_per_image=5)
    assert a100.basis == "same-architecture" and a100.calibration == "RTX3050_LAPTOP_GPU/sd1/f16"
    assert 1.09 < a100.t_image_s < 6.78                       # carried by peak rate, never past the L40S's time
    assert a100.replicas_per_gpu == 1 and a100.ctx_mib == 375.0
    t4 = _size(sd15, T4, width=512, height=512, images_per_minute=60, target_seconds_per_image=30)
    assert t4.basis == "estimated" and t4.refused is None
    t4_hw = plan.resolve_hardware(T4)
    model, _ = calibration.lookup(T4, t4_hw, "sd1", "f16")
    ref = calibration.load()["entries"][model.key]
    assert model.scale == pytest.approx(calibration.carry(ref["flops"], t4_hw["Flops"]) / 0.8)
    raw, _ = calibration.lookup(RTX3050, plan.resolve_hardware(RTX3050), "sd1", "f16")
    assert raw.basis == "calibrated" and raw.scale == 1.0


def test_refusals():
    sd15 = _facts("sd15")
    assert "multiples of 64" in _size(sd15, L40S, width=500, height=512, images_per_minute=1,
                                      target_seconds_per_image=5).refused
    assert "target_seconds_per_image" in _size(sd15, L40S, images_per_minute=1).refused
    tiny = {"type": "cuda", "name": "NVIDIA GeForce RTX 3050 Laptop GPU", "mem_per_GPU_in_GB": 1}
    assert "slice" in _size(_facts("sdxl"), tiny, width=1024, height=1024, images_per_minute=1,
                            target_seconds_per_image=500).refused


def _catalog_device(hw):
    """budsim's device dict for a hardware-table entry."""
    kind = str(hw.get("type") or "").lower()
    vendor = str(hw.get("manufacturer") or "").lower()
    device = {"name": hw["name"], "hardware": hw, "mem_per_GPU_in_GB": hw.get("Memory_size")}
    if kind == "cpu":
        device.update(type="cpu", physical_cores=32, numa_nodes=1)
    elif vendor == "nvidia":
        device["type"] = "cuda"
    elif vendor == "amd":
        device["type"] = "rocm"
    else:
        device["type"] = kind or "accelerator"
    return device


def test_every_device_in_the_hardware_table_is_sized():
    """Not only the measured L40S, RTX 3050 and Xeon: every GPU, CPU and accelerator the hardware table holds gets a
    plan; only CUDA GPUs and CPUs are deployable (Bud's IG1 images), and only devices ggml has a backend for name
    one."""
    from llm_memory_calculator.hardware.manager import get_all_hardware

    turbo = _facts("turbo")
    seen = set()
    for hw in get_all_hardware():
        device = _catalog_device(hw)
        p = _size(turbo, device, images_per_minute=6, target_seconds_per_image=600)
        assert p.refused is None, (hw["name"], p.refused)
        assert p.t_image_s > 0 and p.replicas >= 1, hw["name"]
        assert p.deployable == (p.device_type in ("cuda", "cpu")), hw["name"]
        if p.device_type == "accelerator":
            assert p.basis == "estimated" and p.warnings, hw["name"]
        seen.add((p.device_type, p.engine_backend))
    assert {("cuda", "cuda"), ("cpu", "cpu"), ("accelerator", "rocm"), ("accelerator", "sycl"),
            ("accelerator", None)} <= seen


def test_other_vendors_and_unknown_devices_are_estimated():
    sd15 = _facts("sd15")
    mi300 = _size(sd15, MI300, images_per_minute=1, target_seconds_per_image=5)
    assert mi300.refused is None and not mi300.deployable and mi300.engine_backend == "rocm"
    assert mi300.basis == "estimated" and mi300.calibration.startswith("L40S_48GB_GPU")
    assert any("rocm backend" in w for w in mi300.warnings)
    # a GPU the hardware table does not know: the slowest measured GPU's times, uncredited, x 1/0.8
    unknown = {"type": "cuda", "name": "NVIDIA Imaginary 9000", "mem_per_GPU_in_GB": 24}
    p = _size(sd15, unknown, width=512, height=512, images_per_minute=1, target_seconds_per_image=60)
    assert p.refused is None and p.deployable and p.calibration == "RTX3050_LAPTOP_GPU/sd1/f16"
    assert p.t_image_alone_s == pytest.approx(6.78 / 0.8, rel=0.02)
    assert any("not in the hardware table" in w for w in p.warnings)


def test_other_cpus_are_carried_by_vector_width():
    """An AVX2-only CPU takes twice the measured AVX-512/AMX Xeon's time at the same threads; a CPU at least as wide
    is never credited with more speed than the Xeon."""
    turbo = _facts("turbo")
    epyc = {"type": "cpu", "name": "AMD EPYC 7763", "physical_cores": 64, "numa_nodes": 1}
    genoa = dict(epyc, name="AMD EPYC 9654", cpu_avx512=True)
    load = {"images_per_minute": 6, "target_seconds_per_image": 200}
    xeon, milan, zen4 = (dr.size(turbo, cpu, load, threads=16) for cpu in (XEON, epyc, genoa))
    assert milan.basis == zen4.basis == "estimated"
    assert milan.t_image_alone_s == pytest.approx(2 * xeon.t_image_alone_s / 0.8, rel=0.01)
    assert zen4.t_image_alone_s == pytest.approx(xeon.t_image_alone_s / 0.8, rel=0.01)


def test_warning_when_k_is_barely_above_one():
    p = _size(_facts("sd15"), L40S, width=512, height=512, images_per_minute=1, target_seconds_per_image=1.15)
    assert p.refused is None and any("any queueing breaks it" in w for w in p.warnings)


def test_an_unmeasured_thread_count_is_carried_from_the_nearest_measured_one():
    turbo, load = _facts("turbo"), dict(images_per_minute=2, target_seconds_per_image=60)
    at8, at12 = dr.size(turbo, XEON, load, threads=8), dr.size(turbo, XEON, load, threads=12)
    assert at12.refused is None and at12.threads == 12
    assert at12.t_image_alone_s == at8.t_image_alone_s and any("no run measured 12 threads" in w for w in at12.warnings)
    at2 = dr.size(turbo, XEON, load, threads=2)                    # below every measured count: scaled, not credited
    assert at2.t_image_alone_s == pytest.approx(dr.size(turbo, XEON, load, threads=4).t_image_alone_s * 2, rel=1e-3)


def test_a_cpu_node_smaller_than_every_measured_count_uses_its_own_cores():
    xl = dr.facts(os.path.join(FIX, "sdxl-turbo", "sd_xl_turbo_1.0_fp16.safetensors"))
    small = dict(XEON, physical_cores=8)
    p = dr.size(xl, small, dict(images_per_minute=1, target_seconds_per_image=600))
    at16 = dr.size(xl, XEON, dict(images_per_minute=1, target_seconds_per_image=600), threads=16)
    assert p.threads == 8 and p.t_image_alone_s == pytest.approx(at16.t_image_alone_s * 2, rel=1e-3)


def test_sizing_leaves_the_decimal_context_alone():
    import decimal
    before = decimal.getcontext().prec
    _size(_facts("sd15"), L40S, width=512, height=512, images_per_minute=30, target_seconds_per_image=10)
    assert decimal.getcontext().prec == before


def test_a_malformed_workload_is_refused_and_cfg_none_falls_back_to_guidance_scale():
    sd15 = _facts("sd15")
    bad = dr.size(sd15, L40S, dict(width="1024px", images_per_minute=1, target_seconds_per_image=10))
    assert bad.refused and "malformed" in bad.refused and bad.replicas == 0
    p = dr.size(sd15, L40S, dict(cfg=None, guidance_scale=1.0, images_per_minute=1, target_seconds_per_image=10))
    assert p.cfg == 1.0


def test_cpu_vae_buffer_without_its_own_figure_is_scaled_from_cuda(monkeypatch):
    cuda, cpu = calibration.buffers("cuda"), calibration.buffers("cpu")
    real = calibration.buffers

    def fake(kind, path=None):
        table = dict(real(kind))
        table["vae_mib_per_512sq"] = dict(table.get("vae_mib_per_512sq") or {})
        if kind == "cuda":
            table["vae_mib_per_512sq"]["new-kind"] = 100.0
        return table
    monkeypatch.setattr(calibration, "buffers", fake)
    ratio = max(v / cuda["vae_mib_per_512sq"][k] for k, v in cpu["vae_mib_per_512sq"].items()
                if k in cuda["vae_mib_per_512sq"])
    assert memory.vae_buffer_mib("new-kind", 512, 512, kind="cpu") == pytest.approx(100.0 * ratio)
    assert memory.vae_buffer_mib("new-kind", 512, 512, kind="cuda") == pytest.approx(100.0)


# --------------------------------------------------------------------------------------------------------------------
# IG2 (Bud spec 035 CONTRACTS C13): edits, and the per-image time at a deployment's max_steps
# --------------------------------------------------------------------------------------------------------------------

def test_every_unet_family_and_profile_serves_edits():
    """C13.1 ``edit``: sd-server's img2img runs on every UNet family and few-step profile (the A1111 img2img route
    slices the schedule by strength and keeps at least one step, so a 1-step profile still edits)."""
    assert all(f.edit_ok for f in dr.FAMILIES.values() if not f.dit)
    assert all(p.edit_ok for p in dr.PROFILES.values() if not dr.FAMILIES[p.families[0]].dit)
    for name in ("sd15", "turbo", "sdxl"):
        assert _facts(name).edit_ok, name
    assert dr.facts_from_components("sd2", {
        "unet": {"params": 865_910_724, "dtype": "f16"},
        "text_encoder": {"params": 340_387_840},
        "vae": {"params": 83_653_863},
    }, name="stabilityai/sd-turbo").edit_ok


def test_an_edit_ok_profile_is_sized_with_the_edit_inputs_vram():
    """FRD §2.8: edits (img2img + mask) add 66 MiB of VRAM at 1024^2, linear in pixels; a deployment of an edit_ok
    profile serves edits, so its slice carries them without the workload asking. ``edits: False`` sizes it without."""
    sd15 = _facts("sd15")
    served = _size(sd15, L40S, width=1024, height=1024, images_per_minute=10, target_seconds_per_image=20)
    plain = _size(sd15, L40S, width=1024, height=1024, images_per_minute=10, target_seconds_per_image=20,
                  edits=False)
    assert served.edits and served.edit_ok and not plain.edits and plain.edit_ok
    assert served.peak_vram_mib - plain.peak_vram_mib == pytest.approx(66.0, abs=0.1)
    assert served.slice_mib == math.ceil(served.peak_vram_mib * 1.1)
    # the measured edit peak (5,290 MiB, SD1.5 1024^2 on the L40S) is inside the planned peak
    assert served.peak_vram_mib >= 5290
    # the host limit with edits is the larger calibrated one (process memory 1.1-1.3 GiB under edits, FRD §2.8)
    assert (served.host_memory_request_mib, served.host_memory_mib) == (1536.0, 3072.0)
    assert plain.host_memory_mib == 2560.0
    small = _size(sd15, L40S, width=512, height=512, images_per_minute=10, target_seconds_per_image=20)
    assert small.peak_vram_mib - _size(sd15, L40S, width=512, height=512, images_per_minute=10,
                                       target_seconds_per_image=20, edits=False).peak_vram_mib == pytest.approx(16.5)


def test_edits_asked_of_a_profile_without_them_are_refused(monkeypatch):
    no_edit = dataclasses.replace(_facts("sd15"), edit_ok=False)
    default = _size(no_edit, L40S, images_per_minute=10, target_seconds_per_image=20)
    assert default.refused is None and not default.edits and not default.edit_ok
    asked = _size(no_edit, L40S, images_per_minute=10, target_seconds_per_image=20, edits=True)
    assert asked.replicas == 0 and "does not serve edits" in asked.refused


def test_cpu_plans_are_unchanged_by_edits():
    """Edits were measured on CUDA only: a CPU plan's RAM rule stays the calibrated one."""
    turbo = _facts("turbo")
    a = _size(turbo, XEON, images_per_minute=6, target_seconds_per_image=45)
    b = _size(turbo, XEON, images_per_minute=6, target_seconds_per_image=45, edits=False)
    assert a.host_memory_mib == b.host_memory_mib


def test_time_per_image_at_more_steps_adds_only_the_denoiser():
    """``t_image = t_encode + steps x g x t_eval + t_decode``: more steps add per-step time, never the fixed encode and
    decode, so the time at max_steps is not a plain ratio of the planned time."""
    sd15 = _facts("sd15")
    p = _size(sd15, L40S, width=1024, height=1024, steps=4, images_per_minute=10, target_seconds_per_image=20)
    model, _ = calibration.lookup(L40S, plan.resolve_hardware(L40S), "sd1", "f16", width=1024, height=1024, steps=4,
                                  cfg=7.0)
    step = model.step_s(1024, 1024, 7.0)
    assert step == pytest.approx(2 * model.eval_a * 4 ** model.eval_b * model.scale)
    assert p.t_step_s == pytest.approx(step * p.t_image_s / p.t_image_alone_s, rel=1e-3)
    assert p.t_image_at(12) == pytest.approx(p.t_image_s + 8 * p.t_step_s, abs=1e-3)
    assert p.t_image_at(12) < p.t_image_s * 12 / 4                       # the fixed part does not scale
    assert p.t_image_at(4) == pytest.approx(p.t_image_s)
    assert 0 < p.t_image_at(1) < p.t_image_s


def test_the_workloads_max_steps_is_reported_at_its_time():
    turbo = _facts("turbo")
    p = _size(turbo, L40S, images_per_minute=10, target_seconds_per_image=1, max_steps=8)
    assert p.max_steps == 8 and p.steps == 1                              # sized at the profile's default
    assert p.t_image_max_steps_s == pytest.approx(p.t_image_at(8), abs=1e-3)
    assert p.t_image_max_steps_s > p.t_image_s
    assert p.to_dict()["t_image_max_steps_s"] == p.t_image_max_steps_s
    # fewer steps than the startup default never shorten the timeout basis below the default call's
    low = _size(_facts("sd15"), L40S, images_per_minute=10, target_seconds_per_image=20, max_steps=2)
    assert low.t_image_max_steps_s == low.t_image_s
    assert _size(turbo, L40S, images_per_minute=10, target_seconds_per_image=1).t_image_max_steps_s is None


def test_a_cpu_plans_step_time_carries_its_thread_scaling():
    turbo = _facts("turbo")
    p = _size(turbo, XEON, images_per_minute=6, target_seconds_per_image=45, max_steps=4)
    assert p.threads == 4 and p.t_step_s > 0
    assert p.t_image_max_steps_s == pytest.approx(p.t_image_s + 3 * p.t_step_s, abs=1e-3)


# --------------------------------------------------------------------------------------------------------------------
# TAESD on CPU (Bud spec 035 C13.7, IG2.6)
# --------------------------------------------------------------------------------------------------------------------

def test_the_taesd_decode_factor_is_the_measured_ratio():
    """EPYC 9554, 8 threads, SD-Turbo q8 512^2: the VAE decode took ~14.8 s, TAESD's ~1.7 s."""
    assert plan.TAESD_DECODE_FACTOR == pytest.approx(1.7 / 14.8, abs=1e-4)


@pytest.mark.parametrize("name,file", [("turbo", "taesd"), ("sdxl-turbo", "taesdxl")])
def test_a_cpu_ok_cpu_plan_decodes_with_taesd(name, file):
    if name == "sdxl-turbo":
        facts = dr.facts(os.path.join(FIX, "sdxl-turbo", "sd_xl_turbo_1.0_fp16.safetensors"))
    else:
        facts = _facts(name)
    assert facts.cpu_ok
    p = _size(facts, XEON, images_per_minute=1, target_seconds_per_image=200)
    assert p.refused is None
    assert p.decoder == "taesd" and p.taesd == file
    assert p.to_dict()["decoder"] == "taesd" and p.to_dict()["taesd"] == file


def test_taesd_scales_only_the_decode_term():
    turbo = _facts("turbo")
    vae = _size(turbo, XEON, images_per_minute=6, target_seconds_per_image=45, taesd=False)
    tae = _size(turbo, XEON, images_per_minute=6, target_seconds_per_image=45)
    assert vae.decoder == "vae" and vae.taesd is None
    assert vae.threads == tae.threads == 4
    model, _ = calibration.lookup(XEON, plan.resolve_hardware(XEON), "sd2", "q8_0", threads=4)
    decode = model.decode_s(512, 512)
    assert decode == pytest.approx(model.decode_a * model.scale)
    assert tae.t_image_s == pytest.approx(vae.t_image_s - decode * (1 - plan.TAESD_DECODE_FACTOR), abs=1e-3)
    assert tae.t_step_s == vae.t_step_s                                 # the denoiser is untouched
    assert tae.host_memory_mib == vae.host_memory_mib                   # memory stays the conservative VAE figure
    # a faster replica can meet a tighter target with fewer threads
    tight = _size(turbo, XEON, images_per_minute=6, target_seconds_per_image=20)
    assert tight.refused is None and tight.threads == 4


def test_gpu_plans_and_non_cpu_ok_profiles_keep_the_vae():
    turbo = _facts("turbo")
    gpu = _size(turbo, L40S, images_per_minute=10, target_seconds_per_image=1)
    assert gpu.decoder == "vae" and gpu.taesd is None
    sd15 = _size(_facts("sd15"), XEON, width=512, height=512, images_per_minute=1, target_seconds_per_image=200)
    assert sd15.decoder == "vae" and sd15.taesd is None and "88 s" in sd15.refused


def test_taesd_file_by_family():
    assert plan.taesd_file("sd1") == "taesd"
    assert plan.taesd_file("sd2") == "taesd"
    assert plan.taesd_file("sdxl") == "taesdxl"
    assert plan.taesd_file("flux") is None


def test_attention_is_sage_only_where_measured():
    """IG4.4 (FR-IG-23): SageAttention on an Ampere GPU for a measured family, the engine's flash default elsewhere;
    the default sets no flag, so the pods of every other plan render as before."""
    from llm_memory_calculator.diffusion_runtime import attention

    sd15 = _facts("sd15")
    ampere = _size(sd15, RTX3050, width=512, height=512, images_per_minute=2, target_seconds_per_image=60)
    assert ampere.attention == attention.SAGE and "SageAttention" in ampere.attention_basis
    assert ampere.engine_flags[-2:] == ["--attn-type", "sage"]
    assert ampere.to_dict()["attention"] == "sage"
    ada = _size(sd15, L40S, width=512, height=512, images_per_minute=2, target_seconds_per_image=60)
    assert ada.attention == attention.AUTO and "--attn-type" not in ada.engine_flags
    assert "not measured on Ada" in ada.attention_basis
    with pytest.raises(ValueError):
        attention.flags("fast")
