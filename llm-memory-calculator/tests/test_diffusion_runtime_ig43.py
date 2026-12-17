"""Bud spec 035 IG4.3 (FR-IG-22): the newer DiT families, each planned only from its own measured runs.

PixArt-Sigma, LongCat Image, ERNIE-Image Turbo, Chroma1-HD, Boogu Image Base and HiDream-O1 Dev ran on the L40S (and
PixArt, ERNIE on the Xeon 6767P) on the Bud engine 7e6cd42 (``tools/diffusion_ig3_import.py --ig43``). The records
below are budmodel's C2 entries for each family's GGUF repository with its pinned companions, as budmodel builds them
from the header-only fixtures in bud-runtime's ``services/budmodel/tests/fixtures/diffusion/gguf-dit`` (2026-12-17).
"""

import glob
import json
import os

import pytest

from llm_memory_calculator import diffusion_runtime as dr
from llm_memory_calculator.diffusion_runtime import calibration, families, memory

HERE = os.path.dirname(__file__)
RUNS = os.path.join(HERE, "..", "tools", "data", "diffusion_runtime_runs", "7e6cd42")
L40S = {"type": "cuda", "name": "NVIDIA L40S", "mem_per_GPU_in_GB": 46}
XEON = {"type": "cpu", "name": "Intel(R) Xeon(R) 6767P", "cpu_amx": True, "cpu_avx512": True, "physical_cores": 64,
        "cores": 64, "memory_gb": 256}
GPU_WORKLOAD = {"images_per_minute": 0.5, "target_seconds_per_image": 120}
CPU_WORKLOAD = {"images_per_minute": 0.05, "target_seconds_per_image": 900}


AE = {"params": 83819683, "bytes": 167639366, "dtype": "f32", "flag": "vae",
      "file": "components/Comfy-Org--z_image_turbo/split_files/vae/ae.safetensors"}
REC = {
 "longcat": ("vantagewithai/LongCat-Image-GGUF", {
  "transformer": {"params": 6270668864, "bytes": 3661840640, "dtype": "q4_k", "file": "LongCat-Image-Q4_K_M.gguf", "flag": "diffusion_model"},
  "text_encoder": {"params": 7615616512, "bytes": 8092571648, "dtype": "q8_0", "flag": "llm",
                   "file": "components/mradermacher--Qwen2.5-VL-7B-Instruct-GGUF/Qwen2.5-VL-7B-Instruct.Q8_0.gguf"},
  "vae": AE}),
 "ernie": ("unsloth/ERNIE-Image-Turbo-GGUF", {
  "transformer": {"params": 8033490048, "bytes": 4762718720, "dtype": "q4_0", "file": "ernie-image-turbo-Q4_0.gguf", "flag": "diffusion_model"},
  "text_encoder": {"params": 3429006336, "bytes": 3643797504, "dtype": "q8_0", "flag": "llm",
                   "file": "components/unsloth--Ministral-3-3B-Instruct-2512-GGUF/Ministral-3-3B-Instruct-2512-Q8_0.gguf"},
  "vae": {"params": 84046371, "bytes": 168092742, "dtype": "f32", "flag": "vae",
          "file": "components/Comfy-Org--ERNIE-Image/vae/flux2-vae.safetensors"}}),
 "chroma": ("silveroxides/Chroma-GGUF", {
  "transformer": {"params": 8899983424, "bytes": 5432008960, "dtype": "q4_0", "file": "Chroma1-HD-Q4_0.gguf", "flag": "diffusion_model"},
  "text_encoder": {"params": 4893906944, "bytes": 5199776128, "dtype": "q8_0", "flag": "t5xxl",
                   "file": "components/second-state--stable-diffusion-3.5-large-GGUF/t5xxl-Q8_0.gguf"},
  "vae": AE}),
 "boogu": ("realrebelai/Boogu-Image-Base_GGUFs", {
  "transformer": {"params": 10292556288, "bytes": 6840154432, "dtype": "q4_0", "file": "boogu-base-dit-Q4_0.gguf", "flag": "diffusion_model"},
  "text_encoder": {"params": 8190735360, "bytes": 8703561728, "dtype": "q8_0", "flag": "llm",
                   "file": "components/unsloth--Qwen3-VL-8B-Instruct-GGUF/Qwen3-VL-8B-Instruct-Q8_0.gguf"},
  "vae": AE}),
 "hidream": ("Solictous/HiDream-O1-Image-GGUF", {
  "transformer": {"params": 8182557936, "bytes": 6980762976, "dtype": "q6_k", "file": "hidream_o1_image_dev_q5_0_akv.gguf", "flag": "model"}}),
}
#: PixArt-Sigma from its diffusers repository: the fp32 transformer and T5-XXL shards, quantized at load (--type q8_0)
PIXART = ("PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", {
    "transformer": {"params": 610856096, "bytes": 2443424384, "dtype": "f32", "flag": "diffusion_model",
                    "file": "transformer/diffusion_pytorch_model.safetensors"},
    "text_encoder": {"params": 4762310656, "bytes": 19049242624, "dtype": "f32", "flag": "t5xxl",
                     "file": "text_encoder/model.safetensors.index.json"},
    "vae": {"params": 83653863, "bytes": 167307726, "dtype": "f32", "flag": "vae",
            "file": "vae/diffusion_pytorch_model.safetensors"},
})


def _runs(device_dir):
    out = {}
    for path in glob.glob(os.path.join(RUNS, device_dir, "*", "run.json")):
        with open(path) as f:
            out[os.path.basename(os.path.dirname(path))] = json.load(f)
    return out


def _facts(family):
    name, rec = PIXART if family == "pixart" else REC[family]
    return dr.facts_from_components(family, rec, name=name)


#: the run each family's q4 (HiDream: its only) GGUF record times against, at 1024^2 on the L40S
L40S_RUN = {"longcat": "ig43-longcat-q4-1024", "ernie": "ig43-ernie-q4-1024", "chroma": "ig43-chroma-q4-1024",
            "boogu": "ig43-boogu-q4-1024", "hidream": "ig43-hidream-q5-1024", "pixart": "ig43-pixart-q8-1024"}


def test_the_six_families_and_their_profiles():
    assert {"pixart", "longcat", "ernie", "chroma", "boogu", "hidream"} <= set(dr.FAMILIES)
    want = {"pixart": ("pixart-sigma", 20, 4.5, True), "longcat": ("longcat-image", 20, 5.0, False),
            "ernie": ("ernie-image-turbo", 8, 1.0, True), "chroma": ("chroma1-hd", 20, 4.0, False),
            "boogu": ("boogu-image-base", 20, 7.0, False), "hidream": ("hidream-o1-dev", 28, 1.0, False)}
    for fam, (profile, steps, cfg, cpu_ok) in want.items():
        f = _facts(fam)
        assert (f.profile, f.default_steps, f.default_cfg, f.cpu_ok, f.base_size) == (profile, steps, cfg, cpu_ok, 1024)
        assert not f.edit_ok


@pytest.mark.parametrize("family", sorted(REC))
def test_a_gguf_family_loads_as_stored_with_its_files_by_flag(family):
    f = _facts(family)
    assert f.weight_type is None                                   # IG4.2 (D-20): no --type for a stored GGUF
    assert f.engine_components == {v["flag"]: v["file"] for v in REC[family][1].values()}
    assert f.weight_bytes == sum(v["bytes"] for v in REC[family][1].values())


def test_pixart_from_diffusers_quantizes_at_load():
    f = _facts("pixart")
    assert (f.weight_type, f.precision, f.vae_kind) == ("q8_0", "q8_0", families.VAE_SD4)
    assert f.engine_components["t5xxl"] == "text_encoder/model.safetensors.index.json"
    assert f.weights_mib < 6200                                    # the 19 GB fp32 T5 is held at q8_0


def test_the_engine_options_each_family_runs_with():
    """IG43_RESULTS "Args that work": Chroma's DiT mask off, HiDream-O1's LCM at its noise scale, LongCat's shift."""
    assert _facts("chroma").model_args == "chroma_use_dit_mask=false"
    h = _facts("hidream")
    assert (h.sampler, h.samplers, h.model_args) == ("lcm", ("lcm",), None)
    assert h.sample_args == "noise_scale_start=7.5,noise_scale_end=7.5,noise_clip_std=2.5"
    assert _facts("longcat").flow_shift == 3.0
    for fam in ("pixart", "ernie", "boogu"):
        f = _facts(fam)
        assert (f.model_args, f.sample_args, f.sampler) == (None, None, "euler")


def test_hidream_is_one_file_loaded_by_model_with_no_vae():
    f = _facts("hidream")
    assert f.engine_components == {"model": "hidream_o1_image_dev_q5_0_akv.gguf"}
    assert f.vae_kind == families.VAE_NONE
    assert memory.vae_buffer_mib(f.vae_kind, 1024, 1024) == 0.0
    p = dr.size(f, L40S, GPU_WORKLOAD)
    assert p.components == {"model": "hidream_o1_image_dev_q5_0_akv.gguf"}
    assert p.sample_args == f.sample_args and p.sampler == "lcm"


@pytest.mark.parametrize("family", sorted(L40S_RUN))
def test_each_family_plans_on_the_l40s_at_its_measured_time_and_never_below_its_peak(family):
    run = _runs("l40s")[L40S_RUN[family]]
    p = dr.size(_facts(family), L40S, GPU_WORKLOAD)
    assert not p.refused, p.refused
    assert (p.basis, p.level, p.width, p.steps) == (calibration.CALIBRATED, "full", 1024, run["steps"])
    assert p.t_image_s == pytest.approx(run["t_image_s"], rel=0.02)
    # the planned peak covers the measured one; within 12% above it (HiDream's: its LM's tables are counted in full)
    assert run["gpu_mib_peak"] <= p.peak_vram_mib <= run["gpu_mib_peak"] * 1.12
    assert p.slice_mib >= p.peak_vram_mib


def test_pixart_and_ernie_plan_on_the_measured_xeon():
    runs = _runs("xeon6767p")
    for fam, run_name in (("ernie", "ig43-ernie-q4-t32-1024"), ("pixart", "ig43-pixart-q8-t32-1024")):
        p = dr.size(_facts(fam), XEON, CPU_WORKLOAD)
        assert not p.refused, (fam, p.refused)
        assert p.basis == calibration.CALIBRATED and p.threads == 32
        assert p.t_image_s == pytest.approx(runs[run_name]["t_image_s"], rel=0.02)
        assert p.host_memory_mib >= runs[run_name]["ram"]["peak_anon_mib"]
        assert p.decoder == "vae"                                  # no TAESD was measured for these latents


@pytest.mark.parametrize("family", ["longcat", "chroma", "boogu", "hidream"])
def test_the_gpu_only_families_are_refused_on_a_cpu(family):
    p = dr.size(_facts(family), XEON, CPU_WORKLOAD)
    assert p.refused and "GPUs only" in p.refused and p.replicas == 0


def test_boogu_turbo_and_edit_are_refused():
    rec = REC["boogu"][1]
    for name in ("Boogu/Boogu-Image-0.1-Turbo", "Boogu/Boogu-Image-0.1-Edit"):
        with pytest.raises(families.FamilyError, match="not measured"):
            dr.facts_from_components("boogu", rec, name=name)


def test_a_family_without_its_profile_name_still_plans_by_its_size():
    """A re-upload under another name keeps the family's only measured profile (``params_range``), except ERNIE and
    HiDream, whose names say which variant (Turbo, Dev) was measured."""
    for fam in ("longcat", "chroma", "boogu"):
        assert dr.facts_from_components(fam, REC[fam][1], name="someone/renamed-gguf").profile
    for fam in ("ernie", "hidream"):
        with pytest.raises(families.FamilyError, match="admitted profiles"):
            dr.facts_from_components(fam, REC[fam][1], name="someone/renamed-gguf")


@pytest.mark.parametrize(
    "family, gib, level, factor",
    [("chroma", 13, "evict", 1.004), ("chroma", 6, "stream", 2.346), ("boogu", 12, "evict", 1.0),
     ("longcat", 8, "stream", 2.11), ("hidream", 5, "stream", 3.008)],
)
def test_a_smaller_share_plans_the_measured_slice_level(family, gib, level, factor):
    """IG43_RESULTS "Smallest slice": evicting the encoder costs nothing, streaming the DiT x2.1-3.0 (q8 slice runs)."""
    full = dr.size(_facts(family), L40S, GPU_WORKLOAD)
    p = dr.size(_facts(family), dict(L40S, mem_per_GPU_in_GB=gib), dict(GPU_WORKLOAD, target_seconds_per_image=600))
    assert not p.refused, p.refused
    assert p.level == level and p.slice_mib <= gib * 1024
    assert p.t_image_s == pytest.approx(full.t_image_s * factor, rel=0.02)
