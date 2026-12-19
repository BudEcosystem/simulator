"""Bud spec 035 IG4.3 round 2 (FR-IG-22, owner 2026-12-18): 21 more DiT families, each planned from its own runs.

Every family ran on the L40S on the Bud engine 7e6cd42 at one quantization: the full slice at 512^2 and 1024^2, VAE
tiling, and two reduced slices the driver picked from the full run's peak (``ig43b-run.py``; imported with
``tools/diffusion_ig3_import.py --ig43b``). ``fixtures/diffusion_runtime/ig43b_records.json`` holds budmodel's C2
record for each family's measured file with its pinned companions, as budmodel builds them from the tensor tables in
bud-runtime's ``services/budmodel/tests/fixtures/diffusion/ig43-round2-tensors.json.gz`` (2026-12-19).
"""

import glob
import json
import os
import re
import sys

import pytest

from llm_memory_calculator import diffusion_runtime as dr
from llm_memory_calculator.diffusion_runtime import calibration, families, memory

HERE = os.path.dirname(__file__)
RUNS = os.path.join(HERE, "..", "tools", "data", "diffusion_runtime_runs", "7e6cd42", "l40s")
with open(os.path.join(HERE, "fixtures", "diffusion_runtime", "ig43b_records.json")) as _f:
    REC = json.load(_f)
L40S = {"type": "cuda", "name": "NVIDIA L40S", "mem_per_GPU_in_GB": 46}
XEON = {"type": "cpu", "name": "Intel(R) Xeon(R) 6767P", "cpu_amx": True, "cpu_avx512": True, "physical_cores": 64,
        "cores": 64, "memory_gb": 256}
GPU_WORKLOAD = {"images_per_minute": 0.5, "target_seconds_per_image": 120}
CPU_WORKLOAD = {"images_per_minute": 0.05, "target_seconds_per_image": 900}

#: family -> (profile, steps, cfg, native size)
PROFILES = {
    "ovis": ("ovis-image", 20, 5.0, 1024), "qwenimage21": ("qwen-image-2.1", 20, 6.0, 1024),
    "krea2": ("krea-2-turbo", 8, 1.0, 1024), "flux1dev": ("flux1-dev", 20, 1.0, 1024),
    "sd35": ("sd35-large-fp8", 28, 3.5, 1024), "flux3": ("flux3-klein", 16, 1.0, 1024),
    "moss": ("moss-image", 20, 3.0, 1024), "fibo2": ("fibo-2", 20, 5.0, 1024), "lens": ("lens-turbo", 4, 1.0, 1024),
    "radiance": ("chroma1-radiance", 20, 4.0, 1024), "l2p": ("z-image-l2p", 30, 2.0, 1024),
    "minit2i": ("minit2i", 100, 6.0, 512), "ph3": ("p-h3-image", 8, 1.0, 1024),
    "minimaxh3": ("minimax-h3-image", 6, 1.0, 1024), "anima": ("anima", 20, 6.0, 1024),
    "mage": ("mage-flow-turbo", 4, 1.0, 1024), "ideogram4": ("ideogram-4.6", 12, 1.0, 1024),
    "llada": ("llada-image-turbo", 4, 1.0, 1024), "ming": ("ming-image", 12, 1.0, 1024),
    "iris": ("iris-3b", 20, 3.0, 1024), "nucleus": ("nucleus-image", 24, 4.5, 768),
}
#: the bench's run name for each family's measured quantization
RUN = {
    "ovis": "ovis-q8", "qwenimage21": "qwen21-q8", "krea2": "krea2-q8", "flux1dev": "flux1dev-q8", "sd35": "sd35-fp8",
    "flux3": "flux3-q8", "moss": "moss-q8", "fibo2": "fibo2-i8", "lens": "lens-bf16", "radiance": "radiance-q8",
    "l2p": "l2p-bf16", "minit2i": "minit2i-f32", "ph3": "ph3-i8", "minimaxh3": "minimax-i8", "anima": "anima-bf16",
    "mage": "mage-i8", "ideogram4": "ideogram-q8", "llada": "llada-q8", "ming": "ming-i8", "iris": "iris-f32",
    "nucleus": "nucleus-q8",
}
VAE_LESS = ("radiance", "l2p", "minit2i", "iris")


def _runs():
    out = {}
    for path in glob.glob(os.path.join(RUNS, "ig43b-*", "run.json")):
        with open(path) as f:
            out[os.path.basename(os.path.dirname(path))[len("ig43b-"):]] = json.load(f)
    return out


def _facts(family):
    return dr.facts_from_components(family, REC[family]["components"], name=REC[family]["repo"])


def _measured(family):
    return f"{RUN[family]}-{PROFILES[family][3]}" in _runs()


def test_the_round_2_families_and_their_profiles():
    assert set(PROFILES) == set(REC)
    assert set(PROFILES) <= set(dr.FAMILIES)
    for fam, (profile, steps, cfg, size) in PROFILES.items():
        f = _facts(fam)
        assert (f.profile, f.default_steps, f.default_cfg, f.base_size) == (profile, steps, cfg, size), fam
        assert not f.cpu_ok and not f.edit_ok


@pytest.mark.parametrize("family", sorted(REC))
def test_each_family_loads_its_files_by_flag(family):
    comps = REC[family]["components"]
    f = _facts(family)
    assert f.engine_components == {v["flag"]: v["file"] for v in comps.values()}
    if f.weight_type is None:                                      # loaded as stored
        assert f.weight_bytes == sum(v["bytes"] for v in comps.values())
    else:                                                          # Z-Image L2P: its fp32 DiT held at bf16
        assert f.weight_bytes < sum(v["bytes"] for v in comps.values())


def test_the_engine_options_each_family_runs_with():
    """P-H3 and MiniMax-H3 need their sigma schedule and the CPU noise generator; eight families keep the engine's
    own sampler; the rest sample with euler."""
    for fam, preset in (("ph3", "p-h3-image"), ("minimaxh3", "minimax-h3-image")):
        f = _facts(fam)
        assert (f.sigmas, f.rng) == (preset, "cpu")
        p = dr.size(f, L40S, GPU_WORKLOAD)
        assert (p.sigmas, p.rng) == (preset, "cpu")
    for fam in ("ovis", "krea2", "moss", "lens", "mage", "ideogram4", "llada", "iris"):
        assert _facts(fam).sampler is None, fam
    for fam in set(REC) - {"ph3", "minimaxh3"}:
        f = _facts(fam)
        assert (f.sigmas, f.rng) == (None, None), fam


def test_the_tokenizer_and_connector_files_go_by_their_flags():
    assert "tokenizer" in _facts("moss").engine_components
    llada = _facts("llada").engine_components
    assert {"tokenizer", "embeddings_connectors", "llm", "vae", "diffusion_model"} == set(llada)
    assert "embeddings_connectors" in _facts("ph3").engine_components


@pytest.mark.parametrize("family", VAE_LESS)
def test_a_pixel_space_family_has_no_vae(family):
    f = _facts(family)
    assert f.vae_kind == families.VAE_NONE
    assert "vae" not in f.engine_components
    assert memory.vae_buffer_mib(f.vae_kind, 1024, 1024) == 0.0


def test_sd35_is_one_bundled_file():
    f = _facts("sd35")
    assert list(f.engine_components) == ["model"]


@pytest.mark.parametrize("family", sorted(RUN))
def test_each_family_plans_on_the_l40s_at_its_measured_time_and_never_below_its_peak(family):
    if not _measured(family):
        pytest.skip(f"{family}: no L40S run imported")
    if family == "ming":
        pytest.skip("Ming plans evict on the 46 GB L40S: see test_ming_plans_conservatively_on_the_l40s")
    size = PROFILES[family][3]
    run = _runs()[f"{RUN[family]}-{size}"]
    p = dr.size(_facts(family), L40S, GPU_WORKLOAD)
    assert not p.refused, p.refused
    assert (p.basis, p.level, p.width, p.steps) == (calibration.CALIBRATED, "full", size, run["steps"])
    assert p.t_image_s == pytest.approx(run["t_image_s"], rel=0.02)
    # the planned peak covers the measured one, within 12% above it (MiniT2I's fp32 T5: see SLOWER)
    assert run["gpu_mib_peak"] <= p.peak_vram_mib <= run["gpu_mib_peak"] * (1.6 if family == "minit2i" else 1.12)
    assert p.slice_mib >= p.peak_vram_mib


def _slice_cases():
    out = []
    for name, run in sorted(_runs().items()):
        m = re.match(r"(.+)-slice(\d+)-1024$", name)
        if m:
            out.append((next(f for f, r in RUN.items() if r == m.group(1)), int(m.group(2))))
    return out


def _plan_at(family, mib):
    return dr.size(_facts(family), dict(L40S, mem_per_GPU_in_GB=mib / 1024),
                   dict(GPU_WORKLOAD, target_seconds_per_image=900, width=1024, height=1024))


@pytest.mark.parametrize("family, slice_mib", _slice_cases())
def test_at_a_measured_slice_the_plan_never_beats_the_measured_time(family, slice_mib):
    """At each reduced slice the bench ran, the plan is refused or no faster than the engine was there."""
    run = _runs()[f"{RUN[family]}-slice{slice_mib}-1024"]
    p = _plan_at(family, slice_mib)
    assert p.refused or p.t_image_s >= run["t_image_s"] * 0.98


#: where the plan stays slower than the measured level even with room for its headroom (FRD IG4.3 round 2): the
#: engine streams LLaDA's 17 GB text encoder at full speed, a level the planner does not have (it streams the DiT);
#: MiniT2I's fp32 T5 is counted at 4 bytes a weight, the engine holds it at ~1.7
SLOWER = {("llada", 12000), ("minit2i", 2000), ("minit2i", 3000)}


@pytest.mark.parametrize("family, slice_mib", sorted(set(_slice_cases()) - SLOWER))
def test_with_room_for_its_headroom_the_plan_reaches_the_measured_level(family, slice_mib):
    """Given the run's slice plus the planner's slice headroom and model margin (25%), the plan is at least as fast as
    the level the engine ran at: the evict and stream factors are each family's own."""
    run = _runs()[f"{RUN[family]}-slice{slice_mib}-1024"]
    p = _plan_at(family, slice_mib * 1.25)
    assert not p.refused, p.refused
    assert p.t_image_s <= run["t_image_s"] * 1.02


@pytest.mark.parametrize("family, slice_mib", sorted(SLOWER))
def test_the_known_slower_cases_stay_conservative(family, slice_mib):
    run = _runs()[f"{RUN[family]}-slice{slice_mib}-1024"]
    p = _plan_at(family, slice_mib * 1.25)
    assert p.refused or p.t_image_s > run["t_image_s"]


@pytest.mark.parametrize("family", sorted(REC))
def test_the_round_2_families_are_gpu_only(family):
    p = dr.size(_facts(family), XEON, CPU_WORKLOAD)
    assert p.refused and "GPUs only" in p.refused and p.replicas == 0


# --------------------------------------------------------------------------------------------------------------------
# The import (tools/diffusion_ig3_import.py --ig43b)
# --------------------------------------------------------------------------------------------------------------------

sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import diffusion_ig3_import as imp  # noqa: E402


def test_a_log_without_a_vae_splits_its_requests_at_the_end_of_sampling():
    lines = ["[I] encode_prompt completed in 2.5 s", "[I] sample completed in 9.0 s",
             "[I] encode_prompt completed in 150 ms", "[I] sample completed in 8.0 s"]
    reqs = imp.split_requests(lines)
    assert len(reqs) == 2 and imp._stage_s(reqs[1], "sample") == 8.0
    with_vae = lines[:2] + ["[I] vae_decode completed in 600 ms"] + lines[2:]
    assert len(imp.split_requests(with_vae)) == 2   # a VAE family still splits at its decode


def test_only_a_segmented_denoiser_is_the_stream_level():
    """LLaDA's 17 GB text encoder runs in segments at a 12 GB slice while its DiT stays resident: that run is the
    encoder evicted at the full time, not the DiT streamed."""
    encoder = ["[V] llada2_moe segmented execution (first graph, 22 segments)"]
    denoiser = encoder + ["[V] llada_image segmented execution (first graph, 5 segments)"]
    assert imp._level(imp.IG43B, "llada-q8-slice12000", encoder) == "evict"
    assert imp._level(imp.IG43B, "llada-q8-slice6000", denoiser) == "stream"
    assert imp._level(imp.IG43B, "ovis-q8-slice11000", []) == "evict"
    assert imp._level(imp.IG43B, "ovis-q8vae-tiling", []) == "tiled"
    assert imp._level(imp.IG43B, "ovis-q8", []) == "full"


def test_a_dotted_or_hyphenated_stage_name_is_read():
    """MOSS-Image, MiniT2I and Iris-3B log their DiT under names a ``\\w+`` pattern misses."""
    from diffusion_calibration import parse_log
    log = parse_log(["[V] MOSS-Image compute buffer size: 586.57 MB(VRAM) on CUDA0",
                     "[V] qwen3.5 compute buffer size: 12.00 MB(VRAM) on CUDA0"])
    assert log["buffers"]["VRAM"] == {"MOSS-Image": 586.57, "qwen3.5": 12.0}


def test_a_run_whose_requests_failed_is_not_imported():
    """Ming-Image's first attempt (INT8 text encoder, refused at load) answered HTTP 500: no times to import."""
    failed = {"phases": [{"label": "load", "median_s": None}, {"label": "s1024", "median_s": None}]}
    served = {"phases": [{"label": "load", "median_s": 12.0}, {"label": "s1024", "median_s": 2.8}]}
    assert not imp._served(failed) and imp._served(served)


def test_ming_plans_conservatively_on_the_l40s():
    """Ming-Image ran at full on the L40S (37.4 GB peak, 3.85 s at 1024²).

    Its BF16 Ling encoder file (34,979 MiB) is counted in full where the engine loads 33,008 MiB, so the planned
    full peak (43.8 GB, plus headroom) passes the 46 GB card: the plan evicts the encoder instead. It is slower than
    measured, never faster, and covers the measured peak.
    """
    if not _measured("ming"):
        pytest.skip("ming: no L40S run imported")
    run = _runs()[f"{RUN['ming']}-1024"]
    p = dr.size(_facts("ming"), L40S, GPU_WORKLOAD)
    assert not p.refused and p.level == "evict"
    assert run["t_image_s"] <= p.t_image_s <= run["t_image_s"] * 1.25
    full = dr.size(_facts("ming"), dict(L40S, mem_per_GPU_in_GB=48), GPU_WORKLOAD)
    assert full.level == "full" and full.t_image_s == pytest.approx(run["t_image_s"], rel=0.02)
    assert run["gpu_mib_peak"] <= full.peak_vram_mib <= run["gpu_mib_peak"] * 1.2
