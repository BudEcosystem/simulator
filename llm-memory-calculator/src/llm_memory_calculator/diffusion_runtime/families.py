"""What a diffusion checkpoint is made of, from its configs and weight-file headers (Bud spec 035 FRD §5.3, §5.5.1).

stable-diffusion.cpp's ``sd-server`` serves UNet-family models in IG1: SD 1.x, SD 2.x (SD-Turbo included) and SDXL
(SDXL-Turbo included). A checkpoint is either an HF diffusers directory (``model_index.json`` plus one folder per
component) or a single file (``.safetensors`` or ``.gguf``) holding every component under the original Stability
prefixes. Its facts are counted from the headers alone: a safetensors file starts with an 8-byte length and a JSON
table of tensors, a GGUF file with its key/value table and tensor infos. Nothing past the header is read, so budsim
can size a model without downloading its weights, and the test fixtures are header-only copies.

The weights the engine holds (FRD §5.5.1, checked against its ``-v`` log on 2026-12-08):

- 16-bit tensors (fp16, bf16) as stored;
- GGUF tensors as stored (quantized blocks included): SD-Turbo q8_0 1,930 MiB against the file's 1,930;
- a VAE's float32 tensors at 16 bits: SDXL's fp32 VAE (``sdxl_vae-fp16-fix.safetensors``, 319 MiB on disk, loaded
  with ``--vae`` beside the fp16 checkpoint) holds 159.7 MiB. That is the only fp32 component measured: a UNet or text
  encoder stored in fp32 (``v1-5-pruned-emaonly.safetensors``) has not been run, and the loader keeps a tensor's stored
  type unless ``--type`` converts it, so their fp32 tensors count at 4 bytes;
- integer tensors (CLIP's ``position_ids``) are not weights.

The engine's own figures run 0.1-0.3% above the header counts (SD1.5: 2,035 MiB against 2,033.7; SDXL: 6,624 against
6,616): per-tensor overhead the engine adds. ``tests/test_diffusion_runtime.py`` holds the counts to 0.5%.

IG3 (Bud spec 035 D-16, D-17, CONTRACTS C14) adds the DiT families ``flux1`` (FLUX.1-schnell), ``flux2`` (FLUX.2 klein
4B), ``zimage`` (Z-Image-Turbo), ``qwenimage`` (Qwen Image) and ``sd3`` (SD3.5 medium and large). They are read from
the vendor's diffusers folders only (``transformer``, ``text_encoder*``, ``vae``; a sharded component is its
``*.safetensors.index.json`` and its facts sum the shards), each component is loaded by its own engine flag
(``Component.flag``), and the engine quantizes at load (``--type q8_0``, ``Family.weight_type``). What it then holds
follows ``tensor_should_be_converted`` (sd.cpp ``src/model_loader.cpp``): a tensor becomes q8_0 (34 bytes per 32
elements) when its innermost dimension is a multiple of 32, it has more than one row, its name is no bias or scale and
names none of the embedders and FLUX/MMDiT in/out layers the engine keeps (``KEEP_AT_LOAD``); every other tensor keeps
its stored bytes, except a VAE's float32, held at 16 bits as above. The engine matches its own converted names; the
rule here reads the diffusers names, which differ for a few in/out layers (``proj_out``, ``norm_out``,
``time_text_embed``), so ``KEEP_AT_LOAD`` lists both and the error is a few MiB (Z-Image's transformer: 6,273 MiB both
ways; Qwen3-4B 4,076 against the engine's 4,076 for the q8_0 GGUF). The IG3.0 diffusers spike checks it.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

MIB = 2**20

#: the stages the engine runs one after another for a text-to-image call (FRD §5.5.1), and the component each loads
ENCODE, DENOISE, DECODE = "encode", "denoise", "decode"
STAGES = (ENCODE, DENOISE, DECODE)
#: component roles
DENOISER, TEXT_ENCODER, VAE = "denoiser", "text_encoder", "vae"
_STAGE_OF_ROLE = {TEXT_ENCODER: ENCODE, DENOISER: DENOISE, VAE: DECODE}

#: the VAE kinds the memory model knows: the SD-family 4-channel KL VAE (SD1.x, SD2.x and SDXL share its architecture)
VAE_SD4 = "sd-4ch"
#: the 16-channel KL VAE of FLUX.1, Z-Image and SD3.5 (the FLUX ``ae``), FLUX.2's 32-channel VAE, and Qwen Image's Wan
#: VAE (spikes/sdcpp/IG3_RESULTS.md: 704 / 704 / 578 MiB per 512^2, linear in pixels)
VAE_FLUX16, VAE_FLUX2, VAE_WAN = "flux-16ch", "flux2-32ch", "wan"
#: IG4.3: HiDream-O1 denoises in pixel space and has no VAE (its decode stage holds 0 MiB and runs in ~2 ms)
VAE_NONE = "none"
#: IG4.3 round 2: VAEs of their own, each calibrated from its family's runs (Qwen Image 2.1, Mage-Flow, P-H3's int8
#: VAE, MiniMax-H3's)
VAE_QWEN21, VAE_MAGE, VAE_PH3, VAE_MINIMAX = "qwen21", "mage", "ph3", "minimax-h3"

#: the engine flags a DiT component loads by (CONTRACTS C14.1)
FLAG_DIT, FLAG_CLIP_L, FLAG_CLIP_G, FLAG_T5XXL, FLAG_LLM, FLAG_VAE = (
    "diffusion_model", "clip_l", "clip_g", "t5xxl", "llm", "vae")
#: IG4.3: one bundled file holding every component (HiDream-O1), loaded by ``--model``
FLAG_MODEL = "model"
#: IG4.3 round 2: a JSON tokenizer (MOSS, Lens, LLaDA, Ming) and a text-embedding connector (P-H3, MiniMax-H3, LLaDA)
FLAG_TOKENIZER, FLAG_CONNECTORS = "tokenizer", "embeddings_connectors"
ENGINE_FLAGS = (FLAG_DIT, FLAG_CLIP_L, FLAG_CLIP_G, FLAG_T5XXL, FLAG_LLM, FLAG_VAE, FLAG_MODEL, FLAG_TOKENIZER,
                FLAG_CONNECTORS)
#: the flags that load a model's denoiser (a plan names one of them)
DENOISER_FLAGS = (FLAG_DIT, FLAG_MODEL)
#: the load-time quantization a DiT plan sets (``--type``, D-17)
Q8_0 = "q8_0"
#: q8_0: 32 elements in 34 bytes (a 16-bit scale and 32 int8 values)
Q8_0_BLOCK, Q8_0_BLOCK_BYTES = 32, 34
#: name fragments sd.cpp keeps at their stored type under ``--type`` (``tensor_should_be_converted``), with the
#: diffusers names of the same FLUX/MMDiT/Qwen in/out layers (the engine renames ``x_embedder`` to ``img_in``, ...)
KEEP_AT_LOAD = (
    "embedding", "embedder", "pos_embed", "img_in.", "txt_in.", "time_in.", "vector_in.", "guidance_in.",
    "final_layer.", "x_embedder.", "t_embedder.", "y_embedder.", "context_embedder.", "time_embed.", "label_emb.",
    "scale_shift_table", "time_text_embed.", "norm_out.",
)
#: top-level output projections a diffusers DiT names ``proj_out`` (sd.cpp's ``final_layer.linear``)
KEEP_AT_LOAD_PREFIX = ("proj_out.",)
KEEP_AT_LOAD_SUFFIX = (".bias", ".scale", ".weight_scale")
#: held bytes over parameters of a DiT or text encoder quantized at load, the largest over the vendor headers read
#: (FLUX.2 klein 1.071, Z-Image 1.069, Qwen Image 1.064, Qwen3-4B 1.0625, Qwen2.5-VL-7B 1.079): used where only the
#: parameter count is known (``facts_from_components`` without per-tensor figures), so it never counts low
Q8_0_HELD_PER_PARAM = 1.08
#: the same ratio where a component keeps a larger share at 16 bits, by engine flag and then (family, flag), from the
#: diffusers architectures (tests/diffusion_dit_synthetic.py): CLIP-L 1.353 and CLIP-G 1.149 (the token embedding is
#: kept), T5-XXL 1.0625, FLUX.1's DiT 1.067; SD3.5's DiT 1.156 (medium: a 384^2 positional table) and 1.078 (large)
Q8_0_HELD_PER_PARAM_BY_FLAG = {"clip_l": 1.36, "clip_g": 1.15, "t5xxl": 1.07}
Q8_0_HELD_PER_PARAM_BY_FAMILY = {("sd3", "diffusion_model"): 1.16}


def held_per_param(family: str, flag: Optional[str]) -> float:
    """The held-bytes-per-parameter ratio of a component quantized at load (q8_0), never low (constants above)."""
    return Q8_0_HELD_PER_PARAM_BY_FAMILY.get((family, flag or ""),
                                             Q8_0_HELD_PER_PARAM_BY_FLAG.get(flag or "", Q8_0_HELD_PER_PARAM))

#: the samplers and schedulers a caller may pick (CONTRACTS C13.2), as sd-server spells them
#: (``examples/common/options.h``). UNet families take the classic k-diffusion set (budsim's IG2 list).
UNET_SAMPLERS = ("euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "dpm++2mv2", "ipndm", "ipndm_v", "lcm",
                 "ddim_trailing", "tcd", "lms")
UNET_SCHEDULERS = ("discrete", "karras", "exponential", "ays", "gits", "sgm_uniform", "simple", "smoothstep", "lcm")
#: flow-matching DiTs: the samplers that take one denoiser evaluation per step and integrate a flow model correctly
#: (``src/runtime/denoiser.hpp``): Euler is the flow ODE's own step (``d = (x - denoised) / sigma`` is the velocity),
#: and Euler ancestral has a flow branch (``get_ancestral_step(..., is_flow_denoiser)``). Heun, DPM2 and DPM++ 2S a
#: are sound but run two evaluations per step, so the plan's per-step time would not cover them; the rest are not
#: checked on flow models.
FLOW_SAMPLERS = ("euler", "euler_a")
#: the engine picks a DiT's schedule itself (FLUX.1: resolution-shifted ``flux``; FLUX.2: ``flux2``; Z-Image, SD3.5,
#: Qwen Image: ``discrete`` with the flow shift), and a caller's choice can only drop that shift: none is offered
FLOW_SCHEDULERS: Tuple[str, ...] = ()


class FamilyError(ValueError):
    """The checkpoint is not one of the families the engine serves in IG1, or its files cannot be read."""


@dataclass(frozen=True)
class Component:
    name: str                      # the diffusers folder (``unet``, ``transformer``, ``text_encoder_2``, ``vae``)
    role: str                      # ``denoiser`` | ``text_encoder`` | ``vae``
    single_file_prefixes: Tuple[str, ...]   # where the component's tensors live in a single-file checkpoint
    #: the engine flag that loads the component on its own (C14.1); None for UNet families (``-m <dir>``)
    flag: Optional[str] = None


@dataclass(frozen=True)
class Family:
    name: str
    pipelines: Tuple[str, ...]     # model_index.json ``_class_name`` values that may be this family
    cross_attention_dim: int       # the UNet's context width: 768 sd1, 1024 sd2, 2048 sdxl (FRD §5.3)
    components: Tuple[Component, ...]
    vae_kind: str
    default_steps: int
    default_cfg: float
    base_size: int                 # the native square size, pixels per side
    cpu_ok: bool                   # D-12: offered on CPU only for few-step profiles
    #: C13.1: the deployment serves ``/v1/images/edits`` (sd-server's img2img + mask). Every UNet family does; the
    #: A1111 route slices the schedule by strength and keeps at least one step, so a 1-step profile edits too.
    #: No DiT family does yet: edits were not measured on them (IG3.0 may turn this on per family).
    edit_ok: bool = True
    #: IG3: a diffusion transformer loaded component by component (layout ``components``, C14.1)
    dit: bool = False
    #: the load-time quantization (``--type``, D-17); None keeps the stored types
    weight_type: Optional[str] = None
    #: the startup sampler (``--sampling-method``); None leaves the engine's default
    sampler: Optional[str] = None
    #: the flow shift the family runs with (``--flow-shift``; Qwen Image 3); None leaves the engine's
    flow_shift: Optional[float] = None
    #: C13.2: what a caller may pick
    samplers: Tuple[str, ...] = UNET_SAMPLERS
    schedulers: Tuple[str, ...] = UNET_SCHEDULERS
    #: the schedule the engine applies by itself (documentation; never sent)
    auto_scheduler: Optional[str] = None
    #: the smallest GPU, GB, a replica is planned on except at a streaming level that meets the target (Qwen Image)
    min_device_gb: Optional[float] = None
    #: a DiT family is served only through one of its admitted profiles (D-16); others are refused
    profile_required: bool = False
    #: names (repository ids) refused outright, with the reason: (pattern, reason)
    refuse: Tuple[Tuple[str, str], ...] = ()
    #: IG4.3: the engine's ``--model-args`` and ``--extra-sample-args`` (``key=value,...``) the family runs with
    #: (Chroma: ``chroma_use_dit_mask=false``; HiDream-O1 Dev: its noise scale); None sets neither
    model_args: Optional[str] = None
    sample_args: Optional[str] = None
    #: IG4.3 round 2: a named sigma schedule (``--sigmas``) and the noise generator (``--rng``) the family runs with
    #: (P-H3 and MiniMax-H3: their distilled schedules on the CPU generator, as the engine doc runs them)
    sigmas: Optional[str] = None
    rng: Optional[str] = None


_UNET = Component("unet", DENOISER, ("model.diffusion_model.",))
_VAE = Component("vae", VAE, ("first_stage_model.",))
_DIT = Component("transformer", DENOISER, (), FLAG_DIT)
_DIT_VAE = Component("vae", VAE, (), FLAG_VAE)
_FLUX1_DEV = ("FLUX.1-dev is served from its GGUF as the flux1dev family (leejet/FLUX.1-dev-gguf, IG4.3 round 2); "
              "its diffusers repository is not measured: add the GGUF, or deploy FLUX.1-schnell")


_LLM = Component("text_encoder", TEXT_ENCODER, (), FLAG_LLM)
_TOK = Component("tokenizer", TEXT_ENCODER, (), FLAG_TOKENIZER)
_CONN = Component("connectors", TEXT_ENCODER, (), FLAG_CONNECTORS)


def _dit_family(name: str, pipelines: Tuple[str, ...], encoders: Tuple[Component, ...], vae_kind: str,
                **kw) -> "Family":
    """A DiT family: GPU-only (IG3_RESULTS: no CPU run), no edits yet, q8_0 at load, Euler by default, a profile
    required. Steps, cfg and size are the profile's (``PROFILES``); the family's own are placeholders. ``components``
    replaces the DiT + encoders + VAE layout (HiDream-O1's one bundled file)."""
    components = kw.pop("components", None) or (_DIT,) + encoders + (() if vae_kind == VAE_NONE else (_DIT_VAE,))
    defaults = dict(sampler="euler", samplers=FLOW_SAMPLERS, schedulers=FLOW_SCHEDULERS, weight_type=Q8_0)
    defaults.update({k: kw.pop(k) for k in list(kw) if k in defaults})
    return Family(
        name, pipelines, 0, components, vae_kind, default_steps=0, default_cfg=1.0,
        base_size=1024, cpu_ok=False, edit_ok=False, dit=True, profile_required=True,
        **defaults, **kw,
    )

FAMILIES: Dict[str, Family] = {
    "sd1": Family(
        "sd1", ("StableDiffusionPipeline",), 768,
        (_UNET, Component("text_encoder", TEXT_ENCODER, ("cond_stage_model.",)), _VAE),
        VAE_SD4, default_steps=20, default_cfg=7.0, base_size=512, cpu_ok=False,
    ),
    "sd2": Family(
        "sd2", ("StableDiffusionPipeline",), 1024,
        (_UNET, Component("text_encoder", TEXT_ENCODER, ("cond_stage_model.",)), _VAE),
        VAE_SD4, default_steps=20, default_cfg=7.0, base_size=768, cpu_ok=False,
    ),
    "sdxl": Family(
        "sdxl", ("StableDiffusionXLPipeline",), 2048,
        (
            _UNET,
            Component("text_encoder", TEXT_ENCODER, ("conditioner.embedders.0.", "cond_stage_model.transformer.")),
            Component("text_encoder_2", TEXT_ENCODER, ("conditioner.embedders.1.", "cond_stage_model.1.")),
            _VAE,
        ),
        VAE_SD4, default_steps=20, default_cfg=7.0, base_size=1024, cpu_ok=False,
    ),
    # IG3 (D-16): the diffusion transformers, each component by its engine flag (IG3_RESULTS "Args that work")
    "flux1": _dit_family(
        "flux1", ("FluxPipeline",),
        (Component("text_encoder", TEXT_ENCODER, (), FLAG_CLIP_L),
         Component("text_encoder_2", TEXT_ENCODER, (), FLAG_T5XXL)),
        VAE_FLUX16, auto_scheduler="flux",
        refuse=((r"flux\.?1[-_.]?dev", _FLUX1_DEV),),
    ),
    # IG4.3 round 2: FLUX.1-dev from its GGUF (``guidance_in`` tells it from schnell); non-commercial licence, shown
    "flux1dev": _dit_family(
        "flux1dev", (),
        (Component("text_encoder", TEXT_ENCODER, (), FLAG_CLIP_L),
         Component("text_encoder_2", TEXT_ENCODER, (), FLAG_T5XXL)),
        VAE_FLUX16, auto_scheduler="flux",
    ),
    "flux2": _dit_family(
        "flux2", ("Flux2KleinPipeline",), (Component("text_encoder", TEXT_ENCODER, (), FLAG_LLM),),
        VAE_FLUX2, auto_scheduler="flux2",
    ),
    "zimage": _dit_family(
        "zimage", ("ZImagePipeline",), (Component("text_encoder", TEXT_ENCODER, (), FLAG_LLM),),
        VAE_FLUX16, auto_scheduler="discrete",
    ),
    "qwenimage": _dit_family(
        "qwenimage", ("QwenImagePipeline",), (Component("text_encoder", TEXT_ENCODER, (), FLAG_LLM),),
        VAE_WAN, auto_scheduler="discrete", flow_shift=3.0, min_device_gb=24.0,
    ),
    "sd3": _dit_family(
        "sd3", ("StableDiffusion3Pipeline",),
        (Component("text_encoder", TEXT_ENCODER, (), FLAG_CLIP_L),
         Component("text_encoder_2", TEXT_ENCODER, (), FLAG_CLIP_G),
         Component("text_encoder_3", TEXT_ENCODER, (), FLAG_T5XXL)),
        VAE_FLUX16, auto_scheduler="discrete",
        refuse=((r"turbo",
                 "SD3.5 Large Turbo is not an admitted IG3 profile (spec 035 D-16: SD3.5 medium and large)"),),
    ),
    # IG4.3 (FR-IG-22; spikes/sdcpp/IG43_RESULTS.md "Args that work"): each measured on the L40S, the RTX 3060 and
    # (PixArt, ERNIE) the Xeon 6767P before a plan may use it. PixArt-Sigma: a T5-XXL encoder and SDXL's 4-channel
    # VAE, an EPS model that Euler samples on the engine's discrete schedule
    "pixart": _dit_family(
        "pixart", ("PixArtSigmaPipeline",), (Component("text_encoder", TEXT_ENCODER, (), FLAG_T5XXL),),
        VAE_SD4, auto_scheduler="discrete",
    ),
    # LongCat Image: FLUX.1's layout on Qwen2.5-VL-7B states, run at the model card's flow shift 3
    "longcat": _dit_family(
        "longcat", ("LongCatImagePipeline",), (Component("text_encoder", TEXT_ENCODER, (), FLAG_LLM),),
        VAE_FLUX16, auto_scheduler="discrete", flow_shift=3.0,
    ),
    # ERNIE-Image: Ministral 3 3B and the FLUX.2 VAE
    "ernie": _dit_family(
        "ernie", ("ErnieImagePipeline",), (Component("text_encoder", TEXT_ENCODER, (), FLAG_LLM),),
        VAE_FLUX2, auto_scheduler="discrete",
    ),
    # Chroma: FLUX.1-schnell derived, T5-XXL alone. sd.cpp's DiT mask is off, as the engine doc runs it: with it the
    # padded T5 tokens are masked out and the images lose detail
    "chroma": _dit_family(
        "chroma", ("ChromaPipeline",), (Component("text_encoder", TEXT_ENCODER, (), FLAG_T5XXL),),
        VAE_FLUX16, auto_scheduler="discrete", model_args="chroma_use_dit_mask=false",
    ),
    # Boogu Image Base: Qwen3-VL-8B and the FLUX.1 VAE. Its Turbo and Edit variants were not measured
    "boogu": _dit_family(
        "boogu", ("BooguImagePipeline",), (Component("text_encoder", TEXT_ENCODER, (), FLAG_LLM),),
        VAE_FLUX16, auto_scheduler="discrete",
        refuse=((r"turbo|edit", "Boogu Image Turbo and Edit are not measured IG4.3 profiles: Boogu Image Base is"),),
    ),
    # HiDream-O1 Dev: one GGUF holding the DiT, its language model and a pixel-space decoder (--model), sampled with
    # LCM at the engine doc's noise scale; there is no VAE and no diffusers pipeline
    "hidream": _dit_family(
        "hidream", (), (), VAE_NONE, components=(Component("transformer", DENOISER, (), FLAG_MODEL),),
        sampler="lcm", samplers=("lcm",), auto_scheduler="discrete",
        sample_args="noise_scale_start=7.5,noise_scale_end=7.5,noise_clip_std=2.5",
    ),
    # IG4.3 round 2 (owner 2026-12-18; spikes/sdcpp/IG43_RESULTS.md "Round 2"): each as the engine doc runs it, on the
    # files the bench measured. ``sampler=None`` where the doc leaves the engine's default
    "ovis": _dit_family("ovis", (), (_LLM,), VAE_FLUX16, sampler=None, auto_scheduler="discrete"),
    "qwenimage21": _dit_family("qwenimage21", (), (_LLM,), VAE_QWEN21, auto_scheduler="discrete"),
    "krea2": _dit_family("krea2", (), (_LLM,), VAE_WAN, sampler=None, auto_scheduler="discrete"),
    # SD3.5 Large as one fp8 file bundling its MMDiT, VAE and three text encoders (Comfy-Org), loaded by --model
    "sd35": _dit_family("sd35", (), (), VAE_FLUX16, components=(Component("transformer", DENOISER, (), FLAG_MODEL),),
                        auto_scheduler="discrete"),
    "flux3": _dit_family("flux3", (), (_LLM,), VAE_FLUX2, auto_scheduler="flux2"),
    "moss": _dit_family("moss", (), (_LLM, _TOK), VAE_FLUX2, sampler=None, auto_scheduler="discrete"),
    "fibo2": _dit_family("fibo2", (), (_LLM,), VAE_FLUX2, auto_scheduler="discrete"),
    "lens": _dit_family("lens", (), (_LLM, _TOK), VAE_FLUX2, sampler=None, auto_scheduler="discrete",
                        weight_type=None),
    # pixel-space models: no VAE
    "radiance": _dit_family("radiance", (), (Component("text_encoder", TEXT_ENCODER, (), FLAG_T5XXL),), VAE_NONE,
                            auto_scheduler="discrete"),
    "l2p": _dit_family("l2p", (), (_LLM,), VAE_NONE, auto_scheduler="discrete", weight_type="bf16"),
    "minit2i": _dit_family("minit2i", (), (Component("text_encoder", TEXT_ENCODER, (), FLAG_T5XXL),), VAE_NONE,
                           auto_scheduler="discrete", weight_type=None),
    "ph3": _dit_family("ph3", (), (_LLM, _CONN), VAE_PH3, auto_scheduler="discrete", sigmas="p-h3-image", rng="cpu"),
    "minimaxh3": _dit_family("minimaxh3", (), (_LLM, _CONN), VAE_MINIMAX, auto_scheduler="discrete",
                             sigmas="minimax-h3-image", rng="cpu"),
    "anima": _dit_family("anima", (), (_LLM,), VAE_WAN, auto_scheduler="discrete", weight_type=None),
    "mage": _dit_family("mage", (), (_LLM,), VAE_MAGE, sampler=None, auto_scheduler="discrete"),
    "ideogram4": _dit_family("ideogram4", (), (_LLM,), VAE_FLUX2, sampler=None, auto_scheduler="discrete"),
    "llada": _dit_family("llada", (), (_LLM, _TOK, _CONN), VAE_FLUX2, sampler=None, auto_scheduler="discrete"),
    "ming": _dit_family("ming", (), (_LLM, _TOK), VAE_WAN, auto_scheduler="discrete"),
    "iris": _dit_family("iris", (), (_LLM,), VAE_NONE, sampler=None, auto_scheduler="discrete", weight_type=None),
    "nucleus": _dit_family("nucleus", (), (_LLM,), VAE_WAN, auto_scheduler="discrete"),
}

#: the DiT families (layout ``components``)
DIT_FAMILIES = tuple(k for k, f in FAMILIES.items() if f.dit)


@dataclass(frozen=True)
class Profile:
    """A few-step variant's startup defaults (D-5) and its CPU eligibility (D-12), laid over its family's."""
    name: str
    families: Tuple[str, ...]
    pattern: str                   # matched against the repository id or file name, case-insensitively
    default_steps: int
    default_cfg: float
    base_size: int
    cpu_ok: bool
    edit_ok: bool = True           # C13.1 (see ``Family.edit_ok``)
    #: the calibration's family key where it differs from the family (SD3.5 medium and large time apart)
    calibration_family: str = ""
    #: without a name match, the profile still applies to a denoiser of this many parameters (lo, hi); None: never
    params_range: Optional[Tuple[int, int]] = None


#: SD-Turbo and SDXL-Turbo are distilled to one step without guidance; LCM to four. These are the CPU models (D-12).
#: IG3: the admitted DiT profiles (spikes/sdcpp/IG3_RESULTS.md "Recommended family profiles", D-16). Every default size
#: is 1024^2, a multiple of 64 (D-7): Qwen Image's native 1328^2 is not, so it stays a calibration point only.
PROFILES: Dict[str, Profile] = {
    "sd-turbo": Profile("sd-turbo", ("sd2",), r"(^|[^a-z])sd[-_]?turbo", 1, 1.0, 512, True),
    "sdxl-turbo": Profile("sdxl-turbo", ("sdxl",), r"sd[-_]?xl[-_]?turbo", 1, 1.0, 512, True),
    "lcm": Profile("lcm", ("sd1", "sdxl"), r"(^|[^a-z])lcm([^a-z]|$)", 4, 1.0, 0, True),
    # D-18: four steps, measured on a Xeon 6767P from the diffusers repository, so offered on CPUs like SD-Turbo (D-12)
    "flux1-schnell": Profile("flux1-schnell", ("flux1",), r"schnell", 4, 1.0, 1024, True, edit_ok=False),
    # IG4.2: both measured on the Xeon 6767P from their GGUF files (klein 4B q8_0: 46 s at 512^2, 162 s at 1024^2 on
    # 32 threads; Z-Image-Turbo q8_0: 88 s / 358 s, q4_K: 42 s / 183 s), so offered on CPUs (D-12)
    "flux2-klein-4b": Profile("flux2-klein-4b", ("flux2",), r"klein[-_]?4b", 4, 1.0, 1024, True, edit_ok=False,
                              params_range=(0, 5_000_000_000)),
    "z-image-turbo": Profile("z-image-turbo", ("zimage",), r"z[-_]?image[-_]?turbo", 8, 1.0, 1024, True,
                             edit_ok=False),
    # the model card's 50 steps at cfg 4 take ~68 s per 1024^2 image on an L40S; 20 at 2.5 is the measured profile
    "qwen-image": Profile("qwen-image", ("qwenimage",), r"qwen[-_]?image", 20, 2.5, 1024, False, edit_ok=False,
                          params_range=(0, 10**12)),
    "sd35-medium": Profile("sd35-medium", ("sd3",), r"3\.?5[-_]?medium", 40, 4.5, 1024, False, edit_ok=False,
                           calibration_family="sd3-medium", params_range=(0, 5_000_000_000)),
    # cfg 3.5 is the model card's (D-16): the sd.cpp doc's 4.5 over-saturates
    "sd35-large": Profile("sd35-large", ("sd3",), r"3\.?5[-_]?large", 28, 3.5, 1024, False, edit_ok=False,
                          calibration_family="sd3-large", params_range=(5_000_000_000, 10**12)),
    # IG4.3 (IG43_RESULTS "Recommended family profiles"). PixArt-Sigma and ERNIE-Image Turbo were measured on the Xeon
    # 6767P (q8_0, 32 threads, 1024^2: 294 s and 464 s, beside Z-Image-Turbo's 358 s), so offered on CPUs (D-12)
    "pixart-sigma": Profile("pixart-sigma", ("pixart",), r"pixart[-_]?sigma", 20, 4.5, 1024, True, edit_ok=False,
                            params_range=(0, 10**12)),
    "ernie-image-turbo": Profile("ernie-image-turbo", ("ernie",), r"ernie[-_]?image[-_]?turbo", 8, 1.0, 1024, True,
                                 edit_ok=False),
    "longcat-image": Profile("longcat-image", ("longcat",), r"longcat", 20, 5.0, 1024, False, edit_ok=False,
                             params_range=(0, 10**12)),
    "chroma1-hd": Profile("chroma1-hd", ("chroma",), r"chroma", 20, 4.0, 1024, False, edit_ok=False,
                          params_range=(0, 10**12)),
    "boogu-image-base": Profile("boogu-image-base", ("boogu",), r"boogu", 20, 7.0, 1024, False, edit_ok=False,
                                params_range=(0, 10**12)),
    "hidream-o1-dev": Profile("hidream-o1-dev", ("hidream",), r"hidream[-_]?o1", 28, 1.0, 1024, False,
                              edit_ok=False),
    # IG4.3 round 2 (IG43_RESULTS "Round 2"): each family's engine-doc steps and cfg, the measured profile. One profile
    # per family, so any denoiser size matches it (params_range)
    **{name: Profile(name, (fam,), pattern, steps, cfg, size, False, edit_ok=False, params_range=(0, 10**13))
       for name, fam, pattern, steps, cfg, size in (
           ("ovis-image", "ovis", r"ovis", 20, 5.0, 1024),
           ("qwen-image-2.1", "qwenimage21", r"qwen[-_]?image[-_]?2\.?1", 20, 6.0, 1024),
           ("krea-2-turbo", "krea2", r"krea", 8, 1.0, 1024),
           ("flux1-dev", "flux1dev", r"flux", 20, 1.0, 1024),
           ("sd35-large-fp8", "sd35", r"3\.?5", 28, 3.5, 1024),
           ("flux3-klein", "flux3", r"flux", 16, 1.0, 1024),
           ("moss-image", "moss", r"moss", 20, 3.0, 1024),
           ("fibo-2", "fibo2", r"fibo", 20, 5.0, 1024),
           ("lens-turbo", "lens", r"lens", 4, 1.0, 1024),
           ("chroma1-radiance", "radiance", r"radiance", 20, 4.0, 1024),
           ("z-image-l2p", "l2p", r"l2p", 30, 2.0, 1024),
           ("minit2i", "minit2i", r"minit2i", 100, 6.0, 512),
           ("p-h3-image", "ph3", r"p[-_]?h3", 8, 1.0, 1024),
           ("minimax-h3-image", "minimaxh3", r"minimax", 6, 1.0, 1024),
           ("anima", "anima", r"anima", 20, 6.0, 1024),
           ("mage-flow-turbo", "mage", r"mage", 4, 1.0, 1024),
           ("ideogram-4.6", "ideogram4", r"ideogram", 12, 1.0, 1024),
           ("llada-image-turbo", "llada", r"llada", 4, 1.0, 1024),
           ("ming-image", "ming", r"ming", 12, 1.0, 1024),
           ("iris-3b", "iris", r"iris", 20, 3.0, 1024),
           # Nucleus' native size is 768^2 (its model card)
           ("nucleus-image", "nucleus", r"nucleus", 24, 4.5, 768),
       )},
}

#: calibration family -> family, where a profile times apart from its family
CALIBRATION_FAMILIES: Dict[str, str] = {
    p.calibration_family: p.families[0] for p in PROFILES.values() if p.calibration_family
}


def base_family(name: str) -> str:
    """The family a calibration family belongs to (``sd3-large`` -> ``sd3``; ``sd1`` -> ``sd1``)."""
    return CALIBRATION_FAMILIES.get(name, name)


def is_dit(name: str) -> bool:
    """Whether a family or calibration family is a diffusion transformer."""
    fam = FAMILIES.get(base_family(name))
    return bool(fam and fam.dit)


@dataclass(frozen=True)
class ComponentFacts:
    name: str
    role: str
    params: int                    # parameters (floating tensors only)
    bytes: int                     # bytes the engine holds for them (module docstring), after any load quantization
    dtype: str                     # the dominant held type (``f16``, ``q8_0``, ``f32``)
    #: the engine flag that loads it (C14.1) and its file relative to the model directory (a shard index if sharded)
    flag: Optional[str] = None
    file: Optional[str] = None
    #: bytes on disk (all shards), and the stored bytes of the tensors the engine quantizes at load
    stored_bytes: int = 0
    converted_bytes: int = 0


@dataclass(frozen=True)
class DiffusionFacts:
    family: str
    components: Tuple[ComponentFacts, ...]
    profile: str = ""              # ``sd-turbo``, ``sdxl-turbo``, ``lcm`` or "" for the family's own defaults
    default_steps: int = 20
    default_cfg: float = 7.0
    base_size: int = 512
    cpu_ok: bool = False
    #: C13.1: the profile serves edits; its replicas are sized with the edit inputs' VRAM (``memory.levels``)
    edit_ok: bool = False
    vae_kind: str = VAE_SD4
    source: str = ""               # the directory or file the facts were read from
    notes: Tuple[str, ...] = field(default_factory=tuple)
    #: IG3 (C14): the calibration family (``sd3-medium``), the load quantization, the startup sampler and flow shift
    calibration_family: str = ""
    weight_type: Optional[str] = None
    sampler: Optional[str] = None
    flow_shift: Optional[float] = None
    #: C13.2: what a caller may pick (empty: nothing)
    samplers: Tuple[str, ...] = ()
    schedulers: Tuple[str, ...] = ()
    #: IG4.3: the engine's ``--model-args`` and ``--extra-sample-args`` (``Family.model_args``)
    model_args: Optional[str] = None
    sample_args: Optional[str] = None
    #: IG4.3 round 2: ``--sigmas`` and ``--rng`` (``Family.sigmas``)
    sigmas: Optional[str] = None
    rng: Optional[str] = None

    @property
    def family_spec(self) -> "Family":
        return FAMILIES[self.family]

    @property
    def dit(self) -> bool:
        return self.family in FAMILIES and FAMILIES[self.family].dit

    @property
    def time_family(self) -> str:
        """The family the calibration times and buffers are keyed by (``sd3-medium``; else the family)."""
        return self.calibration_family or self.family

    @property
    def layout(self) -> Optional[str]:
        """C14.1: ``components`` for a DiT (each component by its flag); None where budsim reads C2's layout."""
        return "components" if self.dit else None

    @property
    def engine_components(self) -> Dict[str, str]:
        """C14.1 ``components``: {engine flag: file} for the components whose file is known."""
        return {c.flag: c.file for c in self.components if c.flag and c.file}

    @property
    def stored_bytes(self) -> int:
        return sum(c.stored_bytes for c in self.components)

    @property
    def converted_bytes(self) -> int:
        return sum(c.converted_bytes for c in self.components)

    @property
    def precision(self) -> str:
        """The denoiser's stored type: the calibration key's precision (``f16``, ``q8_0``)."""
        for c in self.components:
            if c.role == DENOISER:
                return c.dtype
        return "f16"

    @property
    def params(self) -> int:
        return sum(c.params for c in self.components)

    @property
    def weight_bytes(self) -> int:
        return sum(c.bytes for c in self.components)

    @property
    def weights_mib(self) -> float:
        return self.weight_bytes / MIB

    def stage_weights_mib(self, stage: str) -> float:
        """The weights a stage runs on, MiB: the text encoders, the denoiser or the VAE."""
        return sum(c.bytes for c in self.components if _STAGE_OF_ROLE.get(c.role) == stage) / MIB

    def component_mib(self) -> Dict[str, float]:
        return {c.name: c.bytes / MIB for c in self.components}


# --------------------------------------------------------------------------------------------------------------------
# Header readers
# --------------------------------------------------------------------------------------------------------------------

#: safetensors dtypes: (bytes stored, bytes the engine holds; 0 = not a weight)
_ST_DTYPES = {
    "F64": (8, 2), "F32": (4, 2), "F16": (2, 2), "BF16": (2, 2),
    "F8_E4M3": (1, 1), "F8_E5M2": (1, 1),
    "I64": (8, 0), "I32": (4, 0), "I16": (2, 0), "I8": (1, 1), "U8": (1, 0), "BOOL": (1, 0),
}

#: GGUF tensor types: id -> (name, elements per block, bytes per block, a weight?)
_GGUF_TYPES = {
    0: ("f32", 1, 4, True), 1: ("f16", 1, 2, True), 2: ("q4_0", 32, 18, True), 3: ("q4_1", 32, 20, True),
    6: ("q5_0", 32, 22, True), 7: ("q5_1", 32, 24, True), 8: ("q8_0", 32, 34, True), 9: ("q8_1", 32, 36, True),
    10: ("q2_k", 256, 84, True), 11: ("q3_k", 256, 110, True), 12: ("q4_k", 256, 144, True),
    13: ("q5_k", 256, 176, True), 14: ("q6_k", 256, 210, True), 15: ("q8_k", 256, 292, True),
    16: ("iq2_xxs", 256, 66, True), 17: ("iq2_xs", 256, 74, True), 18: ("iq3_xxs", 256, 98, True),
    19: ("iq1_s", 256, 50, True), 20: ("iq4_nl", 32, 18, True), 21: ("iq3_s", 256, 110, True),
    22: ("iq2_s", 256, 82, True), 23: ("iq4_xs", 256, 136, True), 24: ("i8", 1, 1, False),
    25: ("i16", 1, 2, False), 26: ("i32", 1, 4, False), 27: ("i64", 1, 8, False), 28: ("f64", 1, 8, True),
    29: ("iq1_m", 256, 56, True), 30: ("bf16", 1, 2, True), 34: ("tq1_0", 256, 54, True),
    35: ("tq2_0", 256, 66, True), 39: ("mxfp4", 32, 17, True),
}


_FLOAT_TYPES = {"f64", "f32", "f16", "bf16"}


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: Tuple[int, ...]         # row-major, as torch reports it (GGUF's dims are reversed into this order)
    dtype: str                     # lower-case: ``f16``, ``f32``, ``q8_0``, ``i64``
    held_bytes: int                # what the engine holds (0 for a non-weight)

    @property
    def numel(self) -> int:
        return int(math.prod(self.shape)) if self.shape else 1


def read_safetensors_header(path: str) -> List[Tensor]:
    """The tensors of a safetensors file, from its header alone."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise FamilyError(f"{path}: not a safetensors file (shorter than its length prefix)")
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > 256 * MIB:
            raise FamilyError(f"{path}: implausible safetensors header length {n}")
        body = f.read(n)
    if len(body) < n:
        raise FamilyError(f"{path}: the safetensors header is truncated")
    table = json.loads(body.decode("utf-8"))
    out = []
    for name, info in table.items():
        if name == "__metadata__":
            continue
        dtype = str(info.get("dtype") or "").upper()
        if dtype not in _ST_DTYPES:
            raise FamilyError(f"{path}: tensor {name} has unknown dtype {dtype}")
        shape = tuple(int(d) for d in info.get("shape") or ())
        numel = int(math.prod(shape)) if shape else 1
        out.append(Tensor(name, shape, dtype.lower(), numel * _ST_DTYPES[dtype][1]))
    return out


def read_gguf_header(path: str) -> List[Tensor]:
    """The tensors of a GGUF file (versions 2 and 3), from its key/value table and tensor infos."""
    with open(path, "rb") as f:
        reader = _GgufReader(f)
        return reader.tensors(path)


class _GgufReader:
    _SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def __init__(self, f):
        self.f = f

    def _read(self, n: int) -> bytes:
        data = self.f.read(n)
        if len(data) < n:
            raise FamilyError("the GGUF header is truncated")
        return data

    def _u32(self) -> int:
        return struct.unpack("<I", self._read(4))[0]

    def _u64(self) -> int:
        return struct.unpack("<Q", self._read(8))[0]

    def _string(self) -> str:
        return self._read(self._u64()).decode("utf-8", errors="replace")

    def _skip_value(self, kind: int) -> None:
        if kind == 8:
            self._string()
        elif kind == 9:
            inner, count = self._u32(), self._u64()
            if inner in self._SCALAR:
                self._read(self._SCALAR[inner] * count)
            else:
                for _ in range(count):
                    self._skip_value(inner)
        elif kind in self._SCALAR:
            self._read(self._SCALAR[kind])
        else:
            raise FamilyError(f"unknown GGUF value type {kind}")

    def tensors(self, path: str) -> List[Tensor]:
        if self._read(4) != b"GGUF":
            raise FamilyError(f"{path}: not a GGUF file")
        version = self._u32()
        if version < 2:
            raise FamilyError(f"{path}: GGUF version {version} is not supported")
        n_tensors, n_kv = self._u64(), self._u64()
        for _ in range(n_kv):
            self._string()
            self._skip_value(self._u32())
        out = []
        for _ in range(n_tensors):
            name = self._string()
            dims = [self._u64() for _ in range(self._u32())]
            kind = self._u32()
            self._u64()                                   # offset in the data section
            if kind not in _GGUF_TYPES:
                raise FamilyError(f"{path}: tensor {name} has unknown GGUF type {kind}")
            tname, per_block, block_bytes, weight = _GGUF_TYPES[kind]
            numel = int(math.prod(dims)) if dims else 1
            held = (numel // per_block) * block_bytes if weight else 0
            out.append(Tensor(name, tuple(reversed(dims)), tname, held))
        return out


def read_header(path: str) -> List[Tensor]:
    if path.lower().endswith(".gguf"):
        return read_gguf_header(path)
    return read_safetensors_header(path)


# --------------------------------------------------------------------------------------------------------------------
# Detection and facts
# --------------------------------------------------------------------------------------------------------------------

def _full_f32(tensors: Iterable[Tensor]) -> List[Tensor]:
    """The tensors with float32/float64 weights held at 4 bytes (a checkpoint stored in fp32; module docstring)."""
    return [replace(t, held_bytes=t.numel * 4) if t.held_bytes and t.dtype in ("f32", "f64") else t for t in tensors]


def stored_bytes(t: Tensor) -> int:
    """The bytes a safetensors tensor takes on disk."""
    size = _ST_DTYPES.get(t.dtype.upper(), (0, 0))[0]
    return t.numel * size


def converts_at_load(t: Tensor, weight_type: Optional[str]) -> bool:
    """Whether sd.cpp quantizes the tensor to ``weight_type`` at load (``tensor_should_be_converted``, module
    docstring): a floating tensor whose innermost dimension is a multiple of the block, with more than one row, that is
    no bias or scale and none of the layers the engine keeps."""
    if not weight_type or t.held_bytes <= 0 or not t.shape or t.dtype not in _FLOAT_TYPES:
        return False
    if weight_type != Q8_0:
        raise FamilyError(f"load quantization {weight_type} is not modelled (only {Q8_0})")
    inner = t.shape[-1]
    if inner % Q8_0_BLOCK or t.numel == inner:
        return False
    name = t.name
    if name.endswith(KEEP_AT_LOAD_SUFFIX) or name.startswith(KEEP_AT_LOAD_PREFIX):
        return False
    return not any(k in name for k in KEEP_AT_LOAD)


def held_at_load(tensors: Iterable[Tensor], role: str, weight_type: Optional[str]) -> Tuple[List[Tensor], int, int]:
    """(the tensors as the engine holds them after ``--type weight_type``, their stored bytes, the stored bytes of
    those it converted). A converted tensor takes 34 bytes per 32 elements; the rest keep their stored bytes, a VAE's
    float32 at 16 bits (module docstring)."""
    out, stored, converted = [], 0, 0
    for t in tensors:
        if t.held_bytes <= 0:
            out.append(t)
            continue
        on_disk = stored_bytes(t) or t.held_bytes
        stored += on_disk
        if converts_at_load(t, weight_type):
            converted += on_disk
            out.append(replace(t, dtype=Q8_0, held_bytes=t.numel // Q8_0_BLOCK * Q8_0_BLOCK_BYTES))
        elif t.dtype in ("f32", "f64"):
            out.append(replace(t, held_bytes=t.numel * (2 if role == VAE else 4)))
        else:
            out.append(replace(t, held_bytes=on_disk))
    return out, stored, converted


def _component_facts(
    name: str, role: str, tensors: Iterable[Tensor], *, f32_at_16_bits: bool = False,
) -> ComponentFacts:
    """``f32_at_16_bits`` counts fp32 tensors at 16 bits as read; otherwise only a VAE's are (module docstring)."""
    tensors = list(tensors)
    if not f32_at_16_bits and role != VAE:
        stored = _component_facts(name, role, tensors, f32_at_16_bits=True)
        if stored.dtype in ("f32", "f64"):
            tensors = _full_f32(tensors)
    weights = [t for t in tensors if t.held_bytes > 0]
    by_type: Dict[str, int] = {}
    for t in weights:
        if len(t.shape) >= 2:                              # the matrices decide the type, not norms and biases
            by_type[t.dtype] = by_type.get(t.dtype, 0) + t.held_bytes
    # a quantized file names its quantization even where the convolutions stay f16 (sd_turbo-f16-q8_0.gguf: 1,124 MiB
    # of f16 convolutions, 278 MiB of q8_0 linears)
    quantized = {k: v for k, v in by_type.items() if k not in _FLOAT_TYPES}
    pick = quantized or by_type
    dtype = max(pick, key=pick.get) if pick else (weights[0].dtype if weights else "f16")
    return ComponentFacts(name, role, sum(t.numel for t in weights), sum(t.held_bytes for t in weights), dtype)


def _context_dim(tensors: Iterable[Tensor], prefix: str = "") -> Optional[int]:
    """The UNet's cross-attention context width, from any ``attn2.to_k.weight`` (its input width)."""
    for t in tensors:
        if t.name.startswith(prefix) and t.name.endswith(CONTEXT_SIGNATURE) and len(t.shape) == 2:
            return int(t.shape[1])
    return None


def _family_from_context(dim: Optional[int], where: str) -> str:
    for fam in FAMILIES.values():
        if fam.cross_attention_dim == dim:
            return fam.name
    raise FamilyError(f"{where}: a UNet with cross-attention width {dim} is not SD1.x, SD2.x or SDXL")


#: the tensor-name prefixes sd.cpp's ``model_loader.cpp`` (``get_sd_version``) reads as SDXL; a UNet's family
#: otherwise follows its context width, read from ``attn2.to_k.weight`` (``unet.hpp``), as the engine reads it
SDXL_SIGNATURES = ("conditioner.embedders.1.", "model.diffusion_model.label_emb.0.0.",
                   "model.diffusion_model.add_embedding.")
CONTEXT_SIGNATURE = "attn2.to_k.weight"


def detect_single_file(tensors: Iterable[Tensor], where: str = "the checkpoint") -> str:
    """The family of a single-file checkpoint from its tensor names, the signature sd.cpp itself reads
    (``model.cpp`` ``get_sd_version``): SDXL's second text encoder, else the UNet's context width."""
    tensors = list(tensors)
    names = [t.name for t in tensors]
    if not any(n.startswith("model.diffusion_model.") for n in names):
        raise FamilyError(f"{where}: no UNet (model.diffusion_model.*): not a UNet-family checkpoint")
    # SDXL: a second text encoder, or (a standalone UNet) its added text/time embedding (``model_loader.cpp``)
    if any(n.startswith(SDXL_SIGNATURES) for n in names):
        return "sdxl"
    return _family_from_context(_context_dim(tensors, "model.diffusion_model."), where)


def detect(path: str) -> str:
    """``sd1`` | ``sd2`` | ``sdxl`` for a diffusers directory or a single file; raises ``FamilyError`` otherwise."""
    if os.path.isdir(path):
        index_path = os.path.join(path, "model_index.json")
        if not os.path.isfile(index_path):
            raise FamilyError(f"{path}: no model_index.json, so not a diffusers repository")
        with open(index_path) as f:
            cls = str(json.load(f).get("_class_name") or "")
        matches = [fam for fam in FAMILIES.values() if cls in fam.pipelines]
        if not matches:
            raise FamilyError(f"{path}: pipeline {cls or '(none)'} is not one Bud serves on sd-server")
        if len(matches) == 1:
            return matches[0].name
        unet_cfg = os.path.join(path, "unet", "config.json")
        if not os.path.isfile(unet_cfg):
            raise FamilyError(f"{path}: {cls} needs unet/config.json to tell SD1.x from SD2.x")
        with open(unet_cfg) as f:
            dim = json.load(f).get("cross_attention_dim")
        return _family_from_context(int(dim) if dim else None, path)
    return detect_single_file(read_header(path), path)


def _weight_file(folder: str) -> Optional[str]:
    """The component file the registry keeps (FRD §5.3): ``*.fp16.safetensors``, else ``*.safetensors``."""
    if not os.path.isdir(folder):
        return None
    names = sorted(os.listdir(folder))
    for suffix in (".fp16.safetensors", ".safetensors"):
        found = [n for n in names if n.endswith(suffix)]
        if suffix == ".safetensors":
            found = [n for n in found if not n.endswith(".fp16.safetensors")]
        if found:
            return os.path.join(folder, found[0])
    return None


def profile_for(
    family: str, name: str = "", profile: Optional[str] = None, params: Optional[int] = None,
) -> Optional[Profile]:
    """The profile named, else the one the repository id or file name matches, else (a DiT) the one whose denoiser
    size ``params`` falls in (SD3.5 medium against large; FLUX.2 klein 4B)."""
    if profile:
        if profile not in PROFILES:
            raise FamilyError(f"unknown profile '{profile}': one of {', '.join(PROFILES)}")
        if family not in PROFILES[profile].families:
            raise FamilyError(f"profile '{profile}' is not a {family} profile")
        return PROFILES[profile]
    lowered = name.lower()
    for p in PROFILES.values():
        if family in p.families and re.search(p.pattern, lowered):
            return p
    if params:
        for p in PROFILES.values():
            if family in p.families and p.params_range and p.params_range[0] <= params < p.params_range[1]:
                return p
    return None


def refusal(family: str, name: str = "", transformer_config: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """Why a model of an IG3 family is not admitted (D-16), or None: a refused name (FLUX.1-dev, SD3.5 Large Turbo),
    or a FLUX.1 transformer with a guidance embedding, which is FLUX.1-dev's (schnell is distilled without one)."""
    fam = FAMILIES.get(family)
    if fam is None:
        return None
    lowered = (name or "").lower()
    for pattern, why in fam.refuse:
        if re.search(pattern, lowered):
            return why
    if family == "flux1" and (transformer_config or {}).get("guidance_embeds"):
        return _FLUX1_DEV + " (its transformer config has guidance_embeds: true)"
    return None


def _denoiser_params(facts: DiffusionFacts) -> int:
    return sum(c.params for c in facts.components if c.role == DENOISER)


def _with_defaults(facts: DiffusionFacts, name: str, profile: Optional[str]) -> DiffusionFacts:
    fam = FAMILIES[facts.family]
    p = profile_for(facts.family, name or facts.source, profile, _denoiser_params(facts) if fam.dit else None)
    # IG4.2 (D-20): a denoiser stored quantized (GGUF) loads as it is, so no --type
    den = [c for c in facts.components if c.role == DENOISER]
    stored_q = fam.dit and bool(den) and den[0].dtype not in _FLOAT_TYPES and den[0].converted_bytes == 0
    ig3 = dict(weight_type=None if stored_q else fam.weight_type, sampler=fam.sampler, flow_shift=fam.flow_shift,
               samplers=tuple(fam.samplers), schedulers=tuple(fam.schedulers), model_args=fam.model_args,
               sample_args=fam.sample_args, sigmas=fam.sigmas, rng=fam.rng)
    if p is None:
        if fam.profile_required:
            admitted = ", ".join(k for k, v in PROFILES.items() if facts.family in v.families)
            raise FamilyError(f"{name or facts.source or 'the model'} is a {facts.family} model but none of its "
                              f"admitted profiles ({admitted}; spec 035 D-16)")
        return replace(facts, default_steps=fam.default_steps, default_cfg=fam.default_cfg,
                       base_size=fam.base_size, cpu_ok=fam.cpu_ok, edit_ok=fam.edit_ok, vae_kind=fam.vae_kind, **ig3)
    return replace(facts, profile=p.name, default_steps=p.default_steps, default_cfg=p.default_cfg,
                   base_size=p.base_size or fam.base_size, cpu_ok=p.cpu_ok,
                   edit_ok=p.edit_ok and fam.edit_ok, vae_kind=fam.vae_kind, calibration_family=p.calibration_family,
                   **ig3)


def facts(
    path: str, family: Optional[str] = None, *, vae: Optional[str] = None, name: str = "",
    profile: Optional[str] = None,
) -> DiffusionFacts:
    """Facts for a diffusers directory or a single file. ``vae`` is a separate VAE file the deployment loads in place
    of the checkpoint's own (SDXL's fp16-fix). ``name`` is the repository id, used to recognise a few-step profile
    (SD-Turbo, SDXL-Turbo, LCM); ``profile`` names one outright."""
    found = detect(path)
    if family and family != found:
        raise FamilyError(f"{path} is a {found} checkpoint, not {family}")
    fam = FAMILIES[found]
    if fam.dit:
        return _dit_facts(path, fam, name or os.path.basename(os.path.normpath(path)), profile)
    comps: List[ComponentFacts] = []
    notes: List[str] = []
    if os.path.isdir(path):
        for c in fam.components:
            if c.role == VAE and vae:
                comps.append(_component_facts(c.name, c.role, read_header(vae), f32_at_16_bits=True))
                continue
            wf = _weight_file(os.path.join(path, c.name))
            if wf is None:
                raise FamilyError(f"{path}: component {c.name} has no .safetensors weights")
            comps.append(_component_facts(c.name, c.role, read_header(wf)))
    else:
        tensors = read_header(path)
        for c in fam.components:
            if c.role == VAE and vae:
                comps.append(_component_facts(c.name, c.role, read_header(vae), f32_at_16_bits=True))
                continue
            mine = [t for t in tensors if t.name.startswith(c.single_file_prefixes)]
            if not mine:
                raise FamilyError(f"{path}: no {c.name} tensors ({', '.join(c.single_file_prefixes)}*)")
            comps.append(_component_facts(c.name, c.role, mine))
    if vae:
        notes.append(f"VAE from {os.path.basename(vae)}")
    out = DiffusionFacts(found, tuple(comps), source=path, notes=tuple(notes))
    return _with_defaults(out, name or os.path.basename(os.path.normpath(path)), profile)


def component_files(folder: str) -> Tuple[Optional[str], List[str]]:
    """(the file the engine is given for a DiT component folder, the weight files it spans): ``*.fp16.safetensors``,
    else a shard index (``*.safetensors.index.fp16.json``, then ``*.safetensors.index.json``) and the shards its
    ``weight_map`` lists, else ``*.safetensors``. (None, []) when the folder holds no weights."""
    if not os.path.isdir(folder):
        return None, []
    names = sorted(os.listdir(folder))
    single = [n for n in names if n.endswith(".fp16.safetensors")]
    if single:
        return os.path.join(folder, single[0]), [os.path.join(folder, single[0])]
    for suffix in (".safetensors.index.fp16.json", ".safetensors.index.json"):
        index = [n for n in names if n.endswith(suffix)]
        if index:
            with open(os.path.join(folder, index[0])) as f:
                shards = sorted(set((json.load(f).get("weight_map") or {}).values()))
            if not shards:
                raise FamilyError(f"{folder}/{index[0]}: the shard index lists no files")
            missing = [n for n in shards if not os.path.isfile(os.path.join(folder, n))]
            if missing:
                raise FamilyError(f"{folder}/{index[0]}: shards missing: {', '.join(missing)}")
            return os.path.join(folder, index[0]), [os.path.join(folder, n) for n in shards]
    plain = [n for n in names if n.endswith(".safetensors") and "-of-" not in n]
    if plain:
        return os.path.join(folder, plain[0]), [os.path.join(folder, plain[0])]
    return None, []


def _read_json(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _dit_facts(path: str, fam: Family, name: str, profile: Optional[str]) -> DiffusionFacts:
    """A DiT family's facts from its diffusers folders, each component as the engine holds it after ``--type``."""
    if not os.path.isdir(path):
        raise FamilyError(f"{path}: a {fam.name} model is served from its diffusers folders (D-17), not one file")
    why = refusal(fam.name, name, _read_json(os.path.join(path, "transformer", "config.json")))
    if why:
        raise FamilyError(why)
    comps: List[ComponentFacts] = []
    for c in fam.components:
        entry, files = component_files(os.path.join(path, c.name))
        if entry is None:
            raise FamilyError(f"{path}: component {c.name} has no .safetensors weights")
        tensors: List[Tensor] = []
        for f in files:
            tensors += read_safetensors_header(f)
        held, on_disk, converted = held_at_load(tensors, c.role, fam.weight_type)
        cf = _component_facts(c.name, c.role, held, f32_at_16_bits=True)
        comps.append(replace(cf, flag=c.flag, file=os.path.relpath(entry, path), stored_bytes=on_disk,
                             converted_bytes=converted))
    out = DiffusionFacts(fam.name, tuple(comps), source=path)
    return _with_defaults(out, name, profile)


def facts_from_components(
    family: str, components: Mapping[str, Mapping[str, Any]], *, name: str = "", profile: Optional[str] = None,
) -> DiffusionFacts:
    """Facts from per-component counts budmodel already has: ``{"unet": {"params": n, "bytes": b, "dtype": "f16"},
    ...}``, keyed by the family's diffusers folder names. ``bytes`` is what the engine holds (module docstring);
    without it, ``params`` x 2.

    A DiT family's entries (C14.3) are the stored facts (``bytes`` on disk, VAE float32 at 16 bits) with ``flag`` and
    ``file``; the load quantization is applied here. Without per-tensor figures a quantized component is held at
    ``params x held_per_param(family, flag)`` (the largest ratio the headers give, so never low); an entry's
    ``q8_0_bytes``, when budmodel sends it (``held_at_load`` over the headers), is used as is. The transformer's
    ``config`` (its ``config.json``), when sent, tells FLUX.1-schnell from FLUX.1-dev (``guidance_embeds``)."""
    if family not in FAMILIES:
        raise FamilyError(f"unknown diffusion family '{family}': one of {', '.join(FAMILIES)}")
    fam = FAMILIES[family]
    if fam.dit:
        return _dit_facts_from_components(fam, components, name, profile)
    comps = []
    for c in fam.components:
        info = components.get(c.name)
        if info is None:
            raise FamilyError(f"the {family} facts need the {c.name} component")
        params = int(info.get("params") or 0)
        held = int(info.get("bytes") or params * 2)
        comps.append(ComponentFacts(c.name, c.role, params, held, str(info.get("dtype") or "f16").lower()))
    return _with_defaults(DiffusionFacts(family, tuple(comps), source=name), name, profile)


def _stored_quantized(fam: Family, components: Mapping[str, Mapping[str, Any]]) -> bool:
    """Whether the denoiser is a GGUF stored quantized (IG4.2): the model then loads without ``--type``, so every
    floating component is held as stored (a VAE's fp32 at 16 bits, as budmodel counts it)."""
    den = next((c.name for c in fam.components if c.role == DENOISER), None)
    return str((components.get(den or "") or {}).get("dtype") or "bf16").lower() not in _FLOAT_TYPES


def _dit_facts_from_components(
    fam: Family, components: Mapping[str, Mapping[str, Any]], name: str, profile: Optional[str],
) -> DiffusionFacts:
    why = refusal(fam.name, name, (components.get("transformer") or {}).get("config"))
    if why:
        raise FamilyError(why)
    comps = []
    for c in fam.components:
        info = components.get(c.name)
        if info is None:
            raise FamilyError(f"the {fam.name} facts need the {c.name} component")
        flag = info.get("flag")
        if flag not in (None, c.flag):
            raise FamilyError(f"{fam.name} component {c.name} is loaded by --{c.flag}, not --{flag}")
        params = int(info.get("params") or 0)
        dtype = str(info.get("dtype") or "bf16").lower()
        on_disk = int(info.get("bytes") or params * 2)
        if dtype not in _FLOAT_TYPES:
            # IG4.2 (D-20): a GGUF component is held at its stored quantization; the engine gets no --type for it
            comps.append(ComponentFacts(c.name, c.role, params, on_disk, dtype, c.flag, info.get("file"), on_disk, 0))
        elif c.role != VAE and fam.weight_type and not _stored_quantized(fam, components):
            exact = info.get(f"{fam.weight_type}_bytes")
            if fam.weight_type in _FLOAT_TYPES:  # L2P: its fp32 file at --type bf16
                held = params * (4 if fam.weight_type == "f32" else 2)
            else:
                held = int(exact) if exact else int(math.ceil(params * held_per_param(fam.name, c.flag)))
            comps.append(ComponentFacts(c.name, c.role, params, held, fam.weight_type, c.flag, info.get("file"),
                                        on_disk, on_disk))
        else:
            comps.append(ComponentFacts(c.name, c.role, params, on_disk, dtype, c.flag, info.get("file"), on_disk, 0))
    return _with_defaults(DiffusionFacts(fam.name, tuple(comps), source=name), name, profile)
