"""Sizing stable-diffusion.cpp ``sd-server`` replicas for image models (Bud spec 035 FRD §5.5.1, D-11).

The engine serves UNet-family models (SD1.x, SD2.x/SD-Turbo, SDXL/SDXL-Turbo) on CUDA and CPU, and the IG3 DiT
families (FLUX.1-schnell, FLUX.2 klein 4B, Z-Image-Turbo, Qwen Image, SD3.5 medium/large; GPU only, quantized to q8_0
at load) one image at a time per process. This package answers "what does this image model cost on this device at
this size": seconds per image,
the memory level and its peak VRAM, the HAMi slice and ``--max-vram``, host memory, replicas (and two per GPU where
measured), the queue bound, CPU threads, or a refusal. It holds no Bud service logic; budsim translates the request
and the plan (FRD §5.5.2).
"""

from .calibration import CALIBRATED, ESTIMATED, SAME_ARCHITECTURE, engines
from .families import (
    DIT_FAMILIES,
    FAMILIES,
    PROFILES,
    ComponentFacts,
    DiffusionFacts,
    FamilyError,
    detect,
    facts,
    facts_from_components,
    held_at_load,
    refusal,
)
from .memory import LEVELS, Level
from .plan import DiffusionPlan, load_seconds, max_queued_requests, rho_max, size

__all__ = [
    "CALIBRATED",
    "DIT_FAMILIES",
    "ESTIMATED",
    "FAMILIES",
    "LEVELS",
    "PROFILES",
    "SAME_ARCHITECTURE",
    "ComponentFacts",
    "DiffusionFacts",
    "DiffusionPlan",
    "FamilyError",
    "Level",
    "detect",
    "engines",
    "facts",
    "facts_from_components",
    "held_at_load",
    "load_seconds",
    "max_queued_requests",
    "refusal",
    "rho_max",
    "size",
]
