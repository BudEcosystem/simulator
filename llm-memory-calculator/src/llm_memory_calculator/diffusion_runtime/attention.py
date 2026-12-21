"""The attention kernel an sd-server plan runs (Bud spec 035 IG4.4, FR-IG-23).

The engine (``bud-v0.3.0``) takes ``--attn-type auto|flash|sage|int8|sol|spark|off``. ``auto`` resolves to flash
attention on every component the backend supports it for (CUDA: all of them), and every time and memory figure in
``calibration.json`` was measured that way. ``sage`` and ``int8`` apply to the diffusion model only (the text
encoder and VAE keep flash) and are refused by the engine below SM80.

Measured 2026-12-17 on an RTX 3060 Laptop 6 GB (SM86), engine ``0.3.0-rc1`` (``7e6cd42``), seed 42, against
``auto`` (Bud spec 035 ``spikes/sdcpp/raw/ig4-attn-rtx3060.jsonl``):

=================  =========  ================  ================  ===============
model, size         off        int8              sage              peak VRAM
=================  =========  ================  ================  ===============
SD-Turbo 1024^2     x1.14      x0.99, 32 dB      x1.00, 35 dB      off +1.8 GiB
SD1.5 512^2, 20     x1.55      x0.90, 24 dB      x0.93, 36 dB      off +406 MiB
SD1.5 768^2, 20     x2.22      x0.86, 19 dB      x0.90, 38 dB      off +650 MiB
klein q4 1024^2     x1.94      x0.94, 19 dB      x0.95, 36 dB      off +392 MiB
=================  =========  ================  ================  ===============

(time against ``auto``; dB is the image's PSNR against ``auto``'s; ``int8`` and ``sage`` peaks equal ``auto``'s.)

So: flash is what makes large images fit and fast, and plans already get it. SageAttention keeps the image (35-38 dB,
as close as attention off is) and is 5-10% faster where the denoiser runs many steps; INT8 is a little faster but
changed SD1.5's composition at 768^2 (a second head), so no plan picks it. Neither saves memory over flash.

A plan runs ``sage`` only on a CUDA GPU of a measured architecture with a measured family; everywhere else it states
``auto`` and sets no flag, so the pod renders as before. Its times stay the flash-calibrated ones: the speed-up was
measured on one GPU, so it is kept as margin, not credited.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from .calibration import architecture, device_type

AUTO, FLASH, SAGE, INT8, OFF = "auto", "flash", "sage", "int8", "off"
#: the modes the engine accepts for the whole server (``--attn-type``); module assignments are not planned
MODES = (AUTO, FLASH, SAGE, INT8, OFF)

#: (GPU architecture, family) pairs SageAttention was measured on, with the time ratio against flash at the largest
#: measured size (kept for the record; plans do not apply it)
SAGE_MEASURED = {
    ("AMPERE", "sd1"): 0.90,
    ("AMPERE", "sd2"): 1.00,
    ("AMPERE", "flux2"): 0.95,
}
SOURCE = "spec 035 IG4.4 spike, RTX 3060 Laptop (SM86), engine 0.3.0-rc1"


def choose(device: Mapping[str, Any], hardware: Optional[Mapping[str, Any]], family: str) -> Tuple[str, str]:
    """The ``--attn-type`` a plan sets and why: ``sage`` on a measured (architecture, family), else ``auto``."""
    if device_type(device, hardware) != "cuda":
        return AUTO, "the engine's default (flash where the backend has it)"
    arch = architecture(device, hardware)
    if (arch, family) in SAGE_MEASURED:
        return SAGE, f"SageAttention measured on {arch.title()} for {family} ({SOURCE}); times stay flash-calibrated"
    return AUTO, (f"flash attention (the engine's default); SageAttention is not measured on {arch.title()} "
                  f"for {family}")


def flags(mode: str) -> list:
    """The sd-server flags for ``mode``: none for ``auto`` (the engine's default), so existing pods do not change."""
    if mode not in MODES:
        raise ValueError(f"attention mode {mode!r} is not one of {', '.join(MODES)}")
    return [] if mode == AUTO else ["--attn-type", mode]
