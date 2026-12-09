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


class FamilyError(ValueError):
    """The checkpoint is not one of the families the engine serves in IG1, or its files cannot be read."""


@dataclass(frozen=True)
class Component:
    name: str                      # the diffusers folder (``unet``, ``text_encoder_2``, ``vae``)
    role: str                      # ``denoiser`` | ``text_encoder`` | ``vae``
    single_file_prefixes: Tuple[str, ...]   # where the component's tensors live in a single-file checkpoint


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
    edit_ok: bool = True


_UNET = Component("unet", DENOISER, ("model.diffusion_model.",))
_VAE = Component("vae", VAE, ("first_stage_model.",))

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
}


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


#: SD-Turbo and SDXL-Turbo are distilled to one step without guidance; LCM to four. These are the CPU models (D-12).
PROFILES: Dict[str, Profile] = {
    "sd-turbo": Profile("sd-turbo", ("sd2",), r"(^|[^a-z])sd[-_]?turbo", 1, 1.0, 512, True),
    "sdxl-turbo": Profile("sdxl-turbo", ("sdxl",), r"sd[-_]?xl[-_]?turbo", 1, 1.0, 512, True),
    "lcm": Profile("lcm", ("sd1", "sdxl"), r"(^|[^a-z])lcm([^a-z]|$)", 4, 1.0, 0, True),
}


@dataclass(frozen=True)
class ComponentFacts:
    name: str
    role: str
    params: int                    # parameters (floating tensors only)
    bytes: int                     # bytes the engine holds for them (module docstring)
    dtype: str                     # the dominant stored type (``f16``, ``q8_0``, ``f32``)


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
    "I64": (8, 0), "I32": (4, 0), "I16": (2, 0), "I8": (1, 0), "U8": (1, 0), "BOOL": (1, 0),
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
            raise FamilyError(f"{path}: pipeline {cls or '(none)'} is not one the engine serves in IG1")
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


def profile_for(family: str, name: str = "", profile: Optional[str] = None) -> Optional[Profile]:
    """The few-step profile named, else the one the repository id or file name matches."""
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
    return None


def _with_defaults(facts: DiffusionFacts, name: str, profile: Optional[str]) -> DiffusionFacts:
    fam = FAMILIES[facts.family]
    p = profile_for(facts.family, name or facts.source, profile)
    if p is None:
        return replace(facts, default_steps=fam.default_steps, default_cfg=fam.default_cfg,
                       base_size=fam.base_size, cpu_ok=fam.cpu_ok, edit_ok=fam.edit_ok, vae_kind=fam.vae_kind)
    return replace(facts, profile=p.name, default_steps=p.default_steps, default_cfg=p.default_cfg,
                   base_size=p.base_size or fam.base_size, cpu_ok=p.cpu_ok, edit_ok=p.edit_ok and fam.edit_ok,
                   vae_kind=fam.vae_kind)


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


def facts_from_components(
    family: str, components: Mapping[str, Mapping[str, Any]], *, name: str = "", profile: Optional[str] = None,
) -> DiffusionFacts:
    """Facts from per-component counts budmodel already has: ``{"unet": {"params": n, "bytes": b, "dtype": "f16"},
    ...}``, keyed by the family's diffusers folder names. ``bytes`` is what the engine holds (module docstring);
    without it, ``params`` x 2."""
    if family not in FAMILIES:
        raise FamilyError(f"unknown diffusion family '{family}': one of {', '.join(FAMILIES)}")
    fam = FAMILIES[family]
    comps = []
    for c in fam.components:
        info = components.get(c.name)
        if info is None:
            raise FamilyError(f"the {family} facts need the {c.name} component")
        params = int(info.get("params") or 0)
        held = int(info.get("bytes") or params * 2)
        comps.append(ComponentFacts(c.name, c.role, params, held, str(info.get("dtype") or "f16").lower()))
    return _with_defaults(DiffusionFacts(family, tuple(comps), source=name), name, profile)
