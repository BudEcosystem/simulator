"""Header-only diffusers folders for the gated IG3 repositories (FLUX.1-schnell, SD3.5 medium and large).

Their vendor repositories are click-through gated, so their headers are not fetched: the tensor tables are rebuilt
from the diffusers model classes (``FluxTransformer2DModel``, ``SD3Transformer2DModel``,
``CLIPTextModel[WithProjection]``, ``T5EncoderModel``) at the published configs, in bf16 (FLUX.1) or fp16 (SD3.5) as
the vendors store them. The VAE is the FLUX ``ae`` (a 16-channel ``AutoencoderKL``), whose real header
Z-Image-Turbo's ungated repository carries; SD3.5's VAE is the same architecture. Names follow diffusers, so the
load-quantization rule sees what it would see on the real files; sizes match the architectures, not any one file to
the byte.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
from typing import Dict, List, Optional, Sequence, Tuple

Table = List[Tuple[str, Tuple[int, ...]]]

HERE = os.path.dirname(__file__)
ZIMAGE_VAE = os.path.join(HERE, "fixtures", "diffusion_runtime", "z-image-turbo", "vae")


def _linear(name: str, out_f: int, in_f: int, bias: bool = True) -> Table:
    t = [(f"{name}.weight", (out_f, in_f))]
    return t + [(f"{name}.bias", (out_f,))] if bias else t


def flux1_transformer(guidance: bool = False) -> Table:
    """FLUX.1 (schnell; ``guidance`` adds dev's guidance embedder): 19 double and 38 single blocks, width 3072."""
    d, mlp = 3072, 12288
    t: Table = _linear("x_embedder", d, 64) + _linear("context_embedder", d, 4096)
    t += _linear("time_text_embed.timestep_embedder.linear_1", d, 256)
    t += _linear("time_text_embed.timestep_embedder.linear_2", d, d)
    t += _linear("time_text_embed.text_embedder.linear_1", d, 768)
    t += _linear("time_text_embed.text_embedder.linear_2", d, d)
    if guidance:
        t += _linear("time_text_embed.guidance_embedder.linear_1", d, 256)
        t += _linear("time_text_embed.guidance_embedder.linear_2", d, d)
    for i in range(19):
        b = f"transformer_blocks.{i}"
        t += _linear(f"{b}.norm1.linear", 6 * d, d) + _linear(f"{b}.norm1_context.linear", 6 * d, d)
        for p in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_out.0", "to_add_out"):
            t += _linear(f"{b}.attn.{p}", d, d)
        for n in ("norm_q", "norm_k", "norm_added_q", "norm_added_k"):
            t.append((f"{b}.attn.{n}.weight", (128,)))
        for ff in ("ff", "ff_context"):
            t += _linear(f"{b}.{ff}.net.0.proj", mlp, d) + _linear(f"{b}.{ff}.net.2", d, mlp)
    for i in range(38):
        b = f"single_transformer_blocks.{i}"
        t += _linear(f"{b}.norm.linear", 3 * d, d) + _linear(f"{b}.proj_mlp", mlp, d)
        t += _linear(f"{b}.proj_out", d, d + mlp)
        for p in ("to_q", "to_k", "to_v"):
            t += _linear(f"{b}.attn.{p}", d, d)
        t += [(f"{b}.attn.norm_q.weight", (128,)), (f"{b}.attn.norm_k.weight", (128,))]
    return t + _linear("norm_out.linear", 2 * d, d) + _linear("proj_out", 64, d)


def sd3_transformer(large: bool) -> Table:
    """SD3.5 medium (24 layers of 1536, MMDiT-X: dual attention in layers 0-12, positional table 384^2) or large (38
    layers of 2432, table 192^2)."""
    layers, d = (38, 2432) if large else (24, 1536)
    dual = () if large else tuple(range(13))
    pos = 192 if large else 384
    t: Table = [("pos_embed.proj.weight", (d, 16, 2, 2)), ("pos_embed.proj.bias", (d,)),
                ("pos_embed.pos_embed", (1, pos * pos, d))]
    t += _linear("time_text_embed.timestep_embedder.linear_1", d, 256)
    t += _linear("time_text_embed.timestep_embedder.linear_2", d, d)
    t += _linear("time_text_embed.text_embedder.linear_1", d, 2048)
    t += _linear("time_text_embed.text_embedder.linear_2", d, d)
    t += _linear("context_embedder", d, 4096)
    for i in range(layers):
        b, last = f"transformer_blocks.{i}", i == layers - 1
        t += _linear(f"{b}.norm1.linear", (9 if i in dual else 6) * d, d)
        t += _linear(f"{b}.norm1_context.linear", (2 if last else 6) * d, d)
        for p in ("to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj"):
            t += _linear(f"{b}.attn.{p}", d, d)
        if not last:
            t += _linear(f"{b}.attn.to_add_out", d, d)
        for n in ("norm_q", "norm_k", "norm_added_q", "norm_added_k"):
            t.append((f"{b}.attn.{n}.weight", (64,)))
        if i in dual:
            for p in ("to_q", "to_k", "to_v", "to_out.0"):
                t += _linear(f"{b}.attn2.{p}", d, d)
            t += [(f"{b}.attn2.norm_q.weight", (64,)), (f"{b}.attn2.norm_k.weight", (64,))]
        t += _linear(f"{b}.ff.net.0.proj", 4 * d, d) + _linear(f"{b}.ff.net.2", d, 4 * d)
        if not last:
            t += _linear(f"{b}.ff_context.net.0.proj", 4 * d, d) + _linear(f"{b}.ff_context.net.2", d, 4 * d)
    return t + _linear("norm_out.linear", 2 * d, d) + _linear("proj_out", 64, d)


def clip_text(width: int, layers: int, projection: bool) -> Table:
    """CLIP's text tower: CLIP-L (768 x 12) or CLIP-G (1280 x 32), with the projection SD3 uses."""
    p = "text_model"
    t: Table = [(f"{p}.embeddings.token_embedding.weight", (49408, width)),
                (f"{p}.embeddings.position_embedding.weight", (77, width))]
    for i in range(layers):
        b = f"{p}.encoder.layers.{i}"
        for q in ("q_proj", "k_proj", "v_proj", "out_proj"):
            t += _linear(f"{b}.self_attn.{q}", width, width)
        for n in ("layer_norm1", "layer_norm2"):
            t += [(f"{b}.{n}.weight", (width,)), (f"{b}.{n}.bias", (width,))]
        t += _linear(f"{b}.mlp.fc1", 4 * width, width) + _linear(f"{b}.mlp.fc2", width, 4 * width)
    t += [(f"{p}.final_layer_norm.weight", (width,)), (f"{p}.final_layer_norm.bias", (width,))]
    return t + ([("text_projection.weight", (width, width))] if projection else [])


def t5xxl_encoder() -> Table:
    """T5 v1.1 XXL's encoder: 24 blocks of 4096, gated FFN of 10240."""
    t: Table = [("shared.weight", (32128, 4096)),
                ("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", (32, 64))]
    for i in range(24):
        b = f"encoder.block.{i}.layer"
        for q in ("q", "k", "v", "o"):
            t.append((f"{b}.0.SelfAttention.{q}.weight", (4096, 4096)))
        t += [(f"{b}.0.layer_norm.weight", (4096,)), (f"{b}.1.layer_norm.weight", (4096,)),
              (f"{b}.1.DenseReluDense.wi_0.weight", (10240, 4096)),
              (f"{b}.1.DenseReluDense.wi_1.weight", (10240, 4096)),
              (f"{b}.1.DenseReluDense.wo.weight", (4096, 10240))]
    return t + [("encoder.final_layer_norm.weight", (4096,))]


_SIZE = {"BF16": 2, "F16": 2, "F32": 4}


def write_safetensors(path: str, table: Table, dtype: str) -> int:
    """A header-only safetensors file for ``table``; returns the bytes its data would take."""
    header: Dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, shape in table:
        n = 1
        for s in shape:
            n *= s
        size = n * _SIZE[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    body = json.dumps(header).encode()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(body)) + body)
    return offset


def write_component(folder: str, table: Table, dtype: str, stem: str, shards: int = 1,
                    config: Optional[dict] = None) -> None:
    """A component folder: one file, or ``shards`` files and their ``*.safetensors.index.json``."""
    os.makedirs(folder, exist_ok=True)
    if config is not None:
        with open(os.path.join(folder, "config.json"), "w") as f:
            json.dump(config, f)
    if shards == 1:
        write_safetensors(os.path.join(folder, f"{stem}.safetensors"), table, dtype)
        return
    per = -(-len(table) // shards)
    weight_map, total = {}, 0
    for k in range(shards):
        name = f"{stem}-{k + 1:05d}-of-{shards:05d}.safetensors"
        part = table[k * per:(k + 1) * per]
        total += write_safetensors(os.path.join(folder, name), part, dtype)
        weight_map.update({t: name for t, _ in part})
    with open(os.path.join(folder, f"{stem}.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f)


def _vae(folder: str) -> None:
    shutil.copytree(ZIMAGE_VAE, folder)


def flux1_repo(root: str, guidance: bool = False) -> str:
    """FLUX.1-schnell's diffusers layout (``guidance``: FLUX.1-dev's transformer config and guidance embedder)."""
    with open(os.path.join(_mk(root), "model_index.json"), "w") as f:
        json.dump({"_class_name": "FluxPipeline"}, f)
    write_component(os.path.join(root, "transformer"), flux1_transformer(guidance), "BF16", "diffusion_pytorch_model",
                    shards=3, config={"_class_name": "FluxTransformer2DModel", "guidance_embeds": guidance,
                                      "num_layers": 19, "num_single_layers": 38})
    write_component(os.path.join(root, "text_encoder"), clip_text(768, 12, False), "BF16", "model")
    write_component(os.path.join(root, "text_encoder_2"), t5xxl_encoder(), "BF16", "model", shards=2)
    _vae(os.path.join(root, "vae"))
    return root


def sd35_repo(root: str, large: bool) -> str:
    """SD3.5 medium's or large's diffusers layout, fp16 (the vendor's ``*.fp16`` text encoders are what the registry
    keeps; T5 sharded in two)."""
    with open(os.path.join(_mk(root), "model_index.json"), "w") as f:
        json.dump({"_class_name": "StableDiffusion3Pipeline"}, f)
    write_component(os.path.join(root, "transformer"), sd3_transformer(large), "F16", "diffusion_pytorch_model",
                    config={"_class_name": "SD3Transformer2DModel", "num_layers": 38 if large else 24})
    write_component(os.path.join(root, "text_encoder"), clip_text(768, 12, True), "F16", "model")
    write_component(os.path.join(root, "text_encoder_2"), clip_text(1280, 32, True), "F16", "model")
    write_component(os.path.join(root, "text_encoder_3"), t5xxl_encoder(), "F16", "model", shards=2)
    _vae(os.path.join(root, "vae"))
    return root


def _mk(root: str) -> str:
    os.makedirs(root, exist_ok=True)
    return root


def params(table: Sequence[Tuple[str, Tuple[int, ...]]]) -> int:
    total = 0
    for _, shape in table:
        n = 1
        for s in shape:
            n *= s
        total += n
    return total
