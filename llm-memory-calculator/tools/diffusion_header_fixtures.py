#!/usr/bin/env python3
"""Write header-only copies of a diffusers repository's weight files (Bud spec 035 IG3, test fixtures).

    python tools/diffusion_header_fixtures.py Tongyi-MAI/Z-Image-Turbo tests/fixtures/diffusion_runtime/z-image-turbo

For each component folder (``transformer``, ``text_encoder*``, ``vae``) it keeps ``config.json``, the shard index
(``*.safetensors.index.json``) and, for every ``.safetensors`` file, only its 8-byte length and JSON header, read
with HTTP range requests: no weights are downloaded. ``model_index.json`` is kept as is. Only ungated repositories
are read (no token is sent); Hugging Face answers ``resolve/main`` with a 307 to a relative ``/api/resolve-cache``
URL, which urllib follows.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import urllib.request

HF = "https://huggingface.co"
#: the folders a DiT repository's diffusers components live in (the registry keeps these only, D-17)
FOLDERS = ("transformer", "text_encoder", "text_encoder_2", "text_encoder_3", "vae")
MAX_HEADER = 64 * 2**20


def _get(url: str, start: int = None, end: int = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "diffusion-header-fixtures"})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def header(repo: str, path: str) -> bytes:
    """The safetensors file's length prefix and header, nothing past them."""
    url = f"{HF}/{repo}/resolve/main/{path}"
    prefix = _get(url, 0, 7)
    (n,) = struct.unpack("<Q", prefix[:8])
    if n > MAX_HEADER:
        raise SystemExit(f"{path}: header of {n} bytes is implausible")
    body = _get(url, 8, 8 + n - 1)
    if len(body) != n:
        raise SystemExit(f"{path}: the server sent {len(body)} of {n} header bytes")
    return prefix[:8] + body


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("repo")
    ap.add_argument("out")
    ap.add_argument("--skip", default="", help="file names to leave out (comma-separated), e.g. fp16 duplicates")
    args = ap.parse_args(argv)
    skip = {s for s in args.skip.split(",") if s}
    info = json.loads(_get(f"{HF}/api/models/{args.repo}"))
    if info.get("gated"):
        raise SystemExit(f"{args.repo} is gated: build its fixture synthetically")
    names = [s["rfilename"] for s in info.get("siblings") or []]
    wanted = ["model_index.json"] + [n for n in names if n.split("/")[0] in FOLDERS and "/" in n]
    for name in wanted:
        if os.path.basename(name) in skip or name.endswith("generation_config.json"):
            continue
        dest = os.path.join(args.out, name)
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        url = f"{HF}/{args.repo}/resolve/main/{name}"
        data = header(args.repo, name) if name.endswith(".safetensors") else _get(url)
        with open(dest, "wb") as f:
            f.write(data)
        print(f"{name}: {len(data)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
