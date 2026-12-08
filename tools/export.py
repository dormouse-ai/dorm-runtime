#!/usr/bin/env python3
"""Export a dormouse_train checkpoint to the dorm-runtime .bin format.

Only the subset the runtime implements is accepted: dense GQA attention, dense
SwiGLU, tied ternary head, no loop, no MoE, no KDA, no tape/slots.  The exporter
refuses anything else instead of writing a file the runtime would silently
mis-read.

Ternary weights are packed four codes per byte exactly as `model/packed.py` does:
`-1 -> 10`, `0 -> 00`, `+1 -> 01`.  One fp32 scale per output row is written; the
training model uses one scalar per matrix, so every row carries that scalar.  Row
scales keep the runtime's `int32 dot -> scale once` contract honest and leave the
format room for a genuinely per-row quantiser later.

Format v1 (little endian):

    magic      8 bytes  b"DORMRT01"
    u32        version = 1
    u32        n_layers, d_model, n_heads, n_kv_heads, head_dim, d_ffn, vocab,
               seq_len, rope, eos
    f32        rope_base
    u32        n_tensors
    tensor...  u32 name_len, name, u32 kind (0=f32, 1=ternary), u32 rank,
               u32 dims[rank]
               kind 0: f32 data[prod(dims)]
               kind 1: packed[rows * k / 4] u8, f32 scales[rows]

Usage:
    python tools/export.py --checkpoint <ckpt.pt> --out model/demo26m.bin
    python tools/export.py ... --reference ref.bin --prompt-bytes 32
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Any

import torch

MAGIC = b"DORMRT01"
VERSION = 1
F32 = 0
TERNARY = 1

#: Tensors that are not ternary linears and must stay fp32.
FP32_NAMES = ("embed.weight",)


def _scale_for_rms(weight: torch.Tensor) -> torch.Tensor:
    threshold = weight.detach().abs().mean().clamp_min(1e-8)
    code = (weight.detach() / threshold).round().clamp(-1, 1)
    return weight.detach().square().mean().sqrt() / code.square().mean().sqrt().clamp_min(1e-8)


def _ternary_codes(weight: torch.Tensor) -> torch.Tensor:
    threshold = weight.detach().abs().mean().clamp_min(1e-8)
    return (weight.detach() / threshold).round().clamp(-1, 1).to(torch.int8)


def _pack(codes: torch.Tensor) -> bytes:
    rows, k = codes.shape
    if k % 4:
        raise SystemExit(f"ternary packing needs k % 4 == 0, got {k}")
    # -1 -> 0b10, 0 -> 0b00, +1 -> 0b01, four codes per byte, low bits first.
    two = (codes.to(torch.int32) & 0b11) - (codes < 0).to(torch.int32)
    grouped = two.to(torch.uint8).reshape(rows, k // 4, 4)
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8)
    packed = (grouped << shifts).sum(-1).to(torch.uint8)
    return packed.contiguous().numpy().tobytes()


def _tensor_bytes(name: str, tensor: torch.Tensor) -> bytes:
    t = tensor.detach().to(torch.float32).contiguous()
    data = struct.pack("<I", len(name)) + name.encode() + struct.pack("<I", F32)
    data += struct.pack("<I", len(t.shape))
    data += struct.pack("<" + "I" * len(t.shape), *t.shape)
    data += t.numpy().tobytes()
    return data


def export(checkpoint: Path, out: Path) -> dict[str, Any]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]["model"]
    state = ckpt["model"]

    supported = {
        "loop_passes": (1,),
        "attn_pattern": (("gqa",),),
        "ffn_tsct_rank": (0,),
        "embed_rank": (0,),
        "moe_experts": (0,),
        "delta_experts": (0,),
    }
    for key, allowed in supported.items():
        value = cfg.get(key)
        if key == "attn_pattern":
            pattern = tuple(value) if value else ()
            ok = all(p == "gqa" for p in pattern)
        else:
            ok = value in allowed
        if not ok:
            raise SystemExit(f"unsupported config {key}={value!r}; this exporter writes GQA-only")

    n_layers = cfg["layers"]
    d_model = cfg["d_model"]
    d_ffn = cfg["d_ffn"]
    vocab = cfg["vocab"]

    expected: list[str] = ["embed.weight"]
    for i in range(n_layers):
        expected += [
            f"blocks.{i}.norm1.weight",
            f"blocks.{i}.attn.q_proj.weight",
            f"blocks.{i}.attn.k_proj.weight",
            f"blocks.{i}.attn.v_proj.weight",
            f"blocks.{i}.attn.o_proj.weight",
            f"blocks.{i}.norm2.weight",
            f"blocks.{i}.mlp.gate.weight",
            f"blocks.{i}.mlp.up.weight",
            f"blocks.{i}.mlp.down.weight",
        ]
    expected.append("norm.weight")
    if "head.weight" in state:
        expected.append("head.weight")

    names = list(state.keys())
    scale_names = {name.replace(".weight", ".scale") for name in expected} - set(FP32_NAMES)
    unknown = [n for n in names if n not in expected and n not in scale_names]
    if unknown:
        raise SystemExit(f"checkpoint has tensors the runtime does not implement: {unknown[:8]}")
    missing = [n for n in expected if n not in state]
    if missing:
        raise SystemExit(f"checkpoint is missing tensors: {missing[:8]}")

    out.parent.mkdir(parents=True, exist_ok=True)
    body = bytearray()
    body += MAGIC
    body += struct.pack(
        "<11If",
        VERSION,
        n_layers,
        d_model,
        cfg["n_heads"],
        cfg["n_kv_heads"],
        cfg["head_dim"],
        d_ffn,
        vocab,
        cfg["seq_len"],
        1 if cfg.get("rope", True) else 0,
        0,  # EOS token id: byte 0 is the corpus separator
        10_000.0,
    )

    count = len(expected)
    body += struct.pack("<I", count)
    ternary_params = 0
    fp32_params = 0
    for name in expected:
        weight = state[name]
        if name in FP32_NAMES or name.endswith("norm.weight") or name.endswith(
            "norm1.weight"
        ) or name.endswith("norm2.weight") or name == "head.weight":
            body += _tensor_bytes(name, weight)
            fp32_params += weight.numel()
            continue
        if weight.dim() != 2:
            raise SystemExit(f"{name}: expected a matrix, got {tuple(weight.shape)}")
        rows, k = weight.shape
        codes = _ternary_codes(weight)
        packed = _pack(codes)
        scale_name = name.replace(".weight", ".scale")
        if scale_name in state:
            scale = state[scale_name].detach().reshape(())
        else:
            scale = _scale_for_rms(weight).reshape(())
        scales = scale.expand(rows).contiguous().numpy().tobytes()
        body += struct.pack("<I", len(name)) + name.encode() + struct.pack("<I", TERNARY)
        body += struct.pack("<I", 2) + struct.pack("<II", rows, k)
        body += packed
        body += scales
        ternary_params += rows * k

    out.write_bytes(body)
    return {
        "path": str(out),
        "bytes": len(body),
        "layers": n_layers,
        "params_ternary": ternary_params,
        "params_fp32": fp32_params,
        "step": ckpt["step"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    info = export(args.checkpoint, args.out)
    print(
        f"wrote {info['path']}: {info['bytes'] / 1e6:.2f} MB, "
        f"{info['params_ternary'] / 1e6:.2f}M ternary params, "
        f"{info['params_fp32'] / 1e6:.2f}M fp32 params, step {info['step']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
