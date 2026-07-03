#!/usr/bin/env python3
"""
Dev-time converter: official ProteinMPNN PyTorch `.pt` checkpoints -> `.safetensors`.

This is a *maintainer* tool. It is NOT needed at runtime and the Julia package does
not depend on Python: the produced `.safetensors` are bundled into a Julia Artifact
(see scripts/build_weights_artifact.jl) and loaded purely through SafeTensors.jl.

Only depends on `torch` + `numpy` (already present in the reference venv). The
safetensors container is written by hand so no extra pip install is required.

Usage:
    python scripts/convert_pt_to_safetensors.py \
        --src reference/ProteinMPNN \
        --out build/proteinmpnn_weights

The output mirrors the upstream layout so it matches CHECKPOINT_REGISTRY in
src/models/weights.jl, e.g. `vanilla_model_weights/v_48_020.safetensors`.
"""
import argparse
import json
import os
import struct

import numpy as np
import torch

# Upstream weight directories to scan for `.pt` files.
WEIGHT_DIRS = ("vanilla_model_weights", "soluble_model_weights", "ca_model_weights")

# Map numpy dtypes -> safetensors dtype strings. ProteinMPNN weights are all float32.
_DTYPE_TO_ST = {
    np.dtype("float32"): "F32",
    np.dtype("float64"): "F64",
    np.dtype("float16"): "F16",
    np.dtype("int64"): "I64",
    np.dtype("int32"): "I32",
}


def save_safetensors(tensors: dict, path: str) -> None:
    """Write a dict of {name: np.ndarray} to a .safetensors file.

    Format: <8-byte little-endian header length N> <N-byte JSON header> <data buffer>.
    Offsets in the header are relative to the start of the data buffer.
    """
    header = {}
    buffers = []
    offset = 0
    # Deterministic key order so the produced file is byte-reproducible.
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        dtype = _DTYPE_TO_ST.get(arr.dtype)
        if dtype is None:
            raise ValueError(f"Unsupported dtype {arr.dtype} for tensor {name!r}")
        data = arr.tobytes(order="C")
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        buffers.append(data)
        offset += len(data)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # safetensors requires the header to be 8-byte aligned; pad with spaces.
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for data in buffers:
            f.write(data)


def convert_checkpoint(pt_path: str, out_path: str) -> int:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    # Upstream stores the flat parameter dict under "model_state_dict".
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    tensors = {
        k: v.detach().to(torch.float32).contiguous().cpu().numpy()
        for k, v in state_dict.items()
    }
    save_safetensors(tensors, out_path)
    return len(tensors)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="reference/ProteinMPNN",
                    help="Root containing *_model_weights/*.pt")
    ap.add_argument("--out", default="build/proteinmpnn_weights",
                    help="Output root for the .safetensors tree")
    args = ap.parse_args()

    total = 0
    for wdir in WEIGHT_DIRS:
        src_dir = os.path.join(args.src, wdir)
        if not os.path.isdir(src_dir):
            print(f"skip (missing): {src_dir}")
            continue
        for fname in sorted(os.listdir(src_dir)):
            if not fname.endswith(".pt"):
                continue
            pt_path = os.path.join(src_dir, fname)
            out_path = os.path.join(args.out, wdir, fname[:-3] + ".safetensors")
            n = convert_checkpoint(pt_path, out_path)
            print(f"{pt_path}  ->  {out_path}  ({n} tensors)")
            total += 1

    print(f"\nConverted {total} checkpoint(s) into {args.out}")


if __name__ == "__main__":
    main()
