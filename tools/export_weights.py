#!/usr/bin/env python3
"""Export silero_vad.onnx weights to assets/silero_vad.bin (see PLAN.md §3).

Note: contrary to PLAN.md §1.1, the 8k/16k branches do NOT share weights at
all — every tensor differs (they are separately trained networks; 16k: basis
[258,1,256], enc0 [128,129,3]; 8k: basis [130,1,128], enc0 [128,65,3]).
Both full weight sets are exported with _16k / _8k suffixes.

bin format (little-endian):
  magic "SVAD", u32 version=1, u32 n_tensors, then per tensor:
  u32 name_len, name bytes, u32 ndim, ndim*u32 dims, prod(dims) f32 data.
"""

import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper

ONNX_PATH = "silero_vad.onnx"
OUT_PATH = "assets/silero_vad.bin"

# logical name -> onnx constant suffix (after the branch prefix)
WANTED = {
    "stft_basis": "stft.forward_basis_buffer",
    "enc0_w": "encoder.0.reparam_conv.weight",
    "enc0_b": "encoder.0.reparam_conv.bias",
    "enc1_w": "encoder.1.reparam_conv.weight",
    "enc1_b": "encoder.1.reparam_conv.bias",
    "enc2_w": "encoder.2.reparam_conv.weight",
    "enc2_b": "encoder.2.reparam_conv.bias",
    "enc3_w": "encoder.3.reparam_conv.weight",
    "enc3_b": "encoder.3.reparam_conv.bias",
    "lstm_w_ih": "decoder.rnn.weight_ih",
    "lstm_w_hh": "decoder.rnn.weight_hh",
    "lstm_b_ih": "decoder.rnn.bias_ih",
    "lstm_b_hh": "decoder.rnn.bias_hh",
    "head_w": "decoder.decoder.2.weight",
    "head_b": "decoder.decoder.2.bias",
}


def branch_constants(graph):
    consts = {}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    consts[node.output[0]] = numpy_helper.to_array(attr.t)
    return consts


def extract(branch_consts, prefix):
    out = {}
    for name, suffix in WANTED.items():
        key = f"{prefix}{suffix}"
        if key not in branch_consts:
            sys.exit(f"missing tensor: {key}")
        out[name] = np.ascontiguousarray(branch_consts[key], dtype=np.float32)
    return out


def main():
    model = onnx.load(ONNX_PATH)
    if_node = next(n for n in model.graph.node if n.op_type == "If")
    branches = {a.name: a.g for a in if_node.attribute}
    # then_branch: sr == 16000; else_branch: sr == 8000
    w16 = extract(branch_constants(branches["then_branch"]), "If_0_then_branch__Inline_0__")
    w8 = extract(branch_constants(branches["else_branch"]), "If_0_else_branch__Inline_0__")

    # The two branches are fully independent weight sets (verified: no shared
    # tensor is bitwise equal); export both with per-sample-rate suffixes.
    tensors = {}

    def add_branch(w, suffix):
        basis = w["stft_basis"]  # [2*F+2, 1, K] -> [2*F+2, K]
        tensors[f"stft_basis_{suffix}"] = w["stft_basis"].reshape(basis.shape[0], basis.shape[2])
        for i in (0, 1, 2, 3):
            tensors[f"enc{i}_w_{suffix}"] = w[f"enc{i}_w"]
            tensors[f"enc{i}_b_{suffix}"] = w[f"enc{i}_b"]
        # lstm: concat rows [w_ih | w_hh] -> [512,256]; biases pre-added
        tensors[f"lstm_w_{suffix}"] = np.concatenate([w["lstm_w_ih"], w["lstm_w_hh"]], axis=1)
        tensors[f"lstm_b_{suffix}"] = w["lstm_b_ih"] + w["lstm_b_hh"]
        # head: flatten to [128], bias as [1]
        tensors[f"head_w_{suffix}"] = w["head_w"].reshape(-1)
        tensors[f"head_b_{suffix}"] = w["head_b"].reshape(-1)

    add_branch(w16, "16k")
    add_branch(w8, "8k")

    with open(OUT_PATH, "wb") as f:
        f.write(b"SVAD")
        f.write(struct.pack("<II", 1, len(tensors)))
        for name, arr in tensors.items():
            arr = np.ascontiguousarray(arr, dtype="<f4")
            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", arr.ndim))
            for d in arr.shape:
                f.write(struct.pack("<I", d))
            f.write(arr.tobytes())

    total = sum(a.size for a in tensors.values())
    print(f"wrote {OUT_PATH}: {len(tensors)} tensors, {total} params")
    for name, arr in tensors.items():
        print(f"  {name:16s} {str(arr.shape):16s} mean={arr.mean():+.6f} std={arr.std():.6f}")


if __name__ == "__main__":
    main()
