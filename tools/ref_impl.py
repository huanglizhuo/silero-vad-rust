#!/usr/bin/env python3
"""Shared numpy reference implementation of the silero-vad forward pass.

This is the readable spec (PLAN.md §4.1). It was validated against the
onnxruntime reference to <1e-6 max abs diff on probs and states.

Semantics confirmed against the actual ONNX graph (differences from PLAN.md
§1.2 are real model facts):
- STFT: RIGHT-ONLY reflect pad (16k: 64, 8k: 32), kernel 256/128, hop 128/64
  -> T=3 frames for both rates; magnitude has 129 (16k) / 65 (8k) bins.
- Encoder: conv k=3 pad=1 + ReLU, strides 1,2,2,1 -> T': 3->3->2->1->1.
- LSTM: single layer, hidden 128, PyTorch gate order i,f,g,o, T'=1 step.
- Head: ReLU -> 1x1 conv -> sigmoid per time step, then MEAN over time steps
  (not "last step" as PLAN.md says).
"""

import numpy as np

# per-sample-rate config: (chunk, pad, n_bins)
CFG = {16000: (512, 64, 129), 8000: (256, 32, 65)}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def stft_mag_ref(x, basis, pad):
    n = x.shape[0]
    xp = np.concatenate([x, x[n - 2 : n - 2 - pad : -1]]).astype(np.float32)
    k = basis.shape[1]
    hop = k // 2
    t_out = (xp.shape[0] - k) // hop + 1
    frames = np.stack([xp[t * hop : t * hop + k] for t in range(t_out)])  # [T, K]
    out = basis @ frames.T  # [2*nbins, T]
    nb = basis.shape[0] // 2
    re, im = out[:nb], out[nb:]
    return np.sqrt(re * re + im * im).astype(np.float32)


def conv1d_relu(x, w, b, stride):
    """x: [Cin, T]; w: [Cout, Cin, 3]; pad=1 both sides."""
    cin, t = x.shape
    xp = np.pad(x, ((0, 0), (1, 1)))
    t_out = (t + 2 - 3) // stride + 1
    cols = np.stack([xp[:, s * stride : s * stride + 3] for s in range(t_out)], axis=2)
    # cols: [Cin, 3, Tout] -> [Cin*3, Tout] matching w row-major [Cout, Cin*3]
    im2col = cols.reshape(cin * 3, t_out)
    w2 = w.reshape(w.shape[0], cin * 3)
    out = w2 @ im2col + b[:, None]
    return np.maximum(out, 0.0).astype(np.float32)


class RefVad:
    def __init__(self, w, sample_rate):
        self.w = w
        _, self.pad, self.nbins = CFG[sample_rate]
        self.h = np.zeros(128, dtype=np.float32)
        self.c = np.zeros(128, dtype=np.float32)

    def reset(self):
        self.h[:] = 0
        self.c[:] = 0

    def forward_layers(self, x):
        """Returns dict of per-layer outputs for one chunk."""
        w = self.w
        layers = {}
        mag = stft_mag_ref(x, w["stft_basis"], self.pad)
        layers["stft_mag"] = mag
        e0 = conv1d_relu(mag, w["enc0_w"], w["enc0_b"], 1)
        layers["enc0"] = e0
        e1 = conv1d_relu(e0, w["enc1_w"], w["enc1_b"], 2)
        layers["enc1"] = e1
        e2 = conv1d_relu(e1, w["enc2_w"], w["enc2_b"], 2)
        layers["enc2"] = e2
        e3 = conv1d_relu(e2, w["enc3_w"], w["enc3_b"], 1)
        layers["enc3"] = e3
        t_steps = e3.shape[1]
        logits = np.zeros(t_steps, dtype=np.float32)
        for t in range(t_steps):
            xt = e3[:, t]
            xh = np.concatenate([xt, self.h])
            g = w["lstm_w"] @ xh + w["lstm_b"]
            i = sigmoid(g[0:128])
            f = sigmoid(g[128:256])
            gg = np.tanh(g[256:384])
            o = sigmoid(g[384:512])
            self.c = (f * self.c + i * gg).astype(np.float32)
            self.h = (o * np.tanh(self.c)).astype(np.float32)
            logits[t] = np.maximum(self.h, 0.0) @ w["head_w"] + w["head_b"][0]
        layers["head_logits"] = logits
        layers["prob"] = float(sigmoid(logits).mean())
        return layers

    def process(self, x):
        return self.forward_layers(x)["prob"]


def load_weights_bin(path, suffix):
    """Load tensors for one sample rate from assets/silero_vad.bin."""
    import struct

    tensors = {}
    with open(path, "rb") as f:
        data = f.read()
    off = 0
    assert data[:4] == b"SVAD"
    off = 4
    (version,) = struct.unpack_from("<I", data, off)
    assert version == 1
    off += 4
    (n,) = struct.unpack_from("<I", data, off)
    off += 4
    for _ in range(n):
        (nl,) = struct.unpack_from("<I", data, off)
        off += 4
        name = data[off : off + nl].decode()
        off += nl
        (nd,) = struct.unpack_from("<I", data, off)
        off += 4
        dims = struct.unpack_from(f"<{nd}I", data, off)
        off += 4 * nd
        count = int(np.prod(dims))
        arr = np.frombuffer(data, dtype="<f4", count=count, offset=off).reshape(dims)
        off += 4 * count
        tensors[name] = arr.copy()
    return {k[: -len("_" + suffix)]: v for k, v in tensors.items() if k.endswith("_" + suffix)}
