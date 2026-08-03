#!/usr/bin/env python3
"""Generate golden reference data (PLAN.md §4).

Outputs:
- assets/golden_16k.json / golden_8k.json: synthetic 10-chunk stream with
  per-chunk probs, per-chunk LSTM states, and chunk-0 per-layer intermediates
  (from the validated numpy reference in ref_impl.py).
- assets/golden_wav_16k.json / golden_wav_8k.json: per-chunk probs of the
  real aepyx.wav / aepyx_8k.wav test audio (probs from onnxruntime directly).
"""

import json
import os
import sys
import urllib.request

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_impl import CFG, RefVad, load_weights_bin

ASSETS = "assets"
WAV_URLS = {
    "aepyx.wav": "https://raw.githubusercontent.com/snakers4/silero-vad/master/examples/c%2B%2B/aepyx.wav",
    "aepyx_8k.wav": "https://raw.githubusercontent.com/snakers4/silero-vad/master/examples/c%2B%2B/aepyx_8k.wav",
}


def download_wavs():
    for name, url in WAV_URLS.items():
        path = os.path.join(ASSETS, name)
        if os.path.exists(path):
            print(f"exists: {path}")
            continue
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)


def read_wav_f32(path):
    """Minimal PCM16 mono wav reader."""
    import struct

    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    off = 12
    sr = None
    pcm = None
    while off + 8 <= len(data):
        cid = data[off : off + 4]
        (size,) = struct.unpack_from("<I", data, off + 4)
        body = off + 8
        if cid == b"fmt ":
            fmt, channels, sr = struct.unpack_from("<HHI", data, body)
            assert fmt == 1 and channels == 1, f"unsupported wav format in {path}"
        elif cid == b"data":
            n = size // 2
            pcm = np.frombuffer(data, dtype="<i2", count=n, offset=body).astype(np.float32) / 32768.0
        off = body + size + (size & 1)
    assert sr is not None and pcm is not None
    return sr, pcm


def gen_synthetic(sess):
    rng = np.random.default_rng(42)
    for sr, (chunk, _, _) in CFG.items():
        suffix = "16k" if sr == 16000 else "8k"
        ref = RefVad(load_weights_bin(os.path.join(ASSETS, "silero_vad.bin"), suffix), sr)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        chunks, probs, hs, cs = [], [], [], []
        layers0 = None
        for i in range(10):
            x = (rng.standard_normal(chunk) * 0.1).astype(np.float32)
            if i == 5:
                x = np.zeros(chunk, dtype=np.float32)
            if i == 6:
                x = np.full(chunk, 0.05, dtype=np.float32)
            layers = ref.forward_layers(x)
            out, state_n = sess.run(
                None, {"input": x[None, :], "state": state, "sr": np.array(sr, dtype=np.int64)}
            )
            state = state_n
            # cross-check reference vs onnxruntime on every chunk
            dp = abs(layers["prob"] - float(out.flat[0]))
            dh = np.abs(ref.h - state[0, 0]).max()
            dc = np.abs(ref.c - state[1, 0]).max()
            assert dp < 1e-5 and dh < 1e-4 and dc < 1e-4, (sr, i, dp, dh, dc)
            chunks.append(x.tolist())
            probs.append(float(out.flat[0]))  # onnxruntime is the ground truth for probs
            hs.append(state[0, 0].tolist())
            cs.append(state[1, 0].tolist())
            if i == 0:
                layers0 = {
                    k: v.tolist() if hasattr(v, "tolist") else v
                    for k, v in layers.items()
                    if k != "prob"
                }
        doc = {
            "sample_rate": sr,
            "chunk_size": chunk,
            "chunks": chunks,
            "probs": probs,
            "state_h": hs,
            "state_c": cs,
            "chunk0_layers": layers0,
        }
        path = os.path.join(ASSETS, f"golden_{suffix}.json")
        with open(path, "w") as f:
            json.dump(doc, f)
        print(f"wrote {path}: 10 chunks, probs[0..2]={probs[:3]}")


def gen_wav(sess):
    for name, suffix in (("aepyx.wav", "16k"), ("aepyx_8k.wav", "8k")):
        sr_expected = 16000 if suffix == "16k" else 8000
        sr, pcm = read_wav_f32(os.path.join(ASSETS, name))
        assert sr == sr_expected, (name, sr)
        chunk = CFG[sr][0]
        n_chunks = len(pcm) // chunk
        state = np.zeros((2, 1, 128), dtype=np.float32)
        probs = []
        for i in range(n_chunks):
            x = pcm[i * chunk : (i + 1) * chunk]
            out, state = sess.run(
                None, {"input": x[None, :], "state": state, "sr": np.array(sr, dtype=np.int64)}
            )
            probs.append(float(out.flat[0]))
        doc = {"file": name, "sample_rate": sr, "chunk_size": chunk, "probs": probs}
        path = os.path.join(ASSETS, f"golden_wav_{suffix}.json")
        with open(path, "w") as f:
            json.dump(doc, f)
        print(f"wrote {path}: {n_chunks} chunks, first probs={probs[:3]}")


def main():
    download_wavs()
    sess = ort.InferenceSession("silero_vad.onnx", providers=["CPUExecutionProvider"])
    gen_synthetic(sess)
    gen_wav(sess)


if __name__ == "__main__":
    main()
