#!/usr/bin/env python3
"""Per-chunk latency benchmark for the pure-numpy reference implementation.

Mirrors examples/bench.rs methodology: same fixed deterministic chunk,
50 warmup iterations, then N timed iterations. Run:
    .venv/bin/python tools/bench.py
"""

import sys
import time

import numpy as np

sys.path.insert(0, "tools")
from ref_impl import CFG, RefVad, load_weights_bin

W16 = load_weights_bin("assets/silero_vad.bin", "16k")
W8 = load_weights_bin("assets/silero_vad.bin", "8k")


def make_chunk(n):
    # same LCG as examples/bench.rs
    seed = 0x12345678
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = (seed >> 8) / float(1 << 24) - 0.5
    return out


def bench(sr, iters):
    vad = RefVad(W16 if sr == 16000 else W8, sr)
    chunk = make_chunk(CFG[sr][0])
    for _ in range(50):  # warmup
        vad.process(chunk)
    vad.reset()
    start = time.perf_counter()
    for _ in range(iters):
        vad.process(chunk)
    per_chunk = (time.perf_counter() - start) / iters
    audio_secs = CFG[sr][0] / sr
    rtf = audio_secs / per_chunk
    print(
        f"{sr} Hz: {per_chunk * 1e6:.1f} us/chunk "
        f"({CFG[sr][0]} samples = {audio_secs * 1000:.0f} ms audio) -> {rtf:.0f}x realtime"
    )


if __name__ == "__main__":
    bench(16000, 2000)
    bench(8000, 2000)
