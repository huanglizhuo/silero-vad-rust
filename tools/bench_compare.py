#!/usr/bin/env python3
"""Per-chunk latency benchmark: mainstream silero-vad runtimes vs the
project's pure-Rust engine.

Implementations benchmarked:
  1. PyTorch JIT (official silero-vad v5, torch.jit, assets/silero_vad.jit)
  2. ONNX Runtime (official Python path, silero_vad.onnx)
  3. sherpa-onnx (C++ deployment library, SileroVadModel API)

Methodology mirrors examples/bench.rs so numbers are comparable to the
Rust baseline (16kHz 21.8 us/chunk, 8kHz 9.6 us/chunk, Apple M5 Pro,
single thread):
  - same deterministic LCG input chunk (seed 0x12345678)
  - 50 warmup iterations, then 2000 timed iterations
  - LSTM state persists across iterations (no reset between warmup/timed)
  - 3 rounds per (implementation, sample rate), minimum reported
  - all runtimes pinned to 1 thread

Run:  .venv/bin/python tools/bench_compare.py
"""

import os
import subprocess
import sys
import time

import numpy as np

JIT_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/"
    "master/src/silero_vad/data/silero_vad.jit"
)
JIT_PATH = "assets/silero_vad.jit"
ONNX_PATH = "silero_vad.onnx"

CHUNK = {16000: 512, 8000: 256}
AUDIO_MS = 32.0  # both chunk sizes are 32 ms of audio

# cargo run --release --example bench, Apple M5 Pro, single thread
RUST_BASELINE_US = {16000: 21.8, 8000: 9.6}

# Rust reference prob sequence (fresh zero state, repeated LCG chunk)
REF_PROBS = {
    16000: [0.001113, 0.000827, 0.000790, 0.000785, 0.000784],
    8000: [0.096388, 0.056002, 0.043282, 0.040478, 0.039490],
}

WARMUP = 50
ITERS = 2000
ROUNDS = 3


def make_chunk(n):
    # same LCG as examples/bench.rs
    seed = 0x12345678
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = (seed >> 8) / float(1 << 24) - 0.5
    return out


def ensure_jit():
    if os.path.exists(JIT_PATH) and os.path.getsize(JIT_PATH) > 1_000_000:
        return
    os.makedirs(os.path.dirname(JIT_PATH), exist_ok=True)
    # curl: system python's ssl has certificate issues on this machine
    subprocess.run(["curl", "-fL", "-o", JIT_PATH, JIT_URL], check=True)


def bench_rounds(reset, step, chunk, rounds=ROUNDS, warmup=WARMUP, iters=ITERS):
    """Min per-chunk seconds over `rounds` rounds. State persists within a
    round (warmup + timed), matching examples/bench.rs."""
    best = float("inf")
    for _ in range(rounds):
        reset()
        for _ in range(warmup):
            step(chunk)
        t0 = time.perf_counter()
        for _ in range(iters):
            step(chunk)
        best = min(best, (time.perf_counter() - t0) / iters)
    return best


# ---------------------------------------------------------------- torch jit

class TorchJit:
    name = "PyTorch JIT (official v5)"

    def __init__(self):
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.torch = torch
        self.model = torch.jit.load(JIT_PATH, map_location="cpu").eval()

    def bench(self, sr):
        torch = self.torch
        x = torch.from_numpy(make_chunk(CHUNK[sr]))

        def step(_):
            with torch.no_grad():
                self.model(x, sr)

        return bench_rounds(self.model.reset_states, step, None)

    def probs(self, sr, n=10):
        torch = self.torch
        self.model.reset_states()
        x = torch.from_numpy(make_chunk(CHUNK[sr]))
        with torch.no_grad():
            return [float(self.model(x, sr).flatten()[0]) for _ in range(n)]


# ------------------------------------------------------------ onnx runtime

class OnnxRuntime:
    name = "ONNX Runtime (python)"

    def __init__(self):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            ONNX_PATH, so, providers=["CPUExecutionProvider"]
        )

    def bench(self, sr):
        sess = self.sess
        x = make_chunk(CHUNK[sr])[None, :]
        sr_arr = np.array(sr, dtype=np.int64)
        state = np.zeros((2, 1, 128), np.float32)

        def reset():
            nonlocal state
            state = np.zeros((2, 1, 128), np.float32)

        def step(_):
            nonlocal state
            _, state = sess.run(
                None, {"input": x, "state": state, "sr": sr_arr}
            )

        return bench_rounds(reset, step, None)

    def probs(self, sr, n=10):
        x = make_chunk(CHUNK[sr])[None, :]
        sr_arr = np.array(sr, dtype=np.int64)
        state = np.zeros((2, 1, 128), np.float32)
        out = []
        for _ in range(n):
            o, state = self.sess.run(
                None, {"input": x, "state": state, "sr": sr_arr}
            )
            out.append(float(o.flatten()[0]))
        return out


# ------------------------------------------------------------- sherpa-onnx

class SherpaOnnx:
    """sherpa-onnx SileroVadModel (v5 API).

    Caveats of this stack:
    - Silero only supports 16 kHz (the C++ code exits for other rates),
      so there is no 8 kHz number.
    - is_speech() requires n == window_size + 64 = 576 samples at 16 kHz:
      512 new samples plus a 64-sample context carried over from the
      previous window (WindowShift is 512, i.e. 32 ms of new audio per
      call). The timed call therefore runs the model on 576 samples.
    - is_speech() returns only a speech/no-speech bool, not the raw
      probability, so the correctness check verifies decisions instead.
    """

    name = "sherpa-onnx (C++/pybind)"

    OVERLAP = 64

    def __init__(self):
        import sherpa_onnx

        cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=ONNX_PATH,
                threshold=0.5,
                min_speech_duration=0.25,
                min_silence_duration=0.5,
                max_speech_duration=20.0,
                window_size=512,
            ),
            sample_rate=16000,
            num_threads=1,
            provider="cpu",
            debug=False,
        )
        self.vad = sherpa_onnx.VadModel.create(cfg)
        assert self.vad.window_size() == 512 + self.OVERLAP

    def bench(self, sr):
        if sr != 16000:
            return None
        vad = self.vad
        chunk = make_chunk(CHUNK[sr])
        # steady state for a repeated chunk: context = tail of the chunk
        buf = np.concatenate([chunk[-self.OVERLAP :], chunk])

        def step(_):
            vad.is_speech(buf)

        return bench_rounds(vad.reset, step, None)

    def check(self, sr, n=10):
        """Stream n chunks with proper context chaining; returns the
        is_speech decision sequence (all False expected: probs ~1e-3 << 0.5)."""
        self.vad.reset()
        chunk = make_chunk(CHUNK[sr])
        ctx = np.zeros(self.OVERLAP, np.float32)
        decisions = []
        for _ in range(n):
            decisions.append(self.vad.is_speech(np.concatenate([ctx, chunk])))
            ctx = chunk[-self.OVERLAP :]
        return decisions

    def positive_control(self, wav_path="assets/aepyx.wav"):
        """Feed real 16 kHz speech; at least one speech decision expected."""
        import wave

        with wave.open(wav_path, "rb") as w:
            assert w.getframerate() == 16000 and w.getsampwidth() == 2
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        samples = (pcm.astype(np.float32) / 32768.0).copy()
        self.vad.reset()
        ctx = np.zeros(self.OVERLAP, np.float32)
        hits = 0
        for off in range(0, len(samples) - 512, 512):
            chunk = samples[off : off + 512]
            if self.vad.is_speech(np.concatenate([ctx, chunk])):
                hits += 1
            ctx = chunk[-self.OVERLAP :]
        return hits


# -------------------------------------------------------------------- main


def fmt_us(sec):
    return sec * 1e6


def rtf(sec):
    return AUDIO_MS / 1000.0 / sec


def main():
    ensure_jit()

    impls = [TorchJit(), OnnxRuntime(), SherpaOnnx()]

    # --- correctness spot checks ---
    print("=== correctness: 10-chunk prob sequence vs Rust reference ===")
    for sr in (16000, 8000):
        ref = " ".join(f"{p:.6f}" for p in REF_PROBS[sr])
        print(f"\n{sr} Hz  rust ref : {ref} ...")
        for impl in impls[:2]:  # engines exposing raw probs
            ps = impl.probs(sr)
            diffs = [abs(a - b) for a, b in zip(ps, REF_PROBS[sr])]
            print(
                f"{sr} Hz  {impl.name:<26}: "
                + " ".join(f"{p:.6f}" for p in ps[:5])
                + f" ...  max|diff| vs ref (first 5): {max(diffs):.6f}"
            )
    sherpa = impls[2]
    dec = sherpa.check(16000)
    print(
        f"\n16000 Hz  sherpa-onnx is_speech over 10 noise chunks: {dec} "
        f"(expected all False, probs ~1e-3 << threshold 0.5)"
    )
    hits = sherpa.positive_control()
    print(f"16000 Hz  sherpa-onnx positive control (assets/aepyx.wav): "
          f"{hits} speech windows detected (expected > 0)")

    # --- latency ---
    print("\n=== latency (min of %d rounds, %d warmup + %d timed) ===" % (ROUNDS, WARMUP, ITERS))
    header = (
        f"{'implementation':<28} {'16kHz us/chunk':>16} {'16k xRT':>9} "
        f"{'8kHz us/chunk':>16} {'8k xRT':>9} {'vs Rust 16k/8k':>16}"
    )
    print(header)
    print("-" * len(header))

    def row(name, r16, r8):
        def cell(r, sr):
            if r is None:
                return f"{'n/a':>16} {'':>9}"
            return f"{fmt_us(r):>16.1f} {rtf(r):>8.0f}x"

        c16, c8 = cell(r16, 16000), cell(r8, 8000)
        m16 = fmt_us(r16) / RUST_BASELINE_US[16000] if r16 else None
        m8 = fmt_us(r8) / RUST_BASELINE_US[8000] if r8 else None
        mult = "/".join(
            f"{m:.1f}x" if m else "n/a" for m in (m16, m8)
        )
        print(f"{name:<28} {c16} {c8} {mult:>16}")

    results = {}
    for impl in impls:
        r16 = impl.bench(16000)
        r8 = impl.bench(8000)
        results[impl.name] = (r16, r8)
        row(impl.name, r16, r8)

    base16 = RUST_BASELINE_US[16000] * 1e-6
    base8 = RUST_BASELINE_US[8000] * 1e-6
    row("Rust engine (baseline)", base16, base8)


if __name__ == "__main__":
    main()
