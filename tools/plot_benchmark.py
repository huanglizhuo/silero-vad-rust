#!/usr/bin/env python3
"""Generate the README benchmark chart (assets/benchmark.png).

Data: tools/bench_compare.py results (Apple M5 Pro, single thread,
min of 3 runs x (50 warmup + 2000 iters), 32 ms audio per chunk).
Run: .venv/bin/python tools/plot_benchmark.py
"""

import matplotlib.pyplot as plt

# (label, 16k us/chunk, 8k us/chunk or None, is_ours)
DATA = [
    ("silero-vad-rs (pure Rust + NEON)", 21.8, 9.6, True),
    ("ONNX Runtime 1.23 (official)", 63.9, 46.6, False),
    ("PyTorch JIT 2.13 (official v6)", 72.9, 60.6, False),
    ("sherpa-onnx (C++ ORT 1.27)", 73.0, None, False),
    ("numpy reference", 96.7, 90.3, False),
]

COLOR_OURS = "#2ca02c"
COLOR_OTHER = "#9ec7e8"


def plot_panel(ax, entries, title):
    entries = sorted(entries, key=lambda e: e[1], reverse=True)
    labels = [e[0] for e in entries]
    vals = [e[1] for e in entries]
    colors = [COLOR_OURS if e[2] else COLOR_OTHER for e in entries]
    bars = ax.barh(labels, vals, color=colors, edgecolor="white", height=0.62)
    for bar, v in zip(bars, vals):
        rt = 32_000 / v  # chunk is 32 ms of audio
        ax.text(
            bar.get_width() + max(vals) * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f} µs  ({rt:,.0f}× RT)",
            va="center",
            fontsize=10,
        )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("µs per 32 ms chunk (lower is better)")
    ax.set_xlim(0, max(vals) * 1.34)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=10)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 3.4))
plot_panel(ax1, [(l, v16, o) for l, v16, _, o in DATA], "16 kHz (512-sample chunks)")
plot_panel(
    ax2,
    [(l, v8, o) for l, _, v8, o in DATA if v8 is not None],
    "8 kHz (256-sample chunks)",
)
fig.suptitle(
    "silero-vad inference latency — Apple M5 Pro, single thread",
    fontsize=13,
    fontweight="bold",
)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("assets/benchmark.png", dpi=180, bbox_inches="tight")
print("wrote assets/benchmark.png")
