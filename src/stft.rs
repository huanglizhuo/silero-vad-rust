//! STFT magnitude via the model's fixed DFT basis (a Conv1d, k = kernel,
//! stride = kernel/2, no pad) on a right-only reflect-padded signal.
//!
//! Semantics verified against the ONNX graph: the model pads reflect on the
//! RIGHT side only (16k: 64 samples, 8k: 32), unlike PLAN.md §1.2's
//! two-sided pad.

use crate::math::sgemm;

/// chunk: [chunk] samples. basis: [2*n_bins, kernel] row-major.
/// out: resized to [n_bins, t_out] row-major magnitudes.
/// Returns t_out.
pub(crate) fn stft_mag(
    chunk: &[f32],
    pad: usize,
    basis: &[f32],
    n_bins: usize,
    kernel: usize,
    out: &mut Vec<f32>,
) -> usize {
    let n = chunk.len();
    assert!(n > pad + 1, "chunk too short for reflect pad");
    let hop = kernel / 2;
    let padded_len = n + pad;
    let t_out = (padded_len - kernel) / hop + 1;

    // right-only reflect pad (torch F.pad(mode='reflect') semantics: the edge
    // sample itself is not repeated): xp[n + i] = chunk[n - 2 - i].
    let mut xp = Vec::with_capacity(padded_len);
    xp.extend_from_slice(chunk);
    for i in 0..pad {
        xp.push(chunk[n - 2 - i]);
    }

    // frames: [kernel, t_out] column t = xp[t*hop .. t*hop + kernel]
    let mut frames = vec![0.0f32; kernel * t_out];
    for t in 0..t_out {
        for j in 0..kernel {
            frames[j * t_out + t] = xp[t * hop + j];
        }
    }

    // conv: [2*n_bins, t_out] = basis @ frames
    let mut conv = vec![0.0f32; 2 * n_bins * t_out];
    sgemm(2 * n_bins, t_out, kernel, basis, &frames, &mut conv);

    out.resize(n_bins * t_out, 0.0);
    for i in 0..n_bins {
        for t in 0..t_out {
            let re = conv[i * t_out + t];
            let im = conv[(n_bins + i) * t_out + t];
            out[i * t_out + t] = (re * re + im * im).sqrt();
        }
    }
    t_out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Naive DFT-basis convolution reference.
    fn naive(chunk: &[f32], pad: usize, basis: &[f32], n_bins: usize, kernel: usize) -> Vec<f32> {
        let n = chunk.len();
        let hop = kernel / 2;
        let padded_len = n + pad;
        let t_out = (padded_len - kernel) / hop + 1;
        let mut xp = chunk.to_vec();
        for i in 0..pad {
            xp.push(chunk[n - 2 - i]);
        }
        let mut out = vec![0.0f32; n_bins * t_out];
        for t in 0..t_out {
            for i in 0..n_bins {
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for j in 0..kernel {
                    re += basis[i * kernel + j] * xp[t * hop + j];
                    im += basis[(n_bins + i) * kernel + j] * xp[t * hop + j];
                }
                out[i * t_out + t] = (re * re + im * im).sqrt();
            }
        }
        out
    }

    #[test]
    fn matches_naive() {
        let mut seed = 42u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for (n, pad, n_bins, kernel) in [(512, 64, 129, 256), (256, 32, 65, 128)] {
            let chunk: Vec<f32> = (0..n).map(|_| rand()).collect();
            let basis: Vec<f32> = (0..2 * n_bins * kernel).map(|_| rand()).collect();
            let mut out = Vec::new();
            stft_mag(&chunk, pad, &basis, n_bins, kernel, &mut out);
            let expect = naive(&chunk, pad, &basis, n_bins, kernel);
            assert_eq!(out.len(), expect.len());
            for (x, y) in out.iter().zip(&expect) {
                assert!((x - y).abs() <= 1e-3, "{x} vs {y}");
            }
        }
    }
}
