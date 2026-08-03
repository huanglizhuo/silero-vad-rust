//! Conv1d (kernel 3, pad 1, stride 1|2) + bias + ReLU, im2col + sgemm.

use crate::math::sgemm;

/// out[c_out, t] = relu(bias[c_out] + sum_{c_in,kk} w[c_out, c_in, kk] *
///                 input[c_in, t * stride + kk - pad])
///
/// `input`: [cin, t_in] row-major. `w`: [cout, cin, k] row-major (already the
/// im2col-compatible layout). `out`: resized to [cout, t_out] row-major.
/// Returns t_out = (t_in + 2*pad - k) / stride + 1 (floor, ONNX semantics).
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d_relu(
    input: &[f32],
    cin: usize,
    t_in: usize,
    w: &[f32],
    bias: &[f32],
    cout: usize,
    k: usize,
    pad: usize,
    stride: usize,
    out: &mut Vec<f32>,
) -> usize {
    assert!(pad + pad + t_in >= k, "input shorter than kernel");
    let t_out = (t_in + 2 * pad - k) / stride + 1;
    assert_eq!(input.len(), cin * t_in);
    assert_eq!(w.len(), cout * cin * k);
    assert_eq!(bias.len(), cout);

    // im2col: [cin*k, t_out], row-major; row (c*k + kk) picks input channel c
    // at offset t*stride + kk - pad (zero outside).
    let mut im2col = vec![0.0f32; cin * k * t_out];
    for t in 0..t_out {
        let base = t * stride;
        for c in 0..cin {
            for kk in 0..k {
                let pos = base + kk;
                if pos >= pad && pos - pad < t_in {
                    im2col[(c * k + kk) * t_out + t] = input[c * t_in + pos - pad];
                }
            }
        }
    }

    out.resize(cout * t_out, 0.0);
    sgemm(cout, t_out, cin * k, w, &im2col, out);
    for oc in 0..cout {
        let b = bias[oc];
        for v in &mut out[oc * t_out..(oc + 1) * t_out] {
            *v = (*v + b).max(0.0);
        }
    }
    t_out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Naive direct convolution reference.
    #[allow(clippy::too_many_arguments)]
    fn naive(
        input: &[f32],
        cin: usize,
        t_in: usize,
        w: &[f32],
        bias: &[f32],
        cout: usize,
        k: usize,
        pad: usize,
        stride: usize,
    ) -> Vec<f32> {
        let t_out = (t_in + 2 * pad - k) / stride + 1;
        let mut out = vec![0.0f32; cout * t_out];
        for oc in 0..cout {
            for t in 0..t_out {
                let mut acc = bias[oc];
                for c in 0..cin {
                    for kk in 0..k {
                        let pos = t * stride + kk;
                        if pos >= pad && pos - pad < t_in {
                            acc += w[(oc * cin + c) * k + kk] * input[c * t_in + pos - pad];
                        }
                    }
                }
                out[oc * t_out + t] = acc.max(0.0);
            }
        }
        out
    }

    #[test]
    fn matches_naive() {
        let mut seed = 0xABCDEFu32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for (cin, t_in, cout, k, pad, stride) in [
            (65, 3, 128, 3, 1, 1),
            (128, 3, 64, 3, 1, 2),
            (64, 2, 64, 3, 1, 2),
            (64, 1, 128, 3, 1, 1),
            (129, 3, 128, 3, 1, 1),
            (1, 640, 130, 128, 0, 64), // STFT-basis-like shape
        ] {
            let input: Vec<f32> = (0..cin * t_in).map(|_| rand()).collect();
            let w: Vec<f32> = (0..cout * cin * k).map(|_| rand()).collect();
            let bias: Vec<f32> = (0..cout).map(|_| rand()).collect();
            let mut out = Vec::new();
            conv1d_relu(&input, cin, t_in, &w, &bias, cout, k, pad, stride, &mut out);
            let expect = naive(&input, cin, t_in, &w, &bias, cout, k, pad, stride);
            assert_eq!(out.len(), expect.len());
            for (x, y) in out.iter().zip(&expect) {
                assert!((x - y).abs() <= 1e-3, "{x} vs {y}");
            }
        }
    }
}
