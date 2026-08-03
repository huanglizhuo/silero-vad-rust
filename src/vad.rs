//! The `SileroVad` state machine: STFT -> encoder -> LSTM -> head.

use std::path::Path;

use crate::conv::conv1d_relu;
use crate::lstm::{HIDDEN, LstmState};
use crate::stft::stft_mag;
use crate::weights::{RateWeights, Weights};
use crate::{Error, SampleRate};

/// Per-sample-rate pipeline constants, derived from the exported STFT basis
/// shape: kernel K, hop K/2, right reflect pad K/4, chunk 2K.
struct Config {
    chunk: usize,
    pad: usize,
    n_bins: usize,
    kernel: usize,
}

impl Config {
    fn for_rate(sample_rate: SampleRate) -> Self {
        let (chunk, pad, n_bins, kernel) = match sample_rate {
            SampleRate::Hz16000 => (512, 64, 129, 256),
            SampleRate::Hz8000 => (256, 32, 65, 128),
        };
        Self {
            chunk,
            pad,
            n_bins,
            kernel,
        }
    }
}

/// Per-layer outputs of a single `process` call, for golden-data comparison
/// and debugging. All matrices are [channels, time] row-major.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct Trace {
    pub stft_mag: Vec<f32>,
    pub stft_t: usize,
    pub enc: [Vec<f32>; 4],
    pub head_logits: Vec<f32>,
    pub h: [f32; HIDDEN],
    pub c: [f32; HIDDEN],
}

/// Streaming silero-vad inference. Feed fixed-size chunks of f32 samples
/// (normalized to [-1, 1]); get a speech probability per chunk.
pub struct SileroVad {
    weights: RateWeights,
    config: Config,
    lstm: LstmState,
}

impl SileroVad {
    /// Create with the embedded weights (`assets/silero_vad.bin`).
    pub fn new(sample_rate: SampleRate) -> Result<Self, Error> {
        let mut w = Weights::embedded()?;
        Ok(Self {
            weights: RateWeights::select(&mut w, sample_rate)?,
            config: Config::for_rate(sample_rate),
            lstm: LstmState::new(),
        })
    }

    /// Create with weights loaded from an external `.bin` file.
    pub fn with_weights(sample_rate: SampleRate, path: &Path) -> Result<Self, Error> {
        let mut w = Weights::from_file(path)?;
        Ok(Self {
            weights: RateWeights::select(&mut w, sample_rate)?,
            config: Config::for_rate(sample_rate),
            lstm: LstmState::new(),
        })
    }

    /// Clear the LSTM state (start of a new audio stream).
    pub fn reset(&mut self) {
        self.lstm.reset();
    }

    /// Required chunk length in samples: 512 at 16kHz, 256 at 8kHz.
    pub fn chunk_size(&self) -> usize {
        self.config.chunk
    }

    /// Process one chunk, returning the speech probability in [0, 1].
    ///
    /// The probability is the mean of the per-time-step sigmoid outputs of
    /// the head (ONNX `ReduceMean` over the time axis — with T' = 1 step per
    /// chunk in this model it equals that step's output).
    pub fn process(&mut self, chunk: &[f32]) -> Result<f32, Error> {
        Ok(self.forward(chunk)?.0)
    }

    /// Like `process`, but also returns per-layer intermediates.
    #[doc(hidden)]
    pub fn process_traced(&mut self, chunk: &[f32]) -> Result<(f32, Trace), Error> {
        self.forward(chunk)
    }

    /// Current LSTM state (for golden comparison / checkpointing).
    #[doc(hidden)]
    pub fn state(&self) -> ([f32; HIDDEN], [f32; HIDDEN]) {
        (self.lstm.h, self.lstm.c)
    }

    fn forward(&mut self, chunk: &[f32]) -> Result<(f32, Trace), Error> {
        if chunk.len() != self.config.chunk {
            return Err(Error::BadChunkSize {
                expected: self.config.chunk,
                got: chunk.len(),
            });
        }
        let cfg = &self.config;
        let w = &self.weights;

        // 1. STFT magnitude: [n_bins, T]
        let mut mag = Vec::new();
        let t = stft_mag(
            chunk,
            cfg.pad,
            &w.stft_basis.data,
            cfg.n_bins,
            cfg.kernel,
            &mut mag,
        );

        // 2. Encoder: conv(k=3, pad=1) + ReLU, strides 1, 2, 2, 1
        let strides = [1usize, 2, 2, 1];
        let mut acts: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut cur: Vec<f32> = mag.clone();
        let mut cin = cfg.n_bins;
        let mut t_cur = t;
        for (i, act) in acts.iter_mut().enumerate() {
            let cout = w.enc_w[i].dims[0];
            t_cur = conv1d_relu(
                &cur,
                cin,
                t_cur,
                &w.enc_w[i].data,
                &w.enc_b[i],
                cout,
                3,
                1,
                strides[i],
                act,
            );
            cur.clone_from(act);
            cin = cout;
        }
        let t_enc = t_cur;
        debug_assert_eq!(cin, HIDDEN);

        // 3. LSTM over time steps; 4. head per step: relu -> 1x1 conv -> sigmoid
        let mut logits = Vec::with_capacity(t_enc);
        let mut prob_sum = 0.0f32;
        for step in 0..t_enc {
            let mut x = [0.0f32; HIDDEN];
            for (j, xj) in x.iter_mut().enumerate() {
                *xj = cur[j * t_enc + step];
            }
            self.lstm.step(&w.lstm_w.data, &w.lstm_b, &x);
            let logit: f32 = self
                .lstm
                .h
                .iter()
                .zip(&w.head_w)
                .map(|(h, wj)| h.max(0.0) * wj)
                .sum::<f32>()
                + w.head_b;
            logits.push(logit);
            prob_sum += 1.0 / (1.0 + (-logit).exp());
        }
        let prob = prob_sum / t_enc as f32;

        let trace = Trace {
            stft_mag: mag,
            stft_t: t,
            enc: acts,
            head_logits: logits,
            h: self.lstm.h,
            c: self.lstm.c,
        };
        Ok((prob, trace))
    }
}
