//! Feature set 1 ([`crate::FEATURES_ROBUST`]): the front end and the comparison used by references
//! built with [`crate::WakewordRef::new_robust`].
//!
//! Compared with the features of rustpotter 3.x: 24 mel filters for 10 coefficients, mean and
//! variance normalization, louder template frames count more, a narrower time warping band, and
//! the time warping cost is read at the last template frame instead of the one before it.
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::{f32::consts::PI, sync::Arc};

pub(crate) const ROBUST_COEFFICIENTS: usize = 10;
const FILTERS: usize = 24;
const FRAME: usize = 480;
const SHIFT: usize = 160;
const BAND: usize = 3;
/// Frames this much quieter (natural log of the energy) than the loudest one count the least.
const WEIGHT_RANGE: f32 = 10.;
const MIN_WEIGHT: f32 = 0.1;

pub(crate) struct RobustExtractor {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    /// First bin and weights of each mel filter.
    filters: Vec<(usize, Vec<f32>)>,
    dct: Vec<Vec<f32>>,
    samples: Vec<f32>,
}
impl RobustExtractor {
    pub fn new() -> Self {
        let mel = |f: f32| 1127. * (1. + f / 700.).ln();
        let (low, high) = (mel(80.), mel(7600.));
        let point = |i: usize| low + (high - low) * i as f32 / (FILTERS + 1) as f32;
        let bins = FRAME / 2;
        let filters = (0..FILTERS)
            .map(|i| {
                let (a, b, c) = (point(i), point(i + 1), point(i + 2));
                let weights: Vec<f32> = (0..bins)
                    .map(|k| {
                        let m = mel(k as f32 * 16000. / FRAME as f32);
                        ((m - a) / (b - a)).min((c - m) / (c - b)).max(0.)
                    })
                    .collect();
                let start = weights.iter().position(|w| *w > 0.).unwrap_or(0);
                let end = weights
                    .iter()
                    .rposition(|w| *w > 0.)
                    .map_or(start, |e| e + 1);
                (start, weights[start..end].to_vec())
            })
            .collect();
        RobustExtractor {
            fft: FftPlanner::new().plan_fft_forward(FRAME),
            window: (0..FRAME)
                .map(|s| 0.54 - 0.46 * (2. * PI * s as f32 / (FRAME - 1) as f32).cos())
                .collect(),
            filters,
            dct: (1..=ROBUST_COEFFICIENTS)
                .map(|k| {
                    (0..FILTERS)
                        .map(|i| 2. * (PI / FILTERS as f32 * (i as f32 + 0.5) * k as f32).cos())
                        .collect()
                })
                .collect(),
            samples: Vec::new(),
        }
    }
    pub fn reset(&mut self) {
        self.samples.clear();
    }
    /// Takes 16 kHz audio in multiples of 10 ms, returns the coefficients and the log energy of
    /// each new frame.
    pub fn compute(&mut self, audio: &[f32]) -> Vec<(Vec<f32>, f32)> {
        let mut frames = Vec::new();
        for chunk in audio.chunks_exact(SHIFT) {
            // The first sample of each chunk is kept as it is, as in rustpotter 3.x.
            self.samples.push(chunk[0]);
            self.samples
                .extend(chunk.windows(2).map(|w| w[1] - 0.97 * w[0]));
            if self.samples.len() > FRAME {
                self.samples.drain(0..SHIFT);
            }
            if self.samples.len() == FRAME {
                frames.push(self.frame());
            }
        }
        frames
    }
    fn frame(&self) -> (Vec<f32>, f32) {
        let mut buffer: Vec<Complex32> = self
            .samples
            .iter()
            .zip(&self.window)
            .map(|(s, w)| Complex32::new(s * w, 0.))
            .collect();
        self.fft.process(&mut buffer);
        let power: Vec<f32> = buffer[..FRAME / 2].iter().map(|v| v.norm_sqr()).collect();
        let energy = (power.iter().sum::<f32>() + 1e-6).ln();
        let bands: Vec<f32> = self
            .filters
            .iter()
            .map(|(start, w)| {
                let sum: f32 = w.iter().zip(&power[*start..]).map(|(w, p)| w * p).sum();
                (sum + 1e-6).ln()
            })
            .collect();
        let coefficients = self
            .dct
            .iter()
            .map(|row| row.iter().zip(&bands).map(|(a, b)| a * b).sum())
            .collect();
        (coefficients, energy)
    }
}

/// Mean and variance normalization over the frames, then every row to length 1.
pub(crate) fn normalize(frames: &[Vec<f32>]) -> Vec<Vec<f32>> {
    if frames.is_empty() {
        return Vec::new();
    }
    let n = frames.len() as f32;
    let stats: Vec<(f32, f32)> = (0..frames[0].len())
        .map(|k| {
            let mean = frames.iter().map(|r| r[k]).sum::<f32>() / n;
            let var = frames.iter().map(|r| (r[k] - mean).powi(2)).sum::<f32>() / n;
            (mean, var.sqrt().max(1e-3))
        })
        .collect();
    frames
        .iter()
        .map(|r| {
            let row: Vec<f32> = r
                .iter()
                .zip(&stats)
                .map(|(v, (m, s))| (v - m) / s)
                .collect();
            let length = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            if length > 0. {
                row.iter().map(|v| v / length).collect()
            } else {
                row
            }
        })
        .collect()
}

/// How much each template frame counts, from the energy of the clean recording; 1 on average.
pub(crate) fn frame_weights(energy: &[f32]) -> Vec<f32> {
    let loudest = energy.iter().copied().fold(f32::MIN, f32::max);
    let weights: Vec<f32> = energy
        .iter()
        .map(|e| (1. + (e - loudest) / WEIGHT_RANGE).clamp(MIN_WEIGHT, 1.))
        .collect();
    let mean = weights.iter().sum::<f32>() / weights.len() as f32;
    weights.iter().map(|w| w / mean).collect()
}

/// Weighted time warping cost between a template and as many live frames (both normalized),
/// divided by the number of rows.
pub(crate) fn warping_cost(template: &[Vec<f32>], weights: &[f32], live: &[Vec<f32>]) -> f32 {
    let (m, n) = (template.len(), live.len());
    let band = BAND.max(m.abs_diff(n));
    let mut previous = vec![f32::INFINITY; n + 1];
    previous[0] = 0.;
    for i in 1..=m {
        let mut row = vec![f32::INFINITY; n + 1];
        for j in i.saturating_sub(band).max(1)..(n + 1).min(i + band) {
            let similarity: f32 = template[i - 1]
                .iter()
                .zip(&live[j - 1])
                .map(|(a, b)| a * b)
                .sum();
            let best = previous[j].min(row[j - 1]).min(previous[j - 1]);
            row[j] = (1. - similarity) * weights[i - 1] + best;
        }
        previous = row;
    }
    previous[n] / (m + n) as f32
}
