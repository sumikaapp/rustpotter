use super::{
    comp::{RobustComparator, WakewordComparator},
    WakewordDetector, WakewordFile,
};
use crate::{
    mfcc::{
        robust::{frame_weights, RobustExtractor, ROBUST_COEFFICIENTS},
        MfccComparator,
    },
    wakewords::{WakewordLoad, WakewordSave},
    ScoreMode, WakewordRefBuildFromBuffers, WakewordRefBuildFromFiles,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Wakeword representation.
#[derive(Serialize, Deserialize)]
pub struct WakewordRef {
    pub name: String,
    pub avg_features: Option<Vec<Vec<f32>>>,
    pub samples_features: HashMap<String, Vec<Vec<f32>>>,
    pub threshold: Option<f32>,
    pub avg_threshold: Option<f32>,
    pub rms_level: f32,
    pub mfcc_size: u16,
    /// Which features the reference holds: [`crate::FEATURES_CLASSIC`] or
    /// [`crate::FEATURES_ROBUST`]. Files made before this field are classic.
    #[serde(default)]
    pub features: u8,
    /// How much each frame of a sample counts (robust features only).
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub frame_weights: HashMap<String, Vec<f32>>,
}
impl WakewordLoad for WakewordRef {}
impl WakewordSave for WakewordRef {}
impl WakewordRefBuildFromBuffers for WakewordRef {}
impl WakewordRefBuildFromFiles for WakewordRef {}
impl WakewordFile for WakewordRef {
    fn get_detector(
        &self,
        score_ref: f32,
        band_size: u16,
        score_mode: ScoreMode,
    ) -> Box<dyn WakewordDetector> {
        if self.features == crate::FEATURES_ROBUST {
            return Box::new(RobustComparator::new(self, score_ref));
        }
        Box::new(WakewordComparator::new(
            self,
            MfccComparator::new(score_ref, band_size),
            score_mode,
        ))
    }

    fn get_mfcc_size(&self) -> u16 {
        self.mfcc_size
    }

    fn get_features(&self) -> u8 {
        self.features
    }
}
impl WakewordRef {
    pub(crate) fn new(
        name: String,
        threshold: Option<f32>,
        avg_threshold: Option<f32>,
        avg_features: Option<Vec<Vec<f32>>>,
        rms_level: f32,
        samples_features: HashMap<String, Vec<Vec<f32>>>,
    ) -> Result<WakewordRef, String> {
        if samples_features.is_empty() {
            return Err("Can not create an empty wakeword".to_string());
        }
        let mfcc_size = samples_features.values().next().unwrap()[0].len() as u16;
        Ok(WakewordRef {
            name,
            threshold,
            avg_threshold,
            avg_features,
            samples_features,
            rms_level,
            mfcc_size,
            features: crate::FEATURES_CLASSIC,
            frame_weights: HashMap::new(),
        })
    }

    /// Builds a reference with [`crate::FEATURES_ROBUST`] from recordings of the wakeword (mono,
    /// 16 kHz, -1 to 1).
    ///
    /// Cut the silence around the word closely, to about 30 ms: in a noisy room the silent frames
    /// of a template match nothing. Every recording is also stored with noise mixed in, so the
    /// reference holds twice as many templates as recordings.
    ///
    /// Scores are not on the scale of classic references, so the threshold has to be chosen anew.
    pub fn new_robust(
        name: String,
        threshold: Option<f32>,
        recordings: &[Vec<f32>],
    ) -> Result<WakewordRef, String> {
        if recordings.is_empty() {
            return Err("Can not create an empty wakeword".to_string());
        }
        let mut samples_features = HashMap::new();
        let mut weights = HashMap::new();
        let mut levels = Vec::new();
        for (i, recording) in recordings.iter().enumerate() {
            let level = rms(recording);
            let (frames, energy) = robust_features(recording);
            if frames.is_empty() || level <= 0. {
                return Err(format!("Recording {i} is too short or silent"));
            }
            let noisy = with_noise(recording, level, 77);
            let counts = frame_weights(&energy);
            for (key, features) in [
                (format!("{i}"), frames),
                (format!("{i}-noise"), robust_features(&noisy).0),
            ] {
                samples_features.insert(key.clone(), features);
                weights.insert(key, counts.clone());
            }
            levels.push(level);
        }
        levels.sort_by(f32::total_cmp);
        Ok(WakewordRef {
            name,
            avg_features: None,
            samples_features,
            threshold,
            avg_threshold: None,
            rms_level: levels[levels.len() / 2],
            mfcc_size: ROBUST_COEFFICIENTS as u16,
            features: crate::FEATURES_ROBUST,
            frame_weights: weights,
        })
    }
}

fn rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt()
}

fn robust_features(recording: &[f32]) -> (Vec<Vec<f32>>, Vec<f32>) {
    RobustExtractor::new()
        .compute(recording)
        .into_iter()
        .unzip()
}

/// The recording in pink noise at 5 dB, at its own level.
fn with_noise(recording: &[f32], level: f32, seed: u64) -> Vec<f32> {
    let noise = pink_noise(recording.len(), seed);
    let gain = level / rms(&noise) / 10f32.powf(5. / 20.);
    let mixed: Vec<f32> = recording
        .iter()
        .zip(&noise)
        .map(|(s, n)| s + n * gain)
        .collect();
    let gain = level / rms(&mixed);
    mixed.iter().map(|s| s * gain).collect()
}

/// Paul Kellet's filter over xorshift noise: the same samples on every call.
fn pink_noise(length: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    let mut b = [0f32; 7];
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let white = (state >> 40) as f32 / 8_388_608. - 1.;
            b[0] = 0.99886 * b[0] + white * 0.0555179;
            b[1] = 0.99332 * b[1] + white * 0.0750759;
            b[2] = 0.969 * b[2] + white * 0.153852;
            b[3] = 0.8665 * b[3] + white * 0.3104856;
            b[4] = 0.55 * b[4] + white * 0.5329522;
            b[5] = -0.7616 * b[5] - white * 0.016898;
            let out = b.iter().sum::<f32>() + white * 0.5362;
            b[6] = white * 0.115926;
            out
        })
        .collect()
}
