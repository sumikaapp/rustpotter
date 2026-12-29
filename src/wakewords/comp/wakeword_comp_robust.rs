use std::collections::HashMap;

use crate::{
    mfcc::robust::{normalize, warping_cost, ROBUST_COEFFICIENTS},
    wakewords::WakewordDetector,
    RustpotterDetection, ScoreMode, WakewordRef,
};

struct Template {
    name: String,
    frames: Vec<Vec<f32>>,
    weights: Vec<f32>,
}

/// Compares live audio with a reference of [`crate::FEATURES_ROBUST`].
///
/// The score is the one of the best template whatever the score mode: the noisy copies are there
/// so that one of them fits, not all of them. `avg_threshold` is not used.
pub(crate) struct RobustComparator {
    name: String,
    templates: Vec<Template>,
    threshold: Option<f32>,
    rms_level: f32,
    score_ref: f32,
}
impl RobustComparator {
    pub fn new(wakeword: &WakewordRef, score_ref: f32) -> Self {
        let mut templates: Vec<Template> = wakeword
            .samples_features
            .iter()
            .map(|(name, frames)| Template {
                name: name.clone(),
                frames: normalize(frames),
                weights: wakeword
                    .frame_weights
                    .get(name)
                    .filter(|w| w.len() == frames.len())
                    .cloned()
                    .unwrap_or_else(|| vec![1.; frames.len()]),
            })
            .collect();
        templates.sort_by_key(|t| t.frames.len());
        RobustComparator {
            name: wakeword.name.clone(),
            templates,
            threshold: wakeword.threshold,
            rms_level: wakeword.rms_level,
            score_ref,
        }
    }
}

impl WakewordDetector for RobustComparator {
    fn get_mfcc_frame_size(&self) -> usize {
        self.templates
            .iter()
            .map(|t| t.frames.len())
            .max()
            .unwrap_or(usize::MIN)
    }
    fn get_mfcc_size(&self) -> u16 {
        ROBUST_COEFFICIENTS as u16
    }
    fn get_features(&self) -> u8 {
        crate::FEATURES_ROBUST
    }
    fn get_rms_level(&self) -> f32 {
        self.rms_level
    }
    fn run_detection(
        &self,
        mfcc_frame: Vec<Vec<f32>>,
        _avg_threshold: f32,
        threshold: f32,
    ) -> Option<RustpotterDetection> {
        let threshold = self.threshold.unwrap_or(threshold);
        let mut scores = HashMap::new();
        let mut live: Vec<Vec<f32>> = Vec::new();
        for template in &self.templates {
            let length = template.frames.len();
            if mfcc_frame.len() < length {
                continue;
            }
            // Templates are sorted by length, and noisy copies are as long as the original.
            if live.len() != length {
                live = normalize(&mfcc_frame[..length]);
            }
            let cost = warping_cost(&template.frames, &template.weights, &live);
            let score = 1. / (1. + ((cost - self.score_ref) / self.score_ref).exp());
            scores.insert(template.name.clone(), score);
        }
        let score = scores.values().copied().fold(0., f32::max);
        (score > threshold).then(|| RustpotterDetection {
            name: self.name.clone(),
            avg_score: 0.,
            score,
            scores,
            counter: usize::MIN, // added by the detector
            gain: f32::NAN,      // added by the detector
        })
    }
    fn update_config(&mut self, score_ref: f32, _: u16, _: ScoreMode) {
        self.score_ref = score_ref;
    }
}
