//! Frame-ticked runtime portrait animation controller (Auto-Blink, Talk/Lip-Sync, Eye-Dart, Moods).

use serde::{Deserialize, Serialize};

use crate::expressions::EyeLookState;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PortraitMood {
    Neutral,
    Happy,
    Stern,
    Surprised,
    Angry,
    Wink,
}

/// Output frame applied each tick to the character's 8 morph target weights and eye rotations.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PortraitFrame {
    /// `[blink_L, blink_R, mouth_open, mouth_oh, mouth_smile, mouth_frown, brow_up, brow_furrow]`
    pub weights: [f32; 8],
    pub eye_look: EyeLookState,
}

/// Lightweight deterministic portrait animation driver for dialogue boxes and NPCs.
#[derive(Debug, Clone)]
pub struct PortraitAnimController {
    pub auto_blink: bool,
    pub eye_dart: bool,
    pub talk_preview: bool,
    /// Optional external speech envelope `0.0..1.0` (e.g. from audio RMS or text typewriter).
    pub speech_level: f32,
    pub base_weights: [f32; 8],
    pub base_eye_look: EyeLookState,

    time_sec: f32,
    rng_state: u64,
    next_blink_at: f32,
    blink_start_at: Option<f32>,
    next_dart_at: f32,
    dart_target: EyeLookState,
    dart_current: EyeLookState,
}

impl PortraitAnimController {
    pub fn new(seed: u64) -> Self {
        Self {
            auto_blink: true,
            eye_dart: true,
            talk_preview: false,
            speech_level: 0.0,
            base_weights: [0.0; 8],
            base_eye_look: EyeLookState::default(),
            time_sec: 0.0,
            rng_state: seed.wrapping_add(0x9e3779b97f4a7c15) | 1,
            next_blink_at: 1.6,
            blink_start_at: None,
            next_dart_at: 1.1,
            dart_target: EyeLookState::default(),
            dart_current: EyeLookState::default(),
        }
    }

    pub fn set_mood(&mut self, mood: PortraitMood) {
        self.base_weights = match mood {
            PortraitMood::Neutral => [0.0; 8],
            PortraitMood::Happy => [0.0, 0.0, 0.0, 0.0, 0.85, 0.0, 0.25, 0.0],
            PortraitMood::Stern => [0.0, 0.0, 0.0, 0.0, 0.0, 0.35, 0.0, 0.75],
            PortraitMood::Surprised => [0.0, 0.0, 0.45, 0.75, 0.0, 0.0, 0.95, 0.0],
            PortraitMood::Angry => [0.0, 0.0, 0.22, 0.0, 0.0, 0.75, 0.0, 1.0],
            PortraitMood::Wink => [1.0, 0.0, 0.0, 0.0, 0.65, 0.0, 0.20, 0.0],
        };
    }

    fn rand01(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545f4914f6cdd1d);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn tick(&mut self, dt_sec: f32) -> PortraitFrame {
        let dt = dt_sec.clamp(0.0, 0.1);
        self.time_sec += dt;
        let t = self.time_sec;
        let mut w = self.base_weights;

        if self.auto_blink {
            if self.blink_start_at.is_none() && t >= self.next_blink_at {
                self.blink_start_at = Some(t);
            }
            if let Some(start) = self.blink_start_at {
                let elapsed = t - start;
                let dur = 0.16;
                if elapsed >= dur {
                    self.blink_start_at = None;
                    let double_blink = self.rand01() < 0.16;
                    self.next_blink_at = t + if double_blink {
                        0.18
                    } else {
                        2.4 + self.rand01() * 2.2
                    };
                } else {
                    let u = elapsed / dur;
                    let b = if u < 0.4 {
                        ((u / 0.4) * std::f32::consts::FRAC_PI_2).sin()
                    } else {
                        (((u - 0.4) / 0.6) * std::f32::consts::FRAC_PI_2).cos()
                    };
                    w[0] = w[0].max(b);
                    w[1] = w[1].max(b);
                }
            }
        }

        let talk_env = if self.talk_preview {
            let phrase = 0.5 + 0.5 * (t * 1.15).sin();
            if phrase > 0.22 {
                ((phrase - 0.22) / 0.18).min(1.0)
            } else {
                0.0
            }
        } else {
            self.speech_level.clamp(0.0, 1.0)
        };
        if talk_env > 1e-3 {
            let syl_a = ((t * 13.4).sin() * 0.55 + (t * 8.1 + 1.2).sin() * 0.45).max(0.0);
            let syl_o = ((t * 6.7 + 2.4).sin() * 0.65 + (t * 11.3).sin() * 0.35).max(0.0);
            w[2] = w[2].max(talk_env * (0.14 + 0.72 * syl_a * syl_a)).min(1.0);
            w[3] = w[3].max(talk_env * 0.62 * syl_o * syl_o).min(1.0);
            w[6] = (w[6] + talk_env * 0.16 * (t * 3.1 + 0.4).sin().max(0.0)).min(1.0);
        }

        if self.eye_dart {
            if t >= self.next_dart_at {
                self.next_dart_at = t + 1.1 + self.rand01() * 2.1;
                if self.rand01() < 0.45 {
                    self.dart_target = EyeLookState::default();
                } else {
                    self.dart_target = EyeLookState::clamped(
                        (self.rand01() * 2.0 - 1.0) * 14.0,
                        (self.rand01() * 2.0 - 1.0) * 7.0,
                    );
                }
            }
            let alpha = 1.0 - (-dt * 14.0).exp();
            self.dart_current.yaw_deg +=
                (self.dart_target.yaw_deg - self.dart_current.yaw_deg) * alpha;
            self.dart_current.pitch_deg +=
                (self.dart_target.pitch_deg - self.dart_current.pitch_deg) * alpha;
        } else {
            self.dart_current = EyeLookState::default();
        }

        let eye_look = EyeLookState::clamped(
            self.base_eye_look.yaw_deg + self.dart_current.yaw_deg,
            self.base_eye_look.pitch_deg + self.dart_current.pitch_deg,
        );

        PortraitFrame {
            weights: w,
            eye_look,
        }
    }
}
