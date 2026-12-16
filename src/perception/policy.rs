//! Sampling policy modes and their effective parameters.
//!
//! Proposed v2 modes (`fast`, `balanced`, `deep`, `exhaustive`, `query`) plus
//! legacy aliases (`detailed`, `detail` levels) resolve to a `SamplingConfig`.

use crate::core::config::SamplingConfig;
use crate::core::error::{OvError, OvResult};

pub const DEFAULT_MODES: &[&str] = &["fast", "balanced", "deep", "exhaustive", "query"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyMode {
    Fast,
    Balanced,
    Deep,
    Exhaustive,
    Query,
}

impl PolicyMode {
    /// Accept canonical names and legacy mode/detail aliases.
    pub fn parse(input: &str) -> OvResult<Self> {
        match input.trim().to_ascii_lowercase().as_str() {
            "fast" | "quick" | "efficient" => Ok(PolicyMode::Fast),
            "balanced" | "default" | "standard" | "transcript" => Ok(PolicyMode::Balanced),
            "deep" | "detailed" => Ok(PolicyMode::Deep),
            "exhaustive" | "full" | "token-burner" => Ok(PolicyMode::Exhaustive),
            "query" | "question" => Ok(PolicyMode::Query),
            other => Err(OvError::config(format!(
                "Unknown mode '{other}'. Valid: {} (legacy aliases: quick, detailed, full, token-burner, efficient, transcript)",
                DEFAULT_MODES.join(", ")
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            PolicyMode::Fast => "fast",
            PolicyMode::Balanced => "balanced",
            PolicyMode::Deep => "deep",
            PolicyMode::Exhaustive => "exhaustive",
            PolicyMode::Query => "query",
        }
    }

    /// Human-readable disclosure of what this mode does and does not sample.
    /// Always emitted for `exhaustive` and shown in human output for all modes.
    pub fn disclosure(&self, cfg: &SamplingConfig) -> String {
        match self {
            PolicyMode::Exhaustive => format!(
                "exhaustive observes every decoded frame at the native frame rate (capped at {} observed frames) \
                 and selects up to {} frames (budget) for model inference. Coverage anchors are spaced at most {:.1}s apart. \
                 Frames beyond the budget are NOT sampled and inference still only sees the selected frames.",
                cfg.max_observed_frames, cfg.max_frames, cfg.max_gap_seconds
            ),
            _ => format!(
                "{} mode observes frames at {:.2} fps (up to {} observed frames), selects at most {} frames for inference, \
                 guarantees a coverage anchor at least every {:.1}s, and selects change points (scene, localised small change, perceptual novelty). \
                 Intervals between selected frames are reported in sampling coverage; frames not selected are not interpreted by the model.",
                self.as_str(), cfg.observe_fps, cfg.max_observed_frames, cfg.max_frames, cfg.max_gap_seconds
            ),
        }
    }
}

pub struct SamplingPolicy;

impl SamplingPolicy {
    /// Build the default sampling config for a canonical mode.
    pub fn defaults(mode: PolicyMode) -> SamplingConfig {
        let mut cfg = SamplingConfig::default();
        cfg.mode = mode.as_str().to_string();
        match mode {
            PolicyMode::Fast => {
                cfg.observe_fps = 1.0;
                cfg.max_frames = 6;
                cfg.max_resolution = 512;
                cfg.anchor_fraction = 0.34;
                cfg.min_interval_seconds = 2.0;
                cfg.dhash_threshold = 12;
            }
            PolicyMode::Balanced => {
                cfg.observe_fps = 2.0;
                cfg.max_frames = 12;
                cfg.max_resolution = 768;
                cfg.anchor_fraction = 0.25;
                cfg.min_interval_seconds = 1.5;
            }
            PolicyMode::Deep => {
                cfg.observe_fps = 4.0;
                cfg.max_frames = 24;
                cfg.max_resolution = 1024;
                cfg.anchor_fraction = 0.2;
                cfg.min_interval_seconds = 0.75;
                cfg.change_threshold = 0.015;
                cfg.local_change_threshold = 0.08;
                cfg.dhash_threshold = 8;
            }
            PolicyMode::Exhaustive => {
                cfg.observe_fps = 0.0; // resolved to native fps at runtime
                cfg.max_frames = 60;
                cfg.max_resolution = 1024;
                cfg.anchor_fraction = 0.1;
                cfg.min_interval_seconds = 0.25;
                cfg.change_threshold = 0.01;
                cfg.local_change_threshold = 0.06;
                cfg.dhash_threshold = 6;
                cfg.max_observed_frames = 2400;
            }
            PolicyMode::Query => {
                cfg.observe_fps = 2.0;
                cfg.max_frames = 16;
                cfg.max_resolution = 1024;
                cfg.anchor_fraction = 0.15;
                cfg.min_interval_seconds = 1.0;
                cfg.change_threshold = 0.02;
                cfg.local_change_threshold = 0.1;
                cfg.dhash_threshold = 10;
            }
        }
        cfg
    }

    /// Adapt defaults to the actual media duration and native frame rate.
    ///
    /// Guarantees:
    /// - `observe_fps` is capped so the cheap pass stays within `max_observed_frames`.
    /// - `max_gap_seconds` never exceeds `duration / anchor_slots`, so the anchor
    ///   budget can always honour the maximum gap.
    pub fn resolve(mut cfg: SamplingConfig, duration: f64, native_fps: f64) -> SamplingConfig {
        let d = if duration.is_finite() && duration > 0.0 { duration } else { 0.0 };
        if cfg.observe_fps <= 0.0 {
            // exhaustive: native frame rate, within observation budget.
            let native = if native_fps > 0.0 { native_fps } else { 30.0 };
            cfg.observe_fps = native.min(cfg.max_observed_frames as f64 / d.max(0.001)).max(0.25);
        }
        if d > 0.0 {
            let cap = cfg.max_observed_frames as f64 / d;
            if cfg.observe_fps > cap && cap > 0.0 {
                cfg.observe_fps = (cap * 1000.0).floor() / 1000.0;
                if cfg.observe_fps < 0.05 {
                    cfg.observe_fps = 0.05;
                }
            }
        }
        let anchor_slots = ((cfg.max_frames as f64) * cfg.anchor_fraction).floor().max(2.0);
        if d > 0.0 {
            let max_supported_gap = d / (anchor_slots - 1.0).max(1.0);
            // Default max gap: one anchor per slot across the whole duration.
            let wanted = cfg.max_gap_seconds.min(max_supported_gap.max(0.5));
            cfg.max_gap_seconds = if cfg.max_gap_seconds <= 0.0 { max_supported_gap } else { wanted };
            if cfg.mode == "exhaustive" {
                cfg.max_gap_seconds = cfg.max_gap_seconds.min(5.0);
            }
        }
        cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_canonical_and_legacy_names() {
        assert_eq!(PolicyMode::parse("fast").unwrap(), PolicyMode::Fast);
        assert_eq!(PolicyMode::parse("DETAILED").unwrap(), PolicyMode::Deep);
        assert_eq!(PolicyMode::parse("token-burner").unwrap(), PolicyMode::Exhaustive);
        assert_eq!(PolicyMode::parse("efficient").unwrap(), PolicyMode::Fast);
        assert!(PolicyMode::parse("ultra").is_err());
    }

    #[test]
    fn resolve_caps_long_video_observation_rate() {
        let cfg = SamplingPolicy::defaults(PolicyMode::Balanced);
        let resolved = SamplingPolicy::resolve(cfg, 3600.0, 30.0);
        // 900 observed frames over an hour = 0.25 fps.
        assert!((resolved.observe_fps - 0.25).abs() < 0.01);
        assert!(resolved.max_gap_seconds <= 3600.0 / 2.0);
    }

    #[test]
    fn exhaustive_uses_native_fps_but_respects_budget() {
        let cfg = SamplingPolicy::defaults(PolicyMode::Exhaustive);
        let short = SamplingPolicy::resolve(cfg.clone(), 20.0, 30.0);
        assert!((short.observe_fps - 30.0).abs() < 0.001);
        let long = SamplingPolicy::resolve(cfg, 600.0, 30.0);
        assert!(long.observe_fps <= 2400.0 / 600.0 + 0.001);
        assert!(PolicyMode::Exhaustive.disclosure(&long).contains("NOT sampled"));
    }
}
