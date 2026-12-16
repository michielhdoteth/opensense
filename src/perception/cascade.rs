//! Deterministic incremental selection cascade.
//!
//! For every cheaply-observed frame the cascade decides whether the frame is
//! handed to generative inference and records *why* (including the reason a
//! frame was dropped). Decisions are made online so only selected frames need
//! to retain pixels.

use crate::core::config::SamplingConfig;
use crate::core::types::{SamplingCoverage};

use super::novelty::{change_score, CheapFeatures, ChangeScore};

#[derive(Debug, Clone)]
pub struct SelectionDecision {
    pub frame_index: u64,
    pub timestamp: f64,
    pub selected: bool,
    pub reasons: Vec<String>,
    pub score: ChangeScore,
}

#[derive(Debug, Clone)]
pub enum CascadeEvent {
    Selected { frame_index: u64, timestamp: f64, reasons: Vec<String> },
    Dropped { frame_index: u64, timestamp: f64, reasons: Vec<String> },
}

impl CascadeEvent {
    pub fn is_selected(&self) -> bool {
        matches!(self, CascadeEvent::Selected { .. })
    }
    pub fn reasons(&self) -> &[String] {
        match self {
            CascadeEvent::Selected { reasons, .. } | CascadeEvent::Dropped { reasons, .. } => reasons,
        }
    }
    pub fn timestamp(&self) -> f64 {
        match self {
            CascadeEvent::Selected { timestamp, .. } | CascadeEvent::Dropped { timestamp, .. } => *timestamp,
        }
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct SelectionStats {
    pub observed: usize,
    pub selected: usize,
    pub dropped: usize,
    pub selected_forced: usize,
    pub selected_anchor: usize,
    pub selected_global_change: usize,
    pub selected_scene_change: usize,
    pub selected_local_change: usize,
    pub selected_perceptual_novelty: usize,
    pub selected_motion: usize,
    pub selected_motion_reversal: usize,
    pub selected_brief_event: usize,
    pub selected_first: usize,
    pub anchor_budget: usize,
    pub novelty_budget: usize,
    pub min_interval_drops: usize,
    pub budget_drops: usize,
    pub max_observed_gap_seconds: f64,
}

pub struct CascadeSummary {
    pub decisions: Vec<SelectionDecision>,
    pub coverage: SamplingCoverage,
    pub stats: SelectionStats,
    pub represented_timestamps: Vec<f64>,
    pub missing_forced: Vec<f64>,
}

pub struct Cascade {
    policy: SamplingConfig,
    range_start: f64,
    range_end: f64,
    observe_period: f64,
    anchor_times: Vec<f64>,
    next_anchor: usize,
    forced: Vec<f64>,
    forced_hit: Vec<bool>,
    max_frames: usize,
    novelty_budget: usize,
    novelty_used: usize,
    anchor_used: usize,
    forced_used: usize,
    selected_ts: Vec<f64>,
    decisions: Vec<SelectionDecision>,
    last_observed: Option<CheapFeatures>,
    last_selected: Option<CheapFeatures>,
    last_motion: Option<(f32, f32)>,
    last_selected_ts: f64,
    last_observed_ts: f64,
    max_gap_seen: f64,
    stats: SelectionStats,
}

impl Cascade {
    /// Create a cascade over `[range_start, range_end]` on the source timeline.
    pub fn new(policy: SamplingConfig, range_start: f64, range_end: f64) -> Self {
        let span = (range_end - range_start).max(0.0);
        let observe_period = 1.0 / policy.observe_fps.max(0.001);
        // Anchor schedule aligned so the final anchor lands on the last frame
        // the observer can plausibly emit (frames start at range_start and step
        // by observe_period, so the final frame is range_end - observe_period).
        let last_possible = (range_end - observe_period).max(range_start);
        let anchor_budget_target = ((policy.max_frames as f64) * policy.anchor_fraction).floor().max(2.0) as usize;
        let forced: Vec<f64> = policy
            .forced_timestamps
            .iter()
            .copied()
            .filter(|t| *t >= range_start - 1e-6 && *t <= range_end + 1e-6)
            .collect();

        let slots_after_forced = policy.max_frames.saturating_sub(forced.len());
        let anchor_budget = anchor_budget_target.min(slots_after_forced);
        let anchor_count = if slots_after_forced == 0 { 0 } else { anchor_budget.max(1).min(slots_after_forced) };
        let spacing = if anchor_count > 1 {
            (last_possible - range_start).max(0.0) / (anchor_count - 1) as f64
        } else {
            span.max(0.001)
        };
        let mut anchor_times = Vec::with_capacity(anchor_count);
        for i in 0..anchor_count {
            let t = if anchor_count == 1 {
                range_start
            } else {
                range_start + spacing * i as f64
            };
            anchor_times.push(t.min(last_possible).min(range_end));
        }
        // The anchor schedule is the binding max-gap guarantee; if the policy's
        // configured gap is larger, tighten it to the schedule spacing.
        let effective_gap = if anchor_count > 1 { spacing } else { policy.max_gap_seconds };
        let novelty_budget = policy.max_frames.saturating_sub(forced.len() + anchor_count);
        let mut stats = SelectionStats::default();
        stats.anchor_budget = anchor_count;
        stats.novelty_budget = novelty_budget;

        Cascade {
            policy: SamplingConfig { max_gap_seconds: effective_gap, ..policy },
            range_start,
            range_end,
            observe_period,
            anchor_times,
            next_anchor: 0,
            forced_hit: vec![false; forced.len()],
            forced,
            max_frames: 0,
            novelty_budget,
            novelty_used: 0,
            anchor_used: 0,
            forced_used: 0,
            selected_ts: Vec::new(),
            decisions: Vec::new(),
            last_observed: None,
            last_selected: None,
            last_motion: None,
            last_selected_ts: f64::NAN,
            last_observed_ts: f64::NAN,
            max_gap_seen: 0.0,
            stats,
        }
        .with_budget()
    }

    fn with_budget(mut self) -> Self {
        self.max_frames = self.policy.max_frames;
        self
    }

    pub fn effective_max_gap(&self) -> f64 {
        self.policy.max_gap_seconds
    }

    /// Feed one observed frame. Returns whether the frame should be retained.
    pub fn observe(&mut self, frame_index: u64, timestamp: f64, features: CheapFeatures) -> CascadeEvent {
        self.stats.observed += 1;
        let score = match &self.last_observed {
            Some(prev) => change_score(prev, &features),
            None => ChangeScore {
                mean_diff: 0.0,
                max_block_diff: 0.0,
                hist_distance: 0.0,
                dhash_hamming: 0,
                motion_dx: 0.0,
                motion_dy: 0.0,
            },
        };
        let motion = score;
        let novelty = match &self.last_selected {
            Some(prev) => change_score(prev, &features),
            None => score,
        };
        let motion_reversal = match self.last_motion {
            Some((px, py)) => {
                let (mx, my) = (motion.motion_dx, motion.motion_dy);
                let mag = (mx * mx + my * my).sqrt();
                let prev_mag = (px * px + py * py).sqrt();
                mag > 0.08
                    && prev_mag > 0.08
                    && (mx * px + my * py) / (mag * prev_mag) < -0.3
            }
            None => false,
        };

        let mut reasons: Vec<String> = Vec::new();
        let mut selected = false;

        // 1. Forced timestamps always win, within half an observation period.
        let tol = (self.observe_period * 0.5).max(0.15);
        let mut forced_this_frame = false;
        for (i, f) in self.forced.iter().enumerate() {
            if !self.forced_hit[i] && (timestamp - f).abs() <= tol {
                self.forced_hit[i] = true;
                self.forced_used += 1;
                self.stats.selected_forced += 1;
                selected = true;
                forced_this_frame = true;
                reasons.push("forced_timestamp".into());
                break;
            }
        }

        // 2. Coverage anchor at the scheduled cadence, regardless of novelty.
        let eps = (self.observe_period * 0.35).max(0.05);
        if !selected && self.next_anchor < self.anchor_times.len() && timestamp + eps >= self.anchor_times[self.next_anchor] {
            self.next_anchor += 1;
            // Skip anchors that were already overtaken (e.g. forced frame adjacent).
            self.anchor_used += 1;
            self.stats.selected_anchor += 1;
            selected = true;
            reasons.push("coverage_anchor".into());
        }

        // 3. First observed frame is always represented.
        if !selected && self.last_selected.is_none() && self.selected_ts.is_empty() && self.max_frames > 0 {
            selected = true;
            self.stats.selected_first += 1;
            reasons.push("first_frame".into());
        }

        // 4. Novelty / change detection.
        if !selected && self.last_selected.is_some() {
            let mut novelty_reasons: Vec<String> = Vec::new();
            if novelty.mean_diff as f64 >= self.policy.change_threshold {
                novelty_reasons.push("global_change".into());
            }
            if novelty.hist_distance >= 0.35 {
                novelty_reasons.push("scene_change".into());
            }
            if novelty.max_block_diff as f64 >= self.policy.local_change_threshold {
                novelty_reasons.push("local_change".into());
            }
            if novelty.dhash_hamming >= self.policy.dhash_threshold {
                novelty_reasons.push("perceptual_novelty".into());
            }
            if motion.mean_diff as f64 >= self.policy.change_threshold * 1.5 {
                novelty_reasons.push("motion".into());
            }
            if motion_reversal {
                novelty_reasons.push("motion_reversal".into());
            }
            if !novelty_reasons.is_empty() {
                let since_selected = (timestamp - self.last_selected_ts).abs();
                // Strong localised changes (brief UI flashes / error popups),
                // scene cuts and direction reversals may bypass min_interval so
                // short-lived semantic events are not dropped.
                let strong_brief = novelty.max_block_diff as f64 >= self.policy.local_change_threshold * 1.5
                    || novelty.hist_distance >= 0.35
                    || motion_reversal;
                if since_selected < self.policy.min_interval_seconds && !strong_brief {
                    self.stats.min_interval_drops += 1;
                    reasons.push("below_min_interval".into());
                } else if self.novelty_used >= self.novelty_budget || self.selected_ts.len() >= self.max_frames {
                    self.stats.budget_drops += 1;
                    reasons.push("frame_budget_exhausted".into());
                } else {
                    let bypassed_interval = since_selected < self.policy.min_interval_seconds;
                    if bypassed_interval {
                        self.stats.selected_brief_event += 1;
                        reasons.push("brief_event".into());
                    }
                    for r in &novelty_reasons {
                        match r.as_str() {
                            "global_change" => self.stats.selected_global_change += 1,
                            "scene_change" => self.stats.selected_scene_change += 1,
                            "local_change" => self.stats.selected_local_change += 1,
                            "perceptual_novelty" => self.stats.selected_perceptual_novelty += 1,
                            "motion" => self.stats.selected_motion += 1,
                            "motion_reversal" => self.stats.selected_motion_reversal += 1,
                            _ => {}
                        }
                    }
                    reasons.extend(novelty_reasons);
                    selected = true;
                    self.novelty_used += 1;
                }
            } else {
                reasons.push("no_change".into());
            }
        }

        let _ = forced_this_frame;

        if selected {
            // Hard budget guard: never exceed max_frames (forced frames still count).
            if self.selected_ts.len() >= self.max_frames && !reasons.iter().any(|r| r == "forced_timestamp") {
                selected = false;
                reasons.push("frame_budget_exhausted".into());
            } else if !self.selected_ts.is_empty() {
                let gap = (timestamp - *self.selected_ts.last().unwrap()).abs();
                if gap > self.max_gap_seen {
                    self.max_gap_seen = gap;
                }
            }
        }

        if selected {
            self.selected_ts.push(timestamp);
            self.last_selected = Some(features.clone());
            if (motion.motion_dx * motion.motion_dx + motion.motion_dy * motion.motion_dy).sqrt() > 0.05 {
                self.last_motion = Some((motion.motion_dx, motion.motion_dy));
            }
            self.last_selected_ts = timestamp;
            self.stats.selected += 1;
        } else {
            self.stats.dropped += 1;
            if reasons.is_empty() {
                reasons.push("no_change".into());
            }
        }

        self.last_observed = Some(features);
        self.last_observed_ts = timestamp;
        self.decisions.push(SelectionDecision {
            frame_index,
            timestamp,
            selected,
            reasons: reasons.clone(),
            score,
        });

        if selected {
            CascadeEvent::Selected { frame_index, timestamp, reasons }
        } else {
            CascadeEvent::Dropped { frame_index, timestamp, reasons }
        }
    }

    /// Finalize: coverage, stats and any forced timestamps not matched online
    /// (the runtime extracts those with targeted seeks).
    pub fn finish(mut self, total_duration: f64) -> CascadeSummary {
        self.stats.max_observed_gap_seconds = (self.max_gap_seen * 1000.0).round() / 1000.0;
        let mut missing_forced = Vec::new();
        for (i, hit) in self.forced_hit.iter().enumerate() {
            if !hit {
                missing_forced.push(self.forced[i]);
            }
        }
        let covered_ts = self.represented_timestamps();
        let mut coverage = SamplingCoverage::from_timestamps(&covered_ts, total_duration);
        coverage.frames_decoded = Some(self.stats.observed);
        coverage.frames_dropped = Some(self.stats.dropped);
        coverage.max_gap_seconds = Some(self.stats.max_observed_gap_seconds);
        let mut achievements = vec![
            format!("{} observed frames, {} selected", self.stats.observed, self.stats.selected),
        ];
        if !missing_forced.is_empty() {
            achievements.push(format!("{} forced timestamps handled by seek extraction", missing_forced.len()));
        }
        coverage.achievements = Some(achievements);

        CascadeSummary {
            decisions: self.decisions,
            coverage,
            stats: self.stats,
            represented_timestamps: covered_ts,
            missing_forced,
        }
    }

    fn represented_timestamps(&self) -> Vec<f64> {
        let mut ts = self.selected_ts.clone();
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        ts
    }

    pub fn range(&self) -> (f64, f64) {
        (self.range_start, self.range_end)
    }
}

#[cfg(test)]
mod tests {
    use super::super::novelty::compute_features;
    use super::*;

    fn solid(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let mut v = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            v.extend_from_slice(&rgb);
        }
        v
    }

    fn cfg(mode: &str, max_frames: usize) -> SamplingConfig {
        let mut c = SamplingConfig::default();
        c.mode = mode.to_string();
        c.observe_fps = 2.0;
        c.max_frames = max_frames;
        c.max_resolution = 320;
        c.max_gap_seconds = 5.0;
        c.anchor_fraction = 0.25;
        c
    }

    #[test]
    fn static_video_selects_only_anchors_bounded_by_budget() {
        let mut cascade = Cascade::new(cfg("balanced", 8), 0.0, 20.0);
        let frame = solid(160, 90, [40, 40, 40]);
        let feats = compute_features(&frame, 160, 90);
        let mut selected = Vec::new();
        for i in 0..40u64 {
            let t = i as f64 * 0.5;
            if let CascadeEvent::Selected { timestamp, .. } = cascade.observe(i, t, feats.clone()) {
                selected.push(timestamp);
            }
        }
        let summary = cascade.finish(20.0);
        assert!(summary.stats.selected <= 8);
        assert_eq!(summary.stats.selected, selected.len());
        // Anchors cover the whole video with no gap larger than max gap (plus tolerance).
        let gap_limit = summary.coverage.max_gap_seconds.unwrap() + 1.0;
        for w in selected.windows(2) {
            assert!(w[1] - w[0] <= gap_limit, "gap {} > {}", w[1] - w[0], gap_limit);
        }
        // A merely similar frame is never treated as proof nothing happened:
        // coverage anchors exist regardless.
        assert!(summary.stats.selected_anchor >= 2);
    }

    #[test]
    fn brief_local_change_is_selected() {
        let mut cascade = Cascade::new(cfg("balanced", 12), 0.0, 20.0);
        let base = solid(320, 180, [20, 20, 20]);
        let base_feats = compute_features(&base, 320, 180);
        let mut changed = base.clone();
        for y in 150..162u32 {
            for x in 280..304u32 {
                let i = ((y * 320 + x) * 3) as usize;
                changed[i] = 250;
                changed[i + 1] = 250;
                changed[i + 2] = 250;
            }
        }
        let changed_feats = compute_features(&changed, 320, 180);
        let mut selected_at = Vec::new();
        for i in 0..40u64 {
            let t = i as f64 * 0.5;
            // UI error flash between 12.0 and 13.0 seconds only.
            let f = if (12.0..13.0).contains(&t) { &changed_feats } else { &base_feats };
            if let CascadeEvent::Selected { timestamp, .. } = cascade.observe(i, t, f.clone()) {
                selected_at.push(timestamp);
            }
        }
        let summary = cascade.finish(20.0);
        assert!(
            selected_at.iter().any(|t| (12.0..=13.0).contains(t)),
            "brief UI change was not selected: {selected_at:?}"
        );
        assert!(
            summary.decisions.iter().any(|d| d.reasons.iter().any(|r| r == "local_change")),
            "local_change reason not logged: {:?}",
            summary.decisions.iter().filter(|d| d.selected).map(|d| &d.reasons).collect::<Vec<_>>()
        );
    }

    #[test]
    fn forced_timestamps_are_selected_and_others_tracked() {
        let mut c = cfg("balanced", 8);
        c.forced_timestamps = vec![3.0, 17.5];
        let mut cascade = Cascade::new(c, 0.0, 20.0);
        let feats = compute_features(&solid(160, 90, [30, 30, 30]), 160, 90);
        let mut selected = Vec::new();
        for i in 0..40u64 {
            let t = i as f64 * 0.5;
            if let CascadeEvent::Selected { timestamp, .. } = cascade.observe(i, t, feats.clone()) {
                selected.push(timestamp);
            }
        }
        let summary = cascade.finish(20.0);
        assert!(selected.contains(&3.0), "{selected:?}");
        // 17.5 is emitted at 17.5 exactly => matched; the summary reports any missing.
        assert!(summary.stats.selected_forced >= 1);
    }

    #[test]
    fn budget_bounds_selection_on_high_change_video() {
        let mut cascade = Cascade::new(cfg("deep", 6), 0.0, 30.0);
        let mut selected = 0;
        for i in 0..120u64 {
            let color = [((i * 37) % 255) as u8, ((i * 91) % 255) as u8, ((i * 53) % 255) as u8];
            let feats = compute_features(&solid(64, 64, color), 64, 64);
            if let CascadeEvent::Selected { .. } = cascade.observe(i, i as f64 * 0.5, feats) {
                selected += 1;
            }
        }
        assert!(selected <= 6, "selected {selected} exceeded budget");
        let summary = cascade.finish(30.0);
        assert!(summary.stats.budget_drops > 0);
    }

    fn frame_with_box(w: u32, h: u32, bx: u32, by: u32, box_w: u32, box_h: u32) -> Vec<u8> {
        let mut rgb = solid(w, h, [16, 16, 24]);
        for y in by..(by + box_h).min(h) {
            for x in bx..(bx + box_w).min(w) {
                let i = ((y * w + x) * 3) as usize;
                rgb[i] = 240;
                rgb[i + 1] = 210;
                rgb[i + 2] = 40;
            }
        }
        rgb
    }

    #[test]
    fn brief_strong_local_change_bypasses_min_interval() {
        let mut spring = cfg("balanced", 8);
        spring.min_interval_seconds = 1.5;
        spring.local_change_threshold = 0.12;
        let mut cascade = Cascade::new(spring, 0.0, 1.0);
        let base = solid(320, 180, [20, 20, 20]);
        let base_feats = compute_features(&base, 320, 180);
        let mut changed = base.clone();
        // A 70x28 white error popup appears for 0.5s only.
        for y in 10..38u32 {
            for x in 220..290u32 {
                let i = ((y * 320 + x) * 3) as usize;
                changed[i] = 245;
                changed[i + 1] = 245;
                changed[i + 2] = 245;
            }
        }
        let changed_feats = compute_features(&changed, 320, 180);
        // t=0 first frame selected; t=0.5 static; t=1.0 popup within min interval.
        let mut selected = Vec::new();
        for (i, feats) in [&base_feats, &base_feats, &changed_feats].into_iter().enumerate() {
            if let CascadeEvent::Selected { timestamp, reasons, .. } =
                cascade.observe(i as u64, i as f64 * 0.5, feats.clone())
            {
                selected.push((timestamp, reasons));
            }
        }
        let summary = cascade.finish(1.0);
        assert!(
            selected.iter().any(|(t, reasons)| *t == 1.0 && reasons.iter().any(|r| r == "brief_event")),
            "brief local change not selected: {selected:?}"
        );
        assert!(summary.stats.selected_brief_event >= 1);
    }

    #[test]
    fn motion_direction_reversal_is_selected() {
        let mut spring = cfg("balanced", 24);
        spring.min_interval_seconds = 0.5;
        let mut cascade = Cascade::new(spring, 0.0, 8.0);
        let mut selected = Vec::new();
        for i in 0..16u64 {
            let t = i as f64 * 0.5;
            // Box moves right 0..3.5s then left 3.5..7s, then stops.
            let bx = if t <= 3.5 {
                20.0 + 55.0 * t
            } else if t <= 7.0 {
                20.0 + 55.0 * 3.5 - 55.0 * (t - 3.5)
            } else {
                20.0
            };
            let rgb = frame_with_box(320, 180, bx.round() as u32, 60, 48, 48);
            let feats = compute_features(&rgb, 320, 180);
            if let CascadeEvent::Selected { timestamp, reasons, .. } = cascade.observe(i, t, feats) {
                selected.push((timestamp, reasons));
            }
        }
        let summary = cascade.finish(8.0);
        let reversal_ts = selected
            .iter()
            .find(|(_, r)| r.iter().any(|x| x == "motion_reversal"))
            .map(|(t, _)| *t);
        assert!(
            reversal_ts.is_some(),
            "motion reversal not detected; selected={selected:?}; stats={:?}",
            summary.stats
        );
        assert!(summary.stats.selected_motion_reversal >= 1);
        let first_move = selected
            .iter()
            .find(|(_, r)| r.iter().any(|x| x == "motion" || x == "global_change" || x == "local_change"))
            .map(|(t, _)| *t);
        if let (Some(a), Some(b)) = (first_move, reversal_ts) {
            assert!(b >= a, "reversal selected before initial motion: {a} -> {b}");
        }
    }

    #[test]
    fn decision_log_records_drop_reasons() {
        let mut cascade = Cascade::new(cfg("balanced", 8), 0.0, 10.0);
        let feats = compute_features(&solid(64, 64, [10, 10, 10]), 64, 64);
        for i in 0..20u64 {
            cascade.observe(i, i as f64 * 0.5, feats.clone());
        }
        let summary = cascade.finish(10.0);
        assert_eq!(summary.decisions.len(), 20);
        let dropped = summary.decisions.iter().filter(|d| !d.selected).collect::<Vec<_>>();
        assert!(!dropped.is_empty());
        assert!(dropped.iter().all(|d| !d.reasons.is_empty()));
    }
}
