//! Lightweight multi-object tracking by bounding-box association.
//!
//! Pure Rust greedy IoU tracker used to link per-frame SAM masks into tracks.
//! It has no model dependency: detections come from the segmentation stage,
//! and tracks are kept alive for a few missed frames so brief gaps do not
//! split one object into many ids.

#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    pub id: usize,
    pub bbox: [f32; 4],
    pub first_seen: f64,
    pub last_seen: f64,
    pub hits: usize,
    misses: usize,
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

pub struct Tracker {
    tracks: Vec<Track>,
    next_id: usize,
    iou_threshold: f32,
    max_age: usize,
}

impl Tracker {
    pub fn new(iou_threshold: f32, max_age: usize) -> Self {
        Tracker {
            tracks: Vec::new(),
            next_id: 1,
            iou_threshold: iou_threshold.clamp(0.0, 1.0),
            max_age,
        }
    }

    /// Associate this frame's detections with existing tracks. Returns one
    /// track id per detection, in input order.
    pub fn update(&mut self, timestamp: f64, detections: &[[f32; 4]]) -> Vec<usize> {
        let mut assigned = vec![usize::MAX; detections.len()];
        let mut used = vec![false; self.tracks.len()];
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (d, detection) in detections.iter().enumerate() {
            for (t, track) in self.tracks.iter().enumerate() {
                let score = iou(&track.bbox, detection);
                if score >= self.iou_threshold {
                    pairs.push((score, d, t));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for (_, detection, track) in pairs {
            if assigned[detection] != usize::MAX || used[track] {
                continue;
            }
            used[track] = true;
            assigned[detection] = self.tracks[track].id;
            let current = &mut self.tracks[track];
            current.bbox = detections[detection];
            current.last_seen = timestamp;
            current.hits += 1;
            current.misses = 0;
        }
        for (detection, slot) in assigned.iter_mut().enumerate() {
            if *slot == usize::MAX {
                let id = self.next_id;
                self.next_id += 1;
                *slot = id;
                self.tracks.push(Track {
                    id,
                    bbox: detections[detection],
                    first_seen: timestamp,
                    last_seen: timestamp,
                    hits: 1,
                    misses: 0,
                });
            }
        }
        for track in self.tracks.iter_mut() {
            if track.last_seen < timestamp {
                track.misses += 1;
            }
        }
        self.tracks.retain(|track| track.misses <= self.max_age);
        assigned
    }

    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_identity_across_moving_frames() {
        let mut tracker = Tracker::new(0.3, 2);
        let a = tracker.update(0.0, &[[0.0, 0.0, 10.0, 10.0]]);
        let b = tracker.update(1.0, &[[1.0, 0.0, 11.0, 10.0]]);
        assert_eq!(a, b);
        assert_eq!(tracker.tracks().len(), 1);
        assert_eq!(tracker.tracks()[0].hits, 2);
        assert_eq!(tracker.tracks()[0].first_seen, 0.0);
        assert_eq!(tracker.tracks()[0].last_seen, 1.0);
    }

    #[test]
    fn disjoint_detection_starts_a_new_track() {
        let mut tracker = Tracker::new(0.3, 2);
        tracker.update(0.0, &[[0.0, 0.0, 10.0, 10.0]]);
        let ids = tracker.update(1.0, &[[100.0, 100.0, 110.0, 110.0]]);
        assert_eq!(ids, vec![2]);
        assert_eq!(tracker.tracks().len(), 2);
    }

    #[test]
    fn short_gaps_survive_but_long_gaps_expire() {
        let mut tracker = Tracker::new(0.3, 1);
        tracker.update(0.0, &[[0.0, 0.0, 10.0, 10.0]]);
        tracker.update(1.0, &[]);
        assert_eq!(tracker.tracks().len(), 1);
        assert_eq!(tracker.update(2.0, &[[0.0, 0.0, 10.0, 10.0]]), vec![1]);
        tracker.update(3.0, &[]);
        tracker.update(4.0, &[]);
        assert!(tracker.tracks().is_empty());
    }

    #[test]
    fn simultaneous_objects_get_distinct_ids() {
        let mut tracker = Tracker::new(0.5, 0);
        let ids = tracker.update(0.0, &[[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]]);
        assert_eq!(ids, vec![1, 2]);
        let next = tracker.update(0.5, &[[50.0, 50.0, 60.0, 60.0], [0.0, 0.0, 10.0, 10.0]]);
        assert_eq!(next, vec![2, 1]);
    }
}
