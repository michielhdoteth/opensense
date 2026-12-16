//! Cheap per-frame observation features.
//!
//! These are deliberately allocation-free over a fixed set of arrays so the
//! cheap pass can run on every observed frame without retaining pixels.

/// Fixed-size cheap feature vector for one frame.
#[derive(Debug, Clone, PartialEq)]
pub struct CheapFeatures {
    /// 8x8 mean luma (global change signal).
    pub luma: [u8; 64],
    /// 16x16 mean luma grid (localised / small-change signal).
    pub grid: [u8; 256],
    /// 64-bit difference hash on a 9x8 luma grid.
    pub dhash: u64,
    /// 4x4x4 quantised RGB histogram (64 bins).
    pub hist: [u8; 64],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChangeScore {
    /// Mean absolute luma difference 0..1.
    pub mean_diff: f32,
    /// Largest 16x16-cell luma difference 0..1 (catches small UI/text changes).
    pub max_block_diff: f32,
    /// 0..1 histogram L1 distance.
    pub hist_distance: f32,
    /// Hamming distance of the 64-bit dHash (0..64).
    pub dhash_hamming: u32,
    /// Cheap grid-based motion direction estimate (normalised cell units, -1..1).
    /// Derived from the centroid shift of brightened vs darkened 16x16 cells;
    /// catches direction reversals without an optical-flow dependency.
    pub motion_dx: f32,
    pub motion_dy: f32,
}

fn luma(r: u8, g: u8, b: u8) -> u8 {
    ((77u32 * r as u32 + 150u32 * g as u32 + 29u32 * b as u32) >> 8) as u8
}

/// Average luma of the block `[x0,x1) x [y0,y1)` in pixel coordinates.
fn block_mean_luma(rgb: &[u8], width: u32, height: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> u8 {
    let mut sum: u64 = 0;
    let mut count: u64 = 0;
    let x1 = x1.min(width);
    let y1 = y1.min(height);
    let mut y = y0;
    while y < y1 {
        let row = (y as usize) * (width as usize) * 3;
        let mut x = x0;
        while x < x1 {
            let i = row + (x as usize) * 3;
            sum += luma(rgb[i], rgb[i + 1], rgb[i + 2]) as u64;
            count += 1;
            x += 1;
        }
        y += 1;
    }
    if count == 0 {
        0
    } else {
        (sum / count) as u8
    }
}

fn cell_bounds(idx: u32, cells: u32, dim: u32) -> (u32, u32) {
    let start = (idx * dim) / cells;
    let end = (((idx + 1) * dim) / cells).max(start + 1);
    (start, end.min(dim))
}

/// Compute cheap features from packed RGB24 pixels.
pub fn compute_features(rgb: &[u8], width: u32, height: u32) -> CheapFeatures {
    let mut luma8 = [0u8; 64];
    let mut grid = [0u8; 256];

    for gy in 0..16u32 {
        let (y0, y1) = cell_bounds(gy, 16, height);
        for gx in 0..16u32 {
            let (x0, x1) = cell_bounds(gx, 16, width);
            let v = block_mean_luma(rgb, width, height, x0, y0, x1, y1);
            grid[(gy * 16 + gx) as usize] = v;
        }
    }
    for gy in 0..8u32 {
        for gx in 0..8u32 {
            // Aggregate the 2x2 corresponding 16x16 cells.
            let mut sum = 0u32;
            for dy in 0..2 {
                for dx in 0..2 {
                    sum += grid[((gy * 2 + dy) * 16 + (gx * 2 + dx)) as usize] as u32;
                }
            }
            luma8[(gy * 8 + gx) as usize] = (sum / 4) as u8;
        }
    }

    // dHash: compare 9 columns x 8 rows of luma8-derived columns.
    let mut dhash: u64 = 0;
    let mut bit = 0u32;
    for gy in 0..8u32 {
        for gx in 0..8u32 {
            let left = luma8[(gy * 8 + gx) as usize] as i32;
            let right = if gx < 7 {
                luma8[(gy * 8 + gx + 1) as usize] as i32
            } else {
                // rightmost comparison uses the 16x16 grid's last column
                grid[(gy * 2 * 16 + 15) as usize] as i32
            };
            if left > right {
                dhash |= 1u64 << bit;
            }
            bit += 1;
        }
    }

    let mut hist = [0u8; 64];
    let total_pixels = (width as u64) * (height as u64);
    if total_pixels > 0 && rgb.len() >= (total_pixels as usize) * 3 {
        let step_y = (height / 48).max(1);
        let step_x = (width / 48).max(1);
        let mut counts = [0u32; 64];
        let mut sampled = 0u32;
        let mut y = 0u32;
        while y < height {
            let row = (y as usize) * (width as usize) * 3;
            let mut x = 0u32;
            while x < width {
                let i = row + (x as usize) * 3;
                let r = (rgb[i] >> 6) as usize;
                let g = (rgb[i + 1] >> 6) as usize;
                let b = (rgb[i + 2] >> 6) as usize;
                counts[r * 16 + g * 4 + b] += 1;
                sampled += 1;
                x += step_x;
            }
            y += step_y;
        }
        if sampled > 0 {
            for i in 0..64 {
                hist[i] = (((counts[i] as u64 * 255) / sampled as u64).min(255)) as u8;
            }
        }
    }

    CheapFeatures { luma: luma8, grid, dhash, hist }
}

/// Compare two frames' features.
pub fn change_score(prev: &CheapFeatures, cur: &CheapFeatures) -> ChangeScore {
    let mut sum: u32 = 0;
    for i in 0..64 {
        sum += (prev.luma[i] as i32 - cur.luma[i] as i32).unsigned_abs();
    }
    let mean_diff = (sum as f32 / 64.0) / 255.0;

    let mut max_block: u32 = 0;
    for i in 0..256 {
        let d = (prev.grid[i] as i32 - cur.grid[i] as i32).unsigned_abs();
        if d > max_block {
            max_block = d;
        }
    }
    let max_block_diff = (max_block as f32) / 255.0;

    let mut hist_l1: u32 = 0;
    let mut hist_total: u32 = 0;
    for i in 0..64 {
        hist_l1 += (prev.hist[i] as i32 - cur.hist[i] as i32).unsigned_abs() as u32;
        hist_total += prev.hist[i] as u32;
    }
    // Normalised histograms (each sums to ~255): half the L1 distance lies in 0..1.
    let hist_distance = if hist_total > 0 {
        (hist_l1 as f32 / (2.0 * hist_total as f32)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let dhash_hamming = (prev.dhash ^ cur.dhash).count_ones();

    // Direction estimate: where luma increased vs where it decreased. A moving
    // bright box yields opposite centroids; their difference points along the
    // motion vector. This is a deterministic, allocation-free proxy for coarse
    // optical flow adequate for direction reversal detection.
    let mut pos_w = 0.0f64;
    let mut pos_x = 0.0f64;
    let mut pos_y = 0.0f64;
    let mut neg_w = 0.0f64;
    let mut neg_x = 0.0f64;
    let mut neg_y = 0.0f64;
    for gy in 0..16usize {
        for gx in 0..16usize {
            let idx = gy * 16 + gx;
            let diff = cur.grid[idx] as f64 - prev.grid[idx] as f64;
            if diff > 4.0 {
                pos_w += diff;
                pos_x += diff * gx as f64;
                pos_y += diff * gy as f64;
            } else if diff < -4.0 {
                let w = -diff;
                neg_w += w;
                neg_x += w * gx as f64;
                neg_y += w * gy as f64;
            }
        }
    }
    let (motion_dx, motion_dy) = if pos_w > 1.0 && neg_w > 1.0 {
        let dx = (pos_x / pos_w - neg_x / neg_w) as f32 / 7.5;
        let dy = (pos_y / pos_w - neg_y / neg_w) as f32 / 7.5;
        (dx, dy)
    } else {
        (0.0, 0.0)
    };

    ChangeScore { mean_diff, max_block_diff, hist_distance, dhash_hamming, motion_dx, motion_dy }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let mut v = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            v.extend_from_slice(&rgb);
        }
        v
    }

    #[test]
    fn identical_frames_have_zero_change() {
        let f = solid(64, 64, [120, 120, 120]);
        let a = compute_features(&f, 64, 64);
        let b = compute_features(&f, 64, 64);
        let s = change_score(&a, &b);
        assert_eq!(s.mean_diff, 0.0);
        assert_eq!(s.max_block_diff, 0.0);
        assert_eq!(s.dhash_hamming, 0);
    }

    #[test]
    fn small_corner_change_is_detected_by_block_signal() {
        let base = solid(320, 180, [20, 20, 20]);
        let mut changed = base.clone();
        // Flip a 24x12 patch in the bottom-right corner to bright text-like pixels.
        for y in 150..162u32 {
            for x in 280..304u32 {
                let i = ((y * 320 + x) * 3) as usize;
                changed[i] = 240;
                changed[i + 1] = 240;
                changed[i + 2] = 240;
            }
        }
        let a = compute_features(&base, 320, 180);
        let b = compute_features(&changed, 320, 180);
        let s = change_score(&a, &b);
        // Global mean barely moves...
        assert!(s.mean_diff < 0.02, "mean_diff was {}", s.mean_diff);
        // ...but the local 16x16 cell signal catches it.
        assert!(s.max_block_diff > 0.08, "max_block_diff was {}", s.max_block_diff);
    }

    #[test]
    fn scene_change_moves_global_and_histogram_signals() {
        let dark = solid(64, 64, [10, 10, 10]);
        let bright = solid(64, 64, [230, 200, 40]);
        let a = compute_features(&dark, 64, 64);
        let b = compute_features(&bright, 64, 64);
        let s = change_score(&a, &b);
        assert!(s.mean_diff > 0.15);
        assert!(s.hist_distance > 0.5);
    }
}
