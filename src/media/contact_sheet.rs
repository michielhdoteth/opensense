//! Contact sheet composition for `observe --grid`.
//!
//! Tiles selected keyframes into a square grid image with per-cell timestamp
//! labels, matching the legacy contact-sheet behavior without OpenCV/NumPy.
//! Pure Rust using the `image` crate already used for frame artifacts.

use image::{imageops, Rgb, RgbImage};

use crate::core::error::{OvError, OvResult};

/// Legacy grid ceiling: n x n cells must stay a readable image.
pub const MAX_GRID_SIZE: usize = 12;
pub const CELL_WIDTH: u32 = 320;
pub const CELL_HEIGHT: u32 = 180;

/// One source frame for the sheet. `rgb` is tightly packed RGB24.
pub struct ContactFrame<'a> {
    pub rgb: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub timestamp: f64,
}

fn glyph(c: char) -> Option<[u8; 7]> {
    Some(match c {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        's' => [0b00000, 0b00000, 0b01111, 0b10000, 0b01110, 0b00001, 0b11110],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        _ => return None,
    })
}

fn draw_text(sheet: &mut RgbImage, text: &str, x: u32, y: u32, scale: u32, color: Rgb<u8>) {
    let mut cursor = x;
    for c in text.chars() {
        if let Some(rows) = glyph(c) {
            for (row, bits) in rows.iter().enumerate() {
                for col in 0..5u32 {
                    if *bits & (1u8 << (4 - col)) != 0 {
                        for dy in 0..scale {
                            for dx in 0..scale {
                                let px = cursor + col * scale + dx;
                                let py = y + row as u32 * scale + dy;
                                if px < sheet.width() && py < sheet.height() {
                                    sheet.put_pixel(px, py, color);
                                }
                            }
                        }
                    }
                }
            }
        }
        cursor += 6 * scale;
    }
}

fn fill_rect(sheet: &mut RgbImage, x: u32, y: u32, w: u32, h: u32, color: Rgb<u8>) {
    for py in y..(y + h).min(sheet.height()) {
        for px in x..(x + w).min(sheet.width()) {
            sheet.put_pixel(px, py, color);
        }
    }
}

fn stroke_rect(sheet: &mut RgbImage, x: u32, y: u32, w: u32, h: u32, color: Rgb<u8>) {
    for px in x..(x + w).min(sheet.width()) {
        if y < sheet.height() {
            sheet.put_pixel(px, y, color);
        }
        if y + h - 1 < sheet.height() {
            sheet.put_pixel(px, y + h - 1, color);
        }
    }
    for py in y..(y + h).min(sheet.height()) {
        if x < sheet.width() {
            sheet.put_pixel(x, py, color);
        }
        if x + w - 1 < sheet.width() {
            sheet.put_pixel(x + w - 1, py, color);
        }
    }
}

fn to_image(frame: &ContactFrame<'_>) -> OvResult<RgbImage> {
    RgbImage::from_raw(frame.width, frame.height, frame.rgb.to_vec()).ok_or_else(|| {
        OvError::decode_failed(format!(
            "frame buffer is {} bytes but {}x{} RGB requires {}",
            frame.rgb.len(),
            frame.width,
            frame.height,
            frame.width as usize * frame.height as usize * 3
        ))
    })
}

/// Tile frames into a `grid_size` x `grid_size` contact sheet.
///
/// When there are more frames than cells, frames are sampled evenly across the
/// sequence; when there are fewer, the last frame fills the remaining cells.
/// Each cell is aspect-fit and centered, with a timestamp label.
pub fn compose_contact_sheet(
    frames: &[ContactFrame<'_>],
    grid_size: usize,
) -> OvResult<RgbImage> {
    if frames.is_empty() {
        return Err(OvError::config(
            "contact sheet requires at least one selected frame",
        ));
    }
    let grid = grid_size.clamp(1, MAX_GRID_SIZE);
    let cells = grid * grid;
    let selected: Vec<&ContactFrame<'_>> = if frames.len() > cells {
        (0..cells)
            .map(|i| &frames[(i * frames.len()) / cells])
            .collect()
    } else {
        let mut picked: Vec<&ContactFrame<'_>> = frames.iter().collect();
        while picked.len() < cells {
            picked.push(*picked.last().expect("non-empty"));
        }
        picked
    };

    let mut sheet = RgbImage::from_pixel(
        grid as u32 * CELL_WIDTH,
        grid as u32 * CELL_HEIGHT,
        Rgb([12, 12, 12]),
    );

    for (idx, frame) in selected.iter().enumerate() {
        let col = (idx % grid) as u32;
        let row = (idx / grid) as u32;
        let x0 = col * CELL_WIDTH;
        let y0 = row * CELL_HEIGHT;

        let src = to_image(frame)?;
        let scale = f64::min(
            CELL_WIDTH as f64 / src.width() as f64,
            CELL_HEIGHT as f64 / src.height() as f64,
        );
        let new_w = ((src.width() as f64 * scale).round() as u32).clamp(1, CELL_WIDTH);
        let new_h = ((src.height() as f64 * scale).round() as u32).clamp(1, CELL_HEIGHT);
        let resized = imageops::resize(&src, new_w, new_h, imageops::FilterType::Triangle);
        let ox = x0 + (CELL_WIDTH - new_w) / 2;
        let oy = y0 + (CELL_HEIGHT - new_h) / 2;
        imageops::overlay(&mut sheet, &resized, ox as i64, oy as i64);

        let label = format!("{:.1}s", frame.timestamp);
        let label_w = label.chars().count() as u32 * 12 + 6;
        fill_rect(
            &mut sheet,
            x0 + 4,
            y0 + CELL_HEIGHT - 20,
            label_w,
            16,
            Rgb([0, 0, 0]),
        );
        draw_text(
            &mut sheet,
            &label,
            x0 + 7,
            y0 + CELL_HEIGHT - 18,
            2,
            Rgb([255, 255, 255]),
        );
        stroke_rect(
            &mut sheet,
            x0,
            y0,
            CELL_WIDTH,
            CELL_HEIGHT,
            Rgb([80, 80, 80]),
        );
    }
    Ok(sheet)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(width: u32, height: u32, color: [u8; 3]) -> Vec<u8> {
        let mut data = Vec::with_capacity((width * height * 3) as usize);
        for _ in 0..(width * height) {
            data.extend_from_slice(&color);
        }
        data
    }

    #[test]
    fn composes_square_grid_with_expected_dimensions() {
        let red = solid(64, 48, [255, 0, 0]);
        let blue = solid(64, 48, [0, 0, 255]);
        let frames = [
            ContactFrame { rgb: &red, width: 64, height: 48, timestamp: 0.0 },
            ContactFrame { rgb: &blue, width: 64, height: 48, timestamp: 2.5 },
        ];
        let sheet = compose_contact_sheet(&frames, 2).unwrap();
        assert_eq!(sheet.width(), 2 * CELL_WIDTH);
        assert_eq!(sheet.height(), 2 * CELL_HEIGHT);
        // First cell is centered red.
        let (ox, oy) = ((CELL_WIDTH - 240) / 2, (CELL_HEIGHT - 180) / 2);
        let pixel = sheet.get_pixel(ox + 10, oy + 10);
        assert_eq!(*pixel, Rgb([255, 0, 0]));
        // Second cell is the padded last frame, not blue (2 frames fill 4 cells).
        let pixel = sheet.get_pixel(CELL_WIDTH + ox + 10, oy + 10);
        assert_eq!(*pixel, Rgb([0, 0, 255]));
        // Unused bottom row repeats the last frame.
        let pixel = sheet.get_pixel(ox + 10, CELL_HEIGHT + oy + 10);
        assert_eq!(*pixel, Rgb([0, 0, 255]));
    }

    #[test]
    fn samples_evenly_when_more_frames_than_cells() {
        let colors: Vec<Vec<u8>> = (0..9).map(|i| solid(10, 10, [i as u8 * 20, 0, 0])).collect();
        let frames: Vec<ContactFrame<'_>> = colors
            .iter()
            .enumerate()
            .map(|(i, rgb)| ContactFrame { rgb, width: 10, height: 10, timestamp: i as f64 })
            .collect();
        let sheet = compose_contact_sheet(&frames, 2).unwrap();
        // 9 frames into 4 cells: indices 0, 2, 4, 6.
        let expected = [0u8, 2 * 20, 4 * 20, 6 * 20];
        for (idx, value) in expected.iter().enumerate() {
            let col = (idx % 2) as u32;
            let row = (idx / 2) as u32;
            let x = col * CELL_WIDTH + (CELL_WIDTH - 100) / 2 + 5;
            let y = row * CELL_HEIGHT + (CELL_HEIGHT - 100) / 2 + 5;
            assert_eq!(sheet.get_pixel(x, y)[0], *value);
        }
    }

    #[test]
    fn draws_timestamp_label() {
        let white = solid(32, 32, [255, 255, 255]);
        let frames = [ContactFrame { rgb: &white, width: 32, height: 32, timestamp: 12.3 }];
        let sheet = compose_contact_sheet(&frames, 1).unwrap();
        // Label background is black in the bottom-left corner.
        assert_eq!(*sheet.get_pixel(5, CELL_HEIGHT - 15), Rgb([0, 0, 0]));
        // Some glyph pixels are white inside the label.
        let has_white = (CELL_HEIGHT - 18..CELL_HEIGHT - 6).any(|y| {
            (7..70).any(|x| *sheet.get_pixel(x, y) == Rgb([255, 255, 255]))
        });
        assert!(has_white);
    }

    #[test]
    fn rejects_empty_and_malformed_frames() {
        assert!(compose_contact_sheet(&[], 3).is_err());
        let bad = vec![0u8; 5];
        let frames = [ContactFrame { rgb: &bad, width: 4, height: 4, timestamp: 1.0 }];
        let err = compose_contact_sheet(&frames, 1).unwrap_err();
        assert_eq!(err.code, "DECODE_FAILED");
    }
}
