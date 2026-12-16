//! Generates deterministic synthetic fixtures for OpenVision benchmarks and tests.
//!
//! Usage (from repository root):
//!   cargo run --example generate_fixtures
//!
//! Requires `ffmpeg` on PATH (override with `OPENVISION_FFMPEG`). Set
//! `OPENVISION_FIXTURE_DIR` to write somewhere other than `benchmarks/fixtures`.
//! Every clip is built from FFmpeg lavfi sources and the OCR card is rendered
//! with a built-in bitmap font, so no third-party media is redistributed.
//! `spoken_slides.mp4` is a pre-generated synthetic narration fixture committed
//! alongside the ground truth in `benchmarks/scenarios/spoken-slides.json` and
//! is left untouched by this generator.

use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

fn ffmpeg_bin() -> String {
    std::env::var("OPENVISION_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_string())
}

fn run_ffmpeg(dir: &Path, args: &[String]) -> Result<(), String> {
    let status = Command::new(ffmpeg_bin())
        .current_dir(dir)
        .args(args)
        .status()
        .map_err(|e| format!("failed to launch ffmpeg: {e}"))?;
    if !status.success() {
        return Err(format!("ffmpeg exited with {status}: {}", args.join(" ")));
    }
    Ok(())
}

fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

fn remove_temps(paths: &[PathBuf]) {
    for p in paths {
        if let Err(e) = std::fs::remove_file(p) {
            if e.kind() != io::ErrorKind::NotFound {
                eprintln!("warning: could not remove {}: {e}", p.display());
            }
        }
    }
}

fn generate(dir: &Path) -> Result<(), String> {
    // 1. Screen recording: 20s 1280x720 30fps, static dashboard with a brief
    //    red error dialog appearing at t=12s and a green status change at t=14s.
    let vf_screen: String = [
        "drawbox=x=0:y=0:w=1280:h=70:color=0x1b2a3a:t=fill",
        "drawbox=x=80:y=110:w=1120:h=110:color=0x1f3a5f:t=fill",
        "drawbox=x=80:y=250:w=340:h=390:color=0x2a2a2a:t=fill",
        "drawbox=x=460:y=250:w=740:h=390:color=0x222222:t=fill",
        "drawbox=x=100:y=270:w=290:h=30:color=0x3a5a7a:t=fill",
        "drawbox=x=100:y=320:w=260:h=30:color=0x3a5a7a:t=fill",
        "drawbox=x=100:y=370:w=280:h=30:color=0x3a5a7a:t=fill",
        "drawbox=x=500:y=290:w=660:h=16:color=0x4a6a8a:t=fill",
        "drawbox=x=500:y=330:w=560:h=16:color=0x4a6a8a:t=fill",
        "drawbox=x=760:y=110:w=440:h=110:color=0xcc2222:t=fill:enable='gte(t,12)'",
        "drawbox=x=790:y=145:w=380:h=40:color=0xffffff:t=fill:enable='gte(t,12)'",
        "drawbox=x=790:y=145:w=120:h=40:color=0xcc2222:t=fill:enable='gte(t,12)'",
        "drawbox=x=80:y=110:w=220:h=110:color=0x3a8f5a:t=fill:enable='gte(t,14)'",
    ]
    .join(",");
    run_ffmpeg(
        dir,
        &[
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=0x101820:s=1280x720:r=30:d=20",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=20",
            "-vf", &vf_screen,
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-g", "30",
            "-c:a", "aac", "-b:a", "64k", "-shortest",
            "screen_recording.mp4",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect::<Vec<_>>(),
    )?;

    // 2. Static slide: 15s 1280x720 30fps, no motion after the first frame.
    let vf_slide = "drawbox=x=120:y=120:w=1040:h=90:color=0x223344:t=fill,\
        drawbox=x=120:y=260:w=900:h=24:color=0x556677:t=fill,\
        drawbox=x=120:y=320:w=820:h=24:color=0x556677:t=fill,\
        drawbox=x=120:y=380:w=700:h=24:color=0x556677:t=fill";
    run_ffmpeg(
        dir,
        &args(&[
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=0xf4f1e8:s=1280x720:r=30:d=15",
            "-vf", vf_slide,
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-g", "30",
            "static_slide.mp4",
        ]),
    )?;

    // 3. Rotated phone capture: 640x360 coded with a 90-degree display rotation
    //    (display 360x640), slow moving bar, no audio.
    let tmp_rotated = dir.join("_rotated_base.mp4");
    let vf_rotated = "drawbox=x=40:y=60:w=180:h=180:color=0xe0a030:t=fill,\
        drawbox=x=60:y=300:w=180:h=120:color=0x3080e0:t=fill:enable='gte(t,5)'";
    let rot = run_ffmpeg(
        dir,
        &args(&[
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=0x203040:s=640x360:r=30:d=10",
            "-vf", vf_rotated,
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-g", "30",
            "_rotated_base.mp4",
        ]),
    );
    if let Err(e) = rot {
        remove_temps(&[tmp_rotated]);
        return Err(e);
    }
    let rot2 = run_ffmpeg(
        dir,
        &args(&[
            "-hide_banner", "-loglevel", "error", "-y",
            "-display_rotation", "90", "-i", "_rotated_base.mp4",
            "-c", "copy", "-map_metadata", "-1", "rotated_phone.mp4",
        ]),
    );
    if let Err(e) = rot2 {
        remove_temps(&[tmp_rotated]);
        return Err(e);
    }
    remove_temps(&[tmp_rotated]);

    // 4. VFR capture: 6s at 10fps followed by 6s at 30fps in one stream.
    let tmp_a = dir.join("_vfr_a.mp4");
    let tmp_b = dir.join("_vfr_b.mp4");
    let tmp_list = dir.join("_vfr_list.txt");
    let vf_va = "drawbox=x=50:y=50:w=200:h=200:color=0x40c080:t=fill:enable='gte(t,3)'";
    let vf_vb = "drawbox=x=300:y=100:w=200:h=200:color=0xc08040:t=fill:enable='gte(t,3)'";
    let vfr = (|| -> Result<(), String> {
        run_ffmpeg(
            dir,
            &args(&[
                "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=0x182030:s=640x360:r=10:d=6",
                "-vf", vf_va,
                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-g", "10",
                "_vfr_a.mp4",
            ]),
        )?;
        run_ffmpeg(
            dir,
            &args(&[
                "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=0x182030:s=640x360:r=30:d=6",
                "-vf", vf_vb,
                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-g", "30",
                "_vfr_b.mp4",
            ]),
        )?;
        let a = tmp_a.to_string_lossy().replace('\\', "/");
        let b = tmp_b.to_string_lossy().replace('\\', "/");
        std::fs::write(&tmp_list, format!("file '{a}'\nfile '{b}'\n"))
            .map_err(|e| format!("failed to write concat list: {e}"))?;
        run_ffmpeg(
            dir,
            &args(&[
                "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", "_vfr_list.txt",
                "-c", "copy", "vfr_capture.mp4",
            ]),
        )
    })();
    remove_temps(&[tmp_a, tmp_b, tmp_list]);
    vfr?;

    // 5. Silent clip: 8s 640x360 30fps with motion, no audio track.
    let vf_silent = "drawbox=x=40:y=60:w=140:h=140:color=0xe04040:t=fill:enable='between(t,1,3)',\
        drawbox=x=240:y=120:w=140:h=140:color=0x40e060:t=fill:enable='between(t,4,6)',\
        drawbox=x=440:y=160:w=140:h=140:color=0x4060e0:t=fill:enable='gte(t,6)'";
    run_ffmpeg(
        dir,
        &args(&[
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=0x101010:s=640x360:r=30:d=8",
            "-vf", vf_silent,
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-g", "30",
            "silent_clip.mp4",
        ]),
    )?;

    // 6. Still image: 1280x720 PNG.
    let vf_still = "drawbox=x=100:y=100:w=500:h=300:color=0x2a7fd0:t=fill,\
        drawbox=x=680:y=180:w=500:h=360:color=0xd07f2a:t=fill";
    run_ffmpeg(
        dir,
        &args(&[
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=0x0e1620:s=1280x720",
            "-vf", vf_still,
            "-frames:v", "1", "still.png",
        ]),
    )?;

    // 7. Audio-only file: 12s tone, AAC in M4A.
    run_ffmpeg(
        dir,
        &args(&[
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=16000:duration=12",
            "-c:a", "aac", "-b:a", "64k", "audio_only.m4a",
        ]),
    )?;

    // 8. Corrupted input: an MP4 ftyp box followed by deterministic garbage bytes.
    let mut corrupt = vec![
        0, 0, 0, 0x18, b'f', b't', b'y', b'p', b'm', b'p', b'4', b'2',
    ];
    for i in 1..=192u16 {
        corrupt.push(((i * 37) % 256) as u8);
    }
    std::fs::write(dir.join("corrupted.mp4"), &corrupt)
        .map_err(|e| format!("failed to write corrupted.mp4: {e}"))?;

    // 9. OCR card: deterministic 1280x720 PNG with large high-contrast bitmap
    //    text (rendered in Rust, no external fonts) for OCR/VLM text checks.
    generate_ocr_card(&dir.join("ocr_card.png"))?;

    Ok(())
}

/// 5x7 bitmap glyph rows (five least-significant bits, top row first).
fn glyph(c: char) -> Option<[u8; 7]> {
    Some(match c {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        _ => return None,
    })
}

fn draw_text(
    img: &mut image::RgbImage,
    x: u32,
    y: u32,
    text: &str,
    scale: u32,
    color: image::Rgb<u8>,
) {
    let mut cursor = x;
    for ch in text.chars() {
        if let Some(rows) = glyph(ch) {
            for (row_idx, row) in rows.iter().enumerate() {
                for col in 0..5u32 {
                    if row & (1 << (4 - col)) != 0 {
                        for dy in 0..scale {
                            for dx in 0..scale {
                                let px = cursor + col * scale + dx;
                                let py = y + row_idx as u32 * scale + dy;
                                if px < img.width() && py < img.height() {
                                    img.put_pixel(px, py, color);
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

fn generate_ocr_card(path: &Path) -> Result<(), String> {
    let mut img = image::RgbImage::from_pixel(1280, 720, image::Rgb([14, 22, 32]));
    let white = image::Rgb([255, 255, 255]);
    let amber = image::Rgb([255, 209, 102]);
    // Thin accent bars and two large high-contrast text lines.
    for y in 0..12u32 {
        for x in 0..1280u32 {
            img.put_pixel(x, y, image::Rgb([204, 34, 34]));
            img.put_pixel(x, 719 - y, image::Rgb([58, 143, 90]));
        }
    }
    draw_text(&mut img, 120, 170, "ERROR 503", 14, white);
    draw_text(&mut img, 120, 430, "SERVER DOWN", 10, amber);
    img.save_with_format(path, image::ImageFormat::Png)
        .map_err(|e| format!("failed to write ocr_card.png: {e}"))
}

fn main() {
    let dir = std::env::var("OPENVISION_FIXTURE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("benchmarks")
                .join("fixtures")
        });
    if let Err(e) = std::fs::create_dir_all(&dir) {
        eprintln!("failed to create {}: {e}", dir.display());
        std::process::exit(1);
    }
    match generate(&dir) {
        Ok(()) => {
            println!("Fixtures generated in {}", dir.display());
            println!(
                "spoken_slides.mp4 is pre-generated (synthetic narration); its ground truth lives in benchmarks/scenarios/spoken-slides.json."
            );
        }
        Err(e) => {
            eprintln!("fixture generation failed: {e}");
            std::process::exit(1);
        }
    }
}
