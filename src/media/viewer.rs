//! Self-contained HTML viewer for observation artifacts.
//!
//! Ports the legacy `openvision.core.viewer` behavior without OpenCV: saved
//! JPEG keyframes are embedded as base64 data URIs alongside the summary and
//! transcript, producing one portable `viewer.html` file.

use base64::Engine;

pub struct ViewerFrame<'a> {
    pub index: usize,
    pub timestamp: f64,
    pub jpeg: &'a [u8],
}

pub struct ViewerTranscript<'a> {
    pub start: f64,
    pub text: &'a str,
}

fn escape(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn clock(seconds: f64) -> String {
    let total = seconds.max(0.0) as u64;
    let (h, m, s) = (total / 3600, (total % 3600) / 60, total % 60);
    if h > 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

/// Render a standalone HTML viewer. Frame images must be JPEG bytes.
pub fn render_viewer(
    title: &str,
    summary: &str,
    frames: &[ViewerFrame<'_>],
    transcript: &[ViewerTranscript<'_>],
) -> String {
    let engine = base64::engine::general_purpose::STANDARD;
    let mut cards = String::new();
    for frame in frames {
        let b64 = engine.encode(frame.jpeg);
        cards.push_str(&format!(
            r#"
        <div class="frame-card" data-time="{ts:.1}">
            <img src="data:image/jpeg;base64,{b64}" alt="Frame {index}" loading="lazy">
            <div class="frame-ts">{ts:.1}s</div>
        </div>"#,
            ts = frame.timestamp,
            index = frame.index,
        ));
    }
    let summary_html = if summary.trim().is_empty() {
        String::new()
    } else {
        format!(
            r#"<div class="summary"><h2>Summary</h2><p>{}</p></div>"#,
            escape(summary)
        )
    };
    let transcript_html = if transcript.is_empty() {
        String::new()
    } else {
        let mut entries = String::new();
        for seg in transcript {
            entries.push_str(&format!(
                r#"<div class="transcript-entry" data-time="{:.1}"><span class="ts">[{}]</span> {}</div>"#,
                seg.start,
                clock(seg.start),
                escape(seg.text)
            ));
        }
        format!(
            r#"<div class="transcript"><h2>Transcript</h2><div class="transcript-entries">{entries}</div></div>"#
        )
    };
    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0a0a0a; color: #e0e0e0; padding: 20px; }}
h1 {{ text-align: center; margin-bottom: 20px; color: #4fc3f7; }}
.frame-count {{ text-align: center; color: #666; font-size: 13px; margin-bottom: 20px; }}
.summary {{ max-width: 800px; margin: 0 auto 30px; padding: 16px; background: #1a1a1a; border-radius: 8px; border-left: 3px solid #4fc3f7; }}
.summary h2 {{ font-size: 14px; color: #4fc3f7; margin-bottom: 8px; }}
.summary p {{ line-height: 1.6; }}
.frames {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 16px; max-width: 1200px; margin: 0 auto 30px; }}
.frame-card {{ position: relative; border-radius: 8px; overflow: hidden; background: #1a1a1a; }}
.frame-card img {{ width: 100%; display: block; }}
.frame-ts {{ position: absolute; bottom: 8px; left: 8px; background: rgba(0,0,0,0.8); color: #4fc3f7; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-family: monospace; }}
.transcript {{ max-width: 800px; margin: 0 auto; }}
.transcript h2 {{ color: #4fc3f7; margin-bottom: 12px; }}
.transcript-entries {{ background: #1a1a1a; border-radius: 8px; padding: 16px; max-height: 400px; overflow-y: auto; }}
.transcript-entry {{ padding: 4px 0; line-height: 1.5; font-size: 14px; }}
.ts {{ color: #4fc3f7; font-family: monospace; font-size: 12px; margin-right: 8px; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="frame-count">{count} keyframes</div>
{summary_html}
<div class="frames">{cards}</div>
{transcript_html}
</body>
</html>
"#,
        title = escape(title),
        count = frames.len(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_frames_summary_and_transcript() {
        let jpeg = [0xffu8, 0xd8, 0xff, 0xd9];
        let frames = [ViewerFrame { index: 0, timestamp: 1.5, jpeg: &jpeg }];
        let transcript = [ViewerTranscript { start: 65.0, text: "hello <world> & \"friends\"" }];
        let html = render_viewer("Test <Viewer>", "summary <b>", &frames, &transcript);
        assert!(html.starts_with("<!DOCTYPE html>"));
        assert!(html.contains("<title>Test &lt;Viewer&gt;</title>"));
        assert!(html.contains("<h1>Test &lt;Viewer&gt;</h1>"));
        assert!(html.contains("data:image/jpeg;base64,/9j/2Q=="));
        assert!(html.contains("data-time=\"1.5\""));
        assert!(html.contains("1 keyframes"));
        assert!(html.contains("<p>summary &lt;b&gt;</p>"));
        assert!(html.contains("[01:05]"));
        assert!(html.contains("hello &lt;world&gt; &amp; &quot;friends&quot;"));
    }

    #[test]
    fn omits_empty_sections_and_escapes_clock() {
        let html = render_viewer("t", "", &[], &[]);
        assert!(!html.contains("class=\"summary\""));
        assert!(!html.contains("class=\"transcript\""));
        assert_eq!(clock(0.0), "00:00");
        assert_eq!(clock(3661.0), "01:01:01");
    }
}
