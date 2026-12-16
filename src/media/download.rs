//! Remote media ingestion through an external `yt-dlp` binary.
//!
//! The native runtime never downloads media by itself: when a CLI input is an
//! HTTP(S) URL it invokes `yt-dlp` (an optional external tool, like FFmpeg) to
//! fetch the source into the OpenVision downloads cache, then processes the
//! resulting local file. URLs are validated against the configured scheme
//! allowlist before any process is started, and no shell is involved.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::core::config::openvision_home;
use crate::core::error::{OvError, OvResult};
use crate::media::tool::{resolve_tool, run_with_timeout};
use crate::memory::fingerprint::content_key;

#[derive(Debug, Clone)]
pub struct DownloadOptions {
    /// Override path to the `yt-dlp` executable (`OPENVISION_YTDLP`).
    pub ytdlp: Option<String>,
    /// Allowed URL schemes (lowercase).
    pub allowed_schemes: Vec<String>,
    /// Maximum download size in bytes; 0 disables the limit.
    pub max_bytes: u64,
    /// Netscape cookie file for authenticated sources.
    pub cookies: Option<String>,
    /// Browser name to read cookies from (chrome, firefox, edge, safari).
    pub cookies_from_browser: Option<String>,
    pub timeout_ms: u64,
    /// Override the download cache root (defaults to `$OPENVISION_HOME/downloads`).
    pub download_dir: Option<PathBuf>,
}

impl Default for DownloadOptions {
    fn default() -> Self {
        DownloadOptions {
            ytdlp: None,
            allowed_schemes: vec!["http".to_string(), "https".to_string()],
            max_bytes: 512 * 1024 * 1024,
            cookies: None,
            cookies_from_browser: None,
            timeout_ms: 600_000,
            download_dir: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DownloadedMedia {
    pub path: PathBuf,
    pub source_url: String,
    pub work_dir: PathBuf,
}

/// True when the input looks like a remote HTTP(S) URL.
pub fn is_url(value: &str) -> bool {
    let lower = value.trim().to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// Validate a URL against the scheme allowlist before any download.
pub fn validate_url(url: &str, allowed_schemes: &[String]) -> OvResult<()> {
    let parsed = reqwest::Url::parse(url.trim())
        .map_err(|e| OvError::config(format!("Invalid source URL '{url}': {e}")))?;
    let scheme = parsed.scheme().to_ascii_lowercase();
    if !allowed_schemes.iter().any(|s| s.eq_ignore_ascii_case(&scheme)) {
        return Err(OvError::config(format!(
            "URL scheme '{scheme}' is not allowed; supported schemes: {}",
            allowed_schemes.join(", ")
        )));
    }
    if parsed.host_str().map(str::is_empty).unwrap_or(true) {
        return Err(OvError::config(format!("Source URL '{url}' has no host")));
    }
    Ok(())
}

/// Arguments for one `yt-dlp` download (no shell interpolation).
pub fn ytdlp_args(url: &str, output_template: &Path, opts: &DownloadOptions) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "--no-playlist".into(),
        "--no-progress".into(),
        "--no-warnings".into(),
        "--no-simulate".into(),
        "--merge-output-format".into(),
        "mp4".into(),
        "--print".into(),
        "after_move:filepath".into(),
        "-o".into(),
        output_template.to_string_lossy().to_string(),
    ];
    if opts.max_bytes > 0 {
        args.push("--max-filesize".into());
        args.push(opts.max_bytes.to_string());
    }
    if let Some(cookies) = opts.cookies.as_deref().filter(|v| !v.trim().is_empty()) {
        args.push("--cookies".into());
        args.push(cookies.to_string());
    }
    if let Some(browser) = opts
        .cookies_from_browser
        .as_deref()
        .filter(|v| !v.trim().is_empty())
    {
        args.push("--cookies-from-browser".into());
        args.push(browser.to_string());
    }
    args.push(url.trim().to_string());
    args
}

fn newest_media_file(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.file_stem()
                    .and_then(|s| s.to_str())
                    .map(|s| s == "source")
                    .unwrap_or(false)
        })
        .max_by_key(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
}

/// Download `url` through `yt-dlp` into the OpenVision downloads cache and
/// return the local media path. Re-running the same URL reuses the same
/// directory and lets `yt-dlp` refresh the file.
pub async fn download_url(url: &str, opts: &DownloadOptions) -> OvResult<DownloadedMedia> {
    validate_url(url, &opts.allowed_schemes)?;
    let ytdlp = resolve_tool(opts.ytdlp.as_deref(), "yt-dlp")?;
    let key = content_key("download", url.trim().as_bytes());
    let root = opts
        .download_dir
        .clone()
        .unwrap_or_else(|| openvision_home().join("downloads"));
    let work_dir = root.join(&key[..16]);
    std::fs::create_dir_all(&work_dir).map_err(|e| OvError::io(e.to_string()))?;
    let template = work_dir.join("source.%(ext)s");
    let args = ytdlp_args(url, &template, opts);
    let out = run_with_timeout(
        &ytdlp,
        &args,
        Duration::from_millis(opts.timeout_ms.max(10_000)),
    )
    .await?;
    if !out.ok() {
        return Err(OvError::media_error(format!(
            "yt-dlp could not download {url}: {}",
            out.stderr_tail()
        )));
    }
    let printed = out
        .stdout_str()
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .map(|line| PathBuf::from(line.trim()))
        .filter(|p| p.is_file());
    let path = printed.or_else(|| newest_media_file(&work_dir)).ok_or_else(|| {
        OvError::media_error(format!(
            "yt-dlp reported success but no media file was found in {}",
            work_dir.display()
        ))
    })?;
    Ok(DownloadedMedia { path, source_url: url.trim().to_string(), work_dir })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_http_urls_only() {
        assert!(is_url("https://example.com/v.mp4"));
        assert!(is_url("HTTP://example.com/v.mp4"));
        assert!(!is_url("file:///tmp/v.mp4"));
        assert!(!is_url("C:/media/v.mp4"));
        assert!(!is_url("ftp://example.com/v.mp4"));
    }

    #[test]
    fn validates_scheme_and_host() {
        let allowed = vec!["http".to_string(), "https".to_string()];
        assert!(validate_url("https://example.com/v", &allowed).is_ok());
        assert!(validate_url("http://127.0.0.1:8080/v", &allowed).is_ok());
        let err = validate_url("file:///etc/passwd", &allowed).unwrap_err();
        assert_eq!(err.code, "INVALID_CONFIG");
        assert!(err.message.contains("not allowed"));
        assert!(validate_url("https://", &allowed).is_err());
        assert!(validate_url("not a url", &allowed).is_err());
    }

    #[test]
    fn builds_ytdlp_arguments_without_shell() {
        let opts = DownloadOptions {
            max_bytes: 1024,
            cookies: Some("cookies.txt".into()),
            cookies_from_browser: Some("firefox".into()),
            ..DownloadOptions::default()
        };
        let args = ytdlp_args(
            "https://example.com/watch?v=1",
            Path::new("C:/cache/source.%(ext)s"),
            &opts,
        );
        assert_eq!(args.last().unwrap(), "https://example.com/watch?v=1");
        assert!(args.windows(2).any(|w| w[0] == "-o" && w[1] == "C:/cache/source.%(ext)s"));
        assert!(args.windows(2).any(|w| w[0] == "--max-filesize" && w[1] == "1024"));
        assert!(args.windows(2).any(|w| w[0] == "--cookies" && w[1] == "cookies.txt"));
        assert!(args
            .windows(2)
            .any(|w| w[0] == "--cookies-from-browser" && w[1] == "firefox"));
        assert!(args.iter().any(|a| a == "--no-playlist"));
        assert!(!args.iter().any(|a| a.contains('|') || a.contains('&')));

        let no_limit = DownloadOptions { max_bytes: 0, ..DownloadOptions::default() };
        let args = ytdlp_args("https://example.com/v", Path::new("out.%(ext)s"), &no_limit);
        assert!(!args.iter().any(|a| a == "--max-filesize"));
    }
}
