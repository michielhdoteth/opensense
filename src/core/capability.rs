//! Hardware and runtime capability discovery.
//!
//! Distinguishes *presence* (a GPU was detected) from *usable acceleration*
//! (a backend that can actually execute on it was validated). Anything not
//! validated in this environment is labelled `experimental` or `untested`.

use std::process::Command;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolReport {
    pub name: String,
    pub found: bool,
    pub path: Option<String>,
    pub version: Option<String>,
}

impl ToolReport {
    pub fn detect(name: &str, path_override: Option<&str>, version_args: &[&str]) -> ToolReport {
        let resolved = match path_override {
            Some(p) => Some(p.to_string()),
            None => which::which(name).ok().map(|p| p.to_string_lossy().to_string()),
        };
        let (found, version) = match &resolved {
            Some(p) => {
                let mut cmd = Command::new(p);
                cmd.args(version_args);
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
                }
                match cmd.output() {
                    Ok(out) => {
                        let text = String::from_utf8_lossy(&out.stdout);
                        let first = text.lines().next().unwrap_or("").trim().to_string();
                        (out.status.success() || !first.is_empty(), if first.is_empty() { None } else { Some(first) })
                    }
                    Err(_) => (false, None),
                }
            }
            None => (false, None),
        };
        ToolReport { name: name.to_string(), found, path: resolved, version }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapter {
    pub name: String,
    pub backend: String,
    /// "detected" only means the device is visible; execution is not implied.
    pub state: String,
    pub memory_mb: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareReport {
    pub os: String,
    pub arch: String,
    pub logical_cores: usize,
    pub available_ram_mb: Option<u64>,
    pub gpus: Vec<GpuAdapter>,
    pub ffmpeg_hwaccels: Vec<String>,
    pub cpu_baseline: String,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendStatus {
    pub name: String,
    pub kind: String,
    pub configured: bool,
    /// "available", "not_configured", "unreachable", "unverified"
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityReport {
    pub schema_version: String,
    pub openvision_version: String,
    pub hardware: HardwareReport,
    pub tools: Vec<ToolReport>,
    pub selected_device: String,
    pub selected_device_reason: String,
    pub fallback_reason: Option<String>,
    pub backends: Vec<BackendStatus>,
    /// Explicit support labels for the target matrix on this machine.
    pub acceleration_matrix: Vec<AccelerationRow>,
    pub python_required: bool,
    pub server_bind_default: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccelerationRow {
    pub platform: String,
    pub inference: String,
    pub decode: String,
    /// "tested", "experimental", "unavailable", "untested"
    pub status: String,
    pub evidence: String,
}

fn available_ram_mb() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        unsafe {
            let mut status: MEMORYSTATUSEX = std::mem::zeroed();
            status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            if GlobalMemoryStatusEx(&mut status) != 0 {
                return Some((status.ullAvailPhys / (1024 * 1024)) as u64);
            }
        }
        None
    }
    #[cfg(not(windows))]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    let kb: u64 = rest.trim().split_whitespace().next()?.parse().ok()?;
                    return Some(kb / 1024);
                }
            }
        }
        None
    }
}

fn detect_nvidia() -> Vec<GpuAdapter> {
    let mut out = Vec::new();
    if let Ok(bin) = which::which("nvidia-smi") {
        let mut cmd = Command::new(bin);
        cmd.args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        if let Ok(o) = cmd.output() {
            if o.status.success() {
                for line in String::from_utf8_lossy(&o.stdout).lines() {
                    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                    if parts.len() == 2 {
                        out.push(GpuAdapter {
                            name: parts[0].to_string(),
                            backend: "cuda".to_string(),
                            state: "detected (execution not validated by doctor)".to_string(),
                            memory_mb: parts[1].parse::<u64>().ok(),
                        });
                    }
                }
            }
        }
    }
    // Apple Silicon / AMD presence hints, without claiming usability.
    #[cfg(target_os = "macos")]
    {
        out.push(GpuAdapter {
            name: "Apple GPU (Metal candidate)".to_string(),
            backend: "metal".to_string(),
            state: "detected (execution not validated by doctor)".to_string(),
            memory_mb: None,
        });
    }
    out
}

fn detect_ffmpeg_hwaccels(ffmpeg: &Option<String>) -> Vec<String> {
    let bin = ffmpeg.clone().or_else(|| which::which("ffmpeg").ok().map(|p| p.to_string_lossy().to_string()));
    let Some(bin) = bin else { return Vec::new() };
    let mut cmd = Command::new(bin);
    cmd.args(["-hide_banner", "-hwaccels"]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    match cmd.output() {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout)
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty() && !l.starts_with("Hardware acceleration"))
            .collect(),
        _ => Vec::new(),
    }
}

fn managed_backend_status(
    name: &str,
    kind: &str,
    env_key: &str,
    default_binary: &str,
    model_kind: &str,
    model_count: usize,
    hint: &str,
) -> BackendStatus {
    let binary_ready = std::env::var(env_key)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(|v| std::path::Path::new(v.trim()).is_file())
        .unwrap_or_else(|| which::which(default_binary).is_ok());
    let (status, note) = if model_count > 0 && binary_ready {
        (
            "available",
            format!(
                "{model_count} discovered {model_kind} model(s); {default_binary} found. Launched on demand by `--provider local-managed`"
            ),
        )
    } else if model_count == 0 {
        (
            "not_configured",
            format!("No {model_kind} model discovered. {hint}"),
        )
    } else {
        (
            "unavailable",
            format!(
                "{model_count} {model_kind} model(s) discovered, but '{default_binary}' was not found on PATH or via {env_key}"
            ),
        )
    };
    BackendStatus {
        name: name.into(),
        kind: kind.into(),
        configured: model_count > 0 && binary_ready,
        status: status.into(),
        endpoint: None,
        note: Some(note),
    }
}

/// Build the full capability report. `requested_device` may be `auto`.
pub fn probe_capabilities(ffmpeg: Option<&str>, ffprobe: Option<&str>, requested_device: &str) -> CapabilityReport {
    let ffmpeg_tool = ToolReport::detect("ffmpeg", ffmpeg, &["-version"]);
    let ffprobe_tool = ToolReport::detect("ffprobe", ffprobe, &["-version"]);
    let gpus = detect_nvidia();
    let hwaccels = detect_ffmpeg_hwaccels(&ffmpeg_tool.path);
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();

    let (selected, reason, fallback) = select_device(requested_device, &gpus, &hwaccels, cores);
    let local_models = crate::models::discover_models(&[]);

    let matrix = vec![
        AccelerationRow {
            platform: format!("{os}/{arch} CPU"),
            inference: "service adapters + CPU-native orchestration".into(),
            decode: "FFmpeg CPU decode (sequential, bounded)".into(),
            status: if ffmpeg_tool.found { "tested".into() } else { "unavailable".into() },
            evidence: if ffmpeg_tool.found {
                "exercised by the Rust test suite and CLI e2e run".into()
            } else {
                "ffmpeg not found on PATH".into()
            },
        },
        AccelerationRow {
            platform: "NVIDIA CUDA".into(),
            inference: "external provider (llama.cpp server / compatible)".into(),
            decode: "NVDEC via ffmpeg -hwaccel cuda".into(),
            status: if gpus.iter().any(|g| g.backend == "cuda") {
                "experimental".into()
            } else {
                "unavailable".into()
            },
            evidence: if gpus.iter().any(|g| g.backend == "cuda") {
                format!(
                    "adapter detected ({}) but no CUDA execution was benchmarked in this run",
                    gpus[0].name
                )
            } else {
                "no NVIDIA adapter detected".into()
            },
        },
        AccelerationRow {
            platform: "AMD (Vulkan/ROCm)".into(),
            inference: "external provider".into(),
            decode: "platform decoder when ffmpeg reports it".into(),
            status: "unavailable".into(),
            evidence: "not validated in this environment".into(),
        },
        AccelerationRow {
            platform: "Intel (OpenVINO/Vulkan/QuickSync)".into(),
            inference: "external provider".into(),
            decode: "platform decoder when ffmpeg reports it".into(),
            status: "unavailable".into(),
            evidence: "not validated in this environment".into(),
        },
        AccelerationRow {
            platform: "Apple Silicon (Metal/VideoToolbox)".into(),
            inference: "external provider".into(),
            decode: "VideoToolbox when ffmpeg reports it".into(),
            status: if os == "macos" { "experimental".into() } else { "unavailable".into() },
            evidence: if os == "macos" {
                "platform detected; not validated by this Windows run".into()
            } else {
                "not an Apple platform".into()
            },
        },
    ];

    CapabilityReport {
        schema_version: crate::core::events::SCHEMA_VERSION.to_string(),
        openvision_version: env!("CARGO_PKG_VERSION").to_string(),
        hardware: HardwareReport {
            os,
            arch,
            logical_cores: cores,
            available_ram_mb: available_ram_mb(),
            gpus,
            ffmpeg_hwaccels: hwaccels,
            cpu_baseline: "CPU-only baseline is always supported".into(),
            notes: vec![
                "Hardware presence is reported separately from validated acceleration.".into(),
                "No media is uploaded to a remote provider unless explicitly configured.".into(),
            ],
        },
        tools: vec![ffmpeg_tool, ffprobe_tool],
        selected_device: selected,
        selected_device_reason: reason,
        fallback_reason: fallback,
        backends: vec![
            BackendStatus {
                name: "raw".into(),
                kind: "baseline".into(),
                configured: true,
                status: "available".into(),
                endpoint: None,
                note: Some("Emits frame evidence without model inference".into()),
            },
            BackendStatus {
                name: "openai-compatible VLM".into(),
                kind: "vlm".into(),
                configured: std::env::var("OPENVISION_VLM_BASE_URL").map(|v| !v.trim().is_empty()).unwrap_or(false),
                status: if std::env::var("OPENVISION_VLM_BASE_URL").map(|v| !v.trim().is_empty()).unwrap_or(false) {
                    "unverified".into()
                } else {
                    "not_configured".into()
                },
                endpoint: std::env::var("OPENVISION_VLM_BASE_URL").ok(),
                note: Some("Set OPENVISION_VLM_BASE_URL to a llama.cpp/LM Studio/vLLM compatible server".into()),
            },
            BackendStatus {
                name: "whisper.cpp server".into(),
                kind: "stt".into(),
                configured: std::env::var("OPENVISION_STT_URL").map(|v| !v.trim().is_empty()).unwrap_or(false),
                status: if std::env::var("OPENVISION_STT_URL").map(|v| !v.trim().is_empty()).unwrap_or(false) {
                    "unverified".into()
                } else {
                    "not_configured".into()
                },
                endpoint: std::env::var("OPENVISION_STT_URL").ok(),
                note: Some("Set OPENVISION_STT_URL to a whisper.cpp server endpoint".into()),
            },
            managed_backend_status(
                "local-managed VLM",
                "vlm",
                "OPENVISION_LLAMA_SERVER",
                "llama-server",
                "VLM",
                local_models.counts.vlm,
                "Add GGUF weights + mmproj to OPENVISION_MODEL_DIRS or a local cache (see `openvision models`).",
            ),
            managed_backend_status(
                "local-managed STT",
                "stt",
                "OPENVISION_WHISPER_SERVER",
                "whisper-server",
                "whisper",
                local_models.counts.whisper,
                "Add a whisper.cpp ggml model to OPENVISION_MODEL_DIRS or a local cache (see `openvision models`).",
            ),
        ],
        acceleration_matrix: matrix,
        python_required: false,
        server_bind_default: "127.0.0.1:8765".into(),
    }
}

fn select_device(requested: &str, gpus: &[GpuAdapter], hwaccels: &[String], cores: usize) -> (String, String, Option<String>) {
    match requested {
        "cpu" => ("cpu".into(), "explicitly requested".into(), None),
        "auto" => {
            let has_cuda = gpus.iter().any(|g| g.backend == "cuda");
            let ffmpeg_has_cuda = hwaccels.iter().any(|h| h == "cuda");
            if has_cuda && ffmpeg_has_cuda {
                (
                    "cpu".into(),
                    format!("CPU baseline with {} logical cores (GPU adapters detected but model execution is via an explicitly configured external provider)", cores),
                    Some("Auto-selected CPU for in-process execution; CUDA path requires a configured provider and is experimental".into()),
                )
            } else if has_cuda {
                (
                    "cpu".into(),
                    format!("CPU baseline with {} logical cores", cores),
                    Some("NVIDIA adapter detected but ffmpeg reports no cuda hwaccel; staying on CPU".into()),
                )
            } else {
                (format!("cpu ({cores} logical cores)"), "CPU baseline selected".into(), None)
            }
        }
        other => (
            other.to_string(),
            format!("explicitly requested device '{other}'"),
            Some(format!("device '{other}' is not validated for in-process execution; inference uses the configured provider; decode stays on ffmpeg CPU unless supported")),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_has_stable_fields() {
        let r = probe_capabilities(None, None, "auto");
        assert!(!r.hardware.os.is_empty());
        assert!(r.hardware.logical_cores >= 1);
        assert!(!r.python_required);
        assert!(r.backends.iter().any(|b| b.name == "raw"));
        let json = serde_json::to_value(&r).unwrap();
        assert_eq!(json["schema_version"], "2.0");
        assert!(json["tools"].is_array());
    }
}
