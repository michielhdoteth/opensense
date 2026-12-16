//! Runtime configuration. Precedence: CLI flags > environment > defaults.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::core::error::{OvError, OvResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceChoice {
    Auto,
    Cpu,
    Cuda,
    Vulkan,
    Metal,
    Rocm,
    OpenVino,
}

impl DeviceChoice {
    pub fn parse(s: &str) -> OvResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(DeviceChoice::Auto),
            "cpu" => Ok(DeviceChoice::Cpu),
            "cuda" | "nvidia" => Ok(DeviceChoice::Cuda),
            "vulkan" => Ok(DeviceChoice::Vulkan),
            "metal" => Ok(DeviceChoice::Metal),
            "rocm" | "amd" => Ok(DeviceChoice::Rocm),
            "openvino" | "intel" => Ok(DeviceChoice::OpenVino),
            other => Err(OvError::config(format!(
                "Unknown device '{other}'. Valid: auto, cpu, cuda, vulkan, metal, rocm, openvino"
            ))),
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            DeviceChoice::Auto => "auto",
            DeviceChoice::Cpu => "cpu",
            DeviceChoice::Cuda => "cuda",
            DeviceChoice::Vulkan => "vulkan",
            DeviceChoice::Metal => "metal",
            DeviceChoice::Rocm => "rocm",
            DeviceChoice::OpenVino => "openvino",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BudgetConfig {
    /// Maximum resident frame memory estimate for in-flight work.
    pub max_memory_mb: u64,
    /// Maximum concurrent inference requests for local backends.
    pub max_concurrency: usize,
    /// Maximum queue depth before the scheduler back-pressures.
    pub max_queue: usize,
    /// CPU worker threads (0 = auto).
    pub cpu_threads: usize,
    /// Cap on estimated remote spend per run in USD (None = no cap).
    pub max_cost_usd: Option<f64>,
}

impl Default for BudgetConfig {
    fn default() -> Self {
        BudgetConfig { max_memory_mb: 2048, max_concurrency: 4, max_queue: 64, cpu_threads: 0, max_cost_usd: None }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MediaConfig {
    /// Override path to ffmpeg/ffprobe binaries.
    pub ffmpeg: Option<String>,
    pub ffprobe: Option<String>,
    /// Reject inputs above this duration unless explicitly overridden.
    pub max_duration_seconds: Option<f64>,
    /// Reject inputs above this dimension (decompression-bomb protection).
    pub max_dimension: u32,
    /// Maximum bytes allowed for a remote download.
    pub max_download_bytes: u64,
    /// Allowed URL schemes for remote ingestion.
    pub allowed_url_schemes: Vec<String>,
    /// Permit remote URL sources at all (off by default for the runtime core).
    pub allow_remote: bool,
}

impl Default for MediaConfig {
    fn default() -> Self {
        MediaConfig {
            ffmpeg: None,
            ffprobe: None,
            max_duration_seconds: None,
            max_dimension: 16_384,
            max_download_bytes: 512 * 1024 * 1024,
            allowed_url_schemes: vec!["http".to_string(), "https".to_string()],
            allow_remote: false,
        }
    }
}

/// Effective sampling parameters derived from a policy mode plus overrides.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SamplingConfig {
    /// Canonical mode name.
    pub mode: String,
    /// Cheap-observation sampling rate in frames per second.
    pub observe_fps: f64,
    /// Maximum frames handed to the generative model.
    pub max_frames: usize,
    /// Maximum frames observed in the cheap pass (bounds work on long media).
    pub max_observed_frames: usize,
    /// Maximum dimension of any side of a frame.
    pub max_resolution: u32,
    /// Maximum gap between observations in seconds (coverage anchor spacing).
    pub max_gap_seconds: f64,
    /// Fraction of the frame budget reserved for periodic coverage anchors.
    pub anchor_fraction: f64,
    /// Minimum interval between novelty-triggered selections in seconds.
    pub min_interval_seconds: f64,
    /// Overall pixel-change score threshold (0..1) for novelty selection.
    pub change_threshold: f64,
    /// Localised block-change threshold for small UI/subtitle changes.
    pub local_change_threshold: f64,
    /// Perceptual hash hamming distance threshold (0..64).
    pub dhash_threshold: u32,
    /// Optional wall-clock budget in milliseconds.
    pub wall_clock_budget_ms: Option<u64>,
    /// Explicit list of timestamps to force-sample.
    pub forced_timestamps: Vec<f64>,
    /// Optional output image quality for persisted artifacts (jpeg quality 1-100).
    pub jpeg_quality: u8,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        SamplingConfig {
            mode: "balanced".to_string(),
            observe_fps: 2.0,
            max_frames: 12,
            max_observed_frames: 900,
            max_resolution: 768,
            max_gap_seconds: 15.0,
            anchor_fraction: 0.25,
            min_interval_seconds: 1.5,
            change_threshold: 0.02,
            local_change_threshold: 0.12,
            dhash_threshold: 10,
            wall_clock_budget_ms: None,
            forced_timestamps: Vec::new(),
            jpeg_quality: 88,
        }
    }
}

fn default_stt_provider() -> String {
    "auto".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuntimeConfig {
    pub sampling: SamplingConfig,
    pub budgets: BudgetConfig,
    pub media: MediaConfig,
    pub device: String,
    /// Provider name: `auto`, `raw`, `openai-compatible`, or `local-managed`.
    pub provider: String,
    pub base_url: Option<String>,
    pub model: Option<String>,
    /// STT provider name: `auto` or `local-managed`.
    #[serde(default = "default_stt_provider")]
    pub stt_provider: String,
    /// Resolved STT endpoint (managed sidecar or `OPENVISION_STT_URL`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stt_url: Option<String>,
    /// Optional STT model selector (for managed sidecars, a local model id or path).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stt_model: Option<String>,
    /// Extra model directories for managed sidecar discovery (overrides default roots when non-empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub model_dirs: Vec<PathBuf>,
    /// Internal flag set after managed sidecars have been started for this run.
    #[serde(skip)]
    pub managed_started: bool,
    pub prompt: Option<String>,
    pub question: Option<String>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub transcribe: bool,
    pub raw_frames: bool,
    pub memory: bool,
    pub cache: bool,
    pub force: bool,
    pub cache_dir: PathBuf,
    pub memory_db: PathBuf,
    pub artifacts_dir: Option<PathBuf>,
    pub save_frames: bool,
    pub report: bool,
    /// Compose a contact sheet of selected keyframes.
    pub grid: bool,
    /// Contact sheet grid dimension (n x n).
    pub grid_size: usize,
    /// Save the full soundtrack as `audio.m4a` in the run artifacts directory.
    pub keep_audio: bool,
    /// Write a self-contained HTML viewer of keyframes, summary and transcript.
    pub viewer: bool,
    /// Label transcript segments with speakers using native diarization.
    pub diarize: bool,
    /// Optional ONNX detector applied to selected frames.
    pub dnn_model: Option<PathBuf>,
    /// Fail instead of falling back when a requested accelerator is unavailable.
    pub strict_acceleration: bool,
    pub request_timeout_ms: u64,
    pub retries: u32,
    pub extra_prompt_text: Option<String>,
    /// Optional focus range on the source timeline (seconds).
    pub start_seconds: Option<f64>,
    pub end_seconds: Option<f64>,
    /// Run an optional final synthesis model call over the collected evidence.
    pub synthesize: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        let home = openvision_home();
        RuntimeConfig {
            sampling: SamplingConfig::default(),
            budgets: BudgetConfig::default(),
            media: MediaConfig::default(),
            device: "auto".to_string(),
            provider: "auto".to_string(),
            base_url: None,
            model: None,
            stt_provider: default_stt_provider(),
            stt_url: None,
            stt_model: None,
            model_dirs: Vec::new(),
            managed_started: false,
            prompt: None,
            question: None,
            max_tokens: 1024,
            temperature: 0.1,
            transcribe: true,
            raw_frames: false,
            memory: false,
            cache: true,
            force: false,
            cache_dir: home.join("runs"),
            memory_db: home.join("runs").join("runs.db"),
            artifacts_dir: None,
            save_frames: false,
            report: false,
            grid: false,
            grid_size: 3,
            keep_audio: false,
            viewer: false,
            diarize: false,
            dnn_model: None,
            strict_acceleration: false,
            request_timeout_ms: 120_000,
            retries: 1,
            extra_prompt_text: None,
            start_seconds: None,
            end_seconds: None,
            synthesize: false,
        }
    }
}

/// `OPENVISION_HOME` (or legacy `OPHANIM_HOME`), else `~/.openvision`.
pub fn openvision_home() -> PathBuf {
    if let Ok(h) = std::env::var("OPENVISION_HOME") {
        if !h.trim().is_empty() {
            return PathBuf::from(h);
        }
    }
    if let Ok(h) = std::env::var("OPHANIM_HOME") {
        if !h.trim().is_empty() {
            return PathBuf::from(h);
        }
    }
    home_dir().join(".openvision")
}

fn home_dir() -> PathBuf {
    if let Ok(p) = std::env::var("USERPROFILE") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(p) = std::env::var("HOME") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    PathBuf::from(".")
}

impl RuntimeConfig {
    /// Apply environment overrides for the data home and backend endpoints.
    pub fn with_env(mut self) -> Self {
        let home = openvision_home();
        if self.cache_dir == RuntimeConfig::default().cache_dir {
            self.cache_dir = home.join("runs");
        }
        if self.memory_db == RuntimeConfig::default().memory_db {
            self.memory_db = home.join("runs").join("runs.db");
        }
        if self.base_url.is_none() {
            if let Ok(u) = std::env::var("OPENVISION_VLM_BASE_URL") {
                if !u.trim().is_empty() {
                    self.base_url = Some(u);
                }
            }
        }
        if self.model.is_none() {
            if let Ok(m) = std::env::var("OPENVISION_VLM_MODEL") {
                if !m.trim().is_empty() {
                    self.model = Some(m);
                }
            }
        }
        if self.stt_provider.trim().eq_ignore_ascii_case("auto") {
            if let Ok(p) = std::env::var("OPENVISION_STT_PROVIDER") {
                if !p.trim().is_empty() {
                    self.stt_provider = p;
                }
            }
        }
        if self.stt_model.is_none() {
            if let Ok(m) = std::env::var("OPENVISION_STT_MODEL") {
                if !m.trim().is_empty() {
                    self.stt_model = Some(m);
                }
            }
        }
        self
    }

    pub fn ensure_dirs(&self) -> OvResult<()> {
        std::fs::create_dir_all(&self.cache_dir).map_err(|e| OvError::io(e.to_string()))?;
        if let Some(parent) = self.memory_db.parent() {
            std::fs::create_dir_all(parent).map_err(|e| OvError::io(e.to_string()))?;
        }
        Ok(())
    }

    pub fn validate(&self) -> OvResult<()> {
        if self.sampling.observe_fps <= 0.0 || !self.sampling.observe_fps.is_finite() {
            return Err(OvError::config("fps must be a positive number"));
        }
        if self.sampling.max_frames == 0 {
            return Err(OvError::config("max_frames must be at least 1"));
        }
        if self.sampling.max_resolution < 16 || self.sampling.max_resolution > 8192 {
            return Err(OvError::config("max_resolution must be between 16 and 8192"));
        }
        if self.budgets.max_concurrency == 0 {
            return Err(OvError::config("max_concurrency must be at least 1"));
        }
        if let (Some(s), Some(e)) = (self.start_seconds, self.end_seconds) {
            if s >= e {
                return Err(OvError::config(format!(
                    "--start ({s:.3}s) must be earlier than --end ({e:.3}s)"
                )));
            }
        }
        Ok(())
    }

    /// Cache root directory for content-addressed artifacts.
    pub fn artifacts_root(&self) -> PathBuf {
        self.cache_dir.join("artifacts")
    }

    /// Selected STT model identifier used in inference requests.
    pub fn stt_model_name(&self) -> String {
        self.stt_model
            .clone()
            .or_else(|| std::env::var("OPENVISION_STT_MODEL").ok().filter(|v| !v.trim().is_empty()))
            .unwrap_or_else(|| "whisper-1".to_string())
    }

    pub fn resolve_artifacts_dir(&self, source: &Path, job_id: &str) -> PathBuf {
        match &self.artifacts_dir {
            Some(d) => d.clone(),
            None => self.cache_dir.join(format!(
                "{}-{}",
                source.file_stem().and_then(|s| s.to_str()).unwrap_or("source"),
                &job_id[..job_id.len().min(8)]
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_config() {
        let mut c = RuntimeConfig::default();
        c.sampling.observe_fps = 0.0;
        assert!(c.validate().is_err());
        c.sampling.observe_fps = 1.0;
        c.sampling.max_frames = 0;
        assert!(c.validate().is_err());
    }

    #[test]
    fn device_parsing() {
        assert_eq!(DeviceChoice::parse("CUDA").unwrap(), DeviceChoice::Cuda);
        assert!(DeviceChoice::parse("quantum").is_err());
    }
}
