//! Native command-line interface.
//!
//! Keeps the legacy command names, flag spellings, JSON field names, JSONL
//! event semantics and exit codes wherever the native runtime implements the
//! feature. Commands that are not ported yet fail with an explicit
//! `NOT_SUPPORTED` error rather than pretending to succeed.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use crate::core::capability::probe_capabilities;
use crate::core::config::{openvision_home, DeviceChoice, RuntimeConfig};
use crate::core::error::{OvError, OvResult};
use crate::core::events::{EventSink, JsonlSink, NullSink};
use crate::core::types::{format_timestamp, parse_time, ObserveResult, TimelineEntry};
use crate::perception::PolicyMode;
use crate::runtime::{
    ask_memory, ask_video, benchmark_fixture, observe, transcribe, ObserveOptions,
};
use crate::server::{serve, validate_bind, ServerOptions};

#[derive(Debug, Parser)]
#[command(
    name = "openvision",
    about = "Self-hosted, privacy-first AI vision tool for CLI and agents",
    disable_version_flag = true,
    arg_required_else_help = true
)]
struct Cli {
    /// Show version and data paths
    #[arg(short = 'V', long = "version", global = true)]
    version: bool,
    /// Override the ffmpeg binary path
    #[arg(long, global = true)]
    ffmpeg: Option<String>,
    /// Override the ffprobe binary path
    #[arg(long, global = true)]
    ffprobe: Option<String>,
    /// Model directory for local-managed sidecar discovery (repeatable; overrides default cache roots)
    #[arg(long = "model-dir", global = true)]
    model_dir: Vec<PathBuf>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Show detected hardware, tools, backends and acceleration status
    Doctor(DoctorArgs),
    /// Extract metadata from a video/image without processing it
    Probe(ProbeArgs),
    /// Analyze a video or image and return observations
    Observe(ObserveArgs),
    /// Ask a targeted question about video content
    Ask(AskArgs),
    /// Transcribe audio from a media file
    Transcribe(TranscribeArgs),
    /// Label speakers in a media file with the native sherpa-onnx diarizer
    Diarize(DiarizeArgs),
    /// Search local, time-grounded video memories
    Memory(MemoryArgs),
    /// Run the optional localhost inference service
    Serve(ServeArgs),
    /// Run a stdio Model Context Protocol (MCP) server exposing OpenVision tools
    Mcp,
    /// Print the embedded agent skill guide
    Skill,
    /// Install or list native model files (whisper.cpp / GGUF cache)
    Install(InstallArgs),
    /// Discover local model files in OpenVision, LM Studio, llama.cpp and whisper.cpp caches
    Models(ModelsArgs),
    /// Print the embedded CycloneDX SBOM or third-party license inventory
    Sbom(SbomArgs),
    /// Measure the native pipeline on a reproducible fixture
    Benchmark(BenchmarkArgs),
    /// Show system status and data paths
    Status(StatusArgs),
    /// Manage saved markdown observation ledgers
    Observations(ObservationsArgs),
    /// Segment an image with point prompts using the native SAM ONNX pipeline
    Segment(SegmentArgs),
    /// Track a prompted object across sampled video frames (SAM masks + IoU association)
    Track(SegmentArgs),
    /// Locate objects in frames by text query using a grounding worker API
    Ground(GroundArgs),
}

#[derive(Debug, Args)]
struct DoctorArgs {
    #[arg(long)]
    json: bool,
    #[arg(long, short = 'd', default_value = "auto")]
    device: String,
}

#[derive(Debug, Args)]
struct ProbeArgs {
    /// Path to video file
    path: String,
    #[arg(long)]
    json: bool,
    #[arg(long)]
    jsonl: bool,
    /// Run VFR detection and color range analysis
    #[arg(long)]
    deep: bool,
}

#[derive(Debug, Args)]
struct ObserveArgs {
    /// Path to image or video file
    path: String,
    /// Specific question to answer (hardcoded prompt)
    #[arg(long, short = 'q')]
    question: Option<String>,
    /// Entirely custom prompt (overrides default)
    #[arg(long, short = 'p')]
    prompt: Option<String>,
    /// Processing mode: fast, balanced, detailed
    #[arg(long, short = 'm', default_value = "balanced")]
    mode: String,
    /// Extraction detail level: transcript, efficient, balanced, token-burner
    #[arg(long, default_value = "balanced")]
    detail: String,
    /// Frames per second to sample
    #[arg(long)]
    fps: Option<f64>,
    /// Maximum frames to process
    #[arg(long)]
    max_frames: Option<usize>,
    /// Override max tokens for VLM response
    #[arg(long)]
    max_tokens: Option<u32>,
    /// Device: auto, cpu, cuda
    #[arg(long, short = 'd', default_value = "auto")]
    device: String,
    /// Start time for focus range (e.g., 1:30, 45, 0:15:00)
    #[arg(long = "start")]
    start: Option<String>,
    /// End time for focus range (e.g., 2:00, 90, 0:20:00)
    #[arg(long = "end")]
    end: Option<String>,
    #[arg(long)]
    json: bool,
    #[arg(long)]
    jsonl: bool,
    #[arg(long)]
    save_observations: bool,
    /// Transcribe audio when present (on by default)
    #[arg(long, short = 't')]
    transcribe: bool,
    #[arg(long)]
    no_transcribe: bool,
    /// STT provider: auto (OPENVISION_STT_URL) or local-managed (launch whisper-server on a discovered model)
    #[arg(long)]
    stt_provider: Option<String>,
    #[arg(long)]
    keep_audio: bool,
    #[arg(long)]
    grid: bool,
    #[arg(long, default_value_t = 3)]
    grid_size: usize,
    #[arg(long)]
    text_anchors: bool,
    #[arg(long)]
    viewer: bool,
    #[arg(long)]
    report: bool,
    #[arg(long)]
    dnn_model: Option<String>,
    #[arg(long)]
    cookies: Option<String>,
    #[arg(long)]
    cookies_from_browser: Option<String>,
    /// Label speakers with native diarization (requires --features diarize and local models)
    #[arg(long)]
    diarize: bool,
    #[arg(long)]
    no_diarize: bool,
    #[arg(long, short = 'f')]
    force: bool,
    /// Extract frames at specific timestamps (comma-separated, e.g. '0:30,2:15')
    #[arg(long)]
    timestamps: Option<String>,
    /// VLM provider: auto, raw, openai-compatible, llamacpp, lmstudio, vllm, localai, openai, local-managed
    #[arg(long)]
    provider: Option<String>,
    #[arg(long)]
    base_url: Option<String>,
    /// Model name for HTTP providers, or a discovered model id/path for local-managed
    #[arg(long)]
    model: Option<String>,
    #[arg(long, short = 's')]
    segment: Option<String>,
    #[arg(long)]
    read_text: bool,
    /// Build searchable audiovisual memory
    #[arg(long)]
    memory: bool,
    /// Skip VLM - return raw frame paths and audio timeline
    #[arg(long)]
    raw_frames: bool,
    #[arg(long, short = 'g')]
    ground: Option<String>,
    #[arg(long)]
    artifacts_dir: Option<String>,
    /// Disable the content-addressed artifact cache
    #[arg(long)]
    no_cache: bool,
}

#[derive(Debug, Args)]
struct AskArgs {
    /// Path to video file
    path: String,
    /// Question to answer about the video
    question: String,
    /// Search mode: keyframes, scene_changes, dense (or fast/balanced/deep/query)
    #[arg(long, short = 'm')]
    mode: Option<String>,
    #[arg(long)]
    max_tokens: Option<u32>,
    #[arg(long)]
    max_frames: Option<usize>,
    #[arg(long)]
    json: bool,
    #[arg(long)]
    jsonl: bool,
    /// Who answers: auto, vlm, decision
    #[arg(long, default_value = "auto")]
    tier: String,
    /// Decision answer shape (not available in the native runtime yet)
    #[arg(long = "decision", alias = "decide")]
    decision: Option<String>,
    #[arg(long)]
    choices: Option<String>,
    #[arg(long)]
    levels: Option<String>,
    #[arg(long)]
    min_confidence: Option<f64>,
    #[arg(long)]
    provider: Option<String>,
    #[arg(long)]
    base_url: Option<String>,
    #[arg(long)]
    model: Option<String>,
    #[arg(long, short = 'd', default_value = "auto")]
    device: String,
    /// Skip VLM - return raw frame paths for vision-capable agents
    #[arg(long)]
    raw_frames: bool,
    #[arg(long, short = 'f')]
    force: bool,
}

#[derive(Debug, Args)]
struct TranscribeArgs {
    /// Path to video or audio file
    path: String,
    /// STT provider: auto (OPENVISION_STT_URL) or local-managed (launch whisper-server on a discovered model)
    #[arg(long, short = 'p', default_value = "auto")]
    provider: String,
    #[arg(long, short = 'l')]
    language: Option<String>,
    /// Model name for HTTP providers, or a discovered whisper model id/path for local-managed
    #[arg(long, short = 'm')]
    model: Option<String>,
    #[arg(long, short = 'd', default_value = "auto")]
    device: String,
    #[arg(long = "from")]
    from: Option<String>,
    #[arg(long = "to")]
    to: Option<String>,
    #[arg(long)]
    keep_audio: bool,
    #[arg(long)]
    cookies: Option<String>,
    #[arg(long)]
    cookies_from_browser: Option<String>,
    #[arg(long)]
    json: bool,
    #[arg(long)]
    jsonl: bool,
    #[arg(long)]
    save: bool,
    #[arg(long)]
    save_to: Option<String>,
    #[arg(long)]
    no_run: bool,
    #[arg(long)]
    diarize: bool,
    #[arg(long)]
    min_speakers: Option<u32>,
    #[arg(long)]
    max_speakers: Option<u32>,
}

#[derive(Debug, Args)]
struct MemoryArgs {
    #[command(subcommand)]
    action: MemoryAction,
}

#[derive(Debug, Subcommand)]
enum MemoryAction {
    /// Find time ranges with separate speech and visual evidence
    Search {
        query: String,
        #[arg(long)]
        video: Option<String>,
        #[arg(long, default_value_t = 8)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Show the root, 5-minute sections, and 30-second evidence hierarchy
    Outline {
        #[arg(long)]
        video: String,
        #[arg(long)]
        json: bool,
    },
    /// Answer from retrieved memory and verify against saved source frames
    Ask {
        video: String,
        question: String,
        #[arg(long, default_value_t = 6)]
        limit: usize,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Index saved observation runs into video memory (no re-analysis)
    Import {
        #[arg(long)]
        json: bool,
    },
    /// Write an agent observation back into video memory
    Note {
        video: String,
        text: String,
        #[arg(long, short = 'a', default_value = "0:00")]
        at: String,
        #[arg(long)]
        frame: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// List agent-written observations stored in video memory
    Notes {
        #[arg(long)]
        video: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Show indexed source and hierarchy counts
    Status {
        #[arg(long)]
        json: bool,
    },
    /// List videos indexed in the local memory database
    Sources {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Args)]
struct ServeArgs {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8765)]
    port: u16,
    #[arg(long)]
    token: Option<String>,
    #[arg(long, default_value_t = 2)]
    max_active_jobs: usize,
    #[arg(long, short = 'd', default_value = "auto")]
    device: String,
    /// Start and stop `local-managed` sidecars per job instead of keeping them
    /// alive across jobs until server shutdown
    #[arg(long)]
    no_reuse_managed: bool,
}

#[derive(Debug, Args)]
struct ModelsArgs {
    /// Directories to scan (repeatable). When omitted, default cache locations are scanned
    #[arg(value_name = "DIR")]
    dirs: Vec<PathBuf>,
    /// Additional directory to scan (repeatable alternative to positional DIR)
    #[arg(long = "root", value_name = "DIR")]
    roots: Vec<PathBuf>,
    /// Print machine-readable JSON
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct DiarizeArgs {
    /// Media file (video or audio)
    path: String,
    /// Pyannote segmentation ONNX model
    #[arg(long)]
    segmentation_model: Option<String>,
    /// Speaker embedding ONNX model
    #[arg(long)]
    embedding_model: Option<String>,
    /// Number of speakers (-1 estimates automatically)
    #[arg(long, default_value_t = -1)]
    num_speakers: i32,
    /// Clustering threshold when the speaker count is automatic
    #[arg(long, default_value_t = 0.5)]
    threshold: f32,
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct InstallArgs {
    /// Whisper model size to install (tiny, base, small, medium, large-v3)
    size: Option<String>,
    /// List available presets and install state
    #[arg(long)]
    list: bool,
    /// Print machine-readable JSON
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct SbomArgs {
    /// Print the embedded CycloneDX 1.5 JSON SBOM
    #[arg(long, conflicts_with = "licenses")]
    json: bool,
    /// Print the embedded Markdown third-party license inventory
    #[arg(long)]
    licenses: bool,
}

#[derive(Debug, Args)]
struct BenchmarkArgs {
    /// Named scenario whose fixture lives under benchmarks/fixtures/
    #[arg(long)]
    scenario: Option<String>,
    /// Explicit fixture path (overrides --scenario)
    #[arg(long)]
    fixture: Option<String>,
    #[arg(long, short = 'm', default_value = "balanced")]
    mode: String,
    #[arg(long, default_value_t = 5)]
    repeats: usize,
    #[arg(long)]
    output: Option<String>,
    #[arg(long)]
    json: bool,
    /// Compare with the legacy Python probe on the same fixture (e.g. --compare legacy)
    #[arg(long)]
    compare: Option<String>,
}

#[derive(Debug, Args)]
struct StatusArgs {
    #[arg(long)]
    json: bool,
    #[arg(long)]
    doctor: bool,
    #[arg(long, default_value_t = 60)]
    timeout: u64,
}

#[derive(Debug, Args)]
struct ObservationsArgs {
    /// Action: list, view
    #[arg(default_value = "list")]
    action: String,
    /// Observation name (alternative to --name)
    positional_name: Option<String>,
    #[arg(long, short = 'n')]
    name: Option<String>,
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct SegmentArgs {
    /// Image to segment (video segmentation is not ported yet)
    path: String,
    /// Object description; text-prompted segmentation still needs the legacy SAM 3 path
    prompt: Option<String>,
    /// Positive point prompt x,y (repeatable, source pixels)
    #[arg(long = "point", value_name = "X,Y")]
    points: Vec<String>,
    /// Negative point prompt x,y (repeatable, source pixels)
    #[arg(long = "negative-point", value_name = "X,Y")]
    negative_points: Vec<String>,
    /// MobileSAM encoder ONNX path
    #[arg(long)]
    encoder: Option<String>,
    /// MobileSAM decoder ONNX path
    #[arg(long)]
    decoder: Option<String>,
    /// Video only: start time (e.g. 0:10)
    #[arg(long)]
    start: Option<String>,
    /// Video only: end time
    #[arg(long)]
    end: Option<String>,
    /// Video only: maximum sampled frames
    #[arg(long, default_value_t = 6)]
    max_frames: usize,
    /// Force one decoder mask (0-3) instead of the default selection rule
    #[arg(long, value_name = "INDEX")]
    mask_index: Option<usize>,
    /// ONNX Runtime device for native inference: auto, cpu, or an
    /// accelerator compiled in through the `onnx-cuda`/`onnx-directml`/
    /// `onnx-coreml` features
    #[arg(long, short = 'd', default_value = "auto")]
    device: String,
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct GroundArgs {
    /// Media file (image or video)
    path: String,
    /// Text query, e.g. "person holding a cup"
    query: String,
    /// Grounding worker base URL (default http://localhost:8000)
    #[arg(long)]
    base_url: Option<String>,
    /// Worker model name
    #[arg(long)]
    model: Option<String>,
    /// Video only: maximum sampled frames
    #[arg(long, default_value_t = 6)]
    max_frames: usize,
    /// Video only: start time
    #[arg(long)]
    start: Option<String>,
    /// Video only: end time
    #[arg(long)]
    end: Option<String>,
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct UnsupportedArgs {
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    rest: Vec<String>,
}

/// Entry point called from `main`.
pub async fn run() -> i32 {
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(err) => {
            // clap prints help/version to stdout and usage errors to stderr;
            // its exit codes match legacy Typer conventions (0 help, 2 usage).
            let code = err.exit_code();
            let _ = err.print();
            return code;
        }
    };
    let globals = GlobalOpts {
        ffmpeg: cli.ffmpeg.clone(),
        ffprobe: cli.ffprobe.clone(),
        model_dirs: cli.model_dir.clone(),
    };
    if cli.version {
        let home = openvision_home();
        println!("openvision {}", crate::VERSION);
        println!("home: {}", home.display());
        println!("observations: {}", home.join("observations").display());
        println!("downloads: {}", home.join("downloads").display());
        return 0;
    }
    let Some(command) = cli.command else {
        let _ = Cli::command().print_help();
        return 2;
    };
    match dispatch(command, globals).await {
        Ok(code) => code,
        Err(err) => {
            // Top-level fallback; subcommands normally print their own errors.
            eprintln!("Error: [{}] {}", err.code, err.message);
            1
        }
    }
}

struct GlobalOpts {
    ffmpeg: Option<String>,
    ffprobe: Option<String>,
    model_dirs: Vec<PathBuf>,
}

impl GlobalOpts {
    fn config(&self) -> RuntimeConfig {
        let mut cfg = RuntimeConfig::default().with_env();
        cfg.media.ffmpeg = self.ffmpeg.clone();
        cfg.media.ffprobe = self.ffprobe.clone();
        if !self.model_dirs.is_empty() {
            cfg.model_dirs = self.model_dirs.clone();
        }
        cfg
    }
}

use clap::CommandFactory;

async fn dispatch(command: Command, globals: GlobalOpts) -> OvResult<i32> {
    match command {
        Command::Doctor(a) => cmd_doctor(a, globals).await,
        Command::Probe(a) => cmd_probe(a, globals).await,
        Command::Observe(a) => cmd_observe(a, globals).await,
        Command::Ask(a) => cmd_ask(a, globals).await,
        Command::Transcribe(a) => cmd_transcribe(a, globals).await,
        Command::Diarize(a) => cmd_diarize(a, globals).await,
        Command::Memory(a) => cmd_memory(a, globals).await,
        Command::Serve(a) => cmd_serve(a, globals).await,
        Command::Mcp => cmd_mcp(globals).await,
        Command::Skill => cmd_skill(),
        Command::Install(a) => cmd_install(a, globals).await,
        Command::Models(a) => cmd_models(a).await,
        Command::Sbom(a) => cmd_sbom(a),
        Command::Benchmark(a) => cmd_benchmark(a, globals).await,
        Command::Status(a) => cmd_status(a, globals).await,
        Command::Observations(a) => cmd_observations(a, globals).await,
        Command::Segment(a) => cmd_segment(a, globals).await,
        Command::Track(a) => cmd_segment(a, globals).await,
        Command::Ground(a) => cmd_ground(a, globals).await,
    }
}

fn print_error(err: &OvError, json_mode: bool) -> i32 {
    if json_mode {
        println!(
            "{}",
            serde_json::to_string_pretty(&err.to_dict()).unwrap_or_else(|_| "{}".into())
        );
    } else {
        eprintln!("Error: [{}] {}", err.code, err.message);
        if let Some(retry) = &err.suggested_retry {
            eprintln!("Suggested retry: {retry}");
        }
    }
    1
}

fn print_json(value: &impl serde::Serialize) {
    match serde_json::to_string_pretty(value) {
        Ok(s) => println!("{s}"),
        Err(e) => eprintln!("Error: [SERIALIZATION_ERROR] {e}"),
    }
}

async fn cmd_doctor(args: DoctorArgs, globals: GlobalOpts) -> OvResult<i32> {
    let cfg = globals.config();
    if let Err(e) = DeviceChoice::parse(&args.device) {
        return Ok(print_error(&e, args.json));
    }
    let report = probe_capabilities(
        cfg.media.ffmpeg.as_deref(),
        cfg.media.ffprobe.as_deref(),
        &args.device,
    );
    if args.json {
        print_json(&report);
        return Ok(0);
    }
    println!("OpenVision {} ({})", report.openvision_version, report.schema_version);
    println!("OS: {} / {}  cores: {}", report.hardware.os, report.hardware.arch, report.hardware.logical_cores);
    if let Some(ram) = report.hardware.available_ram_mb {
        println!("Available RAM: {} MB", ram);
    }
    println!("Selected device: {}", report.selected_device);
    println!("Reason: {}", report.selected_device_reason);
    if let Some(fallback) = &report.fallback_reason {
        println!("Fallback: {}", fallback);
    }
    println!("Python required: {}", if report.python_required { "yes" } else { "no" });
    println!("Tools:");
    for t in &report.tools {
        println!(
            "  - {}: {} {}",
            t.name,
            if t.found { "found" } else { "MISSING" },
            t.version.clone().unwrap_or_default()
        );
    }
    println!("Backends:");
    for b in &report.backends {
        println!("  - {} [{}]: {}{}", b.name, b.kind, b.status,
            b.endpoint.as_ref().map(|e| format!(" ({e})")).unwrap_or_default());
    }
    println!("Acceleration matrix:");
    for row in &report.acceleration_matrix {
        println!("  - {}: {} ({})", row.platform, row.status, row.evidence);
    }
    if let Some(gpu) = report.hardware.gpus.first() {
        println!("GPU visible: {} ({}) - {}", gpu.name, gpu.backend, gpu.state);
    }
    Ok(0)
}

/// Resolve a CLI input, downloading HTTP(S) URLs through the external
/// `yt-dlp` binary into the OpenVision downloads cache first.
async fn resolve_input_path(
    path: &str,
    globals: &GlobalOpts,
    cookies: Option<&str>,
    cookies_from_browser: Option<&str>,
) -> OvResult<String> {
    if !crate::media::download::is_url(path) {
        return Ok(path.to_string());
    }
    let cfg = globals.config().with_env();
    let opts = crate::media::download::DownloadOptions {
        ytdlp: std::env::var("OPENVISION_YTDLP")
            .ok()
            .filter(|v| !v.trim().is_empty()),
        allowed_schemes: cfg.media.allowed_url_schemes.clone(),
        max_bytes: cfg.media.max_download_bytes,
        cookies: cookies.map(str::to_string).or_else(|| {
            std::env::var("OPENVISION_COOKIES")
                .ok()
                .filter(|v| !v.trim().is_empty())
        }),
        cookies_from_browser: cookies_from_browser
            .map(str::to_string)
            .or_else(|| {
                std::env::var("OPENVISION_COOKIES_FROM_BROWSER")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
            }),
        timeout_ms: 600_000,
        download_dir: None,
    };
    let media = crate::media::download::download_url(path, &opts).await?;
    eprintln!("Downloaded: {} -> {}", path, media.path.display());
    Ok(media.path.to_string_lossy().to_string())
}

async fn cmd_probe(args: ProbeArgs, globals: GlobalOpts) -> OvResult<i32> {
    if args.json && args.jsonl {
        eprintln!("Error: Choose either --json or --jsonl, not both.");
        return Ok(2);
    }
    let local_path = match resolve_input_path(&args.path, &globals, None, None).await {
        Ok(p) => p,
        Err(e) => return Ok(print_error(&e, args.json)),
    };
    let cfg = globals.config();
    let path = Path::new(&local_path);
    if !path.exists() {
        let err = OvError::video_not_found(&args.path);
        return Ok(print_error(&err, args.json));
    }
    let opts = crate::media::probe::ProbeOptions {
        ffprobe_override: cfg.media.ffprobe.clone(),
        timeout_ms: 30_000,
        max_dimension: cfg.media.max_dimension,
    };
    let mut result = match crate::media::probe::probe(path, &opts).await {
        Ok(r) => r,
        Err(e) => return Ok(print_error(&e, args.json)),
    };
    if args.deep {
        let ffmpeg_path = crate::media::resolve_tool(cfg.media.ffmpeg.as_deref(), "ffmpeg");
        match ffmpeg_path {
            Ok(ffmpeg) => match crate::media::probe::deep_probe(path, &opts, &ffmpeg).await {
                Ok(deep) => {
                    result.vfr_mode = deep.vfr_mode;
                    result.vfr_variable_frames = Some(deep.vfr_variable_frames);
                    result.vfr_constant_frames = Some(deep.vfr_constant_frames);
                    result.vfr_ratio = Some(deep.vfr_ratio);
                    result.color_range = deep.color_range;
                }
                Err(e) => {
                    if !args.json && !args.jsonl {
                        eprintln!("Warning: deep analysis failed: {}", e.message);
                    }
                }
            },
            Err(e) => {
                if !args.json && !args.jsonl {
                    eprintln!("Warning: deep analysis skipped: {}", e.message);
                }
            }
        }
    }
    result.estimated_processing_cost =
        crate::core::types::ProbeResult::estimate_cost(result.duration_seconds, result.width, result.height, "balanced")
            .to_string();
    if args.jsonl {
        let job_id = uuid::Uuid::new_v4().to_string();
        let sink = JsonlSink::new(std::io::stdout(), job_id);
        sink.emit("probe", serde_json::to_value(&result).unwrap_or(Value::Null));
        sink.emit("done", json!({"type": "probe"}));
    } else if args.json {
        print_json(&result);
    } else {
        println!("Video Probe: {}", args.path);
        println!("Duration: {:.1}s ({})", result.duration_seconds, format_hms(result.duration_seconds));
        println!("Resolution: {}x{}", result.width, result.height);
        if let (Some(dw), Some(dh)) = (result.display_width, result.display_height) {
            if dw != result.width || dh != result.height {
                println!("Display: {dw}x{dh} (rotation {})", result.rotation.unwrap_or(0));
            }
        }
        println!("FPS: {:.2}", result.fps);
        println!("Codec: {}", result.codec);
        println!("Frame Count: {}", result.frame_count);
        if result.vfr_mode != "unknown" {
            println!("Frame Rate Mode: {}", result.vfr_mode.to_ascii_uppercase());
            if args.deep {
                println!(
                    "VFR Analysis: {} variable / {} constant ({:.1}% VFR)",
                    result.vfr_variable_frames.unwrap_or(0),
                    result.vfr_constant_frames.unwrap_or(0),
                    result.vfr_ratio.unwrap_or(0.0) * 100.0
                );
            }
        }
        if result.color_range != "unknown" {
            println!("Color Range: {}", result.color_range);
        }
        println!("Has Audio: {}", if result.has_audio { "Yes" } else { "No" });
        println!("Estimated Cost: {}", result.estimated_processing_cost.to_ascii_uppercase());
    }
    Ok(0)
}

fn format_hms(seconds: f64) -> String {
    let total = if seconds.is_finite() && seconds > 0.0 { seconds.round() as u64 } else { 0 };
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}h {m}m {s}s")
    } else if m > 0 {
        format!("{m}m {s}s")
    } else {
        format!("{s}s")
    }
}

fn policy_from_mode_and_detail(mode: &str, detail: &str) -> OvResult<PolicyMode> {
    if mode.trim().eq_ignore_ascii_case("balanced") && !detail.trim().eq_ignore_ascii_case("balanced") {
        PolicyMode::parse(detail)
    } else {
        PolicyMode::parse(mode)
    }
}

fn build_observe_config(args: &ObserveArgs, globals: &GlobalOpts) -> OvResult<RuntimeConfig> {
    let mut cfg = globals.config();
    let mode = policy_from_mode_and_detail(&args.mode, &args.detail)?;
    cfg.sampling = crate::perception::SamplingPolicy::defaults(mode);
    cfg.device = {
        DeviceChoice::parse(&args.device)?;
        args.device.clone()
    };
    cfg.question = args.question.clone();
    cfg.prompt = args.prompt.clone();
    if let Some(v) = args.fps {
        cfg.sampling.observe_fps = v;
    }
    if let Some(v) = args.max_frames {
        if v == 0 {
            return Err(OvError::config("--max-frames must be at least 1"));
        }
        cfg.sampling.max_frames = v;
    }
    if let Some(v) = args.max_tokens {
        cfg.max_tokens = v;
    }
    if let Some(v) = &args.start {
        let s = parse_time(v).ok_or_else(|| OvError::config(format!("Invalid --start time: {v}")))?;
        cfg.start_seconds = Some(s);
    }
    if let Some(v) = &args.end {
        let s = parse_time(v).ok_or_else(|| OvError::config(format!("Invalid --end time: {v}")))?;
        cfg.end_seconds = Some(s);
    }
    if let Some(v) = &args.timestamps {
        let mut forced = Vec::new();
        for part in v.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let t = parse_time(part)
                .ok_or_else(|| OvError::config(format!("Invalid timestamp in --timestamps: {part}")))?;
            forced.push(t);
        }
        cfg.sampling.forced_timestamps = forced;
    }
    if let Some(v) = &args.provider {
        cfg.provider = v.clone();
    }
    if let Some(v) = &args.base_url {
        cfg.base_url = Some(v.clone());
    }
    if let Some(v) = &args.model {
        cfg.model = Some(v.clone());
    }
    if let Some(v) = &args.stt_provider {
        cfg.stt_provider = v.clone();
    }
    cfg.stt_model = std::env::var("OPENVISION_STT_MODEL")
        .ok()
        .filter(|v| !v.trim().is_empty());
    if let Some(v) = &args.artifacts_dir {
        cfg.artifacts_dir = Some(PathBuf::from(v));
    }
    cfg.transcribe = !args.no_transcribe && !matches!(args.detail.trim().to_ascii_lowercase().as_str(), "transcript");
    if matches!(args.detail.trim().to_ascii_lowercase().as_str(), "transcript") {
        // Transcript detail means speech only.
        cfg.raw_frames = true;
        cfg.transcribe = !args.no_transcribe;
    }
    if args.raw_frames {
        cfg.raw_frames = true;
    }
    cfg.memory = args.memory;
    cfg.force = args.force;
    cfg.cache = !args.no_cache;
    cfg.report = args.report;
    cfg.grid = args.grid;
    cfg.grid_size = args.grid_size;
    cfg.keep_audio = args.keep_audio;
    cfg.viewer = args.viewer;
    cfg.diarize = args.diarize && !args.no_diarize;
    cfg.dnn_model = args.dnn_model.clone().map(PathBuf::from);
    cfg.save_frames = true;
    if args.read_text {
        cfg.extra_prompt_text = Some(crate::runtime::READ_TEXT_PROMPT_SUFFIX.to_string());
    }
    cfg.validate()?;
    Ok(cfg)
}

/// Run a still-image `observe`/`ask` command and emit the legacy
/// `ImageResult` shape (plus legacy JSONL events: start, probe, stage,
/// text_reading stage, result, done).
async fn run_image_command(
    cfg: RuntimeConfig,
    path: &str,
    json: bool,
    jsonl: bool,
    read_text: bool,
) -> OvResult<i32> {
    let job_id = uuid::Uuid::new_v4().to_string();
    let null_sink: Arc<dyn EventSink> = Arc::new(NullSink::new(job_id.clone()));
    let sink = if jsonl {
        Some(JsonlSink::new(std::io::stdout(), job_id.clone()))
    } else {
        None
    };
    if let Some(s) = &sink {
        s.emit("start", json!({"video": path, "mode": "balanced"}));
        s.emit("probe", json!({"type": "image", "path": path}));
    }
    let observed = match observe(cfg, path, null_sink, CancellationToken::new()).await {
        Ok(r) => r,
        Err(e) => {
            if let Some(s) = &sink {
                s.emit("error", json!({"message": e.message, "code": e.code}));
                s.emit("done", json!({"status": "error", "code": e.code}));
                return Ok(1);
            }
            return Ok(print_error(&e, json));
        }
    };
    let result = crate::runtime::image_result_from_observe(&observed, read_text);
    if let Some(s) = &sink {
        s.emit("stage", json!({"name": "visual", "status": "completed"}));
        let tr = if read_text {
            json!({"name": "text_reading", "status": "completed", "method": "vlm_prompt"})
        } else {
            json!({"name": "text_reading", "status": "skipped", "method": null})
        };
        s.emit("stage", tr);
        s.emit("result", serde_json::to_value(&result).unwrap_or(Value::Null));
        s.emit("done", json!({"type": "image", "has_text": !result.text_detected.is_empty()}));
        return Ok(0);
    }
    if json {
        print_json(&result);
        return Ok(0);
    }
    println!("{}", result.description);
    if !result.text_detected.is_empty() {
        println!("Visible text:");
        for line in &result.text_detected {
            println!("  {line}");
        }
    }
    if let Some(t) = &result.tokens {
        println!(
            "Tokens: prompt {}, completion {}, reasoning {}, total {}",
            t.prompt_tokens, t.completion_tokens, t.reasoning_tokens, t.total_tokens
        );
    }
    Ok(0)
}

async fn cmd_observe(mut args: ObserveArgs, globals: GlobalOpts) -> OvResult<i32> {
    if args.json && args.jsonl {
        eprintln!("Error: Choose either --json or --jsonl, not both.");
        return Ok(2);
    }
    if crate::media::download::is_url(&args.path) {
        match resolve_input_path(
            &args.path,
            &globals,
            args.cookies.as_deref(),
            args.cookies_from_browser.as_deref(),
        )
        .await
        {
            Ok(p) => args.path = p,
            Err(e) => return Ok(print_error(&e, args.json)),
        }
    }
    if args.grid_size == 0 || args.grid_size > crate::media::contact_sheet::MAX_GRID_SIZE {
        eprintln!(
            "Error: --grid-size must be between 1 and {} (got {}).",
            crate::media::contact_sheet::MAX_GRID_SIZE,
            args.grid_size
        );
        return Ok(2);
    }
    if args.memory && (args.raw_frames || args.detail.eq_ignore_ascii_case("transcript")) {
        eprintln!("Error: --memory requires visual analysis; it cannot be combined with --raw-frames or --detail transcript.");
        return Ok(2);
    }
    if args.raw_frames && args.read_text {
        eprintln!("Error: --read-text requires VLM analysis and cannot be combined with --raw-frames.");
        return Ok(2);
    }
    if !Path::new(&args.path).exists() {
        let err = OvError::video_not_found(&args.path);
        return Ok(print_error(&err, args.json));
    }
    // Accept legacy flags we do not implement, but say so instead of silently
    // pretending they ran.
    let mut unsupported_notes: Vec<String> = Vec::new();
    if args.ground.is_some() {
        unsupported_notes.push("--ground is not available in the native runtime; stage marked skipped".into());
    }
    if args.segment.is_some() {
        unsupported_notes.push("--segment is not available in the native runtime; stage marked skipped".into());
    }


    if !unsupported_notes.is_empty() && !args.json && !args.jsonl {
        for note in &unsupported_notes {
            eprintln!("Note: {note}");
        }
    }

    let cfg = match build_observe_config(&args, &globals) {
        Ok(c) => c,
        Err(e) => return Ok(print_error(&e, args.json)),
    };
    cfg.ensure_dirs().ok();
    if crate::runtime::is_image_source(Path::new(&args.path)) {
        return run_image_command(cfg, &args.path, args.json, args.jsonl, args.read_text).await;
    }

    let job_id = uuid::Uuid::new_v4().to_string();
    let sink: Arc<dyn EventSink> = if args.jsonl {
        Arc::new(JsonlSink::new(std::io::stdout(), job_id))
    } else {
        Arc::new(NullSink::new(job_id))
    };
    let result = match observe(cfg, &args.path, sink, CancellationToken::new()).await {
        Ok(r) => r,
        Err(e) => {
            if args.jsonl {
                // observe already emitted error + done events.
                return Ok(1);
            }
            return Ok(print_error(&e, args.json));
        }
    };

    if args.save_observations {
        if let Err(e) = save_observation_ledger(&args.path, &result) {
            if !args.json && !args.jsonl {
                eprintln!("Warning: could not save observation ledger: {}", e.message);
            }
        }
    }

    if args.jsonl {
        return Ok(0);
    }
    if args.json {
        print_json(&result);
        return Ok(0);
    }
    display_observe_human(&result);
    Ok(0)
}

fn display_observe_human(result: &ObserveResult) {
    println!("{}", result.summary);
    for entry in &result.timeline {
        println!("[{}] {}", entry.timestamp, entry.observation);
    }
    if let Some(cov) = &result.sampling {
        println!(
            "Coverage: {} frame(s), {:.1}% span{}{}",
            cov.frames,
            cov.coverage_percent,
            cov.max_gap_seconds
                .map(|g| format!(", max gap {g:.1}s"))
                .unwrap_or_default(),
            cov.frames_decoded
                .map(|d| format!(", {d} decoded"))
                .unwrap_or_default()
        );
    }
    println!("Artifacts: {}", result.artifacts_dir);
    if result.cached.unwrap_or(false) {
        println!("Cache: hit");
    }
}

fn save_observation_ledger(source: &str, result: &ObserveResult) -> OvResult<PathBuf> {
    let dir = openvision_home().join("observations");
    std::fs::create_dir_all(&dir).map_err(|e| OvError::io(e.to_string()))?;
    let stem = Path::new(source)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("observation");
    let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S");
    let safe_stem: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let path = dir.join(format!("{stamp}_{safe_stem}.md"));
    let mut md = String::new();
    md.push_str(&format!("# Observation: {stem}\n\n"));
    md.push_str(&format!("- Source: `{source}`\n"));
    md.push_str(&format!("- Generated: {}\n", chrono::Local::now().to_rfc3339()));
    md.push_str(&format!("- Artifacts: `{}`\n\n", result.artifacts_dir));
    md.push_str("## Summary\n\n");
    md.push_str(&result.summary);
    md.push_str("\n\n## Timeline\n\n");
    for entry in &result.timeline {
        md.push_str(&format!("- **{}** - {}\n", entry.timestamp, entry.observation));
    }
    std::fs::write(&path, md).map_err(|e| OvError::io(e.to_string()))?;
    Ok(path)
}

fn ask_policy_mode(mode: Option<&str>) -> OvResult<PolicyMode> {
    match mode.map(|m| m.trim().to_ascii_lowercase()) {
        None => Ok(PolicyMode::Query),
        Some(m) => match m.as_str() {
            "keyframes" | "scenes" | "scene_changes" | "scene-changes" => Ok(PolicyMode::Balanced),
            "dense" => Ok(PolicyMode::Deep),
            other => PolicyMode::parse(other),
        },
    }
}

async fn cmd_ask(mut args: AskArgs, globals: GlobalOpts) -> OvResult<i32> {
    if args.json && args.jsonl {
        eprintln!("Error: Choose either --json or --jsonl, not both.");
        return Ok(2);
    }
    if crate::media::download::is_url(&args.path) {
        match resolve_input_path(&args.path, &globals, None, None).await {
            Ok(p) => args.path = p,
            Err(e) => return Ok(print_error(&e, args.json)),
        }
    }
    if !Path::new(&args.path).exists() {
        let err = OvError::video_not_found(&args.path);
        return Ok(print_error(&err, args.json));
    }
    if args.question.trim().is_empty() {
        eprintln!("Error: Question cannot be empty.");
        return Ok(1);
    }
    let tier = args.tier.trim().to_ascii_lowercase();
    if !matches!(tier.as_str(), "auto" | "vlm" | "decision") {
        eprintln!("Error: --tier must be auto, vlm, or decision.");
        return Ok(1);
    }
    let min_confidence = args.min_confidence.unwrap_or(0.6).clamp(0.0, 1.0);
    let decision_kind = match crate::decision::normalize_kind(
        args.decision.as_deref(),
        args.choices.as_deref(),
        args.levels.as_deref(),
    ) {
        Ok(k) => k,
        Err(e) => return Ok(print_error(&e, args.json)),
    };
    let decision = if tier == "decision" || decision_kind.is_some() {
        let kind = decision_kind.unwrap_or(crate::decision::DecisionKind::Noul);
        match crate::decision::build_instruction(
            kind,
            args.choices.as_deref(),
            args.levels.as_deref(),
            min_confidence,
        ) {
            Ok(instruction) => Some((kind, instruction)),
            Err(e) => return Ok(print_error(&e, args.json)),
        }
    } else {
        None
    };
    let question = match &decision {
        Some((_, instruction)) => format!("{}\n\n{instruction}", args.question),
        None => args.question.clone(),
    };

    let mut cfg = globals.config();
    let mode = match ask_policy_mode(args.mode.as_deref()) {
        Ok(m) => m,
        Err(e) => return Ok(print_error(&e, args.json)),
    };
    cfg.sampling = crate::perception::SamplingPolicy::defaults(mode);
    cfg.question = Some(args.question.clone());
    cfg.provider = args.provider.clone().unwrap_or_else(|| cfg.provider.clone());
    if let Some(v) = &args.base_url {
        cfg.base_url = Some(v.clone());
    }
    if let Some(v) = &args.model {
        cfg.model = Some(v.clone());
    }
    DeviceChoice::parse(&args.device)?;
    cfg.device = args.device.clone();
    if let Some(v) = args.max_tokens {
        cfg.max_tokens = v;
    }
    if let Some(v) = args.max_frames {
        if v == 0 {
            return Err(OvError::config("--max-frames must be at least 1"));
        }
        cfg.sampling.max_frames = v;
    }
    cfg.raw_frames = args.raw_frames;
    cfg.force = args.force;
    cfg.validate()?;
    cfg.ensure_dirs().ok();
    if crate::runtime::is_image_source(Path::new(&args.path)) {
        return run_image_command(cfg, &args.path, args.json, args.jsonl, false).await;
    }

    if args.raw_frames {
        let job_id = uuid::Uuid::new_v4().to_string();
        let jsonl_sink = JsonlSink::new(std::io::stdout(), job_id.clone());
        let null_sink: Arc<dyn EventSink> = Arc::new(NullSink::new(job_id));
        let result = match observe(cfg, &args.path, null_sink, CancellationToken::new()).await {
            Ok(r) => r,
            Err(e) => return Ok(print_error(&e, args.json)),
        };
        let frames = result.raw_frames.clone().unwrap_or_default();
        let frame_dir = Path::new(&result.artifacts_dir).join("frames");
        let output = json!({
            "question": args.question,
            "raw_frames": frames,
            "frame_dir": frame_dir.to_string_lossy(),
            "total_frames": frames.len(),
        });
        if args.jsonl {
            jsonl_sink.emit("start", json!({"video": args.path, "mode": args.question.chars().take(80).collect::<String>()}));
            for f in &frames {
                jsonl_sink.emit("frame", json!({"index": f.index, "timestamp": f.timestamp, "path": f.path}));
            }
            jsonl_sink.emit("done", json!({"raw_frames": frames.len(), "frame_dir": frame_dir.to_string_lossy()}));
        } else if args.json {
            print_json(&output);
        } else {
            println!("Extracted {} raw frames to {}", frames.len(), frame_dir.display());
            println!("Ready for vision-capable agent processing.");
        }
        return Ok(0);
    }

    let job_id = uuid::Uuid::new_v4().to_string();
    let null_sink: Arc<dyn EventSink> = Arc::new(NullSink::new(job_id));
    let mut result = match ask_video(cfg, &args.path, &question, Some(null_sink), CancellationToken::new()).await {
        Ok(r) => r,
        Err(e) => return Ok(print_error(&e, args.json)),
    };
    if let Some((kind, _)) = decision {
        let (answer, confidence) = crate::decision::format_answer(kind, &result.answer, min_confidence);
        result.answer = answer;
        result.confidence = confidence;
    }
    if args.jsonl {
        let job_id = uuid::Uuid::new_v4().to_string();
        let sink = JsonlSink::new(std::io::stdout(), job_id);
        sink.emit("start", json!({"video": args.path, "mode": args.question.chars().take(80).collect::<String>()}));
        sink.emit("summary", json!({"summary": result.answer, "entities": []}));
        sink.emit("done", json!({"confidence": result.confidence, "evidence_count": result.evidence.len()}));
        return Ok(0);
    }
    if args.json {
        print_json(&result);
        return Ok(0);
    }
    println!("{} CONFIDENCE", confidence_str(result.confidence).to_ascii_uppercase());
    println!("{}", result.answer);
    for ev in &result.evidence {
        println!("  [{}] {}", ev.timestamp, ev.answer);
    }
    Ok(0)
}

fn confidence_str(c: crate::core::types::Confidence) -> &'static str {
    match c {
        crate::core::types::Confidence::Low => "low",
        crate::core::types::Confidence::Medium => "medium",
        crate::core::types::Confidence::High => "high",
    }
}

async fn cmd_segment(args: SegmentArgs, globals: GlobalOpts) -> OvResult<i32> {
    let mut points: Vec<(f32, f32, bool)> = Vec::new();
    for (raw, positive) in args
        .points
        .iter()
        .map(|p| (p, true))
        .chain(args.negative_points.iter().map(|p| (p, false)))
    {
        let parsed: Vec<&str> = raw.split(',').collect();
        let point = if parsed.len() == 2 {
            match (
                parsed[0].trim().parse::<f32>(),
                parsed[1].trim().parse::<f32>(),
            ) {
                (Ok(x), Ok(y)) => Some((x, y, positive)),
                _ => None,
            }
        } else {
            None
        };
        match point {
            Some(p) => points.push(p),
            None => {
                return Ok(print_error(
                    &OvError::config(format!("Invalid point '{raw}'; expected x,y")),
                    args.json,
                ))
            }
        }
    }
    if points.is_empty()
        && args.prompt.as_deref().map(str::trim).unwrap_or("").is_empty()
    {
        let err = OvError::not_supported("segmentation needs --point x,y prompts or a text prompt");
        return Ok(print_error(&err, args.json));
    }
    if !Path::new(&args.path).exists() {
        return Ok(print_error(&OvError::video_not_found(&args.path), args.json));
    }
    if !crate::runtime::is_image_source(Path::new(&args.path)) {
        #[cfg(feature = "onnx")]
        {
            return segment_video(&args, &points, &globals).await;
        }
        #[cfg(not(feature = "onnx"))]
        {
            let err = OvError::not_supported(
                "native segmentation requires a build with --features onnx",
            );
            return Ok(print_error(&err, args.json));
        }
    }

    #[cfg(feature = "onnx")]
    {
        let image = match image::open(&args.path) {
            Ok(image) => image.to_rgb8(),
            Err(e) => {
                return Ok(print_error(
                    &OvError::media_error(format!("Could not decode {}: {e}", args.path)),
                    args.json,
                ))
            }
        };
        if points.is_empty() {
            let cfg = globals.config().with_env();
            let out_dir = cfg.cache_dir.join("segmentation");
            std::fs::create_dir_all(&out_dir).map_err(|e| OvError::io(e.to_string()))?;
            let prompt = args.prompt.clone().unwrap_or_default();
            return run_sam3_on_frames(
                &[(0.0, args.path.clone(), image)],
                &prompt,
                &out_dir,
                &args.device,
                args.json,
            )
            .await;
        }
        let encoder = args
            .encoder
            .clone()
            .unwrap_or_else(|| "models/mobile-sam/encoder.onnx".to_string());
        let decoder = args
            .decoder
            .clone()
            .unwrap_or_else(|| "models/mobile-sam/decoder.onnx".to_string());
        let model = crate::inference::sam::SamModel::new(encoder, decoder, 2, &args.device);
        let embedding = match model.embed(&image).await {
            Ok(e) => e,
            Err(e) => return Ok(print_error(&e, args.json)),
        };
        let mask = match model
            .segment_with_index(&embedding, &points, args.mask_index)
            .await
        {
            Ok(m) => m,
            Err(e) => return Ok(print_error(&e, args.json)),
        };
        let cfg = globals.config().with_env();
        let out_dir = cfg.cache_dir.join("segmentation");
        std::fs::create_dir_all(&out_dir).map_err(|e| OvError::io(e.to_string()))?;
        let stem = Path::new(&args.path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("image");
        let mask_path = out_dir.join(format!("{stem}_mask.png"));
        let gray = image::GrayImage::from_raw(
            mask.width,
            mask.height,
            mask.mask.iter().map(|v| v * 255).collect(),
        )
        .ok_or_else(|| OvError::io("could not build mask image"))?;
        gray.save(&mask_path).map_err(|e| OvError::io(e.to_string()))?;
        let payload = json!({
            "schema_version": crate::core::events::SCHEMA_VERSION,
            "source": args.path,
            "prompt": args.prompt,
            "points": points.iter().map(|(x, y, positive)| json!({"x": x, "y": y, "positive": positive})).collect::<Vec<_>>(),
            "width": mask.width,
            "height": mask.height,
            "score": mask.score,
            "bbox": mask.bbox,
            "area": mask.area(),
            "mask_path": mask_path.to_string_lossy(),
        });
        if args.json {
            print_json(&payload);
        } else {
            println!(
                "Mask: {} (score {:.3}, area {}, bbox {:?})",
                mask_path.display(),
                mask.score,
                mask.area(),
                mask.bbox
            );
        }
        Ok(0)
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (&points, &globals);
        let err = OvError::not_supported("native segmentation requires a build with --features onnx");
        Ok(print_error(&err, args.json))
    }
}

#[cfg(feature = "onnx")]
fn sam3_models_dir() -> PathBuf {
    std::env::var("OPENVISION_SAM3_MODELS_DIR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            crate::core::config::openvision_home()
                .join("models")
                .join("sam3")
        })
}

#[cfg(feature = "onnx")]
async fn run_sam3_on_frames(
    frames: &[(f64, String, image::RgbImage)],
    prompt: &str,
    out_dir: &Path,
    device: &str,
    json_mode: bool,
) -> OvResult<i32> {
    if prompt.trim().is_empty() {
        return Ok(print_error(
            &OvError::config("Text-prompted segmentation needs a non-empty prompt"),
            json_mode,
        ));
    }
    let model = crate::inference::sam3::Sam3Model::new(sam3_models_dir(), device);
    let mut results: Vec<Value> = Vec::new();
    for (timestamp, frame_path, image) in frames {
        let detections = match model.segment_text(image, prompt).await {
            Ok(d) => d,
            Err(e) => return Ok(print_error(&e, json_mode)),
        };
        for (index, detection) in detections.iter().enumerate() {
            let mask_path = out_dir.join(format!(
                "sam3_{:010}_{index:03}_mask.png",
                (*timestamp * 100.0) as u64
            ));
            let pixels: Vec<u8> = detection.mask.iter().map(|v| v * 255).collect();
            image::GrayImage::from_raw(detection.width, detection.height, pixels)
                .ok_or_else(|| OvError::io("mask size mismatch"))?
                .save(&mask_path)
                .map_err(|e| OvError::io(e.to_string()))?;
            results.push(json!({
                "timestamp": timestamp,
                "frame_path": frame_path,
                "score": detection.score,
                "bbox": detection.bbox,
                "area": detection.area(),
                "mask_path": mask_path.to_string_lossy(),
            }));
        }
    }
    let payload = json!({
        "schema_version": crate::core::events::SCHEMA_VERSION,
        "prompt": prompt,
        "detections": results,
    });
    if json_mode {
        print_json(&payload);
    } else {
        println!("{} detection(s) for '{prompt}'", results.len());
        for entry in &results {
            println!(
                "[{:.2}s] score {:.3} bbox {}",
                entry["timestamp"].as_f64().unwrap_or(0.0),
                entry["score"].as_f64().unwrap_or(0.0),
                entry["bbox"]
            );
        }
    }
    Ok(0)
}

#[cfg(feature = "onnx")]
async fn segment_video(
    args: &SegmentArgs,
    points: &[(f32, f32, bool)],
    globals: &GlobalOpts,
) -> OvResult<i32> {
    let mut cfg = globals.config().with_env();
    cfg.raw_frames = true;
    cfg.transcribe = false;
    cfg.cache = false;
    cfg.force = true;
    cfg.save_frames = true;
    cfg.sampling.max_frames = args.max_frames.clamp(1, 60);
    if let Some(start) = &args.start {
        cfg.start_seconds = parse_time(start);
    }
    if let Some(end) = &args.end {
        cfg.end_seconds = parse_time(end);
    }
    cfg.validate()?;
    cfg.ensure_dirs().ok();
    let out_dir = cfg.cache_dir.join("segmentation");
    std::fs::create_dir_all(&out_dir).map_err(|e| OvError::io(e.to_string()))?;
    let mut tracker = crate::inference::tracking::Tracker::new(0.3, 3);

    let encoder = args
        .encoder
        .clone()
        .unwrap_or_else(|| "models/mobile-sam/encoder.onnx".to_string());
    let decoder = args
        .decoder
        .clone()
        .unwrap_or_else(|| "models/mobile-sam/decoder.onnx".to_string());
    let model = crate::inference::sam::SamModel::new(encoder, decoder, 2, &args.device);

    let sink: Arc<dyn EventSink> = Arc::new(NullSink::new(uuid::Uuid::new_v4().to_string()));
    let observed = match observe(cfg, &args.path, sink, CancellationToken::new()).await {
        Ok(result) => result,
        Err(e) => return Ok(print_error(&e, args.json)),
    };
    let frames = observed.raw_frames.unwrap_or_default();
    if frames.is_empty() {
        let err = OvError::media_error("No frames were selected for segmentation");
        return Ok(print_error(&err, args.json));
    }

    let mut entries: Vec<Value> = Vec::new();
    if points.is_empty() {
        let mut loaded: Vec<(f64, String, image::RgbImage)> = Vec::new();
        for frame in &frames {
            match image::open(&frame.path) {
                Ok(image) => loaded.push((frame.timestamp, frame.path.clone(), image.to_rgb8())),
                Err(e) => eprintln!("Warning: could not read frame {}: {e}", frame.path),
            }
        }
        let prompt = args.prompt.clone().unwrap_or_default();
        return run_sam3_on_frames(&loaded, &prompt, &out_dir, &args.device, args.json).await;
    }
    for frame in &frames {
        let path = &frame.path;
        let image = match image::open(path) {
            Ok(image) => image.to_rgb8(),
            Err(e) => {
                eprintln!("Warning: could not read frame {path}: {e}");
                continue;
            }
        };
        let embedding = match model.embed(&image).await {
            Ok(e) => e,
            Err(e) => return Ok(print_error(&e, args.json)),
        };
        let mask = match model
            .segment_with_index(&embedding, points, args.mask_index)
            .await
        {
            Ok(m) => m,
            Err(e) => return Ok(print_error(&e, args.json)),
        };
        let mask_path = out_dir.join(format!("frame_{:010}_mask.png", (frame.timestamp * 100.0) as u64));
        let gray = image::GrayImage::from_raw(
            mask.width,
            mask.height,
            mask.mask.iter().map(|v| v * 255).collect(),
        )
        .ok_or_else(|| OvError::io("could not build mask image"))?;
        gray.save(&mask_path).map_err(|e| OvError::io(e.to_string()))?;
        let detections: Vec<[f32; 4]> = mask.bbox.into_iter().collect();
        let track_id = tracker.update(frame.timestamp, &detections).first().copied();
        entries.push(json!({
            "timestamp": frame.timestamp,
            "score": mask.score,
            "bbox": mask.bbox,
            "area": mask.area(),
            "track_id": track_id,
            "mask_path": mask_path.to_string_lossy(),
        }));
    }

    let payload = json!({
        "schema_version": crate::core::events::SCHEMA_VERSION,
        "source": args.path,
        "prompt": args.prompt,
        "points": points.iter().map(|(x, y, positive)| json!({"x": x, "y": y, "positive": positive})).collect::<Vec<_>>(),
        "frames_processed": entries.len(),
        "frames": entries,
        "tracks": tracker.tracks().iter().map(|track| json!({
            "track_id": track.id,
            "bbox": track.bbox,
            "first_seen": track.first_seen,
            "last_seen": track.last_seen,
            "hits": track.hits,
        })).collect::<Vec<_>>(),
    });
    if args.json {
        print_json(&payload);
    } else {
        println!("Segmented {} frame(s) from {}", entries.len(), args.path);
        for entry in &payload["frames"].as_array().cloned().unwrap_or_default() {
            println!(
                "[{:.2}s] score {:.3} area {} bbox {}",
                entry["timestamp"].as_f64().unwrap_or(0.0),
                entry["score"].as_f64().unwrap_or(0.0),
                entry["area"].as_u64().unwrap_or(0),
                entry["bbox"]
            );
        }
    }
    Ok(0)
}

async fn cmd_ground(args: GroundArgs, globals: GlobalOpts) -> OvResult<i32> {
    if !Path::new(&args.path).exists() {
        return Ok(print_error(&OvError::video_not_found(&args.path), args.json));
    }
    let mut options = crate::grounding::GroundingOptions::default();
    if let Some(value) = &args.base_url {
        options.base_url = value.clone();
    }
    if let Some(value) = &args.model {
        options.model = value.clone();
    }

    // (timestamp, frame path, JPEG bytes)
    let mut frames: Vec<(f64, String, Vec<u8>)> = Vec::new();
    if crate::runtime::is_image_source(Path::new(&args.path)) {
        let image = match image::open(&args.path) {
            Ok(image) => image.to_rgb8(),
            Err(e) => {
                return Ok(print_error(
                    &OvError::media_error(format!("Could not decode {}: {e}", args.path)),
                    args.json,
                ))
            }
        };
        let (width, height) = image.dimensions();
        let jpeg = crate::grounding::encode_jpeg(&image.into_raw(), width, height)?;
        frames.push((0.0, args.path.clone(), jpeg));
    } else {
        let mut cfg = globals.config().with_env();
        cfg.raw_frames = true;
        cfg.transcribe = false;
        cfg.cache = false;
        cfg.force = true;
        cfg.save_frames = true;
        cfg.sampling.max_frames = args.max_frames.clamp(1, 60);
        if let Some(start) = &args.start {
            cfg.start_seconds = parse_time(start);
        }
        if let Some(end) = &args.end {
            cfg.end_seconds = parse_time(end);
        }
        cfg.validate()?;
        cfg.ensure_dirs().ok();
        let sink: Arc<dyn EventSink> = Arc::new(NullSink::new(uuid::Uuid::new_v4().to_string()));
        let observed = match observe(cfg, &args.path, sink, CancellationToken::new()).await {
            Ok(result) => result,
            Err(e) => return Ok(print_error(&e, args.json)),
        };
        for frame in observed.raw_frames.unwrap_or_default() {
            let image = match image::open(&frame.path) {
                Ok(image) => image.to_rgb8(),
                Err(e) => {
                    eprintln!("Warning: could not read frame {}: {e}", frame.path);
                    continue;
                }
            };
            let (width, height) = image.dimensions();
            let jpeg = crate::grounding::encode_jpeg(&image.into_raw(), width, height)?;
            frames.push((frame.timestamp, frame.path, jpeg));
        }
    }
    if frames.is_empty() {
        return Ok(print_error(
            &OvError::media_error("No frames were available for grounding"),
            args.json,
        ));
    }

    let mut results: Vec<Value> = Vec::new();
    for (timestamp, frame_path, jpeg) in &frames {
        match crate::grounding::locate_jpeg(jpeg, &args.query, &options).await {
            Ok(boxes) => results.push(json!({
                "timestamp": timestamp,
                "timestamp_str": format_timestamp(*timestamp),
                "frame_path": frame_path,
                "boxes": boxes,
                "query": args.query,
            })),
            Err(e) => return Ok(print_error(&e, args.json)),
        }
    }
    let payload = json!({
        "query": args.query,
        "video_path": args.path,
        "frames": results,
        "summary": "",
        "confidence": "high",
    });
    if args.json {
        print_json(&payload);
    } else {
        println!("Query: {}", args.query);
        for frame in &results {
            println!(
                "[{}] {} box(es)",
                frame["timestamp_str"].as_str().unwrap_or("00:00"),
                frame["boxes"].as_array().map(Vec::len).unwrap_or(0)
            );
            for bx in frame["boxes"].as_array().cloned().unwrap_or_default() {
                println!(
                    "  {} {:.2} [{:.3}, {:.3}, {:.3}, {:.3}]",
                    bx["label"].as_str().unwrap_or("object"),
                    bx["score"].as_f64().unwrap_or(0.0),
                    bx["x1"].as_f64().unwrap_or(0.0),
                    bx["y1"].as_f64().unwrap_or(0.0),
                    bx["x2"].as_f64().unwrap_or(0.0),
                    bx["y2"].as_f64().unwrap_or(0.0)
                );
            }
        }
    }
    Ok(0)
}

async fn cmd_diarize(args: DiarizeArgs, globals: GlobalOpts) -> OvResult<i32> {
    #[cfg(feature = "diarize")]
    {
        let cfg = globals.config().with_env();
        let (default_segmentation, default_embedding) =
            crate::diarization::resolve_default_models();
        let segmentation_model = args
            .segmentation_model
            .clone()
            .map(PathBuf::from)
            .unwrap_or(default_segmentation);
        let embedding_model = args
            .embedding_model
            .clone()
            .map(PathBuf::from)
            .unwrap_or(default_embedding);
        let options = crate::diarization::DiarizationOptions {
            segmentation_model,
            embedding_model,
            num_threads: cfg.budgets.cpu_threads.max(1) as i32,
            num_speakers: args.num_speakers,
            threshold: args.threshold,
        };
        match crate::diarization::diarize_media(
            Path::new(&args.path),
            &options,
            cfg.media.ffmpeg.as_deref(),
        )
        .await
        {
            Ok(result) => {
                if args.json {
                    print_json(&result);
                } else {
                    println!("Speakers: {}", result.num_speakers);
                    for segment in &result.segments {
                        println!(
                            "[{:7.2}-{:7.2}] speaker {}{}",
                            segment.start,
                            segment.end,
                            segment.speaker,
                            segment
                                .confidence
                                .map(|c| format!(" (confidence {c:.2})"))
                                .unwrap_or_default()
                        );
                    }
                }
                Ok(0)
            }
            Err(e) => Ok(print_error(&e, args.json)),
        }
    }
    #[cfg(not(feature = "diarize"))]
    {
        let _ = (&args, &globals);
        let err = OvError::not_supported("native diarization requires a build with --features diarize");
        Ok(print_error(&err, args.json))
    }
}

async fn cmd_transcribe(mut args: TranscribeArgs, globals: GlobalOpts) -> OvResult<i32> {
    if args.json && args.jsonl {
        eprintln!("Error: Choose either --json or --jsonl, not both.");
        return Ok(2);
    }
    if crate::media::download::is_url(&args.path) {
        match resolve_input_path(&args.path, &globals, None, None).await {
            Ok(p) => args.path = p,
            Err(e) => return Ok(print_error(&e, args.json)),
        }
    }
    if !Path::new(&args.path).exists() {
        let err = OvError::video_not_found(&args.path);
        return Ok(print_error(&err, args.json));
    }
    let mut cfg = globals.config();
    DeviceChoice::parse(&args.device)?;
    cfg.device = args.device.clone();
    cfg.transcribe = true;
    cfg.stt_provider = args.provider.clone();
    if let Some(m) = &args.model {
        cfg.stt_model = Some(m.clone());
        std::env::set_var("OPENVISION_STT_MODEL", m);
    }
    let window_start = match &args.from {
        Some(v) => match parse_time(v) {
            Some(s) => Some(s),
            None => return Ok(print_error(&OvError::config(format!("Invalid --from time: {v}")), args.json)),
        },
        None => None,
    };
    let window_end = match &args.to {
        Some(v) => match parse_time(v) {
            Some(s) => Some(s),
            None => return Ok(print_error(&OvError::config(format!("Invalid --to time: {v}")), args.json)),
        },
        None => None,
    };
    cfg.start_seconds = window_start;
    cfg.end_seconds = window_end;

    let job_id = uuid::Uuid::new_v4().to_string();
    let sink: Arc<dyn EventSink> = if args.jsonl {
        Arc::new(JsonlSink::new(std::io::stdout(), job_id))
    } else {
        Arc::new(NullSink::new(job_id))
    };
    let mut result = match transcribe(&cfg, &args.path, sink, CancellationToken::new()).await {
        Ok(r) => r,
        Err(e) => {
            if args.jsonl {
                return Ok(1);
            }
            return Ok(print_error(&e, args.json));
        }
    };

    if window_start.is_some() || window_end.is_some() {
        result.segments.retain(|seg| {
            let start = seg.start.unwrap_or(0.0);
            let end = seg.end.unwrap_or(start);
            window_start.map(|w| end >= w).unwrap_or(true) && window_end.map(|w| start <= w).unwrap_or(true)
        });
    }
    let full_text = result
        .segments
        .iter()
        .filter_map(|s| s.text.clone())
        .collect::<Vec<_>>()
        .join(" ");

    if let Some(path) = &args.save_to {
        let lines: Vec<String> = result
            .segments
            .iter()
            .map(|s| {
                let start = s.start.unwrap_or(0.0);
                let speaker = s
                    .speaker
                    .as_ref()
                    .filter(|sp| !sp.trim().is_empty())
                    .map(|sp| format!("[{sp}] "))
                    .unwrap_or_default();
                format!("[{}] {}{}", format_timestamp(start), speaker, s.text.clone().unwrap_or_default())
            })
            .collect();
        if let Some(parent) = Path::new(path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(path, lines.join("\n")).map_err(|e| OvError::io(e.to_string()))?;
        if !args.json && !args.jsonl {
            eprintln!("Transcript saved: {path}");
        }
    } else if args.save {
        let path = Path::new(&args.path).with_extension("txt");
        let lines: Vec<String> = result
            .segments
            .iter()
            .map(|s| {
                let start = s.start.unwrap_or(0.0);
                format!("[{}] {}", format_timestamp(start), s.text.clone().unwrap_or_default())
            })
            .collect();
        std::fs::write(&path, lines.join("\n")).map_err(|e| OvError::io(e.to_string()))?;
        if !args.json && !args.jsonl {
            eprintln!("Transcript saved: {}", path.display());
        }
    }

    if args.jsonl {
        return Ok(0);
    }
    if args.json {
        let segments: Vec<Value> = result
            .segments
            .iter()
            .map(|s| {
                json!({
                    "start": s.start.unwrap_or(0.0),
                    "end": s.end.unwrap_or(s.start.unwrap_or(0.0)),
                    "text": s.text.clone().unwrap_or_default(),
                    "confidence": Value::Null,
                    "speaker": s.speaker,
                })
            })
            .collect();
        let out = json!({
            "language": result.language,
            "duration_seconds": result.duration_seconds,
            "segments": segments,
            "full_text": full_text,
        });
        print_json(&out);
        return Ok(0);
    }
    println!(
        "Language: {} | Duration: {:.0}s | Segments: {}",
        result.language,
        result.duration_seconds,
        result.segments.len()
    );
    for seg in &result.segments {
        let start = seg.start.unwrap_or(0.0);
        let end = seg.end.unwrap_or(start);
        let speaker = seg
            .speaker
            .as_ref()
            .map(|s| format!("[{s}] "))
            .unwrap_or_default();
        println!(
            "{} -> {}  {}{}",
            format_timestamp(start),
            format_timestamp(end),
            speaker,
            seg.text.clone().unwrap_or_default()
        );
    }
    let _ = args.language;
    let _ = args.provider;
    Ok(0)
}

async fn cmd_memory(args: MemoryArgs, globals: GlobalOpts) -> OvResult<i32> {
    let cfg = globals.config();
    cfg.ensure_dirs().ok();
    match args.action {
        MemoryAction::Search { query, video, limit, json } => {
            let store = match crate::memory::VideoMemoryStore::open(&cfg.memory_db) {
                Ok(s) => s,
                Err(e) => return Ok(print_error(&e, json)),
            };
            let limit = limit.clamp(1, 100);
            let hits = match store.search(&query, limit, video.as_deref()) {
                Ok(h) => h,
                Err(e) => return Ok(print_error(&e, json)),
            };
            if json {
                print_json(&hits);
                return Ok(0);
            }
            if hits.is_empty() {
                println!("No matching memory intervals. Run `openvision observe VIDEO --memory` for higher visual coverage and transcript indexing.");
                return Ok(0);
            }
            for hit in &hits {
                println!(
                    "\n{} [{}–{}]",
                    hit.source_path,
                    format_mmss(hit.start_seconds),
                    format_mmss(hit.end_seconds)
                );
                if !hit.visual_evidence.is_empty() {
                    println!("Visual  {}", hit.visual_evidence);
                }
                if !hit.speech_evidence.is_empty() {
                    let speakers = if hit.speakers.is_empty() { "speaker unknown".to_string() } else { hit.speakers.join(", ") };
                    println!("Speech ({speakers})  {}", hit.speech_evidence);
                }
                if !hit.entities.is_empty() {
                    println!("Entities  {}", hit.entities.join(", "));
                }
                if !hit.speakers.is_empty() {
                    println!("Speaker-to-visible-person link: unverified; replay source to confirm.");
                }
            }
            Ok(0)
        }
        MemoryAction::Outline { video, json } => {
            let store = match crate::memory::VideoMemoryStore::open(&cfg.memory_db) {
                Ok(s) => s,
                Err(e) => return Ok(print_error(&e, json)),
            };
            let nodes = match store.outline(&video) {
                Ok(n) => n,
                Err(e) => return Ok(print_error(&e, json)),
            };
            if json {
                print_json(&nodes);
                return Ok(0);
            }
            if nodes.is_empty() {
                println!("No memory found for this source. Run `openvision observe VIDEO --memory` first.");
                return Ok(0);
            }
            let source = nodes
                .first()
                .map(|n| n.kind.clone())
                .unwrap_or_default();
            let _ = source;
            for node in &nodes {
                if node.kind == "root" {
                    println!("{video}");
                    println!("{}", if node.summary.is_empty() { "Video memory" } else { &node.summary });
                }
            }
            for section in nodes.iter().filter(|n| n.kind == "section") {
                println!(
                    "\n{}–{}  {}",
                    format_mmss(section.start_sec),
                    format_mmss(section.end_sec),
                    section.summary
                );
                for chunk in nodes
                    .iter()
                    .filter(|n| n.kind == "chunk" && n.parent_id.as_deref() == Some(section.node_id.as_str()))
                {
                    println!("  {} {}", format_mmss(chunk.start_sec), chunk.summary);
                }
            }
            Ok(0)
        }
        MemoryAction::Ask { video, question, limit, provider, base_url, model, json } => {
            let mut local = cfg.clone();
            if let Some(p) = provider {
                local.provider = p;
            }
            if let Some(u) = base_url {
                local.base_url = Some(u);
            }
            if let Some(m) = model {
                local.model = Some(m);
            }
            let sink: Arc<dyn EventSink> = Arc::new(NullSink::new(uuid::Uuid::new_v4().to_string()));
            let result = match ask_memory(&local, &video, &question, limit, sink, CancellationToken::new()).await {
                Ok(r) => r,
                Err(e) => return Ok(print_error(&e, json)),
            };
            if json {
                print_json(&result);
                return Ok(0);
            }
            println!("{} confidence", confidence_str(result.confidence).to_ascii_uppercase());
            println!("{}", result.answer);
            for ev in &result.evidence {
                println!(
                    "Evidence: {} [{}–{}] · speaker identity link {}",
                    ev.source, ev.interval[0], ev.interval[1], ev.identity_link
                );
            }
            Ok(0)
        }
        MemoryAction::Import { json } => {
            let summary = memory_import(&cfg);
            match summary {
                Ok(summary) => {
                    if json {
                        print_json(&summary);
                    } else {
                        let imported = summary["imported"].as_u64().unwrap_or(0);
                        let skipped = summary["skipped"].as_u64().unwrap_or(0);
                        println!("Imported {imported} run(s) into video memory ({skipped} skipped)");
                    }
                    Ok(0)
                }
                Err(e) => Ok(print_error(&e, json)),
            }
        }
        MemoryAction::Note { video, text, at, frame, json } => {
            let seconds = match parse_time(&at) {
                Some(s) => s,
                None => {
                    let err = OvError::config(format!("Invalid --at time: {at}"));
                    return Ok(print_error(&err, json));
                }
            };
            let store = match crate::memory::VideoMemoryStore::open(&cfg.memory_db) {
                Ok(s) => s,
                Err(e) => return Ok(print_error(&e, json)),
            };
            let recorded = match store.note(&video, seconds, &text, frame.as_deref()) {
                Ok(v) => v,
                Err(e) => {
                    if e.code == "VIDEO_NOT_FOUND" || e.code == "IO_ERROR" {
                        let err = OvError::video_not_found(&video);
                        return Ok(print_error(&err, json));
                    }
                    return Ok(print_error(&e, json));
                }
            };
            if json {
                print_json(&recorded);
            } else {
                let at_seconds = recorded["at_seconds"].as_f64().unwrap_or(seconds);
                println!(
                    "Noted {} in {} -> {}",
                    format_mmss(at_seconds),
                    Path::new(&video).file_name().and_then(|n| n.to_str()).unwrap_or(&video),
                    recorded["note"].as_str().unwrap_or("")
                );
            }
            Ok(0)
        }
        MemoryAction::Notes { video, json } => {
            let store = match crate::memory::VideoMemoryStore::open(&cfg.memory_db) {
                Ok(s) => s,
                Err(e) => return Ok(print_error(&e, json)),
            };
            let notes = match store.list_notes(video.as_deref()) {
                Ok(n) => n,
                Err(e) => return Ok(print_error(&e, json)),
            };
            if json {
                print_json(&notes);
                return Ok(0);
            }
            if notes.is_empty() {
                println!("No agent notes yet. Write one with: openvision memory note VIDEO \"...\" --at 1:23");
                return Ok(0);
            }
            for note in &notes {
                println!(
                    "{} [{}] {}",
                    Path::new(&note.source_path).file_name().and_then(|n| n.to_str()).unwrap_or(&note.source_path),
                    format_mmss(note.start_seconds),
                    note.text
                );
            }
            Ok(0)
        }
        MemoryAction::Status { json } => {
            let store = match crate::memory::VideoMemoryStore::open(&cfg.memory_db) {
                Ok(s) => s,
                Err(e) => return Ok(print_error(&e, json)),
            };
            let status = match store.status() {
                Ok(s) => s,
                Err(e) => return Ok(print_error(&e, json)),
            };
            if json {
                print_json(&status);
                return Ok(0);
            }
            println!("Local Video Memory");
            println!(
                "Sources: {}  Sections: {}  Evidence intervals: {}  (root nodes: {})",
                status.sources, status.sections, status.chunks, status.root_nodes
            );
            println!("Database: {}", status.database);
            Ok(0)
        }
        MemoryAction::Sources { json } => {
            let store = match crate::memory::VideoMemoryStore::open(&cfg.memory_db) {
                Ok(s) => s,
                Err(e) => return Ok(print_error(&e, json)),
            };
            let sources = match store.list_sources() {
                Ok(s) => s,
                Err(e) => return Ok(print_error(&e, json)),
            };
            if json {
                print_json(&sources);
                return Ok(0);
            }
            if sources.is_empty() {
                println!("No indexed videos yet. Run `openvision observe VIDEO --memory` to analyze and index one.");
                return Ok(0);
            }
            println!("Indexed Videos");
            for source in &sources {
                let name = Path::new(&source.source_path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(&source.source_path);
                let summary = source.summary.replace('\n', " ");
                let short: String = summary.chars().take(100).collect();
                println!(
                    "{}  {}  sections={} intervals={}  {}",
                    name,
                    format_mmss(source.end_seconds),
                    source.sections,
                    source.chunks,
                    short
                );
            }
            Ok(0)
        }
    }
}

fn memory_import(cfg: &RuntimeConfig) -> OvResult<Value> {
    let runs_path = &cfg.cache_dir;
    let store = crate::memory::VideoMemoryStore::open(&cfg.memory_db)?;
    let mut imported = 0u64;
    let mut skipped = 0u64;
    let mut sources: Vec<String> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(runs_path) {
        let mut dirs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        for run_dir in dirs {
            let artifact = run_dir.join("observations.json");
            if !artifact.is_file() {
                skipped += 1;
                continue;
            }
            let parsed = std::fs::read_to_string(&artifact)
                .ok()
                .and_then(|s| serde_json::from_str::<ObserveResult>(&s).ok());
            let Some(result) = parsed else {
                skipped += 1;
                continue;
            };
            let Some(source) = result.source_path.clone() else {
                skipped += 1;
                continue;
            };
            if !Path::new(&source).is_file() {
                skipped += 1;
                continue;
            }
            match store.build(
                &source,
                &run_dir,
                &result.summary,
                &result.timeline,
                &result.entities,
                &result.audio_segments,
                result.segmentation.as_ref(),
                result.duration_seconds,
            ) {
                Ok(_) => {
                    imported += 1;
                    sources.push(source);
                }
                Err(_) => skipped += 1,
            }
        }
    }
    Ok(json!({"imported": imported, "skipped": skipped, "sources": sources}))
}

fn format_mmss(seconds: f64) -> String {
    let whole = if seconds.is_finite() && seconds > 0.0 { seconds.floor() as u64 } else { 0 };
    let h = whole / 3600;
    let m = (whole % 3600) / 60;
    let s = whole % 60;
    if h > 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

async fn cmd_serve(args: ServeArgs, globals: GlobalOpts) -> OvResult<i32> {
    let cfg = match globals.config().with_env() {
        c => c,
    };
    if let Err(e) = DeviceChoice::parse(&args.device) {
        return Ok(print_error(&e, false));
    }
    if let Err(e) = validate_bind(&args.host, args.token.as_deref()) {
        return Ok(print_error(&e, false));
    }
    if let Err(e) = cfg.ensure_dirs() {
        return Ok(print_error(&e, false));
    }
    let opts = ServerOptions {
        host: args.host.clone(),
        port: args.port,
        token: args.token.clone(),
        max_active_jobs: args.max_active_jobs,
        reuse_managed_sidecars: !args.no_reuse_managed,
    };
    let result = serve(cfg, opts, |addr| {
        println!("OpenVision server listening on http://{addr}");
        eprintln!("Endpoints: GET /health, POST /v1/jobs, GET /v1/jobs, GET /v1/jobs/{{id}}, GET /v1/jobs/{{id}}/events, POST /v1/jobs/{{id}}/cancel");
    })
    .await;
    match result {
        Ok(()) => Ok(0),
        Err(e) => Ok(print_error(&e, false)),
    }
}

const EMBEDDED_SKILL: &str = include_str!("../../SKILL.md");

fn cmd_skill() -> OvResult<i32> {
    print!("{EMBEDDED_SKILL}");
    Ok(0)
}

async fn cmd_install(args: InstallArgs, globals: GlobalOpts) -> OvResult<i32> {
    let root = crate::install::models_root(globals.model_dirs.first().map(PathBuf::as_path));
    if args.list || args.size.is_none() {
        let entries: Vec<Value> = crate::install::WHISPER_PRESETS
            .iter()
            .map(|preset| {
                json!({
                    "id": preset.id,
                    "provider": preset.provider,
                    "file": preset.file_name,
                    "url": preset.url,
                    "approx_bytes": preset.approx_bytes,
                    "installed": crate::install::is_installed(preset, &root),
                    "path": crate::install::destination(preset, &root),
                })
            })
            .collect();
        if args.json {
            print_json(&json!({"models_root": root, "presets": entries}));
        } else {
            println!("Models root: {}", root.display());
            for preset in crate::install::WHISPER_PRESETS {
                let state = if crate::install::is_installed(preset, &root) {
                    "installed"
                } else {
                    "not installed"
                };
                println!(
                    "  whisper/{:<9} {:>7.1} MB  {}",
                    preset.id,
                    preset.approx_bytes as f64 / 1_000_000.0,
                    state
                );
            }
            println!("Install with: openvision install <size>");
        }
        return Ok(0);
    }
    let size = args.size.unwrap_or_default();
    let preset = match crate::install::whisper_preset(&size) {
        Ok(p) => p,
        Err(e) => return Ok(print_error(&e, args.json)),
    };
    match crate::install::download_model(preset, &root, 4 * 1024 * 1024 * 1024).await {
        Ok(path) => {
            if args.json {
                print_json(&json!({"installed": true, "id": preset.id, "path": path}));
            } else {
                println!("Installed whisper/{} -> {}", preset.id, path.display());
            }
            Ok(0)
        }
        Err(e) => Ok(print_error(&e, args.json)),
    }
}

async fn cmd_mcp(globals: GlobalOpts) -> OvResult<i32> {
    let opts = crate::mcp::McpOptions {
        ffmpeg: globals.ffmpeg.clone(),
        ffprobe: globals.ffprobe.clone(),
    };
    match crate::mcp::serve_stdio(opts).await {
        Ok(()) => Ok(0),
        Err(e) => {
            // Keep stdout clean for MCP protocol messages.
            eprintln!("Error: [{}] {}", e.code, e.message);
            Ok(1)
        }
    }
}

fn fixture_for_scenario(scenario: &str) -> Option<PathBuf> {
    let map = [
        ("screen-recording", "screen_recording.mp4"),
        ("static-slide", "static_slide.mp4"),
        ("rotated", "rotated_phone.mp4"),
        ("vfr", "vfr_capture.mp4"),
        ("silent", "silent_clip.mp4"),
        ("audio-only", "audio_only.m4a"),
        ("image", "still.png"),
    ];
    let file = map
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(scenario.trim()))
        .map(|(_, f)| *f)?;
    Some(PathBuf::from("benchmarks").join("fixtures").join(file))
}

fn format_size(bytes: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else {
        format!("{:.1} MiB", bytes as f64 / MIB)
    }
}

async fn cmd_models(args: ModelsArgs) -> OvResult<i32> {
    let mut dirs = args.roots;
    dirs.extend(args.dirs);
    let report = crate::models::discover_models(&dirs);
    if args.json {
        print_json(&report);
        return Ok(0);
    }
    println!(
        "Models: {} (vlm {}, llm {}, projector {}, whisper {})",
        report.counts.total,
        report.counts.vlm,
        report.counts.llm,
        report.counts.projector,
        report.counts.whisper
    );
    if report.models.is_empty() {
        println!("No local models found.");
    } else {
        for m in &report.models {
            let mut line = format!(
                "  - {}  {} [{}]  {}  {}",
                m.kind,
                m.name,
                m.id,
                format_size(m.size_bytes),
                m.path
            );
            if let Some(projector) = &m.projector_path {
                line.push_str(&format!("\n      projector: {projector}"));
            }
            if let Some(arch) = &m.architecture {
                line.push_str(&format!("\n      architecture: {arch}"));
                if let Some(quant) = &m.quantization {
                    line.push_str(&format!("  quantization: {quant}"));
                }
            }
            if let Some(license) = &m.license {
                line.push_str(&format!("\n      license: {license}"));
            }
            println!("{line}");
        }
    }
    if !report.warnings.is_empty() {
        println!("Warnings:");
        for w in &report.warnings {
            println!("  - {w}");
        }
    }
    Ok(0)
}

const EMBEDDED_SBOM_JSON: &str = include_str!("../../docs/sbom.cdx.json");
const EMBEDDED_LICENSES_MD: &str = include_str!("../../docs/third-party-licenses.md");

fn cmd_sbom(args: SbomArgs) -> OvResult<i32> {
    if args.json {
        print!("{EMBEDDED_SBOM_JSON}");
        return Ok(0);
    }
    if args.licenses {
        print!("{EMBEDDED_LICENSES_MD}");
        return Ok(0);
    }
    let components = EMBEDDED_SBOM_JSON.matches("\"bom-ref\": \"pkg:cargo/").count();
    println!("OpenVision {} SBOM", crate::VERSION);
    println!("format: CycloneDX 1.5");
    println!("cargo components (including first-party): {components}");
    println!("Use --json for the CycloneDX JSON document or --licenses for the Markdown license inventory.");
    Ok(0)
}

async fn cmd_benchmark(args: BenchmarkArgs, globals: GlobalOpts) -> OvResult<i32> {
    let fixture = if let Some(f) = &args.fixture {
        PathBuf::from(f)
    } else if let Some(s) = &args.scenario {
        match fixture_for_scenario(s) {
            Some(p) => p,
            None => {
                let err = OvError::config(format!(
                    "Unknown scenario '{s}'. Known: screen-recording, static-slide, rotated, vfr, silent, audio-only, image"
                ));
                return Ok(print_error(&err, args.json));
            }
        }
    } else {
        let err = OvError::config("Pass --fixture PATH or --scenario NAME (see docs/benchmark-methodology.md)");
        return Ok(print_error(&err, args.json));
    };
    if !fixture.is_file() {
        let err = OvError::video_not_found(&fixture.to_string_lossy());
        return Ok(print_error(&err, args.json));
    }
    let cfg = globals.config();
    cfg.ensure_dirs().ok();
    let mut report = match benchmark_fixture(&cfg, &fixture.to_string_lossy(), &args.mode, args.repeats).await {
        Ok(r) => r,
        Err(e) => return Ok(print_error(&e, args.json)),
    };

    if let Some(compare) = &args.compare {
        if compare.eq_ignore_ascii_case("legacy") {
            report.legacy_comparison = Some(compare_legacy_probe(&fixture).await);
        } else {
            let err = OvError::config(format!("Unsupported --compare value '{compare}'. Use: legacy"));
            return Ok(print_error(&err, args.json));
        }
    }

    if let Some(dir) = &args.output {
        let dir_path = Path::new(dir);
        std::fs::create_dir_all(dir_path).map_err(|e| OvError::io(e.to_string()))?;
        let name = args
            .scenario
            .clone()
            .or_else(|| fixture.file_stem().and_then(|s| s.to_str()).map(|s| s.to_string()))
            .unwrap_or_else(|| "report".to_string());
        let out_path = dir_path.join(format!("{name}.json"));
        let bytes = serde_json::to_vec_pretty(&report)?;
        std::fs::write(&out_path, bytes).map_err(|e| OvError::io(e.to_string()))?;
    }

    if args.json {
        print_json(&report);
        return Ok(0);
    }
    println!("OpenVision benchmark report ({})", report.generated_at);
    println!("Fixture: {} ({}x{}, {:.2} fps, {:.1}s)", report.fixture.path, report.fixture.width, report.fixture.height, report.fixture.fps, report.fixture.duration_seconds);
    println!("Pipeline: {}", report.pipeline);
    println!("Mode: {}  Repeats: {}", report.mode, report.metrics.repeats);
    println!("Environment: {} / {} {} cores, python_required={}", report.environment.os, report.environment.arch, report.environment.logical_cores, report.environment.python_required);
    println!(
        "Median probe: {:.2} ms | decode+select: {:.2} ms | total: {:.2} ms | p95 total: {:.2} ms",
        report.metrics.median_probe_ms,
        report.metrics.median_decode_select_ms,
        report.metrics.median_total_ms,
        report.metrics.p95_total_ms
    );
    println!(
        "Frames observed: {:?} | selected: {:?} | coverage: {:?}%",
        report.metrics.frames_observed, report.metrics.frames_selected, report.metrics.coverage_percent
    );
    if let Some(legacy) = &report.legacy_comparison {
        println!("Legacy comparison: {}", serde_json::to_string(legacy).unwrap_or_default());
    }
    for note in &report.notes {
        println!("Note: {note}");
    }
    Ok(0)
}

async fn compare_legacy_probe(fixture: &Path) -> Value {
    let python_candidates: Vec<PathBuf> = {
        let mut v = Vec::new();
        let venv = PathBuf::from(".venv").join("Scripts").join("python.exe");
        if venv.is_file() {
            v.push(venv);
        }
        let unix_venv = PathBuf::from(".venv").join("bin").join("python");
        if unix_venv.is_file() {
            v.push(unix_venv);
        }
        v.push(PathBuf::from("python"));
        v
    };
    let mut last_reason = String::from("no python interpreter found");
    for python in python_candidates {
        let mut runs = Vec::new();
        let mut failed = None;
        for _ in 0..3 {
            let started = Instant::now();
            let mut cmd = tokio::process::Command::new(&python);
            cmd.args([
                "-m",
                "openvision",
                "probe",
                &fixture.to_string_lossy(),
                "--json",
            ]);
            cmd.kill_on_drop(true);
            match tokio::time::timeout(std::time::Duration::from_secs(60), cmd.output()).await {
                Ok(Ok(out)) if out.status.success() => {
                    let ms = started.elapsed().as_secs_f64() * 1000.0;
                    runs.push((ms * 100.0).round() / 100.0);
                }
                Ok(Ok(out)) => {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    failed = Some(format!("legacy probe exited with {}: {}", out.status, stderr.chars().take(200).collect::<String>()));
                    break;
                }
                Ok(Err(e)) => {
                    failed = Some(format!("could not run {}: {e}", python.display()));
                    break;
                }
                Err(_) => {
                    failed = Some(format!("{} timed out after 60s", python.display()));
                    break;
                }
            }
        }
        if failed.is_none() && !runs.is_empty() {
            let mut sorted = runs.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let median = sorted[sorted.len() / 2];
            return json!({
                "status": "measured",
                "python": python.to_string_lossy(),
                "command": "python -m openvision probe <fixture> --json",
                "scope": "legacy probe subprocess wall time including Python startup; not a full observe comparison",
                "runs_ms": runs,
                "median_ms": median,
            });
        }
        if let Some(reason) = failed {
            last_reason = reason;
        }
    }
    json!({
        "status": "unavailable",
        "reason": last_reason,
    })
}

async fn cmd_status(args: StatusArgs, globals: GlobalOpts) -> OvResult<i32> {
    let cfg = globals.config();
    let home = openvision_home();
    let paths = json!({
        "home": home.to_string_lossy(),
        "observations": home.join("observations").to_string_lossy(),
        "downloads": home.join("downloads").to_string_lossy(),
        "runs": cfg.cache_dir.to_string_lossy(),
    });
    let caps = probe_capabilities(
        cfg.media.ffmpeg.as_deref(),
        cfg.media.ffprobe.as_deref(),
        "auto",
    );
    let gpu_name = caps
        .hardware
        .gpus
        .first()
        .map(|g| g.name.clone())
        .unwrap_or_else(|| "unknown".into());
    let vram_total_gb = caps
        .hardware
        .gpus
        .first()
        .and_then(|g| g.memory_mb)
        .map(|mb| (mb as f64 / 1024.0 * 10.0).round() / 10.0)
        .unwrap_or(0.0);
    let providers: Vec<Value> = caps
        .backends
        .iter()
        .map(|b| {
            json!({
                "name": b.name,
                "kind": b.kind,
                "configured": b.configured,
                "status": b.status,
                "endpoint": b.endpoint,
            })
        })
        .collect();
    let mut payload = json!({
        "gpu": gpu_name,
        "vram_total_gb": vram_total_gb,
        "vram_free_gb": 0.0,
        "loaded_models": [],
        "safe_mode": true,
        "queue": 0,
        "paths": paths,
        "providers": providers,
        "models": [],
    });
    if args.doctor {
        payload["doctor"] = serde_json::to_value(&caps).unwrap_or(Value::Null);
        payload["diagnostics"] = json!(caps
            .tools
            .iter()
            .map(|t| json!({
                "name": t.name,
                "ok": t.found,
                "detail": t.version.clone().unwrap_or_else(|| if t.found { "found".into() } else { "missing".into() }),
            }))
            .collect::<Vec<_>>());
    }
    if args.json {
        print_json(&payload);
        return Ok(0);
    }
    println!("System Status");
    println!("GPU: {}", payload["gpu"].as_str().unwrap_or("unknown"));
    println!("Selected device: {}", caps.selected_device);
    println!("Python required: {}", if caps.python_required { "yes" } else { "no" });
    println!("Data Paths");
    println!("  Home: {}", home.display());
    println!("  Observations: {}", home.join("observations").display());
    println!("  Downloads: {}", home.join("downloads").display());
    println!("  Runs: {}", cfg.cache_dir.display());
    println!("Backends:");
    for b in &caps.backends {
        println!("  - {} [{}]: {}", b.name, b.kind, b.status);
    }
    if args.doctor {
        println!("Diagnostics:");
        for t in &caps.tools {
            println!("  - {}: {} {}", t.name, if t.found { "ok" } else { "missing" }, t.version.clone().unwrap_or_default());
        }
        for row in &caps.acceleration_matrix {
            println!("  - {}: {} ({})", row.platform, row.status, row.evidence);
        }
    }
    let _ = args.timeout;
    Ok(0)
}

async fn cmd_observations(args: ObservationsArgs, globals: GlobalOpts) -> OvResult<i32> {
    let _ = globals;
    let dir = openvision_home().join("observations");
    let action = args.action.trim().to_ascii_lowercase();
    let name = args.name.or(args.positional_name);
    match action.as_str() {
        "list" => {
            let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
                .map(|rd| {
                    rd.filter_map(|e| e.ok())
                        .map(|e| e.path())
                        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("md"))
                        .collect()
                })
                .unwrap_or_default();
            files.sort();
            files.reverse();
            if args.json {
                let mut items = Vec::new();
                for f in &files {
                    let meta = match std::fs::metadata(f) {
                        Ok(m) => m,
                        Err(_) => continue,
                    };
                    let modified = meta
                        .modified()
                        .ok()
                        .map(|t| chrono::DateTime::<chrono::Local>::from(t).to_rfc3339())
                        .unwrap_or_default();
                    items.push(json!({
                        "name": f.file_stem().and_then(|s| s.to_str()).unwrap_or(""),
                        "path": f.to_string_lossy(),
                        "size": meta.len(),
                        "modified": modified,
                    }));
                }
                println!("{}", serde_json::to_string_pretty(&items).unwrap_or_else(|_| "[]".into()));
                return Ok(0);
            }
            if files.is_empty() {
                println!("No saved observations yet in {}. Use --save-observations with observe.", dir.display());
                return Ok(0);
            }
            println!("Saved Observations ({})", files.len());
            for f in &files {
                let size = std::fs::metadata(f).map(|m| m.len()).unwrap_or(0);
                println!(
                    "{}  {} B  {}",
                    f.file_stem().and_then(|s| s.to_str()).unwrap_or(""),
                    size,
                    f.display()
                );
            }
            println!("Observations dir: {}", dir.display());
            Ok(0)
        }
        "view" => {
            let Some(name) = name else {
                eprintln!("Error: pass the observation name (--name or positional) for the view action");
                return Ok(1);
            };
            if name.is_empty()
                || Path::new(&name).file_name().and_then(|s| s.to_str()) != Some(name.as_str())
                || name == "."
                || name == ".."
                || name.contains(['*', '?', '[', ']'])
            {
                eprintln!("Error: Observation name must be a plain filename, without path or wildcard characters.");
                return Ok(1);
            }
            let candidate = dir.join(format!("{name}.md"));
            let path = if candidate.is_file() {
                candidate
            } else {
                let matches: Vec<PathBuf> = std::fs::read_dir(&dir)
                    .map(|rd| {
                        rd.filter_map(|e| e.ok())
                            .map(|e| e.path())
                            .filter(|p| {
                                p.extension().and_then(|x| x.to_str()) == Some("md")
                                    && p.file_stem()
                                        .and_then(|s| s.to_str())
                                        .map(|s| s.contains(&name))
                                        .unwrap_or(false)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if matches.len() == 1 {
                    matches[0].clone()
                } else if matches.len() > 1 {
                    eprintln!("Error: Ambiguous observation name: {name}. Use the exact filename stem.");
                    return Ok(1);
                } else {
                    eprintln!("Error: Observation not found: {name}");
                    eprintln!("Looked in: {}", dir.display());
                    return Ok(1);
                }
            };
            let content = std::fs::read_to_string(&path).map_err(|e| OvError::io(e.to_string()))?;
            print!("{content}");
            Ok(0)
        }
        other => {
            eprintln!("Error: Unknown action: {other} (use: list, view)");
            Ok(1)
        }
    }
}

// Keep imports used even when certain feature paths are compiled out.
#[allow(dead_code)]
fn _unused(_: Option<TimelineEntry>, _: Option<ObserveOptions>) {}
