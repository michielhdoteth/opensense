//! OpenVision 2.0 — Rust-native multimodal perception runtime.
//!
//! One crate, layered modules:
//!
//! - [`core`]: shared contracts (types, errors, events, config, capability probe)
//! - [`media`]: probing, incremental decode, audio extraction (FFmpeg adapter)
//! - [`perception`]: sampling policies, cheap novelty features, selection cascade
//! - [`inference`]: backend contract and bounded, resource-aware scheduler
//! - [`backends`]: feature adapters (raw evidence, OpenAI-compatible VLM, whisper.cpp server)
//! - [`memory`]: content-addressed cache and SQLite/FTS5 audiovisual memory
//! - [`models`]: local model cache discovery for GGUF/llama.cpp/LM Studio and whisper.cpp
//! - [`sidecar`]: managed local llama-server/whisper-server lifecycle for discovered models
//! - [`sbom`]: deterministic CycloneDX SBOM and third-party license report generation
//! - [`runtime`]: pipeline orchestration, streaming events, ask/transcribe/benchmark
//! - [`server`]: optional localhost HTTP service
//! - [`mcp`]: stdio Model Context Protocol adapter over the public CLI/service
//! - [`cli`]: native command-line interface

pub mod backends;
pub mod core;
#[cfg(feature = "diarize")]
pub mod diarization;
pub mod inference;
pub mod media;
pub mod memory;
pub mod models;
pub mod perception;
pub mod decision;
pub mod grounding;
pub mod install;
pub mod runtime;
pub mod sbom;
pub mod sidecar;
pub mod server;
pub mod mcp;
pub mod cli;

/// Crate version reported by `doctor` and `--version`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
