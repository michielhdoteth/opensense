//! Pipeline orchestration: observe, transcribe, ask, benchmark.
//!
//! The runtime owns the end-to-end flow (probe -> adaptive sampling ->
//! scheduled inference -> streaming events -> memory/cache) and is the only
//! layer the CLI and HTTP server call.

pub mod ask;
pub mod benchmark;
pub mod observe;
pub mod transcribe;

pub use ask::{ask_memory, ask_video, AskEvidence, AskResult};
pub use benchmark::{benchmark_fixture, BenchmarkEnvironment, BenchmarkMetrics, BenchmarkReport};
pub use observe::{observe, observe_with_default_sink, ObserveOptions};
pub use transcribe::{transcribe, TranscribeResult};
