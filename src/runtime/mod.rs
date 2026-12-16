//! Pipeline orchestration: observe, transcribe, ask, benchmark.
//!
//! The runtime owns the end-to-end flow (probe -> adaptive sampling ->
//! scheduled inference -> streaming events -> memory/cache) and is the only
//! layer the CLI and HTTP server call.

pub mod ask;
pub mod benchmark;
pub mod observe;
pub mod transcribe;

pub use ask::{ask_memory, ask_video, AskEvidence, AskResult, VideoAskEvidence, VideoAskResult};
pub use observe::{image_result_from_observe, is_image_source, visible_text_lines, READ_TEXT_PROMPT_SUFFIX};
pub use benchmark::{benchmark_fixture, BenchmarkEnvironment, BenchmarkMetrics, BenchmarkReport};
pub use observe::{observe, observe_with_default_sink, ObserveOptions};
pub use transcribe::{transcribe, TranscribeResult};
