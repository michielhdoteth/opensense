//! Media layer: probe, sequential decode with presentation timestamps, selective
//! seek decode and audio extraction.
//!
//! The adapter drives FFmpeg/ffprobe as child processes with argument vectors
//! (never a shell), so no media-derived string is shell-interpolated. This is
//! the portability fallback the PRD permits (`FR-02`); a direct libav binding
//! can replace `probe`/`decode` behind these functions without touching callers.

pub mod audio;
pub mod contact_sheet;
pub mod decode;
pub mod download;
pub mod probe;
pub mod tool;
pub mod viewer;

pub use decode::{decode_sequential, extract_frame_at, target_dimensions, DecodeOptions, DecodedFrame};
pub use probe::{deep_probe, probe, DeepProbe, ProbeOptions};
pub use tool::{resolve_tool, run_with_timeout};
