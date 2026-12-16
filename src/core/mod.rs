//! Shared contracts for the OpenVision 2.0 runtime.
//!
//! This crate has no I/O of its own beyond capability probing. It defines the
//! data shapes that cross crate and process boundaries: probe results, evidence
//! entries, streaming events, configuration and typed errors.

pub mod capability;
pub mod config;
pub mod error;
pub mod events;
pub mod types;

pub use capability::{CapabilityReport, HardwareReport, ToolReport};
pub use config::{BudgetConfig, MediaConfig, RuntimeConfig, SamplingConfig};
pub use error::{OvError, OvResult};
pub use events::{EventEnvelope, EventSink, JsonlSink, MemorySink, PROTOCOL_VERSION, SCHEMA_VERSION};
pub use types::{
    AudioSegment, Confidence, ObserveResult, ProbeResult, RawFrame, SamplingCoverage, StageReport,
    TimelineEntry, TokenUsage,
};
