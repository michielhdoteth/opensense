//! Inference contracts and scheduler.
//!
//! `InferenceBackend` is the capability-driven contract described in FR-04.
//! `Scheduler` adds bounded admission control, resource budgeting, concurrency
//! limits, cancellation and per-request statistics (FR-05).

pub mod backend;
#[cfg(feature = "onnx")]
pub mod detection;
#[cfg(feature = "onnx")]
pub mod onnx;
pub mod preprocess;
#[cfg(feature = "onnx")]
pub mod sam;
#[cfg(feature = "onnx")]
pub mod sam3;
pub mod scheduler;
pub mod session_pool;
pub mod tracking;

pub use backend::{
    BackendCapabilities, HealthStatus, InferenceBackend, InferenceInput, InferenceRequest,
    InferenceResponse, Modality, ModelHandle, ModelSpec, ResourceEstimate, TranscriptSegmentOut,
};
pub use scheduler::{Scheduler, SchedulerStats};
