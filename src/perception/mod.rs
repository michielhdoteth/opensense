//! Adaptive perception cascade.
//!
//! `cheap` features are computed for every observed frame; `Cascade` turns the
//! stream of features into a deterministic selection with logged reasons.
//! Frames are never rejected merely because they are visually similar: periodic
//! coverage anchors and a maximum observation gap are enforced regardless of
//! novelty.

pub mod cascade;
pub mod novelty;
pub mod policy;

pub use cascade::{Cascade, CascadeEvent, SelectionDecision, SelectionStats};
pub use novelty::{compute_features, ChangeScore, CheapFeatures};
pub use policy::{PolicyMode, SamplingPolicy, DEFAULT_MODES};
