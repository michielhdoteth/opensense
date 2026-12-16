//! Durable state: source fingerprints, a content-addressed artifact cache, and
//! the SQLite/FTS5 audiovisual memory that is wire-compatible with the legacy
//! `VideoMemoryStore`.

pub mod cache;
pub mod fingerprint;
pub mod store;

pub use cache::ArtifactCache;
pub use fingerprint::{normalize_path, source_fingerprint, source_identity};
pub use store::{
    BuildSummary, MergeSummary, MemoryNote, MemoryNode, MemorySource, MemoryStatus,
    SearchHit, VideoMemoryStore,
};
