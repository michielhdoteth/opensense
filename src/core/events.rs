//! Streaming event envelopes.
//!
//! The legacy JSONL wire format is `{"event": ..., "data": ..., "ts": ...}`.
//! v2 adds top-level `schema_version`, `job_id` and `event_id` keys. They are
//! additive: a v1 parser that reads `event`/`data`/`ts` keeps working.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use chrono::Local;
use serde::{Deserialize, Serialize};

pub const PROTOCOL_VERSION: &str = "2.0";
pub const SCHEMA_VERSION: &str = "2.0";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventEnvelope {
    /// Legacy event name.
    pub event: String,
    /// Legacy payload.
    pub data: serde_json::Value,
    /// Legacy ISO-8601 local timestamp.
    pub ts: String,
    /// Additive v2 extension: schema version of this envelope.
    #[serde(default = "default_schema")]
    pub schema_version: String,
    /// Additive v2 extension: job identifier.
    #[serde(default)]
    pub job_id: String,
    /// Additive v2 extension: monotonically increasing per-job event id.
    #[serde(default)]
    pub event_id: u64,
}

fn default_schema() -> String {
    SCHEMA_VERSION.to_string()
}

/// Sink for streaming events. Implementations must be cheap and non-blocking
/// enough for the pipeline; JSONL writes go straight to stdout/stderr.
pub trait EventSink: Send + Sync {
    fn emit(&self, event: &str, data: serde_json::Value);
    fn job_id(&self) -> &str;
}

/// Writes one JSON object per line to a writer (stdout or a file).
pub struct JsonlSink<W: Write + Send + 'static> {
    writer: Mutex<W>,
    job_id: String,
    next_id: AtomicU64,
}

impl<W: Write + Send + 'static> JsonlSink<W> {
    pub fn new(writer: W, job_id: impl Into<String>) -> Self {
        JsonlSink { writer: Mutex::new(writer), job_id: job_id.into(), next_id: AtomicU64::new(0) }
    }

    pub fn emit(&self, event: &str, data: serde_json::Value) {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let env = EventEnvelope {
            event: event.to_string(),
            data,
            ts: Local::now().to_rfc3339(),
            schema_version: SCHEMA_VERSION.to_string(),
            job_id: self.job_id.clone(),
            event_id: id,
        };
        if let Ok(line) = serde_json::to_string(&env) {
            if let Ok(mut w) = self.writer.lock() {
                let _ = w.write_all(line.as_bytes());
                let _ = w.write_all(b"\n");
                let _ = w.flush();
            }
        }
    }
}

impl<W: Write + Send + 'static> EventSink for JsonlSink<W> {
    fn emit(&self, event: &str, data: serde_json::Value) {
        JsonlSink::emit(self, event, data);
    }
    fn job_id(&self) -> &str {
        &self.job_id
    }
}

/// Collects events in memory (used by the server job log and tests).
#[derive(Default)]
pub struct MemorySink {
    events: Mutex<Vec<EventEnvelope>>,
    job_id: String,
    next_id: AtomicU64,
}

impl MemorySink {
    pub fn new(job_id: impl Into<String>) -> Self {
        MemorySink { events: Mutex::new(Vec::new()), job_id: job_id.into(), next_id: AtomicU64::new(0) }
    }
    pub fn snapshot(&self) -> Vec<EventEnvelope> {
        self.events.lock().map(|v| v.clone()).unwrap_or_default()
    }
    pub fn len(&self) -> usize {
        self.events.lock().map(|v| v.len()).unwrap_or(0)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl EventSink for MemorySink {
    fn emit(&self, event: &str, data: serde_json::Value) {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let env = EventEnvelope {
            event: event.to_string(),
            data,
            ts: Local::now().to_rfc3339(),
            schema_version: SCHEMA_VERSION.to_string(),
            job_id: self.job_id.clone(),
            event_id: id,
        };
        if let Ok(mut v) = self.events.lock() {
            v.push(env);
        }
    }
    fn job_id(&self) -> &str {
        &self.job_id
    }
}

/// Emits to several sinks.
pub struct TeeSink {
    sinks: Vec<Arc<dyn EventSink>>,
    job_id: String,
}

impl TeeSink {
    pub fn new(job_id: impl Into<String>, sinks: Vec<Arc<dyn EventSink>>) -> Self {
        TeeSink { sinks, job_id: job_id.into() }
    }
}

impl EventSink for TeeSink {
    fn emit(&self, event: &str, data: serde_json::Value) {
        for s in &self.sinks {
            s.emit(event, data.clone());
        }
    }
    fn job_id(&self) -> &str {
        &self.job_id
    }
}

/// A sink that drops everything. Useful for quiet/library calls.
pub struct NullSink {
    job_id: String,
}
impl NullSink {
    pub fn new(job_id: impl Into<String>) -> Self {
        NullSink { job_id: job_id.into() }
    }
}
impl EventSink for NullSink {
    fn emit(&self, _event: &str, _data: serde_json::Value) {}
    fn job_id(&self) -> &str {
        &self.job_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_is_legacy_compatible() {
        let raw = r#"{"event":"start","data":{"video":"a.mp4","mode":"balanced"},"ts":"2026-01-01T00:00:00"}"#;
        let env: EventEnvelope = serde_json::from_str(raw).unwrap();
        assert_eq!(env.event, "start");
        assert_eq!(env.data["mode"], "balanced");
        assert_eq!(env.event_id, 0);
        assert_eq!(env.schema_version, "2.0");
    }

    #[test]
    fn jsonl_sink_emits_one_line_per_event() {
        let buf: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
        struct Shared(Arc<Mutex<Vec<u8>>>);
        impl Write for Shared {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        {
            let sink = JsonlSink::new(Shared(buf.clone()), "job-1");
            sink.emit("start", serde_json::json!({"video": "x.mp4"}));
            sink.emit("done", serde_json::json!({}));
        }
        let bytes = buf.lock().unwrap().clone();
        let text = String::from_utf8(bytes).unwrap();
        let lines: Vec<&str> = text.trim().lines().collect();
        assert_eq!(lines.len(), 2);
        let first: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(first["event"], "start");
        assert_eq!(first["job_id"], "job-1");
        assert_eq!(first["event_id"], 0);
        let second: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(second["event_id"], 1);
    }
}
