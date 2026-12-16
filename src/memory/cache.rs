//! Content-addressed artifact cache.
//!
//! Keys are namespaced and versioned:
//!
//! - `probe:v1:<fingerprint>` — source-independent metadata
//! - `sampling:v1:<fingerprint>:<policy-hash>` — selection decisions
//! - `frame:v1:<fingerprint>:<timestamp-ms>:<w>x<h>` — sampled frame bytes
//! - `infer:v1:<backend>:<model>:<prompt-hash>:<frame-hash>` — model output for
//!   one frame and one prompt
//! - `transcript:v1:<backend>:<model>:<audio-hash>` — speech output
//! - `observe:v1:<fingerprint>:<options-hash>` — a complete observation result
//! - `answer:v1:<model>:<question-hash>:<evidence-hash>` — prompt-dependent
//!   answer over retrieved evidence
//!
//! Prompt-dependent answers include the question hash and model so a cache hit
//! can never return an answer generated for a different query or model.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension};
use serde_json::Value;

use crate::core::error::{OvError, OvResult};

use super::fingerprint::content_key;

pub struct ArtifactCache {
    db_path: PathBuf,
    lock: Mutex<()>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CacheStats {
    pub entries: u64,
    pub total_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub db_path: String,
}

impl ArtifactCache {
    /// Open (and initialize) the cache database under `cache_dir`.
    pub fn open(cache_dir: &Path) -> OvResult<Self> {
        std::fs::create_dir_all(cache_dir).map_err(|e| OvError::io(e.to_string()))?;
        let db_path = cache_dir.join("artifacts").join("cache.db");
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| OvError::io(e.to_string()))?;
        }
        let cache = ArtifactCache { db_path, lock: Mutex::new(()) };
        cache.init()?;
        Ok(cache)
    }

    pub fn in_memory() -> OvResult<Self> {
        // Tests use a temp directory; this is a convenience alias.
        let dir = std::env::temp_dir().join(format!("ov-cache-{}", uuid::Uuid::new_v4()));
        ArtifactCache::open(&dir)
    }

    fn connect(&self) -> OvResult<Connection> {
        let conn = Connection::open(&self.db_path)
            .map_err(|e| OvError::store(format!("Cannot open cache database: {e}")))?;
        conn.busy_timeout(std::time::Duration::from_secs(30))
            .map_err(|e| OvError::store(e.to_string()))?;
        Ok(conn)
    }

    fn init(&self) -> OvResult<()> {
        let conn = self.connect()?;
        conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS ov_cache (
                key TEXT PRIMARY KEY,
                namespace TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                bytes INTEGER NOT NULL,
                value BLOB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_ov_cache_namespace ON ov_cache(namespace);
            CREATE TABLE IF NOT EXISTS ov_cache_stats (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                hits INTEGER NOT NULL DEFAULT 0,
                misses INTEGER NOT NULL DEFAULT 0
            );
            INSERT OR IGNORE INTO ov_cache_stats (id, hits, misses) VALUES (1, 0, 0);
            "#,
        )
        .map_err(|e| OvError::store(format!("Failed to initialize cache schema: {e}")))?;
        Ok(())
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Build a namespaced cache key from its parts. `namespace` already carries
    /// the versioned prefix (e.g. `infer:v1:<backend>:<model>:<prompt-hash>`).
    pub fn key(namespace: &str, material: &str) -> String {
        format!("{namespace}:{}", &content_key(namespace, material.as_bytes())[..32])
    }

    pub fn get_bytes(&self, key: &str) -> OvResult<Option<Vec<u8>>> {
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let conn = self.connect()?;
        let val: Option<Vec<u8>> = conn
            .query_row("SELECT value FROM ov_cache WHERE key = ?1", params![key], |row| row.get(0))
            .optional()
            .map_err(|e| OvError::store(e.to_string()))?;
        let hit = val.is_some();
        conn.execute(
            if hit {
                "UPDATE ov_cache_stats SET hits = hits + 1 WHERE id = 1"
            } else {
                "UPDATE ov_cache_stats SET misses = misses + 1 WHERE id = 1"
            },
            [],
        )
        .ok();
        Ok(val)
    }

    pub fn put_bytes(&self, key: &str, namespace: &str, value: &[u8]) -> OvResult<()> {
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let conn = self.connect()?;
        let now = unix_now();
        conn.execute(
            "INSERT INTO ov_cache (key, namespace, created_at, bytes, value) VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value, bytes = excluded.bytes, created_at = excluded.created_at",
            params![key, namespace, now, value.len() as i64, value],
        )
        .map_err(|e| OvError::store(e.to_string()))?;
        Ok(())
    }

    pub fn get_json(&self, key: &str) -> OvResult<Option<Value>> {
        match self.get_bytes(key)? {
            Some(bytes) => Ok(Some(
                serde_json::from_slice(&bytes)
                    .map_err(|e| OvError::new("SERIALIZATION_ERROR", format!("Corrupt cache entry: {e}")))?,
            )),
            None => Ok(None),
        }
    }

    pub fn put_json(&self, key: &str, namespace: &str, value: &Value) -> OvResult<()> {
        let bytes = serde_json::to_vec(value)
            .map_err(|e| OvError::new("SERIALIZATION_ERROR", e.to_string()))?;
        self.put_bytes(key, namespace, &bytes)
    }

    pub fn invalidate(&self, key: &str) -> OvResult<bool> {
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let conn = self.connect()?;
        let n = conn
            .execute("DELETE FROM ov_cache WHERE key = ?1", params![key])
            .map_err(|e| OvError::store(e.to_string()))?;
        Ok(n > 0)
    }

    pub fn clear_namespace(&self, namespace_prefix: &str) -> OvResult<u64> {
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let conn = self.connect()?;
        let n = conn
            .execute(
                "DELETE FROM ov_cache WHERE namespace LIKE ?1 ESCAPE '\\'",
                params![format!("{}%", escape_like(namespace_prefix))],
            )
            .map_err(|e| OvError::store(e.to_string()))?;
        Ok(n as u64)
    }

    /// Evict the oldest entries until total stored bytes are under `max_bytes`.
    pub fn evict_to(&self, max_bytes: u64) -> OvResult<u64> {
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let conn = self.connect()?;
        let total: i64 = conn
            .query_row("SELECT COALESCE(SUM(bytes), 0) FROM ov_cache", [], |r| r.get(0))
            .map_err(|e| OvError::store(e.to_string()))?;
        if total as u64 <= max_bytes {
            return Ok(0);
        }
        let mut removed = 0u64;
        let mut remaining = total;
        let mut stmt = conn
            .prepare("SELECT key, bytes FROM ov_cache ORDER BY created_at ASC, key ASC")
            .map_err(|e| OvError::store(e.to_string()))?;
        let rows: Vec<(String, i64)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .map_err(|e| OvError::store(e.to_string()))?
            .filter_map(|r| r.ok())
            .collect();
        drop(stmt);
        for (key, bytes) in rows {
            if remaining as u64 <= max_bytes {
                break;
            }
            conn.execute("DELETE FROM ov_cache WHERE key = ?1", params![key])
                .map_err(|e| OvError::store(e.to_string()))?;
            remaining -= bytes;
            removed += 1;
        }
        Ok(removed)
    }

    pub fn stats(&self) -> OvResult<CacheStats> {
        let conn = self.connect()?;
        let entries: i64 = conn
            .query_row("SELECT COUNT(*) FROM ov_cache", [], |r| r.get(0))
            .map_err(|e| OvError::store(e.to_string()))?;
        let total: i64 = conn
            .query_row("SELECT COALESCE(SUM(bytes), 0) FROM ov_cache", [], |r| r.get(0))
            .map_err(|e| OvError::store(e.to_string()))?;
        let (hits, misses): (i64, i64) = conn
            .query_row("SELECT hits, misses FROM ov_cache_stats WHERE id = 1", [], |r| Ok((r.get(0)?, r.get(1)?)))
            .map_err(|e| OvError::store(e.to_string()))?;
        Ok(CacheStats {
            entries: entries as u64,
            total_bytes: total as u64,
            hits: hits as u64,
            misses: misses as u64,
            db_path: self.db_path.to_string_lossy().to_string(),
        })
    }
}

fn escape_like(prefix: &str) -> String {
    prefix.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_")
}

fn unix_now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

/// Canonical namespace builders so callers cannot accidentally share keys
/// between prompt-dependent and prompt-independent data.
pub mod ns {
    pub fn probe(fingerprint: &str) -> String {
        format!("probe:v1:{fingerprint}")
    }
    pub fn observe(fingerprint: &str, options_hash: &str) -> String {
        format!("observe:v1:{fingerprint}:{options_hash}")
    }
    pub fn infer(backend: &str, model: &str, prompt_hash: &str) -> String {
        format!("infer:v1:{backend}:{model}:{prompt_hash}")
    }
    pub fn transcript(backend: &str, model: &str) -> String {
        format!("transcript:v1:{backend}:{model}")
    }
    pub fn answer(model: &str, question_hash: &str, evidence_hash: &str) -> String {
        format!("answer:v1:{model}:{question_hash}:{evidence_hash}")
    }
    pub fn sampling(fingerprint: &str, policy_hash: &str) -> String {
        format!("sampling:v1:{fingerprint}:{policy_hash}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn round_trips_and_isolates_namespaces() {
        let dir = tempfile::tempdir().unwrap();
        let cache = ArtifactCache::open(dir.path()).unwrap();
        let k1 = ArtifactCache::key(&ns::infer("openai-compatible", "model-a", "prompt-1"), "frame-1");
        let k2 = ArtifactCache::key(&ns::infer("openai-compatible", "model-a", "prompt-2"), "frame-1");
        let k3 = ArtifactCache::key(&ns::infer("openai-compatible", "model-b", "prompt-1"), "frame-1");
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
        cache.put_json(&k1, &ns::infer("openai-compatible", "model-a", "prompt-1"), &json!({"text": "answer for prompt 1"})).unwrap();
        assert_eq!(cache.get_json(&k1).unwrap().unwrap()["text"], "answer for prompt 1");
        assert!(cache.get_json(&k2).unwrap().is_none(), "different prompt must not hit");
        assert!(cache.get_json(&k3).unwrap().is_none(), "different model must not hit");
        let stats = cache.stats().unwrap();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 2);
    }

    #[test]
    fn eviction_bounds_the_cache_and_invalidation_removes_entries() {
        let dir = tempfile::tempdir().unwrap();
        let cache = ArtifactCache::open(dir.path()).unwrap();
        for i in 0..10 {
            let k = ArtifactCache::key("blob:v1", &i.to_string());
            cache.put_bytes(&k, "blob:v1", &vec![7u8; 1024]).unwrap();
        }
        assert_eq!(cache.stats().unwrap().entries, 10);
        let removed = cache.evict_to(4 * 1024).unwrap();
        assert!(removed >= 6);
        assert!(cache.stats().unwrap().total_bytes <= 4 * 1024);
        let k = ArtifactCache::key("blob:v1", "x");
        cache.put_bytes(&k, "blob:v1", b"data").unwrap();
        assert!(cache.invalidate(&k).unwrap());
        assert!(!cache.invalidate(&k).unwrap());
    }

    #[test]
    fn clears_only_the_requested_namespace() {
        let dir = tempfile::tempdir().unwrap();
        let cache = ArtifactCache::open(dir.path()).unwrap();
        cache.put_bytes("a1", "probe:v1:abc", b"x").unwrap();
        cache.put_bytes("b1", "probe:v1:def", b"y").unwrap();
        cache.put_bytes("c1", "infer:v1:m:p:f", b"z").unwrap();
        assert_eq!(cache.clear_namespace("probe:v1:abc").unwrap(), 1);
        assert!(cache.get_bytes("a1").unwrap().is_none());
        assert!(cache.get_bytes("b1").unwrap().is_some());
        assert!(cache.get_bytes("c1").unwrap().is_some());
    }
}
