//! SQLite/FTS5 audiovisual memory, schema-compatible with the legacy
//! `openvision.core.video_memory.VideoMemoryStore`.
//!
//! The Rust runtime reads and writes the same `video_memory_nodes`,
//! `video_memory_fts` and `video_agent_notes` tables using the same
//! fingerprint formula and node shape, so memory built by either runtime is
//! searchable by the other. Nothing is migrated destructively.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::core::error::{OvError, OvResult};
use crate::core::types::{AudioSegment, TimelineEntry};

use super::fingerprint::source_identity;

pub const CHUNK_SECONDS: f64 = 30.0;
pub const SECTION_SECONDS: f64 = 300.0;

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS video_memory_nodes (
    node_id TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    source_path TEXT NOT NULL,
    run_dir TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('root','section','chunk')),
    parent_id TEXT,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    visual_text TEXT NOT NULL DEFAULT '',
    audio_text TEXT NOT NULL DEFAULT '',
    entities_json TEXT NOT NULL DEFAULT '[]',
    speakers_json TEXT NOT NULL DEFAULT '[]',
    evidence_json TEXT NOT NULL DEFAULT '[]',
    identity_links_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_video_memory_source
    ON video_memory_nodes(fingerprint, kind, start_sec);
CREATE VIRTUAL TABLE IF NOT EXISTS video_memory_fts USING fts5(
    node_id UNINDEXED, fingerprint UNINDEXED, source_path UNINDEXED,
    kind UNINDEXED, start_sec UNINDEXED, end_sec UNINDEXED,
    summary, visual_text, audio_text, entities, speakers,
    tokenize='unicode61'
);
CREATE TABLE IF NOT EXISTS video_agent_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint TEXT NOT NULL,
    source_path TEXT NOT NULL,
    start_sec REAL NOT NULL,
    text TEXT NOT NULL,
    frame_path TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_video_agent_notes
    ON video_agent_notes(fingerprint, start_sec);
"#;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildSummary {
    pub source: String,
    pub fingerprint: String,
    pub chunks: usize,
    pub sections: usize,
    pub speakers: Vec<String>,
    pub database: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeSummary {
    pub source: String,
    pub fingerprint: String,
    pub chunks: usize,
    pub sections: usize,
    pub speakers: Vec<String>,
    pub database: String,
    pub merged: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearchHit {
    pub source_path: String,
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub summary: String,
    pub visual_evidence: String,
    pub speech_evidence: String,
    pub entities: Vec<String>,
    pub speakers: Vec<String>,
    pub speaker_to_visible_person: String,
    pub evidence: Vec<Value>,
    pub identity_links: Vec<Value>,
    pub run_dir: String,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryNote {
    pub source_path: String,
    pub start_seconds: f64,
    pub text: String,
    pub frame_path: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryStatus {
    pub sources: i64,
    pub root_nodes: i64,
    pub sections: i64,
    pub chunks: i64,
    pub database: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemorySource {
    pub source_path: String,
    pub run_dir: String,
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub summary: String,
    pub indexed_at: String,
    pub sections: i64,
    pub chunks: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryNode {
    pub node_id: String,
    pub kind: String,
    pub parent_id: Option<String>,
    pub start_sec: f64,
    pub end_sec: f64,
    pub summary: String,
    pub visual_text: String,
    pub audio_text: String,
}

#[derive(Debug, Clone)]
struct SpeechItem {
    start: f64,
    end: f64,
    text: String,
    speaker: Option<String>,
}

#[derive(Debug, Clone)]
struct VisualItem {
    time: f64,
    text: String,
    modality: String,
    frame_path: Option<String>,
}

#[derive(Debug, Clone)]
struct SegmentedItem {
    time: f64,
    bbox: Value,
    score: Value,
    mask_path: Value,
    label: Value,
}

struct Bucket {
    index: usize,
    start: f64,
    end: f64,
    visual_text: String,
    audio_text: String,
    speakers: Vec<String>,
    entities: Vec<String>,
    evidence: Vec<Value>,
    summary: String,
}

struct Section {
    index: usize,
    start: f64,
    end: f64,
    children: Vec<usize>,
}

#[derive(Clone)]
struct NodeRow {
    node_id: String,
    fingerprint: String,
    source_path: String,
    run_dir: String,
    kind: String,
    parent_id: Option<String>,
    start_sec: f64,
    end_sec: f64,
    summary: String,
    visual_text: String,
    audio_text: String,
    entities_json: String,
    speakers_json: String,
    evidence_json: String,
    identity_links_json: String,
}

#[derive(Clone)]
struct FtsRow {
    node_id: String,
    fingerprint: String,
    source_path: String,
    kind: String,
    start_sec: String,
    end_sec: String,
    summary: String,
    visual_text: String,
    audio_text: String,
    entities: String,
    speakers: String,
}

pub struct VideoMemoryStore {
    database: PathBuf,
}

impl VideoMemoryStore {
    /// Open (creating if needed) the memory database and ensure the legacy
    /// schema exists.
    pub fn open(database: &Path) -> OvResult<Self> {
        if let Some(parent) = database.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| OvError::store(e.to_string()))?;
            }
        }
        let store = VideoMemoryStore { database: database.to_path_buf() };
        let conn = store.connect()?;
        conn.execute_batch(SCHEMA)
            .map_err(|e| OvError::store(format!("Failed to initialize video memory schema: {e}")))?;
        Ok(store)
    }

    pub fn database(&self) -> &Path {
        &self.database
    }

    fn connect(&self) -> OvResult<Connection> {
        let conn = Connection::open(&self.database)
            .map_err(|e| OvError::store(format!("Cannot open memory database: {e}")))?;
        conn.busy_timeout(std::time::Duration::from_secs(30))
            .map_err(|e| OvError::store(e.to_string()))?;
        conn.execute_batch("PRAGMA foreign_keys=ON;")
            .map_err(|e| OvError::store(e.to_string()))?;
        Ok(conn)
    }

    /// Build/replace one source's hierarchy from timestamped evidence.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        &self,
        source_path: &str,
        run_dir: &Path,
        summary: &str,
        timeline: &[TimelineEntry],
        entities: &[String],
        transcript_segments: &[AudioSegment],
        segmentation: Option<&Value>,
        duration_seconds: f64,
    ) -> OvResult<BuildSummary> {
        let identity = source_identity(source_path)?;
        let source = identity.resolved_path.clone();
        let fingerprint = identity.fingerprint.clone();
        let run = super::fingerprint::normalize_path(&run_dir.to_string_lossy()).to_string_lossy().to_string();
        let entities_sorted: Vec<String> = entities
            .iter()
            .map(|e| e.trim().to_string())
            .filter(|e| !e.is_empty())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        let visuals: Vec<VisualItem> = timeline
            .iter()
            .filter_map(|entry| {
                let mut modality = entry.modality.clone();
                let text = entry.observation.trim().to_string();
                if modality.is_empty() {
                    modality = "visual".into();
                }
                if modality == "visual" && text.starts_with("[SPEECH]") {
                    modality = "audio".into();
                }
                if modality == "visual" || modality == "grounding" {
                    Some(VisualItem {
                        time: finite_or_zero(entry.time_seconds),
                        text: format!("{}{}", if modality == "grounding" { "[GROUNDING] " } else { "" }, text),
                        modality,
                        frame_path: entry.frame_path.clone(),
                    })
                } else {
                    None
                }
            })
            .collect();

        let speech: Vec<SpeechItem> = transcript_segments
            .iter()
            .filter_map(|seg| {
                let text = seg.text.as_deref().unwrap_or("").trim().to_string();
                if text.is_empty() {
                    return None;
                }
                let start = finite_or_zero(seg.start.unwrap_or(0.0));
                let end = finite_or_zero(seg.end.unwrap_or(seg.start.unwrap_or(0.0)));
                let speaker = seg
                    .speaker
                    .as_deref()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                Some(SpeechItem { start, end, text, speaker })
            })
            .collect();

        let segmented: Vec<SegmentedItem> = segmentation
            .and_then(|s| s.get("objects"))
            .and_then(|o| o.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|obj| SegmentedItem {
                        time: finite_or_zero(obj.get("time_seconds").and_then(|v| v.as_f64()).unwrap_or(0.0)),
                        bbox: obj.get("bbox").cloned().unwrap_or(Value::Array(vec![])),
                        score: obj.get("score").cloned().unwrap_or(Value::Null),
                        mask_path: obj.get("mask_path").cloned().unwrap_or(Value::Null),
                        label: obj.get("label").cloned().unwrap_or(Value::Null),
                    })
                    .collect()
            })
            .unwrap_or_default();

        let mut max_time = duration_seconds.max(0.0);
        for v in &visuals {
            max_time = max_time.max(v.time);
        }
        for s in &speech {
            max_time = max_time.max(s.end);
        }
        for o in &segmented {
            max_time = max_time.max(o.time);
        }

        let bucket_count = std::cmp::max(1, (max_time / CHUNK_SECONDS).floor() as i64 + 1) as usize;
        let mut buckets: Vec<Bucket> = Vec::new();
        for index in 0..bucket_count {
            let start = index as f64 * CHUNK_SECONDS;
            let end = if max_time > 0.0 { (start + CHUNK_SECONDS).min(max_time) } else { start + CHUNK_SECONDS };
            let last = index == bucket_count - 1;
            let bucket_visual: Vec<&VisualItem> = visuals
                .iter()
                .filter(|v| in_bucket(v.time, start, end, last))
                .collect();
            let bucket_audio: Vec<&SpeechItem> = speech
                .iter()
                .filter(|s| s.start < end && s.end >= start)
                .collect();
            let bucket_segments: Vec<&SegmentedItem> = segmented
                .iter()
                .filter(|o| in_bucket(o.time, start, end, last))
                .collect();
            if bucket_visual.is_empty() && bucket_audio.is_empty() && bucket_segments.is_empty() {
                continue;
            }
            let visual_text = bucket_visual.iter().map(|v| v.text.clone()).collect::<Vec<_>>().join(" ");
            let audio_text = bucket_audio.iter().map(|s| s.text.clone()).collect::<Vec<_>>().join(" ");
            let speakers: Vec<String> = bucket_audio
                .iter()
                .filter_map(|s| s.speaker.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let mut evidence: Vec<Value> = Vec::new();
            for v in &bucket_visual {
                evidence.push(serde_json::json!({
                    "modality": v.modality,
                    "time_seconds": v.time,
                    "text": v.text,
                    "frame_path": v.frame_path,
                }));
            }
            for s in &bucket_audio {
                evidence.push(speech_evidence_json(s));
            }
            for o in &bucket_segments {
                evidence.push(serde_json::json!({
                    "modality": "segmentation",
                    "time": o.time,
                    "bbox": o.bbox,
                    "score": o.score,
                    "mask_path": o.mask_path,
                    "label": o.label,
                }));
            }
            let haystack = format!("{visual_text} {audio_text}").to_lowercase();
            let bucket_entities: Vec<String> = entities_sorted
                .iter()
                .filter(|e| haystack.contains(&e.to_lowercase()))
                .cloned()
                .collect();
            buckets.push(Bucket {
                index,
                start,
                end,
                summary: chunk_summary(&visual_text, &audio_text),
                visual_text,
                audio_text,
                speakers,
                entities: bucket_entities,
                evidence,
            });
        }

        let section_count = std::cmp::max(1, (max_time / SECTION_SECONDS).floor() as i64 + 1) as usize;
        let mut sections: Vec<Section> = Vec::new();
        for i in 0..section_count {
            let start = i as f64 * SECTION_SECONDS;
            let children: Vec<usize> = buckets
                .iter()
                .enumerate()
                .filter(|(_, b)| b.start >= start && b.start < start + SECTION_SECONDS)
                .map(|(idx, _)| idx)
                .collect();
            if !children.is_empty() {
                let end = if max_time > 0.0 { (start + SECTION_SECONDS).min(max_time) } else { start + SECTION_SECONDS };
                sections.push(Section { index: i, start, end, children });
            }
        }

        // Agent notes folded into their 30-second chunk.
        let agent_notes: Vec<(f64, String, Option<String>)> = {
            let conn = self.connect()?;
            let mut stmt = conn
                .prepare("SELECT start_sec, text, frame_path FROM video_agent_notes WHERE fingerprint=? ORDER BY start_sec")
                .map_err(|e| OvError::store(e.to_string()))?;
            let rows = stmt
                .query_map(params![fingerprint], |row| {
                    Ok((row.get::<_, f64>(0)?, row.get::<_, String>(1)?, row.get::<_, Option<String>>(2)?))
                })
                .map_err(|e| OvError::store(e.to_string()))?;
            rows.filter_map(|r| r.ok()).collect()
        };
        if !agent_notes.is_empty() {
            for bucket in buckets.iter_mut() {
                let notes: Vec<&(f64, String, Option<String>)> = agent_notes
                    .iter()
                    .filter(|(t, _, _)| *t >= bucket.start && *t < bucket.end)
                    .collect();
                if notes.is_empty() {
                    continue;
                }
                let note_text = notes
                    .iter()
                    .map(|(_, text, _)| format!("[AGENT] {text}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                bucket.visual_text = format!("{} {}", bucket.visual_text, note_text).trim().to_string();
                for (t, text, frame_path) in notes {
                    bucket.evidence.push(serde_json::json!({
                        "modality": "agent",
                        "time": t,
                        "text": text,
                        "frame_path": frame_path,
                    }));
                }
            }
        }

        // Recompute summaries after agent notes were folded in.
        for b in buckets.iter_mut() {
            b.summary = chunk_summary(&b.visual_text, &b.audio_text);
        }

        let mut node_rows: Vec<NodeRow> = Vec::new();
        let mut fts_rows: Vec<FtsRow> = Vec::new();
        let mut push_node = |node_id: String,
                             kind: &str,
                             parent: Option<String>,
                             start: f64,
                             end: f64,
                             node_summary: &str,
                             visual: &str,
                             audio: &str,
                             node_entities: &[String],
                             speakers: &[String],
                             evidence: &[Value]| {
            let identity_links: Vec<Value> = speakers
                .iter()
                .map(|s| serde_json::json!({"speaker": s, "visible_person": null, "status": "unverified"}))
                .collect();
            node_rows.push(NodeRow {
                node_id: node_id.clone(),
                fingerprint: fingerprint.clone(),
                source_path: source.clone(),
                run_dir: run.clone(),
                kind: kind.to_string(),
                parent_id: parent,
                start_sec: start,
                end_sec: end,
                summary: node_summary.to_string(),
                visual_text: visual.to_string(),
                audio_text: audio.to_string(),
                entities_json: serde_json::to_string(node_entities).unwrap_or_else(|_| "[]".into()),
                speakers_json: serde_json::to_string(speakers).unwrap_or_else(|_| "[]".into()),
                evidence_json: serde_json::to_string(evidence).unwrap_or_else(|_| "[]".into()),
                identity_links_json: serde_json::to_string(&identity_links).unwrap_or_else(|_| "[]".into()),
            });
            fts_rows.push(FtsRow {
                node_id,
                fingerprint: fingerprint.clone(),
                source_path: source.clone(),
                kind: kind.to_string(),
                start_sec: format_sec(start),
                end_sec: format_sec(end),
                summary: node_summary.to_string(),
                visual_text: visual.to_string(),
                audio_text: audio.to_string(),
                entities: node_entities.join(" "),
                speakers: speakers.join(" "),
            });
        };

        let root_id = format!("{fingerprint}:root");
        let all_visual = visuals.iter().map(|v| v.text.clone()).collect::<Vec<_>>().join(" ");
        let all_audio = speech.iter().map(|s| s.text.clone()).collect::<Vec<_>>().join(" ");
        let all_speakers: Vec<String> = speech
            .iter()
            .filter_map(|s| s.speaker.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        push_node(
            root_id.clone(),
            "root",
            None,
            0.0,
            max_time,
            summary,
            &all_visual,
            &all_audio,
            &entities_sorted,
            &all_speakers,
            &[],
        );

        for section in &sections {
            let section_id = format!("{fingerprint}:section:{}", section.index);
            let sec_visual = section
                .children
                .iter()
                .map(|c| buckets[*c].visual_text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            let sec_audio = section
                .children
                .iter()
                .map(|c| buckets[*c].audio_text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            let sec_speakers: Vec<String> = section
                .children
                .iter()
                .flat_map(|c| buckets[*c].speakers.iter().cloned())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let sec_entities: Vec<String> = section
                .children
                .iter()
                .flat_map(|c| buckets[*c].entities.iter().cloned())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let sec_summary = chunk_summary(&sec_visual, &sec_audio);
            push_node(
                section_id.clone(),
                "section",
                Some(root_id.clone()),
                section.start,
                section.end,
                &sec_summary,
                &sec_visual,
                &sec_audio,
                &sec_entities,
                &sec_speakers,
                &[],
            );
            for child_idx in &section.children {
                let chunk = &buckets[*child_idx];
                let chunk_id = format!("{fingerprint}:chunk:{}", chunk.index);
                push_node(
                    chunk_id,
                    "chunk",
                    Some(section_id.clone()),
                    chunk.start,
                    chunk.end,
                    &chunk.summary,
                    &chunk.visual_text,
                    &chunk.audio_text,
                    &chunk.entities,
                    &chunk.speakers,
                    &chunk.evidence,
                );
            }
        }

        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(|e| OvError::store(e.to_string()))?;
        let old: Vec<String> = {
            let mut stmt = tx
                .prepare("SELECT node_id FROM video_memory_nodes WHERE source_path=?")
                .map_err(|e| OvError::store(e.to_string()))?;
            let rows = stmt
                .query_map(params![source], |r| r.get::<_, String>(0))
                .map_err(|e| OvError::store(e.to_string()))?;
            rows.filter_map(|r| r.ok()).collect()
        };
        for node_id in &old {
            tx.execute("DELETE FROM video_memory_fts WHERE node_id=?", params![node_id])
                .map_err(|e| OvError::store(e.to_string()))?;
        }
        tx.execute("DELETE FROM video_memory_nodes WHERE source_path=?", params![source])
            .map_err(|e| OvError::store(e.to_string()))?;
        for row in &node_rows {
            tx.execute(
                "INSERT INTO video_memory_nodes
                 (node_id,fingerprint,source_path,run_dir,kind,parent_id,start_sec,end_sec,summary,visual_text,audio_text,
                  entities_json,speakers_json,evidence_json,identity_links_json)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                params![
                    row.node_id,
                    row.fingerprint,
                    row.source_path,
                    row.run_dir,
                    row.kind,
                    row.parent_id,
                    row.start_sec,
                    row.end_sec,
                    row.summary,
                    row.visual_text,
                    row.audio_text,
                    row.entities_json,
                    row.speakers_json,
                    row.evidence_json,
                    row.identity_links_json
                ],
            )
            .map_err(|e| OvError::store(e.to_string()))?;
        }
        for row in &fts_rows {
            tx.execute(
                "INSERT INTO video_memory_fts
                 (node_id,fingerprint,source_path,kind,start_sec,end_sec,summary,visual_text,audio_text,entities,speakers)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                params![
                    row.node_id,
                    row.fingerprint,
                    row.source_path,
                    row.kind,
                    row.start_sec,
                    row.end_sec,
                    row.summary,
                    row.visual_text,
                    row.audio_text,
                    row.entities,
                    row.speakers
                ],
            )
            .map_err(|e| OvError::store(e.to_string()))?;
        }
        tx.commit().map_err(|e| OvError::store(e.to_string()))?;

        Ok(BuildSummary {
            source,
            fingerprint,
            chunks: buckets.len(),
            sections: sections.len(),
            speakers: all_speakers,
            database: self.database.to_string_lossy().to_string(),
        })
    }

    /// Merge transcript evidence into a source's existing hierarchy without
    /// deleting visual observations, segmentation geometry, or agent notes.
    pub fn add_transcript(
        &self,
        source_path: &str,
        run_dir: &Path,
        transcript_segments: &[AudioSegment],
        duration_seconds: f64,
    ) -> OvResult<MergeSummary> {
        let identity = source_identity(source_path)?;
        let source = identity.resolved_path.clone();
        let fingerprint = identity.fingerprint.clone();
        let run = super::fingerprint::normalize_path(&run_dir.to_string_lossy()).to_string_lossy().to_string();

        let speech: Vec<SpeechItem> = transcript_segments
            .iter()
            .filter_map(|seg| {
                let text = seg.text.as_deref().unwrap_or("").trim().to_string();
                if text.is_empty() {
                    return None;
                }
                let start = finite_or_zero(seg.start.unwrap_or(0.0));
                let end = finite_or_zero(seg.end.unwrap_or(start));
                let end = if end >= start { end } else { start };
                let speaker = seg
                    .speaker
                    .as_deref()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                Some(SpeechItem { start, end, text, speaker })
            })
            .collect();
        if speech.is_empty() {
            return Ok(MergeSummary {
                source,
                fingerprint,
                chunks: 0,
                sections: 0,
                speakers: vec![],
                database: self.database.to_string_lossy().to_string(),
                merged: false,
            });
        }

        let existing: Vec<ExistingRow> = {
            let conn = self.connect()?;
            let mut stmt = conn
                .prepare("SELECT node_id,kind,start_sec,end_sec,summary,visual_text,audio_text,entities_json,speakers_json,evidence_json,created_at FROM video_memory_nodes WHERE fingerprint=? AND source_path=?")
                .map_err(|e| OvError::store(e.to_string()))?;
            let rows = stmt
                .query_map(params![fingerprint, source], |row| {
                    Ok(ExistingRow {
                        node_id: row.get(0)?,
                        kind: row.get(1)?,
                        start_sec: row.get(2)?,
                        end_sec: row.get(3)?,
                        summary: row.get(4)?,
                        visual_text: row.get(5)?,
                        audio_text: row.get(6)?,
                        entities_json: row.get(7)?,
                        speakers_json: row.get(8)?,
                        evidence_json: row.get(9)?,
                        created_at: row.get(10)?,
                    })
                })
                .map_err(|e| OvError::store(e.to_string()))?;
            rows.filter_map(|r| r.ok()).collect()
        };

        let mut max_time = duration_seconds.max(0.0);
        for s in &speech {
            max_time = max_time.max(s.end);
        }
        for r in &existing {
            max_time = max_time.max(r.end_sec);
        }
        let bucket_count = std::cmp::max(1, (max_time / CHUNK_SECONDS).floor() as i64 + 1) as usize;

        let mut chunk_by_index: BTreeMap<usize, &ExistingRow> = BTreeMap::new();
        let mut root_row: Option<&ExistingRow> = None;
        let mut section_by_index: BTreeMap<usize, &ExistingRow> = BTreeMap::new();
        for r in &existing {
            match r.kind.as_str() {
                "root" => root_row = Some(r),
                "section" => {
                    section_by_index.insert((r.start_sec / SECTION_SECONDS).floor() as usize, r);
                }
                "chunk" => {
                    chunk_by_index.insert((r.start_sec / CHUNK_SECONDS).floor() as usize, r);
                }
                _ => {}
            }
        }

        let mut chunks: Vec<ChunkUpdate> = Vec::new();
        for index in 0..bucket_count {
            let start = index as f64 * CHUNK_SECONDS;
            let end = if max_time > 0.0 { (start + CHUNK_SECONDS).min(max_time) } else { start + CHUNK_SECONDS };
            let bucket: Vec<&SpeechItem> = speech.iter().filter(|s| s.start < end && s.end >= start).collect();
            let row = chunk_by_index.get(&index).copied();
            if row.is_none() && bucket.is_empty() {
                continue;
            }
            let visual_text = row.map(|r| r.visual_text.clone()).unwrap_or_default();
            let node_id = match row {
                Some(r) => r.node_id.clone(),
                None => format!("{fingerprint}:chunk:{index}"),
            };
            let created_at = row.and_then(|r| r.created_at.clone());
            let mut entities: Vec<String> = row.and_then(|r| serde_json::from_str(&r.entities_json).ok()).unwrap_or_default();
            let mut evidence: Vec<Value> = row.and_then(|r| serde_json::from_str(&r.evidence_json).ok()).unwrap_or_default();
            let (audio_text, speakers) = if !bucket.is_empty() {
                let audio = bucket.iter().map(|s| s.text.clone()).collect::<Vec<_>>().join(" ");
                let speakers: Vec<String> = bucket
                    .iter()
                    .filter_map(|s| s.speaker.clone())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                evidence.retain(|e| e.get("modality").and_then(|m| m.as_str()) != Some("audio"));
                for s in &bucket {
                    evidence.push(speech_evidence_json(s));
                }
                (audio, speakers)
            } else {
                let audio = row.map(|r| r.audio_text.clone()).unwrap_or_default();
                let speakers: Vec<String> = row
                    .and_then(|r| serde_json::from_str(&r.speakers_json).ok())
                    .unwrap_or_default();
                (audio, speakers)
            };
            if entities.is_empty() {
                // Legacy keeps existing entities as-is when present; nothing to add.
            }
            let summary = chunk_summary(&visual_text, &audio_text);
            chunks.push(ChunkUpdate {
                start,
                end,
                node_id,
                visual_text,
                audio_text,
                speakers,
                entities: std::mem::take(&mut entities),
                evidence,
                summary,
                created_at,
            });
        }

        let mut node_rows: Vec<NodeRow> = Vec::new();
        let mut fts_rows: Vec<FtsRow> = Vec::new();
        let mut touched: Vec<String> = Vec::new();
        let mut push_node = |node_id: String,
                             kind: &str,
                             parent: Option<String>,
                             start: f64,
                             end: f64,
                             node_summary: &str,
                             visual: &str,
                             audio: &str,
                             entities: &[String],
                             speakers: &[String],
                             evidence: &[Value]| {
            let identity_links: Vec<Value> = speakers
                .iter()
                .map(|s| serde_json::json!({"speaker": s, "visible_person": null, "status": "unverified"}))
                .collect();
            node_rows.push(NodeRow {
                node_id: node_id.clone(),
                fingerprint: fingerprint.clone(),
                source_path: source.clone(),
                run_dir: run.clone(),
                kind: kind.to_string(),
                parent_id: parent,
                start_sec: start,
                end_sec: end,
                summary: node_summary.to_string(),
                visual_text: visual.to_string(),
                audio_text: audio.to_string(),
                entities_json: serde_json::to_string(entities).unwrap_or_else(|_| "[]".into()),
                speakers_json: serde_json::to_string(speakers).unwrap_or_else(|_| "[]".into()),
                evidence_json: serde_json::to_string(evidence).unwrap_or_else(|_| "[]".into()),
                identity_links_json: serde_json::to_string(&identity_links).unwrap_or_else(|_| "[]".into()),
            });
            fts_rows.push(FtsRow {
                node_id: node_id.clone(),
                fingerprint: fingerprint.clone(),
                source_path: source.clone(),
                kind: kind.to_string(),
                start_sec: format_sec(start),
                end_sec: format_sec(end),
                summary: node_summary.to_string(),
                visual_text: visual.to_string(),
                audio_text: audio.to_string(),
                entities: entities.join(" "),
                speakers: speakers.join(" "),
            });
            touched.push(node_id);
        };

        for chunk in &chunks {
            let section_index = (chunk.start / SECTION_SECONDS).floor() as usize;
            let section_id = format!("{fingerprint}:section:{section_index}");
            push_node(
                chunk.node_id.clone(),
                "chunk",
                Some(section_id),
                chunk.start,
                chunk.end,
                &chunk.summary,
                &chunk.visual_text,
                &chunk.audio_text,
                &chunk.entities,
                &chunk.speakers,
                &chunk.evidence,
            );
        }

        let section_indices: Vec<usize> = chunks
            .iter()
            .map(|c| (c.start / SECTION_SECONDS).floor() as usize)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        for section_index in &section_indices {
            let children: Vec<&ChunkUpdate> = chunks
                .iter()
                .filter(|c| (c.start / SECTION_SECONDS).floor() as usize == *section_index)
                .collect();
            let start = *section_index as f64 * SECTION_SECONDS;
            let end = children.iter().map(|c| c.end).fold(f64::NEG_INFINITY, f64::max);
            let visual = children.iter().map(|c| c.visual_text.clone()).collect::<Vec<_>>().join(" ");
            let audio = children.iter().map(|c| c.audio_text.clone()).collect::<Vec<_>>().join(" ");
            let speakers: Vec<String> = children
                .iter()
                .flat_map(|c| c.speakers.iter().cloned())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let entities: Vec<String> = children
                .iter()
                .flat_map(|c| c.entities.iter().cloned())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let node_id = section_by_index
                .get(section_index)
                .map(|r| r.node_id.clone())
                .unwrap_or_else(|| format!("{fingerprint}:section:{section_index}"));
            let summary = chunk_summary(&visual, &audio);
            push_node(
                node_id,
                "section",
                Some(format!("{fingerprint}:root")),
                start,
                end,
                &summary,
                &visual,
                &audio,
                &entities,
                &speakers,
                &[],
            );
        }

        let all_audio = chunks.iter().map(|c| c.audio_text.clone()).collect::<Vec<_>>().join(" ");
        let all_visual = chunks.iter().map(|c| c.visual_text.clone()).collect::<Vec<_>>().join(" ");
        let all_speakers: Vec<String> = chunks
            .iter()
            .flat_map(|c| c.speakers.iter().cloned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let all_entities: Vec<String> = chunks
            .iter()
            .flat_map(|c| c.entities.iter().cloned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let root_id = format!("{fingerprint}:root");
        let root_summary = match root_row {
            Some(r) if !r.summary.is_empty() => r.summary.clone(),
            _ => chunk_summary(&all_visual, &all_audio),
        };
        push_node(
            root_id,
            "root",
            None,
            0.0,
            max_time,
            &root_summary,
            &all_visual,
            &all_audio,
            &all_entities,
            &all_speakers,
            &[],
        );

        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(|e| OvError::store(e.to_string()))?;
        for node_id in &touched {
            tx.execute("DELETE FROM video_memory_fts WHERE node_id=?", params![node_id])
                .map_err(|e| OvError::store(e.to_string()))?;
        }
        for row in &node_rows {
            tx.execute(
                "INSERT OR REPLACE INTO video_memory_nodes
                 (node_id,fingerprint,source_path,run_dir,kind,parent_id,start_sec,end_sec,summary,visual_text,audio_text,
                  entities_json,speakers_json,evidence_json,identity_links_json)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                params![
                    row.node_id,
                    row.fingerprint,
                    row.source_path,
                    row.run_dir,
                    row.kind,
                    row.parent_id,
                    row.start_sec,
                    row.end_sec,
                    row.summary,
                    row.visual_text,
                    row.audio_text,
                    row.entities_json,
                    row.speakers_json,
                    row.evidence_json,
                    row.identity_links_json
                ],
            )
            .map_err(|e| OvError::store(e.to_string()))?;
        }
        for row in &fts_rows {
            tx.execute(
                "INSERT INTO video_memory_fts
                 (node_id,fingerprint,source_path,kind,start_sec,end_sec,summary,visual_text,audio_text,entities,speakers)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                params![
                    row.node_id,
                    row.fingerprint,
                    row.source_path,
                    row.kind,
                    row.start_sec,
                    row.end_sec,
                    row.summary,
                    row.visual_text,
                    row.audio_text,
                    row.entities,
                    row.speakers
                ],
            )
            .map_err(|e| OvError::store(e.to_string()))?;
        }
        for chunk in &chunks {
            if let Some(created) = &chunk.created_at {
                tx.execute(
                    "UPDATE video_memory_nodes SET created_at=? WHERE node_id=?",
                    params![created, chunk.node_id],
                )
                .map_err(|e| OvError::store(e.to_string()))?;
            }
        }
        tx.commit().map_err(|e| OvError::store(e.to_string()))?;

        Ok(MergeSummary {
            source,
            fingerprint,
            chunks: chunks.iter().filter(|c| !c.audio_text.is_empty()).count(),
            sections: section_indices.len(),
            speakers: all_speakers,
            database: self.database.to_string_lossy().to_string(),
            merged: true,
        })
    }

    /// Search 30-second evidence chunks with SQLite BM25 ranking.
    pub fn search(&self, query: &str, limit: usize, source_path: Option<&str>) -> OvResult<Vec<SearchHit>> {
        let terms = extract_terms(query);
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let match_expr = terms
            .iter()
            .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
            .collect::<Vec<_>>()
            .join(" OR ");
        let limit = limit.clamp(1, 100);
        let conn = self.connect()?;
        let resolved_source = source_path.map(|s| {
            let p = super::fingerprint::normalize_path(s);
            p.to_string_lossy().to_string()
        });
        let base_sql = "SELECT f.node_id,f.source_path,b.start_sec,b.end_sec,f.summary,f.visual_text,
                   f.audio_text,b.entities_json,b.speakers_json,b.evidence_json,b.identity_links_json,
                   b.run_dir,b.kind,bm25(video_memory_fts,0,0,0,0,0,0,4.0,3.0,1.0,1.5,1.5) AS rank
            FROM video_memory_fts f JOIN video_memory_nodes b ON b.node_id=f.node_id
            WHERE video_memory_fts MATCH ? AND f.kind='chunk'";
        let sql = if resolved_source.is_some() {
            format!("{base_sql} AND f.source_path=? ORDER BY rank LIMIT ?")
        } else {
            format!("{base_sql} ORDER BY rank LIMIT ?")
        };
        let mut stmt = conn.prepare(&sql).map_err(|e| OvError::store(format!("Memory search failed: {e}")))?;
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<SearchHit> {
            let entities_json: String = r.get(7)?;
            let speakers_json: String = r.get(8)?;
            let evidence_json: String = r.get(9)?;
            let identity_json: String = r.get(10)?;
            Ok(SearchHit {
                source_path: r.get(1)?,
                start_seconds: r.get(2)?,
                end_seconds: r.get(3)?,
                summary: r.get(4)?,
                visual_evidence: r.get(5)?,
                speech_evidence: r.get(6)?,
                entities: serde_json::from_str(&entities_json).unwrap_or_default(),
                speakers: serde_json::from_str(&speakers_json).unwrap_or_default(),
                speaker_to_visible_person: "unverified".into(),
                evidence: serde_json::from_str(&evidence_json).unwrap_or_default(),
                identity_links: serde_json::from_str(&identity_json).unwrap_or_default(),
                run_dir: r.get(11)?,
                kind: r.get(12)?,
            })
        };
        let hits: Vec<SearchHit> = if let Some(src) = resolved_source {
            let rows = stmt
                .query_map(params![match_expr, src, limit as i64], map_row)
                .map_err(|e| OvError::store(format!("Memory search failed: {e}")))?;
            rows.filter_map(|r| r.ok()).collect()
        } else {
            let rows = stmt
                .query_map(params![match_expr, limit as i64], map_row)
                .map_err(|e| OvError::store(format!("Memory search failed: {e}")))?;
            rows.filter_map(|r| r.ok()).collect()
        };
        Ok(hits)
    }

    /// Write an agent observation back into memory.
    pub fn note(
        &self,
        source_path: &str,
        start_seconds: f64,
        text: &str,
        frame_path: Option<&str>,
    ) -> OvResult<Value> {
        let identity = source_identity(source_path)?;
        let conn = self.connect()?;
        let trimmed = text.trim();
        conn.execute(
            "INSERT INTO video_agent_notes (fingerprint, source_path, start_sec, text, frame_path) VALUES (?,?,?,?,?)",
            params![identity.fingerprint, identity.resolved_path, start_seconds, trimmed, frame_path],
        )
        .map_err(|e| OvError::store(e.to_string()))?;
        let indexed: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM video_agent_notes WHERE fingerprint=?",
                params![identity.fingerprint],
                |r| r.get(0),
            )
            .map_err(|e| OvError::store(e.to_string()))?;
        Ok(serde_json::json!({
            "source": identity.resolved_path,
            "at_seconds": start_seconds,
            "notes": indexed,
            "note": trimmed,
        }))
    }

    pub fn list_notes(&self, source_path: Option<&str>) -> OvResult<Vec<MemoryNote>> {
        let conn = self.connect()?;
        let mut out = Vec::new();
        if let Some(src) = source_path {
            let resolved = super::fingerprint::normalize_path(src).to_string_lossy().to_string();
            let mut stmt = conn
                .prepare("SELECT source_path,start_sec,text,frame_path,created_at FROM video_agent_notes WHERE source_path=? ORDER BY start_sec")
                .map_err(|e| OvError::store(e.to_string()))?;
            let rows = stmt
                .query_map(params![resolved], |r| {
                    Ok(MemoryNote {
                        source_path: r.get(0)?,
                        start_seconds: r.get(1)?,
                        text: r.get(2)?,
                        frame_path: r.get(3)?,
                        created_at: r.get(4)?,
                    })
                })
                .map_err(|e| OvError::store(e.to_string()))?;
            for r in rows {
                out.push(r.map_err(|e| OvError::store(e.to_string()))?);
            }
        } else {
            let mut stmt = conn
                .prepare("SELECT source_path,start_sec,text,frame_path,created_at FROM video_agent_notes ORDER BY created_at DESC")
                .map_err(|e| OvError::store(e.to_string()))?;
            let rows = stmt
                .query_map([], |r| {
                    Ok(MemoryNote {
                        source_path: r.get(0)?,
                        start_seconds: r.get(1)?,
                        text: r.get(2)?,
                        frame_path: r.get(3)?,
                        created_at: r.get(4)?,
                    })
                })
                .map_err(|e| OvError::store(e.to_string()))?;
            for r in rows {
                out.push(r.map_err(|e| OvError::store(e.to_string()))?);
            }
        }
        Ok(out)
    }

    pub fn status(&self) -> OvResult<MemoryStatus> {
        let conn = self.connect()?;
        let mut counts: BTreeMap<String, i64> = BTreeMap::new();
        {
            let mut stmt = conn
                .prepare("SELECT kind, COUNT(*) FROM video_memory_nodes GROUP BY kind")
                .map_err(|e| OvError::store(e.to_string()))?;
            let rows = stmt
                .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))
                .map_err(|e| OvError::store(e.to_string()))?;
            for r in rows {
                let (k, n) = r.map_err(|e| OvError::store(e.to_string()))?;
                counts.insert(k, n);
            }
        }
        let sources: i64 = conn
            .query_row("SELECT COUNT(DISTINCT fingerprint) FROM video_memory_nodes", [], |r| r.get(0))
            .map_err(|e| OvError::store(e.to_string()))?;
        Ok(MemoryStatus {
            sources,
            root_nodes: *counts.get("root").unwrap_or(&0),
            sections: *counts.get("section").unwrap_or(&0),
            chunks: *counts.get("chunk").unwrap_or(&0),
            database: self.database.to_string_lossy().to_string(),
        })
    }

    pub fn list_sources(&self) -> OvResult<Vec<MemorySource>> {
        let conn = self.connect()?;
        let mut stmt = conn
            .prepare(
                "SELECT root.source_path, root.run_dir, root.start_sec, root.end_sec,
                        root.summary, root.created_at,
                        SUM(CASE WHEN child.kind='section' THEN 1 ELSE 0 END) AS sections,
                        SUM(CASE WHEN child.kind='chunk' THEN 1 ELSE 0 END) AS chunks
                 FROM video_memory_nodes AS root
                 LEFT JOIN video_memory_nodes AS child
                   ON child.fingerprint=root.fingerprint
                 WHERE root.kind='root'
                 GROUP BY root.node_id
                 ORDER BY root.created_at DESC, root.source_path COLLATE NOCASE",
            )
            .map_err(|e| OvError::store(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(MemorySource {
                    source_path: r.get(0)?,
                    run_dir: r.get(1)?,
                    start_seconds: r.get(2)?,
                    end_seconds: r.get(3)?,
                    summary: r.get(4)?,
                    indexed_at: r.get(5)?,
                    sections: r.get(6)?,
                    chunks: r.get(7)?,
                })
            })
            .map_err(|e| OvError::store(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| OvError::store(e.to_string()))?);
        }
        Ok(out)
    }

    pub fn outline(&self, source_path: &str) -> OvResult<Vec<MemoryNode>> {
        let resolved = super::fingerprint::normalize_path(source_path).to_string_lossy().to_string();
        let conn = self.connect()?;
        let mut stmt = conn
            .prepare(
                "SELECT node_id,kind,parent_id,start_sec,end_sec,summary,visual_text,audio_text
                 FROM video_memory_nodes WHERE source_path=? ORDER BY start_sec,kind",
            )
            .map_err(|e| OvError::store(e.to_string()))?;
        let rows = stmt
            .query_map(params![resolved], |r| {
                Ok(MemoryNode {
                    node_id: r.get(0)?,
                    kind: r.get(1)?,
                    parent_id: r.get(2)?,
                    start_sec: r.get(3)?,
                    end_sec: r.get(4)?,
                    summary: r.get(5)?,
                    visual_text: r.get(6)?,
                    audio_text: r.get(7)?,
                })
            })
            .map_err(|e| OvError::store(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| OvError::store(e.to_string()))?);
        }
        Ok(out)
    }
}

struct ExistingRow {
    node_id: String,
    kind: String,
    start_sec: f64,
    end_sec: f64,
    summary: String,
    visual_text: String,
    audio_text: String,
    entities_json: String,
    speakers_json: String,
    evidence_json: String,
    created_at: Option<String>,
}

struct ChunkUpdate {
    start: f64,
    end: f64,
    node_id: String,
    visual_text: String,
    audio_text: String,
    speakers: Vec<String>,
    entities: Vec<String>,
    evidence: Vec<Value>,
    summary: String,
    created_at: Option<String>,
}

fn speech_evidence_json(s: &SpeechItem) -> Value {
    serde_json::json!({
        "modality": "audio",
        "start": s.start,
        "end": s.end,
        "text": s.text,
        "speaker": s.speaker,
        "speaker_to_visible_person": "unverified",
    })
}

fn in_bucket(t: f64, start: f64, end: f64, last: bool) -> bool {
    (t >= start && t < end) || (last && t == end)
}

fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

fn format_sec(v: f64) -> String {
    // Legacy stores Python `str(float)`: "0.0", "30.0".
    format!("{:?}", v)
}

/// Legacy `_chunk_summary`.
pub fn chunk_summary(visual: &str, audio: &str) -> String {
    let mut parts = Vec::new();
    if !visual.is_empty() {
        parts.push(format!("Visual: {}", truncate_chars(visual, 500)));
    }
    if !audio.is_empty() {
        parts.push(format!("Speech: {}", truncate_chars(audio, 500)));
    }
    if parts.is_empty() {
        "No textual evidence in this interval.".to_string()
    } else {
        parts.join(" | ")
    }
}

fn truncate_chars(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

/// Equivalent of legacy `re.findall(r"[\w]+", query, flags=re.UNICODE)`.
pub fn extract_terms(query: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut current = String::new();
    for ch in query.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            current.push(ch);
        } else if !current.is_empty() {
            terms.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        terms.push(current);
    }
    terms
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::TimelineEntry;

    fn entry(time: f64, obs: &str, modality: &str) -> TimelineEntry {
        TimelineEntry {
            time_seconds: time,
            timestamp: format!("00:{:02}", time as u64),
            observation: obs.to_string(),
            frame_path: None,
            speaker: None,
            modality: modality.to_string(),
            boxes: vec![],
            seq: None,
            evidence_kind: None,
            provisional: None,
        }
    }

    fn seg(start: f64, end: f64, text: &str, speaker: Option<&str>) -> AudioSegment {
        AudioSegment {
            start: Some(start),
            end: Some(end),
            text: Some(text.to_string()),
            speaker: speaker.map(|s| s.to_string()),
        }
    }

    #[test]
    fn builds_searches_and_merges_transcripts_without_losing_visuals() {
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("lecture.mp4");
        std::fs::write(&video, b"fake video bytes").unwrap();
        let db = dir.path().join("runs.db");
        let store = VideoMemoryStore::open(&db).unwrap();

        let timeline = vec![
            entry(5.0, "A slide titled Photosynthesis with a green diagram.", "visual"),
            entry(65.0, "A UI error dialog appears with the text connection refused.", "visual"),
        ];
        let audio = vec![seg(4.0, 8.0, "Today we discuss photosynthesis in plants.", Some("Speaker 1"))];
        let built = store
            .build(
                video.to_str().unwrap(),
                dir.path(),
                "A lecture about photosynthesis.",
                &timeline,
                &["photosynthesis".to_string(), "diagram".to_string()],
                &audio,
                None,
                90.0,
            )
            .unwrap();
        assert_eq!(built.chunks, 2);
        assert_eq!(built.sections, 1);
        assert_eq!(built.speakers, vec!["Speaker 1"]);

        let hits = store.search("error dialog", 8, None).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].start_seconds, 60.0);
        assert_eq!(hits[0].speaker_to_visible_person, "unverified");
        assert!(hits[0].visual_evidence.contains("connection refused"));

        // Transcript merge adds audio evidence and keeps existing visuals.
        let merged = store
            .add_transcript(
                video.to_str().unwrap(),
                dir.path(),
                &[seg(62.0, 68.0, "The server returned an error.", Some("Speaker 2"))],
                90.0,
            )
            .unwrap();
        assert!(merged.merged);
        assert!(merged.chunks >= 1);
        let hits = store.search("server error", 8, None).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].visual_evidence.contains("UI error dialog"));
        assert!(hits[0].speech_evidence.contains("server returned an error"));
        assert_eq!(hits[0].identity_links.len(), 1);
        assert_eq!(hits[0].identity_links[0]["status"], "unverified");

        // Source filter works with an unresolved path spelling too.
        let hits = store.search("photosynthesis", 8, Some(video.to_str().unwrap())).unwrap();
        assert!(!hits.is_empty());
        let none = store.search("nonexistentterm", 8, None).unwrap();
        assert!(none.is_empty());
    }

    #[test]
    fn notes_fold_into_chunks_and_list_sources_and_outline_work() {
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("clip.mp4");
        std::fs::write(&video, b"fake clip").unwrap();
        let store = VideoMemoryStore::open(&dir.path().join("runs.db")).unwrap();
        let timeline = vec![entry(2.0, "A terminal showing a stack trace.", "visual")];
        store
            .build(video.to_str().unwrap(), dir.path(), "Terminal recording", &timeline, &[], &[], None, 20.0)
            .unwrap();

        let noted = store
            .note(video.to_str().unwrap(), 5.0, "red dial on the left panel", Some("frame_0001.jpg"))
            .unwrap();
        assert_eq!(noted["notes"], 1);
        // Rebuild picks up the note.
        store
            .build(video.to_str().unwrap(), dir.path(), "Terminal recording", &timeline, &[], &[], None, 20.0)
            .unwrap();
        let hits = store.search("red dial", 8, None).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].visual_evidence.contains("[AGENT] red dial on the left panel"));
        assert!(hits[0].evidence.iter().any(|e| e["modality"] == "agent"));

        let notes = store.list_notes(Some(video.to_str().unwrap())).unwrap();
        assert_eq!(notes.len(), 1);
        let status = store.status().unwrap();
        assert_eq!(status.sources, 1);
        assert_eq!(status.root_nodes, 1);
        assert!(status.chunks >= 1);
        let sources = store.list_sources().unwrap();
        assert_eq!(sources.len(), 1);
        assert_eq!(sources[0].summary, "Terminal recording");
        let outline = store.outline(video.to_str().unwrap()).unwrap();
        assert!(outline.iter().any(|n| n.kind == "root"));
        assert!(outline.iter().any(|n| n.kind == "chunk"));
    }

    #[test]
    fn extract_terms_matches_legacy_word_splitting() {
        assert_eq!(extract_terms("When did the UI error first appear?"),
            vec!["When", "did", "the", "UI", "error", "first", "appear"]);
        assert!(extract_terms("!!! ...").is_empty());
    }

    #[test]
    fn chunk_summary_matches_legacy_format() {
        assert_eq!(chunk_summary("", ""), "No textual evidence in this interval.");
        assert_eq!(chunk_summary("a cat", ""), "Visual: a cat");
        assert_eq!(chunk_summary("a cat", "meow"), "Visual: a cat | Speech: meow");
    }
}
