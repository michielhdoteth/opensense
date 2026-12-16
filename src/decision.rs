//! Typed decision prompts for `ask --tier decision` / `--decision`.
//!
//! The native runtime reuses the configured chat/VLM backend: it appends a
//! strict JSON instruction to the question and normalizes the model's reply
//! into the legacy one-line answer format. No provider-specific decision API
//! is required, and the legacy `noul`/`choice`/`score` vocabulary is kept.

use crate::core::error::{OvError, OvResult};
use crate::core::types::Confidence;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionKind {
    Noul,
    Choice,
    Score,
}

impl DecisionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DecisionKind::Noul => "noul",
            DecisionKind::Choice => "choice",
            DecisionKind::Score => "score",
        }
    }
}

/// Resolve `--decision`/`--choices`/`--levels` into a kind (None = plain VLM).
pub fn normalize_kind(
    decision: Option<&str>,
    choices: Option<&str>,
    levels: Option<&str>,
) -> OvResult<Option<DecisionKind>> {
    let raw = decision.unwrap_or("").trim().to_ascii_lowercase();
    if raw.is_empty() {
        if choices.map(|v| !v.trim().is_empty()).unwrap_or(false) {
            return Ok(Some(DecisionKind::Choice));
        }
        if levels.map(|v| !v.trim().is_empty()).unwrap_or(false) {
            return Ok(Some(DecisionKind::Score));
        }
        return Ok(None);
    }
    let kind = match raw.as_str() {
        "noul" | "bool" | "boolean" | "yesno" | "yes-no" | "predicate" => DecisionKind::Noul,
        "choice" | "label" | "labels" | "pick" | "class" | "classify" => DecisionKind::Choice,
        "score" | "rating" | "level" | "levels" | "grade" => DecisionKind::Score,
        other => {
            return Err(OvError::new(
                "DECISION_BAD_KIND",
                format!("Unknown --decision '{other}'. Use noul, choice, or score."),
            ))
        }
    };
    Ok(Some(kind))
}

pub fn split_csv(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Instruction appended to the question so any chat backend can answer it.
pub fn build_instruction(
    kind: DecisionKind,
    choices: Option<&str>,
    levels: Option<&str>,
    min_confidence: f64,
) -> OvResult<String> {
    let header = "Answer as a typed decision. Reply with ONE JSON object and no prose.";
    let body = match kind {
        DecisionKind::Noul => {
            "type is \"noul\": {\"type\":\"noul\",\"value\":<probability the answer is yes, 0..1>}".to_string()
        }
        DecisionKind::Choice => {
            let criteria = split_csv(choices.unwrap_or(""));
            if criteria.len() < 2 {
                return Err(OvError::new(
                    "DECISION_NEEDS_CHOICES",
                    "A choice decision needs candidate answers: --choices a,b,c.",
                ));
            }
            format!(
                "type is \"choice\": {{\"type\":\"choice\",\"value\":\"<one of: {}>\",\"probabilities\":{{\"<label>\":<0..1>,...}}}}",
                criteria.join(", ")
            )
        }
        DecisionKind::Score => {
            let criteria = split_csv(levels.unwrap_or(""));
            if criteria.len() < 2 {
                return Err(OvError::new(
                    "DECISION_NEEDS_LEVELS",
                    "A score decision needs ordered levels: --levels low,medium,high.",
                ));
            }
            format!(
                "type is \"score\": {{\"type\":\"score\",\"value\":<index 0..{}>,\"probabilities\":{{\"<level>\":<0..1>,...}}}} where levels are {}",
                criteria.len() - 1,
                criteria.join(", ")
            )
        }
    };
    Ok(format!(
        "{header} {body} Report confidence >= {min_confidence:.2} only when the evidence supports it."
    ))
}

fn extract_json(raw: &str) -> Option<serde_json::Value> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    if end <= start {
        return None;
    }
    serde_json::from_str(&raw[start..=end]).ok()
}

fn confidence_for(agreement: f64, min_confidence: f64) -> Confidence {
    if agreement >= min_confidence.max(0.85) {
        Confidence::High
    } else if agreement >= min_confidence.max(0.6) {
        Confidence::Medium
    } else {
        Confidence::Low
    }
}

/// Normalize a model reply into the legacy answer text plus confidence.
pub fn format_answer(
    kind: DecisionKind,
    raw: &str,
    min_confidence: f64,
) -> (String, Confidence) {
    let Some(value) = extract_json(raw) else {
        return (raw.trim().to_string(), Confidence::Low);
    };
    match kind {
        DecisionKind::Noul => {
            if let Some(p) = value.get("value").and_then(serde_json::Value::as_f64) {
                let verdict = if p >= 0.5 { "Yes" } else { "No" };
                return (
                    format!("{verdict} (p={p:.2})"),
                    confidence_for(p.max(1.0 - p), min_confidence),
                );
            }
        }
        DecisionKind::Choice | DecisionKind::Score => {
            let label = value
                .get("value")
                .map(|v| match v {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .unwrap_or_else(|| "unknown".to_string());
            let p = value
                .get("probabilities")
                .and_then(|p| p.get(&label))
                .and_then(serde_json::Value::as_f64)
                .or_else(|| {
                    value.get("probabilities").and_then(|p| {
                        p.as_object()
                            .and_then(|m| m.values().filter_map(|v| v.as_f64()).reduce(f64::max))
                    })
                })
                .unwrap_or(0.0);
            return (
                format!("{label} (p={p:.2})"),
                confidence_for(p, min_confidence),
            );
        }
    }
    (raw.trim().to_string(), Confidence::Low)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_aliases_and_infers_from_criteria() {
        assert_eq!(normalize_kind(None, None, None).unwrap(), None);
        assert_eq!(normalize_kind(Some("bool"), None, None).unwrap(), Some(DecisionKind::Noul));
        assert_eq!(normalize_kind(Some("pick"), None, None).unwrap(), Some(DecisionKind::Choice));
        assert_eq!(normalize_kind(None, Some("a,b"), None).unwrap(), Some(DecisionKind::Choice));
        assert_eq!(normalize_kind(None, None, Some("low,high")).unwrap(), Some(DecisionKind::Score));
        let err = normalize_kind(Some("vibes"), None, None).unwrap_err();
        assert_eq!(err.code, "DECISION_BAD_KIND");
    }

    #[test]
    fn builds_instructions_and_validates_criteria() {
        let noul = build_instruction(DecisionKind::Noul, None, None, 0.6).unwrap();
        assert!(noul.contains("\"type\":\"noul\""));
        assert!(noul.contains("0.60"));
        let choice = build_instruction(DecisionKind::Choice, Some("cat, dog"), None, 0.6).unwrap();
        assert!(choice.contains("cat, dog"));
        assert_eq!(
            build_instruction(DecisionKind::Choice, Some("only"), None, 0.6)
                .unwrap_err()
                .code,
            "DECISION_NEEDS_CHOICES"
        );
        assert_eq!(
            build_instruction(DecisionKind::Score, None, None, 0.6)
                .unwrap_err()
                .code,
            "DECISION_NEEDS_LEVELS"
        );
    }

    #[test]
    fn formats_model_replies() {
        let (text, conf) =
            format_answer(DecisionKind::Noul, "```json\n{\"type\":\"noul\",\"value\":0.91}\n```", 0.6);
        assert_eq!(text, "Yes (p=0.91)");
        assert_eq!(conf, Confidence::High);
        let (text, conf) = format_answer(
            DecisionKind::Choice,
            "{\"type\":\"choice\",\"value\":\"dog\",\"probabilities\":{\"cat\":0.2,\"dog\":0.8}}",
            0.6,
        );
        assert_eq!(text, "dog (p=0.80)");
        assert_eq!(conf, Confidence::Medium);
        let (text, conf) = format_answer(DecisionKind::Noul, "not json", 0.6);
        assert_eq!(text, "not json");
        assert_eq!(conf, Confidence::Low);
    }

    #[test]
    fn splits_csv_cleanly() {
        assert_eq!(split_csv(" a, b ,,c "), vec!["a", "b", "c"]);
        assert!(split_csv("").is_empty());
    }
}
