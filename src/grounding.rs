//! Open-vocabulary grounding client.
//!
//! Talks to a LocateAnything-compatible worker API (`POST /v1/grounding`)
//! with a base64 JPEG and a text query, and returns normalized bounding
//! boxes. Like the legacy Python provider this is a service adapter, not a
//! local model runtime, so it needs no ONNX or GPU dependency.

use std::net::IpAddr;
use std::time::Duration;

use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::core::error::{OvError, OvResult};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GroundingBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub label: String,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct GroundingOptions {
    pub base_url: String,
    pub model: String,
    pub timeout_ms: u64,
}

impl Default for GroundingOptions {
    fn default() -> Self {
        GroundingOptions {
            base_url: "http://localhost:8000".to_string(),
            model: "locate-anything-3b".to_string(),
            timeout_ms: 30_000,
        }
    }
}

/// Reject non-HTTP(S) URLs and public IP literals (SSRF guard), matching the
/// legacy provider while still allowing loopback and private-address workers.
pub fn validate_base_url(url: &str) -> OvResult<()> {
    let parsed = reqwest::Url::parse(url.trim())
        .map_err(|e| OvError::config(format!("Invalid grounding base URL '{url}': {e}")))?;
    match parsed.scheme() {
        "http" | "https" => {}
        other => {
            return Err(OvError::config(format!(
                "Unsupported grounding URL scheme '{other}'; use http or https"
            )))
        }
    }
    let host = parsed.host_str().unwrap_or("");
    if host.is_empty() {
        return Err(OvError::config(format!(
            "Grounding base URL '{url}' has no host"
        )));
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        let allowed = match ip {
            IpAddr::V4(v4) => v4.is_loopback() || v4.is_private() || v4.is_link_local(),
            IpAddr::V6(v6) => v6.is_loopback() || v6.is_unique_local(),
        };
        if !allowed {
            return Err(OvError::config(format!(
                "Public IP addresses are not allowed for grounding: {host}"
            )));
        }
    }
    Ok(())
}

pub fn build_payload(image_b64: &str, query: &str, model: &str) -> Value {
    json!({"model": model, "image": image_b64, "query": query})
}

/// Parse either `{boxes: [...]}` or `{predictions: [...]}` responses.
pub fn parse_boxes(data: &Value) -> Vec<GroundingBox> {
    let raw = data
        .get("boxes")
        .or_else(|| data.get("predictions"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    raw.iter()
        .map(|item| {
            let (x1, y1, x2, y2) = match item.get("bbox").and_then(Value::as_array) {
                Some(bbox) if bbox.len() == 4 => (
                    bbox[0].as_f64().unwrap_or(0.0) as f32,
                    bbox[1].as_f64().unwrap_or(0.0) as f32,
                    bbox[2].as_f64().unwrap_or(0.0) as f32,
                    bbox[3].as_f64().unwrap_or(0.0) as f32,
                ),
                _ => (
                    item.get("x1").and_then(Value::as_f64).unwrap_or(0.0) as f32,
                    item.get("y1").and_then(Value::as_f64).unwrap_or(0.0) as f32,
                    item.get("x2").and_then(Value::as_f64).unwrap_or(0.0) as f32,
                    item.get("y2").and_then(Value::as_f64).unwrap_or(0.0) as f32,
                ),
            };
            GroundingBox {
                x1,
                y1,
                x2,
                y2,
                label: item
                    .get("label")
                    .or_else(|| item.get("class"))
                    .and_then(Value::as_str)
                    .unwrap_or("object")
                    .to_string(),
                score: item
                    .get("score")
                    .or_else(|| item.get("confidence"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32,
            }
        })
        .collect()
}

/// Encode tightly packed RGB24 as baseline JPEG (quality 90).
pub fn encode_jpeg(rgb: &[u8], width: u32, height: u32) -> OvResult<Vec<u8>> {
    let image = image::RgbImage::from_raw(width, height, rgb.to_vec()).ok_or_else(|| {
        OvError::config(format!(
            "RGB buffer is {} bytes but {width}x{height} requires {}",
            rgb.len(),
            width as usize * height as usize * 3
        ))
    })?;
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90)
        .encode_image(&image)
        .map_err(|e| OvError::media_error(format!("Could not encode JPEG: {e}")))?;
    Ok(out)
}

/// Ground one JPEG frame against the worker API.
pub async fn locate_jpeg(
    jpeg: &[u8],
    query: &str,
    opts: &GroundingOptions,
) -> OvResult<Vec<GroundingBox>> {
    validate_base_url(&opts.base_url)?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(opts.timeout_ms.max(1_000)))
        .build()
        .map_err(|e| OvError::backend_error(format!("Could not build grounding client: {e}")))?;
    let image_b64 = base64::engine::general_purpose::STANDARD.encode(jpeg);
    let url = format!(
        "{}/v1/grounding",
        opts.base_url.trim_end_matches('/')
    );
    let response = client
        .post(&url)
        .json(&build_payload(&image_b64, query, &opts.model))
        .send()
        .await
        .map_err(|e| {
            OvError::backend_unavailable(format!(
                "Grounding endpoint {url} is not reachable: {e}"
            ))
        })?;
    if !response.status().is_success() {
        return Err(OvError::backend_error(format!(
            "Grounding endpoint {url} returned HTTP {}",
            response.status()
        )));
    }
    let data: Value = response
        .json()
        .await
        .map_err(|e| OvError::backend_error(format!("Invalid grounding JSON: {e}")))?;
    Ok(parse_boxes(&data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_schemes_and_blocks_public_ips() {
        assert!(validate_base_url("http://localhost:8000").is_ok());
        assert!(validate_base_url("http://127.0.0.1:8000").is_ok());
        assert!(validate_base_url("http://192.168.1.10:8000").is_ok());
        assert!(validate_base_url("https://worker.example.com").is_ok());
        assert!(validate_base_url("file:///etc/passwd").is_err());
        assert!(validate_base_url("http://8.8.8.8").is_err());
        assert!(validate_base_url("not a url").is_err());
    }

    #[test]
    fn parses_bbox_and_flat_box_shapes() {
        let data = json!({
            "boxes": [
                {"bbox": [0.1, 0.2, 0.3, 0.4], "label": "cup", "score": 0.9},
                {"x1": 0.5, "y1": 0.6, "x2": 0.7, "y2": 0.8, "class": "person", "confidence": 0.8}
            ]
        });
        let boxes = parse_boxes(&data);
        assert_eq!(boxes.len(), 2);
        assert_eq!(boxes[0].label, "cup");
        assert!((boxes[0].x1 - 0.1).abs() < 1e-6);
        assert_eq!(boxes[1].label, "person");
        assert!((boxes[1].y2 - 0.8).abs() < 1e-6);
        assert!(parse_boxes(&json!({})).is_empty());
        assert_eq!(parse_boxes(&json!({"predictions": [{"bbox": [0,0,1,1]}]}))[0].label, "object");
    }

    #[test]
    fn builds_the_worker_payload() {
        let payload = build_payload("abc", "a red car", "m1");
        assert_eq!(payload["model"], "m1");
        assert_eq!(payload["image"], "abc");
        assert_eq!(payload["query"], "a red car");
    }

    #[test]
    fn encodes_valid_jpeg() {
        let rgb = vec![128u8; 4 * 3 * 3];
        let jpeg = encode_jpeg(&rgb, 4, 3).unwrap();
        assert_eq!(&jpeg[..2], &[0xff, 0xd8]);
        assert!(encode_jpeg(&[0u8; 2], 4, 3).is_err());
    }

    async fn serve_once(body: String) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 65536];
            let _ = socket.read(&mut buf).await;
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            socket.write_all(header.as_bytes()).await.unwrap();
            socket.write_all(body.as_bytes()).await.unwrap();
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn locates_boxes_against_a_worker() {
        let base_url = serve_once(
            json!({"boxes": [{"bbox": [0.1, 0.1, 0.5, 0.5], "label": "dog", "score": 0.7}]})
                .to_string(),
        )
        .await;
        let opts = GroundingOptions { base_url, ..GroundingOptions::default() };
        let boxes = locate_jpeg(&[0xff, 0xd8, 0xff, 0xd9], "dog", &opts)
            .await
            .unwrap();
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].label, "dog");
    }
}
