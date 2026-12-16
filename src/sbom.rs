//! Deterministic SBOM and third-party license report generation.
//!
//! The generator reads `cargo metadata` (resolved dependency graph and
//! declared license expressions) plus `Cargo.lock` checksums, and emits a
//! CycloneDX 1.5 JSON document and a Markdown license inventory. Output has no
//! timestamps or host-specific data so committed files can be checked for
//! drift in CI.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::core::error::{OvError, OvResult};

pub const SCHEMA_VERSION: &str = "2.0";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Component {
    pub name: String,
    pub version: String,
    pub license: String,
    pub repository: Option<String>,
    pub checksum: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedSbom {
    pub cyclonedx_json: String,
    pub licenses_markdown: String,
    pub components: usize,
}

#[derive(Serialize)]
struct CycloneDx<'a> {
    #[serde(rename = "bomFormat")]
    bom_format: &'a str,
    #[serde(rename = "specVersion")]
    spec_version: &'a str,
    #[serde(rename = "serialNumber")]
    serial_number: String,
    version: u32,
    metadata: Metadata,
    components: Vec<CdxComponent>,
}

#[derive(Serialize)]
struct Metadata {
    tools: Tools,
    component: RootComponent,
}

#[derive(Serialize)]
struct Tools {
    components: Vec<ToolComponent>,
}

#[derive(Serialize)]
struct ToolComponent {
    #[serde(rename = "type")]
    kind: &'static str,
    name: &'static str,
    version: &'static str,
}

#[derive(Serialize)]
struct RootComponent {
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(rename = "bom-ref")]
    bom_ref: String,
    name: String,
    version: String,
    licenses: Vec<CdxLicense>,
    purl: String,
}

#[derive(Serialize)]
struct CdxComponent {
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(rename = "bom-ref")]
    bom_ref: String,
    name: String,
    version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    licenses: Option<Vec<CdxLicense>>,
    purl: String,
    #[serde(rename = "externalReferences", skip_serializing_if = "Vec::is_empty")]
    external_references: Vec<ExternalReference>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    hashes: Vec<Hash>,
}

#[derive(Serialize)]
struct CdxLicense {
    #[serde(skip_serializing_if = "Option::is_none")]
    expression: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    license: Option<LicenseId>,
}

#[derive(Serialize)]
struct LicenseId {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
}

#[derive(Serialize)]
struct ExternalReference {
    #[serde(rename = "type")]
    kind: &'static str,
    url: String,
}

#[derive(Serialize)]
struct Hash {
    alg: &'static str,
    content: String,
}

fn purl(name: &str, version: &str) -> String {
    format!("pkg:cargo/{name}@{version}")
}

/// Parse `name`, `version` and `checksum` triples from a Cargo.lock file.
pub fn parse_lock_checksums(lock_text: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let mut name: Option<String> = None;
    let mut version: Option<String> = None;
    let mut checksum: Option<String> = None;

    fn flush(
        map: &mut BTreeMap<String, String>,
        name: &mut Option<String>,
        version: &mut Option<String>,
        checksum: &mut Option<String>,
    ) {
        if let (Some(n), Some(v), Some(c)) = (name.take(), version.take(), checksum.take()) {
            map.insert(format!("{n}@{v}"), c);
        } else {
            *name = None;
            *version = None;
            *checksum = None;
        }
    }

    for raw in lock_text.lines() {
        let line = raw.trim();
        if line == "[[package]]" {
            flush(&mut map, &mut name, &mut version, &mut checksum);
            continue;
        }
        if line.starts_with('[') {
            flush(&mut map, &mut name, &mut version, &mut checksum);
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim().trim_matches('"').to_string();
        match key {
            "name" => name = Some(value),
            "version" => version = Some(value),
            "checksum" => checksum = Some(value),
            _ => {}
        }
    }
    flush(&mut map, &mut name, &mut version, &mut checksum);
    map
}

fn license_entries(license: &str) -> Vec<CdxLicense> {
    let trimmed = license.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.contains(" OR ") || trimmed.contains(" AND ") || trimmed.contains('/') || trimmed.contains("WITH ") {
        vec![CdxLicense {
            expression: Some(trimmed.to_string()),
            license: None,
        }]
    } else if trimmed.contains(' ') || trimmed.starts_with("see ") || trimmed.eq_ignore_ascii_case("unknown") {
        vec![CdxLicense {
            expression: None,
            license: Some(LicenseId {
                id: None,
                name: Some(trimmed.to_string()),
            }),
        }]
    } else {
        vec![CdxLicense {
            expression: None,
            license: Some(LicenseId {
                id: Some(trimmed.to_string()),
                name: None,
            }),
        }]
    }
}

fn deterministic_uuid(seed: &str) -> String {
    let digest = Sha256::digest(seed.as_bytes());
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex: Vec<String> = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        hex[0..4].join(""),
        hex[4..6].join(""),
        hex[6..8].join(""),
        hex[8..10].join(""),
        hex[10..16].join("")
    )
}

fn markdown_escape(value: &str) -> String {
    value.replace('|', "\\|").replace(['\r', '\n'], " ")
}

/// Build the CycloneDX document and Markdown license inventory from parsed
/// `cargo metadata` JSON and a map of `name@version` -> SHA-256 checksum.
pub fn generate_from_metadata(
    metadata: &Value,
    lock_checksums: &BTreeMap<String, String>,
) -> OvResult<GeneratedSbom> {
    let packages = metadata
        .get("packages")
        .and_then(Value::as_array)
        .ok_or_else(|| OvError::config("cargo metadata JSON is missing a packages array"))?;

    let mut root_name = "openvision".to_string();
    let mut root_version = crate::VERSION.to_string();
    let mut root_license = "MIT".to_string();
    let mut components: Vec<Component> = Vec::new();

    for pkg in packages {
        let name = pkg.get("name").and_then(Value::as_str).unwrap_or("").trim();
        let version = pkg.get("version").and_then(Value::as_str).unwrap_or("").trim();
        if name.is_empty() || version.is_empty() {
            continue;
        }
        let source = pkg.get("source").and_then(Value::as_str);
        if source.is_none() {
            root_name = name.to_string();
            root_version = version.to_string();
            if let Some(l) = pkg.get("license").and_then(Value::as_str) {
                if !l.trim().is_empty() {
                    root_license = l.trim().to_string();
                }
            }
            continue;
        }
        let license = pkg
            .get("license")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_string)
            .or_else(|| {
                pkg.get("license_file")
                    .and_then(Value::as_str)
                    .map(|f| format!("see {f}"))
            })
            .unwrap_or_else(|| "UNKNOWN".to_string());
        let repository = pkg
            .get("repository")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_string);
        let checksum = lock_checksums
            .get(&format!("{name}@{version}"))
            .cloned()
            .or_else(|| {
                pkg.get("checksum")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .map(str::to_string)
            });
        components.push(Component {
            name: name.to_string(),
            version: version.to_string(),
            license,
            repository,
            checksum,
        });
    }

    components.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.version.cmp(&b.version))
    });

    let mut seed_input = format!("{root_name}@{root_version}\n");
    for c in &components {
        seed_input.push_str(&format!("{}@{}|{}\n", c.name, c.version, c.license));
    }
    let serial = format!("urn:uuid:{}", deterministic_uuid(&seed_input));

    let cdx_components: Vec<CdxComponent> = components
        .iter()
        .map(|c| {
            let p = purl(&c.name, &c.version);
            let licenses = license_entries(&c.license);
            CdxComponent {
                kind: "library",
                bom_ref: p.clone(),
                name: c.name.clone(),
                version: c.version.clone(),
                licenses: if licenses.is_empty() { None } else { Some(licenses) },
                purl: p,
                external_references: c
                    .repository
                    .iter()
                    .map(|url| ExternalReference { kind: "vcs", url: url.clone() })
                    .collect(),
                hashes: c
                    .checksum
                    .iter()
                    .map(|content| Hash { alg: "SHA-256", content: content.clone() })
                    .collect(),
            }
        })
        .collect();

    let root_purl = purl(&root_name, &root_version);
    let cdx = CycloneDx {
        bom_format: "CycloneDX",
        spec_version: "1.5",
        serial_number: serial,
        version: 1,
        metadata: Metadata {
            tools: Tools {
                components: vec![ToolComponent {
                    kind: "application",
                    name: "openvision-sbom",
                    version: crate::VERSION,
                }],
            },
            component: RootComponent {
                kind: "application",
                bom_ref: root_purl.clone(),
                name: root_name.clone(),
                version: root_version.clone(),
                licenses: license_entries(&root_license),
                purl: root_purl,
            },
        },
        components: cdx_components,
    };

    let mut cyclonedx_json = serde_json::to_string_pretty(&cdx)
        .map_err(|e| OvError::io(format!("Could not serialize SBOM: {e}")))?;
    cyclonedx_json.push('\n');

    let mut license_counts: BTreeMap<String, usize> = BTreeMap::new();
    for c in &components {
        *license_counts.entry(c.license.clone()).or_insert(0) += 1;
    }

    let mut md = String::new();
    md.push_str("# Third-Party Licenses\n\n");
    md.push_str(
        "Generated from `cargo metadata --format-version 1 --locked` and `Cargo.lock` by\n\
         `cargo run --locked --example generate_sbom`. Do not edit this file by hand;\n\
         regenerate it when dependencies change. Machine-readable SBOM:\n\
         [`docs/sbom.cdx.json`](sbom.cdx.json).\n\n",
    );
    md.push_str(&format!(
        "Scope: {} third-party Rust crates resolved in the locked dependency graph\n\
         (including target-specific dependencies across supported platforms), plus the\n\
         first-party `{root_name}` crate ({root_license}). External tools such as FFmpeg/ffprobe\n\
         and whisper.cpp/llama.cpp server binaries, and local model weights, are not\n\
         redistributed by this repository and are not covered by this inventory. The\n\
         `rusqlite` crate bundles SQLite (public domain) in the `bundled` feature build.\n\n",
        components.len()
    ));
    md.push_str("## License summary\n\n");
    md.push_str("| License expression | Crates |\n| --- | ---: |\n");
    for (license, count) in &license_counts {
        md.push_str(&format!("| {} | {} |\n", markdown_escape(license), count));
    }
    md.push_str("\n## Crates\n\n");
    md.push_str("| Crate | Version | License |\n| --- | --- | --- |\n");
    for c in &components {
        md.push_str(&format!(
            "| {} | {} | {} |\n",
            markdown_escape(&c.name),
            markdown_escape(&c.version),
            markdown_escape(&c.license)
        ));
    }

    Ok(GeneratedSbom {
        cyclonedx_json,
        licenses_markdown: md,
        components: components.len(),
    })
}

/// Read `cargo metadata` for the given manifest directory.
pub fn cargo_metadata(manifest_dir: &Path) -> OvResult<Value> {
    let manifest = manifest_dir.join("Cargo.toml");
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let output = Command::new(&cargo)
        .arg("metadata")
        .arg("--format-version")
        .arg("1")
        .arg("--locked")
        // Include optional dependencies (e.g. the `onnx` feature's `ort`) so
        // the license inventory covers every build configuration.
        .arg("--all-features")
        .arg("--manifest-path")
        .arg(&manifest)
        .output()
        .map_err(|e| OvError::io(format!("Could not run `{cargo} metadata`: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: String = stderr.chars().rev().take(1000).collect::<String>().chars().rev().collect();
        return Err(OvError::io(format!(
            "`{cargo} metadata --format-version 1 --locked` failed: {}",
            tail.replace(['\r', '\n'], " ")
        )));
    }
    serde_json::from_slice(&output.stdout)
        .map_err(|e| OvError::io(format!("Could not parse cargo metadata JSON: {e}")))
}

/// Generate SBOM and license markdown for a manifest directory.
pub fn generate_for_dir(manifest_dir: &Path) -> OvResult<GeneratedSbom> {
    let metadata = cargo_metadata(manifest_dir)?;
    let lock_path = manifest_dir.join("Cargo.lock");
    let lock_text = std::fs::read_to_string(&lock_path)
        .map_err(|e| OvError::io(format!("Could not read {}: {e}", lock_path.display())))?;
    let checksums = parse_lock_checksums(&lock_text);
    generate_from_metadata(&metadata, &checksums)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_metadata() -> Value {
        json!({
            "packages": [
                {
                    "name": "zeta",
                    "version": "0.2.0",
                    "source": "registry+https://github.com/rust-lang/crates.io-index",
                    "license": "MIT OR Apache-2.0",
                    "repository": "https://example.invalid/zeta"
                },
                {
                    "name": "openvision",
                    "version": "2.0.0-beta.1",
                    "source": null,
                    "license": "MIT"
                },
                {
                    "name": "alpha",
                    "version": "1.0.0",
                    "source": "registry+https://github.com/rust-lang/crates.io-index",
                    "license": "MIT"
                }
            ]
        })
    }

    #[test]
    fn parses_lock_checksums_per_package() {
        let lock = r#"
version = 3

[[package]]
name = "alpha"
version = "1.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "abc123"

[[package]]
name = "local-root"
version = "0.1.0"
dependencies = ["alpha"]
"#;
        let map = parse_lock_checksums(lock);
        assert_eq!(map.get("alpha@1.0.0").map(String::as_str), Some("abc123"));
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn builds_deterministic_cyclonedx_and_markdown() {
        let metadata = sample_metadata();
        let mut checksums = BTreeMap::new();
        checksums.insert("alpha@1.0.0".to_string(), "deadbeef".to_string());
        let first = generate_from_metadata(&metadata, &checksums).unwrap();
        let second = generate_from_metadata(&metadata, &checksums).unwrap();
        assert_eq!(first.cyclonedx_json, second.cyclonedx_json);
        assert_eq!(first.licenses_markdown, second.licenses_markdown);
        assert_eq!(first.components, 2);
        let value: Value = serde_json::from_str(&first.cyclonedx_json).unwrap();
        assert_eq!(value["bomFormat"], "CycloneDX");
        assert_eq!(value["specVersion"], "1.5");
        assert!(value["serialNumber"].as_str().unwrap().starts_with("urn:uuid:"));
        let components = value["components"].as_array().unwrap();
        assert_eq!(components.len(), 2);
        assert_eq!(components[0]["name"], "alpha");
        assert_eq!(components[0]["bom-ref"], "pkg:cargo/alpha@1.0.0");
        assert_eq!(components[0]["hashes"][0]["content"], "deadbeef");
        assert_eq!(components[1]["name"], "zeta");
        assert_eq!(components[1]["licenses"][0]["expression"], "MIT OR Apache-2.0");
        assert_eq!(components[1]["externalReferences"][0]["url"], "https://example.invalid/zeta");
        assert!(first.licenses_markdown.contains("| alpha | 1.0.0 | MIT |"));
        assert!(first.licenses_markdown.contains("| MIT OR Apache-2.0 | 1 |"));
        assert!(!first.licenses_markdown.contains("| openvision |"));
    }

    #[test]
    fn missing_license_uses_fallback() {
        let metadata = json!({
            "packages": [
                {"name": "openvision", "version": "2.0.0-beta.1", "source": null, "license": "MIT"},
                {"name": "weird", "version": "1.2.3", "source": "registry+x", "license_file": "LICENSE.txt"}
            ]
        });
        let generated = generate_from_metadata(&metadata, &BTreeMap::new()).unwrap();
        assert!(generated.licenses_markdown.contains("| weird | 1.2.3 | see LICENSE.txt |"));
        let value: Value = serde_json::from_str(&generated.cyclonedx_json).unwrap();
        assert_eq!(value["components"][0]["licenses"][0]["license"]["name"], "see LICENSE.txt");
    }
}
