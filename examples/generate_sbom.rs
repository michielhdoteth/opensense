//! Generate the committed CycloneDX SBOM and third-party license inventory.
//!
//! Usage:
//!   cargo run --locked --example generate_sbom
//!   cargo run --locked --example generate_sbom -- --check
//!   cargo run --locked --example generate_sbom -- --output-dir docs

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut check = false;
    let mut output_dir = PathBuf::from("docs");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--check" => check = true,
            "--output-dir" => {
                let Some(value) = args.next() else {
                    eprintln!("error: --output-dir requires a directory");
                    return ExitCode::from(2);
                };
                output_dir = PathBuf::from(value);
            }
            "-h" | "--help" => {
                println!(
                    "Usage: generate_sbom [--check] [--output-dir DIR]\n\n\
                     Writes DIR/sbom.cdx.json and DIR/third-party-licenses.md from\n\
                     `cargo metadata --locked` and Cargo.lock. With --check, verifies\n\
                     the existing files match the generated output and exits 1 on drift."
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("error: unknown argument {other}");
                return ExitCode::from(2);
            }
        }
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let generated = match openvision::sbom::generate_for_dir(&manifest_dir) {
        Ok(g) => g,
        Err(err) => {
            eprintln!("error: [{}] {}", err.code, err.message);
            return ExitCode::from(1);
        }
    };

    let sbom_path = output_dir.join("sbom.cdx.json");
    let licenses_path = output_dir.join("third-party-licenses.md");
    let files = [
        (&sbom_path, generated.cyclonedx_json.as_str()),
        (&licenses_path, generated.licenses_markdown.as_str()),
    ];

    if check {
        let mut drifted = false;
        for (path, expected) in files {
            match std::fs::read_to_string(path) {
                // Git may check the committed files out with CRLF on Windows;
                // the generated content is always LF.
                Ok(actual) if actual.replace("\r\n", "\n") == expected => {
                    println!("ok: {} matches generated output", path.display());
                }
                Ok(_) => {
                    eprintln!(
                        "drift: {} is out of date; run `cargo run --locked --example generate_sbom`",
                        path.display()
                    );
                    drifted = true;
                }
                Err(err) => {
                    eprintln!("missing: {} ({err})", path.display());
                    drifted = true;
                }
            }
        }
        return if drifted { ExitCode::from(1) } else { ExitCode::SUCCESS };
    }

    if let Err(err) = std::fs::create_dir_all(&output_dir) {
        eprintln!("error: could not create {}: {err}", output_dir.display());
        return ExitCode::from(1);
    }
    for (path, content) in files {
        if let Err(err) = std::fs::write(path, content) {
            eprintln!("error: could not write {}: {err}", path.display());
            return ExitCode::from(1);
        }
        println!("wrote {} ({} bytes)", path.display(), content.len());
    }
    println!("components: {}", generated.components);
    ExitCode::SUCCESS
}
