//! Tool resolution and bounded subprocess execution.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use crate::core::error::{OvError, OvResult};
use tokio::process::Command;

/// Resolve an external tool, preferring an explicit override, then PATH.
pub fn resolve_tool(override_path: Option<&str>, name: &str) -> OvResult<PathBuf> {
    if let Some(p) = override_path {
        if !p.trim().is_empty() {
            let path = PathBuf::from(p);
            if path.exists() {
                return Ok(path);
            }
            return Err(OvError::config(format!("Configured {name} path does not exist: {}", path.display())));
        }
    }
    which::which(name).map_err(|_| OvError::tool_missing(name))
}

/// Apply platform flags that keep child processes headless (no console flash).
pub fn configure_command(cmd: &mut Command) {
    #[cfg(windows)]
    {
        // tokio::process::Command exposes creation_flags inherently on Windows.
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd.stdin(Stdio::null());
}

/// Run a command to completion with a wall-clock timeout, returning stdout/stderr.
/// Used for bounded probes; long-running decoders use pipes directly.
pub async fn run_with_timeout(
    program: &Path,
    args: &[String],
    timeout: Duration,
) -> OvResult<CommandOutput> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    configure_command(&mut cmd);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let fut = cmd.output();
    match tokio::time::timeout(timeout, fut).await {
        Ok(Ok(out)) => Ok(CommandOutput {
            status: out.status.code().unwrap_or(-1),
            stdout: out.stdout,
            stderr: out.stderr,
        }),
        Ok(Err(e)) => Err(OvError::io(format!("Failed to start {}: {e}", program.display()))),
        Err(_) => Err(OvError::new(
            "TOOL_TIMEOUT",
            format!("{} timed out after {}s", program.display(), timeout.as_secs_f64()),
        )),
    }
}

#[derive(Debug, Clone)]
pub struct CommandOutput {
    pub status: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

impl CommandOutput {
    pub fn stdout_str(&self) -> String {
        String::from_utf8_lossy(&self.stdout).to_string()
    }
    pub fn stderr_str(&self) -> String {
        String::from_utf8_lossy(&self.stderr).to_string()
    }
    pub fn ok(&self) -> bool {
        self.status == 0
    }
    /// Last non-empty stderr line, useful for concise errors.
    pub fn stderr_tail(&self) -> String {
        self.stderr_str()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .rev()
            .take(3)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ")
    }
}
