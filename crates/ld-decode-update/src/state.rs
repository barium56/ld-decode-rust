//! Where the updater keeps its state (skipped version, time of the last
//! automatic check) and its downloads.
//!
//! - Windows: `%APPDATA%\ld-decode-rust\update.json`, downloads in
//!   `%LOCALAPPDATA%\ld-decode-rust\updates\<version>\`.
//! - macOS: `~/Library/Application Support/ld-decode-rust/update.json`, downloads
//!   in `~/Library/Caches/ld-decode-rust/updates/<version>/`.
//! - Linux: `$XDG_CONFIG_HOME/ld-decode-rust/update.json` (default `~/.config`),
//!   downloads in `$XDG_CACHE_HOME/ld-decode-rust/updates/<version>/` (default
//!   `~/.cache`).
//!
//! `LD_DECODE_UPDATE_HOME` puts both under one folder (tests, trial profiles).

use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

const APP_DIR: &str = "ld-decode-rust";

/// Automatic checks run at most this often.
pub const AUTO_INTERVAL_SECS: u64 = 24 * 60 * 60;

#[derive(Default, Serialize, Deserialize)]
pub struct State {
    #[serde(default)]
    pub skipped_version: Option<String>,
    #[serde(default)]
    pub last_check: Option<u64>,
}

fn home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn env_dir(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from)
}

pub fn config_dir() -> PathBuf {
    if let Some(dir) = env_dir("LD_DECODE_UPDATE_HOME") {
        return dir;
    }
    let base = if cfg!(windows) {
        env_dir("APPDATA")
    } else if cfg!(target_os = "macos") {
        home().map(|h| h.join("Library").join("Application Support"))
    } else {
        env_dir("XDG_CONFIG_HOME").or_else(|| home().map(|h| h.join(".config")))
    };
    base.unwrap_or_else(std::env::temp_dir).join(APP_DIR)
}

pub fn cache_dir() -> PathBuf {
    if let Some(dir) = env_dir("LD_DECODE_UPDATE_HOME") {
        return dir.join("cache");
    }
    let base = if cfg!(windows) {
        env_dir("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        home().map(|h| h.join("Library").join("Caches"))
    } else {
        env_dir("XDG_CACHE_HOME").or_else(|| home().map(|h| h.join(".cache")))
    };
    base.unwrap_or_else(std::env::temp_dir).join(APP_DIR)
}

/// Per-version work folder for a download.
pub fn work_dir(version: &str) -> PathBuf {
    cache_dir().join("updates").join(version)
}

fn state_path() -> PathBuf {
    config_dir().join("update.json")
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl State {
    pub fn load() -> State {
        std::fs::read_to_string(state_path())
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) -> std::io::Result<()> {
        let path = state_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self).unwrap_or_default())?;
        std::fs::rename(&tmp, &path)
    }

    /// Whether an automatic check is due now.
    pub fn auto_due(&self, now: u64) -> bool {
        match self.last_check {
            Some(last) => now < last || now - last >= AUTO_INTERVAL_SECS,
            None => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_interval() {
        let mut s = State::default();
        assert!(s.auto_due(1000));
        s.last_check = Some(1000);
        assert!(!s.auto_due(1000 + AUTO_INTERVAL_SECS - 1));
        assert!(s.auto_due(1000 + AUTO_INTERVAL_SECS));
        // A clock set back counts as due.
        assert!(s.auto_due(10));
    }
}
