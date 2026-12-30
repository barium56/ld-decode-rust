//! HTTP(S) and `file://` reads, and downloads that hash as they write.

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(60))
        .user_agent(concat!("ld-decode-update/", env!("CARGO_PKG_VERSION")))
        .build()
}

/// A `file://` URL or a bare path as a local path; `None` for web URLs.
pub fn local_path(url: &str) -> Option<PathBuf> {
    if let Some(rest) = url.strip_prefix("file://") {
        let rest = rest.strip_prefix("localhost").unwrap_or(rest);
        // file:///C:/x -> C:/x on Windows; file:///home/x -> /home/x elsewhere.
        let bytes = rest.as_bytes();
        if bytes.len() >= 3 && bytes[0] == b'/' && bytes[1].is_ascii_alphabetic() && bytes[2] == b':' {
            return Some(PathBuf::from(percent_decode(&rest[1..])));
        }
        return Some(PathBuf::from(percent_decode(rest)));
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        None
    } else {
        Some(PathBuf::from(url))
    }
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let hex_val = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push(hi * 16 + lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn request(url: &str, accept: &str) -> Result<ureq::Response> {
    let mut req = agent().get(url).set("Accept", accept);
    // Optional, for private test feeds (a Forgejo CI repo); never needed for
    // public GitHub releases.
    if let Ok(token) = std::env::var("LD_DECODE_UPDATE_TOKEN") {
        if !token.trim().is_empty() {
            req = req.set("Authorization", &format!("token {}", token.trim()));
        }
    }
    match req.call() {
        Ok(resp) => Ok(resp),
        Err(ureq::Error::Status(code, resp)) => {
            let text = resp.into_string().unwrap_or_default();
            let message = serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .and_then(|v| v.get("message").and_then(|m| m.as_str()).map(str::to_string))
                .unwrap_or_default();
            if message.is_empty() {
                bail!("{url} answered HTTP {code}")
            } else {
                bail!("{url} answered HTTP {code}: {message}")
            }
        }
        Err(err) => Err(err).with_context(|| format!("could not reach {url}")),
    }
}

/// The text at `url` (release list, checksum list).
pub fn get_text(url: &str) -> Result<String> {
    if let Some(path) = local_path(url) {
        return std::fs::read_to_string(&path).with_context(|| format!("could not read {}", path.display()));
    }
    let resp = request(url, "application/vnd.github+json, application/json;q=0.9, */*;q=0.5")?;
    let mut text = String::new();
    resp.into_reader()
        .take(64 * 1024 * 1024)
        .read_to_string(&mut text)
        .with_context(|| format!("could not read the answer from {url}"))?;
    Ok(text)
}

/// Download `url` to `dest` through `dest.part`, hashing as it goes. The file
/// is renamed into place only when its SHA-256 equals `expected`; otherwise the
/// part file is deleted and the download refused. `progress(got, total)` is
/// called as data arrives.
pub fn download_verified(
    url: &str,
    dest: &Path,
    expected: &str,
    size_hint: u64,
    progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("could not create {}", parent.display()))?;
    }
    // Already downloaded and still intact: use it.
    if dest.is_file() && sha256_file(dest).map(|h| h == expected).unwrap_or(false) {
        let len = dest.metadata().map(|m| m.len()).unwrap_or(0);
        progress(len, Some(len));
        return Ok(());
    }
    let part = dest.with_file_name(format!(
        "{}.part",
        dest.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
    ));
    let (mut reader, total): (Box<dyn Read>, Option<u64>) = match local_path(url) {
        Some(path) => {
            let file = File::open(&path).with_context(|| format!("could not open {}", path.display()))?;
            let len = file.metadata().ok().map(|m| m.len());
            (Box::new(file), len)
        }
        None => {
            let resp = request(url, "application/octet-stream")?;
            let len = resp.header("Content-Length").and_then(|v| v.parse::<u64>().ok());
            (Box::new(resp.into_reader()), len)
        }
    };
    let total = total.or((size_hint > 0).then_some(size_hint));

    let result = (|| -> Result<String> {
        let mut out = File::create(&part).with_context(|| format!("could not write {}", part.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 256 * 1024];
        let mut got = 0u64;
        progress(0, total);
        loop {
            let n = reader.read(&mut buf).context("the download was interrupted")?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n]).with_context(|| format!("could not write {}", part.display()))?;
            got += n as u64;
            progress(got, total);
        }
        out.sync_all().ok();
        if let Some(total) = total {
            if got != total {
                bail!("the download ended after {got} of {total} bytes");
            }
        }
        Ok(hex(&hasher.finalize()))
    })();

    match result {
        Ok(actual) if actual == expected => {
            std::fs::rename(&part, dest).with_context(|| format!("could not move the download to {}", dest.display()))?;
            Ok(())
        }
        Ok(actual) => {
            let _ = std::fs::remove_file(&part);
            bail!("SHA-256 mismatch: expected {expected}, got {actual}; the download was deleted")
        }
        Err(err) => {
            let _ = std::fs::remove_file(&part);
            Err(err)
        }
    }
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_urls() {
        assert_eq!(local_path("https://x/y"), None);
        assert_eq!(local_path("file:///home/u/feed.json"), Some(PathBuf::from("/home/u/feed.json")));
        assert_eq!(local_path("file:///C:/Users/u/feed.json"), Some(PathBuf::from("C:/Users/u/feed.json")));
        assert_eq!(local_path("file:///tmp/a%20b.json"), Some(PathBuf::from("/tmp/a b.json")));
        assert_eq!(local_path("/plain/path"), Some(PathBuf::from("/plain/path")));
    }

    #[test]
    fn verified_download_and_refusal() {
        let dir = std::env::temp_dir().join(format!("ldu-fetch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("src.bin");
        std::fs::write(&src, b"hello update").unwrap();
        let good = sha256_file(&src).unwrap();
        assert_eq!(good.len(), 64);
        let url = format!("file://{}", src.to_string_lossy().replace('\\', "/"));
        let url = if url.starts_with("file:///") { url } else { url.replacen("file://", "file:///", 1) };

        let dest = dir.join("out").join("f.bin");
        let mut seen = 0;
        download_verified(&url, &dest, &good, 0, &mut |got, _| seen = got).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello update");
        assert_eq!(seen, 12);

        let bad_dest = dir.join("out").join("g.bin");
        let err = download_verified(&url, &bad_dest, &"0".repeat(64), 0, &mut |_, _| {}).unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert!(!bad_dest.exists());
        assert!(!dir.join("out").join("g.bin.part").exists());
    }
}
