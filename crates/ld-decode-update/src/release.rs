//! Release list parsing, version order and the SHA-256 sources.

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use std::cmp::Ordering;

#[derive(Clone, Debug, Deserialize)]
pub struct Asset {
    pub name: String,
    #[serde(default)]
    pub size: u64,
    pub browser_download_url: String,
    /// GitHub fills `"sha256:<hex>"` for every release asset; Forgejo does not.
    #[serde(default)]
    pub digest: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Release {
    pub tag_name: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub body: Option<String>,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub prerelease: bool,
    #[serde(default)]
    pub html_url: Option<String>,
    #[serde(default)]
    pub published_at: Option<String>,
    #[serde(default)]
    pub assets: Vec<Asset>,
}

impl Release {
    pub fn version(&self) -> String {
        self.tag_name.trim().trim_start_matches(['v', 'V']).to_string()
    }

    pub fn asset(&self, name: &str) -> Option<&Asset> {
        self.assets.iter().find(|a| a.name == name)
    }

    /// The checksum list published with the release, if any.
    pub fn sums_asset(&self) -> Option<&Asset> {
        self.asset("SHA256SUMS.txt")
            .or_else(|| self.assets.iter().find(|a| a.name.starts_with("SHA256SUMS")))
    }
}

/// A releases endpoint answers with a list (`/releases`) or one object
/// (`/releases/latest`, a hand-written test feed); both are accepted.
pub fn parse_releases(json: &str) -> Result<Vec<Release>> {
    let value: serde_json::Value = serde_json::from_str(json).context("the release list is not JSON")?;
    if value.is_array() {
        Ok(serde_json::from_value(value).context("unexpected release list format")?)
    } else if value.get("tag_name").is_some() {
        Ok(vec![serde_json::from_value(value).context("unexpected release format")?])
    } else if let Some(message) = value.get("message").and_then(|m| m.as_str()) {
        bail!("the release server answered: {message}")
    } else {
        bail!("unexpected release list format")
    }
}

/// Numeric parts of a version (`v0.10.2-rc1` -> `[0, 10, 2]`). `None` when the
/// first part is not a number, so tags like `nightly-...` never count.
pub fn version_key(text: &str) -> Option<Vec<u64>> {
    let text = text.trim().trim_start_matches(['v', 'V']);
    let core = text.split(['-', '+']).next().unwrap_or("");
    if core.is_empty() {
        return None;
    }
    core.split('.').map(|part| part.parse::<u64>().ok()).collect()
}

pub fn compare_versions(a: &str, b: &str) -> Ordering {
    let (ka, kb) = (version_key(a).unwrap_or_default(), version_key(b).unwrap_or_default());
    let len = ka.len().max(kb.len());
    for i in 0..len {
        let (x, y) = (ka.get(i).copied().unwrap_or(0), kb.get(i).copied().unwrap_or(0));
        match x.cmp(&y) {
            Ordering::Equal => continue,
            other => return other,
        }
    }
    Ordering::Equal
}

/// The highest published version: no drafts, no pre-releases, whatever order
/// the server lists them in.
pub fn pick_latest(releases: &[Release]) -> Option<&Release> {
    releases
        .iter()
        .filter(|r| !r.draft && !r.prerelease && version_key(&r.tag_name).is_some())
        .max_by(|a, b| compare_versions(&a.tag_name, &b.tag_name))
}

/// `<hash>  <name>` or `<hash> *<name>` lines; the hash for `name`, lower case.
pub fn parse_sha256sums(text: &str, name: &str) -> Option<String> {
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        let mut parts = line.splitn(2, char::is_whitespace);
        let (Some(hash), Some(rest)) = (parts.next(), parts.next()) else { continue };
        let file = rest.trim_start().trim_start_matches('*');
        if file == name && is_sha256_hex(hash) {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

pub fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The GitHub API's `digest` field (`sha256:<hex>`), lower case.
pub fn digest_sha256(asset: &Asset) -> Option<String> {
    let digest = asset.digest.as_deref()?;
    let hex = digest.strip_prefix("sha256:")?;
    is_sha256_hex(hex).then(|| hex.to_ascii_lowercase())
}

/// Where the expected hash will come from, without downloading anything: used
/// to decide whether "Install now" can be offered at all.
pub fn sha256_source(release: &Release, asset: &Asset) -> Option<&'static str> {
    if release.sums_asset().is_some() {
        Some("SHA256SUMS.txt")
    } else if digest_sha256(asset).is_some() {
        Some("the release's SHA-256 digest")
    } else {
        None
    }
}

/// The expected hash and its source. The checksum list wins; if it does not
/// name the file, GitHub's digest is used; with neither the update is refused.
pub fn expected_sha256(
    release: &Release,
    asset: &Asset,
    fetch_text: &dyn Fn(&str) -> Result<String>,
) -> Result<(String, &'static str)> {
    if let Some(sums) = release.sums_asset() {
        let text = fetch_text(&sums.browser_download_url)
            .with_context(|| format!("could not download {}", sums.name))?;
        if let Some(hash) = parse_sha256sums(&text, &asset.name) {
            return Ok((hash, "SHA256SUMS.txt"));
        }
    }
    if let Some(hash) = digest_sha256(asset) {
        return Ok((hash, "the release's SHA-256 digest"));
    }
    Err(anyhow!(
        "{} has no SHA-256 in the release (no SHA256SUMS.txt entry, no digest): it cannot be checked, so it is not installed",
        asset.name
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(tag: &str, draft: bool, pre: bool) -> Release {
        Release {
            tag_name: tag.into(),
            name: None,
            body: None,
            draft,
            prerelease: pre,
            html_url: None,
            published_at: None,
            assets: vec![],
        }
    }

    #[test]
    fn versions_order_numerically() {
        assert_eq!(compare_versions("v0.10.0", "v0.9.9"), Ordering::Greater);
        assert_eq!(compare_versions("0.7", "0.7.0"), Ordering::Equal);
        assert_eq!(compare_versions("v1.2.3", "1.2.4"), Ordering::Less);
        assert_eq!(version_key("v0.8.0-rc1"), Some(vec![0, 8, 0]));
        assert_eq!(version_key("nightly-2026-12-08"), None);
        assert_eq!(version_key("dev"), None);
        assert_eq!(version_key(""), None);
    }

    #[test]
    fn latest_skips_drafts_prereleases_and_odd_tags() {
        let list = vec![
            rel("v0.6.0", false, false),
            rel("v0.9.0", true, false),
            rel("v0.8.1", false, true),
            rel("nightly-2026-12-08", false, false),
            rel("v0.10.0", false, false),
            rel("v0.7.0", false, false),
        ];
        assert_eq!(pick_latest(&list).unwrap().tag_name, "v0.10.0");
        assert!(pick_latest(&[rel("v1.0.0", true, false)]).is_none());
    }

    #[test]
    fn list_or_single_release() {
        let list = parse_releases(r#"[{"tag_name":"v0.7.0","assets":[]},{"tag_name":"v0.8.0"}]"#).unwrap();
        assert_eq!(list.len(), 2);
        let one = parse_releases(r#"{"tag_name":"v0.8.0","body":"x","assets":[{"name":"a","size":3,"browser_download_url":"u","digest":"sha256:00"}]}"#).unwrap();
        assert_eq!(one[0].assets[0].name, "a");
        let err = parse_releases(r#"{"message":"API rate limit exceeded"}"#).unwrap_err();
        assert!(err.to_string().contains("rate limit"));
    }

    #[test]
    fn sums_lines() {
        let h = "a".repeat(64);
        let text = format!("{h}  ld-decode-linux_0.8.0_amd64.deb\r\n{}  *ld-decode-windows_0.8.0_x86_64.zip\n", "B".repeat(64));
        assert_eq!(parse_sha256sums(&text, "ld-decode-linux_0.8.0_amd64.deb"), Some(h));
        assert_eq!(parse_sha256sums(&text, "ld-decode-windows_0.8.0_x86_64.zip"), Some("b".repeat(64)));
        assert_eq!(parse_sha256sums(&text, "missing"), None);
        assert_eq!(parse_sha256sums("zz  name\n", "name"), None);
    }

    #[test]
    fn hash_sources_in_order() {
        let good = "c".repeat(64);
        let asset = Asset {
            name: "f.zip".into(),
            size: 1,
            browser_download_url: "u".into(),
            digest: Some(format!("sha256:{}", "d".repeat(64))),
        };
        let mut release = rel("v1.0.0", false, false);
        release.assets = vec![asset.clone()];
        // Digest only.
        let (hash, src) = expected_sha256(&release, &asset, &|_| unreachable!()).unwrap();
        assert_eq!((hash.as_str(), src), ("d".repeat(64).as_str(), "the release's SHA-256 digest"));
        // The list wins.
        release.assets.push(Asset { name: "SHA256SUMS.txt".into(), size: 1, browser_download_url: "s".into(), digest: None });
        let g = good.clone();
        let (hash, src) = expected_sha256(&release, &asset, &move |_| Ok(format!("{g}  f.zip\n"))).unwrap();
        assert_eq!((hash, src), (good, "SHA256SUMS.txt"));
        // Neither: refused.
        let bare = Asset { digest: None, ..asset };
        let mut none = rel("v1.0.0", false, false);
        none.assets = vec![bare.clone()];
        assert!(expected_sha256(&none, &bare, &|_| unreachable!()).is_err());
        assert!(sha256_source(&none, &bare).is_none());
    }
}
