//! Release notes clean-up for the update window (the GUI renders the result
//! with Qt's GitHub markdown dialect, HTML off).
//!
//! Line by line; fenced code blocks pass through untouched:
//! 1. CRLF / CR become LF.
//! 2. ATX headings go one level down (`#` -> `##`, at most `######`) so the
//!    notes never outshout the window title. A closing `#` run counts only
//!    after a space (`## C#` keeps its `#`).
//! 3. A `Downloads` / `Download` heading starts a section that is dropped (up to
//!    the next heading of the same or a higher level, or GitHub's
//!    `**Full Changelog**` line) and replaced by one sentence about the file
//!    this copy would install.
//! 4. GitHub alerts (`> [!NOTE]` ...) become `> **Note:**` and the next quoted
//!    line joins them.
//! 5. `**Full Changelog**: <url>` gets an explicit link: Qt's own autolink stops
//!    at the `...` of a compare URL.
//! 6. Images (`![alt](url)` and `<img alt=.. src=..>`) become `[Image: alt](url)`:
//!    the window cannot fetch web images. `<details>`, `</details>`, `<br>` lines
//!    go, `<summary>x</summary>` becomes `x`: with HTML off they would show as
//!    text.
//! 7. Blank lines at both ends are trimmed.

pub enum DownloadLine<'a> {
    CanInstall { asset: &'a str, size: u64, source: &'a str },
    CannotInstall { asset: &'a str, size: u64 },
    NoFile,
}

pub fn size_text(size: u64) -> String {
    let mb = size as f64 / (1024.0 * 1024.0);
    if mb >= 1.0 {
        format!("{mb:.1} MB")
    } else {
        format!("{:.0} KB", (size as f64 / 1024.0).max(1.0))
    }
}

fn download_sentence(line: &DownloadLine) -> String {
    match line {
        DownloadLine::CanInstall { asset, size, source } => format!(
            "**Install now** downloads `{asset}` ({}), checks it against {source}, installs it and starts the new version.",
            size_text(*size)
        ),
        DownloadLine::CannotInstall { asset, size } => format!(
            "This copy cannot install updates itself. Its download is `{asset}` ({}), on the release page.",
            size_text(*size)
        ),
        DownloadLine::NoFile => "The downloads are on the release page.".to_string(),
    }
}

/// `(level, title)` of an ATX heading.
fn atx_heading(line: &str) -> Option<(usize, String)> {
    let indent = line.len() - line.trim_start_matches(' ').len();
    if indent > 3 {
        return None;
    }
    let rest = &line[indent..];
    let level = rest.bytes().take_while(|&b| b == b'#').count();
    if level == 0 || level > 6 {
        return None;
    }
    let after = &rest[level..];
    if !after.is_empty() && !after.starts_with([' ', '\t']) {
        return None;
    }
    let mut title = after.trim().to_string();
    // A closing run of `#` counts only after whitespace.
    let run = title.len() - title.trim_end_matches('#').len();
    if run > 0 {
        let head = &title[..title.len() - run];
        if head.is_empty() {
            title.clear();
        } else if head.ends_with([' ', '\t']) {
            title = head.trim_end().to_string();
        }
    }
    Some((level, title))
}

fn is_downloads_title(title: &str) -> bool {
    let t = title.trim().trim_end_matches(':');
    t.eq_ignore_ascii_case("downloads") || t.eq_ignore_ascii_case("download")
}

fn alert_label(line: &str) -> Option<&'static str> {
    let t = line.trim();
    let inner = t.strip_prefix('>')?.trim();
    let word = inner.strip_prefix("[!")?.strip_suffix(']')?;
    Some(match word.to_ascii_uppercase().as_str() {
        "NOTE" => "Note",
        "TIP" => "Tip",
        "IMPORTANT" => "Important",
        "WARNING" => "Warning",
        "CAUTION" => "Caution",
        _ => return None,
    })
}

fn html_attr(tag: &str, name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let mut from = 0;
    while let Some(pos) = lower[from..].find(name) {
        let start = from + pos;
        from = start + name.len();
        let before_ok = start == 0 || lower.as_bytes()[start - 1].is_ascii_whitespace();
        let rest = tag[start + name.len()..].trim_start();
        if !before_ok || !rest.starts_with('=') {
            continue;
        }
        let rest = rest[1..].trim_start();
        let quote = rest.chars().next()?;
        if quote == '"' || quote == '\'' {
            let body = &rest[1..];
            return body.find(quote).map(|end| body[..end].to_string());
        }
        let end = rest.find(|c: char| c.is_whitespace() || c == '>' || c == '/').unwrap_or(rest.len());
        return Some(rest[..end].to_string());
    }
    None
}

fn image_link(alt: &str, url: &str) -> String {
    if alt.trim().is_empty() {
        format!("[Image]({url})")
    } else {
        format!("[Image: {}]({url})", alt.trim())
    }
}

/// Markdown images and `<img>` tags as plain links.
fn replace_images(line: &str) -> String {
    let mut out = String::new();
    let mut rest = line;
    loop {
        let md = rest.find("![");
        let html = rest.to_ascii_lowercase().find("<img");
        let next = match (md, html) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let Some(at) = next else { break };
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        if tail.starts_with("![") {
            if let Some(close) = tail.find("](") {
                if let Some(end) = tail[close + 2..].find(')') {
                    let alt = &tail[2..close];
                    let url = &tail[close + 2..close + 2 + end];
                    out.push_str(&image_link(alt, url));
                    rest = &tail[close + 2 + end + 1..];
                    continue;
                }
            }
            out.push_str("![");
            rest = &tail[2..];
        } else {
            match tail.find('>') {
                Some(end) => {
                    let tag = &tail[..=end];
                    match html_attr(tag, "src") {
                        Some(src) => out.push_str(&image_link(&html_attr(tag, "alt").unwrap_or_default(), &src)),
                        None => {}
                    }
                    rest = &tail[end + 1..];
                }
                None => {
                    out.push_str(tail);
                    rest = "";
                }
            }
        }
    }
    out.push_str(rest);
    out
}

fn full_changelog_link(line: &str) -> Option<String> {
    let rest = line.trim().strip_prefix("**Full Changelog**:")?.trim();
    if rest.starts_with('[') || rest.is_empty() || rest.contains(' ') {
        return None;
    }
    Some(format!("**Full Changelog**: [{rest}]({rest})"))
}

pub fn prepare_release_notes(body: &str, download: &DownloadLine) -> String {
    let text = body.replace("\r\n", "\n").replace('\r', "\n");
    let mut out: Vec<String> = Vec::new();
    let mut fence: Option<&'static str> = None;
    let mut skip_level: Option<usize> = None;
    let mut pending_alert: Option<&'static str> = None;

    for line in text.split('\n') {
        let trimmed = line.trim_start();

        if let Some(marker) = fence {
            if skip_level.is_none() {
                out.push(line.to_string());
            }
            if trimmed.starts_with(marker) {
                fence = None;
            }
            continue;
        }
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            if let Some(label) = pending_alert.take() {
                out.push(format!("> **{label}:**"));
            }
            fence = Some(if trimmed.starts_with("```") { "```" } else { "~~~" });
            if skip_level.is_none() {
                out.push(line.to_string());
            }
            continue;
        }

        if let Some((level, title)) = atx_heading(line) {
            if let Some(skip) = skip_level {
                if level > skip {
                    continue;
                }
                skip_level = None;
            }
            if let Some(label) = pending_alert.take() {
                out.push(format!("> **{label}:**"));
            }
            let hashes = "#".repeat((level + 1).min(6));
            if is_downloads_title(&title) {
                skip_level = Some(level);
                out.push(format!("{hashes} Download"));
                out.push(String::new());
                out.push(download_sentence(download));
                out.push(String::new());
            } else if title.is_empty() {
                out.push(hashes);
            } else {
                out.push(format!("{hashes} {title}"));
            }
            continue;
        }

        if skip_level.is_some() {
            if trimmed.starts_with("**Full Changelog**") {
                skip_level = None;
            } else {
                continue;
            }
        }

        if let Some(label) = alert_label(line) {
            if let Some(previous) = pending_alert.replace(label) {
                out.push(format!("> **{previous}:**"));
            }
            continue;
        }
        if let Some(label) = pending_alert.take() {
            match trimmed.strip_prefix('>') {
                Some(quoted) if !quoted.trim().is_empty() => {
                    out.push(format!("> **{label}:** {}", replace_images(quoted.trim())));
                    continue;
                }
                _ => out.push(format!("> **{label}:**")),
            }
        }

        let bare = trimmed.trim_end();
        let lower = bare.to_ascii_lowercase();
        if lower == "<details>" || lower == "</details>" || lower == "<br>" || lower == "<br/>" || lower == "<br />" {
            continue;
        }
        if lower.starts_with("<summary>") && lower.ends_with("</summary>") {
            out.push(bare["<summary>".len()..bare.len() - "</summary>".len()].trim().to_string());
            continue;
        }
        if let Some(link) = full_changelog_link(line) {
            out.push(link);
            continue;
        }
        out.push(replace_images(line));
    }
    if let Some(label) = pending_alert {
        out.push(format!("> **{label}:**"));
    }

    while out.first().is_some_and(|l| l.trim().is_empty()) {
        out.remove(0);
    }
    while out.last().is_some_and(|l| l.trim().is_empty()) {
        out.pop();
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shaped like the release notes this workflow writes plus the USearch
    /// v1.0.2 traps: a user name in a path, alerts in and out of Downloads, a
    /// Downloads table, a fence holding `# x` / `> [!NOTE]` / `## Downloads`,
    /// images, a folded changelog, Full Changelog, CRLF.
    const SAMPLE: &str = "## Downloads\r\n\r\n| | x86_64 | ARM64 |\r\n|---|---|---|\r\n| Windows installer | [setup.exe](https://x/a_setup.exe) | |\r\n\r\n> [!WARNING]\r\n> inside downloads\r\n\r\n### More downloads\r\nstill dropped\r\n\r\n## Screenshots\r\n\r\n<img width=\"700\" alt=\"Main window\" src=\"https://raw.example/gui.png\" />\r\n![](https://raw.example/b.png) and ![Two](https://raw.example/c.png)\r\n\r\n## What's Changed\r\n\r\n> [!note]\r\n> Files go to /media/<user>/LD and keep going after the user name.\r\n\r\n### decoder\r\n<details>\r\n<summary>16 changes</summary>\r\n<br>\r\n\r\n- fix: C# style ## C#\r\n\r\n</details>\r\n\r\n```\r\n# x\r\n> [!NOTE]\r\n## Downloads\r\n```\r\n\r\n**Full Changelog**: https://github.com/o/r/compare/v0.7.0...v0.8.0\r\n\r\n";

    #[test]
    fn cleans_the_sample() {
        let out = prepare_release_notes(
            SAMPLE,
            &DownloadLine::CanInstall { asset: "ld-decode-windows_0.8.0_x86_64_setup.exe", size: 5 * 1024 * 1024, source: "SHA256SUMS.txt" },
        );
        assert!(!out.contains('\r'));
        assert!(out.starts_with("### Download\n\n**Install now** downloads `ld-decode-windows_0.8.0_x86_64_setup.exe` (5.0 MB), checks it against SHA256SUMS.txt"), "{out}");
        assert!(!out.contains("inside downloads"));
        assert!(!out.contains("still dropped"));
        assert!(!out.contains("| Windows installer"));
        assert!(out.contains("### Screenshots"));
        assert!(out.contains("[Image: Main window](https://raw.example/gui.png)"));
        assert!(out.contains("[Image](https://raw.example/b.png) and [Image: Two](https://raw.example/c.png)"));
        assert!(out.contains("### What's Changed"));
        assert!(out.contains("> **Note:** Files go to /media/<user>/LD and keep going after the user name."));
        assert!(out.contains("#### decoder"));
        assert!(out.contains("\n16 changes\n"));
        assert!(!out.contains("<details>") && !out.contains("<br>") && !out.contains("<summary>"));
        assert!(out.contains("- fix: C# style ## C#"));
        // The fence is untouched.
        assert!(out.contains("```\n# x\n> [!NOTE]\n## Downloads\n```"));
        assert!(out.ends_with("**Full Changelog**: [https://github.com/o/r/compare/v0.7.0...v0.8.0](https://github.com/o/r/compare/v0.7.0...v0.8.0)"));
    }

    #[test]
    fn download_sentences() {
        let out = prepare_release_notes("# Downloads\nx\n", &DownloadLine::CannotInstall { asset: "a.deb", size: 2048 });
        assert_eq!(out, "## Download\n\nThis copy cannot install updates itself. Its download is `a.deb` (2 KB), on the release page.");
        let out = prepare_release_notes("## Download\nx\n**Full Changelog**: u", &DownloadLine::NoFile);
        assert_eq!(out, "### Download\n\nThe downloads are on the release page.\n\n**Full Changelog**: [u](u)");
    }

    #[test]
    fn headings() {
        assert_eq!(atx_heading("## C#"), Some((2, "C#".into())));
        assert_eq!(atx_heading("## Title ##"), Some((2, "Title".into())));
        assert_eq!(atx_heading("####### seven"), None);
        assert_eq!(atx_heading("#hashtag"), None);
        assert_eq!(atx_heading("    # code"), None);
        let out = prepare_release_notes("###### deep\n# top", &DownloadLine::NoFile);
        assert_eq!(out, "###### deep\n## top");
    }

    #[test]
    fn alert_without_text_and_at_the_end() {
        let out = prepare_release_notes("> [!TIP]\n\ntext\n> [!CAUTION]", &DownloadLine::NoFile);
        assert_eq!(out, "> **Tip:**\n\ntext\n> **Caution:**");
    }
}
