//! End to end: the real binary, copied into a fake release package next to a
//! package marker, against a `file://` release feed with SHA256SUMS.txt.

use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ld-decode-update"))
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ldu-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn file_url(path: &Path) -> String {
    let text = path.to_string_lossy().replace('\\', "/");
    if text.starts_with('/') {
        format!("file://{text}")
    } else {
        format!("file:///{text}")
    }
}

fn sha256(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    let data = std::fs::read(path).unwrap();
    Sha256::digest(&data).iter().map(|b| format!("{b:02x}")).collect()
}

/// A program folder holding a copy of the updater and a marker.
fn package(root: &Path, kind: &str, version: &str) -> PathBuf {
    let program = root.join("program");
    std::fs::create_dir_all(&program).unwrap();
    let exe = program.join(bin().file_name().unwrap());
    std::fs::copy(bin(), &exe).unwrap();
    let arch = if std::env::consts::ARCH == "aarch64" { "arm64" } else { std::env::consts::ARCH };
    std::fs::write(
        program.join("ld-decode-package.json"),
        format!(r#"{{"version":"{version}","package":"{kind}","arch":"{arch}"}}"#),
    )
    .unwrap();
    exe
}

fn feed(root: &Path, asset: &Path, with_sums: bool) -> PathBuf {
    let name = asset.file_name().unwrap().to_string_lossy().into_owned();
    let size = std::fs::metadata(asset).unwrap().len();
    let mut assets = vec![format!(
        r#"{{"name":"{name}","size":{size},"browser_download_url":"{}"}}"#,
        file_url(asset)
    )];
    if with_sums {
        let sums = root.join("SHA256SUMS.txt");
        std::fs::write(&sums, format!("{}  {name}\n", sha256(asset))).unwrap();
        assets.push(format!(
            r#"{{"name":"SHA256SUMS.txt","size":1,"browser_download_url":"{}"}}"#,
            file_url(&sums)
        ));
    }
    let json = format!(
        r###"[{{"tag_name":"v0.9.0","name":"ld-decode-rust v0.9.0","draft":true,"prerelease":false,"assets":[]}},
            {{"tag_name":"v0.8.0","name":"ld-decode-rust v0.8.0","draft":false,"prerelease":false,
              "html_url":"https://example.invalid/r/v0.8.0","published_at":"2026-12-30T12:00:00Z",
              "body":"## Downloads\n| x |\n## What's Changed\n- a change","assets":[{}]}},
            {{"tag_name":"v0.7.0","draft":false,"prerelease":false,"assets":[]}}]"###,
        assets.join(",")
    );
    let path = root.join("feed.json");
    std::fs::write(&path, json).unwrap();
    path
}

fn run(exe: &Path, root: &Path, feed: &Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(exe)
        .args(args)
        .env("LD_DECODE_UPDATE_URL", file_url(feed))
        .env("LD_DECODE_UPDATE_HOME", root.join("home"))
        .env_remove("APPIMAGE")
        .output()
        .unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn development_build_checks_only() {
    let root = scratch("dev");
    let asset = root.join("x.tar.gz");
    std::fs::write(&asset, b"x").unwrap();
    let feed = feed(&root, &asset, true);
    // The binary straight from target/: no marker beside it.
    let (code, out, err) = run(&bin(), &root, &feed, &["check", "--json"]);
    assert_eq!(code, 0, "{err}");
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["latest"], "0.8.0", "drafts are skipped: {v}");
    assert_eq!(v["can_install"], false);
    assert_eq!(v["newer"], false);
}

#[test]
fn check_json_and_skip_and_auto() {
    let root = scratch("check");
    let arch = if std::env::consts::ARCH == "aarch64" { "arm64" } else { std::env::consts::ARCH };
    let exe = package(&root, "linux-folder", "0.7.0");
    let asset = root.join(format!("ld-decode-linux_0.8.0_{arch}.tar.gz"));
    std::fs::write(&asset, b"payload").unwrap();
    let feed = feed(&root, &asset, true);

    let (code, out, err) = run(&exe, &root, &feed, &["check", "--json"]);
    assert_eq!(code, 0, "{err}");
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["current"], "0.7.0");
    assert_eq!(v["latest"], "0.8.0");
    assert_eq!(v["newer"], true);
    assert_eq!(v["can_install_release"], true, "{v}");
    assert_eq!(v["asset"]["sha256_source"], "SHA256SUMS.txt");
    assert_eq!(v["published_at"], "2026-12-30T12:00:00Z");
    let notes = v["notes_markdown"].as_str().unwrap();
    assert!(notes.starts_with("### Download\n\n**Install now** downloads"), "{notes}");
    assert!(notes.contains("### What's Changed"));

    // The automatic check right after a check is not due.
    let (_, out, _) = run(&exe, &root, &feed, &["check", "--json", "--auto"]);
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["due"], false);

    // Skip, then a due automatic check reports it as skipped.
    let (code, _, err) = run(&exe, &root, &feed, &["skip", "0.8.0"]);
    assert_eq!(code, 0, "{err}");
    std::fs::write(root.join("home").join("update.json"), r#"{"skipped_version":"0.8.0","last_check":0}"#).unwrap();
    let (_, out, _) = run(&exe, &root, &feed, &["check", "--json", "--auto"]);
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["due"], true);
    assert_eq!(v["skipped"], true);

    // Without a checksum the release cannot be installed.
    let feed2 = {
        let r2 = root.join("nosums");
        std::fs::create_dir_all(&r2).unwrap();
        self::feed(&r2, &asset, false)
    };
    let (_, out, _) = run(&exe, &root, &feed2, &["check", "--json"]);
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["can_install_release"], false);
    let (code, _, err) = run(&exe, &root, &feed2, &["install", "--yes"]);
    assert_ne!(code, 0);
    assert!(err.contains("SHA-256"), "{err}");
}

#[test]
fn wrong_checksum_is_refused() {
    let root = scratch("badsum");
    let arch = if std::env::consts::ARCH == "aarch64" { "arm64" } else { std::env::consts::ARCH };
    let exe = package(&root, "linux-folder", "0.7.0");
    let asset = root.join(format!("ld-decode-linux_0.8.0_{arch}.tar.gz"));
    std::fs::write(&asset, b"payload").unwrap();
    let feed = feed(&root, &asset, true);
    std::fs::write(&asset, b"tampered").unwrap();
    let (code, _, err) = run(&exe, &root, &feed, &["install", "--yes"]);
    assert_ne!(code, 0);
    assert!(err.contains("SHA-256 mismatch"), "{err}");
    assert_eq!(std::fs::read_dir(root.join("program")).unwrap().count(), 2, "nothing was installed");
}

#[cfg(unix)]
#[test]
fn folder_package_updates_itself() {
    let root = scratch("folder");
    let arch = if std::env::consts::ARCH == "aarch64" { "arm64" } else { std::env::consts::ARCH };
    let exe = package(&root, "linux-folder", "0.7.0");
    std::fs::write(root.join("program").join("ld-decode"), b"old decoder").unwrap();
    std::fs::write(root.join("program").join("user-file.txt"), b"mine").unwrap();
    let pkg = root.join("pkg");
    std::fs::create_dir_all(&pkg).unwrap();
    std::fs::write(pkg.join("ld-decode"), b"new decoder").unwrap();
    std::fs::write(pkg.join("ld-decode-package.json"), r#"{"version":"0.8.0","package":"linux-folder"}"#).unwrap();
    let asset = root.join(format!("ld-decode-linux_0.8.0_{arch}.tar.gz"));
    assert!(Command::new("tar")
        .args(["-czf".as_ref(), asset.as_os_str(), "-C".as_ref(), pkg.as_os_str(), "ld-decode".as_ref(), "ld-decode-package.json".as_ref()])
        .status()
        .unwrap()
        .success());
    let feed = feed(&root, &asset, true);

    let (code, out, err) = run(&exe, &root, &feed, &["install", "--yes", "--progress-json"]);
    assert_eq!(code, 0, "{out}\n{err}");
    let events: Vec<serde_json::Value> = out.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert!(events.iter().any(|e| e["event"] == "progress"));
    assert!(events.iter().any(|e| e["event"] == "verified" && e["source"] == "SHA256SUMS.txt"));
    assert_eq!(events.last().unwrap()["event"], "installed");
    assert_eq!(std::fs::read(root.join("program").join("ld-decode")).unwrap(), b"new decoder");
    assert_eq!(std::fs::read(root.join("program").join("user-file.txt")).unwrap(), b"mine");
    // The new marker came with it: now up to date.
    let (code, out, _) = run(&exe, &root, &feed, &["check", "--json"]);
    assert_eq!(code, 0);
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["current"], "0.8.0");
    assert_eq!(v["newer"], false);
}

#[cfg(windows)]
#[test]
fn windows_zip_helper_installs_after_exit() {
    let root = scratch("winzip");
    let arch = if std::env::consts::ARCH == "aarch64" { "arm64" } else { std::env::consts::ARCH };
    let exe = package(&root, "windows-zip", "0.7.0");
    std::fs::write(root.join("program").join("ld-decode.exe"), b"old decoder").unwrap();
    std::fs::write(root.join("program").join("user-file.txt"), b"mine").unwrap();
    let pkg = root.join("pkg");
    std::fs::create_dir_all(&pkg).unwrap();
    std::fs::write(pkg.join("ld-decode.exe"), b"new decoder").unwrap();
    std::fs::write(pkg.join("ld-decode-package.json"), r#"{"version":"0.8.0","package":"windows-zip"}"#).unwrap();
    let asset = root.join(format!("ld-decode-windows_0.8.0_{arch}.zip"));
    let status = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command"])
        .arg(format!(
            "Compress-Archive -Path '{}\\*' -DestinationPath '{}' -Force",
            pkg.display(),
            asset.display()
        ))
        .env_remove("PSModulePath")
        .status()
        .unwrap();
    assert!(status.success());
    let feed = feed(&root, &asset, true);

    let (code, out, err) = run(&exe, &root, &feed, &["install", "--yes", "--progress-json"]);
    assert_eq!(code, 0, "{out}\n{err}");
    let last: serde_json::Value = serde_json::from_str(out.lines().last().unwrap()).unwrap();
    assert_eq!(last["event"], "helper");
    let log = PathBuf::from(last["log"].as_str().unwrap());
    // The helper waits for the updater to exit, then installs.
    let target = root.join("program").join("ld-decode.exe");
    let start = std::time::Instant::now();
    while std::fs::read(&target).unwrap() != b"new decoder" {
        assert!(start.elapsed().as_secs() < 120, "helper did not install; log:\n{}", std::fs::read_to_string(&log).unwrap_or_default());
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    assert_eq!(std::fs::read(root.join("program").join("user-file.txt")).unwrap(), b"mine");
    let start = std::time::Instant::now();
    loop {
        let text = std::fs::read_to_string(&log).unwrap_or_default();
        if text.contains("installed 0.8.0") {
            break;
        }
        assert!(start.elapsed().as_secs() < 60, "no 'installed' line in the log:\n{text}");
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
}
