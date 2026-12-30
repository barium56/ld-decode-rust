//! What kind of copy is running, and which release file updates it.
//!
//! Every release package carries a marker file, `ld-decode-package.json`, next
//! to its binaries:
//!
//! ```json
//! {"version": "0.8.0", "package": "windows-setup", "arch": "x86_64",
//!  "releases_api": "https://api.github.com/repos/barium56/ld-decode-rust/releases"}
//! ```
//!
//! The release workflow writes it; the Windows installer writes its own (with
//! `windows-setup`). A copy without the marker (a `cargo build`, a distro or Nix
//! package, a copy bundled in another program) is a development build: it can
//! check for updates but never installs them.

use serde::Deserialize;
use std::path::{Path, PathBuf};

pub const MARKER_NAME: &str = "ld-decode-package.json";
pub const DEFAULT_RELEASES_API: &str =
    "https://api.github.com/repos/barium56/ld-decode-rust/releases";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Installed by `ld-decode-windows_<v>_<arch>_setup.exe` (Inno Setup).
    WindowsSetup,
    /// Unpacked from `ld-decode-windows_<v>_<arch>.zip`.
    WindowsZip,
    /// Installed from `ld-decode-linux_<v>_<amd64|arm64>.deb`.
    Deb,
    /// Running from `ld-decode-linux_<v>_<arch>.AppImage`.
    AppImage,
    /// Unpacked from `ld-decode-linux_<v>_<arch>.tar.gz`.
    LinuxFolder,
    /// Unpacked from `ld-decode-macos_<v>_<arch>.tar.gz`, or the folder copied out
    /// of the command-line DMG.
    MacosFolder,
    /// Inside an `.app` bundle copied out of `ld-decode-macos_<v>_<arch>.dmg`.
    MacosApp,
}

impl Kind {
    pub fn parse(text: &str) -> Option<Kind> {
        Some(match text {
            "windows-setup" => Kind::WindowsSetup,
            "windows-zip" => Kind::WindowsZip,
            "deb" => Kind::Deb,
            "appimage" => Kind::AppImage,
            "linux-folder" => Kind::LinuxFolder,
            "macos-folder" => Kind::MacosFolder,
            "macos-app" => Kind::MacosApp,
            _ => return None,
        })
    }

    pub fn id(self) -> &'static str {
        match self {
            Kind::WindowsSetup => "windows-setup",
            Kind::WindowsZip => "windows-zip",
            Kind::Deb => "deb",
            Kind::AppImage => "appimage",
            Kind::LinuxFolder => "linux-folder",
            Kind::MacosFolder => "macos-folder",
            Kind::MacosApp => "macos-app",
        }
    }

    /// How this copy was installed, as shown to the user.
    pub fn describe(self) -> &'static str {
        match self {
            Kind::WindowsSetup => "Windows, installed",
            Kind::WindowsZip => "Windows, portable",
            Kind::Deb => ".deb package",
            Kind::AppImage => "AppImage",
            Kind::LinuxFolder => "Linux, portable folder",
            Kind::MacosFolder => "macOS, portable folder",
            Kind::MacosApp => "macOS app",
        }
    }

    /// The release file that updates a copy of this kind.
    pub fn asset_name(self, version: &str, arch: &str) -> String {
        let v = version.trim_start_matches(['v', 'V']);
        match self {
            Kind::WindowsSetup => format!("ld-decode-windows_{v}_{arch}_setup.exe"),
            Kind::WindowsZip => format!("ld-decode-windows_{v}_{arch}.zip"),
            Kind::Deb => format!("ld-decode-linux_{v}_{}.deb", deb_arch(arch)),
            Kind::AppImage => format!("ld-decode-linux_{v}_{arch}.AppImage"),
            Kind::LinuxFolder => format!("ld-decode-linux_{v}_{arch}.tar.gz"),
            Kind::MacosFolder => format!("ld-decode-macos_{v}_{arch}.tar.gz"),
            Kind::MacosApp => format!("ld-decode-macos_{v}_{arch}.dmg"),
        }
    }
}

/// Debian's name for an architecture.
pub fn deb_arch(arch: &str) -> &str {
    match arch {
        "x86_64" => "amd64",
        "arm64" | "aarch64" => "arm64",
        other => other,
    }
}

/// The release naming of the running architecture (`x86_64` / `arm64`).
pub fn host_arch() -> &'static str {
    match std::env::consts::ARCH {
        "aarch64" => "arm64",
        other => other,
    }
}

#[derive(Deserialize)]
struct Marker {
    version: String,
    package: String,
    #[serde(default)]
    arch: Option<String>,
    #[serde(default)]
    releases_api: Option<String>,
}

/// This copy of ld-decode-rust.
#[derive(Clone, Debug)]
pub struct Installed {
    /// Release version without the `v`, `None` for a development build.
    pub version: Option<String>,
    /// The package kind from the marker (also set when it cannot install).
    pub kind: Option<Kind>,
    /// `x86_64` or `arm64`.
    pub arch: String,
    /// The folder holding the binaries (and the marker).
    pub program_dir: PathBuf,
    /// What an update replaces: the program folder, the AppImage file or the
    /// `.app` bundle.
    pub target: PathBuf,
    /// Releases endpoint (GitHub or Forgejo API, or a `file://` feed).
    pub releases_api: String,
    /// Why this copy cannot install updates, `None` when it can.
    pub why_not: Option<String>,
}

impl Installed {
    pub fn can_install(&self) -> bool {
        self.why_not.is_none() && self.kind.is_some() && self.version.is_some()
    }

    pub fn package_text(&self) -> String {
        match self.kind {
            Some(kind) => kind.describe().to_string(),
            None => "development build".to_string(),
        }
    }
}

/// Inspect the running executable's folder.
pub fn detect() -> Installed {
    let exe = std::env::current_exe()
        .and_then(|p| p.canonicalize())
        .map(|p| simplify_path(&p))
        .unwrap_or_else(|_| PathBuf::from("."));
    let dir = exe.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    let appimage = std::env::var_os("APPIMAGE").map(PathBuf::from);
    detect_in(&dir, appimage.as_deref())
}

/// Inspect `dir` as the program folder. `appimage` is the `APPIMAGE` variable
/// the AppImage runtime sets (the image file).
pub fn detect_in(dir: &Path, appimage: Option<&Path>) -> Installed {
    let mut installed = Installed {
        version: None,
        kind: None,
        arch: host_arch().to_string(),
        program_dir: dir.to_path_buf(),
        target: dir.to_path_buf(),
        releases_api: DEFAULT_RELEASES_API.to_string(),
        why_not: None,
    };

    let marker_path = dir.join(MARKER_NAME);
    let marker: Marker = match std::fs::read_to_string(&marker_path) {
        Ok(text) => match serde_json::from_str(&text) {
            Ok(marker) => marker,
            Err(err) => {
                installed.why_not = Some(format!("{} is not valid: {err}", marker_path.display()));
                return installed;
            }
        },
        Err(_) => {
            installed.why_not =
                Some("this is not a release package (no package marker beside the program)".into());
            return installed;
        }
    };

    let version = marker.version.trim().trim_start_matches(['v', 'V']).to_string();
    if !version.is_empty() && crate::release::version_key(&version).is_some() {
        installed.version = Some(version);
    } else {
        installed.why_not = Some(format!("the package marker has no release version ({:?})", marker.version));
    }
    if let Some(arch) = marker.arch.filter(|a| !a.is_empty()) {
        installed.arch = arch;
    }
    if let Some(api) = marker.releases_api.filter(|a| !a.is_empty()) {
        installed.releases_api = api;
    }

    let Some(kind) = Kind::parse(marker.package.trim()) else {
        installed
            .why_not
            .get_or_insert_with(|| format!("unknown package kind {:?}", marker.package));
        return installed;
    };
    installed.kind = Some(kind);

    match kind {
        Kind::AppImage => match appimage {
            Some(file) if file.is_file() => installed.target = file.to_path_buf(),
            _ => {
                installed.why_not.get_or_insert_with(|| {
                    "the AppImage was unpacked or run without its runtime (APPIMAGE is not set)".into()
                });
            }
        },
        Kind::MacosApp => match dir.ancestors().find(|p| {
            p.extension().is_some_and(|e| e.eq_ignore_ascii_case("app"))
        }) {
            Some(app) => installed.target = app.to_path_buf(),
            None => {
                installed
                    .why_not
                    .get_or_insert_with(|| "the program is not inside an .app bundle".into());
            }
        },
        _ => {}
    }
    installed
}

/// Drop Windows' `\\?\` prefix that `canonicalize` adds, so the path can be
/// handed to PowerShell, the installer and compared with process paths.
pub fn simplify_path(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    if let Some(rest) = text.strip_prefix(r"\\?\") {
        return PathBuf::from(rest);
    }
    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ldu-pkg-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn asset_names_follow_the_release_files() {
        assert_eq!(Kind::WindowsSetup.asset_name("v0.8.0", "x86_64"), "ld-decode-windows_0.8.0_x86_64_setup.exe");
        assert_eq!(Kind::WindowsZip.asset_name("0.8.0", "arm64"), "ld-decode-windows_0.8.0_arm64.zip");
        assert_eq!(Kind::Deb.asset_name("0.8.0", "x86_64"), "ld-decode-linux_0.8.0_amd64.deb");
        assert_eq!(Kind::Deb.asset_name("0.8.0", "arm64"), "ld-decode-linux_0.8.0_arm64.deb");
        assert_eq!(Kind::AppImage.asset_name("0.8.0", "arm64"), "ld-decode-linux_0.8.0_arm64.AppImage");
        assert_eq!(Kind::LinuxFolder.asset_name("0.8.0", "x86_64"), "ld-decode-linux_0.8.0_x86_64.tar.gz");
        assert_eq!(Kind::MacosFolder.asset_name("0.8.0", "arm64"), "ld-decode-macos_0.8.0_arm64.tar.gz");
        assert_eq!(Kind::MacosApp.asset_name("0.8.0", "x86_64"), "ld-decode-macos_0.8.0_x86_64.dmg");
    }

    #[test]
    fn no_marker_is_a_check_only_build() {
        let dir = temp_dir("none");
        let found = detect_in(&dir, None);
        assert!(!found.can_install());
        assert!(found.version.is_none());
        assert_eq!(found.package_text(), "development build");
        assert_eq!(found.releases_api, DEFAULT_RELEASES_API);
    }

    #[test]
    fn marker_sets_version_kind_and_feed() {
        let dir = temp_dir("zip");
        std::fs::write(
            dir.join(MARKER_NAME),
            r#"{"version":"v0.8.0","package":"windows-zip","arch":"arm64","releases_api":"file:///feed.json"}"#,
        )
        .unwrap();
        let found = detect_in(&dir, None);
        assert!(found.can_install(), "{:?}", found.why_not);
        assert_eq!(found.version.as_deref(), Some("0.8.0"));
        assert_eq!(found.kind, Some(Kind::WindowsZip));
        assert_eq!(found.arch, "arm64");
        assert_eq!(found.releases_api, "file:///feed.json");
        assert_eq!(found.target, dir);
    }

    #[test]
    fn appimage_needs_its_runtime() {
        let dir = temp_dir("appimage");
        std::fs::write(dir.join(MARKER_NAME), r#"{"version":"0.8.0","package":"appimage"}"#).unwrap();
        assert!(!detect_in(&dir, None).can_install());
        let image = dir.join("ld-decode.AppImage");
        std::fs::write(&image, b"x").unwrap();
        let found = detect_in(&dir, Some(&image));
        assert!(found.can_install());
        assert_eq!(found.target, image);
    }

    #[test]
    fn macos_app_target_is_the_bundle() {
        let root = temp_dir("app");
        let dir = root.join("LD Decode.app").join("Contents").join("MacOS");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(MARKER_NAME), r#"{"version":"0.8.0","package":"macos-app"}"#).unwrap();
        let found = detect_in(&dir, None);
        assert!(found.can_install());
        assert_eq!(found.target, root.join("LD Decode.app"));
    }

    #[test]
    fn bad_markers_do_not_install() {
        let dir = temp_dir("bad");
        std::fs::write(dir.join(MARKER_NAME), r#"{"version":"dev","package":"windows-zip"}"#).unwrap();
        assert!(!detect_in(&dir, None).can_install());
        std::fs::write(dir.join(MARKER_NAME), r#"{"version":"0.8.0","package":"snap"}"#).unwrap();
        assert!(!detect_in(&dir, None).can_install());
        std::fs::write(dir.join(MARKER_NAME), "not json").unwrap();
        assert!(!detect_in(&dir, None).can_install());
    }

    #[test]
    fn verbatim_prefix_is_dropped() {
        assert_eq!(simplify_path(Path::new(r"\\?\C:\Program Files\x")), PathBuf::from(r"C:\Program Files\x"));
        assert_eq!(simplify_path(Path::new(r"\\?\UNC\srv\share\x")), PathBuf::from(r"\\srv\share\x"));
        assert_eq!(simplify_path(Path::new("/usr/lib/x")), PathBuf::from("/usr/lib/x"));
    }
}
