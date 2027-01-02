//! Putting a verified download in place.
//!
//! | Copy | Install |
//! |---|---|
//! | Windows installer | helper: waits for the listed processes and for anything still running from the program folder (a decode), then `setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /NOCLOSEAPPLICATIONS /DIR=<folder>` |
//! | Windows zip | helper: same waits, `Expand-Archive` to a stage folder, copied over the program folder (other files there stay) |
//! | .deb | `apt-get install -y <deb>` (fallback `dpkg -i`) through `sudo` in a terminal, `pkexec` otherwise |
//! | AppImage | copy to `<image>.new`, `chmod 755`, rename over `$APPIMAGE` |
//! | tar.gz folder | `tar -xzf` to a stage folder, each file renamed over its old copy |
//! | macOS app (.dmg) | `hdiutil attach`, `ditto` the `.app` beside the old one, swap (old kept until the swap worked), `xattr -dr com.apple.quarantine`, detach |
//!
//! Windows cannot replace a running program's files, so there a PowerShell
//! helper does the work after this process (and the GUI, `--wait-pid`) exits;
//! it logs to `<work>/install.log`. Elsewhere files are replaced at once:
//! running processes keep the old inode.
//!
//! The helper deliberately does not pass `/CLOSEAPPLICATIONS`: that would end a
//! decode running from the program folder. It waits for it instead (10 min),
//! then gives up and leaves the old version in place.

use crate::package::{Installed, Kind};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub enum Outcome {
    /// The new version is in place.
    Installed,
    /// A helper installs it once the waited-for processes have exited.
    Helper { log: PathBuf },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elevate {
    /// Root: none; a terminal: sudo; otherwise pkexec.
    Auto,
    Sudo,
    Pkexec,
    None,
}

pub struct Request<'a> {
    pub installed: &'a Installed,
    /// The verified download.
    pub file: &'a Path,
    pub version: &'a str,
    /// Per-version work folder (stage, logs, helper).
    pub work: &'a Path,
    /// Processes to wait for before files are replaced (Windows).
    pub wait_pids: &'a [u32],
    /// Program to start after the install, with its arguments.
    pub relaunch: &'a [String],
    pub elevate: Elevate,
}

pub fn install(req: &Request) -> Result<Outcome> {
    let kind = req.installed.kind.context("this copy is not a release package")?;
    match kind {
        Kind::WindowsSetup | Kind::WindowsZip => {
            let script = windows_helper_script(
                kind,
                req.file,
                &req.installed.target,
                req.work,
                req.wait_pids,
                req.relaunch,
                req.version,
            );
            let path = req.work.join("install-helper.ps1");
            // UTF-8 with BOM: Windows PowerShell 5.1 reads BOM-less scripts in
            // the ANSI code page and would mangle non-ASCII paths.
            let mut bytes = vec![0xEF, 0xBB, 0xBF];
            bytes.extend_from_slice(script.as_bytes());
            std::fs::write(&path, bytes).with_context(|| format!("could not write {}", path.display()))?;
            spawn_windows_helper(&path)?;
            Ok(Outcome::Helper { log: req.work.join("install.log") })
        }
        Kind::Deb => {
            install_deb(req.file, req.elevate)?;
            relaunch(req.relaunch);
            Ok(Outcome::Installed)
        }
        Kind::AppImage => {
            replace_appimage(&req.installed.target, req.file)?;
            relaunch(req.relaunch);
            Ok(Outcome::Installed)
        }
        Kind::LinuxFolder | Kind::MacosFolder => {
            replace_folder_from_tar(req.file, &req.installed.program_dir, req.work)?;
            relaunch(req.relaunch);
            Ok(Outcome::Installed)
        }
        Kind::MacosApp => {
            replace_app_from_dmg(req.file, &req.installed.target, req.work)?;
            relaunch(req.relaunch);
            Ok(Outcome::Installed)
        }
    }
}

/// A PowerShell single-quoted string.
pub fn ps_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

/// One argument for `Start-Process -ArgumentList` (Windows PowerShell 5.1 joins
/// the list with spaces and does not quote).
fn ps_arg(text: &str) -> String {
    if text.is_empty() || text.contains([' ', '\t', '"']) {
        ps_quote(&format!("\"{}\"", text.replace('"', "\\\"")))
    } else {
        ps_quote(text)
    }
}

pub fn windows_helper_script(
    kind: Kind,
    package: &Path,
    target: &Path,
    work: &Path,
    pids: &[u32],
    relaunch: &[String],
    version: &str,
) -> String {
    let target_s = target.to_string_lossy();
    let target_s = target_s.trim_end_matches(['\\', '/']);
    let pid_list = pids.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(", ");
    let mut s = String::new();
    s.push_str("# ld-decode-rust update helper, written by ld-decode-update.\r\n");
    s.push_str("$ErrorActionPreference = 'Stop'\r\n$ProgressPreference = 'SilentlyContinue'\r\n");
    s.push_str(&format!("$Log = {}\r\n", ps_quote(&work.join("install.log").to_string_lossy())));
    s.push_str("Start-Transcript -LiteralPath $Log -Append | Out-Null\r\n$code = 0\r\ntry {\r\n");
    s.push_str(&format!("    $Target = {}\r\n", ps_quote(target_s)));
    s.push_str(&format!("    $Package = {}\r\n", ps_quote(&package.to_string_lossy())));
    s.push_str(&format!("    Write-Output ('installing ' + {} + ' into ' + $Target)\r\n", ps_quote(version)));
    s.push_str(&format!("    foreach ($id in @({pid_list})) {{\r\n"));
    s.push_str("        $deadline = (Get-Date).AddMinutes(5)\r\n");
    s.push_str("        while ((Get-Process -Id $id -ErrorAction SilentlyContinue) -and ((Get-Date) -lt $deadline)) { Start-Sleep -Milliseconds 250 }\r\n");
    s.push_str("        if (Get-Process -Id $id -ErrorAction SilentlyContinue) { throw ('process ' + $id + ' did not exit within 5 minutes') }\r\n    }\r\n");
    s.push_str("    # Files of a running program cannot be replaced: let a decode started from the program folder finish.\r\n");
    s.push_str("    $prefix = $Target + '\\'\r\n    $deadline = (Get-Date).AddMinutes(10)\r\n    while ($true) {\r\n");
    s.push_str("        $busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase) })\r\n");
    s.push_str("        if ($busy.Count -eq 0) { break }\r\n");
    s.push_str("        $names = ($busy | ForEach-Object { $_.ProcessName + ' (' + $_.Id + ')' }) -join ', '\r\n");
    s.push_str("        if ((Get-Date) -gt $deadline) { throw ('still running from ' + $Target + ': ' + $names + '; the old version was left in place') }\r\n");
    s.push_str("        Write-Output ('waiting for ' + $names)\r\n        Start-Sleep -Seconds 3\r\n    }\r\n");
    match kind {
        Kind::WindowsSetup => {
            let setup_log = work.join("setup.log").to_string_lossy().into_owned();
            s.push_str(&format!(
                "    $p = Start-Process -FilePath $Package -ArgumentList @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/NOCLOSEAPPLICATIONS', ('/DIR=\"' + $Target + '\"'), ('/LOG=\"' + {} + '\"')) -Wait -PassThru\r\n",
                ps_quote(&setup_log)
            ));
            s.push_str("    if ($p.ExitCode -ne 0) { throw ('setup exited with ' + $p.ExitCode) }\r\n");
        }
        _ => {
            s.push_str(&format!("    $Stage = {}\r\n", ps_quote(&work.join("stage").to_string_lossy())));
            s.push_str("    if (Test-Path -LiteralPath $Stage) { Remove-Item -LiteralPath $Stage -Recurse -Force }\r\n");
            s.push_str("    Expand-Archive -LiteralPath $Package -DestinationPath $Stage -Force\r\n");
            s.push_str("    $items = @(Get-ChildItem -LiteralPath $Stage -Force)\r\n    $src = $Stage\r\n");
            s.push_str("    if ($items.Count -eq 1 -and $items[0].PSIsContainer) { $src = $items[0].FullName }\r\n");
            s.push_str("    Get-ChildItem -LiteralPath $src -Force | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $Target -Recurse -Force }\r\n");
            s.push_str("    Remove-Item -LiteralPath $Stage -Recurse -Force\r\n");
        }
    }
    s.push_str(&format!("    Write-Output ('installed ' + {})\r\n", ps_quote(version)));
    if let Some((program, args)) = relaunch.split_first() {
        let list = args.iter().map(|a| ps_arg(a)).collect::<Vec<_>>().join(", ");
        if list.is_empty() {
            s.push_str(&format!("    Start-Process -FilePath {}\r\n", ps_quote(program)));
        } else {
            s.push_str(&format!("    Start-Process -FilePath {} -ArgumentList @({list})\r\n", ps_quote(program)));
        }
    }
    s.push_str("} catch {\r\n    Write-Output ('FAILED: ' + $_)\r\n    $code = 1\r\n} finally {\r\n    Stop-Transcript | Out-Null\r\n}\r\nexit $code\r\n");
    s
}

#[cfg(windows)]
fn spawn_windows_helper(script: &Path) -> Result<()> {
    use std::os::windows::process::CommandExt;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let powershell = std::env::var_os("SystemRoot")
        .map(|root| PathBuf::from(root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("powershell.exe"));
    let mut cmd = Command::new(powershell);
    cmd.args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File"])
        .arg(script)
        // A PowerShell 7 PSModulePath breaks Windows PowerShell's own modules
        // (Expand-Archive) when the GUI was started from a pwsh terminal.
        .env_remove("PSModulePath")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let flags = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW;
    // Out of the caller's job object if allowed, so closing a terminal does not
    // take the helper with it.
    if cmd.creation_flags(flags | CREATE_BREAKAWAY_FROM_JOB).spawn().is_ok() {
        return Ok(());
    }
    cmd.creation_flags(flags).spawn().context("could not start the install helper (powershell.exe)")?;
    Ok(())
}

#[cfg(not(windows))]
fn spawn_windows_helper(_script: &Path) -> Result<()> {
    bail!("the Windows install helper only runs on Windows")
}

fn which(program: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(program)).find(|p| p.is_file())
}

fn is_root() -> bool {
    Command::new("id")
        .arg("-u")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .is_some_and(|s| s.trim() == "0")
}

fn run(program: &str, args: &[&std::ffi::OsStr]) -> Result<bool> {
    let status = Command::new(program)
        .args(args)
        .status()
        .with_context(|| format!("could not run {program}"))?;
    Ok(status.success())
}

fn install_deb(file: &Path, elevate: Elevate) -> Result<()> {
    use std::io::IsTerminal;
    let file = file.canonicalize().unwrap_or_else(|_| file.to_path_buf());
    let mode = match elevate {
        Elevate::Auto if is_root() => Elevate::None,
        Elevate::Auto if std::io::stdin().is_terminal() && which("sudo").is_some() => Elevate::Sudo,
        Elevate::Auto if which("pkexec").is_some() => Elevate::Pkexec,
        Elevate::Auto if which("sudo").is_some() => Elevate::Sudo,
        Elevate::Auto => bail!("installing a .deb needs root: neither sudo nor pkexec was found"),
        other => other,
    };
    let attempt = |tool: &str, args: &[&std::ffi::OsStr]| -> Result<bool> {
        match mode {
            Elevate::None => run(tool, args),
            Elevate::Sudo => {
                let mut all: Vec<&std::ffi::OsStr> = vec![tool.as_ref()];
                all.extend_from_slice(args);
                run("sudo", &all)
            }
            Elevate::Pkexec => {
                let full = which(tool).unwrap_or_else(|| PathBuf::from(tool));
                let mut all: Vec<&std::ffi::OsStr> = vec![full.as_os_str()];
                all.extend_from_slice(args);
                // `all` borrows `full`, so run it here.
                run("pkexec", &all)
            }
            Elevate::Auto => unreachable!(),
        }
    };
    if which("apt-get").is_some() && attempt("apt-get", &["install".as_ref(), "-y".as_ref(), file.as_os_str()])? {
        return Ok(());
    }
    if attempt("dpkg", &["-i".as_ref(), file.as_os_str()])? {
        return Ok(());
    }
    bail!("the .deb could not be installed (apt-get / dpkg failed); install {} by hand", file.display())
}

#[cfg(unix)]
fn set_executable(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
        .with_context(|| format!("could not make {} executable", path.display()))
}

#[cfg(not(unix))]
fn set_executable(_path: &Path) -> Result<()> {
    Ok(())
}

fn replace_appimage(target: &Path, file: &Path) -> Result<()> {
    let name = target.file_name().context("the AppImage path has no file name")?.to_string_lossy().into_owned();
    let new = target.with_file_name(format!("{name}.new"));
    std::fs::copy(file, &new).with_context(|| {
        format!("could not write {} (no write access to the AppImage's folder?)", new.display())
    })?;
    set_executable(&new)?;
    std::fs::rename(&new, target).with_context(|| format!("could not replace {}", target.display()))?;
    Ok(())
}

/// Copy `src` over `dst`: files through `<name>.ldu-new` and a rename, so a
/// running program keeps its old file and no half-written file is ever seen.
fn copy_tree_over(src: &Path, dst: &Path) -> Result<()> {
    std::fs::create_dir_all(dst).with_context(|| format!("could not create {}", dst.display()))?;
    for entry in std::fs::read_dir(src).with_context(|| format!("could not read {}", src.display()))? {
        let entry = entry?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            copy_tree_over(&from, &to)?;
        } else if kind.is_symlink() {
            #[cfg(unix)]
            {
                let link = std::fs::read_link(&from)?;
                let tmp = dst.join(format!("{}.ldu-new", entry.file_name().to_string_lossy()));
                let _ = std::fs::remove_file(&tmp);
                std::os::unix::fs::symlink(&link, &tmp)?;
                std::fs::rename(&tmp, &to)?;
            }
        } else {
            let tmp = dst.join(format!("{}.ldu-new", entry.file_name().to_string_lossy()));
            std::fs::copy(&from, &tmp).with_context(|| {
                format!("could not write {} (no write access? try again with sudo)", tmp.display())
            })?;
            std::fs::rename(&tmp, &to).with_context(|| format!("could not replace {}", to.display()))?;
        }
    }
    Ok(())
}

fn fresh_dir(path: &Path) -> Result<()> {
    if path.exists() {
        std::fs::remove_dir_all(path).with_context(|| format!("could not clear {}", path.display()))?;
    }
    std::fs::create_dir_all(path).with_context(|| format!("could not create {}", path.display()))
}

/// The folder to copy from: the stage itself, or its single top folder.
fn content_root(stage: &Path) -> Result<PathBuf> {
    let entries: Vec<_> = std::fs::read_dir(stage)?.collect::<std::io::Result<_>>()?;
    if entries.len() == 1 && entries[0].file_type()?.is_dir() {
        Ok(entries[0].path())
    } else {
        Ok(stage.to_path_buf())
    }
}

fn replace_folder_from_tar(file: &Path, program_dir: &Path, work: &Path) -> Result<()> {
    let stage = work.join("stage");
    fresh_dir(&stage)?;
    if !run("tar", &["-xzf".as_ref(), file.as_os_str(), "-C".as_ref(), stage.as_os_str()])? {
        bail!("tar could not unpack {}", file.display());
    }
    copy_tree_over(&content_root(&stage)?, program_dir)?;
    let _ = std::fs::remove_dir_all(&stage);
    Ok(())
}

fn replace_app_from_dmg(file: &Path, target: &Path, work: &Path) -> Result<()> {
    let mount = work.join("mnt");
    fresh_dir(&mount)?;
    if !run(
        "hdiutil",
        &[
            "attach".as_ref(),
            "-nobrowse".as_ref(),
            "-readonly".as_ref(),
            "-noautoopen".as_ref(),
            "-mountpoint".as_ref(),
            mount.as_os_str(),
            file.as_os_str(),
        ],
    )? {
        bail!("hdiutil could not open {}", file.display());
    }
    let result = (|| -> Result<()> {
        let app = std::fs::read_dir(&mount)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("app")))
            .context("the disk image holds no .app")?;
        let parent = target.parent().context("the app has no parent folder")?;
        let name = target.file_name().context("the app has no name")?.to_string_lossy().into_owned();
        let new = parent.join(format!("{name}.new"));
        let old = parent.join(format!("{name}.old"));
        for p in [&new, &old] {
            if p.exists() {
                std::fs::remove_dir_all(p)?;
            }
        }
        if !run("ditto", &[app.as_os_str(), new.as_os_str()])? {
            bail!("ditto could not copy the new app (no write access to {}?)", parent.display());
        }
        std::fs::rename(target, &old).with_context(|| format!("could not move {} aside", target.display()))?;
        if let Err(err) = std::fs::rename(&new, target) {
            let _ = std::fs::rename(&old, target);
            return Err(err).context("could not put the new app in place; the old one was restored");
        }
        let _ = std::fs::remove_dir_all(&old);
        let _ = run("xattr", &["-dr".as_ref(), "com.apple.quarantine".as_ref(), target.as_os_str()]);
        Ok(())
    })();
    let detached = run("hdiutil", &["detach".as_ref(), mount.as_os_str(), "-quiet".as_ref()]).unwrap_or(false);
    if !detached {
        let _ = run("hdiutil", &["detach".as_ref(), mount.as_os_str(), "-force".as_ref(), "-quiet".as_ref()]);
    }
    result
}

fn relaunch(command: &[String]) {
    if let Some((program, args)) = command.split_first() {
        let _ = Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoting() {
        assert_eq!(ps_quote("C:\\it's"), "'C:\\it''s'");
        assert_eq!(ps_arg("plain"), "'plain'");
        assert_eq!(ps_arg("C:\\Program Files\\x"), "'\"C:\\Program Files\\x\"'");
    }

    #[test]
    fn helper_scripts() {
        let setup = windows_helper_script(
            Kind::WindowsSetup,
            Path::new(r"C:\Users\o'n\AppData\Local\ld-decode-rust\updates\0.8.0\ld-decode-windows_0.8.0_x86_64_setup.exe"),
            Path::new(r"C:\Program Files\ld-decode-rust\"),
            Path::new(r"C:\Users\o'n\AppData\Local\ld-decode-rust\updates\0.8.0"),
            &[42, 7],
            &[r"C:\Program Files\ld-decode-rust\ld-decode-gui.exe".to_string()],
            "0.8.0",
        );
        assert!(setup.contains("$Target = 'C:\\Program Files\\ld-decode-rust'\r\n"));
        assert!(setup.contains("o''n"));
        assert!(setup.contains("foreach ($id in @(42, 7))"));
        assert!(setup.contains("/VERYSILENT") && setup.contains("/NOCLOSEAPPLICATIONS") && !setup.contains("'/CLOSEAPPLICATIONS'"));
        assert!(setup.contains("Start-Process -FilePath 'C:\\Program Files\\ld-decode-rust\\ld-decode-gui.exe'\r\n"));
        assert!(setup.ends_with("exit $code\r\n"));

        let zip = windows_helper_script(Kind::WindowsZip, Path::new(r"D:\u\p.zip"), Path::new(r"D:\tools\ld"), Path::new(r"D:\u"), &[1], &[], "0.8.0");
        assert!(zip.contains("Expand-Archive -LiteralPath $Package"));
        assert!(!zip.contains("VERYSILENT"));
        assert!(!zip.contains("Start-Process -FilePath '"));
    }

    #[cfg(unix)]
    #[test]
    fn folder_update_keeps_user_files() {
        let root = std::env::temp_dir().join(format!("ldu-inst-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let program = root.join("program");
        let pkg = root.join("pkg").join("ld-decode-rust");
        std::fs::create_dir_all(&program).unwrap();
        std::fs::create_dir_all(&pkg).unwrap();
        std::fs::write(program.join("ld-decode"), b"old").unwrap();
        std::fs::write(program.join("my-notes.txt"), b"mine").unwrap();
        std::fs::write(pkg.join("ld-decode"), b"new").unwrap();
        std::fs::write(pkg.join("ld-decode-update"), b"new updater").unwrap();
        let tarball = root.join("p.tar.gz");
        assert!(Command::new("tar")
            .args(["-czf".as_ref(), tarball.as_os_str(), "-C".as_ref(), root.join("pkg").as_os_str(), "ld-decode-rust".as_ref()])
            .status()
            .unwrap()
            .success());
        replace_folder_from_tar(&tarball, &program, &root.join("work")).unwrap();
        assert_eq!(std::fs::read(program.join("ld-decode")).unwrap(), b"new");
        assert_eq!(std::fs::read(program.join("ld-decode-update")).unwrap(), b"new updater");
        assert_eq!(std::fs::read(program.join("my-notes.txt")).unwrap(), b"mine");
        assert!(!root.join("work").join("stage").exists());
    }

    #[cfg(unix)]
    #[test]
    fn appimage_replaced_in_place() {
        let root = std::env::temp_dir().join(format!("ldu-ai-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let image = root.join("ld-decode-linux_0.7.0_x86_64.AppImage");
        let new = root.join("download.AppImage");
        std::fs::write(&image, b"old").unwrap();
        std::fs::write(&new, b"new").unwrap();
        replace_appimage(&image, &new).unwrap();
        assert_eq!(std::fs::read(&image).unwrap(), b"new");
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&image).unwrap().permissions().mode() & 0o777, 0o755);
    }
}
