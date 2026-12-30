//! `ld-decode-update`: checks GitHub for a newer ld-decode-rust release, and
//! downloads, verifies (SHA-256) and installs it for the package this copy came
//! from: Windows installer or zip, .deb, AppImage, tar.gz folder, macOS app.
//!
//! The GUI drives it with `check --json [--auto]` and `install --yes
//! --progress-json --wait-pid <gui> --relaunch <gui>`; on the command line it is
//! `ld-decode-update` (check, offer to install) and `ld-decode-update install`.
//!
//! Environment:
//! - `LD_DECODE_UPDATE_URL`: release feed instead of the one in the package
//!   marker (GitHub/Forgejo releases API URL, or a `file://` JSON for trials).
//! - `LD_DECODE_UPDATE_HOME`: state and downloads under this folder.
//! - `LD_DECODE_UPDATE_TOKEN`: token for a private feed (never needed for GitHub).

mod fetch;
mod install;
mod notes;
mod package;
mod release;
mod state;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::{json, Value};
use std::cmp::Ordering;
use std::io::{IsTerminal, Write};
use std::time::Instant;

use package::Installed;
use release::Release;

#[derive(Parser)]
#[command(
    name = "ld-decode-update",
    version,
    about = "Checks for, downloads, verifies and installs ld-decode-rust updates",
    after_help = "With no command: check, and offer to install a newer release when run in a terminal."
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Cmd>,
    /// Wait for Enter before exiting (used by the Start Menu shortcut)
    #[arg(long, global = true)]
    pause: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Check for a newer release
    Check {
        /// Machine-readable result on stdout (for the GUI)
        #[arg(long)]
        json: bool,
        /// Automatic check: at most once a day; quiet when nothing is new or the
        /// version was skipped
        #[arg(long)]
        auto: bool,
    },
    /// Download, verify and install the newest release
    Install {
        /// Do not ask before installing
        #[arg(short = 'y', long)]
        yes: bool,
        /// Only install if the newest release is this version
        #[arg(long)]
        version: Option<String>,
        /// Wait for this process to exit before files are replaced (repeatable)
        #[arg(long = "wait-pid", value_name = "PID")]
        wait_pid: Vec<u32>,
        /// Start this program when the install is done
        #[arg(long, value_name = "PROGRAM")]
        relaunch: Option<String>,
        /// An argument for --relaunch (repeatable)
        #[arg(long = "relaunch-arg", value_name = "ARG", allow_hyphen_values = true)]
        relaunch_arg: Vec<String>,
        /// Progress and result as JSON lines on stdout (for the GUI)
        #[arg(long)]
        progress_json: bool,
        /// How a .deb gets root
        #[arg(long, value_enum, default_value = "auto")]
        elevate: ElevateArg,
    },
    /// Do not announce VERSION in automatic checks ("" clears it)
    Skip { version: String },
    /// Show this copy's version, package and update feed
    Info {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum ElevateArg {
    Auto,
    Sudo,
    Pkexec,
    None,
}

fn feed_url(installed: &Installed) -> String {
    std::env::var("LD_DECODE_UPDATE_URL")
        .ok()
        .filter(|u| !u.trim().is_empty())
        .unwrap_or_else(|| installed.releases_api.clone())
}

fn fetch_releases(installed: &Installed) -> Result<Vec<Release>> {
    release::parse_releases(&fetch::get_text(&feed_url(installed))?)
}

/// What a check found.
struct Found {
    latest: Release,
    newer: bool,
    asset: Option<release::Asset>,
    sha_source: Option<&'static str>,
    /// Why "Install now" cannot be offered, `None` when it can.
    blocker: Option<String>,
}

fn examine(installed: &Installed, releases: &[Release]) -> Option<Found> {
    let latest = release::pick_latest(releases)?.clone();
    let newer = match &installed.version {
        Some(current) => release::compare_versions(&latest.tag_name, current) == Ordering::Greater,
        None => false,
    };
    let asset = installed
        .kind
        .map(|kind| kind.asset_name(&latest.version(), &installed.arch))
        .and_then(|name| latest.asset(&name).cloned());
    let sha_source = asset.as_ref().and_then(|a| release::sha256_source(&latest, a));
    let blocker = if let Some(why) = &installed.why_not {
        Some(format!("this copy cannot install updates: {why}"))
    } else if asset.is_none() {
        Some(format!(
            "the release has no {}",
            installed.kind.map(|k| k.asset_name(&latest.version(), &installed.arch)).unwrap_or_default()
        ))
    } else if sha_source.is_none() {
        Some("the release file has no SHA-256 (no SHA256SUMS.txt, no digest), so it cannot be checked".into())
    } else {
        None
    };
    Some(Found { latest, newer, asset, sha_source, blocker })
}

fn released_date(release: &Release) -> Option<String> {
    release.published_at.as_deref().and_then(|d| d.get(..10)).map(str::to_string)
}

fn info_json(installed: &Installed) -> Value {
    json!({
        "current": installed.version,
        "package": installed.kind.map(|k| k.id()),
        "package_text": installed.package_text(),
        "arch": installed.arch,
        "can_install": installed.can_install(),
        "why_not": installed.why_not,
        "program_dir": installed.program_dir.to_string_lossy(),
        "target": installed.target.to_string_lossy(),
        "feed": feed_url(installed),
    })
}

fn cmd_info(installed: &Installed, as_json: bool) {
    if as_json {
        println!("{}", info_json(installed));
        return;
    }
    match &installed.version {
        Some(v) => println!("ld-decode-rust {v} ({})", installed.package_text()),
        None => println!("ld-decode-rust development build"),
    }
    println!("Program folder: {}", installed.program_dir.display());
    match &installed.why_not {
        None => println!("Updates: checks and installs ({})", installed.target.display()),
        Some(why) => println!("Updates: checks only, because {why}"),
    }
    println!("Release feed: {}", feed_url(installed));
    println!("Settings: {}", state::config_dir().display());
}

fn ask(question: &str) -> bool {
    print!("{question} [y/N] ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).is_ok() && matches!(line.trim(), "y" | "Y" | "yes" | "Yes")
}

/// Returns the version to install when the user said yes at the prompt.
fn cmd_check(installed: &Installed, as_json: bool, auto: bool, offer: bool) -> Result<Option<String>> {
    let mut st = state::State::load();
    let now = state::now();
    if auto && !st.auto_due(now) {
        if as_json {
            let mut out = info_json(installed);
            out["due"] = json!(false);
            println!("{out}");
        }
        return Ok(None);
    }
    let releases = fetch_releases(installed)?;
    st.last_check = Some(now);
    let _ = st.save();

    let Some(found) = examine(installed, &releases) else {
        if as_json {
            let mut out = info_json(installed);
            out["due"] = json!(true);
            out["latest"] = Value::Null;
            out["newer"] = json!(false);
            println!("{out}");
        } else if !auto {
            println!("No published ld-decode-rust release was found at {}.", feed_url(installed));
        }
        return Ok(None);
    };
    let version = found.latest.version();
    let skipped = st.skipped_version.as_deref() == Some(version.as_str());
    let can_install = found.blocker.is_none();

    if as_json {
        let size = found.asset.as_ref().map(|a| a.size).unwrap_or(0);
        let asset_name = found.asset.as_ref().map(|a| a.name.clone());
        let line = match (&asset_name, can_install, found.sha_source) {
            (Some(name), true, Some(source)) => notes::DownloadLine::CanInstall { asset: name, size, source },
            (Some(name), _, _) => notes::DownloadLine::CannotInstall { asset: name, size },
            _ => notes::DownloadLine::NoFile,
        };
        let mut out = info_json(installed);
        out["due"] = json!(true);
        out["latest"] = json!(version);
        out["newer"] = json!(found.newer);
        out["skipped"] = json!(skipped);
        out["can_install_release"] = json!(can_install);
        out["install_blocker"] = json!(found.blocker);
        out["title"] = json!(found.latest.name.clone().unwrap_or_else(|| found.latest.tag_name.clone()));
        out["tag"] = json!(found.latest.tag_name);
        out["html_url"] = json!(found.latest.html_url);
        out["published_at"] = json!(found.latest.published_at);
        out["asset"] = match &found.asset {
            Some(a) => json!({"name": a.name, "size": a.size, "url": a.browser_download_url, "sha256_source": found.sha_source}),
            None => Value::Null,
        };
        out["notes_markdown"] = json!(notes::prepare_release_notes(found.latest.body.as_deref().unwrap_or(""), &line));
        println!("{out}");
        return Ok(None);
    }

    if auto && (!found.newer || skipped) {
        return Ok(None);
    }
    let date = released_date(&found.latest).map(|d| format!(" Released {d}.")).unwrap_or_default();
    match &installed.version {
        None => {
            println!("The newest ld-decode-rust release is {version}.{date}");
            println!("This is a development build: it checks for updates but does not install them.");
        }
        Some(current) if !found.newer => {
            println!("ld-decode-rust {current} is up to date ({}).", installed.package_text());
            return Ok(None);
        }
        Some(current) => {
            println!("ld-decode-rust {version} is available.");
            println!("You have {current} ({}).{date}", installed.package_text());
        }
    }
    if let Some(url) = &found.latest.html_url {
        println!("Release page: {url}");
    }
    if installed.version.is_none() {
        return Ok(None);
    }
    match &found.blocker {
        Some(why) => println!("It cannot be installed from here: {why}."),
        None if offer && std::io::stdin().is_terminal() => {
            if ask(&format!("Install ld-decode-rust {version} now?")) {
                return Ok(Some(version));
            }
        }
        None => println!("Install it with: ld-decode-update install"),
    }
    Ok(None)
}

struct Reporter {
    json: bool,
    last: Option<Instant>,
    last_pct: i64,
}

impl Reporter {
    fn event(&self, value: Value) {
        if self.json {
            println!("{value}");
            let _ = std::io::stdout().flush();
        }
    }

    fn progress(&mut self, got: u64, total: Option<u64>) {
        let pct = total.filter(|t| *t > 0).map(|t| (got * 100 / t) as i64).unwrap_or(-1);
        let due = self.last.map(|t| t.elapsed().as_millis() >= 200).unwrap_or(true);
        let done = total == Some(got);
        if !(due || done || pct != self.last_pct && pct % 5 == 0) {
            return;
        }
        self.last = Some(Instant::now());
        self.last_pct = pct;
        if self.json {
            self.event(json!({"event": "progress", "got": got, "total": total}));
        } else {
            let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
            match total {
                Some(t) => eprint!("\rDownloading: {:.1} of {:.1} MB ({pct}%)   ", mb(got), mb(t)),
                None => eprint!("\rDownloading: {:.1} MB   ", mb(got)),
            }
            if done {
                eprintln!();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_install(
    installed: &Installed,
    yes: bool,
    want: Option<String>,
    wait_pid: Vec<u32>,
    relaunch: Option<String>,
    relaunch_arg: Vec<String>,
    progress_json: bool,
    elevate: ElevateArg,
    pause: bool,
) -> Result<()> {
    let mut rep = Reporter { json: progress_json, last: None, last_pct: -1 };
    if let Some(why) = &installed.why_not {
        bail!("this copy cannot install updates: {why}");
    }
    let releases = fetch_releases(installed)?;
    let found = examine(installed, &releases).ok_or_else(|| anyhow::anyhow!("no published release was found"))?;
    let version = found.latest.version();
    if let Some(want) = want {
        if release::compare_versions(&want, &version) != Ordering::Equal {
            bail!("the newest release is {version}, not {want}");
        }
    }
    if !found.newer {
        let current = installed.version.clone().unwrap_or_default();
        rep.event(json!({"event": "up-to-date", "version": current}));
        if !progress_json {
            println!("ld-decode-rust {current} is up to date ({}).", installed.package_text());
        }
        return Ok(());
    }
    if let Some(why) = &found.blocker {
        bail!("{why}");
    }
    let asset = found.asset.clone().expect("checked by examine");
    if !yes {
        if !std::io::stdin().is_terminal() {
            bail!("add --yes to install without a terminal");
        }
        if !ask(&format!(
            "Install ld-decode-rust {version} ({}, {})?",
            asset.name,
            notes::size_text(asset.size)
        )) {
            println!("Nothing was installed.");
            return Ok(());
        }
    }
    let (expected, source) = release::expected_sha256(&found.latest, &asset, &|url| fetch::get_text(url))?;
    let work = state::work_dir(&version);
    let dest = work.join(&asset.name);
    if !progress_json {
        println!("Downloading {} ...", asset.name);
    }
    fetch::download_verified(&asset.browser_download_url, &dest, &expected, asset.size, &mut |g, t| rep.progress(g, t))?;
    rep.event(json!({"event": "verified", "sha256": expected, "source": source, "file": dest.to_string_lossy()}));
    if !progress_json {
        println!("SHA-256 checked against {source}: {expected}");
    }

    let mut pids = wait_pid;
    pids.push(std::process::id());
    let relaunch_cmd: Vec<String> = relaunch.into_iter().chain(relaunch_arg).collect();
    let req = install::Request {
        installed,
        file: &dest,
        version: &version,
        work: &work,
        wait_pids: &pids,
        relaunch: &relaunch_cmd,
        elevate: match elevate {
            ElevateArg::Auto => install::Elevate::Auto,
            ElevateArg::Sudo => install::Elevate::Sudo,
            ElevateArg::Pkexec => install::Elevate::Pkexec,
            ElevateArg::None => install::Elevate::None,
        },
    };
    match install::install(&req)? {
        install::Outcome::Installed => {
            rep.event(json!({"event": "installed", "version": version}));
            if !progress_json {
                println!("Installed ld-decode-rust {version}.");
            }
        }
        install::Outcome::Helper { log } => {
            rep.event(json!({"event": "helper", "version": version, "log": log.to_string_lossy()}));
            if !progress_json {
                println!(
                    "ld-decode-rust {version} is installed as soon as this program exits{}.",
                    if pause { " (press Enter)" } else { "" }
                );
                println!("A decode running from {} is waited for. Log: {}", installed.target.display(), log.display());
            }
        }
    }
    Ok(())
}

fn real_main(cli: Cli) -> Result<()> {
    let installed = package::detect();
    match cli.command {
        None => {
            if let Some(version) = cmd_check(&installed, false, false, true)? {
                cmd_install(&installed, true, Some(version), vec![], None, vec![], false, ElevateArg::Auto, cli.pause)?;
            }
        }
        Some(Cmd::Check { json, auto }) => {
            cmd_check(&installed, json, auto, false)?;
        }
        Some(Cmd::Install { yes, version, wait_pid, relaunch, relaunch_arg, progress_json, elevate }) => {
            cmd_install(&installed, yes, version, wait_pid, relaunch, relaunch_arg, progress_json, elevate, cli.pause)?;
        }
        Some(Cmd::Skip { version }) => {
            let mut st = state::State::load();
            let v = version.trim().trim_start_matches(['v', 'V']).to_string();
            st.skipped_version = (!v.is_empty()).then_some(v.clone());
            st.save()?;
            if v.is_empty() {
                println!("No version is skipped.");
            } else {
                println!("Automatic checks will not announce {v}.");
            }
        }
        Some(Cmd::Info { json }) => cmd_info(&installed, json),
    }
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    let pause = cli.pause;
    let json_errors = matches!(&cli.command, Some(Cmd::Install { progress_json: true, .. }) | Some(Cmd::Check { json: true, .. }));
    let code = match real_main(cli) {
        Ok(()) => 0,
        Err(err) => {
            let message = format!("{err:#}");
            if json_errors {
                println!("{}", json!({"event": "error", "message": message}));
            }
            eprintln!("ld-decode-update: {message}");
            1
        }
    };
    if pause {
        print!("Press Enter to close this window.");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
    }
    std::process::exit(code);
}
