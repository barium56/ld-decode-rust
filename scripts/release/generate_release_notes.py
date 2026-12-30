#!/usr/bin/env python3
"""Release notes for a GitHub release of ld-decode-rust.

    scripts/release/generate_release_notes.py --repo barium56/ld-decode-rust \
        --tag v0.8.0 --previous-tag v0.7.0 --api-notes-file api.md \
        --assets-dir dist --output release-notes.md

Sections, in order:

1. Downloads: a table of the packages found in --assets-dir (x86_64 and ARM64
   columns, each cell a link with its size), then what each package is, the
   CPU floor, ffmpeg, updating and the checksum file.
2. Highlights: docs/release-notes/<tag>.md at the tag, when it exists (written
   by hand, like vhs-decode's "What's Changed").
3. What's Changed: every non-merge commit since the previous tag, grouped by
   its conventional prefix (`decode:`, `fix:`, `cli:`, `ci:` ...), with its hash.
   GitHub's own generator lists merged pull requests only and misses commits
   pushed to main.
4. New Contributors, taken from GitHub's generated notes (--api-notes-file).
5. The Full Changelog compare link.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from typing import Optional

# (section title, conventional-commit prefixes), in display order.
COMPONENTS: list[tuple[str, tuple[str, ...]]] = [
    ("Decoder", ("decode", "decoder", "feat", "perf", "dsp", "efm", "vits", "audio", "cvbs", "tbc")),
    ("Fixes", ("fix", "bugfix")),
    ("Command line", ("cli",)),
    ("GUI", ("gui", "launcher")),
    ("Updates and packaging", ("update", "updater", "release", "packaging", "package", "installer", "build")),
    ("CI and tests", ("ci", "test", "tests")),
    ("Documentation", ("docs", "doc", "readme")),
]
OTHER = "Other"

NOISE = [
    re.compile(r"^Merge (pull request|branch|tag|remote-tracking branch)", re.IGNORECASE),
    re.compile(r"^chore\(release\)", re.IGNORECASE),
    re.compile(r"^chore:\s*bump version", re.IGNORECASE),
]

# Lists longer than this fold into a <details> dropdown.
FOLD_AFTER = 15

# (row label, file name pattern); the `arch` group picks the column.
DOWNLOAD_ROWS: list[tuple[str, str]] = [
    ("Windows installer", r"^ld-decode-windows_.+_(?P<arch>x86_64|arm64)_setup\.exe$"),
    ("Windows portable", r"^ld-decode-windows_.+_(?P<arch>x86_64|arm64)\.zip$"),
    ("Linux .deb (Debian / Ubuntu)", r"^ld-decode-linux_.+_(?P<arch>amd64|arm64)\.deb$"),
    ("Linux AppImage", r"^ld-decode-linux_.+_(?P<arch>x86_64|arm64)\.AppImage$"),
    ("Linux portable", r"^ld-decode-linux_.+_(?P<arch>x86_64|arm64)\.tar\.gz$"),
    ("macOS", r"^ld-decode-macos_.+_(?P<arch>x86_64|arm64)\.dmg$"),
    ("macOS portable", r"^ld-decode-macos_.+_(?P<arch>x86_64|arm64)\.tar\.gz$"),
]
ARCH_COLUMN = {"x86_64": 0, "amd64": 0, "arm64": 1}

DEFAULT_ARM64_NOTE = (
    "ARM64 packages are built and smoke-tested by CI from the same sources. The Linux ARM64, "
    "Windows ARM64 and Apple Silicon decodes were byte-identical to x86_64 Linux in a manual check "
    "(December 2026, not part of CI)."
)


def run_git(args: list[str], cwd: Optional[str] = None) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True, cwd=cwd).stdout


def clean_subject(subject: str) -> str:
    subject = re.sub(r"\s*\[(skip ci|ci skip|no ci|skip actions|actions skip)\]", "", subject, flags=re.IGNORECASE)
    return subject.strip()


def classify(subject: str) -> str:
    match = re.match(r"^([A-Za-z][\w-]*)(\([^)]*\))?!?:\s", subject)
    if match:
        prefix = match.group(1).lower()
        for title, prefixes in COMPONENTS:
            if prefix in prefixes:
                return title
    return OTHER


def collect_commits(tag: str, previous: Optional[str], cwd: Optional[str] = None,
                    limit: int = 400) -> tuple[dict[str, list[tuple[str, str]]], bool]:
    rev = f"{previous}..{tag}" if previous else tag
    raw = run_git(["log", "--no-merges", f"--max-count={limit}", "--pretty=format:%h%x09%s", rev], cwd=cwd)
    groups: dict[str, list[tuple[str, str]]] = {}
    for line in raw.splitlines():
        sha, _, subject = line.partition("\t")
        subject = clean_subject(subject)
        if not sha.strip() or not subject or any(p.match(subject) for p in NOISE):
            continue
        groups.setdefault(classify(subject), []).append((sha.strip(), subject))
    total = int(run_git(["rev-list", "--no-merges", "--count", rev], cwd=cwd).strip() or "0")
    return groups, total > limit


def render_changes(groups: dict[str, list[tuple[str, str]]], truncated: bool) -> str:
    order = [title for title, _ in COMPONENTS] + [OTHER]
    lines = ["## What's Changed", ""]
    if not groups:
        lines += ["_No commits in this range._", ""]
    for title in order:
        commits = groups.get(title)
        if not commits:
            continue
        lines.append(f"### {title}")
        folded = len(commits) > FOLD_AFTER
        if folded:
            lines += ["", "<details>", f"<summary>{len(commits)} changes</summary>", "<br>", ""]
        for sha, subject in commits:
            lines.append(f"- {subject.replace('`', chr(39))} (`{sha}`)")
        if folded:
            lines += ["", "</details>"]
        lines.append("")
    if truncated:
        lines += ["_Only the most recent commits are listed; the compare link below has them all._", ""]
    return "\n".join(lines).rstrip()


def size_text(size: int) -> str:
    return f"{size / 1024 ** 2:.0f} MB" if size >= 1024 ** 2 else f"{max(size / 1024, 1):.0f} KB"


def render_downloads(repo: str, tag: str, assets: dict[str, int], arm64_note: str) -> str:
    base = f"https://github.com/{repo}/releases/download/{tag}"
    rows = []
    for label, pattern in DOWNLOAD_ROWS:
        cells = ["", ""]
        for name in sorted(assets):
            match = re.match(pattern, name)
            if not match:
                continue
            if name.endswith("_setup.exe"):
                kind = "setup.exe"
            elif name.endswith(".tar.gz"):
                kind = ".tar.gz"
            else:
                kind = os.path.splitext(name)[1]
            cells[ARCH_COLUMN[match.group("arch")]] = f"[{kind}]({base}/{name}) · {size_text(assets[name])}"
        if any(cells):
            rows.append(f"| {label} | {cells[0] or '—'} | {cells[1] or '—'} |")
    if not rows:
        return ""
    lines = ["## Downloads", "", "| | x86_64 (Intel / AMD) | ARM64 |", "|---|---|---|", *rows, ""]
    lines += [
        "- `ld-decode-gui` is a window for `ld-decode`: in the Start Menu (installer), the applications menu "
        "(.deb), the AppImage run without arguments, the zip and the Linux tar.gz, and as `ld-decode-rust.app` "
        "in the DMG (macOS 13 or newer; not notarized: allow its first start under System Settings > Privacy & "
        "Security). The macOS tar.gz is the command line only.",
        "- The installer and the .deb put `ld-decode` and `ld-decode-update` on the PATH (the installer "
        "asks); the zip, the tar.gz folders and the AppImage run from wherever you put them.",
        "- The x86_64 builds need a CPU with AVX2 and FMA (x86-64-v3: Intel Haswell / AMD Excavator, 2013-2015 "
        "or later).",
        "- `.flac` and `.ldf` captures are read through `ffmpeg` when it is on the PATH, otherwise with the "
        "built-in FLAC decoder.",
        "- The default CVBS output (`.cvbs`, `.meta`, audio, `.efm`) opens in "
        "[decode-orc](https://github.com/decode-orc/decode-orc); `--tbc` writes the `.tbc` / `.tbc.db` "
        "format of [tbc-tools](https://github.com/harrypm/tbc-tools).",
        "- Updating: the window checks once a day (Update > Check for Updates any time), or run "
        "`ld-decode-update` (Windows: Start Menu > *Check for ld-decode updates*; AppImage: "
        "`./ld-decode-linux_…AppImage update`). It downloads the file for your package from this page, checks "
        "its SHA-256 and installs it.",
    ]
    if any(re.search(r"_arm64[._]", name) for name in assets) and arm64_note:
        lines.append(f"- {arm64_note}")
    if any(re.match(r"ld-decode-linux_.+_arm64\.", name) for name in assets):
        lines.append("- The Linux ARM64 window and .deb need glibc 2.38 (Ubuntu 24.04, Debian 13, Fedora 39 or "
                     "newer) because of PyQt6's ARM64 Qt; `ld-decode` from the ARM64 tar.gz or AppImage runs on 2.35.")
    if "SHA256SUMS.txt" in assets:
        lines.append(f"- SHA-256 of every file: [SHA256SUMS.txt]({base}/SHA256SUMS.txt).")
    return "\n".join(lines)


def render_highlights(tag: str, cwd: Optional[str] = None) -> str:
    path = f"docs/release-notes/{tag}.md"
    try:
        text = run_git(["show", f"{tag}:{path}"], cwd=cwd)
    except subprocess.CalledProcessError:
        return ""
    text = text.strip()
    if not text:
        return ""
    if not text.startswith("#"):
        text = "## Highlights\n\n" + text
    return text


def extract_new_contributors(api_notes: str) -> str:
    match = re.search(r"(## New Contributors.*?)(?=\n## |\Z)", api_notes or "", flags=re.DOTALL)
    if not match:
        return ""
    return re.sub(r"\*\*Full Changelog\*\*:.*$", "", match.group(1), flags=re.IGNORECASE | re.DOTALL).strip()


def full_changelog(repo: str, tag: str, previous: Optional[str]) -> str:
    if previous:
        return f"**Full Changelog**: https://github.com/{repo}/compare/{previous}...{tag}"
    return f"**Full Changelog**: https://github.com/{repo}/commits/{tag}"


def list_assets(directory: Optional[str]) -> dict[str, int]:
    found: dict[str, int] = {}
    if directory:
        for root, _dirs, files in os.walk(directory):
            for name in files:
                found[name] = os.path.getsize(os.path.join(root, name))
    return found


def build_notes(repo: str, tag: str, previous: Optional[str], api_notes: str, assets: dict[str, int],
                arm64_note: str = DEFAULT_ARM64_NOTE, cwd: Optional[str] = None) -> str:
    groups, truncated = collect_commits(tag, previous, cwd=cwd)
    sections = [
        render_downloads(repo, tag, assets, arm64_note),
        render_highlights(tag, cwd=cwd),
        render_changes(groups, truncated),
        extract_new_contributors(api_notes),
        full_changelog(repo, tag, previous),
    ]
    return "\n\n".join(s for s in sections if s) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="OWNER/NAME on GitHub")
    parser.add_argument("--tag", required=True, help="release tag, e.g. v0.8.0")
    parser.add_argument("--previous-tag", default="", help="previous release tag (empty: whole history)")
    parser.add_argument("--api-notes-file", default=None, help="GitHub generate-notes output (for New Contributors)")
    parser.add_argument("--assets-dir", default=None, help="folder with the release files (Downloads table)")
    parser.add_argument("--arm64-note", default=DEFAULT_ARM64_NOTE, help="line about the ARM64 packages")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cwd", default=None, help="repository folder (default: current)")
    args = parser.parse_args()

    api_notes = ""
    if args.api_notes_file and os.path.exists(args.api_notes_file):
        with open(args.api_notes_file, encoding="utf-8") as handle:
            api_notes = handle.read()
    try:
        notes = build_notes(args.repo, args.tag, args.previous_tag or None, api_notes,
                            list_assets(args.assets_dir), args.arm64_note, cwd=args.cwd)
    except subprocess.CalledProcessError as exc:
        sys.stderr.write(f"git failed: {exc.stderr}\n")
        return 1
    with open(args.output, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(notes)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
