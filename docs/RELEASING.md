# Releasing

`.github/workflows/release.yml` builds, tests and packages the decoder for six
targets and publishes them as one GitHub release.

## Making a release

1. Optionally write `docs/release-notes/v<version>.md` (a few paragraphs of
   highlights). It appears under the Downloads table as *Highlights*.
2. Tag the commit and push the tag:

   ```bash
   git tag v0.8.0
   git push origin v0.8.0
   ```

   Or run the workflow by hand with `release_tag` set and `create_release`
   ticked. A manual run with the defaults builds every package as a run
   artifact and publishes nothing, which is a full dry run.

The version in the package names and in the packages' update marker is the tag
without its `v`.

## What the jobs do

| Job | Runner | Builds |
|---|---|---|
| Windows x86_64 | `windows-2022` | `ld-decode-windows_<v>_x86_64_setup.exe`, `ld-decode-windows_<v>_x86_64.zip` |
| Windows ARM64 | `windows-11-arm` | `ld-decode-windows_<v>_arm64_setup.exe`, `ld-decode-windows_<v>_arm64.zip` |
| Linux x86_64 | `ubuntu-22.04` | `ld-decode-linux_<v>_amd64.deb`, `ld-decode-linux_<v>_x86_64.AppImage`, `ld-decode-linux_<v>_x86_64.tar.gz` |
| Linux ARM64 | `ubuntu-22.04-arm` | `ld-decode-linux_<v>_arm64.deb`, `ld-decode-linux_<v>_arm64.AppImage`, `ld-decode-linux_<v>_arm64.tar.gz` |
| macOS x86_64 | `macos-15-intel` | `ld-decode-macos_<v>_x86_64.dmg`, `ld-decode-macos_<v>_x86_64.tar.gz` |
| macOS ARM64 | `macos-15` | `ld-decode-macos_<v>_arm64.dmg`, `ld-decode-macos_<v>_arm64.tar.gz` |

Before them, the `gui` job builds the window (`gui/`) on the same six targets
(Linux ARM64 on `ubuntu-24.04-arm`, see below). On Python 3.12 it installs
`gui/requirements.txt` with `--require-hashes`, builds `ld-decode-update`, runs
`gui/tests` (offscreen, against that updater), bundles `ld-decode-gui` with
`gui/build_gui.py` (a PyInstaller folder; on macOS `ld-decode-rust.app`) and
runs the bundle's `--selftest-bundle` with a stray Qt planted in the
environment (and on Windows next to the program) to prove it uses its own. The
bundle goes to the package jobs as the `gui-bundle-<os>-<arch>` artifact; the
release job leaves those out.

Each build job runs `cargo build --release --workspace`, `cargo test
--workspace --release` and `.github/scripts/smoke.sh`, stages
`ld-decode`, `ld-decode-update`, the package marker and the GUI bundle, builds
its packages and then tests them: the Windows installer is installed silently,
run (`ld-decode-gui --selftest` included, which checks the bundled Qt, the icon,
both programs and the package marker) and uninstalled, and its Start Menu entry
checked; the `.deb` is installed with apt, run and removed; the AppImage and
the mounted DMG are run. On macOS the job assembles `ld-decode-rust.app` from
the bundle, `ld-decode`, `ld-decode-update` and a `macos-app` marker, signs it
ad hoc (`codesign --sign -`; no Developer ID, not notarized) and makes the DMG
from it. The macOS `.tar.gz` is the command-line folder without the window.

PyQt6's Linux ARM64 wheels are made for glibc 2.39 (pip will not install them
on less), so the ARM64 window is built on Ubuntu 24.04. The Linux ARM64 job
(Ubuntu 22.04, glibc 2.35) packages it without running it, and the
`linux-arm64-packages` job installs and runs the ARM64 `.deb`, AppImage and
`.tar.gz` on Ubuntu 24.04. The ARM64 `.deb` depends on glibc 2.38, the newest
version any of its files asks for (read from every ELF file in the package);
`ld-decode` in its `.tar.gz` and AppImage still runs on 2.35.

The ARM64 jobs have `continue-on-error`: a failure there shows in the run but
does not hold the release back. The release job then publishes whatever was
built, and the Downloads table leaves the missing cells empty.

The release job collects the artifacts, writes `SHA256SUMS.txt`, generates the
notes with `scripts/release/generate_release_notes.py` and creates (or
refreshes) the release titled `ld-decode-rust v<version>`.

Things that stay as `ci.yml` verified them: the pinned nightly toolchain,
`.cargo/config.toml`'s `x86-64-v3` (do not set `RUSTFLAGS`), ducc0 at its
128-bit baseline, Windows x86_64 on `windows-2022` (VS 18's STL rejects the
clang-cl ducc0 build) and Linux x86_64 on `ubuntu-22.04`, so the Linux packages
need glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and later).

## Package marker

Every package has `ld-decode-package.json` next to the programs:

```json
{"version": "0.8.0", "package": "deb", "arch": "x86_64", "releases_api": "https://api.github.com/repos/barium56/ld-decode-rust/releases"}
```

`package` is one of `windows-setup`, `windows-zip`, `deb`, `appimage`,
`linux-folder`, `macos-folder` and `macos-app`. `ld-decode-update` reads it
to pick the matching file from a release and the way to install it, so the
asset names above are part of the updater's contract: rename them only
together with `Kind::asset_name` in `crates/ld-decode-update/src/package.rs`.

The release feed comes from the repository the workflow runs in, so a fork's
packages update from the fork's releases.

## Release notes

`generate_release_notes.py` writes, in order:

1. **Downloads**: a table of the files actually built (x86_64 and ARM64
   columns, with sizes), plus notes on what each package is, the CPU floor,
   ffmpeg, updating and the checksum file.
2. **Highlights**: `docs/release-notes/<tag>.md` at the tag, when it exists.
3. **What's Changed**: every non-merge commit since the previous tag, grouped
   by its prefix (`decode:`, `fix:`, `cli:`, `ci:`, `docs:` ...), with `[skip
   ci]` markers removed. GitHub's own generator lists merged pull requests only.
4. **New Contributors**, from GitHub's generated notes.
5. The **Full Changelog** compare link.

Test it with `python3 -m unittest scripts/release/test_generate_release_notes.py`
(the Linux x86_64 job runs it too). To preview the notes for a tag locally:

```bash
python3 scripts/release/generate_release_notes.py --repo barium56/ld-decode-rust \
  --tag v0.8.0 --previous-tag v0.7.0 --assets-dir dist --output notes.md
```

## Building packages locally

The packaging scripts take a staged folder that holds `ld-decode`,
`ld-decode-update`, `ld-decode-gui` with its `_internal` folder (`.exe` on
Windows) and the package marker; the DMG script takes the assembled app:

```bash
python3 gui/build_gui.py --dist dist/gui --version 0.8.0   # dist/gui/ld-decode-gui/ (macOS: dist/gui/ld-decode-rust.app)
sh packaging/linux/build-deb.sh 0.8.0 amd64 dist/stage out
sh packaging/linux/build-appimage.sh 0.8.0 x86_64 dist/stage out
bash packaging/macos/build-dmg.sh 0.8.0 arm64 dist/app/ld-decode-rust.app out
iscc /DAppVersion=0.8.0 /DArch=x86_64 /DSourceDir=%CD%\dist\stage /DOutDir=%CD%\out packaging\windows\ld-decode.iss
```

`gui/requirements.txt` pins PyQt6, PyQt6-Qt6, PyInstaller and their
dependencies by SHA-256 for all six targets. To move a version, change the
pins named in its header and run the `uv pip compile` command written there.
Stay on PyQt6 6.11 until PyInstaller bundles the 6.12 Qt frameworks into
working macOS apps.

`build-appimage.sh` downloads appimagetool 1.9.1 and the static type2 runtime
(20251108) and checks both against pinned SHA-256 values; the result needs no
libfuse2 on the user's system. `packaging/icons/make_icons.py` (Pillow)
regenerates the icon files.
