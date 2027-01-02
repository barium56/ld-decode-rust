#!/bin/bash
# Build ld-decode-macos_<version>_<x86_64|arm64>.dmg from a staged program folder.
#
#   packaging/macos/build-dmg.sh <version> <arch> <stage-dir> <out-dir>
#
# The image holds an "ld-decode-rust" folder (ld-decode, ld-decode-update and
# the package marker) and a README. The same folder ships as the .tar.gz that
# ld-decode-update uses to update it.
set -euo pipefail
VERSION="$1"; ARCH="$2"; STAGE="$3"; OUT="$4"
test -x "$STAGE/ld-decode" || { echo "no ld-decode in $STAGE" >&2; exit 1; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
ROOTDIR="$WORK/dmg"
mkdir -p "$ROOTDIR/ld-decode-rust"
cp -a "$STAGE"/. "$ROOTDIR/ld-decode-rust/"
cat > "$ROOTDIR/README.txt" <<EOF
ld-decode-rust $VERSION for macOS ($ARCH)

ld-decode is a command-line program. Copy the "ld-decode-rust" folder
somewhere permanent (for example your home folder or /Applications), then in
Terminal:

    ~/ld-decode-rust/ld-decode --help

To run it as plain "ld-decode", add the folder to your PATH, e.g. in ~/.zshrc:

    export PATH="\$HOME/ld-decode-rust:\$PATH"

The first start of a downloaded copy may be blocked by Gatekeeper (the
binaries are ad-hoc signed, not notarised). Allow it in System Settings >
Privacy & Security, or clear the download flag once:

    xattr -dr com.apple.quarantine ~/ld-decode-rust

.flac/.ldf captures are read through ffmpeg when it is on the PATH, otherwise
with the built-in FLAC decoder.

Updates: ld-decode-update checks GitHub for a newer release and replaces the
files in this folder:

    ~/ld-decode-rust/ld-decode-update

https://github.com/barium56/ld-decode-rust
EOF

mkdir -p "$OUT"
DMG="$OUT/ld-decode-macos_${VERSION}_${ARCH}.dmg"
rm -f "$DMG"
hdiutil create -volname "ld-decode-rust $VERSION" -srcfolder "$ROOTDIR" -ov -format UDZO "$DMG"
hdiutil verify "$DMG"
ls -l "$DMG"
