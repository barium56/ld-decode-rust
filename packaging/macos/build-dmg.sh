#!/bin/bash
# Build ld-decode-macos_<version>_<x86_64|arm64>.dmg from the assembled app.
#
#   packaging/macos/build-dmg.sh <version> <arch> <ld-decode-rust.app> <out-dir>
#
# The image holds ld-decode-rust.app (the window, ld-decode-gui, with ld-decode,
# ld-decode-update and the package marker in Contents/MacOS), a link to
# /Applications and a README. ld-decode-update updates the app from this DMG.
# The command-line folder ships separately as ld-decode-macos_<v>_<arch>.tar.gz.
set -euo pipefail
VERSION="$1"; ARCH="$2"; APP="$3"; OUT="$4"
test -x "$APP/Contents/MacOS/ld-decode" || { echo "no ld-decode in $APP" >&2; exit 1; }
test -x "$APP/Contents/MacOS/ld-decode-gui" || { echo "no ld-decode-gui in $APP" >&2; exit 1; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
ROOTDIR="$WORK/dmg"
mkdir -p "$ROOTDIR"
ditto "$APP" "$ROOTDIR/ld-decode-rust.app"
ln -s /Applications "$ROOTDIR/Applications"
cat > "$ROOTDIR/README.txt" <<EOF
ld-decode-rust $VERSION for macOS ($ARCH)

Drag ld-decode-rust.app to Applications and open it: the window picks a
capture, sets the common options and runs ld-decode.

The first start of a downloaded copy may be blocked by Gatekeeper (the app is
ad-hoc signed, not notarised). Open it with right-click > Open, allow it in
System Settings > Privacy & Security, or clear the download flag once:

    xattr -dr com.apple.quarantine /Applications/ld-decode-rust.app

The command-line programs are inside the app:

    /Applications/ld-decode-rust.app/Contents/MacOS/ld-decode --help

(or use ld-decode-macos_${VERSION}_${ARCH}.tar.gz, the same programs as a
plain folder).

.flac/.ldf captures are read through ffmpeg when it is on the PATH, otherwise
with the built-in FLAC decoder.

Updates: Update > Check for Updates in the window, or

    /Applications/ld-decode-rust.app/Contents/MacOS/ld-decode-update

https://github.com/barium56/ld-decode-rust
EOF

mkdir -p "$OUT"
DMG="$OUT/ld-decode-macos_${VERSION}_${ARCH}.dmg"
rm -f "$DMG"
hdiutil create -volname "ld-decode-rust $VERSION" -srcfolder "$ROOTDIR" -ov -format UDZO "$DMG"
hdiutil verify "$DMG"
ls -l "$DMG"
