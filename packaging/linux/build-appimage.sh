#!/bin/sh
# Build ld-decode-linux_<version>_<x86_64|arm64>.AppImage from a staged program
# folder (ld-decode, ld-decode-update, ld-decode-gui and its _internal folder).
# Started with no arguments the AppImage opens the window (see AppRun).
#
#   packaging/linux/build-appimage.sh <version> <x86_64|arm64> <stage-dir> <out-dir>
#
# appimagetool and the static type2 runtime are fetched at pinned versions and
# checked against their SHA-256 (APPIMAGE_TOOLS_DIR keeps them between runs).
# The static runtime only needs fusermount/fusermount3, not libfuse2, which
# current Ubuntu, Debian, Fedora, openSUSE and Arch no longer install.
set -eu
VERSION="$1"; ARCH="$2"; STAGE="$3"; OUT="$4"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
test -x "$STAGE/ld-decode" || { echo "no ld-decode in $STAGE" >&2; exit 1; }

TOOL_VERSION=1.9.1
RUNTIME_VERSION=20251108
case "$ARCH" in
  x86_64)
    MACHINE=x86_64
    TOOL_SHA=ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0
    RUNTIME_SHA=2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d
    ;;
  arm64)
    MACHINE=aarch64
    TOOL_SHA=f0837e7448a0c1e4e650a93bb3e85802546e60654ef287576f46c71c126a9158
    RUNTIME_SHA=00cbdfcf917cc6c0ff6d3347d59e0ca1f7f45a6df1a428a0d6d8a78664d87444
    ;;
  *) echo "unknown arch $ARCH" >&2; exit 1 ;;
esac

TOOLS="${APPIMAGE_TOOLS_DIR:-$(mktemp -d)}"
mkdir -p "$TOOLS"
fetch() {
  url="$1"; sha="$2"; dest="$3"
  if [ -f "$dest" ] && printf '%s  %s\n' "$sha" "$dest" | sha256sum -c - >/dev/null 2>&1; then
    return 0
  fi
  curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors -o "$dest.part" "$url"
  printf '%s  %s\n' "$sha" "$dest.part" | sha256sum -c -
  mv "$dest.part" "$dest"
}
fetch "https://github.com/AppImage/appimagetool/releases/download/${TOOL_VERSION}/appimagetool-${MACHINE}.AppImage" \
  "$TOOL_SHA" "$TOOLS/appimagetool-${MACHINE}.AppImage"
fetch "https://github.com/AppImage/type2-runtime/releases/download/${RUNTIME_VERSION}/runtime-${MACHINE}" \
  "$RUNTIME_SHA" "$TOOLS/runtime-${MACHINE}"
chmod +x "$TOOLS/appimagetool-${MACHINE}.AppImage"
# Unpacked, so it runs without FUSE (containers, CI).
if [ ! -x "$TOOLS/appimagetool-${MACHINE}/AppRun" ]; then
  rm -rf "$TOOLS/squashfs-root" "$TOOLS/appimagetool-${MACHINE}"
  (cd "$TOOLS" && "./appimagetool-${MACHINE}.AppImage" --appimage-extract >/dev/null)
  mv "$TOOLS/squashfs-root" "$TOOLS/appimagetool-${MACHINE}"
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
APPDIR="$WORK/AppDir"
LIB="$APPDIR/usr/lib/ld-decode-rust"
install -d "$LIB" "$APPDIR/usr/bin" "$APPDIR/usr/share/applications" "$APPDIR/usr/share/icons/hicolor/256x256/apps"
cp -a "$STAGE"/. "$LIB"/
rm -f "$LIB/ld-decode-package.json"
printf '{"version": "%s", "package": "appimage", "arch": "%s", "releases_api": "%s"}\n' \
  "$VERSION" "$ARCH" "${RELEASES_API:-https://api.github.com/repos/barium56/ld-decode-rust/releases}" \
  > "$LIB/ld-decode-package.json"
for tool in ld-decode ld-decode-update ld-decode-gui; do
  [ -e "$LIB/$tool" ] || continue
  ln -s "../lib/ld-decode-rust/$tool" "$APPDIR/usr/bin/$tool"
done

install -m755 "$ROOT/packaging/linux/AppRun" "$APPDIR/AppRun"
DESKTOP=ld-decode-rust.desktop
install -m644 "$ROOT/packaging/linux/$DESKTOP" "$APPDIR/usr/share/applications/$DESKTOP"
ln -s "usr/share/applications/$DESKTOP" "$APPDIR/$DESKTOP"
install -m644 "$ROOT/packaging/icons/ld-decode-rust.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/ld-decode-rust.png"
ln -s usr/share/icons/hicolor/256x256/apps/ld-decode-rust.png "$APPDIR/ld-decode-rust.png"
ln -s ld-decode-rust.png "$APPDIR/.DirIcon"

mkdir -p "$OUT"
IMAGE="$OUT/ld-decode-linux_${VERSION}_${ARCH}.AppImage"
rm -f "$IMAGE"
env -u SOURCE_DATE_EPOCH ARCH="$MACHINE" "$TOOLS/appimagetool-${MACHINE}/AppRun" --no-appstream \
  --runtime-file "$TOOLS/runtime-${MACHINE}" "$APPDIR" "$IMAGE"
chmod 755 "$IMAGE"

# The first megabyte is the runtime: the libfuse2 one names libfuse.so.2.
if head -c 1048576 "$IMAGE" | grep -aq 'libfuse\.so\.2'; then
  echo "the AppImage carries the libfuse2 runtime, not the static type2 runtime" >&2
  exit 1
fi
ls -l "$IMAGE"
