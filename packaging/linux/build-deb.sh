#!/bin/sh
# Build ld-decode-linux_<version>_<amd64|arm64>.deb from a staged program folder.
#
#   packaging/linux/build-deb.sh <version> <deb-arch> <stage-dir> <out-dir>
#
# <stage-dir> holds ld-decode, ld-decode-update and the window, ld-decode-gui
# (with its _internal folder). The package installs them to
# /usr/lib/ld-decode-rust with /usr/bin symlinks, a menu entry for the window,
# and a package marker that tells ld-decode-update to update through the .deb.
set -eu
VERSION="$1"; ARCH="$2"; STAGE="$3"; OUT="$4"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
test -x "$STAGE/ld-decode" || { echo "no ld-decode in $STAGE" >&2; exit 1; }
test -x "$STAGE/ld-decode-update" || { echo "no ld-decode-update in $STAGE" >&2; exit 1; }
case "$ARCH" in amd64) REL_ARCH=x86_64 ;; arm64) REL_ARCH=arm64 ;; *) echo "unknown arch $ARCH" >&2; exit 1 ;; esac

# Debian versions must start with a digit; a dev build (git describe) gets 0~.
case "$VERSION" in
  [0-9]*) DEBVER="$(printf '%s' "$VERSION" | tr '-' '+')" ;;
  *) DEBVER="0~$(printf '%s' "$VERSION" | tr '-' '.')" ;;
esac

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
PKG="$WORK/ld-decode-rust_${DEBVER}_${ARCH}"
LIB="$PKG/usr/lib/ld-decode-rust"
install -dm755 "$LIB" "$PKG/usr/bin" "$PKG/usr/share/doc/ld-decode-rust"
cp -a "$STAGE"/. "$LIB"/
rm -f "$LIB/ld-decode-package.json"
printf '{"version": "%s", "package": "deb", "arch": "%s", "releases_api": "%s"}\n' \
  "$VERSION" "$REL_ARCH" "${RELEASES_API:-https://api.github.com/repos/barium56/ld-decode-rust/releases}" \
  > "$LIB/ld-decode-package.json"
chmod -R u=rwX,go=rX "$LIB"
for tool in ld-decode ld-decode-update ld-decode-gui; do
  [ -e "$LIB/$tool" ] || continue
  ln -s "../lib/ld-decode-rust/$tool" "$PKG/usr/bin/$tool"
done
install -Dm644 "$ROOT/packaging/icons/ld-decode-rust.png" \
  "$PKG/usr/share/icons/hicolor/256x256/apps/ld-decode-rust.png"
if [ -x "$LIB/ld-decode-gui" ]; then
  install -Dm644 "$ROOT/packaging/linux/ld-decode-rust.desktop" \
    "$PKG/usr/share/applications/ld-decode-rust.desktop"
  sed -i 's#^Exec=.*#Exec=/usr/bin/ld-decode-gui %f#' "$PKG/usr/share/applications/ld-decode-rust.desktop"
fi
install -m644 "$ROOT/README.md" "$PKG/usr/share/doc/ld-decode-rust/README.md"
cat > "$PKG/usr/share/doc/ld-decode-rust/copyright" <<'EOF'
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: ld-decode-rust
Source: https://github.com/barium56/ld-decode-rust

Files: *
License: GPL-3.0-or-later
 A Rust port of ld-decode (https://github.com/happycube/ld-decode), under the
 same licence. On Debian systems the full text of the GNU General Public
 License version 3 is in /usr/share/common-licenses/GPL-3.
EOF

# The glibc the package needs: the newest symbol version any of its ELF files
# (the programs, and the GUI's bundled Python and Qt) asks for.
GLIBC="$(find "$LIB" -type f \( -perm -u+x -o -name '*.so*' \) -exec sh -c \
    'head -c 4 "$1" | grep -q "ELF" && objdump -T "$1" 2>/dev/null' _ {} \; \
  | grep -o 'GLIBC_[0-9][0-9.]*' | sed 's/GLIBC_//' | sort -Vu | tail -1)"
DEPENDS="libgcc-s1, libstdc++6"
[ -n "$GLIBC" ] && DEPENDS="libc6 (>= $GLIBC), $DEPENDS"
SIZE="$(du -sk "$PKG/usr" | cut -f1)"

install -dm755 "$PKG/DEBIAN"
cat > "$PKG/DEBIAN/control" <<EOF
Package: ld-decode-rust
Version: $DEBVER
Section: video
Priority: optional
Architecture: $ARCH
Installed-Size: $SIZE
Depends: $DEPENDS
Recommends: ffmpeg
Maintainer: ld-decode-rust <noreply@github.com>
Homepage: https://github.com/barium56/ld-decode-rust
Description: LaserDisc RF decoder (Rust port of ld-decode 8.0)
 ld-decode decodes LaserDisc RF captures (Domesday Duplicator and similar) to
 CVBS or TBC files, byte-identical to the Python ld-decode 8.0 reference.
 ld-decode-gui is a window for it: pick a capture, set the common options and
 follow the decode. ld-decode-update checks GitHub for new releases and
 installs them.
EOF
cat > "$PKG/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if [ -d /usr/share/applications ] && command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t /usr/share/icons/hicolor || true
fi
exit 0
EOF
chmod 755 "$PKG/DEBIAN/postinst"

mkdir -p "$OUT"
DEB="$OUT/ld-decode-linux_${VERSION}_${ARCH}.deb"
dpkg-deb --build --root-owner-group -Zxz "$PKG" "$DEB"
dpkg-deb --info "$DEB"
dpkg-deb --contents "$DEB"
