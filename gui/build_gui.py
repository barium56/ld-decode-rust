#!/usr/bin/env python3
"""Build ld-decode-gui with PyInstaller, as a folder (nothing to unpack at
start-up).

    python gui/build_gui.py [--dist DIR] [--version X.Y.Z]

Windows, Linux: DIR/ld-decode-gui/ (the program and its _internal folder),
which the release packages put beside ld-decode and ld-decode-update.
macOS: DIR/ld-decode-rust.app; the release adds ld-decode, ld-decode-update
and the package marker to Contents/MacOS and signs the bundle.

Needs the packages in gui/requirements.txt. On Linux the Qt xcb libraries
should be installed (see the release workflow) so PyInstaller collects them.
"""
from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ICONS = ROOT / "packaging" / "icons"
NAME = "ld-decode-gui"
APP_NAME = "ld-decode-rust"
BUNDLE_ID = "io.github.barium56.ld-decode-rust"


def glvnd_libraries() -> list[tuple[str, str]]:
    """libglvnd's GL libraries as (file, soname): Qt6Gui links libEGL/libGL,
    and PyInstaller leaves them out, so the bundle would not start on a
    system without Mesa's GL packages (tape-decode-rust-gui found this)."""
    names = ("libEGL.so.1", "libGL.so.1", "libGLdispatch.so.0", "libGLX.so.0")
    folders: list[str] = []
    for root in ("/usr/lib64", "/lib64", "/usr/lib", "/lib"):
        folders.append(root)
        try:
            folders += [os.path.join(root, e) for e in sorted(os.listdir(root))
                        if os.path.isdir(os.path.join(root, e)) and not os.path.islink(os.path.join(root, e))]
        except OSError:
            pass
    found: list[tuple[str, str]] = []
    for soname in names:
        for folder in folders:
            candidate = os.path.join(folder, soname)
            if os.path.exists(candidate):
                found.append((os.path.realpath(candidate), soname))
                break
    return found


def trim_qt(folder: Path) -> None:
    """Remove the parts of PyQt6's Qt that the window never loads: Qt's own
    translations (it installs no QTranslator; it is English only) and the PDF
    image plugin with Qt Pdf, which only that plugin uses (about 12 MB).

    On Linux also the GTK3 platform theme: it needs the system's GTK3, which
    is not bundled (a system without it reports missing libraries), and where
    GTK3 is present it would load it beside the bundle's older GLib. The
    window draws its own palette and uses Qt's file dialog."""
    qt = folder / "_internal" / "PyQt6" / "Qt6"
    if not qt.is_dir():
        raise SystemExit(f"no Qt in {qt}")
    doomed = [qt / "translations"]
    doomed += list((qt / "plugins" / "imageformats").glob("*qpdf*"))
    doomed += list(qt.glob("lib/libQt6Pdf.so*")) + list(qt.glob("bin/Qt6Pdf.dll"))
    doomed += list((qt / "plugins" / "platformthemes").glob("libqgtk3.so"))
    for path in doomed:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
        else:
            continue
        print(f"removed {path.relative_to(folder)}")
    # PyInstaller also links each Qt library at the top of _internal (Linux);
    # drop the links whose library went above.
    for link in (folder / "_internal").iterdir():
        if link.is_symlink() and not link.exists():
            link.unlink()
            print(f"removed dangling link {link.relative_to(folder)}")


def macos_icon(work: Path) -> Path:
    icns = work / f"{APP_NAME}.icns"
    subprocess.check_call(["iconutil", "-c", "icns", str(ICONS / f"{APP_NAME}.iconset"), "-o", str(icns)])
    return icns


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dist", default=str(ROOT / "dist" / "gui"))
    parser.add_argument("--version", default="0.0.0")
    options = parser.parse_args()
    dist = Path(options.dist).resolve()
    work = ROOT / "build" / "gui"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    args = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir", "--windowed",
        "--name", NAME, "--distpath", str(dist), "--workpath", str(work / "pyinstaller"),
        "--specpath", str(work), "--paths", str(ROOT / "gui"),
        "--add-data", f"{ICONS / f'{APP_NAME}.png'}{os.pathsep}icons",
        "--exclude-module", "tkinter",
    ]
    if sys.platform == "win32":
        args += ["--icon", str(ICONS / f"{APP_NAME}.ico"),
                 "--add-data", f"{ICONS / f'{APP_NAME}.ico'}{os.pathsep}icons"]
    elif sys.platform == "darwin":
        args += ["--icon", str(macos_icon(work)), "--osx-bundle-identifier", BUNDLE_ID]
    else:
        # Python and several collected libraries come with their symbol
        # tables (libpython alone is about 29 MB of the bundle).
        args.append("--strip")
        staging = Path(tempfile.mkdtemp(prefix="ld-decode-gui-gl-", dir=work))
        libraries = glvnd_libraries()
        if not libraries:
            print("warning: no libglvnd libraries found; the bundle needs the system's GL", file=sys.stderr)
        for real, soname in libraries:
            shutil.copy2(real, staging / soname)
            print(f"bundling {real} as {soname}")
            args += ["--add-binary", f"{staging / soname}{os.pathsep}."]
    args.append(str(ROOT / "gui" / "ld_decode_gui.py"))
    print(" ".join(args), flush=True)
    subprocess.check_call(args, cwd=ROOT)

    if sys.platform == "darwin":
        built = dist / f"{NAME}.app"
        app = dist / f"{APP_NAME}.app"
        if app.exists():
            shutil.rmtree(app)
        built.rename(app)
        plist_path = app / "Contents" / "Info.plist"
        with open(plist_path, "rb") as handle:
            plist = plistlib.load(handle)
        plist.update({
            "CFBundleName": APP_NAME,
            "CFBundleDisplayName": APP_NAME,
            "CFBundleShortVersionString": options.version,
            "CFBundleVersion": options.version,
            "NSHighResolutionCapable": True,
            "NSHumanReadableCopyright": "GPL-3.0-or-later",
        })
        with open(plist_path, "wb") as handle:
            plistlib.dump(plist, handle)
        # The plist edit breaks PyInstaller's ad-hoc signature; the release signs
        # again after adding the decoder, this keeps a local build runnable.
        subprocess.check_call(["codesign", "--force", "--deep", "--sign", "-", str(app)])
        shutil.rmtree(dist / NAME, ignore_errors=True)
        print(f"built {app}")
    else:
        trim_qt(dist / NAME)
        print(f"built {dist / NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
