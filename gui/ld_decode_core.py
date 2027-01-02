"""What the GUI does without Qt: finding the programs, building the ld-decode
command line, estimating how long a capture is, following a decode's progress
and reading the updater's JSON."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

APP_NAME = "ld-decode-rust"
GUI_NAME = "ld-decode-gui"
ORGANIZATION = "ld-decode-rust"
PROJECT_URL = "https://github.com/barium56/ld-decode-rust"
EXE = ".exe" if os.name == "nt" else ""
MARKER_NAME = "ld-decode-package.json"

# Environment overrides (tests, trials, unusual installs).
DECODER_ENV = "LD_DECODE_BIN"
UPDATER_ENV = "LD_DECODE_UPDATE_BIN"
NO_CHECK_ENV = "LD_DECODE_GUI_NO_UPDATE_CHECK"
SETTINGS_DIR_ENV = "LD_DECODE_GUI_SETTINGS_DIR"
GRAB_DIR_ENV = "LD_DECODE_GUI_GRAB_DIR"
NOTES_FILE_ENV = "LD_DECODE_GUI_NOTES_FILE"

# The inputs ld-decode reads (its --format values).
INPUT_SUFFIXES = (".ldf", ".lds", ".flac", ".s16", ".r16", ".r8", ".s8", ".rf", ".r30")

SYSTEMS = ("NTSC", "PAL", "NTSC-J")
FRAME_RATE = {"PAL": 25.0, "NTSC": 30000 / 1001, "NTSC-J": 30000 / 1001}
DEFAULT_SAMPLE_RATE = 40_000_000.0


def frozen() -> bool:
    """True in a PyInstaller build."""
    return bool(getattr(sys, "frozen", False))


def program_dir() -> Path:
    """The folder of the GUI program: in a package, the folder that also holds
    ld-decode, ld-decode-update and the package marker."""
    if frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def bundle_dir() -> Optional[Path]:
    """The frozen bundle's private files (PyInstaller's `_internal`), None
    when running from source."""
    meipass = getattr(sys, "_MEIPASS", "")
    return Path(meipass) if meipass else None


def resource_dir() -> Path:
    """Where the icons are: bundled by PyInstaller, or packaging/icons in a
    source checkout."""
    bundle = bundle_dir()
    if bundle is not None:
        return bundle / "icons"
    return Path(__file__).resolve().parent.parent / "packaging" / "icons"


# What isolate_qt_environment replaced, to give programs started from the GUI
# the host's own values back.
_host_environment: dict[str, Optional[str]] = {}


def isolate_qt_environment() -> None:
    """Make a frozen GUI's Qt load only its own libraries and plugins (from
    tape-decode's launcher, where a host QT_PLUGIN_PATH and a Qt6Core.dll
    beside the program broke the bundle). Must run before PyQt6 is imported.
    Does nothing when running from source."""
    bundle = bundle_dir()
    if bundle is None or _host_environment:
        return
    qt_root = bundle / "PyQt6" / "Qt6"
    plugins = qt_root / "plugins"
    replacements: dict[str, Optional[str]] = {
        "QT_PLUGIN_PATH": str(plugins),
        "QT_QPA_PLATFORM_PLUGIN_PATH": str(plugins / "platforms"),
        "QT_STYLE_OVERRIDE": None,
    }
    for name, value in replacements.items():
        _host_environment[name] = os.environ.get(name)
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    if os.name == "nt":
        import ctypes

        qt_bin = qt_root / "bin"
        os.environ["PATH"] = f"{qt_bin}{os.pathsep}{os.environ.get('PATH', '')}"
        for module in ("Qt6Core", "Qt6Gui", "Qt6Widgets"):
            dll = qt_bin / f"{module}.dll"
            if dll.is_file():
                ctypes.WinDLL(str(dll))


def _inside(entry: str, folder: Path) -> bool:
    if not entry:
        return False
    try:
        Path(entry).resolve().relative_to(folder.resolve())
    except (OSError, ValueError):
        return False
    return True


def child_environment(extra: Optional[dict[str, str]] = None) -> dict[str, str]:
    """The environment for programs the GUI starts (ld-decode, the updater and,
    through it, the updated GUI): the host's own, without what the frozen
    bundle set up for itself. `_PYI_*` bootloader state in particular would
    make a relaunched GUI take itself for a part of this one."""
    env = dict(os.environ)
    for name, value in _host_environment.items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    env.pop("RESOURCE_NAME", None)
    bundle = bundle_dir()
    if bundle is not None:
        original = env.pop("LD_LIBRARY_PATH_ORIG", None)
        if original is not None:
            env["LD_LIBRARY_PATH"] = original
        for name in list(env):
            if name.startswith("_PYI_"):
                del env[name]
                continue
            entries = env[name].split(os.pathsep)
            kept = [entry for entry in entries if not _inside(entry, bundle)]
            if len(kept) == len(entries):
                continue
            if kept:
                env[name] = os.pathsep.join(kept)
            else:
                del env[name]
    # Windows PowerShell's own modules (Expand-Archive, used by the update
    # helper) break under a PowerShell 7 PSModulePath.
    if os.name == "nt":
        for name in list(env):
            if name.lower() == "psmodulepath":
                del env[name]
    if extra:
        env.update(extra)
    return env


class host_dll_search_path:
    """Start child processes with the host's DLL search path: the frozen
    bootloader adds the bundle to it on Windows, and children inherit it."""

    def __enter__(self) -> "host_dll_search_path":
        self._active = os.name == "nt" and bundle_dir() is not None
        if self._active:
            import ctypes

            ctypes.windll.kernel32.SetDllDirectoryW(None)
        return self

    def __exit__(self, *exc) -> None:
        if self._active:
            import ctypes

            ctypes.windll.kernel32.SetDllDirectoryW(str(bundle_dir()))


def find_program(name: str, env: str, here: Optional[Path] = None) -> Optional[Path]:
    """`name` (ld-decode, ld-decode-update): the environment override, the
    program folder, a cargo build of this checkout, then PATH."""
    override = os.environ.get(env, "").strip()
    if override:
        return Path(override)
    exe = name + EXE
    here = here or program_dir()
    candidates = [here / exe]
    if not frozen():
        target = here.parent / "target"
        candidates.append(target / "release" / exe)
        candidates.extend(sorted(target.glob(f"*/release/{exe}")))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    found = shutil.which(name)
    return Path(found) if found else None


@dataclass
class PackageInfo:
    """This copy, from the package marker beside the programs."""

    version: Optional[str] = None
    package: Optional[str] = None

    def describe(self) -> str:
        if self.version:
            return f"{APP_NAME} {self.version}"
        return f"{APP_NAME} (development build)"


def read_marker(folder: Optional[Path] = None) -> PackageInfo:
    path = (folder or program_dir()) / MARKER_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return PackageInfo()
    version = str(data.get("version") or "").strip().lstrip("vV") or None
    package = str(data.get("package") or "").strip() or None
    return PackageInfo(version, package)


# ---------------------------------------------------------------------------
# The command line


@dataclass
class DecodeOptions:
    input: str = ""
    output: str = ""
    system: str = "NTSC"
    tbc: bool = False  # TBC (16-bit) rather than CVBS
    threads: int = 0
    start: float = 0.0
    length: int = 0
    no_efm: bool = False
    no_analog_audio: bool = False
    ac3: bool = False
    ignore_leadout: bool = False
    extra: str = ""

    def writes_tbc(self) -> bool:
        """Whether ld-decode will write TBC: the chosen format, unless --tbc
        or --cvbs is typed in the extra options (the last one wins, as in
        ld-decode)."""
        try:
            typed = [part for part in split_extra(self.extra) if part in ("--tbc", "--cvbs")]
        except ValueError:
            typed = []
        return typed[-1] == "--tbc" if typed else self.tbc


# The window passes no --cvbs-encoding: CVBS is what ld-decode writes by
# default. That is 10-bit codes for every system, stored as they are for PAL
# (CVBS_U10_4FSC: pilot bursts need the headroom above 1023) and times 64
# for NTSC and NTSC-J (CVBS_U16_4FSC). Both are 16-bit words, so the file
# size and the progress do not depend on it.
def cvbs_label(system: str) -> str:
    return "CVBS (10-bit)" if system == "PAL" else "CVBS (16-bit)"


def split_extra(text: str) -> list[str]:
    """Extra options typed by the user, split like a shell would. On Windows
    backslashes stay (paths); quotes still group. Raises ValueError on an
    unclosed quote."""
    if os.name != "nt":
        return shlex.split(text)
    parts = []
    for part in shlex.split(text, posix=False):
        if len(part) >= 2 and part[0] == part[-1] and part[0] in "\"'":
            part = part[1:-1]
        parts.append(part)
    return parts


def number_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def build_arguments(options: DecodeOptions) -> list[str]:
    """ld-decode's arguments for these options (the program not included).
    Raises ValueError when the extra options cannot be split."""
    extra = split_extra(options.extra)
    args: list[str] = []
    if options.system == "PAL":
        args.append("--PAL")
    elif options.system == "NTSC-J":
        args.append("--NTSCJ")
    else:
        args.append("--NTSC")
    # What is typed wins: ld-decode refuses --tbc twice, and a typed --tbc or
    # --cvbs decides the format.
    if options.tbc and not any(part in ("--tbc", "--cvbs") for part in extra):
        args.append("--tbc")
    if options.threads > 0:
        args += ["--threads", str(options.threads)]
    if options.start > 0:
        args += ["--start", number_text(options.start)]
    if options.length > 0:
        args += ["--length", str(options.length)]
    if options.no_efm:
        args.append("--noEFM")
    if options.no_analog_audio:
        args.append("--disable_analog_audio")
    if options.ac3 and options.system != "PAL":
        args.append("--AC3")
    if options.ignore_leadout:
        args.append("--ignoreleadout")
    args += extra
    args += [options.input, options.output]
    return args


def shown_command(program: str, args: Iterable[str]) -> str:
    """The command as it would be typed in this system's terminal."""
    full = [program, *args]
    if os.name == "nt":
        return subprocess.list2cmdline(full)
    return shlex.join(full)


def default_output(input_path: str) -> str:
    """The output base for a capture: same folder, same name, no extension."""
    if not input_path:
        return ""
    path = Path(input_path)
    if path.suffix.lower() in INPUT_SUFFIXES:
        path = path.with_suffix("")
    return str(path)


def output_files(output_base: str, tbc: bool) -> list[Path]:
    """The main files a decode writes for this base (the ones it overwrites)."""
    if tbc:
        suffixes = (".tbc", ".tbc.db", ".pcm", ".efm", ".log")
    else:
        suffixes = (".cvbs", ".meta", ".wav", ".log")
    return [Path(output_base + suffix) for suffix in suffixes]


def existing_outputs(output_base: str, tbc: bool) -> list[Path]:
    return [p for p in output_files(output_base, tbc) if p.exists()]


# ---------------------------------------------------------------------------
# Capture length


def _flac_streaminfo(block: bytes) -> tuple[Optional[int], Optional[float]]:
    """(total samples, sample rate) from a 34-byte STREAMINFO block."""
    if len(block) < 18:
        return None, None
    packed = int.from_bytes(block[10:18], "big")
    rate = packed >> 44
    total = packed & ((1 << 36) - 1)
    return (total or None), (float(rate) or None)


def _flac_rate_hz(rate: Optional[float]) -> float:
    """ld-decode stores RF captures in FLAC with the rate in kHz (40000 for
    40 MHz); the decoder reads it that way, so the GUI does too."""
    if not rate:
        return DEFAULT_SAMPLE_RATE
    return rate * 1000.0 if rate < 1_000_000 else rate


def _ogg_last_granule(handle, size: int) -> Optional[int]:
    """The granule position of an Ogg stream's last page: its sample count."""
    tail = min(size, 1 << 17)
    handle.seek(size - tail)
    data = handle.read(tail)
    at = data.rfind(b"OggS")
    while at >= 0:
        if at + 14 <= len(data):
            granule = struct.unpack_from("<q", data, at + 6)[0]
            if granule > 0:
                return granule
        at = data.rfind(b"OggS", 0, at)
    return None


RAW_BYTES_PER_SAMPLE = {".s16": 2.0, ".r16": 2.0, ".r8": 1.0, ".s8": 1.0, ".lds": 1.25}


def capture_samples(path: str) -> tuple[Optional[int], float]:
    """(samples in the capture or None when unknown, sample rate in Hz)."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as handle:
            head = handle.read(128)
            if head[:4] == b"fLaC":
                total, rate = _flac_streaminfo(head[8:42])
                return total, _flac_rate_hz(rate)
            if head[:4] == b"OggS" and head[28:33] == b"\x7fFLAC" and head[37:41] == b"fLaC":
                _, rate = _flac_streaminfo(head[45:79])
                return _ogg_last_granule(handle, size), _flac_rate_hz(rate)
    except OSError:
        return None, DEFAULT_SAMPLE_RATE
    per_sample = RAW_BYTES_PER_SAMPLE.get(Path(path).suffix.lower())
    if per_sample:
        return int(size / per_sample), DEFAULT_SAMPLE_RATE
    return None, DEFAULT_SAMPLE_RATE


def expected_frames(path: str, system: str, start: float = 0.0, length: int = 0) -> Optional[float]:
    """How many frames a decode of `path` writes at most, None when unknown."""
    samples, rate = capture_samples(path)
    whole: Optional[float] = None
    if samples:
        whole = max(0.0, samples / (rate / FRAME_RATE.get(system, 25.0)) - start)
    if length > 0:
        return float(length) if whole is None else min(whole, float(length))
    return whole


# ---------------------------------------------------------------------------
# Progress of a running decode

# Bytes per field or frame of the picture file (16-bit samples): .tbc per field
# (PAL 1135 x 313, NTSC 910 x 263), .cvbs per 4fSC frame (PAL 709 379 samples,
# NTSC 910 x 525). Checked against real outputs of both systems.
TBC_FIELD_BYTES = {"PAL": 1135 * 313 * 2, "NTSC": 910 * 263 * 2}
CVBS_FRAME_BYTES = {"PAL": 709379 * 2, "NTSC": 910 * 525 * 2}

RATE_WINDOW = 6.0
RATE_SHORTEST = 2.0


def clock_text(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


class DecodeProgress:
    """How far a running decode is. ld-decode logs nothing while it decodes,
    so the frame count comes from the size of the picture file it writes
    (`.tbc` or `.cvbs`) and the rate from how fast that grows; ld-decode's
    "Decode finished" line gives the totals at the end."""

    def __init__(self, output_base: str, tbc: bool, system: str, expected: Optional[float] = None) -> None:
        self.file = Path(output_base + (".tbc" if tbc else ".cvbs"))
        self.tbc = tbc
        self.system = "PAL" if system == "PAL" else "NTSC"
        self.expected = expected if expected and expected > 0 else None
        self.frames: Optional[float] = None
        self.rate: Optional[float] = None
        self.finished = ""
        self._polled: list[tuple[float, float]] = []

    def line(self, text: str) -> None:
        if "System PAL" in text:
            self.system = "PAL"
        elif "System NTSC" in text:
            self.system = "NTSC"
        marker = "Decode finished: "
        at = text.find(marker)
        if at >= 0:
            self.finished = text[at + len(marker):].strip()

    def poll(self, running_time: float) -> None:
        try:
            size = self.file.stat().st_size
        except OSError:
            return
        if self.tbc:
            frames = size / TBC_FIELD_BYTES[self.system] / 2
        else:
            frames = size / CVBS_FRAME_BYTES[self.system]
        self.frames = frames
        self._polled.append((running_time, frames))
        while len(self._polled) > 2 and running_time - self._polled[1][0] >= RATE_WINDOW:
            self._polled.pop(0)
        first_time, first_frames = self._polled[0]
        if running_time - first_time >= RATE_SHORTEST:
            self.rate = (frames - first_frames) / (running_time - first_time)

    def fraction(self) -> Optional[float]:
        if self.expected is None or self.frames is None:
            return None
        return max(0.0, min(1.0, self.frames / self.expected))

    def text(self) -> str:
        """The progress in words, "" while nothing is known."""
        if self.finished:
            return self.finished
        if self.frames is None:
            return ""
        parts = [f"{int(self.frames)} frames"]
        if self.rate is not None:
            parts.append(f"{self.rate:.1f} FPS")
        fraction = self.fraction()
        if fraction is not None:
            parts.append(f"{fraction * 100:.0f} %")
            if self.rate and self.rate > 0.05 and self.expected:
                parts.append(f"{clock_text((self.expected - self.frames) / self.rate)} left")
        return ", ".join(parts)


# ---------------------------------------------------------------------------
# The updater (ld-decode-update)


def parse_json_lines(text: str) -> list[dict]:
    """The JSON objects in the updater's output, one per line; other lines
    are skipped."""
    found = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                found.append(value)
    return found


def size_text(size: int) -> str:
    if size >= 1 << 30:
        return f"{size / (1 << 30):.1f} GB"
    if size >= 1 << 20:
        return f"{size / (1 << 20):.1f} MB"
    if size >= 1 << 10:
        return f"{size / (1 << 10):.0f} KB"
    return f"{size} bytes"


def relaunch_command(info: dict, gui_program: Optional[str] = None) -> list[str]:
    """How to start the updated GUI, for `ld-decode-update install --relaunch`."""
    package = info.get("package")
    if package == "appimage":
        return [os.environ.get("APPIMAGE") or str(info.get("target") or "")]
    if package == "macos-app":
        return ["/usr/bin/open", "-n", str(info.get("target") or "")]
    if gui_program:
        return [gui_program]
    if frozen():
        return [sys.executable]
    return [sys.executable, str(Path(__file__).resolve().with_name("ld_decode_gui.py"))]


def released_text(published_at: Optional[str]) -> str:
    """The release date ("2026-12-30") from the API's timestamp, "" if none."""
    if not published_at or len(published_at) < 10:
        return ""
    return published_at[:10]
