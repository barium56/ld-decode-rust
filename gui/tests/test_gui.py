"""Tests of ld-decode-gui. The Qt parts run off screen.

    python -m unittest discover -s gui/tests -v

- The update tests drive the real ld-decode-update (a cargo build of this
  checkout, LD_DECODE_UPDATE_BIN or PATH) against a local file:// release
  feed; they are skipped without it.
- The decode test runs the real ld-decode on LD_DECODE_GUI_TEST_CAPTURE
  (system from LD_DECODE_GUI_TEST_SYSTEM, PAL by default); skipped without it.
- LD_DECODE_GUI_GRAB_DIR saves update-dialog.png there;
  LD_DECODE_GUI_NOTES_FILE renders those notes (markdown as ld-decode-update
  prepares it) in that picture.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["LD_DECODE_GUI_NO_UPDATE_CHECK"] = "1"
if os.name == "nt":
    # Off screen Qt draws every glyph as a box on Windows without this.
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

import ld_decode_core as core  # noqa: E402

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QDialog  # noqa: E402

APP = QApplication.instance() or QApplication([])

import ld_decode_gui as gui  # noqa: E402
from ld_decode_log import IDLE, PAUSED, RUNNING, LogPanel  # noqa: E402


def host_arch() -> str:
    machine = platform.machine().lower()
    return "arm64" if machine in ("arm64", "aarch64") else "x86_64"


def wait_until(condition, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        QTest.qWait(50)
    return condition()


def streaminfo(total: int, rate: int) -> bytes:
    packed = (rate << 44) | (0 << 41) | (15 << 36) | total
    return b"\x10\x00\x10\x00" + b"\x00" * 6 + packed.to_bytes(8, "big") + b"\x00" * 16


def native_flac(total: int, rate: int = 40000) -> bytes:
    return b"fLaC" + bytes([0x80, 0, 0, 34]) + streaminfo(total, rate) + b"\x00" * 64


def ogg_flac(total: int, rate: int = 40000) -> bytes:
    """An Ogg FLAC file as ld-compress writes them: the STREAMINFO in the
    first page (total 0, the encoder streamed), the length in the granule
    position of the last page."""
    packet = b"\x7fFLAC\x01\x00\x00\x01fLaC" + bytes([0x80, 0, 0, 34]) + streaminfo(0, rate)
    first = b"OggS\x00\x02" + (0).to_bytes(8, "little") + b"\x01\x00\x00\x00" + b"\x00" * 8
    first += bytes([1, len(packet)]) + packet
    middle = b"OggS\x00\x00" + (4096).to_bytes(8, "little") + b"\x00" * 12 + bytes([1, 4]) + b"data"
    last = b"OggS\x00\x04" + total.to_bytes(8, "little") + b"\x00" * 12 + bytes([1, 0])
    return first + b"\x11" * 5000 + middle + b"\x22" * 5000 + last


class CommandLine(unittest.TestCase):
    def test_defaults(self):
        options = core.DecodeOptions(input="a.ldf", output="a")
        self.assertEqual(core.build_arguments(options), ["--NTSC", "a.ldf", "a"])

    def test_every_option(self):
        options = core.DecodeOptions(
            input="in.ldf", output="out", system="NTSC-J", tbc=True, threads=6, start=12.5, length=300,
            no_efm=True, no_analog_audio=True, ac3=True, ignore_leadout=True, extra="--MTF 0.5")
        self.assertEqual(core.build_arguments(options), [
            "--NTSCJ", "--tbc", "--threads", "6", "--start", "12.5", "--length", "300", "--noEFM",
            "--disable_analog_audio", "--AC3", "--ignoreleadout", "--MTF", "0.5", "in.ldf", "out"])

    def test_formats(self):
        for system, flag in (("NTSC", "--NTSC"), ("PAL", "--PAL"), ("NTSC-J", "--NTSCJ")):
            cvbs = core.DecodeOptions(input="i", output="o", system=system)
            self.assertEqual(core.build_arguments(cvbs), [flag, "i", "o"])
            tbc = core.DecodeOptions(input="i", output="o", system=system, tbc=True)
            self.assertEqual(core.build_arguments(tbc), [flag, "--tbc", "i", "o"])

    def test_typed_options_win(self):
        typed_tbc = core.DecodeOptions(input="i", output="o", extra="--tbc")
        self.assertTrue(typed_tbc.writes_tbc())
        self.assertEqual(core.build_arguments(typed_tbc), ["--NTSC", "--tbc", "i", "o"])
        twice = core.DecodeOptions(input="i", output="o", tbc=True, extra="--tbc")
        self.assertEqual(core.build_arguments(twice), ["--NTSC", "--tbc", "i", "o"])
        back = core.DecodeOptions(input="i", output="o", tbc=True, extra="--cvbs")
        self.assertFalse(back.writes_tbc())
        self.assertEqual(core.build_arguments(back), ["--NTSC", "--cvbs", "i", "o"])
        typed = core.DecodeOptions(input="i", output="o", extra="--cvbs-encoding CVBS_U10_4FSC")
        self.assertEqual(core.build_arguments(typed), ["--NTSC", "--cvbs-encoding", "CVBS_U10_4FSC", "i", "o"])
        self.assertEqual([core.cvbs_label(s) for s in ("PAL", "NTSC", "NTSC-J")],
                         ["CVBS (10-bit)", "CVBS (16-bit)", "CVBS (16-bit)"])
        self.assertFalse(core.DecodeOptions(extra='--tbc "open').writes_tbc())
        self.assertTrue(core.DecodeOptions(tbc=True, extra='--cvbs "open').writes_tbc())

    def test_no_ac3_for_pal(self):
        options = core.DecodeOptions(input="i", output="o", system="PAL", ac3=True, start=100.0)
        self.assertEqual(core.build_arguments(options), ["--PAL", "--start", "100", "i", "o"])

    def test_extra_options_keep_quoted_parts(self):
        options = core.DecodeOptions(input="i", output="o", extra='--write-test-ldf "my file.ldf"')
        self.assertEqual(core.build_arguments(options)[1:3], ["--write-test-ldf", "my file.ldf"])

    def test_unclosed_quote_is_an_error(self):
        with self.assertRaises(ValueError):
            core.build_arguments(core.DecodeOptions(input="i", output="o", extra='--x "open'))

    def test_default_output(self):
        self.assertEqual(core.default_output(os.path.join("d", "cap.ldf")), os.path.join("d", "cap"))
        self.assertEqual(core.default_output(os.path.join("d", "cap.S16")), os.path.join("d", "cap"))
        self.assertEqual(core.default_output("notes.txt"), "notes.txt")
        self.assertEqual(core.default_output(""), "")

    def test_shown_command_quotes_spaces(self):
        text = core.shown_command("ld-decode", ["--PAL", "a b.ldf", "out"])
        self.assertIn('"a b.ldf"' if os.name == "nt" else "'a b.ldf'", text)

    def test_existing_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            base = os.path.join(folder, "out")
            Path(base + ".cvbs").write_bytes(b"x")
            self.assertEqual(core.existing_outputs(base, False), [Path(base + ".cvbs")])
            self.assertEqual(core.existing_outputs(base, True), [])


class CaptureLength(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.folder.cleanup()

    def write(self, name: str, data: bytes) -> str:
        path = os.path.join(self.folder.name, name)
        Path(path).write_bytes(data)
        return path

    def test_native_flac(self):
        path = self.write("a.flac", native_flac(8_000_000))
        self.assertEqual(core.capture_samples(path), (8_000_000, 40_000_000.0))
        self.assertAlmostEqual(core.expected_frames(path, "PAL"), 5.0)
        self.assertAlmostEqual(core.expected_frames(path, "NTSC"), 8_000_000 / (40e6 / (30000 / 1001)))

    def test_ogg_flac_from_the_last_page(self):
        path = self.write("a.ldf", ogg_flac(8_000_000))
        self.assertEqual(core.capture_samples(path), (8_000_000, 40_000_000.0))
        self.assertAlmostEqual(core.expected_frames(path, "PAL", start=1.0), 4.0)
        self.assertAlmostEqual(core.expected_frames(path, "PAL", length=2), 2.0)

    def test_raw_s16(self):
        path = self.write("a.s16", b"\x00" * 3_200_000)
        self.assertEqual(core.capture_samples(path), (1_600_000, 40_000_000.0))
        self.assertAlmostEqual(core.expected_frames(path, "PAL"), 1.0)

    def test_unknown_length(self):
        path = self.write("a.r30", b"\x00" * 1000)
        self.assertIsNone(core.expected_frames(path, "PAL"))
        self.assertEqual(core.expected_frames(path, "PAL", length=7), 7.0)

    @unittest.skipUnless(os.environ.get("LD_DECODE_GUI_TEST_CAPTURE") and shutil.which("ffprobe"),
                         "needs LD_DECODE_GUI_TEST_CAPTURE and ffprobe")
    def test_real_capture_matches_ffprobe(self):
        path = os.environ["LD_DECODE_GUI_TEST_CAPTURE"]
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=duration_ts", "-of", "csv=p=0", path],
            capture_output=True, text=True, check=True)
        self.assertEqual(core.capture_samples(path)[0], int(probe.stdout.strip()))


class Progress(unittest.TestCase):
    def test_cvbs_frames_rate_and_finish(self):
        with tempfile.TemporaryDirectory() as folder:
            base = os.path.join(folder, "out")
            progress = core.DecodeProgress(base, tbc=False, system="PAL", expected=10)
            self.assertEqual(progress.text(), "")
            Path(base + ".cvbs").write_bytes(b"\x00" * (core.CVBS_FRAME_BYTES["PAL"] * 2))
            progress.poll(0.0)
            self.assertEqual(progress.text(), "2 frames, 20 %")
            Path(base + ".cvbs").write_bytes(b"\x00" * (core.CVBS_FRAME_BYTES["PAL"] * 5))
            progress.poll(2.5)
            self.assertEqual(progress.text(), "5 frames, 1.2 FPS, 50 %, 0:00:04 left")
            progress.line("2026-12-30 07:04:03,870  INFO Decode finished: 48 fields in 2.165s (11.08 FPS)")
            self.assertEqual(progress.text(), "48 fields in 2.165s (11.08 FPS)")

    def test_tbc_fields_and_system_from_the_log(self):
        with tempfile.TemporaryDirectory() as folder:
            base = os.path.join(folder, "out")
            progress = core.DecodeProgress(base, tbc=True, system="PAL")
            progress.line("2026-12-30 07:03:50,658  INFO System NTSC, 40 MHz input, 2542 samples/line")
            Path(base + ".tbc").write_bytes(b"\x00" * (core.TBC_FIELD_BYTES["NTSC"] * 4))
            progress.poll(1.0)
            self.assertEqual(progress.frames, 2.0)
            self.assertIsNone(progress.fraction())


class UpdaterOutput(unittest.TestCase):
    def test_json_lines(self):
        text = 'Downloading\n{"event": "progress", "got": 5}\nnot json {\n{"event": "installed"}\n'
        self.assertEqual([e["event"] for e in core.parse_json_lines(text)], ["progress", "installed"])

    def test_relaunch(self):
        old = os.environ.pop("APPIMAGE", None)
        try:
            os.environ["APPIMAGE"] = "/opt/x.AppImage"
            self.assertEqual(core.relaunch_command({"package": "appimage"}), ["/opt/x.AppImage"])
            self.assertEqual(core.relaunch_command({"package": "macos-app", "target": "/Applications/l.app"}),
                             ["/usr/bin/open", "-n", "/Applications/l.app"])
            self.assertEqual(core.relaunch_command({"package": "deb"}, "/usr/lib/x/ld-decode-gui"),
                             ["/usr/lib/x/ld-decode-gui"])
        finally:
            os.environ.pop("APPIMAGE", None)
            if old is not None:
                os.environ["APPIMAGE"] = old

    def test_child_environment_drops_ps_module_path_on_windows(self):
        os.environ["PSModulePath"] = "C:\\pwsh7"
        try:
            env = core.child_environment()
            if os.name == "nt":
                self.assertNotIn("psmodulepath", {k.lower() for k in env})
            else:
                self.assertEqual(env["PSModulePath"], "C:\\pwsh7")
        finally:
            del os.environ["PSModulePath"]


SAMPLE_NOTES = """## What is new

Captures under /media/<user>/discs decode as before.

## Download

**Install now** downloads `ld-decode-linux_9.9.9_x86_64.tar.gz` (12.0 MB), checks it against SHA256SUMS.txt, installs it and starts the new version.

> **Note:** the text after <user> stays.

```
# not a heading
```

Last line after the user path.
"""


def release_info(**changes) -> dict:
    info = {
        "current": "0.7.0", "latest": "9.9.9", "newer": True, "skipped": False, "due": True,
        "can_install": True, "can_install_release": True, "package": "linux-folder",
        "package_text": "Linux, portable folder", "html_url": "https://example.invalid/releases/v9.9.9",
        "published_at": "2026-12-30T10:00:00Z", "notes_markdown": SAMPLE_NOTES,
    }
    info.update(changes)
    return info


class UpdateWindow(unittest.TestCase):
    def test_header(self):
        dialog = gui.UpdateDialog(release_info())
        self.assertEqual(dialog.windowTitle(), "ld-decode-rust update")
        self.assertEqual(dialog.title_label.text(), "ld-decode-rust 9.9.9 is available")
        self.assertEqual(dialog.sub_label.text(), "You have 0.7.0 (Linux, portable folder). Released 2026-12-30.")

    def test_the_whole_text_is_there(self):
        text = gui.UpdateDialog(release_info()).notes.toPlainText()
        self.assertIn("/media/<user>/discs", text)
        self.assertIn("the text after <user> stays", text)
        self.assertIn("# not a heading", text)
        self.assertIn("Last line after the user path.", text)

    def test_long_notes_open_at_the_top(self):
        notes = SAMPLE_NOTES + "\n\n".join(f"Paragraph {n}." for n in range(300))
        dialog = gui.UpdateDialog(release_info(notes_markdown=notes))
        dialog.show()
        APP.processEvents()
        bar = dialog.notes.verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        self.assertEqual(bar.value(), 0)
        dialog.close()

    def test_install_is_the_default_and_escape_is_later(self):
        dialog = gui.UpdateDialog(release_info())
        self.assertIsNotNone(dialog.install_button)
        self.assertTrue(dialog.install_button.isDefault())
        dialog.open()
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        self.assertEqual(dialog.choice, gui.UpdateDialog.LATER)
        self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected.value)

    def test_check_only_copy(self):
        dialog = gui.UpdateDialog(release_info(current="0.7.0", can_install=False, can_install_release=False))
        self.assertIsNone(dialog.install_button)
        self.assertIs(dialog.default_button(), dialog.page_button)
        self.assertTrue(dialog.page_button.isDefault())
        self.assertIn("checks for updates but does not install them", dialog.sub_label.text())

    def test_without_a_page_later_is_the_default(self):
        dialog = gui.UpdateDialog(release_info(can_install_release=False, html_url=None))
        self.assertIs(dialog.default_button(), dialog.later_button)

    def test_empty_notes(self):
        self.assertEqual(gui.UpdateDialog(release_info(notes_markdown="")).notes.toPlainText(), "No release notes.")

    @unittest.skipUnless(os.environ.get("LD_DECODE_GUI_GRAB_DIR"), "set LD_DECODE_GUI_GRAB_DIR for a picture")
    def test_picture(self):
        notes = SAMPLE_NOTES
        if os.environ.get("LD_DECODE_GUI_NOTES_FILE"):
            notes = Path(os.environ["LD_DECODE_GUI_NOTES_FILE"]).read_text(encoding="utf-8")
        APP.setWindowIcon(gui.app_icon())
        dialog = gui.UpdateDialog(release_info(notes_markdown=notes))
        dialog.show()
        QTest.qWait(300)
        target = Path(os.environ["LD_DECODE_GUI_GRAB_DIR"]) / "update-dialog.png"
        self.assertTrue(dialog.grab().save(str(target)))
        dialog.close()


class WindowCase(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.tmp = Path(self.folder.name)
        self.saved_env = dict(os.environ)
        os.environ["LD_DECODE_GUI_SETTINGS_DIR"] = str(self.tmp / "settings")
        self.window = self.new_window()

    def new_window(self) -> gui.MainWindow:
        return gui.MainWindow(gui.make_settings())

    def tearDown(self):
        self.window.log.shutdown()
        self.window._quitting = True
        self.window.close()
        os.environ.clear()
        os.environ.update(self.saved_env)
        self.folder.cleanup()


class Window(WindowCase):
    def test_output_follows_the_capture(self):
        capture = self.tmp / "disc.ldf"
        capture.write_bytes(ogg_flac(8_000_000))
        self.window.set_input(str(capture))
        self.assertEqual(self.window.output_edit.text(), str(self.tmp / "disc"))
        self.assertIn("40 MHz", self.window.capture_label.text())
        self.window.system_combo.setCurrentIndex(self.window.system_combo.findData("PAL"))
        self.assertIn("up to 5 PAL frames", self.window.capture_label.text())
        self.assertIn("--PAL", self.window.command_view.toPlainText())
        self.assertFalse(self.window.ac3_check.isEnabled())

    def test_output_formats(self):
        self.window.set_input(str(self.tmp / "cap.ldf"))
        combo = self.window.format_combo
        system = self.window.system_combo
        system.setCurrentIndex(system.findData("NTSC"))
        self.assertEqual([combo.itemData(i) for i in range(combo.count())], ["cvbs", "tbc"])
        self.assertEqual([combo.itemText(i) for i in range(combo.count())], ["CVBS (16-bit)", "TBC (16-bit)"])
        self.assertEqual(combo.currentData(), "cvbs")
        system.setCurrentIndex(system.findData("PAL"))
        self.assertEqual(combo.itemText(0), "CVBS (10-bit)")
        self.assertEqual(combo.currentData(), "cvbs")
        system.setCurrentIndex(system.findData("NTSC-J"))
        self.assertEqual(combo.itemText(0), "CVBS (16-bit)")
        self.assertNotIn("--cvbs-encoding", self.window.command_view.toPlainText())
        self.assertNotIn("--tbc", self.window.command_view.toPlainText())
        combo.setCurrentIndex(combo.findData("tbc"))
        self.assertIn("--tbc", self.window.command_view.toPlainText())
        self.assertTrue(self.window.options().writes_tbc())
        combo.setCurrentIndex(combo.findData("cvbs"))
        self.window.extra_edit.setText("--tbc")
        self.assertTrue(self.window.options().writes_tbc())
        self.assertNotIn("--cvbs-encoding", self.window.command_view.toPlainText())

    def test_a_typed_output_stays(self):
        self.window.output_edit.setText(str(self.tmp / "mine"))
        self.window.set_input(str(self.tmp / "other.ldf"))
        self.assertEqual(self.window.output_edit.text(), str(self.tmp / "mine"))

    def test_settings_are_kept(self):
        self.window.system_combo.setCurrentIndex(self.window.system_combo.findData("PAL"))
        self.window.format_combo.setCurrentIndex(self.window.format_combo.findData("tbc"))
        self.window.threads_spin.setValue(4)
        self.window.extra_edit.setText("--MTF 0.5")
        self.window.dark_action.setChecked(False)
        self.window._save_settings()
        again = self.new_window()
        try:
            self.assertEqual(again.system_combo.currentData(), "PAL")
            self.assertEqual(again.format_combo.currentData(), "tbc")
            self.assertEqual(again.threads_spin.value(), 4)
            self.assertEqual(again.extra_edit.text(), "--MTF 0.5")
            self.assertFalse(again.dark_action.isChecked())
        finally:
            again._quitting = True
            again.close()
            self.window.dark_action.setChecked(True)

    def test_automatic_check_puts_up_a_notice(self):
        self.window.handle_update_check(release_info(), interactive=False)
        self.assertFalse(self.window.update_notice.isHidden())
        self.assertEqual(self.window.update_notice.text(), "⬆ ld-decode-rust 9.9.9 is available")
        self.assertTrue(self.window.update_notice_action.isVisible())

    def test_skipped_and_not_due_are_quiet(self):
        self.window.handle_update_check(release_info(skipped=True), interactive=False)
        self.window.handle_update_check(release_info(due=False), interactive=False)
        self.assertTrue(self.window.update_notice.isHidden())


FAKE_DECODER = r'''
import os, sys, time
out = sys.argv[-1]
mode = os.environ.get("FAKE_MODE", "quick")
frame = 709379 * 2
print("2026-12-30 07:03:50,570  INFO System PAL, 40 MHz input, 2560 samples/line", flush=True)
if mode == "sigill":
    # What an x86-64-v3 build does on a CPU without AVX2.
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.ExitProcess(0xC000001D)
    import signal
    os.kill(os.getpid(), signal.SIGILL)
try:
    with open(out + ".cvbs", "wb") as f:
        for n in range(3):
            f.write(b"\0" * frame)
            f.flush()
            time.sleep(0.2)
        print("2026-12-30 07:03:51,000  WARNING a warning line", flush=True)
        if mode == "fail":
            print("2026-12-30 07:03:51,100  ERROR it went wrong", flush=True)
            sys.exit(2)
        if mode == "wait":
            print("fake: ready", flush=True)
            for n in range(600):
                time.sleep(0.1)
except KeyboardInterrupt:
    print("fake: interrupted, closing outputs", flush=True)
    sys.exit(1)
print("2026-12-30 07:04:03,870  INFO Decode finished: 6 fields in 0.6s (5.00 FPS)", flush=True)
'''


class LogRuns(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.tmp = Path(self.folder.name)
        self.fake = self.tmp / "fake_decoder.py"
        self.fake.write_text(FAKE_DECODER, encoding="utf-8")
        self.panel = LogPanel()

    def tearDown(self):
        self.panel.shutdown()
        os.environ.pop("FAKE_MODE", None)
        self.folder.cleanup()

    def run_fake(self, mode: str) -> None:
        os.environ["FAKE_MODE"] = mode
        command = [sys.executable, "-u", str(self.fake), str(self.tmp / "out")]
        self.panel.start(command, self.tmp, core.child_environment(), "fake")

    def test_a_run_to_the_end(self):
        lines = []
        self.panel.lineWritten.connect(lines.append)
        self.run_fake("quick")
        self.assertTrue(wait_until(lambda: not self.panel.busy(), 30))
        self.assertEqual(self.panel.outcome, "finished with exit code 0")
        self.assertIn("a warning line", self.panel.text())
        self.assertTrue(any("Decode finished" in line for line in lines))

    def test_stop_asks_first(self):
        self.run_fake("wait")
        self.assertTrue(wait_until(lambda: "fake: ready" in self.panel.text(), 30))
        self.panel.stop()
        self.assertTrue(wait_until(lambda: not self.panel.busy(), 30))
        self.assertEqual(self.panel.outcome, "stopped")
        if "stopping:" in self.panel.text():
            # Ctrl-C could be sent: the decoder saw it and closed its files.
            self.assertIn("fake: interrupted, closing outputs", self.panel.text())

    def test_an_illegal_instruction_is_named(self):
        self.run_fake("sigill")
        self.assertTrue(wait_until(lambda: not self.panel.busy(), 30))
        self.assertIn("AVX2 and FMA", self.panel.outcome)
        self.assertIn("AVX2 and FMA", self.panel.text())

    def test_pause_and_resume(self):
        self.run_fake("wait")
        self.assertTrue(wait_until(lambda: "fake: ready" in self.panel.text(), 30))
        self.panel.pause()
        self.assertEqual(self.panel.state(), PAUSED)
        held = self.panel.running_time()
        QTest.qWait(300)
        self.assertAlmostEqual(self.panel.running_time(), held, places=3)
        self.panel.resume()
        self.assertEqual(self.panel.state(), RUNNING)
        self.panel.stop()
        self.assertTrue(wait_until(lambda: not self.panel.busy(), 30))
        self.assertEqual(self.panel.state(), IDLE)


@unittest.skipIf(os.name == "nt", "the fake decoder is a shell script")
class WindowRuns(WindowCase):
    def setUp(self):
        super().setUp()
        fake = self.tmp / "fake_decoder.py"
        fake.write_text(FAKE_DECODER, encoding="utf-8")
        wrapper = self.tmp / "ld-decode"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" -u "{fake}" "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)
        self.window.decoder = wrapper
        self.window._refresh_controls()
        capture = self.tmp / "disc.ldf"
        capture.write_bytes(ogg_flac(4_800_000))
        self.window.set_input(str(capture))
        self.window.system_combo.setCurrentIndex(self.window.system_combo.findData("PAL"))

    def test_a_decode_that_ends_well(self):
        self.assertTrue(self.window.start_decode())
        self.assertTrue(wait_until(lambda: not self.window.log.busy(), 30))
        self.assertTrue(self.window.status_label.text().startswith("Finished: 6 fields"))
        self.assertEqual(self.window.progress_bar.value(), 1000)
        self.assertIs(self.window.tabs.currentWidget(), self.window.tabs.widget(0))

    def test_a_failed_decode_shows_the_log(self):
        os.environ["FAKE_MODE"] = "fail"
        self.assertTrue(self.window.start_decode())
        self.assertTrue(wait_until(lambda: not self.window.log.busy(), 30))
        self.assertIs(self.window.tabs.currentWidget(), self.window.log)
        self.assertIn("exit code 2", self.window.status_label.text())


def real_decoder():
    return core.find_program("ld-decode", core.DECODER_ENV)


@unittest.skipUnless(os.environ.get("LD_DECODE_GUI_TEST_CAPTURE") and real_decoder(),
                     "needs ld-decode and LD_DECODE_GUI_TEST_CAPTURE")
class RealDecode(WindowCase):
    def test_decode_a_capture(self):
        self.window.set_input(os.environ["LD_DECODE_GUI_TEST_CAPTURE"])
        system = os.environ.get("LD_DECODE_GUI_TEST_SYSTEM", "PAL")
        self.window.system_combo.setCurrentIndex(self.window.system_combo.findData(system))
        self.window.output_edit.setText(str(self.tmp / "out"))
        self.assertTrue(self.window.start_decode())
        self.assertTrue(wait_until(lambda: not self.window.log.busy(), 600), "the decode did not end")
        self.assertEqual(self.window.log.exit_code, 0, self.window.log.text()[-2000:])
        self.assertTrue((self.tmp / "out.cvbs").stat().st_size > 0)
        self.assertTrue(self.window.status_label.text().startswith("Finished: "), self.window.status_label.text())


def updater_binary():
    return core.find_program("ld-decode-update", core.UPDATER_ENV)


@unittest.skipUnless(updater_binary(), "needs ld-decode-update (cargo build --release)")
class UpdaterContract(WindowCase):
    """The GUI against the real ld-decode-update and a file:// release feed."""

    def setUp(self):
        super().setUp()
        self.program = self.tmp / "program"
        self.program.mkdir()
        updater = self.program / ("ld-decode-update" + core.EXE)
        shutil.copy2(updater_binary(), updater)
        self.release = self.tmp / "release"
        self.release.mkdir()
        arch = host_arch()
        if os.name == "nt":
            kind, asset = "windows-zip", f"ld-decode-windows_9.9.9_{arch}.zip"
        elif sys.platform == "darwin":
            kind, asset = "macos-folder", f"ld-decode-macos_9.9.9_{arch}.tar.gz"
        else:
            kind, asset = "linux-folder", f"ld-decode-linux_9.9.9_{arch}.tar.gz"
        feed = self.release / "feed.json"
        marker = {"version": "0.1.0", "package": kind, "arch": arch, "releases_api": feed.as_uri()}
        (self.program / core.MARKER_NAME).write_text(json.dumps(marker), encoding="utf-8")
        (self.program / "my-notes.txt").write_text("mine", encoding="utf-8")

        new_marker = dict(marker, version="9.9.9")
        package = self.release / asset
        if asset.endswith(".zip"):
            with zipfile.ZipFile(package, "w") as archive:
                archive.writestr("new-file.txt", "new")
                archive.writestr(core.MARKER_NAME, json.dumps(new_marker))
        else:
            staged = self.tmp / "staged"
            staged.mkdir()
            (staged / "new-file.txt").write_text("new", encoding="utf-8")
            (staged / core.MARKER_NAME).write_text(json.dumps(new_marker), encoding="utf-8")
            with tarfile.open(package, "w:gz") as archive:
                for item in staged.iterdir():
                    archive.add(item, arcname=item.name)
        digest = hashlib.sha256(package.read_bytes()).hexdigest()
        sums = self.release / "SHA256SUMS.txt"
        sums.write_text(f"{digest}  {asset}\n", encoding="utf-8")
        feed.write_text(json.dumps([{
            "tag_name": "v9.9.9", "name": "ld-decode-rust v9.9.9", "draft": False, "prerelease": False,
            "html_url": "https://example.invalid/releases/v9.9.9", "published_at": "2026-12-30T10:00:00Z",
            "body": "## Downloads\n\n| File | For |\n|---|---|\n| x | y |\n\n## Changes\n\n- Captures under /media/<user> work.\n",
            "assets": [
                {"name": asset, "size": package.stat().st_size, "browser_download_url": package.as_uri()},
                {"name": "SHA256SUMS.txt", "size": sums.stat().st_size, "browser_download_url": sums.as_uri()},
            ],
        }]), encoding="utf-8")
        os.environ["LD_DECODE_UPDATE_HOME"] = str(self.tmp / "update-home")
        os.environ.pop("LD_DECODE_UPDATE_URL", None)
        self.window.updater = updater
        self.asset = asset

    def check(self, interactive: bool = False) -> dict:
        self.window.start_update_check(interactive)
        self.assertTrue(wait_until(lambda: self.window._check_process is None, 60), "the check did not end")
        return self.window._update_info

    def test_automatic_check_finds_the_release(self):
        info = self.check()
        self.assertIsNotNone(info, "no notice")
        self.assertEqual(self.window.update_notice.text(), "⬆ ld-decode-rust 9.9.9 is available")
        self.assertEqual(info["current"], "0.1.0")
        self.assertTrue(info["can_install_release"], info.get("install_blocker"))
        self.assertIn(f"**Install now** downloads `{self.asset}`", info["notes_markdown"])
        self.assertIn("/media/<user>", info["notes_markdown"])
        dialog = gui.UpdateDialog(info)
        self.assertIsNotNone(dialog.install_button)
        self.assertIn("Captures under /media/<user> work.", dialog.notes.toPlainText())

    def test_skip_this_version(self):
        self.check()
        self.window._skip_version("9.9.9")
        self.assertTrue(self.window.update_notice.isHidden())
        result = gui.run_quiet([str(self.window.updater), "check", "--json"])
        self.assertTrue(core.parse_json_lines(result.stdout)[-1]["skipped"])

    @unittest.skipIf(os.name == "nt", "Windows installs from a helper after the GUI has exited")
    def test_install_now_replaces_the_files_and_restarts(self):
        info = self.check()
        flag = self.tmp / "relaunched.txt"
        original = core.relaunch_command
        core.relaunch_command = lambda _info, _gui=None: [
            sys.executable, "-c", f"open({str(flag)!r}, 'w').write('yes')"]
        try:
            self.window.install_update(info)
            self.assertTrue(wait_until(lambda: self.window._install_process is None, 120), "the install did not end")
        finally:
            core.relaunch_command = original
        self.assertTrue(self.window._quitting, "the GUI did not quit for the new version")
        self.assertEqual((self.program / "new-file.txt").read_text(encoding="utf-8"), "new")
        self.assertEqual((self.program / "my-notes.txt").read_text(encoding="utf-8"), "mine")
        self.assertEqual(core.read_marker(self.program).version, "9.9.9")
        self.assertTrue(wait_until(flag.exists, 15), "the new version was not started")


if __name__ == "__main__":
    unittest.main()
