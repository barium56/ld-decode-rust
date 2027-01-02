"""The GUI's Log tab: runs ld-decode and shows what it writes."""
from __future__ import annotations

import codecs
import ctypes
import os
import re
import signal
import time
from pathlib import Path
from typing import Mapping, NamedTuple, Optional

from PyQt6.QtCore import QProcess, QProcessEnvironment, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QTextCharFormat, QTextCursor
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ld_decode_core import host_dll_search_path


class Style(NamedTuple):
    """How a run of text is drawn: its colour ("" for the default) and weight."""

    color: str = ""
    bold: bool = False


PLAIN = Style()
# tape-decode-rust's log colours (decode_log.py).
NOTICE = Style(color="#61afef", bold=True)
FAILURE = Style(color="#ff6b6b", bold=True)
WARNING = Style(color="#e5c07b")
ERROR = Style(color="#ff6b6b")

# ld-decode logs "<date> <time> LEVEL message"; warnings and errors get a colour.
_LEVEL_RE = re.compile(r"^\S+ \S+\s+(WARNING|ERROR|CRITICAL)\b")
_LINE_END_RE = re.compile(r"(\r\n|\n|\r)")
# Lines the view keeps; the oldest go first.
MAX_LINES = 50000

IDLE = "idle"
RUNNING = "running"
PAUSED = "paused"
STOPPING = "stopping"

APP_TAG = "[ld-decode-gui]"
# How long Stop waits for ld-decode to close its outputs before it is ended.
STOP_GRACE_MS = 15000

STATUS_ILLEGAL_INSTRUCTION = 0xC000001D
ILLEGAL_INSTRUCTION_TEXT = ("stopped on an instruction this CPU does not have "
                            "(the x86_64 builds need a CPU with AVX2 and FMA)")


def illegal_instruction(crash_code: int) -> bool:
    """Whether a program that crashed died on an instruction the CPU lacks.
    Qt gives the NTSTATUS on Windows and the signal number elsewhere."""
    if os.name == "nt":
        return crash_code & 0xFFFFFFFF == STATUS_ILLEGAL_INSTRUCTION
    return crash_code == int(getattr(signal, "SIGILL", 4))


def duration_text(seconds: float) -> str:
    whole = int(seconds)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min {secs:02d} s"
    if minutes:
        return f"{minutes} min {secs:02d} s"
    return f"{seconds:.1f} s"


PROCESS_SUSPEND_RESUME = 0x0800


def hold_process(process_id: int, hold: bool) -> None:
    """Suspend a process (all its threads), or let it go on. Raises OSError
    when the system refuses."""
    if os.name != "nt":
        os.kill(process_id, signal.SIGSTOP if hold else signal.SIGCONT)
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = kernel32.OpenProcess(PROCESS_SUSPEND_RESUME, False, process_id)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        call = ntdll.NtSuspendProcess if hold else ntdll.NtResumeProcess
        call.restype = ctypes.c_int32
        call.argtypes = (ctypes.c_void_p,)
        status = call(handle)
    finally:
        kernel32.CloseHandle(handle)
    if status < 0:
        raise OSError(f"the system refused (status {status & 0xFFFFFFFF:#010x})")


def interrupt_process(process_id: int) -> bool:
    """Ask a process to stop as Ctrl-C in its terminal would: ld-decode then
    closes its outputs and finalises the .tbc.db. False when it cannot be
    asked (it is then ended instead).

    On Windows the decode runs in a console of its own without a window (Qt
    starts console programs that way from a GUI): this process attaches to
    it, sends Ctrl-C while ignoring it itself, and detaches. A GUI started
    from a terminal shares that terminal with the decode, and Ctrl-C would
    reach the terminal as well, so it is not sent then."""
    if os.name != "nt":
        try:
            os.kill(process_id, signal.SIGINT)
        except OSError:
            return False
        return True
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetConsoleWindow.restype = ctypes.c_void_p
    kernel32.SetConsoleCtrlHandler.argtypes = (ctypes.c_void_p, ctypes.c_int)
    # With a visible console Qt lets the decode share it; without one (a
    # windowed GUI, or a console without a window as in CI) Qt gives the
    # decode a console of its own, which is the one Ctrl-C goes to.
    if kernel32.GetConsoleWindow():
        return False
    had_console = bool(kernel32.GetConsoleCP())
    kernel32.FreeConsole()
    attach_parent = ctypes.c_uint32(0xFFFFFFFF)  # ATTACH_PARENT_PROCESS
    if not kernel32.AttachConsole(ctypes.c_uint32(process_id)):
        if had_console:
            kernel32.AttachConsole(attach_parent)
        return False
    try:
        kernel32.SetConsoleCtrlHandler(None, 1)
        sent = bool(kernel32.GenerateConsoleCtrlEvent(0, 0))
    finally:
        kernel32.FreeConsole()
        if had_console:
            kernel32.AttachConsole(attach_parent)
    # The event reaches this process too, a moment later: keep ignoring it
    # until then, or Windows' default handler would end the GUI.
    QTimer.singleShot(1000, lambda: kernel32.SetConsoleCtrlHandler(None, 0))
    return sent


class LogPanel(QWidget):
    """Runs one command at a time and shows its output as it is written. The
    command can be paused, resumed and stopped. The text stays until it is
    cleared, so one run can be read against the last."""

    stateChanged = pyqtSignal()
    lineWritten = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._process: Optional[QProcess] = None
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._line_returned = False
        self._line = ""
        self._stopping = False
        self._started_at = 0.0
        self._ended_at: Optional[float] = None
        self._paused_at: Optional[float] = None
        self._paused_for = 0.0
        self._formats: dict[Style, QTextCharFormat] = {}
        self._folder = Path.home()
        self._name = "ld-decode"
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._kill)
        # How the last command ended: "finished with exit code 0", "stopped",
        # "ended abnormally", "did not start"; "" before any.
        self.outcome = ""
        self.exit_code: Optional[int] = None

        self.copy_button = QPushButton("Copy All")
        self.save_button = QPushButton("Save Log…")
        self.clear_button = QPushButton("Clear")
        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setUndoRedoEnabled(False)
        self.view.setMaximumBlockCount(MAX_LINES)
        self.view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.view.setPlaceholderText("The output of a decode appears here.")

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.copy_button)
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.clear_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addLayout(buttons)
        layout.addWidget(self.view, 1)

        self.copy_button.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.text()))
        self.save_button.clicked.connect(self._save)
        self.clear_button.clicked.connect(self.view.clear)

    def state(self) -> str:
        if self._process is None:
            return IDLE
        if self._stopping:
            return STOPPING
        return RUNNING if self._paused_at is None else PAUSED

    def busy(self) -> bool:
        return self._process is not None

    def process_id(self) -> int:
        return int(self._process.processId()) if self._process is not None else 0

    def running_time(self) -> float:
        """Seconds the command has run; time spent paused is not counted."""
        if self._paused_at is not None:
            end = self._paused_at
        elif self._ended_at is not None:
            end = self._ended_at
        else:
            end = time.monotonic()
        return max(0.0, end - self._started_at - self._paused_for)

    def text(self) -> str:
        return self.view.toPlainText()

    def start(self, command: list[str], working_directory: Path, environment: Mapping[str, str],
              shown_command: str) -> None:
        """Run `command`. Raises RuntimeError when it does not start."""
        if self.busy():
            raise RuntimeError("A decode is still running.")
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.setStandardInputFile(QProcess.nullDevice())
        process.setWorkingDirectory(str(working_directory))
        variables = QProcessEnvironment()
        for name, value in environment.items():
            variables.insert(name, value)
        process.setProcessEnvironment(variables)
        process.setProgram(command[0])
        process.setArguments(command[1:])

        self._process = process
        self._name = Path(command[0]).stem
        self._decoder.reset()
        self._line_returned = False
        self._line = ""
        self._stopping = False
        self._started_at = time.monotonic()
        self._ended_at = None
        self._paused_at = None
        self._paused_for = 0.0
        self.exit_code = None
        self._folder = Path(working_directory)
        if self.view.document().characterCount() > 1:
            self._write("\n", PLAIN)
        self._write(f"$ {shown_command}\n", NOTICE)
        process.readyReadStandardOutput.connect(self._read)
        process.finished.connect(self._on_finished)
        self.stateChanged.emit()
        with host_dll_search_path():
            process.start()
        if not process.waitForStarted(15000):
            reason = process.errorString()
            process.finished.disconnect(self._on_finished)
            process.kill()
            process.deleteLater()
            self._process = None
            self._ended_at = time.monotonic()
            self.outcome = "did not start"
            self._write(f"{APP_TAG} did not start: {reason}\n", FAILURE)
            self.stateChanged.emit()
            raise RuntimeError(f"{command[0]} did not start: {reason}")

    def pause(self) -> None:
        if self.state() != RUNNING:
            return
        hold_process(self.process_id(), True)
        self._paused_at = time.monotonic()
        self._note("paused", NOTICE)
        self.stateChanged.emit()

    def resume(self) -> None:
        if self.state() != PAUSED:
            return
        hold_process(self.process_id(), False)
        self._paused_for += time.monotonic() - self._paused_at
        self._paused_at = None
        self._note("resumed", NOTICE)
        self.stateChanged.emit()

    def stop(self) -> None:
        """Ask the command to stop (Ctrl-C), so ld-decode closes its outputs;
        it is ended when it has not stopped after STOP_GRACE_MS. Stop while
        stopping ends it at once."""
        if self._process is None:
            return
        if self._stopping:
            self._kill()
            return
        self._stopping = True
        if self._paused_at is not None:
            try:
                hold_process(self.process_id(), False)
            except OSError:
                pass
            self._paused_for += time.monotonic() - self._paused_at
            self._paused_at = None
        if interrupt_process(self.process_id()):
            self._note(f"stopping: {self._name} closes its output files "
                       f"(Stop again to end it at once)", NOTICE)
            self._kill_timer.start(STOP_GRACE_MS)
        else:
            self._kill()
        self.stateChanged.emit()

    def _kill(self) -> None:
        if self._process is not None:
            self._process.kill()

    def shutdown(self) -> None:
        """Stop the command before the window closes: Ctrl-C and a wait, so
        the outputs are closed properly, then the end."""
        process = self._process
        if process is None:
            return
        self._stopping = True
        if self._paused_at is not None:
            try:
                hold_process(self.process_id(), False)
            except OSError:
                pass
        if interrupt_process(self.process_id()) and process.waitForFinished(STOP_GRACE_MS):
            return
        process.kill()
        process.waitForFinished(5000)

    def _read(self) -> None:
        if self._process is None:
            return
        data = bytes(self._process.readAllStandardOutput())
        if data:
            self._show(self._decoder.decode(data))

    def _show(self, text: str) -> None:
        *whole, rest = (self._line + text).split("\n")
        start = len(self._line)
        self._line = rest
        # Colour by line: write whole lines with their level's style, keep the rest.
        pending = text
        for line in whole:
            take = len(line) + 1 - start
            start = 0
            chunk, pending = pending[:take], pending[take:]
            level = _LEVEL_RE.match(line)
            style = (WARNING if level.group(1) == "WARNING" else ERROR) if level else PLAIN
            self._write(chunk, style)
            self.lineWritten.emit(line.rstrip("\r").rsplit("\r", 1)[-1])
        if pending:
            self._write(pending, PLAIN)

    def _on_finished(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        self._kill_timer.stop()
        self._read()
        self._show(self._decoder.decode(b"", final=True))
        if self._line:
            self.lineWritten.emit(self._line)
            self._write("\n", PLAIN)
            self._line = ""
        process = self._process
        self._process = None
        process.deleteLater()
        self._ended_at = time.monotonic()
        if self._paused_at is not None:
            self._paused_for += self._ended_at - self._paused_at
            self._paused_at = None
        if self._stopping:
            self.outcome, style = "stopped", FAILURE
        elif exit_status == QProcess.ExitStatus.CrashExit:
            # The window runs on any CPU, the x86_64 decoder needs x86-64-v3.
            self.outcome = (ILLEGAL_INSTRUCTION_TEXT if illegal_instruction(exit_code)
                            else "ended abnormally")
            style = FAILURE
        else:
            self.exit_code = exit_code
            self.outcome = f"finished with exit code {exit_code}"
            style = NOTICE if exit_code == 0 else FAILURE
        self._stopping = False
        self._note(f"{self._name} {self.outcome} after {duration_text(self.running_time())}", style)
        self.stateChanged.emit()

    def _note(self, text: str, style: Style) -> None:
        if self.view.document().lastBlock().length() > 1:
            self._write("\n", PLAIN)
        self._write(f"{APP_TAG} {text}\n", style)

    def _format(self, style: Style) -> QTextCharFormat:
        made = self._formats.get(style)
        if made is None:
            made = QTextCharFormat()
            if style.color:
                made.setForeground(QColor(style.color))
            if style.bold:
                made.setFontWeight(QFont.Weight.Bold)
            self._formats[style] = made
        return made

    def _write(self, text: str, style: Style) -> None:
        """Add text at the end; the view follows it while it shows the end."""
        bar = self.view.verticalScrollBar()
        follows = bar.value() >= bar.maximum() - 4
        cursor = QTextCursor(self.view.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        made = self._format(style)
        for part in _LINE_END_RE.split(text):
            if part in ("\n", "\r\n"):
                cursor.insertBlock()
                self._line_returned = False
            elif part == "\r":
                self._line_returned = True
            elif part:
                if self._line_returned:
                    cursor.movePosition(QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor)
                    cursor.removeSelectedText()
                    self._line_returned = False
                cursor.insertText(part, made)
        if follows:
            bar.setValue(bar.maximum())

    def _save(self) -> None:
        name = time.strftime("ld-decode-log_%Y%m%d_%H%M%S.txt")
        selected, _ = QFileDialog.getSaveFileName(
            self, "Save Log", str(self._folder / name), "Text files (*.txt);;All files (*)")
        if not selected:
            return
        try:
            Path(selected).write_text(self.text(), encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, "Save log failed", str(exc))
