#!/usr/bin/env python3
"""ld-decode-gui: a window for ld-decode-rust.

Pick a capture, set the common options, run ld-decode and follow its log;
check for and install updates through ld-decode-update (the same program the
command line uses). Run from a source checkout with `python gui/ld_decode_gui.py`
after `cargo build --release`; the release packages bundle it with PyInstaller.

    ld-decode-gui [CAPTURE]
    ld-decode-gui --selftest [--selftest-report FILE]   (a package: GUI, decoder, updater)
    ld-decode-gui --selftest-bundle [...]                (the GUI bundle alone)
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ld_decode_core as core  # noqa: E402

core.isolate_qt_environment()

from PyQt6.QtCore import (  # noqa: E402
    PYQT_VERSION_STR,
    QProcess,
    QProcessEnvironment,
    QSettings,
    Qt,
    QTimer,
    QUrl,
    pyqtSignal,
    qVersion,
)
from PyQt6.QtGui import (  # noqa: E402
    QColor,
    QDesktopServices,
    QFontDatabase,
    QGuiApplication,
    QIcon,
    QKeySequence,
    QPalette,
    QTextCursor,
    QTextDocument,
)
from PyQt6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QSpinBox,
    QStyleFactory,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ld_decode_log import IDLE, PAUSED, RUNNING, STOPPING, LogPanel  # noqa: E402

# Theme colours (FUTO best practices: dark by default, light on request).
# Dark is tape-decode-rust's launcher palette (decode_launcher.py,
# _apply_fusion_dark_mode) and tooltip, so the two windows look alike; the
# placeholder and link colours, which it leaves to Qt, are its log's grey
# and blue. tape-decode-rust has no light theme.
DARK = {
    "window": "#353535", "base": "#232323", "alternate": "#353535", "tooltip": "#1E1E1E",
    "button": "#353535", "text": "#E1E1E1", "dim": "#9A9A9A", "disabled": "#787878",
    "accent": "#2A82DA", "accent_text": "#141414", "link": "#61AFEF", "bright": "#FF5050",
}
LIGHT = {
    "window": "#F5F5F8", "base": "#FFFFFF", "alternate": "#EDEDF2", "tooltip": "#FFFFFF",
    "button": "#FFFFFF", "text": "#1E1E24", "dim": "#787882", "disabled": "#A0A0A8",
    "accent": "#1E64C8", "accent_text": "#FFFFFF", "link": "#1E64C8", "bright": "#EB5A5A",
}
DARK_TOOLTIP = "QToolTip { color: #e1e1e1; background-color: #2b2b2b; border: 1px solid #4a4a4a; }"
# Status colours: tape-decode-rust's log palette (decode_log.py).
SUCCESS = "#6BD66B"
WARNING = "#E5C07B"
ERROR = "#FF6B6B"

CAPTURE_FILTER = "RF captures (" + " ".join(f"*{s}" for s in core.INPUT_SUFFIXES) + ");;All files (*)"
_LOG_PREFIX_RE = re.compile(r"^\S+ \S+\s+[A-Z]+\s+(.*)$")


def apply_theme(app: QApplication, dark: bool) -> None:
    style = QStyleFactory.create("Fusion")
    if style is not None:
        app.setStyle(style)
    colours = DARK if dark else LIGHT
    role = QPalette.ColorRole
    palette = QPalette()
    for which, key in (
        (role.Window, "window"), (role.WindowText, "text"), (role.Base, "base"),
        (role.AlternateBase, "alternate"), (role.ToolTipBase, "tooltip"), (role.ToolTipText, "text"),
        (role.PlaceholderText, "dim"), (role.Text, "text"), (role.Button, "button"),
        (role.ButtonText, "text"), (role.BrightText, "bright"), (role.Highlight, "accent"),
        (role.HighlightedText, "accent_text"), (role.Link, "link"), (role.LinkVisited, "link"),
    ):
        palette.setColor(which, QColor(colours[key]))
    disabled = QPalette.ColorGroup.Disabled
    for which in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(disabled, which, QColor(colours["disabled"]))
    palette.setColor(disabled, role.Highlight, QColor(colours["disabled"]))
    app.setPalette(palette)
    app.setStyleSheet(DARK_TOOLTIP if dark else "")


def app_icon() -> QIcon:
    icon = QIcon()
    folder = core.resource_dir()
    for name in ("ld-decode-rust.png", "ld-decode-rust.ico"):
        path = folder / name
        if path.is_file():
            icon.addFile(str(path))
    return icon


def make_settings() -> QSettings:
    """Settings in an INI file (also on Windows: tests and trials can point
    LD_DECODE_GUI_SETTINGS_DIR at a folder of their own)."""
    folder = os.environ.get(core.SETTINGS_DIR_ENV, "").strip()
    if folder:
        return QSettings(str(Path(folder) / f"{core.GUI_NAME}.ini"), QSettings.Format.IniFormat)
    return QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, core.ORGANIZATION, core.GUI_NAME)


def run_quiet(command: list[str], timeout: float = 60) -> subprocess.CompletedProcess:
    """Run a helper program to its end, without a console window on Windows."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    with core.host_dll_search_path():
        return subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, env=core.child_environment(), stdin=subprocess.DEVNULL, creationflags=flags,
        )


def process_environment() -> QProcessEnvironment:
    variables = QProcessEnvironment()
    for name, value in core.child_environment().items():
        variables.insert(name, value)
    return variables


class FileDropLineEdit(QLineEdit):
    """A path field that takes a file dropped on it."""

    fileDropped = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)

    @staticmethod
    def dropped_file(event) -> str:
        data = event.mimeData()
        if data is None or not data.hasUrls():
            return ""
        for url in data.urls():
            if url.isLocalFile() and url.toLocalFile():
                return url.toLocalFile()
        return ""

    def dragEnterEvent(self, event) -> None:
        if self.dropped_file(event):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if self.dropped_file(event):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        path = self.dropped_file(event)
        if not path:
            super().dropEvent(event)
            return
        event.acceptProposedAction()
        self.setText(path)
        self.fileDropped.emit(path)


class UpdateDialog(QDialog):
    """The "new version" window (USearch style): app icon and title, this
    copy's version and package, the release date, the release notes (cleaned
    up by ld-decode-update and read as markdown without HTML), and Install
    now / Skip this version / Open release page / Later."""

    LATER, INSTALL, OPEN_PAGE, SKIP = range(4)

    def __init__(self, info: dict, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.info = info
        self.choice = UpdateDialog.LATER
        version = str(info.get("latest") or "")
        current = info.get("current")
        self.setWindowTitle(f"{core.APP_NAME} update")
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(12)
        icon = QApplication.windowIcon()
        if not icon.isNull():
            picture = QLabel(self)
            picture.setPixmap(icon.pixmap(48, 48))
            picture.setAlignment(Qt.AlignmentFlag.AlignTop)
            top.addWidget(picture)
        words = QVBoxLayout()
        self.title_label = QLabel(f"{core.APP_NAME} {version} is available", self)
        font = self.title_label.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.35)
        self.title_label.setFont(font)
        words.addWidget(self.title_label)
        released = core.released_text(info.get("published_at"))
        if info.get("can_install") and current:
            sub = f"You have {current} ({info.get('package_text') or 'release package'})."
        elif current:
            sub = f"You have {current}, a build that checks for updates but does not install them."
        else:
            sub = "This is a development build: it checks for updates but does not install them."
        if released:
            sub += f" Released {released}."
        self.sub_label = QLabel(sub, self)
        self.sub_label.setWordWrap(True)
        words.addWidget(self.sub_label)
        top.addLayout(words, 1)
        layout.addLayout(top)

        self.notes = QTextBrowser(self)
        self.notes.setOpenExternalLinks(True)
        self.notes.document().setDocumentMargin(10)
        notes = str(info.get("notes_markdown") or "").strip()
        if notes:
            self.notes.document().setMarkdown(
                notes,
                QTextDocument.MarkdownFeature.MarkdownDialectGitHub
                | QTextDocument.MarkdownFeature.MarkdownNoHTML,
            )
        else:
            self.notes.setPlainText("No release notes.")
        self.notes.moveCursor(QTextCursor.MoveOperation.Start)
        layout.addWidget(self.notes, 1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.install_button: Optional[QPushButton] = None
        if info.get("can_install_release"):
            self.install_button = QPushButton("Install now", self)
            self.install_button.clicked.connect(lambda: self._choose(UpdateDialog.INSTALL))
            buttons.addWidget(self.install_button)
        self.skip_button = QPushButton("Skip this version", self)
        self.skip_button.setToolTip(f"No reminders for {version}. Update > Check for Updates still shows it.")
        self.skip_button.clicked.connect(lambda: self._choose(UpdateDialog.SKIP))
        buttons.addWidget(self.skip_button)
        self.page_button: Optional[QPushButton] = None
        if info.get("html_url"):
            self.page_button = QPushButton("Open release page", self)
            self.page_button.clicked.connect(lambda: self._choose(UpdateDialog.OPEN_PAGE))
            buttons.addWidget(self.page_button)
        self.later_button = QPushButton("Later", self)
        self.later_button.clicked.connect(self.reject)
        buttons.addWidget(self.later_button)
        layout.addLayout(buttons)
        for button in (self.install_button, self.skip_button, self.page_button, self.later_button):
            if button is not None:
                button.setAutoDefault(False)
        default = self.install_button or self.page_button or self.later_button
        default.setDefault(True)
        default.setFocus()

        width, height = 680, 560
        screen = (parent.screen() if parent is not None else None) or QGuiApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            width = min(width, int(area.width() * 0.9))
            height = min(height, int(area.height() * 0.9))
        self.resize(width, height)

    def default_button(self) -> QPushButton:
        return self.install_button or self.page_button or self.later_button

    def _choose(self, choice: int) -> None:
        self.choice = choice
        self.accept()

    def reject(self) -> None:
        self.choice = UpdateDialog.LATER
        super().reject()


class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings) -> None:
        super().__init__()
        self.settings = settings
        self.package = core.read_marker()
        self.decoder = core.find_program("ld-decode", core.DECODER_ENV)
        self.updater = core.find_program("ld-decode-update", core.UPDATER_ENV)
        self.progress_info: Optional[core.DecodeProgress] = None
        self._auto_output = ""
        self._last_message = ""
        self._was_busy = False
        self._decoder_version: Optional[str] = None
        self._update_info: Optional[dict] = None
        self._check_process: Optional[QProcess] = None
        self._check_interactive = False
        self._install_process: Optional[QProcess] = None
        self._install_dialog: Optional[QProgressDialog] = None
        self._install_buffer = ""
        self._install_result: dict = {}
        self._quitting = False

        self._build_ui()
        self._build_menus()
        self._load_settings()
        self._connect()
        self._refresh_capture()
        self._refresh_command()
        self._refresh_controls()
        self._set_status("Ready" if self.decoder else "ld-decode was not found", None if self.decoder else ERROR)

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(1000)
        self.poll_timer.timeout.connect(self._poll)

        title = core.APP_NAME + (f" {self.package.version}" if self.package.version else " (development build)")
        self.setWindowTitle(title)
        headless = QGuiApplication.platformName() in ("offscreen", "minimal")
        if self.auto_check_action.isChecked() and not os.environ.get(core.NO_CHECK_ENV) and not headless:
            QTimer.singleShot(3000, lambda: self.start_update_check(False))

    # ----------------------------------------------------------------- layout

    def _build_ui(self) -> None:
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(12, 12, 12, 12)
        form.setVerticalSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.input_edit = FileDropLineEdit()
        self.input_edit.setPlaceholderText("Drop an RF capture here (.ldf, .lds, .flac, .s16, …)")
        self.input_button = QPushButton("Browse…")
        row = QHBoxLayout()
        row.addWidget(self.input_edit, 1)
        row.addWidget(self.input_button)
        form.addRow("Capture:", row)
        self.capture_label = QLabel()
        self.capture_label.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        form.addRow("", self.capture_label)

        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Base name of the output files")
        self.output_button = QPushButton("Browse…")
        row = QHBoxLayout()
        row.addWidget(self.output_edit, 1)
        row.addWidget(self.output_button)
        form.addRow("Output:", row)

        self.system_combo = QComboBox()
        self.system_combo.addItem("NTSC", "NTSC")
        self.system_combo.addItem("PAL", "PAL")
        self.system_combo.addItem("NTSC-J (black at 0 IRE)", "NTSC-J")
        form.addRow("System:", self.system_combo)

        self.format_combo = QComboBox()
        self.format_combo.addItem(core.cvbs_label("NTSC"), "cvbs")  # follows the system
        self.format_combo.addItem("TBC (16-bit)", "tbc")
        self.format_combo.setToolTip(
            "CVBS: .cvbs and .meta with WAV audio, as ld-decode writes it for the system:\n"
            "10-bit (CVBS_U10_4FSC) for PAL, 16-bit (CVBS_U16_4FSC, the 10-bit codes times 64)\n"
            "for NTSC and NTSC-J.\n"
            "TBC (16-bit): the standard .tbc and .tbc.db with .pcm audio (--tbc).")
        form.addRow("Output format:", self.format_combo)

        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(0, 256)
        self.threads_spin.setSpecialValueText("Auto")
        self.threads_spin.setToolTip("Demodulation threads (--threads). Auto: the physical cores minus two, at most 10.")
        form.addRow("Threads:", self.threads_spin)

        self.start_spin = QDoubleSpinBox()
        self.start_spin.setRange(0, 10_000_000)
        self.start_spin.setDecimals(1)
        self.start_spin.setToolTip("Rough jump to this frame of the capture (--start).")
        form.addRow("Start frame:", self.start_spin)

        self.length_spin = QSpinBox()
        self.length_spin.setRange(0, 10_000_000)
        self.length_spin.setSpecialValueText("To the end")
        self.length_spin.setToolTip("Decode at most this many frames (--length).")
        form.addRow("Length (frames):", self.length_spin)

        self.no_efm_check = QCheckBox("No digital audio (EFM)")
        self.no_analog_check = QCheckBox("No analogue audio")
        self.ac3_check = QCheckBox("AC3 audio (NTSC)")
        row = QHBoxLayout()
        for check in (self.no_efm_check, self.no_analog_check, self.ac3_check):
            row.addWidget(check)
        row.addStretch(1)
        form.addRow("Audio:", row)
        self.leadout_check = QCheckBox("Keep decoding past the lead-out")
        form.addRow("", self.leadout_check)

        self.extra_edit = QLineEdit()
        self.extra_edit.setPlaceholderText("More ld-decode options, e.g. --MTF 0.5 (Help > ld-decode Options)")
        form.addRow("More options:", self.extra_edit)

        self.command_view = QPlainTextEdit()
        self.command_view.setReadOnly(True)
        self.command_view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.command_view.setFixedHeight(self.command_view.fontMetrics().lineSpacing() * 3 + 14)
        self.copy_command_button = QPushButton("Copy")
        row = QHBoxLayout()
        row.addWidget(self.command_view, 1, Qt.AlignmentFlag.AlignTop)
        row.addWidget(self.copy_command_button, 0, Qt.AlignmentFlag.AlignTop)
        command_label = QLabel("Command:")
        command_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        command_label.setContentsMargins(0, 4, 0, 0)
        form.addRow(command_label, row)

        self.log = LogPanel()
        self.tabs = QTabWidget()
        self.tabs.addTab(page, "Decode")
        self.tabs.addTab(self.log, "Log")
        self.status_label = QLabel()
        self.status_label.setFixedWidth(430)
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.status_label.setContentsMargins(0, 0, 8, 0)
        self.tabs.setCornerWidget(self.status_label, Qt.Corner.TopRightCorner)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.start_button = QPushButton("Start")
        self.pause_button = QPushButton("Pause")
        self.stop_button = QPushButton("Stop")
        transport = QHBoxLayout()
        transport.addWidget(self.progress_bar, 1)
        transport.addWidget(self.start_button)
        transport.addWidget(self.pause_button)
        transport.addWidget(self.stop_button)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.tabs, 1)
        layout.addLayout(transport)
        self.setCentralWidget(central)
        self.setAcceptDrops(True)

        self.update_notice = QPushButton()
        self.update_notice.setFlat(True)
        self.update_notice.hide()
        self.statusBar().addPermanentWidget(self.update_notice)

        self._option_widgets = [
            self.input_edit, self.input_button, self.output_edit, self.output_button, self.system_combo,
            self.format_combo, self.threads_spin, self.start_spin, self.length_spin, self.no_efm_check,
            self.no_analog_check, self.ac3_check, self.leadout_check, self.extra_edit,
        ]
        self.resize(780, 640)

    def _build_menus(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("&File")
        self.open_action = file_menu.addAction("Open Capture…")
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_action.triggered.connect(self._browse_input)
        self.open_folder_action = file_menu.addAction("Open Output Folder")
        self.open_folder_action.triggered.connect(self._open_output_folder)
        file_menu.addSeparator()
        quit_action = file_menu.addAction("Quit")
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)

        view_menu = bar.addMenu("&View")
        self.dark_action = view_menu.addAction("Dark Mode")
        self.dark_action.setCheckable(True)

        update_menu = bar.addMenu("&Update")
        self.update_notice_action = update_menu.addAction("")
        self.update_notice_action.setVisible(False)
        self.update_notice_action.triggered.connect(self._open_noticed_update)
        self.check_action = update_menu.addAction("Check for Updates…")
        self.check_action.triggered.connect(lambda: self.start_update_check(True))
        self.auto_check_action = update_menu.addAction("Check Automatically")
        self.auto_check_action.setCheckable(True)
        self.auto_check_action.setToolTip("Once a day, a few seconds after the start")

        help_menu = bar.addMenu("&Help")
        help_menu.addAction("ld-decode Options…").triggered.connect(self._show_decoder_help)
        help_menu.addAction("Project Page").triggered.connect(
            lambda: QDesktopServices.openUrl(QUrl(core.PROJECT_URL)))
        help_menu.addAction(f"About {core.APP_NAME}").triggered.connect(self._about)

    def _connect(self) -> None:
        self.input_button.clicked.connect(self._browse_input)
        self.output_button.clicked.connect(self._browse_output)
        self.input_edit.textChanged.connect(self._input_changed)
        self.input_edit.fileDropped.connect(lambda _path: self.output_edit.setFocus())
        for signal in (
            self.output_edit.textChanged, self.extra_edit.textChanged,
            self.system_combo.currentIndexChanged, self.format_combo.currentIndexChanged,
            self.threads_spin.valueChanged, self.start_spin.valueChanged, self.length_spin.valueChanged,
            self.no_efm_check.toggled, self.no_analog_check.toggled, self.ac3_check.toggled,
            self.leadout_check.toggled,
        ):
            signal.connect(self._refresh_command)
        self.system_combo.currentIndexChanged.connect(self._refresh_capture)
        self.start_spin.valueChanged.connect(self._refresh_capture)
        self.length_spin.valueChanged.connect(self._refresh_capture)
        self.copy_command_button.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(self.command_view.toPlainText()))
        self.start_button.clicked.connect(self.start_decode)
        self.pause_button.clicked.connect(self._toggle_pause)
        self.stop_button.clicked.connect(self.log.stop)
        self.log.stateChanged.connect(self._state_changed)
        self.log.lineWritten.connect(self._line_written)
        self.dark_action.toggled.connect(self._set_dark)
        self.auto_check_action.toggled.connect(lambda on: self.settings.setValue("updates/auto", on))
        self.update_notice.clicked.connect(self._open_noticed_update)

    # --------------------------------------------------------------- settings

    def _load_settings(self) -> None:
        s = self.settings
        index = self.system_combo.findData(s.value("decode/system", "NTSC"))
        self.system_combo.setCurrentIndex(max(0, index))
        self.format_combo.setCurrentIndex(max(0, self.format_combo.findData(s.value("decode/format", "cvbs"))))
        self.threads_spin.setValue(s.value("decode/threads", 0, type=int))
        self.no_efm_check.setChecked(s.value("decode/no_efm", False, type=bool))
        self.no_analog_check.setChecked(s.value("decode/no_analog_audio", False, type=bool))
        self.ac3_check.setChecked(s.value("decode/ac3", False, type=bool))
        self.leadout_check.setChecked(s.value("decode/ignore_leadout", False, type=bool))
        self.extra_edit.setText(s.value("decode/extra", "", type=str))
        self.dark_action.setChecked(s.value("view/dark", True, type=bool))
        self.auto_check_action.setChecked(s.value("updates/auto", True, type=bool))
        geometry = s.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)

    def _save_settings(self) -> None:
        s = self.settings
        s.setValue("decode/system", self.system_combo.currentData())
        s.setValue("decode/format", self.format_combo.currentData())
        s.setValue("decode/threads", self.threads_spin.value())
        s.setValue("decode/no_efm", self.no_efm_check.isChecked())
        s.setValue("decode/no_analog_audio", self.no_analog_check.isChecked())
        s.setValue("decode/ac3", self.ac3_check.isChecked())
        s.setValue("decode/ignore_leadout", self.leadout_check.isChecked())
        s.setValue("decode/extra", self.extra_edit.text())
        s.setValue("view/dark", self.dark_action.isChecked())
        s.setValue("updates/auto", self.auto_check_action.isChecked())
        s.setValue("window/geometry", self.saveGeometry())
        s.sync()

    def _set_dark(self, dark: bool) -> None:
        apply_theme(QApplication.instance(), dark)
        self.settings.setValue("view/dark", dark)

    # ---------------------------------------------------------------- options

    def options(self) -> core.DecodeOptions:
        return core.DecodeOptions(
            input=self.input_edit.text().strip(),
            output=self.output_edit.text().strip(),
            system=self.system_combo.currentData(),
            tbc=self.format_combo.currentData() == "tbc",
            threads=self.threads_spin.value(),
            start=self.start_spin.value(),
            length=self.length_spin.value(),
            no_efm=self.no_efm_check.isChecked(),
            no_analog_audio=self.no_analog_check.isChecked(),
            ac3=self.ac3_check.isChecked(),
            ignore_leadout=self.leadout_check.isChecked(),
            extra=self.extra_edit.text(),
        )

    def set_input(self, path: str) -> None:
        self.input_edit.setText(path)

    def _input_changed(self, text: str) -> None:
        output = self.output_edit.text().strip()
        if not output or output == self._auto_output:
            self._auto_output = core.default_output(text.strip())
            self.output_edit.setText(self._auto_output)
        self._refresh_capture()
        self._refresh_command()

    def _refresh_capture(self) -> None:
        path = self.input_edit.text().strip()
        if not path or not os.path.isfile(path):
            self.capture_label.setText("")
            return
        samples, rate = core.capture_samples(path)
        if not samples:
            self.capture_label.setText(f"{core.size_text(os.path.getsize(path))}; its length is not known")
            return
        options = self.options()
        seconds = samples / rate
        frames = core.expected_frames(path, options.system, options.start, options.length) or 0.0
        length = f"{seconds:.1f} s" if seconds < 60 else core.clock_text(seconds)
        self.capture_label.setText(
            f"{length} of RF at {rate / 1e6:g} MHz: up to {frames:.0f} {options.system} frames to decode")

    def _refresh_command(self) -> None:
        self.format_combo.setItemText(0, core.cvbs_label(self.system_combo.currentData()))
        self.ac3_check.setEnabled(self.system_combo.currentData() != "PAL" and self.log.state() == IDLE)
        options = self.options()
        options.input = options.input or "<capture>"
        options.output = options.output or "<output>"
        program = str(self.decoder) if self.decoder else "ld-decode"
        try:
            text = core.shown_command(program, core.build_arguments(options))
        except ValueError as exc:
            text = f"More options: {exc}"
        self.command_view.setPlainText(text)

    def _browse_input(self) -> None:
        start = self.input_edit.text().strip() or self.settings.value("folders/input", str(Path.home()), type=str)
        path, _ = QFileDialog.getOpenFileName(self, "Open Capture", start, CAPTURE_FILTER)
        if path:
            self.settings.setValue("folders/input", str(Path(path).parent))
            self.set_input(path)

    def _browse_output(self) -> None:
        start = self.output_edit.text().strip() or self.settings.value("folders/output", str(Path.home()), type=str)
        path, _ = QFileDialog.getSaveFileName(self, "Output Base Name", start, "All files (*)")
        if path:
            path = core.default_output(path)
            for suffix in (".cvbs", ".meta", ".tbc", ".tbc.db"):
                if path.lower().endswith(suffix):
                    path = path[: -len(suffix)]
            self.settings.setValue("folders/output", str(Path(path).parent))
            self.output_edit.setText(path)

    def _open_output_folder(self) -> None:
        text = self.output_edit.text().strip() or self.input_edit.text().strip()
        folder = Path(text).parent if text else Path.home()
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def dragEnterEvent(self, event) -> None:
        if self.log.state() == IDLE and FileDropLineEdit.dropped_file(event):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        path = FileDropLineEdit.dropped_file(event)
        if path and self.log.state() == IDLE:
            event.acceptProposedAction()
            self.set_input(path)

    # ----------------------------------------------------------------- decode

    def start_decode(self) -> bool:
        """Start ld-decode with the options shown. False (after telling the
        user why) when it cannot start."""
        if self.log.busy():
            return False
        if self.decoder is None:
            QMessageBox.warning(self, core.APP_NAME, "ld-decode was not found beside this program or on PATH.")
            return False
        options = self.options()
        if not options.input or not os.path.isfile(options.input):
            QMessageBox.warning(self, core.APP_NAME, "Choose the RF capture to decode first.")
            return False
        if not options.output:
            QMessageBox.warning(self, core.APP_NAME, "Enter the base name of the output files.")
            return False
        folder = Path(options.output).parent
        if not folder.is_dir():
            QMessageBox.warning(self, core.APP_NAME, f"The output folder does not exist:\n{folder}")
            return False
        try:
            args = core.build_arguments(options)
        except ValueError as exc:
            QMessageBox.warning(self, core.APP_NAME, f"More options cannot be read: {exc}")
            return False
        existing = core.existing_outputs(options.output, options.writes_tbc())
        if existing:
            names = "\n".join(p.name for p in existing)
            answer = QMessageBox.question(
                self, core.APP_NAME, f"These files are there already and will be overwritten:\n\n{names}\n\nDecode anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return False
        self._save_settings()
        self.progress_info = core.DecodeProgress(
            options.output, options.writes_tbc(), options.system,
            core.expected_frames(options.input, options.system, options.start, options.length))
        self._last_message = ""
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        command = [str(self.decoder), *args]
        try:
            self.log.start(command, folder, core.child_environment(), core.shown_command(str(self.decoder), args))
        except RuntimeError as exc:
            self.tabs.setCurrentWidget(self.log)
            QMessageBox.critical(self, core.APP_NAME, str(exc))
            return False
        return True

    def _toggle_pause(self) -> None:
        try:
            if self.log.state() == PAUSED:
                self.log.resume()
            else:
                self.log.pause()
        except OSError as exc:
            QMessageBox.warning(self, core.APP_NAME, f"The decode could not be paused or resumed: {exc}")

    def _line_written(self, line: str) -> None:
        if self.progress_info is not None:
            self.progress_info.line(line)
        match = _LOG_PREFIX_RE.match(line)
        if match:
            self._last_message = match.group(1).strip()

    def _poll(self) -> None:
        if self.progress_info is not None and self.log.state() == RUNNING:
            self.progress_info.poll(self.log.running_time())
        self._refresh_status()

    def _state_changed(self) -> None:
        state = self.log.state()
        busy = state != IDLE
        if busy and not self.poll_timer.isActive():
            self.poll_timer.start()
        if self._was_busy and not busy:
            self._finished()
        self._was_busy = busy
        self._refresh_controls()
        if busy:
            self._refresh_status()

    def _finished(self) -> None:
        self.poll_timer.stop()
        info = self.progress_info
        if info is not None:
            info.poll(self.log.running_time())
        self.progress_bar.setRange(0, 1000)
        took = core.clock_text(self.log.running_time())
        if self.log.exit_code == 0:
            self.progress_bar.setValue(1000)
            summary = info.finished if info is not None and info.finished else f"in {took}"
            self._set_status(f"Finished: {summary}", SUCCESS)
        elif self.log.outcome == "stopped":
            self._set_status(f"Stopped after {took}", WARNING)
        else:
            self._set_status(f"ld-decode {self.log.outcome}", ERROR)
            self.tabs.setCurrentWidget(self.log)

    def _refresh_status(self) -> None:
        state = self.log.state()
        info = self.progress_info
        progress = info.text() if info is not None else ""
        clock = core.clock_text(self.log.running_time())
        if state == STOPPING:
            self._set_status("Stopping: ld-decode closes its files…", WARNING)
            return
        if state == PAUSED:
            self._set_status(f"Paused: {progress or self._last_message} ({clock})", WARNING)
            return
        if state != RUNNING:
            return
        fraction = info.fraction() if info is not None else None
        if fraction is None:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, 1000)
            self.progress_bar.setValue(int(fraction * 1000))
        self._set_status(f"Decoding: {progress or self._last_message or 'starting'} ({clock})", None)

    def _set_status(self, text: str, colour: Optional[str]) -> None:
        metrics = self.status_label.fontMetrics()
        shown = metrics.elidedText(text, Qt.TextElideMode.ElideRight, self.status_label.width() - 12)
        self.status_label.setText(shown)
        self.status_label.setToolTip(text if shown != text else "")
        self.status_label.setStyleSheet(f"color: {colour};" if colour else "")

    def _refresh_controls(self) -> None:
        state = self.log.state()
        idle = state == IDLE
        self.start_button.setEnabled(idle and self.decoder is not None)
        self.pause_button.setEnabled(state in (RUNNING, PAUSED))
        self.pause_button.setText("Resume" if state == PAUSED else "Pause")
        self.stop_button.setEnabled(not idle)
        self.stop_button.setText("End Now" if state == STOPPING else "Stop")
        for widget in self._option_widgets:
            widget.setEnabled(idle)
        self.open_action.setEnabled(idle)
        self._refresh_command()

    # ----------------------------------------------------------------- update

    def start_update_check(self, interactive: bool) -> None:
        """Ask ld-decode-update for the newest release. The automatic check
        (interactive=False) shows no window: a newer version that was not
        skipped puts a notice in the status bar and the Update menu."""
        if self.updater is None:
            if interactive:
                QMessageBox.warning(self, f"{core.APP_NAME} update",
                                    "ld-decode-update was not found beside this program or on PATH.")
            return
        if self._check_process is not None:
            self._check_interactive = self._check_interactive or interactive
            return
        process = QProcess(self)
        process.setProgram(str(self.updater))
        process.setArguments(["check", "--json"] + ([] if interactive else ["--auto"]))
        process.setProcessEnvironment(process_environment())
        process.setStandardInputFile(QProcess.nullDevice())
        process.finished.connect(lambda *_: self._check_finished(process))
        # A program that does not start emits no finished().
        process.errorOccurred.connect(
            lambda error: self._check_finished(process) if error == QProcess.ProcessError.FailedToStart else None)
        self._check_process = process
        self._check_interactive = interactive
        if interactive:
            self.statusBar().showMessage("Checking for updates…")
        with core.host_dll_search_path():
            process.start()

    def _cancel_check(self) -> None:
        process = self._check_process
        if process is None:
            return
        self._check_process = None
        try:
            process.finished.disconnect()
        except TypeError:
            pass
        process.kill()
        process.waitForFinished(3000)
        process.deleteLater()

    def _check_finished(self, process: QProcess) -> None:
        if process is not self._check_process:
            return
        self._check_process = None
        interactive = self._check_interactive
        out = bytes(process.readAllStandardOutput()).decode("utf-8", "replace")
        err = bytes(process.readAllStandardError()).decode("utf-8", "replace").strip()
        code = process.exitCode()
        failed_to_start = process.error() == QProcess.ProcessError.FailedToStart
        process.deleteLater()
        self.statusBar().clearMessage()
        found = core.parse_json_lines(out)
        info = found[-1] if found else None
        if failed_to_start or info is None or info.get("event") == "error":
            if failed_to_start:
                reason = f"{self.updater} did not start"
            else:
                reason = (info or {}).get("message") or (
                    err.splitlines()[-1] if err else f"ld-decode-update exited with {code}")
            if interactive:
                QMessageBox.warning(self, f"{core.APP_NAME} update", f"The update check failed: {reason}")
            return
        self.handle_update_check(info, interactive)

    def handle_update_check(self, info: dict, interactive: bool) -> None:
        if not info.get("due", True):
            return
        latest = info.get("latest")
        if latest and info.get("newer") and not info.get("skipped"):
            self._update_info = info
            self._show_notice(info)
        if not interactive:
            return
        if not latest:
            QMessageBox.information(self, f"{core.APP_NAME} update", "No published ld-decode-rust release was found.")
        elif info.get("newer") or not info.get("current"):
            self.show_update_dialog(info)
        else:
            QMessageBox.information(self, f"{core.APP_NAME} update",
                                    f"{core.APP_NAME} {info.get('current')} is up to date.")

    def _show_notice(self, info: dict) -> None:
        text = f"⬆ {core.APP_NAME} {info.get('latest')} is available"
        self.update_notice.setText(text)
        self.update_notice.show()
        self.update_notice_action.setText(text)
        self.update_notice_action.setVisible(True)

    def _hide_notice(self) -> None:
        self.update_notice.hide()
        self.update_notice_action.setVisible(False)

    def _open_noticed_update(self) -> None:
        if self._update_info:
            self.show_update_dialog(self._update_info)

    def show_update_dialog(self, info: dict) -> None:
        dialog = UpdateDialog(info, self)
        grab = os.environ.get(core.GRAB_DIR_ENV, "").strip()
        if grab:
            QTimer.singleShot(400, lambda: dialog.grab().save(str(Path(grab) / "update-dialog.png")))
        dialog.exec()
        version = str(info.get("latest") or "")
        if dialog.choice == UpdateDialog.INSTALL:
            self.install_update(info)
        elif dialog.choice == UpdateDialog.SKIP:
            self._skip_version(version)
        elif dialog.choice == UpdateDialog.OPEN_PAGE and info.get("html_url"):
            QDesktopServices.openUrl(QUrl(str(info["html_url"])))

    def _skip_version(self, version: str) -> None:
        if self.updater is not None:
            try:
                result = run_quiet([str(self.updater), "skip", version], timeout=30)
                if result.returncode != 0:
                    raise OSError(result.stderr.strip() or f"exit code {result.returncode}")
            except (OSError, subprocess.SubprocessError) as exc:
                QMessageBox.warning(self, f"{core.APP_NAME} update", f"The version could not be skipped: {exc}")
                return
        self._hide_notice()

    def install_update(self, info: dict) -> None:
        """Download, check and install the release through ld-decode-update,
        then quit: the new version is started by the updater (or, on
        Windows, by its helper once this program has exited)."""
        if self.updater is None or self._install_process is not None:
            return
        if self.log.busy():
            QMessageBox.information(self, f"{core.APP_NAME} update",
                                    "A decode is running. Install the update when it has finished, or stop it first.")
            return
        self._cancel_check()
        version = str(info.get("latest") or "")
        args = ["install", "--yes", "--version", version, "--progress-json", "--wait-pid", str(os.getpid())]
        relaunch = core.relaunch_command(info)
        if relaunch and relaunch[0]:
            args += ["--relaunch", relaunch[0]]
            for extra in relaunch[1:]:
                args += ["--relaunch-arg", extra]
        process = QProcess(self)
        process.setProgram(str(self.updater))
        process.setArguments(args)
        process.setProcessEnvironment(process_environment())
        process.setStandardInputFile(QProcess.nullDevice())
        process.readyReadStandardOutput.connect(self._install_output)
        process.finished.connect(self._install_finished)
        process.errorOccurred.connect(
            lambda error: self._install_finished() if error == QProcess.ProcessError.FailedToStart else None)
        self._install_process = process
        self._install_buffer = ""
        self._install_result = {"version": version, "stderr": ""}

        dialog = QProgressDialog(f"Downloading {core.APP_NAME} {version}…", "Cancel", 0, 0, self)
        dialog.setWindowTitle(f"{core.APP_NAME} update")
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.canceled.connect(self._cancel_install)
        self._install_dialog = dialog
        dialog.show()
        with core.host_dll_search_path():
            process.start()

    def _install_output(self) -> None:
        process = self._install_process
        if process is None:
            return
        self._install_buffer += bytes(process.readAllStandardOutput()).decode("utf-8", "replace")
        *lines, self._install_buffer = self._install_buffer.split("\n")
        for event in core.parse_json_lines("\n".join(lines)):
            self._install_event(event)

    def _install_event(self, event: dict) -> None:
        kind = event.get("event")
        dialog = self._install_dialog
        version = self._install_result.get("version", "")
        if kind == "progress" and dialog is not None:
            got = int(event.get("got") or 0)
            total = event.get("total")
            if total:
                dialog.setRange(0, 1000)
                dialog.setValue(min(1000, int(got * 1000 / int(total))))
                amount = f"{core.size_text(got)} of {core.size_text(int(total))}"
            else:
                amount = core.size_text(got)
            dialog.setLabelText(f"Downloading {core.APP_NAME} {version}…\n{amount}")
        elif kind == "verified" and dialog is not None:
            dialog.setRange(0, 0)
            dialog.setLabelText(f"Checked against {event.get('source') or 'its SHA-256'}.\nInstalling {core.APP_NAME} {version}…")
            dialog.setCancelButton(None)
        elif kind in ("installed", "helper", "up-to-date", "error"):
            self._install_result["event"] = event

    def _close_install_dialog(self) -> None:
        dialog = self._install_dialog
        self._install_dialog = None
        if dialog is not None:
            # closeEvent emits canceled(): disconnect first, or a failure
            # would be reported as a cancel.
            try:
                dialog.canceled.disconnect()
            except TypeError:
                pass
            dialog.close()
            dialog.deleteLater()

    def _cancel_install(self) -> None:
        process = self._install_process
        if process is None:
            return
        self._install_result["cancelled"] = True
        process.kill()

    def _install_finished(self, *_args) -> None:
        process = self._install_process
        if process is None:
            return
        self._install_output()
        if self._install_buffer.strip():
            for event in core.parse_json_lines(self._install_buffer):
                self._install_event(event)
            self._install_buffer = ""
        stderr = bytes(process.readAllStandardError()).decode("utf-8", "replace").strip()
        self._install_process = None
        process.deleteLater()
        self._close_install_dialog()
        result = self._install_result
        event = result.get("event") or {}
        kind = event.get("event")
        title = f"{core.APP_NAME} update"
        if result.get("cancelled"):
            self.statusBar().showMessage("The update was cancelled.", 8000)
        elif kind in ("installed", "helper"):
            # The updater has started the new version (or its helper will,
            # once this process has exited): quit now.
            self._quitting = True
            self._save_settings()
            QApplication.instance().quit()
        elif kind == "up-to-date":
            QMessageBox.information(self, title, f"{core.APP_NAME} {event.get('version')} is up to date.")
        else:
            reason = event.get("message") or (stderr.splitlines()[-1] if stderr else "ld-decode-update stopped without a result")
            QMessageBox.warning(self, title, f"The update was not installed: {reason}")

    # ------------------------------------------------------------------- help

    def decoder_version(self) -> str:
        if self._decoder_version is None:
            self._decoder_version = "not found"
            if self.decoder is not None:
                try:
                    result = run_quiet([str(self.decoder), "--version"], timeout=30)
                    self._decoder_version = (result.stdout.strip() or result.stderr.strip() or "?").splitlines()[0]
                except (OSError, subprocess.SubprocessError) as exc:
                    self._decoder_version = f"does not run ({exc})"
        return self._decoder_version

    def _show_decoder_help(self) -> None:
        if self.decoder is None:
            QMessageBox.warning(self, core.APP_NAME, "ld-decode was not found beside this program or on PATH.")
            return
        try:
            text = run_quiet([str(self.decoder), "--help"], timeout=30).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            text = f"ld-decode --help did not run: {exc}"
        dialog = QDialog(self)
        dialog.setWindowTitle("ld-decode Options")
        view = QPlainTextEdit(dialog)
        view.setReadOnly(True)
        view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        view.setPlainText(text)
        close = QPushButton("Close", dialog)
        close.clicked.connect(dialog.accept)
        layout = QVBoxLayout(dialog)
        layout.addWidget(view, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(close)
        layout.addLayout(row)
        dialog.resize(820, 620)
        dialog.exec()

    def _about(self) -> None:
        box = QMessageBox(self)
        box.setWindowTitle(f"About {core.APP_NAME}")
        box.setIconPixmap(QApplication.windowIcon().pixmap(64, 64))
        box.setTextFormat(Qt.TextFormat.PlainText)
        package = self.package.package or "no package marker"
        box.setText(f"{self.package.describe()} ({package})")
        box.setInformativeText(
            f"ld-decode {self.decoder_version()}\n"
            f"Decoder: {self.decoder or 'not found'}\n"
            f"Updater: {self.updater or 'not found'}\n"
            f"PyQt {PYQT_VERSION_STR}, Qt {qVersion()}\n\n{core.PROJECT_URL}")
        box.exec()

    # ------------------------------------------------------------------ close

    def closeEvent(self, event) -> None:
        if self._quitting:
            event.accept()
            return
        if self.log.busy():
            answer = QMessageBox.question(
                self, core.APP_NAME, "A decode is running. Stop it and quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.log.shutdown()
        if self._install_process is not None:
            self._install_result["cancelled"] = True
            self._install_process.kill()
            self._install_process.waitForFinished(3000)
        self._cancel_check()
        self._save_settings()
        event.accept()


def run_selftest(app: QApplication, window: MainWindow, report: str, bundle_only: bool = False) -> int:
    """Checks a build without a display: Qt and its platform plugin load from
    the bundle, the icon is there and, unless `bundle_only` (the GUI alone,
    before it is packaged), ld-decode and ld-decode-update run and the
    updater sees the same package as the marker."""
    lines: list[str] = []
    problems: list[str] = []
    lines.append(f"{window.package.describe()} ({window.package.package or 'no package marker'})")
    lines.append(f"PyQt {PYQT_VERSION_STR}, Qt {qVersion()}, platform {QGuiApplication.platformName()}")
    window.show()
    app.processEvents()
    if app.windowIcon().isNull():
        problems.append("the window icon did not load")
    if any(name.startswith("_PYI_") for name in core.child_environment()):
        problems.append("programs started from the GUI would inherit the bundle's _PYI_ variables")
    bundle = core.bundle_dir()
    if bundle is not None:
        qt_plugins = os.environ.get("QT_PLUGIN_PATH", "")
        if not core._inside(qt_plugins, bundle):
            problems.append(f"Qt looks for plugins outside the bundle ({qt_plugins!r})")
        lines.append(f"bundle: {bundle}")
    if bundle_only:
        pass
    elif window.decoder is None:
        problems.append("ld-decode was not found")
    else:
        version = window.decoder_version()
        lines.append(f"ld-decode {version} ({window.decoder})")
        if not version[:1].isdigit():
            problems.append(f"ld-decode --version printed {version!r}")
    if bundle_only:
        pass
    elif window.updater is None:
        problems.append("ld-decode-update was not found")
    else:
        try:
            result = run_quiet([str(window.updater), "info", "--json"], timeout=30)
            found = core.parse_json_lines(result.stdout)
            if not found:
                raise ValueError(result.stderr.strip() or "no JSON")
            info = found[-1]
            lines.append(f"ld-decode-update: package {info.get('package')}, version {info.get('current')}, "
                         f"can install {info.get('can_install')}")
            if window.package.package and info.get("package") != window.package.package:
                problems.append(f"the updater sees {info.get('package')!r}, the marker says {window.package.package!r}")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            problems.append(f"ld-decode-update info --json failed: {exc}")
    sample = core.build_arguments(core.DecodeOptions(input="in.ldf", output="out", system="PAL", tbc=True))
    if sample != ["--PAL", "--tbc", "in.ldf", "out"]:
        problems.append(f"unexpected command line {sample}")
    lines += [f"SELFTEST FAIL: {p}" for p in problems]
    lines.append("SELFTEST FAIL" if problems else "SELFTEST OK")
    text = "\n".join(lines)
    if sys.stdout is not None:
        print(text, flush=True)
    if report:
        Path(report).write_text(text + "\n", encoding="utf-8")
    window._quitting = True
    window.close()
    return 1 if problems else 0


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    bundle_only = "--selftest-bundle" in argv
    selftest = bundle_only or "--selftest" in argv
    report = ""
    if "--selftest-report" in argv:
        at = argv.index("--selftest-report")
        report = argv[at + 1] if at + 1 < len(argv) else ""
        del argv[at:at + 2]
    if selftest:
        argv = [arg for arg in argv if arg not in ("--selftest", "--selftest-bundle")]
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ[core.NO_CHECK_ENV] = "1"
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ld-decode-rust.gui")
        except (AttributeError, OSError):
            pass
    QApplication.setApplicationName(core.GUI_NAME)
    QApplication.setOrganizationName(core.ORGANIZATION)
    app = QApplication(argv)
    if sys.platform.startswith("linux"):
        app.setDesktopFileName("ld-decode-rust")
    app.setWindowIcon(app_icon())
    settings = make_settings()
    apply_theme(app, settings.value("view/dark", True, type=bool))
    window = MainWindow(settings)
    if selftest:
        return run_selftest(app, window, report, bundle_only)
    window.show()
    captures = [arg for arg in argv[1:] if not arg.startswith("-")]
    if captures:
        window.set_input(captures[0])
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
