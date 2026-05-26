import sys
import os
import subprocess
from pathlib import Path
from typing import List, Optional

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame,
    QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QProgressBar,
    QLineEdit, QTableWidget, QTableWidgetItem, QHeaderView,
    QFileDialog, QMessageBox,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QPalette, QColor

from analyzer import HighlightAnalyzer, HighlightMoment

# ── Dark palette ─────────────────────────────────────────────────────────────

def _dark_palette() -> QPalette:
    p = QPalette()
    p.setColor(QPalette.ColorRole.Window,          QColor(26, 26, 26))
    p.setColor(QPalette.ColorRole.WindowText,      QColor(255, 255, 255))
    p.setColor(QPalette.ColorRole.Base,            QColor(38, 38, 38))
    p.setColor(QPalette.ColorRole.AlternateBase,   QColor(44, 44, 44))
    p.setColor(QPalette.ColorRole.Text,            QColor(255, 255, 255))
    p.setColor(QPalette.ColorRole.Button,          QColor(45, 45, 45))
    p.setColor(QPalette.ColorRole.ButtonText,      QColor(255, 255, 255))
    p.setColor(QPalette.ColorRole.Highlight,       QColor(232, 64, 87))
    p.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    return p


STYLE = """
QWidget { font-family: -apple-system, 'Helvetica Neue', Arial; color: white; }

QPushButton {
    background: #2d2d2d; color: white; border: none;
    border-radius: 6px; padding: 7px 14px; font-size: 13px;
}
QPushButton:hover   { background: #3a3a3a; }
QPushButton:disabled { color: #555; background: #252525; }

QPushButton#accent {
    background: #E84057; font-size: 14px; font-weight: bold; padding: 12px;
}
QPushButton#accent:hover    { background: #C0303F; }
QPushButton#accent:disabled { background: #5a2530; color: #888; }
QPushButton#blue  { background: #2196F3; }
QPushButton#blue:hover { background: #1565C0; }

QSlider::groove:horizontal { height: 4px; background: #3a3a3a; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #E84057; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #E84057; border: none;
    width: 14px; height: 14px; border-radius: 7px; margin: -5px 0;
}

QProgressBar {
    background: #2a2a2a; border: none; border-radius: 3px; text-align: center;
}
QProgressBar::chunk { background: #E84057; border-radius: 3px; }

QTableWidget {
    background: #262626; color: white; border: none;
    gridline-color: #333; font-size: 12px;
    alternate-background-color: #2c2c2c;
}
QTableWidget::item:selected { background: #E84057; color: white; }
QHeaderView::section {
    background: #1e1e1e; color: #888; border: none;
    border-bottom: 1px solid #333; padding: 8px; font-weight: bold;
}
QScrollBar:vertical { background: #1e1e1e; width: 8px; border-radius: 4px; }
QScrollBar::handle:vertical { background: #444; border-radius: 4px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }

QLineEdit {
    background: #2d2d2d; color: white;
    border: 1px solid #3a3a3a; border-radius: 4px; padding: 4px 8px; font-size: 12px;
}
"""


# ── Worker threads ────────────────────────────────────────────────────────────

class AnalyzeWorker(QThread):
    progress = pyqtSignal(float, str)
    finished = pyqtSignal(list)
    error    = pyqtSignal(str)

    def __init__(self, video_path: str, sensitivity: float):
        super().__init__()
        self.video_path = video_path
        self.sensitivity = sensitivity

    def run(self):
        try:
            az = HighlightAnalyzer(sensitivity=self.sensitivity)
            moments = az.analyze(self.video_path,
                lambda p, m: self.progress.emit(p, m))
            self.finished.emit(moments)
        except Exception as e:
            self.error.emit(str(e))


class ExtractWorker(QThread):
    progress = pyqtSignal(float, str)
    finished = pyqtSignal(list)
    error    = pyqtSignal(str)

    def __init__(self, video_path, moments, out_dir, before, after):
        super().__init__()
        self.video_path = video_path
        self.moments    = moments
        self.out_dir    = out_dir
        self.before     = before
        self.after      = after

    def run(self):
        try:
            az = HighlightAnalyzer()
            clips = az.extract_clips(
                self.video_path, self.moments, self.out_dir,
                before_sec=self.before, after_sec=self.after,
                progress_callback=lambda p, m: self.progress.emit(p, m))
            self.finished.emit(clips)
        except Exception as e:
            self.error.emit(str(e))


# ── Helpers ───────────────────────────────────────────────────────────────────

def fmt_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _hr() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setStyleSheet("color: #2c2c2c; margin: 4px 0;")
    return line


def _sec_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet("font-size: 12px; font-weight: bold; color: #cccccc;")
    return lbl


# ── Main window ───────────────────────────────────────────────────────────────

class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("⚡ 롤 하이라이트 캐치")
        self.resize(980, 700)
        self.setMinimumSize(800, 560)

        self.video_path: Optional[str] = None
        self.output_dir: Optional[str] = None
        self.moments:    List[HighlightMoment] = []
        self._worker:    Optional[QThread] = None

        self._build()

    # ── Layout ───────────────────────────────────────────────────────────

    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        root.setStyleSheet("background: #1a1a1a;")
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._sidebar())
        layout.addWidget(self._main_panel(), stretch=1)

    def _sidebar(self) -> QFrame:
        sb = QFrame()
        sb.setFixedWidth(242)
        sb.setStyleSheet("background: #181818; border-right: 1px solid #272727;")
        ly = QVBoxLayout(sb)
        ly.setContentsMargins(16, 22, 16, 16)
        ly.setSpacing(4)

        # Title
        t = QLabel("⚡ 하이라이트 캐치")
        t.setStyleSheet("font-size: 17px; font-weight: bold;")
        ly.addWidget(t)
        s = QLabel("롤 방송 영상 자동 하이라이트 추출")
        s.setStyleSheet("font-size: 10px; color: #555;")
        ly.addWidget(s)
        ly.addWidget(_hr())

        # File select
        ly.addWidget(_sec_label("영상 파일"))
        fb = QPushButton("📂  파일 선택")
        fb.clicked.connect(self._pick_file)
        ly.addWidget(fb)
        self.file_lbl = QLabel("선택된 파일 없음")
        self.file_lbl.setStyleSheet("font-size: 10px; color: #555;")
        self.file_lbl.setWordWrap(True)
        ly.addWidget(self.file_lbl)
        ly.addWidget(_hr())

        # Sensitivity
        ly.addWidget(_sec_label("감지 감도"))
        self.sens_slider = QSlider(Qt.Orientation.Horizontal)
        self.sens_slider.setRange(10, 90)
        self.sens_slider.setValue(50)
        self.sens_slider.setFixedHeight(22)
        ly.addWidget(self.sens_slider)

        row = QHBoxLayout()
        lw = QLabel("낮음"); lw.setStyleSheet("font-size: 9px; color: #444;")
        self.sens_val = QLabel("50%"); self.sens_val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hi = QLabel("높음"); hi.setStyleSheet("font-size: 9px; color: #444;")
        row.addWidget(lw); row.addWidget(self.sens_val, 1); row.addWidget(hi)
        ly.addLayout(row)
        self.sens_slider.valueChanged.connect(lambda v: self.sens_val.setText(f"{v}%"))

        hint = QLabel("높을수록 약한 하이라이트도 감지합니다.")
        hint.setStyleSheet("font-size: 9px; color: #444;")
        hint.setWordWrap(True)
        ly.addWidget(hint)
        ly.addWidget(_hr())

        # Clip padding
        ly.addWidget(_sec_label("클립 여유분 (초)"))
        self.before_edit = QLineEdit("5")
        self.after_edit  = QLineEdit("10")
        for label, edit in [("앞  (이전 여유)", self.before_edit), ("뒤  (이후 여유)", self.after_edit)]:
            r = QHBoxLayout()
            lbl = QLabel(label); lbl.setStyleSheet("font-size: 11px;")
            edit.setFixedWidth(54)
            edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
            r.addWidget(lbl); r.addStretch(); r.addWidget(edit)
            ly.addLayout(r)
        ly.addWidget(_hr())

        # Output folder
        ly.addWidget(_sec_label("저장 폴더"))
        ob = QPushButton("📁  폴더 선택")
        ob.clicked.connect(self._pick_output)
        ly.addWidget(ob)
        self.out_lbl = QLabel("영상과 같은 폴더")
        self.out_lbl.setStyleSheet("font-size: 10px; color: #555;")
        self.out_lbl.setWordWrap(True)
        ly.addWidget(self.out_lbl)

        ly.addStretch()

        # Analyze button
        self.analyze_btn = QPushButton("▶   분석 시작")
        self.analyze_btn.setObjectName("accent")
        self.analyze_btn.setFixedHeight(46)
        self.analyze_btn.clicked.connect(self._start_analysis)
        ly.addWidget(self.analyze_btn)

        return sb

    def _main_panel(self) -> QWidget:
        panel = QWidget()
        panel.setStyleSheet("background: #1e1e1e;")
        ly = QVBoxLayout(panel)
        ly.setContentsMargins(12, 12, 12, 12)
        ly.setSpacing(8)

        # Status bar
        stat = QFrame()
        stat.setFixedHeight(42)
        stat.setStyleSheet("background: #242424; border-radius: 8px;")
        stat_ly = QHBoxLayout(stat)
        stat_ly.setContentsMargins(14, 0, 14, 0)
        self.stat_lbl = QLabel("영상 파일을 선택하고 분석을 시작하세요.")
        self.stat_lbl.setStyleSheet("font-size: 12px; color: #cccccc;")
        stat_ly.addWidget(self.stat_lbl)
        ly.addWidget(stat)

        # Progress bar
        self.prog = QProgressBar()
        self.prog.setFixedHeight(5)
        self.prog.setTextVisible(False)
        self.prog.setRange(0, 1000)
        self.prog.setValue(0)
        self.prog.hide()
        ly.addWidget(self.prog)

        # Results panel
        res = QFrame()
        res.setStyleSheet("background: #242424; border-radius: 8px;")
        res_ly = QVBoxLayout(res)
        res_ly.setContentsMargins(14, 12, 14, 14)

        hdr = QHBoxLayout()
        self.count_lbl = QLabel("결과 (0개)")
        self.count_lbl.setStyleSheet("font-size: 13px; font-weight: bold;")
        hdr.addWidget(self.count_lbl)
        hdr.addStretch()

        self.sel_btn = QPushButton("선택 추출")
        self.sel_btn.setFixedSize(90, 30)
        self.sel_btn.setEnabled(False)
        self.sel_btn.clicked.connect(self._extract_selected)
        hdr.addWidget(self.sel_btn)

        self.all_btn = QPushButton("전체 추출")
        self.all_btn.setObjectName("blue")
        self.all_btn.setFixedSize(90, 30)
        self.all_btn.setEnabled(False)
        self.all_btn.clicked.connect(self._extract_all)
        hdr.addWidget(self.all_btn)
        res_ly.addLayout(hdr)

        # Table
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["시간", "점수", "감지 이유"])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 85)
        self.table.setColumnWidth(1, 65)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.selectionModel().selectionChanged.connect(self._on_select)
        res_ly.addWidget(self.table)

        ly.addWidget(res, stretch=1)
        return panel

    # ── File pickers ─────────────────────────────────────────────────────

    def _pick_file(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "영상 파일 선택", "",
            "동영상 파일 (*.mp4 *.mkv *.avi *.mov *.flv *.wmv *.ts);;전체 파일 (*.*)")
        if p:
            self.video_path = p
            name = Path(p).name
            self.file_lbl.setText(name if len(name) <= 30 else name[:27] + "...")
            self.file_lbl.setStyleSheet("font-size: 10px; color: white;")

    def _pick_output(self):
        p = QFileDialog.getExistingDirectory(self, "저장 폴더 선택")
        if p:
            self.output_dir = p
            display = p if len(p) <= 30 else "..." + p[-27:]
            self.out_lbl.setText(display)
            self.out_lbl.setStyleSheet("font-size: 10px; color: white;")

    # ── Analysis ─────────────────────────────────────────────────────────

    def _set_working(self, on: bool):
        self.analyze_btn.setText("분석 중..." if on else "▶   분석 시작")
        self.analyze_btn.setEnabled(not on)

    def _set_progress(self, value: float, msg: str):
        self.prog.setValue(int(value * 1000))
        self.stat_lbl.setText(msg)

    def _start_analysis(self):
        if not self.video_path:
            QMessageBox.warning(self, "경고", "영상 파일을 먼저 선택하세요.")
            return

        self._set_working(True)
        self.all_btn.setEnabled(False)
        self.sel_btn.setEnabled(False)
        self.moments.clear()
        self.table.setRowCount(0)
        self.count_lbl.setText("결과 (0개)")
        self.prog.setValue(0)
        self.prog.show()

        self._worker = AnalyzeWorker(self.video_path, self.sens_slider.value() / 100.0)
        self._worker.progress.connect(self._set_progress)
        self._worker.finished.connect(self._analysis_done)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _analysis_done(self, moments: list):
        self.moments = moments
        self._set_working(False)
        self.prog.setValue(1000)

        for i, m in enumerate(moments):
            self.table.insertRow(i)
            self.table.setRowHeight(i, 34)
            for col, val in enumerate([
                fmt_time(m.timestamp),
                f"{int(m.score * 100)}%",
                "  +  ".join(m.reasons),
            ]):
                item = QTableWidgetItem(val)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter if col < 2
                    else Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, col, item)

        n = len(moments)
        self.count_lbl.setText(f"결과 ({n}개)")
        self.stat_lbl.setText(f"분석 완료 — {n}개 하이라이트 감지됨")
        if n:
            self.all_btn.setEnabled(True)
        QTimer.singleShot(2500, self.prog.hide)

    def _on_error(self, msg: str):
        self._set_working(False)
        self.prog.hide()
        self.stat_lbl.setText("오류 발생")
        QMessageBox.critical(self, "오류", f"분석 실패:\n{msg}")

    # ── Extraction ───────────────────────────────────────────────────────

    def _on_select(self):
        self.sel_btn.setEnabled(bool(self.table.selectedItems()))

    def _extract_selected(self):
        rows = sorted(set(i.row() for i in self.table.selectedItems()))
        if rows:
            self._do_extract([self.moments[r] for r in rows])

    def _extract_all(self):
        if self.moments:
            self._do_extract(self.moments)

    def _do_extract(self, moments: List[HighlightMoment]):
        try:
            before = float(self.before_edit.text())
            after  = float(self.after_edit.text())
        except ValueError:
            QMessageBox.warning(self, "경고", "클립 여유분 값이 올바른 숫자인지 확인하세요.")
            return

        out_dir = self.output_dir or str(Path(self.video_path).parent)
        self._set_working(True)
        self.all_btn.setEnabled(False)
        self.sel_btn.setEnabled(False)
        self.prog.setValue(0)
        self.prog.show()

        self._worker = ExtractWorker(self.video_path, moments, out_dir, before, after)
        self._worker.progress.connect(self._set_progress)
        self._worker.finished.connect(self._extract_done)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _extract_done(self, clips: list):
        self._set_working(False)
        self.prog.setValue(1000)
        n = len(clips)
        out_dir = self.output_dir or str(Path(self.video_path).parent)
        self.stat_lbl.setText(f"추출 완료 — {n}개 클립 저장됨")
        if self.moments:
            self.all_btn.setEnabled(True)
        QTimer.singleShot(2500, self.prog.hide)

        if n:
            reply = QMessageBox.question(
                self, "완료",
                f"{n}개 클립이 저장되었습니다.\n\n폴더를 여시겠습니까?\n{out_dir}")
            if reply == QMessageBox.StandardButton.Yes:
                self._open_folder(out_dir)
        else:
            QMessageBox.warning(self, "추출 실패",
                "클립을 추출하지 못했습니다.\n\nffmpeg가 설치되어 있는지 확인하세요:\n  brew install ffmpeg")

    @staticmethod
    def _open_folder(path: str):
        if sys.platform == "darwin":
            subprocess.run(["open", path])
        elif sys.platform == "win32":
            subprocess.run(["explorer", path])
        else:
            subprocess.run(["xdg-open", path])


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setPalette(_dark_palette())
    app.setStyleSheet(STYLE)

    window = App()
    window.show()
    sys.exit(app.exec())
