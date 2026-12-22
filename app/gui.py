"""界面：拖入/导入 -> 手动开始分析 -> 选人 -> 调规则 -> 勾片段 -> 成片预览 / 原片检查 -> 导出。"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QLibraryInfo, QObject, QPointF, QRectF, Qt, QThread, QTimer, QTranslator, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QDoubleSpinBox,
                               QFileDialog, QFrame, QGraphicsBlurEffect, QGraphicsOpacityEffect, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMainWindow, QSizePolicy,
                               QMessageBox, QProgressBar, QProxyStyle, QPushButton, QScrollArea, QSlider, QSpinBox, QStyle,
                               QStackedWidget, QToolTip, QVBoxLayout, QWidget)

from . import rules as R
from .engine import NO_WINDOW, ROOT, Analyzer, VideoInfo, accel_name, cache_dir, cache_path, probe, trt_ready
from .export import part_paths
from .headpose import HeadPose
from .lang import L, UserError, many, set_lang

OUT_ROOT = str(Path.home() / "Videos" / "正脸剪辑2")   # 默认导出文件夹

BIN = ROOT / "bin"
os.environ["PATH"] = str(BIN) + os.pathsep + os.environ.get("PATH", "")
if hasattr(os, "add_dll_directory") and BIN.exists():
    os.add_dll_directory(str(BIN))
# 注意：不在这里 import mpv。libmpv 有 127MB，等窗口出来以后再加载（见 LazyPlayer），开软件更快。

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".ts", ".flv", ".webm", ".wmv", ".mts", ".m2ts"}
ICON_VOL, ICON_MUTE, ICON_PLAY, ICON_PAUSE = "\uE767", "\uE74F", "\uE768", "\uE769"  # Segoe MDL2 Assets 图标
ICON_FOLDER = "\uED25"
C_KEEP, C_BAD, C_ABSENT = "#3DDC97", "#F2A33A", "#5b6472"
C_REMOVED = "#d9534f"   # 删掉的段

STYLE = """
* { font-family: "Microsoft YaHei", "Segoe UI"; font-size: 13px; color: #EEF1F5; }
QMainWindow, QWidget#root, QWidget#page { background: #101216; }
QMessageBox, QDialog { background: #181C22; }
QFrame#panel { background: #181C22; border: 1px solid #2E3642; border-radius: 8px; }
QFrame#bar { background: #101216; border-bottom: 1px solid #2E3642; }
QFrame#foot { background: #13161b; border-top: 1px solid #2E3642; }
QFrame#fbox { background: #181C22; border: 1px solid #2E3642; border-radius: 10px; }
QPushButton#go { background: #3D8BFD; border: none; border-radius: 10px; }
QPushButton#go:hover { background: #5a9dfd; }
QPushButton#go:disabled { background: #2a3340; }
QLabel#gpu { background: #11261d; border: 1px solid #23573f; border-radius: 15px; padding: 4px 14px; color: #bff3dc; font-size: 13px; }
QLabel#stat { background: #141a22; border: 1px solid #2E3642; border-radius: 8px; padding: 6px 18px; }
QProgressBar#bigprog { border-radius: 9px; background: #222831; border: 1px solid #2E3642; }
QProgressBar#bigprog::chunk { border-radius: 8px; background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3D8BFD, stop:1 #5fb0ff); }
QSlider#big::groove:horizontal { height: 10px; border-radius: 5px; }
QSlider#big::sub-page:horizontal { border-radius: 5px; }
QSlider#big::handle:horizontal { background: #FFFFFF; width: 22px; margin: -6px 0; border-radius: 11px; }
QLabel#h { font-size: 14px; font-weight: bold; }
QLabel#muted { color: #9AA6B5; font-size: 12px; }
QLabel#chip { background: #1a2230; border: 1px solid #2E3642; border-radius: 13px; padding: 3px 10px; color: #9AA6B5; font-size: 12px; }
QPushButton { background: #222831; border: 1px solid #2E3642; border-radius: 6px; padding: 7px 16px; }
QPushButton:hover { background: #2a3340; }
QPushButton:disabled { color: #565E6A; background: #1a1e26; }
QPushButton#primary { background: #3D8BFD; border: none; font-weight: bold; }
QPushButton#primary:hover { background: #5a9dfd; }
QPushButton#primary:disabled { background: #2a3340; color: #565E6A; }
QPushButton#big { background: #3D8BFD; border: none; font-weight: bold; font-size: 15px; padding: 10px 28px; }
QPushButton#big:hover { background: #5a9dfd; }
QPushButton#big:disabled { background: #2a3340; color: #565E6A; }
QPushButton#ghost { background: transparent; }
QPushButton#seg { border-radius: 0; border: none; border-right: 1px solid #2E3642; padding: 6px 0; color: #9AA6B5; font-size: 12px; }
QPushButton#seg:checked { background: #3D8BFD; color: #FFFFFF; font-weight: bold; }
QPushButton#fold { background: transparent; color: #9AA6B5; border: 1px dashed #2E3642; padding: 5px 10px; text-align: left; font-size: 12px; }
QLabel#key { background: #222831; border: 1px solid #3a4554; border-radius: 4px; padding: 1px 6px; font-size: 12px; }
QFrame#pop { background: #1d222a; border: 1px solid #3a4554; border-radius: 10px; }
QWidget#empty { background: #0b0d10; border-radius: 6px; }
QPushButton#tab { border: none; background: transparent; color: #9AA6B5; padding: 5px 14px; border-radius: 5px; }
QPushButton#tab:checked { background: #3D8BFD; color: white; font-weight: bold; }
QPushButton#cut { background: #2a1d22; border: 1px solid #5a2e36; border-radius: 8px; color: #ff9a9a; font-size: 15px; font-weight: bold; padding: 0 16px; }
QPushButton#cut:hover { background: #3a2228; border-color: #7a3a44; }
QPushButton#icon { font-size: 20px; padding: 0; }
QPushButton#cut:disabled { background: #1a1e26; border-color: #2E3642; color: #565E6A; }
QFrame#modewrap { background: #11151a; border: 1px solid #2E3642; border-radius: 8px; }
QPushButton#mode { background: transparent; border: none; border-radius: 6px; color: #9AA6B5; font-size: 14px; padding: 0 16px; }
QPushButton#mode:hover { color: #EEF1F5; }
QPushButton#mode:checked { background: #3D8BFD; color: #FFFFFF; }
QFrame#segwrap, QFrame#tabwrap { background: #222831; border: 1px solid #2E3642; border-radius: 6px; }
QSpinBox, QDoubleSpinBox, QLineEdit { background: #222831; border: 1px solid #2E3642; border-radius: 6px; padding: 4px 8px; min-height: 22px; }
QSlider::groove:horizontal { height: 6px; background: #2E3642; border-radius: 3px; }
QSlider::sub-page:horizontal { background: #3D8BFD; border-radius: 3px; }
QSlider::handle:horizontal { background: #EEF1F5; width: 16px; margin: -5px 0; border-radius: 8px; }
QProgressBar { background: #222831; border: 1px solid #2E3642; border-radius: 6px; text-align: center; height: 22px; color: #EEF1F5; }
QProgressBar::chunk { background: #3D8BFD; border-radius: 6px; }
QCheckBox::indicator { width: 18px; height: 18px; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 8px; }
QScrollBar::handle:vertical { background: #2E3642; border-radius: 4px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QFrame#card { background: #14171c; border: 1px solid #2E3642; border-radius: 8px; }
QFrame#card[cur="true"] { border: 1px solid #3D8BFD; background: #162236; }
QFrame#drop { border: 2px dashed #3a4554; border-radius: 12px; background: #121820; }
QFrame#drop[hot="true"] { border: 2px dashed #3D8BFD; background: #16202e; }
QFrame#step { background: #181C22; border: 1px solid #2E3642; border-radius: 8px; }
QFrame#sum { background: #141a22; border: 1px solid #2E3642; border-radius: 6px; }
"""


def fmt(t: float) -> str:
    t = max(0.0, t)
    m, s = divmod(int(t + 0.5), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def grab(video: str, t: float) -> np.ndarray | None:
    """用 ffmpeg 取一帧（cv2 读不了中文路径）。"""
    import cv2  # 用到才加载（约 90MB），开软件更快
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", video, "-frames:v", "1",
                        "-f", "image2pipe", "-vcodec", "bmp", "-"], capture_output=True, creationflags=NO_WINDOW)
    if r.returncode != 0 or not r.stdout:
        return None
    return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)


def to_pixmap(img: np.ndarray, w: int, h: int) -> QPixmap:
    import cv2
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)  # 铺满后居中裁切
    img = cv2.resize(img, (max(w, int(iw * s + 0.5)), max(h, int(ih * s + 0.5))), interpolation=cv2.INTER_AREA)
    y, x = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    img = np.ascontiguousarray(cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2RGB))
    return QPixmap.fromImage(QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy())


def settings_path() -> Path:
    return cache_dir() / "settings.json"


def load_settings() -> dict:
    try:
        return json.loads(settings_path().read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(s: dict):
    try:
        settings_path().write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass

class LazyPlayer:
    """播放器替身：第一次用到时才加载 libmpv 并创建播放器，用法和 mpv.MPV 一样。"""

    def __init__(self, make):
        object.__setattr__(self, "_make", make)
        object.__setattr__(self, "_p", None)

    def get(self):
        if self._p is None:
            object.__setattr__(self, "_p", self._make())
        return self._p

    def __getattr__(self, k):
        return getattr(self.get(), k)

    def __setattr__(self, k, v):
        setattr(self.get(), k, v)

# ---------------------------------------------------------------- 后台任务

def why(e):
    """出错原因翻成人话。返回 (说明, 技术信息)，技术信息收在弹窗的“详细信息”里。"""
    raw = str(e) or e.__class__.__name__
    if isinstance(e, UserError):
        return raw, ""
    low = f"{e.__class__.__name__} {raw}".lower()
    for keys, text in (
            (("no space left", "errno 28", "winerror 112"), L("硬盘空间不够了。清出一些空间，或换个保存位置再试。", "The disk is full. Free some space or choose another location.")),
            (("permission denied", "errno 13", "winerror 5]", "winerror 32"), L("文件写不进去：可能正被别的软件打开，或这个文件夹不让写入。关掉占用它的软件，或换个位置再试。",
                                                              "The file can't be written. It may be open in another app, or the folder is read-only. Close that app or choose another location.")),
            (("out of memory", "openencodesession", "no capable devices", "cuda_error", "brokenprocesspool"), L("显卡忙不过来或显存不够。关掉游戏等占显卡的软件，再试一次。",
                                                              "The GPU is busy or out of memory. Close games and other GPU-heavy apps, then try again.")),
            (("no such file", "errno 2]", "winerror 2]", "winerror 3]"), L("有文件找不到了。检查原视频还在不在，硬盘有没有接好。", "A file is missing. Check that the original video is still there and its drive is connected.")),
            (("invalid data", "error while decoding", "moov atom"), L("原视频有损坏的地方，读不下去。换一个文件，或去掉出问题的片段再试。", "The original video is damaged. Try another file, or leave out the clip that fails."))):
        if any(k in low for k in keys):
            return text, raw
    return L("中途出错了，再试一次；还不行就重启软件。", "Something went wrong. Try again, and restart the app if it keeps failing."), raw


class WorkerThread(QThread):
    """跑完 worker.run() 就自己结束的线程。"""

    def __init__(self, worker, parent):
        super().__init__(parent)
        self.worker = worker

    def run(self):
        self.worker.run()


class AnalyzeWorker(QObject):
    progress = Signal(float, float, float, int)
    done = Signal(object)
    failed = Signal(str, str)   # 说明, 技术信息

    def __init__(self, analyzer, video):
        super().__init__()
        self.analyzer, self.video = analyzer, video
        self.cancel = False

    def run(self):
        try:
            self.cached = cache_path(self.video).exists()
            d = self.analyzer.analyze(self.video, progress=lambda a, b, c, n: self.progress.emit(a, b, c, n),
                                      stop=lambda: self.cancel)
            cuts = R.shot_cuts(d)
            self.prep = cuts, R.tracks(d, cuts), R.people(d)   # 长视频要算一会儿，放后台不卡界面
            self.done.emit(d)
        except Exception as e:  # 把错误显示到界面上
            self.failed.emit(*(("已取消", "") if self.cancel or isinstance(e, InterruptedError) else why(e)))


class ThumbWorker(QObject):
    """jobs: [(key, 时间, 裁切框或 None, 宽, 高)]"""
    ready = Signal(object, QPixmap)

    def __init__(self, video, jobs):
        super().__init__()
        self.video, self.jobs = video, jobs
        self.cancel = False

    def run(self):
        for key, t, box, w, h in self.jobs:
            if self.cancel:
                return
            img = grab(self.video, t)
            if img is None:
                continue
            if box is not None:
                x1, y1, x2, y2 = box
                s = max(x2 - x1, y2 - y1) * 1.9
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                ih, iw = img.shape[:2]
                a, b = int(max(0, cx - s / 2)), int(max(0, cy - s * 0.5))
                img = img[b:int(min(ih, b + s * 1.2)), a:int(min(iw, a + s))]
            if img.size:
                self.ready.emit(key, to_pixmap(img, w, h))


class ExportWorker(QObject):
    progress = Signal(float, str)
    done = Signal(str, float, object)
    failed = Signal(str, str)   # 说明, 技术信息

    def __init__(self, video, segs, out, info, cuts=None, pick=None, merge=False):
        super().__init__()
        self.args = (video, segs, out, info)
        self.cuts = cuts or []
        self.pick = pick
        self.merge = merge
        self.cancel = False

    def run(self):
        from .export import export
        t = time.perf_counter()
        try:
            enc, outs = export(*self.args, progress=self.progress.emit, stop=lambda: self.cancel,
                               cuts=self.cuts, pick=self.pick, merge=self.merge)
            self.done.emit(enc, time.perf_counter() - t, outs)
        except Exception as e:
            self.failed.emit(*(("已取消", "") if self.cancel or isinstance(e, InterruptedError) else why(e)))

# ---------------------------------------------------------------- 小部件

def label(text="", name=None, wrap=False):
    l = QLabel(text)
    if name:
        l.setObjectName(name)
    l.setWordWrap(wrap)
    return l


def button(text, name=None, slot=None):
    b = QPushButton(text)
    if name:
        b.setObjectName(name)
    b.setFocusPolicy(Qt.NoFocus)
    b.setCursor(Qt.PointingHandCursor)
    if slot:
        b.clicked.connect(slot)
    return b


def panel():
    f = QFrame()
    f.setObjectName("panel")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(14, 14, 14, 14)
    lay.setSpacing(10)
    return f, lay


def sep():
    f = QFrame()
    f.setFixedHeight(1)
    f.setStyleSheet("background:#2E3642;")
    return f


def repolish(w):
    w.style().unpolish(w)
    w.style().polish(w)


def fbox(title=None):
    """底栏里的一块卡片。"""
    f = QFrame()
    f.setObjectName("fbox")
    f.setFixedHeight(76)
    lay = QVBoxLayout(f)
    lay.setContentsMargins(14, 8, 14, 8)
    lay.setSpacing(6)
    if title:
        lay.addWidget(label(title, "muted"))
    return f, lay


def human(sec) -> str:
    """说人话的时长：45 秒 / 3 分 20 秒 / 1 小时 5 分。"""
    if sec is None:
        return L("估算中…", "estimating…")
    sec = int(max(0, round(sec)))
    if sec < 60:
        return L(f"{sec} 秒", f"{sec}s")
    if sec < 3600:
        return L(f"{sec // 60} 分 {sec % 60} 秒", f"{sec // 60}m {sec % 60}s") if sec % 60 else L(f"{sec // 60} 分钟", f"{sec // 60} min")
    return L(f"{sec // 3600} 小时 {sec % 3600 // 60} 分", f"{sec // 3600}h {sec % 3600 // 60}m")


def size_text(b) -> str:
    return f"{b / 1e9:.1f}GB" if b >= 1e9 else f"{max(1, b / 1e6):.0f}MB"


def mdl(text, size=15, color="#EEF1F5"):
    l = label(text)
    l.setStyleSheet(f"font-family:'Segoe MDL2 Assets'; font-size:{size}px; color:{color}; background:transparent; border:none;")
    return l


def eye_pixmap(off: bool, size=16, color="#dfe4ea") -> QPixmap:
    """眼睛图标（off=带斜线，表示隐藏）。图标字体里没有“划掉的眼睛”，自己画。"""
    dpr = 3
    pm = QPixmap(size * dpr, size * dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size * dpr / 24, size * dpr / 24)
    pen = QPen(QColor(color), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    eye = QPainterPath(QPointF(2, 12))
    eye.quadTo(QPointF(12, 1), QPointF(22, 12))
    eye.quadTo(QPointF(12, 23), QPointF(2, 12))
    p.drawPath(eye)
    p.setBrush(QColor(color))
    p.drawEllipse(QPointF(12, 12), 3.2, 3.2)
    if off:
        p.setPen(QPen(QColor("#101216"), 5, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(4, 20), QPointF(20, 4))
        p.setPen(QPen(QColor(color), 2.2, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(4, 20), QPointF(20, 4))
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


class Clickable(QFrame):
    clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit()


class KeysPop(QFrame):
    """「全部快捷键」小窗：单独一层窗口才能盖在视频画面上，点别处自动收起。"""
    def __init__(self, parent):
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.t_hide = 0.0
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        box = QFrame()
        box.setObjectName("pop")
        outer.addWidget(box)
        g = QGridLayout(box)
        g.setContentsMargins(18, 16, 18, 16)
        g.setHorizontalSpacing(14)
        g.setVerticalSpacing(9)
        g.addWidget(label(L("快捷键", "Shortcuts"), "h"), 0, 0, 1, 2)
        keys = ((L("空格", "Space"), L("播放 / 暂停", "Play / pause")), ("← →", L("前后 5 秒", "Back / forward 5 s")),
                ("Shift + ← →", L("前后一帧", "Back / forward one frame")), ("C", L("在播放位置分割", "Split here")),
                ("Ctrl + Z", L("撤销", "Undo")), ("Ctrl + Y", L("恢复", "Redo")),
                ("Tab", L("成片预览 / 原片检查", "Preview / original")), ("M", L("静音", "Mute")))
        for i, (k, t) in enumerate(keys, 1):
            g.addWidget(label(k, "key"), i, 0, Qt.AlignLeft)
            g.addWidget(label(t), i, 1)

    def hideEvent(self, e):
        self.t_hide = time.perf_counter()

    def toggle(self, btn):
        if time.perf_counter() - self.t_hide < 0.25:   # 点按钮本身已经让它收起了，别又弹出来
            return
        self.adjustSize()
        p = btn.mapToGlobal(btn.rect().topLeft())
        self.move(p.x(), p.y() - self.height() - 8)
        self.show()


class Mascot(QWidget):
    """等待动画：Q 版小机器人举着放大镜看胶片，看过的画面打 ✓ / ✕。只在显示时才动。"""
    MARKS = [1, 1, 2, 0, 1, 1, 1, 2, 1, 0, 1, 1, 2, 1]  # 1=正脸 2=侧脸 0=没人

    def __init__(self):
        super().__init__()
        self.setFixedSize(420, 225)
        self.t = 0.0
        self.text = L("在找正脸…", "Finding faces…")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._step)

    def showEvent(self, e):
        self.timer.start(33)

    def hideEvent(self, e):
        self.timer.stop()

    def _step(self):
        self.t += 0.033
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height()
        frame = QPainterPath()
        frame.addRoundedRect(QRectF(0.5, 0.5, W - 1, H - 1), 12, 12)
        g = QRadialGradient(W / 2, H * 0.85, W * 0.6)
        g.setColorAt(0, QColor("#1b2a44"))
        g.setColorAt(1, QColor("#121820"))
        p.fillPath(frame, g)
        p.setPen(QPen(QColor("#2E3642"), 1))
        p.drawPath(frame)
        p.setClipPath(frame)
        # 胶片：每秒走一格，走过放大镜的画面打上标记
        fy = H - 74
        p.fillRect(QRectF(0, fy, W, 52), QColor("#0c0f14"))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#39424f"))
        off = (self.t * 68) % 12
        for x in range(-12, W + 12, 12):
            p.drawRect(QRectF(x - off, fy + 2, 5, 3))
            p.drawRect(QRectF(x - off, fy + 47, 5, 3))
        fw, shift = 68, self.t * 68
        p.setFont(QFont("Microsoft YaHei", 13, QFont.Bold))
        for k in range(-1, W // fw + 2):
            x = k * fw - (shift % fw) + 6
            m = self.MARKS[(int(shift // fw) + k) % len(self.MARKS)] if x + 31 < 236 else -1
            p.setPen(Qt.NoPen)
            p.setBrush(QColor({-1: "#26303d", 0: "#2b333f", 1: "#22573f", 2: "#6b4f25"}[m]))
            p.drawRoundedRect(QRectF(x, fy + 8, 62, 36), 4, 4)
            if m > 0:
                p.setPen(QColor(C_KEEP if m == 1 else C_BAD))
                p.drawText(QRectF(x, fy + 8, 62, 36), Qt.AlignCenter, "✓" if m == 1 else "✕")
        # 小机器人（120x130 的画布）
        p.save()
        p.translate(150, 12 + math.sin(self.t * 2 * math.pi / 1.6) * 3)
        p.setPen(QPen(QColor("#9fb4d4"), 3))
        p.drawLine(QPointF(60, 8), QPointF(60, 22))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#ffd36a" if int(self.t * 2) % 2 else "#ff7a59"))
        p.drawEllipse(QPointF(60, 7), 6, 6)
        p.setBrush(QColor("#e9f1ff"))
        p.drawRoundedRect(QRectF(18, 20, 84, 66), 30, 30)
        p.setBrush(QColor("#1d2b44"))
        p.drawRoundedRect(QRectF(26, 30, 68, 44), 20, 20)
        blink = 0.12 if (self.t % 3.2) > 3.05 else 1.0
        p.setBrush(QColor("#7fe3ff"))
        for cx in (46, 74):
            p.drawEllipse(QPointF(cx, 52), 7, 9 * blink)
        if blink == 1.0:
            p.setBrush(QColor("#ffffff"))
            for cx in (48, 76):
                p.drawEllipse(QPointF(cx, 48), 2.4, 2.4)
        p.setBrush(QColor(255, 157, 181, 170))
        for cx in (34, 86):
            p.drawEllipse(QPointF(cx, 68), 6, 3)
        mouth = QPainterPath(QPointF(54, 64))
        mouth.quadTo(QPointF(60, 69), QPointF(66, 64))
        p.setPen(QPen(QColor("#7fe3ff"), 2.5, Qt.SolidLine, Qt.RoundCap))
        p.setBrush(Qt.NoBrush)
        p.drawPath(mouth)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#d4e2f7"))
        p.drawRoundedRect(QRectF(38, 84, 44, 22), 10, 10)
        # 放大镜左右扫
        ph = math.sin(self.t * 2 * math.pi / 2.4)
        p.translate(60, 60)
        p.rotate(-2 + ph * 12)
        p.translate(-60 + ph * 7, -60)
        p.setPen(QPen(QColor("#9fb4d4"), 6, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(86, 98), QPointF(100, 116))
        p.setPen(QPen(QColor("#e9f1ff"), 5))
        p.setBrush(QColor(127, 227, 255, 64))
        p.drawEllipse(QPointF(80, 90), 13, 13)
        p.restore()
        # 气泡
        p.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
        tw = p.fontMetrics().horizontalAdvance(self.text) + 22
        r = QRectF(W - 16 - tw, 16, tw, 26)
        bub = QPainterPath()
        bub.addRoundedRect(r, 12, 12)
        tri = QPainterPath(QPointF(r.left() + 1, r.top() + 8))
        tri.lineTo(r.left() - 7, r.top() + 13)
        tri.lineTo(r.left() + 1, r.top() + 18)
        tri.closeSubpath()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#ffffff"))
        p.drawPath(bub.united(tri))
        p.setPen(QColor("#1d2533"))
        p.drawText(r, Qt.AlignCenter, self.text)


class StepRow(QWidget):
    """分析步骤：①②③④，当前步骤高亮。"""

    def __init__(self, titles):
        super().__init__()
        self.titles = list(titles)
        self.subs = [""] * len(titles)
        self.cur = 0
        self.setFixedSize(900, 74)

    def set_state(self, cur, subs=None):
        self.cur = cur
        if subs:
            self.subs = list(subs)
        self.update()

    def set_sub(self, i, text):
        self.subs[i] = text
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        n, w = len(self.titles), self.width()
        xs = [w * (i + 0.5) / n for i in range(n)]
        p.setPen(QPen(QColor("#2E3642"), 2))
        p.drawLine(QPointF(xs[0], 17), QPointF(xs[-1], 17))
        for i, x in enumerate(xs):
            done, cur = i < self.cur, i == self.cur
            p.setPen(Qt.NoPen)
            if cur:
                p.setBrush(QColor(61, 139, 253, 46))
                p.drawEllipse(QPointF(x, 17), 22, 22)
            p.setBrush(QColor("#163a2b" if done else "#3D8BFD" if cur else "#222831"))
            p.setPen(QPen(QColor(C_KEEP if done else "#8bb8ff" if cur else "#2E3642"), 2))
            p.drawEllipse(QPointF(x, 17), 16, 16)
            p.setPen(QColor(C_KEEP if done else "#FFFFFF" if cur else "#9AA6B5"))
            p.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
            p.drawText(QRectF(x - 16, 1, 32, 32), Qt.AlignCenter, "✓" if done else str(i + 1))
            p.setPen(QColor("#EEF1F5" if done or cur else "#9AA6B5"))
            p.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
            p.drawText(QRectF(x - 112, 38, 224, 18), Qt.AlignCenter, self.titles[i])
            p.setPen(QColor("#9AA6B5"))
            p.setFont(QFont("Microsoft YaHei", 9))
            p.drawText(QRectF(x - 112, 57, 224, 17), Qt.AlignCenter, self.subs[i])


class PersonCard(QFrame):
    clicked = Signal(int)

    def __init__(self, idx, person: R.Person):
        super().__init__()
        self.idx = idx
        self.setFixedSize(76, 92)
        self.setCursor(Qt.PointingHandCursor)
        self.pix = None
        self.selected = False
        self.share = person.share
        self.male = person.male
        self.setToolTip(L(f"出现 {person.count} 次清楚正脸，占 {person.share:.0%}", f"{person.count} clear frontal shots, {person.share:.0%} of all"))

    def set_pix(self, pix):
        self.pix = pix
        self.update()

    def set_selected(self, v):
        self.selected = v
        self.update()

    def mousePressEvent(self, e):
        self.clicked.emit(self.idx)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(1, 1, self.width() - 2, self.height() - 2)
        path = QPainterPath()
        path.addRoundedRect(r, 8, 8)
        p.setClipPath(path)
        p.fillRect(r, QColor("#0b0d10"))
        if self.pix:
            p.drawPixmap(r.toRect(), self.pix)
        p.fillRect(QRectF(1, self.height() - 22, self.width() - 2, 21), QColor(0, 0, 0, 170))
        p.setClipping(False)
        p.setPen(QColor("#EEF1F5"))
        p.setFont(QFont("Microsoft YaHei", 8))
        txt = QRectF(6, self.height() - 21, self.width() - 12, 19)
        p.drawText(txt, Qt.AlignVCenter | Qt.AlignLeft, L(f"人物 {self.idx + 1}", f"Face {self.idx + 1}"))
        p.drawText(txt, Qt.AlignVCenter | Qt.AlignRight, f"{self.share:.0%}")
        # 性别
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        g = QRectF(self.width() - 22, 4, 18, 18)
        p.drawEllipse(g)
        p.setPen(QColor("#7fb3ff") if self.male > 0 else QColor("#ff9ec4"))
        p.setFont(QFont("Segoe UI Symbol", 9))
        p.drawText(g, Qt.AlignCenter, "♂" if self.male > 0 else "♀")
        if self.selected:
            p.setPen(QPen(QColor("#3D8BFD"), 2.5))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#3D8BFD"))
            p.drawRoundedRect(QRectF(4, 4, 36, 16), 4, 4)
            p.setPen(QColor("white"))
            p.setFont(QFont("Microsoft YaHei", 7, QFont.Bold))
            p.drawText(QRectF(4, 4, 36, 16), Qt.AlignCenter, L("✓目标", "Target"))


class Timeline(QWidget):
    """原片时间轴，两条：上面粗条只看成片（实心=选了，空心=没选）；下面细条是剪掉的原因（橙=侧脸/低头，灰=不在/远景）。
    细条按 7 像素多数表决合并碎块，看起来不乱。红线=当前位置，点击跳转。"""
    clicked = Signal(float)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(80)
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self.duration = 0.0
        self.segs = []       # [(开始秒, 结束秒, 是否选中)]
        self.bad = None      # 每个采样帧：1=侧脸/低头/太短，0=不在/远景
        self.fps = 5.0
        self.pos = -1.0
        self.tip = None      # 回调：时间 -> 提示文字
        self.removed = []    # 删掉的段（只含落在已选片段里的部分），画红色
        self._cells = None

    def set_data(self, duration, segs, bad, fps):
        self.duration, self.segs, self.bad, self.fps = duration, segs, bad, fps
        self._cells = None
        self.update()

    def mousePressEvent(self, e):
        if self.duration > 0:
            self.clicked.emit(max(0.0, min(self.duration, e.position().x() / max(1, self.width()) * self.duration)))

    def mouseMoveEvent(self, e):
        if self.duration > 0 and self.tip:
            t = e.position().x() / max(1, self.width()) * self.duration
            self.setToolTip(f"{fmt(t)}  {self.tip(t)}")

    def resizeEvent(self, e):
        self._cells = None

    def _make_cells(self, w):
        """每个像素一格：-1=在片段里（不画），1=橙，0=灰；再做多数表决去碎块。"""
        cells = np.zeros(w, int)
        t = (np.arange(w) + 0.5) / w * self.duration
        n = np.clip((t * self.fps).astype(int), 0, len(self.bad) - 1)
        cells[:] = self.bad[n]
        for a, b, _ in self.segs:
            cells[(t >= a) & (t < b)] = -1
        k = np.ones(7)
        ones = np.convolve((cells == 1).astype(float), k, "same")
        zeros = np.convolve((cells == 0).astype(float), k, "same")
        return np.where(cells < 0, -1, np.where(ones > zeros, 1, 0))

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#1b2028"))
        p.drawRoundedRect(QRectF(0, 0, w, 40), 6, 6)
        if self.duration <= 0:
            return
        X = lambda t: t / self.duration * w
        for a, b, keep in self.segs:
            x, sw = X(a), max(2.0, X(b) - X(a))
            if keep:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(C_KEEP))
                p.drawRoundedRect(QRectF(x, 3, sw, 34), 4, 4)
            else:
                p.setPen(QPen(QColor(61, 220, 151, 200), 1.6))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(QRectF(x + 0.8, 3.8, max(1.0, sw - 1.6), 32.4), 4, 4)
        p.setPen(Qt.NoPen)
        for a, b in self.removed:
            p.fillRect(QRectF(X(a), 3, max(2.0, X(b) - X(a)), 34), QColor(C_REMOVED))
        if self.bad is not None and len(self.bad):
            if self._cells is None or len(self._cells) != w:
                self._cells = self._make_cells(w)
            colors = {1: QColor(C_BAD), 0: QColor(C_ABSENT)}
            a = 0
            for i in range(1, w + 1):  # 连续同色合成一块画
                if i == w or self._cells[i] != self._cells[a]:
                    if self._cells[a] >= 0:
                        p.fillRect(QRectF(a, 46, i - a, 10), colors[int(self._cells[a])])
                    a = i
        if self.pos >= 0:
            p.fillRect(QRectF(X(self.pos) - 1.5, 0, 3, 58), QColor("#ff5a5a"))
        p.setPen(QColor("#6d7785"))
        p.setFont(QFont("Microsoft YaHei", 9))
        n = 7
        for k in range(n + 1):
            x = w * k / n
            align = Qt.AlignLeft if k == 0 else (Qt.AlignRight if k == n else Qt.AlignHCenter)
            rx = x if k == 0 else (x - 60 if k == n else x - 30)
            p.drawText(QRectF(rx, 60, 60, 18), align | Qt.AlignVCenter, fmt(self.duration * k / n))


class CutBar(QWidget):
    """播放进度条（替代 QSlider，信号和用法一样，值=十分之一秒）。
    分割线是白色竖线：拖动微调（不能拖过相邻的线），右键删掉；点段号牌切换要/不要，不要的段盖上斜纹。"""
    sliderPressed = Signal()
    sliderReleased = Signal()
    sliderMoved = Signal(int)
    cuts_changed = Signal()
    part_clicked = Signal(int)   # 点了第几段的段号牌
    cut_dragging = Signal(float)  # 正在拖分割线：线所在的成片秒（画面跟着走）
    badge_hover = Signal(int)     # 鼠标停在第几段的段号牌上（-1=离开），右边对应的组跟着亮
    TOP, H = 34, 14  # 条的位置和粗细（上面留出段号牌的位置）

    def __init__(self):
        super().__init__()
        self.setFixedHeight(60)
        self.setMouseTracking(True)
        self._max, self._val = 0, 0
        self.cuts = []          # 成片秒数
        self.off = []           # 不导出的段 [(开始, 结束)] 成片秒数
        self.show_cuts = False
        self.locked = False     # 导出中：只能跳转，不能改分割和段
        self._drag = None       # None / "seek" / 竖线序号
        self._badges = []       # [(QRectF, 段序号)] 画的时候记下
        self.badge_tip = None   # 回调：段序号 -> 提示文字
        self.hot = -1           # 右边鼠标停在哪组上，这里对应段号牌加橙色圈
        self._hover = -1

    def setRange(self, lo, hi):
        self._max = max(0, hi)
        self._val = min(self._val, self._max)
        self.update()

    def setValue(self, v):
        self._val = max(0, min(self._max, int(v)))
        self.update()

    def value(self):
        return self._val

    def maximum(self):
        return self._max

    def _x(self, sec):
        return 11 + sec * 10 / max(1, self._max) * (self.width() - 22)

    def _sec(self, x):
        return max(0.0, min(self._max / 10, (x - 11) / max(1, self.width() - 22) * self._max / 10))

    def _hit_cut(self, pos):
        if not self.show_cuts or self.locked:
            return None
        for i, c in enumerate(self.cuts):
            if abs(pos.x() - self._x(c)) <= 6:
                return i
        return None

    def _hit_badge(self, pos):
        if not self.show_cuts or self.locked:
            return None
        return next((k for r, k in self._badges if r.adjusted(-2, -2, 2, 2).contains(pos)), None)

    def mousePressEvent(self, e):
        if self._max <= 0:
            return
        pos = e.position()
        b = self._hit_badge(pos)
        if b is not None and e.button() == Qt.LeftButton:
            self.part_clicked.emit(b)
            return
        i = self._hit_cut(pos)
        if i is not None and e.button() == Qt.RightButton:
            del self.cuts[i]
            self.cuts_changed.emit()
            self.update()
            return
        if e.button() != Qt.LeftButton:
            return
        if i is not None:
            self._drag = i
            return
        self._drag = "seek"
        self.sliderPressed.emit()
        self.setValue(self._sec(pos.x()) * 10)
        self.sliderMoved.emit(self._val)

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag == "seek":
            self.setValue(self._sec(pos.x()) * 10)
            self.sliderMoved.emit(self._val)
        elif isinstance(self._drag, int):
            i = self._drag
            lo = (self.cuts[i - 1] if i > 0 else 0.0) + 1.0
            hi = (self.cuts[i + 1] if i + 1 < len(self.cuts) else self._max / 10) - 1.0
            self.cuts[i] = max(lo, min(hi, self._sec(pos.x())))
            self.cut_dragging.emit(self.cuts[i])
            self.update()
        else:
            on = self._hit_cut(pos) is not None
            bd = self._hit_badge(pos) is not None
            self.setCursor(Qt.SizeHorCursor if on else Qt.PointingHandCursor if bd else Qt.ArrowCursor)
            b = self._hit_badge(pos)
            if (b if b is not None else -1) != self._hover:
                self._hover = b if b is not None else -1
                self.badge_hover.emit(self._hover)
            self.setToolTip(L("拖动微调分割位置（画面跟着动），右键删掉这次分割", "Drag to move this split (the picture follows). Right-click to remove it") if on else
                            (self.badge_tip(b) if self.badge_tip else L("点一下：要 / 不要这一段", "Click to keep / skip this part")) if bd else "")

    def leaveEvent(self, e):
        if self._hover != -1:
            self._hover = -1
            self.badge_hover.emit(-1)

    def mouseReleaseEvent(self, e):
        if self._drag == "seek":
            self.sliderReleased.emit()
        elif isinstance(self._drag, int):
            self.cuts_changed.emit()
        self._drag = None
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, T, H = self.width(), self.TOP, self.H
        p.setPen(Qt.NoPen)
        groove = QPainterPath()
        groove.addRoundedRect(QRectF(11, T, w - 22, H), 5, 5)
        p.save()
        p.setClipPath(groove)
        p.fillRect(QRectF(11, T, w - 22, H), QColor("#2E3642"))
        if self._max > 0:
            p.fillRect(QRectF(11, T, max(0.0, self._x(self._val / 10) - 11), H), QColor("#3D8BFD"))
            if self.show_cuts:
                p.setPen(QPen(QColor(255, 255, 255, 70), 2))
                for a, b in self.off:   # 不导出：压暗 + 浅色斜纹，下面的进度照样看得见
                    x0, x1 = self._x(a), self._x(b)
                    p.fillRect(QRectF(x0, T, x1 - x0, H), QColor(0, 0, 0, 110))
                    p.save()
                    p.setClipRect(QRectF(x0, T, x1 - x0, H))
                    x = x0 - H
                    while x < x1:
                        p.drawLine(QPointF(x, T + H), QPointF(x + H, T))
                        x += 6
                    p.restore()
                p.setPen(Qt.NoPen)
        p.restore()
        if self._max <= 0:
            return
        self._badges = []
        if self.show_cuts:
            for c in self.cuts:
                p.fillRect(QRectF(self._x(c) - 1, T - 6, 2, H + 12), QColor("#FFFFFF"))
            if self.cuts:   # 每段上方正中放段号牌：要的蓝底白字，不要的灰色加删除线
                p.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
                edges = [0.0] + self.cuts + [self._max / 10]
                for i in range(len(edges) - 1):
                    a, b = edges[i], edges[i + 1]
                    x0, x1 = self._x(a), self._x(b)
                    if x1 - x0 < 34:
                        continue
                    off = any(abs(a - oa) < 0.01 for oa, _ in self.off)
                    r = QRectF((x0 + x1) / 2 - 16, 2, 32, 22)
                    self._badges.append((r, i))
                    if i == self.hot:   # 右边鼠标停在这组上：段号牌加橙圈
                        p.setBrush(Qt.NoBrush)
                        p.setPen(QPen(QColor(242, 163, 58, 200), 3))
                        p.drawRoundedRect(r.adjusted(-2, -2, 2, 2), 13, 13)
                    if off:
                        p.setBrush(QColor("#1a1e26"))
                        p.setPen(QPen(QColor("#3a4554"), 1))
                        p.drawRoundedRect(r, 11, 11)
                        p.setPen(QColor("#6B7380"))
                        p.drawText(r, Qt.AlignCenter, str(i + 1))
                        p.setPen(QPen(QColor("#6B7380"), 1.5))
                        p.drawLine(QPointF(r.left() + 8, r.center().y()), QPointF(r.right() - 8, r.center().y()))
                    else:
                        p.setBrush(QColor("#3D8BFD"))
                        p.setPen(Qt.NoPen)
                        p.drawRoundedRect(r, 11, 11)
                        p.setPen(QColor("#FFFFFF"))
                        p.drawText(r, Qt.AlignCenter, str(i + 1))
                p.setPen(Qt.NoPen)
        x = self._x(self._val / 10)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QPointF(x, T + H / 2), 10, 10)


class SegCard(QWidget):
    """片段卡片。左边整条是勾选开关（点它勾选/取消，按住上下拖可连续改，Shift+点选一整段）；点其他地方跳过去看。"""
    toggle_press = Signal(int, bool)   # 序号, 是否按着 Shift
    drag_to = Signal(object)           # 按住开关拖动时的全局坐标
    drag_end = Signal()
    clicked = Signal(int)

    # 整张卡片自己画，不用一堆小部件拼：几百张卡片时重建、勾选都快很多
    TG = QRectF(1, 1, 52, 78)      # 左边勾选区
    THUMB = QRectF(63, 8, 112, 63)

    def __init__(self, idx, seg: R.Segment):
        super().__init__()
        self.setFixedHeight(80)
        self.setCursor(Qt.PointingHandCursor)
        self.span = self.pix = None
        self.bind(idx, seg)

    def bind(self, idx, seg: R.Segment):
        """换成显示另一个片段：改规则时旧卡片接着用，不用拆了重建。"""
        if self.span != (seg.start, seg.end):
            self.span, self.pix = (seg.start, seg.end), None
        self.idx = idx
        self.title = (f"#{idx + 1}", f"  {fmt(seg.start)} – {fmt(seg.end)}")
        self.sub_text = L(f"{seg.length:.1f}秒 · 正脸 {seg.frontal:.0%}", f"{seg.length:.1f}s · frontal {seg.frontal:.0%}")
        self.span_tag = ""
        self.keep = seg.keep
        self.cur = False
        self._down = False
        self.update()

    def set_pix(self, pix):
        self.pix = pix
        self.update()

    def set_keep(self, v):
        self.keep = v
        self.update()

    def set_span(self, tag):
        """片段被分割线切开时标出来：「后半在第 2 段」。"""
        if tag != self.span_tag:
            self.span_tag = tag
            self.update()

    def set_current(self, v):
        if self.cur != v:
            self.cur = v
            self.update()

    def event(self, e):
        if e.type() == QEvent.ToolTip:
            if self.TG.contains(QPointF(e.pos())):
                QToolTip.showText(e.globalPos(), L("点击勾选/取消；按住上下拖动可连续勾选；Shift+点击选一整段", "Click to select. Hold and drag to select several. Shift+click selects a range"), self)
            else:
                QToolTip.hideText()
            return True
        return super().event(e)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        edge = QPainterPath()
        edge.addRoundedRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1), 8, 8)
        p.fillPath(edge, QColor("#162236" if self.cur else "#14171c"))
        p.save()
        p.setClipPath(edge)
        p.fillRect(self.TG, QColor("#15301f" if self.keep else "#1a1f27"))
        p.fillRect(QRectF(self.TG.right() - 1, 1, 1, 78), QColor("#2E3642"))
        p.restore()
        p.setPen(QPen(QColor("#3D8BFD" if self.cur else "#2E3642"), 1))
        p.setBrush(Qt.NoBrush)
        p.drawPath(edge)
        font = QFont("Microsoft YaHei")
        box = QRectF(14, 27, 26, 26)
        if self.keep:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#3DDC97"))
            p.drawRoundedRect(box, 7, 7)
            font.setPixelSize(16)
            font.setBold(True)
            p.setFont(font)
            p.setPen(QColor("#006633"))
            p.drawText(box, Qt.AlignCenter, "✓")
        else:
            p.setPen(QPen(QColor("#4a5462"), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(box.adjusted(1, 1, -1, -1), 6, 6)
        p.setOpacity(1.0 if self.keep else 0.45)
        clip = QPainterPath()
        clip.addRoundedRect(self.THUMB, 4, 4)
        p.fillPath(clip, QColor("#0b0d10"))
        if self.pix is not None:
            p.drawPixmap(self.THUMB, self.pix, QRectF(self.pix.rect()))
        p.setOpacity(1.0)

        def line(y, size, runs):
            x = 185.0
            for text, color, bold in runs:
                font.setPixelSize(size)
                font.setBold(bold)
                p.setFont(font)
                p.setPen(QColor(color))
                w = p.fontMetrics().horizontalAdvance(text)
                p.drawText(QRectF(x, y, w + 4, 22), Qt.AlignLeft | Qt.AlignVCenter, text)
                x += w

        c = "#EEF1F5" if self.keep else "#6b7482"
        line(7, 13, [(self.title[0], c, True), (self.title[1], c, False)])
        line(29, 12, [(self.sub_text, "#9AA6B5" if self.keep else "#6b7482", False)])
        runs = [(self.span_tag + "　", "#F2A33A", False)] if self.span_tag else []
        if not self.keep:
            runs.append((L("未选", "Not selected"), "#6b7482", False))
        elif self.cur:
            runs.append((L("● 播放中", "● Playing"), "#3DDC97", False))
        line(51, 12, runs)

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        if self.TG.contains(e.position()):
            self._down = True
            self.toggle_press.emit(self.idx, bool(e.modifiers() & Qt.ShiftModifier))
        else:
            self.clicked.emit(self.idx)

    def mouseMoveEvent(self, e):
        if self._down:
            self.drag_to.emit(e.globalPosition().toPoint())

    def mouseReleaseEvent(self, e):
        if self._down:
            self._down = False
            self.drag_end.emit()

class Switch(QWidget):
    """小开关（只负责画，点击由外面处理）。"""

    def __init__(self):
        super().__init__()
        self.setFixedSize(34, 18)
        self.on = True

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C_KEEP if self.on else "#3a4554"))
        p.drawRoundedRect(QRectF(0, 0, 34, 18), 9, 9)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QPointF(25 if self.on else 9, 9), 7, 7)


class GroupHeader(QFrame):
    """片段列表的分组标题（一组 = 进度条上的一段）：段号 · 名字 · 片段数/已选/时长 · 要不要开关 · 收起。"""
    clicked = Signal(int)
    toggled = Signal(int)
    folded = Signal(int)
    hovered = Signal(int)

    def __init__(self):
        super().__init__()
        self.setObjectName("gh")
        self.setFixedHeight(44)
        self.setCursor(Qt.PointingHandCursor)
        self.idx = 0
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 0, 8, 0)
        lay.setSpacing(8)
        self.num = QLabel()
        self.num.setFixedSize(28, 22)
        self.num.setAlignment(Qt.AlignCenter)
        self.title = QLabel()
        self.info = QLabel()
        self.sw = Switch()
        self.sw.setToolTip(L("要 / 不要这一段（和点进度条上的段号一样）", "Keep / skip this part (same as clicking its number on the progress bar)"))
        self.chev = QLabel()
        self.chev.setFixedWidth(18)
        self.chev.setAlignment(Qt.AlignCenter)
        self.chev.setToolTip(L("收起 / 展开", "Collapse / expand"))
        for w in (self.num, self.title, self.info):
            lay.addWidget(w)
        lay.addStretch()
        lay.addWidget(self.sw)
        lay.addWidget(self.chev)
        self.setToolTip(L("点一下：跳到这段开头", "Click to jump to the start of this part"))

    def set_data(self, idx, title, info, on, folded, hot):
        self.idx = idx
        self.sw.on = on
        self.sw.update()
        self.num.setText(str(idx + 1))
        self.num.setStyleSheet("border-radius:11px; font-weight:bold; " + (
            "background:#3D8BFD; color:#FFFFFF;" if on else "background:#1a1e26; border:1px solid #3a4554; color:#6B7380;"))
        self.title.setText(f"<b style='font-size:14px; color:{'#EEF1F5' if on else '#6b7482'}'>{title}</b>")
        self.info.setText(f"<span style='font-size:12px; color:{'#a9c6f5' if on else '#6b7482'}'>{info}</span>")
        self.chev.setText(f"<span style='color:#9AA6B5'>{'▸' if folded else '▾'}</span>")
        bg, bd = ("#1e2a3d", "#2f4a72") if on else ("#171b21", "#2E3642")
        if hot:
            bd = "#F2A33A"
        self.setStyleSheet(f"QFrame#gh {{ background:{bg}; border:{2 if hot else 1}px solid {bd}; border-radius:8px; }}")

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        x = e.position().toPoint()
        if self.sw.geometry().adjusted(-6, -12, 6, 12).contains(x):
            self.toggled.emit(self.idx)
        elif self.chev.geometry().adjusted(-6, -12, 8, 12).contains(x):
            self.folded.emit(self.idx)
        else:
            self.clicked.emit(self.idx)

    def enterEvent(self, e):
        self.hovered.emit(self.idx)

    def leaveEvent(self, e):
        self.hovered.emit(-1)

# ---------------------------------------------------------------- 主窗口

class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(L("正脸剪辑", "Frontal Face Cut"))
        icon = ROOT / "assets" / "zhenglian.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.resize(1440, 900)
        self.setMinimumSize(1400, 860)   # 再小三栏会挤坏（按钮文字被压没、头像重叠）
        self.setAcceptDrops(True)
        self.settings = load_settings()
        self.ana_info = (False, 0.0)
        self.video_w = None
        self.player = LazyPlayer(self._make_player)
        apply_lang(self.settings.get("lang"))
        self._threads = []
        self.analyzer = None
        self.video = None
        self.info: VideoInfo | None = None
        self.d = None
        self.cuts = self.tid = self.target = self.reasons = None
        self.persons: list[R.Person] = []
        self.person_cards: list = []
        self.main_persons = []     # 左栏直接显示的人（不含「其他」）
        self.segs: list[R.Segment] = []
        self.seg_cards: list[SegCard] = []
        self.offsets = []
        self.total = 0.0
        self.mode = "preview"  # preview=成片预览, check=原片检查
        self.dragging = False
        self.thumb_workers = {}
        self.analyze_worker = self.export_worker = None
        self.t_analyze = 0.0
        self._overlay_key = None
        self.paint_val = None      # 拖动连选时要设成的值
        self.last_toggle = None    # Shift 连选的起点
        self._src_before = None
        self._pos, self._paused = None, True   # 播放器报过来的位置和暂停状态（直接去问，它载入时会卡住界面）
        self._load_src = None      # 正在载入时要跳到的原片时间
        self._want = None          # 载入中用户又拖/点到的位置（播放器时间），载入完再跳过去
        self.removed = []          # 删掉的段（原片范围 [(开始秒, 结束秒)]），换视频才清空
        self.splits = []           # 分割位置（原片秒，改规则、删段后位置不跑）
        self.part_off = set()      # 不导出的段：用段开头那条分割线的原片秒记住（第 1 段记 None）
        self.split_undo = []       # 撤销用：见 _snap()，换人/换视频清空
        self.split_redo = []       # 恢复用：撤销掉的步骤，做了新操作就清空
        self.person_k = None       # 当前锁定的人物序号
        self.person_edits = {}     # 换人时存下各人的勾选和分割，点回来还在：{人物序号: (...)}
        self.dirty = False         # 有还没导出的勾选/分割，关窗口前要问一句
        self.group_heads = []      # 片段列表的分组标题（一组 = 进度条上的一段），按需创建、重复用
        self.folded = set()        # 收起的组：用段开头那条线的原片秒记（第 1 段记 None）
        self.hot_group = -1        # 进度条上鼠标停着的段号
        self.user_keep = {}        # 手动勾过/取消的片段：{(原片开始, 结束): 要不要}，改规则后照样生效
        self.ana_t0 = self.ana_t1 = None
        self.exp_t0, self.exp_p, self.export_parts = 0.0, 0.0, 1
        self._build()
        QApplication.instance().installEventFilter(self)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(80)
        self.recompute_timer = QTimer(self)
        self.recompute_timer.setSingleShot(True)
        self.recompute_timer.timeout.connect(self.recompute)
        self.lbl_strict.setText(L(f"转头 {self.tolerance():.1f} 秒内不剪断", f"keep turns under {self.tolerance():.1f}s"))
        self.show_page_drop()

    # ================================================================ 布局
    def _build(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("bar")
        bar.setFixedHeight(58)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(14, 0, 14, 0)
        bl.setSpacing(10)
        self.btn_open = button(L("＋ 导入", "＋ Import"), "primary", self.open_video)
        self.btn_analyze = button(L("▶ 开始分析", "▶ Analyze"), None, self.start_analyze)
        self.btn_clear = button(L("清除", "Clear"), "ghost", self.clear_work)
        self.chip_file = label("", "chip")
        self.chip_time = label("", "chip")
        for w in (self.btn_open, self.btn_analyze, self.btn_clear, self.chip_file, self.chip_time):
            bl.addWidget(w)
        for w in (self.chip_file, self.chip_time):
            w.setFixedHeight(30)
        bl.addStretch()
        if accel_name() != "CPU":
            chip = label(L("<span style='color:#3DDC97; font-size:15px'>⚡</span> 显卡加速", "<span style='color:#3DDC97; font-size:15px'>⚡</span> GPU on"), "gpu")
            chip.setToolTip(L(f"识别：{accel_name()}　导出：NVENC 显卡编码", f"Analysis: {accel_name()}. Export: NVENC"))
        else:
            chip = label(L("<span style='color:#F2A33A'>●</span> 没有可用的显卡加速，用 CPU 计算（会慢一些）", "<span style='color:#F2A33A'>●</span> No GPU available, using the CPU (slower)"), "chip")
        chip.setFixedHeight(30)
        self.btn_lang = button(L("English", "中文"), "ghost", self.switch_lang)
        self.btn_lang.setToolTip(L("切换到英文界面", "Switch to Chinese"))
        bl.addWidget(self.btn_lang)
        bl.addWidget(chip)
        outer.addWidget(bar)

        self.pages = QStackedWidget()
        outer.addWidget(self.pages, 1)
        self.pages.addWidget(self._build_drop())
        self.pages.addWidget(self._build_work())

        foot = QFrame()
        foot.setObjectName("foot")
        foot.setFixedHeight(104)
        fl = QHBoxLayout(foot)
        fl.setContentsMargins(16, 0, 16, 0)
        fl.setSpacing(14)
        self.ed_out = QLineEdit()  # 只用来存路径；界面上显示成“文件名 + 文件夹”
        self.ed_out.setVisible(False)
        fl.addWidget(self.ed_out)
        # 保存到
        self.box_save, sv = fbox(L("保存到", "Save to"))
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(mdl(ICON_FOLDER, 18, "#3D8BFD"))
        self.lbl_out_name = label("")
        self.lbl_out_name.setStyleSheet("font-size:14px; font-weight:bold;")
        row.addWidget(self.lbl_out_name)
        self.lbl_out_dir = label("", "muted")
        self.lbl_out_dir.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.lbl_out_dir, 1)
        self.btn_out = button(L("更改…", "Change…"), None, self.choose_out)
        self.btn_dir = button(L("打开文件夹", "Open"), None, self.open_out_dir)
        row.addWidget(self.btn_out)
        row.addWidget(self.btn_dir)
        sv.addLayout(row)
        fl.addWidget(self.box_save, 1)
        self.ed_out.textChanged.connect(self._show_out)
        self._show_out("")
        # 分割：大按钮 + 合并/分开（要的段有 2 段以上才出现）。段的要/不要在进度条段号上点
        self.box_split, spl = fbox()
        row = QHBoxLayout()
        row.setSpacing(14)
        self.btn_split = button(L("✂ 分割", "✂ Split"), "cut", self.add_cut)
        self.btn_split.setFixedHeight(44)
        self.btn_split.setMinimumWidth(100)
        self.btn_split.setToolTip(L("在播放位置分割（快捷键 C）", "Split at the current position (C)"))
        row.addWidget(self.btn_split)
        self.btn_undo = button("↶", "icon", self.undo_split)
        self.btn_undo.setFixedSize(44, 44)
        self.btn_undo.setToolTip(L("撤销（Ctrl+Z）\n勾选片段、分割、删线、拖线、点段号都能撤", "Undo (Ctrl+Z)\nWorks for selections, splits and keep/skip changes"))
        row.addWidget(self.btn_undo)
        self.btn_redo = button("↷", "icon", self.redo_split)
        self.btn_redo.setFixedSize(44, 44)
        self.btn_redo.setToolTip(L("恢复（Ctrl+Y 或 Ctrl+Shift+Z）\n把撤销的那一步做回来", "Redo (Ctrl+Y or Ctrl+Shift+Z)\nBrings back the step you undid"))
        row.addWidget(self.btn_redo)
        self.btn_clear_split = button(L("清空分割", "Clear"), None, self.clear_splits)
        self.btn_clear_split.setFixedHeight(44)
        self.btn_clear_split.setToolTip(L("清空所有分割线（单条分割线可以在进度条上右键删掉）", "Remove all splits (right-click one on the progress bar to remove just that one)"))
        row.addWidget(self.btn_clear_split)
        self.mode_wrap = QFrame()
        self.mode_wrap.setObjectName("modewrap")
        self.mode_wrap.setFixedHeight(44)
        ml = QHBoxLayout(self.mode_wrap)
        ml.setContentsMargins(3, 3, 3, 3)
        ml.setSpacing(3)
        self.mode_group = QButtonGroup(self)
        for k, (t, tip) in enumerate(((L("合并", "Merge"), L("要的段接成一个视频", "Join the kept parts into one video")), (L("分开", "Separate"), L("每段单独一个视频", "One video per part")))):
            b = button(t, "mode")
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setFixedHeight(36)
            self.mode_group.addButton(b, k)
            ml.addWidget(b)
        self.mode_group.button(0).setChecked(True)
        self.mode_group.idClicked.connect(lambda _: self.update_summary())
        sp = self.mode_wrap.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        self.mode_wrap.setSizePolicy(sp)
        row.addWidget(self.mode_wrap)
        row.addStretch()
        spl.addLayout(row)
        fl.addWidget(self.box_split, 1)
        # 成片
        self.box_sum, sm = fbox(L("成片", "Result"))
        self.box_sum.setFixedWidth(270)
        self.lbl_sum = label("<span style='font-size:22px; font-weight:bold'>00:00</span>")
        sm.addWidget(self.lbl_sum)
        fl.addWidget(self.box_sum)
        # 导出完成提示（替换“成片”卡片的位置）
        self.lbl_toast = QLabel()
        self.lbl_toast.setFixedSize(270, 76)   # 和“成片”卡一样大，换出来时底栏不跳、不挤
        self.lbl_toast.setWordWrap(True)
        self.lbl_toast.setStyleSheet("background:#11261d; border:1px solid #23573f; color:#3DDC97; border-radius:10px; padding:0 16px; font-size:13px;")
        self.lbl_toast.linkActivated.connect(self.on_toast_link)
        self.lbl_toast.setVisible(False)
        fl.addWidget(self.lbl_toast)
        # 导出中
        self.box_exp, ex = fbox()
        row = QHBoxLayout()
        self.lbl_exp_stage = label("")
        self.lbl_exp_stage.setStyleSheet("font-size:14px;")
        self.lbl_exp_time = label("")
        self.lbl_exp_time.setStyleSheet("font-size:14px;")
        for l in (self.lbl_exp_stage, self.lbl_exp_time):
            l.setMinimumHeight(20)   # 不然英文 g、p 的下半截会被切掉
        row.addWidget(self.lbl_exp_stage)
        row.addStretch()
        row.addWidget(self.lbl_exp_time)
        ex.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setObjectName("bigprog")
        self.progress.setRange(0, 1000)
        self.progress.setFixedHeight(14)
        self.progress.setTextVisible(False)
        ex.addWidget(self.progress)
        self.lbl_exp_steps = label("", "muted")
        ex.addWidget(self.lbl_exp_steps)
        self.box_exp.setVisible(False)
        fl.addWidget(self.box_exp, 1)
        self.btn_cancel_export = button(L("取消（下次接着做）", "Cancel (resume later)"), None, self.cancel_export)
        self.btn_cancel_export.setFixedHeight(44)
        self.btn_cancel_export.setVisible(False)
        fl.addWidget(self.btn_cancel_export)
        self.btn_export = QPushButton()
        self.btn_export.setObjectName("go")
        self.btn_export.setFixedSize(200, 76)
        self.btn_export.setCursor(Qt.PointingHandCursor)
        self.btn_export.setFocusPolicy(Qt.NoFocus)
        self.btn_export.clicked.connect(self.do_export)
        gl = QVBoxLayout(self.btn_export)
        gl.setAlignment(Qt.AlignCenter)
        gl.setSpacing(2)
        self.lbl_go1 = label(L("导出成片", "Export"))
        self.lbl_go2 = label("")
        for l in (self.lbl_go1, self.lbl_go2):
            l.setAlignment(Qt.AlignCenter)
            l.setAttribute(Qt.WA_TransparentForMouseEvents)
            gl.addWidget(l)
        fl.addWidget(self.btn_export)
        self.exp_timer = QTimer(self)
        self.exp_timer.timeout.connect(self._exp_tick)
        outer.addWidget(foot)

    def _make_player(self):
        import mpv
        p = mpv.MPV(wid=str(int(self.video_w.winId())), vo="gpu", hwdec="auto-safe", keep_open="yes",
                    idle="yes", osc="no", input_default_bindings=False, input_vo_keyboard=False,
                    hr_seek="yes", volume=int(self.settings.get("volume", 80)))
        p.pause = True
        p.observe_property("time-pos", lambda _, v: setattr(self, "_pos", v))
        p.observe_property("pause", lambda _, v: setattr(self, "_paused", bool(v)))
        return p

    @staticmethod
    def _center(w):
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(w)
        row.addStretch()
        return row

    def _build_drop(self):
        page = QWidget()
        page.setObjectName("page")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        self.drop = QFrame()
        self.drop.setObjectName("drop")
        dl = QVBoxLayout(self.drop)
        dl.setAlignment(Qt.AlignCenter)
        dl.setSpacing(14)
        self.drop_icon = label("⇩")
        self.drop_icon.setAlignment(Qt.AlignCenter)
        self.drop_icon.setFixedSize(84, 84)
        self.drop_icon.setStyleSheet("background:#1a2230; border:1px solid #2E3642; border-radius:20px; font-size:40px; color:#3D8BFD;")
        dl.addLayout(self._center(self.drop_icon))
        # 导入后显示视频画面缩略图，确认拖进来的是哪个；右上角小眼睛可以把画面隐藏（记住设置）
        self.thumb_box = QFrame()
        self.thumb_box.setObjectName("thumbbox")
        self.thumb_box.setFixedSize(400, 225)
        self.thumb_box.setStyleSheet("QFrame#thumbbox { background:#0b0d10; border:1px solid #2E3642; border-radius:12px; }")
        self.drop_thumb = QLabel(self.thumb_box)
        self.drop_thumb.setGeometry(1, 1, 398, 223)
        self.drop_thumb.setStyleSheet("border:none; border-radius:11px;")
        self.thumb_blur = QGraphicsBlurEffect()
        self.thumb_blur.setBlurRadius(40)
        self.drop_thumb.setGraphicsEffect(self.thumb_blur)
        self.thumb_hidden = QFrame(self.thumb_box)
        self.thumb_hidden.setObjectName("thumbhid")
        self.thumb_hidden.setGeometry(1, 1, 398, 223)
        self.thumb_hidden.setStyleSheet("QFrame#thumbhid { background:rgba(16,18,22,150); border:none; border-radius:11px; }")
        hl = QVBoxLayout(self.thumb_hidden)
        hl.setAlignment(Qt.AlignCenter)
        hl.setSpacing(10)
        hi = QLabel()
        hi.setPixmap(eye_pixmap(True, 34, "#9AA6B5"))
        hi.setAlignment(Qt.AlignCenter)
        hi.setStyleSheet("background:transparent; border:none;")
        ht = label(L("画面已隐藏", "Picture hidden"))
        ht.setAlignment(Qt.AlignCenter)
        ht.setStyleSheet("background:transparent; border:none; color:#9AA6B5; font-size:13px;")
        hl.addWidget(hi)
        hl.addWidget(ht)
        self.drop_ok = QLabel(L("✓ 已导入", "✓ Imported"), self.thumb_box)
        self.drop_ok.setStyleSheet("background:#3DDC97; color:#063; border:none; border-radius:9px; padding:1px 8px; font-size:12px; font-weight:bold;")
        self.drop_ok.move(8, 8)
        self.drop_dur = QLabel("", self.thumb_box)
        self.drop_dur.setStyleSheet("background:rgba(0,0,0,190); border:none; border-radius:4px; padding:1px 6px; font-size:12px;")
        self.eye = Clickable()
        self.eye.setObjectName("eye")
        self.eye.setParent(self.thumb_box)
        self.eye.setStyleSheet("QFrame#eye { background:rgba(10,12,16,200); border:1px solid rgba(255,255,255,40); border-radius:15px; }")
        el = QHBoxLayout(self.eye)
        el.setContentsMargins(11, 0, 11, 0)
        el.setSpacing(6)
        self.eye_icon = QLabel()
        self.eye_icon.setStyleSheet("background:transparent; border:none;")
        self.eye_text = label(L("隐藏画面", "Hide"))
        self.eye_text.setStyleSheet("background:transparent; border:none; font-size:12px; color:#dfe4ea;")
        el.addWidget(self.eye_icon)
        el.addWidget(self.eye_text)
        self.eye.clicked.connect(self.toggle_thumb_hidden)
        self._apply_thumb_hidden()
        thumb_col = QVBoxLayout()
        thumb_col.setSpacing(8)
        thumb_col.addWidget(self.thumb_box)
        self.thumb_cap = label(L("点右上角可隐藏画面", "Use the top-right button to hide the picture"), "muted")
        self.thumb_cap.setAlignment(Qt.AlignCenter)
        thumb_col.addWidget(self.thumb_cap)
        self.mascot = Mascot()
        self.mascot_w = QWidget()
        mc = QVBoxLayout(self.mascot_w)
        mc.setContentsMargins(0, 0, 0, 0)
        mc.setSpacing(8)
        mc.addWidget(self.mascot)
        cap = label(L("正在努力分析，可以先去做别的", "Working on it. You can do something else meanwhile"), "muted")
        cap.setAlignment(Qt.AlignCenter)
        mc.addWidget(cap)
        ana_row = QHBoxLayout()
        ana_row.setSpacing(40)
        ana_row.addStretch()
        ana_row.addLayout(thumb_col)
        ana_row.addWidget(self.mascot_w)
        ana_row.addStretch()
        dl.addLayout(ana_row)
        self.drop_title = label(L("把视频拖到这里", "Drop a video here"))
        self.drop_title.setAlignment(Qt.AlignCenter)
        self.drop_title.setStyleSheet("font-size:22px; font-weight:bold;")
        dl.addWidget(self.drop_title)
        self.drop_sub = label("")
        self.drop_sub.setAlignment(Qt.AlignCenter)
        self.drop_sub.setStyleSheet("font-size:14px; color:#9AA6B5;")
        dl.addWidget(self.drop_sub)
        self.drop_go = button(L("▶ 开始分析", "▶ Analyze"), "big", self.start_analyze)
        self.drop_go.setFixedWidth(240)
        dl.addLayout(self._center(self.drop_go))
        self.ana_w = QWidget()
        al = QVBoxLayout(self.ana_w)
        al.setContentsMargins(0, 6, 0, 0)
        al.setSpacing(10)
        al.setAlignment(Qt.AlignHCenter)
        self.steps = StepRow((L("准备识别引擎", "Load engine"), L("逐段看画面", "Scan video"), L("整理片段", "Build clips"), L("完成，开始挑选", "Done, start picking")))
        al.addWidget(self.steps, 0, Qt.AlignHCenter)
        self.drop_prog = QProgressBar()
        self.drop_prog.setObjectName("bigprog")
        self.drop_prog.setRange(0, 1000)
        self.drop_prog.setFixedSize(900, 18)
        self.drop_prog.setTextVisible(False)
        al.addWidget(self.drop_prog, 0, Qt.AlignHCenter)
        pr = QHBoxLayout()
        pr.setContentsMargins(0, 0, 0, 0)
        self.lbl_ana_left, self.lbl_ana_right = label(""), label("")
        for l in (self.lbl_ana_left, self.lbl_ana_right):
            l.setStyleSheet("font-size:14px;")
        pr.addWidget(self.lbl_ana_left)
        pr.addStretch()
        pr.addWidget(self.lbl_ana_right)
        prw = QWidget()
        prw.setFixedWidth(900)
        prw.setLayout(pr)
        al.addWidget(prw, 0, Qt.AlignHCenter)
        sr = QHBoxLayout()
        sr.setSpacing(24)
        sr.addStretch()
        self.stat_faces, self.stat_seen, self.stat_speed = label(""), label(""), label("")
        for l in (self.stat_faces, self.stat_seen, self.stat_speed):
            l.setObjectName("stat")
            l.setAlignment(Qt.AlignCenter)
            l.setMinimumWidth(120)
            sr.addWidget(l)
        sr.addStretch()
        al.addLayout(sr)
        dl.addWidget(self.ana_w)
        self.drop_cancel = button(L("取消分析", "Cancel analysis"), None, self.cancel_analyze)
        dl.addLayout(self._center(self.drop_cancel))
        steps = QHBoxLayout()
        steps.setSpacing(14)
        steps.addStretch()
        for t, d in ((L("1 导入", "1 Import"), L("拖入或点选", "Drop or browse")), (L("2 分析", "2 Analyze"), L("点开始，显卡计算", "Runs on your GPU")),
                     (L("3 挑选", "3 Pick"), L("选人、调参数、勾片段", "Person, rules, clips")), (L("4 导出", "4 Export"), L("显卡编码，原画质", "Original quality"))):
            f = QFrame()
            f.setObjectName("step")
            f.setFixedWidth(200)
            sl = QVBoxLayout(f)
            sl.addWidget(label(f"<b style='color:#3D8BFD'>{t}</b>"))
            sl.addWidget(label(d, "muted", True))
            steps.addWidget(f)
        steps.addStretch()
        self.steps_w = QWidget()
        self.steps_w.setLayout(steps)
        dl.addSpacing(10)
        dl.addWidget(self.steps_w)
        lay.addWidget(self.drop)
        return page

    def _build_work(self):
        page = QWidget()
        page.setObjectName("page")
        main = QHBoxLayout(page)
        main.setContentsMargins(10, 10, 10, 10)
        main.setSpacing(10)

        # ---------- 左：人物 + 规则
        left, ll = panel()
        ll.addWidget(label(L("<b style='font-size:14px'>目标人物</b>  <span style='color:#9AA6B5;font-size:12px'>点头像切换</span>", "<b style='font-size:14px'>Person</b>  <span style='color:#9AA6B5;font-size:12px'>click a face to switch</span>")))
        self.people_grid = QGridLayout()
        self.people_grid.setSpacing(8)
        self.people_grid.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        pw = QWidget()
        pw.setLayout(self.people_grid)
        ll.addWidget(pw)
        self.btn_more = button("", "ghost", self.toggle_others)
        self.btn_more.setStyleSheet("color:#9AA6B5; border:1px dashed #2E3642; padding:5px;")
        ll.addWidget(self.btn_more)
        self.others_w = QWidget()
        self.others_grid = QGridLayout(self.others_w)
        self.others_grid.setContentsMargins(0, 0, 0, 0)
        self.others_grid.setSpacing(8)
        self.others_grid.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.others_w.setVisible(False)
        ll.addWidget(self.others_w)
        ll.addWidget(sep())
        ll.addWidget(label(L("正脸标准", "Frontal rule"), "h"))
        self.preset_group, w = self._seg_buttons((L("宽松", "Loose"), L("标准", "Standard"), L("严格", "Strict")))
        ll.addWidget(w)
        # 拖人头定角度；旁边是视频里这个角度的真实画面，下面是数字（可直接输入）。窗口矮时收成一行
        self.btn_head = button("", "fold", self.toggle_head)
        ll.addWidget(self.btn_head)
        self.head_w = QWidget()
        self.head_w.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)   # 左栏有空余时别把人头这块撑开
        hl = QVBoxLayout(self.head_w); hl.setContentsMargins(0, 0, 0, 0); hl.setSpacing(8)
        ll.addWidget(self.head_w)
        self.head_user = None       # 手动展开/收起过就听用户的，不再按窗口高矮自动变
        self.sp_yaw = QSpinBox(); self.sp_yaw.setRange(10, 80); self.sp_yaw.setSuffix("°"); self.sp_yaw.setPrefix("≤ ")
        self.sp_pitch = QSpinBox(); self.sp_pitch.setRange(10, 80); self.sp_pitch.setSuffix("°"); self.sp_pitch.setPrefix("≤ ")
        self.sp_yaw.setValue(int(self.settings.get("yaw", 45))); self.sp_pitch.setValue(int(self.settings.get("pitch", 30)))
        self.head = HeadPose(self.sp_yaw.value(), self.sp_pitch.value())
        hl.addWidget(label(L("拖动人头，转到<b style='color:#EEF1F5'>能接受的最大角度</b>", "Drag to the <b style='color:#EEF1F5'>widest angle allowed</b>"), "muted"))
        row = QHBoxLayout(); row.setSpacing(10)
        row.addWidget(self.head, 1)
        self.head_photo = QLabel()
        self.head_photo.setFixedSize(96, 96)
        self.head_photo.setAlignment(Qt.AlignCenter)
        self.head_photo.setWordWrap(True)
        self.head_photo.setStyleSheet("background:#14171c; border:1px solid #2E3642; border-radius:8px; color:#565E6A; font-size:11px;")
        self.head_cap = label("", "muted", wrap=True)
        self.head_cap.setFixedWidth(96)
        self.head_cap.setAlignment(Qt.AlignCenter)
        col = QVBoxLayout(); col.setSpacing(6)
        col.addStretch(); col.addWidget(self.head_photo); col.addWidget(self.head_cap); col.addStretch()
        row.addLayout(col)
        hl.addLayout(row)
        for text, w in ((L("侧脸", "Side turn"), self.sp_yaw), (L("低头 / 抬头", "Up / down tilt"), self.sp_pitch)):
            w.setFixedWidth(76); w.setAlignment(Qt.AlignRight)
            r2 = QHBoxLayout(); r2.addWidget(label(text)); r2.addStretch(); r2.addWidget(w); hl.addLayout(r2)
        self.head_faces = None      # 目标人物的 (脸下标, 左右, 上下, 脸高)
        self.head_pix = {}          # 角度档 → 截图（None = 视频里没有这个角度）
        self.head_want = None
        self.head_timer = QTimer(self); self.head_timer.setSingleShot(True); self.head_timer.timeout.connect(self.update_head_photo)
        self.update_head_photo()
        row = QHBoxLayout(); row.addWidget(label(L("连贯", "Flow"))); row.addStretch()
        self.lbl_strict = label("", "muted"); row.addWidget(self.lbl_strict); ll.addLayout(row)
        self.sl_strict = QSlider(Qt.Horizontal); self.sl_strict.setRange(0, 100); self.sl_strict.setPageStep(10)
        self.sl_strict.setValue(int(self.settings.get("keep", 40))); self.sl_strict.setFocusPolicy(Qt.NoFocus)
        ll.addWidget(self.sl_strict)
        row = QHBoxLayout(); row.addWidget(label(L("剪得更碎", "More cuts"), "muted")); row.addStretch(); row.addWidget(label(L("更连贯", "Smoother"), "muted")); ll.addLayout(row)
        ll.addWidget(label(L("远景", "Distant shots")))
        self.far_group, w = self._seg_buttons((L("都要", "Keep all"), L("去掉远景", "No distant"), L("只要近景", "Close only")))
        self.far_group.button(list(R.FAR).index(self.settings.get("far", "all"))).setChecked(True)
        ll.addWidget(w)
        # 细调（默认收起）
        self.btn_adv = button("", "fold", self.toggle_adv)
        ll.addWidget(self.btn_adv)
        self.adv_w = QWidget()
        al = QVBoxLayout(self.adv_w); al.setContentsMargins(0, 0, 0, 0); al.setSpacing(8)
        self.sp_min = QDoubleSpinBox(); self.sp_min.setRange(0.4, 30); self.sp_min.setSingleStep(0.5)
        self.sp_min.setValue(float(self.settings.get("min_len", 1.5))); self.sp_min.setSuffix(L(" 秒", " s"))
        for text, w in ((L("最短片段", "Shortest clip"), self.sp_min),):
            w.setFixedWidth(84); w.setAlignment(Qt.AlignRight)
            row = QHBoxLayout(); row.addWidget(label(text)); row.addStretch(); row.addWidget(w); al.addLayout(row)
        self.adv_w.setVisible(False)
        ll.addWidget(self.adv_w)
        self._sync_preset()
        ll.addWidget(sep())
        ll.addWidget(label(L("成片时长", "Result length"), "h"))
        self.len_group, w = self._seg_buttons((L("全部", "All"), L("1分", "1m"), L("3分", "3m"), L("5分", "5m"), L("10分", "10m"), L("自定", "Set")))
        self.len_group.button(int(self.settings.get("len_mode", 0))).setChecked(True)
        ll.addWidget(w)
        self.sp_len = QDoubleSpinBox(); self.sp_len.setRange(0.5, 600); self.sp_len.setValue(float(self.settings.get("len_custom", 2)))
        self.sp_len.setSuffix(L(" 分钟", " min")); self.sp_len.setSingleStep(0.5)
        self.sp_len.setVisible(self.len_group.checkedId() == 5)
        ll.addWidget(self.sp_len)
        ll.addStretch()
        self.sp_yaw.valueChanged.connect(lambda: self.on_angle_edit("y"))
        self.sp_pitch.valueChanged.connect(lambda: self.on_angle_edit("p"))
        self.head.liveChanged.connect(self.on_head_live)
        self.head.limitsChanged.connect(self.on_head_release)
        self.head.poseChanged.connect(lambda a, b: self.head_timer.isActive() or self.head_timer.start(100))  # 转动中每 0.1 秒换一次照片
        for w in (self.sp_min, self.sp_len):
            w.valueChanged.connect(self.schedule_recompute)
        for w in (self.sp_yaw, self.sp_pitch, self.sp_min, self.sp_len):
            w.setFocusPolicy(Qt.ClickFocus)   # 只有点进去才占用键盘：切回窗口、滚轮滑过都不抢快捷键
        self.sl_strict.valueChanged.connect(self.schedule_recompute)
        self.preset_group.idClicked.connect(self.on_preset)
        self.far_group.idClicked.connect(self.schedule_recompute)
        self.len_group.idClicked.connect(self.on_len_mode)
        # 窗口矮时人头自动收起（见 _fit_left）；展开后放不下还可以上下滚
        self.left_scroll = QScrollArea()
        self.left_scroll.setWidget(left)
        self.left_scroll.setWidgetResizable(True)
        self.left_scroll.setFixedWidth(300)
        self.left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.left_scroll.setFrameShape(QFrame.NoFrame)
        self.left_scroll.viewport().setObjectName("leftview")   # 只管底板和数字框，别把里面按钮的选中色也盖掉
        self.left_scroll.viewport().setStyleSheet("QWidget#leftview, QSpinBox, QDoubleSpinBox { background: transparent; }")
        self.left_lay = ll
        main.addWidget(self.left_scroll)

        # ---------- 中：播放器 + 时间轴
        center, cl = panel()
        row = QHBoxLayout()
        tabwrap = QFrame(); tabwrap.setObjectName("tabwrap")
        tl = QHBoxLayout(tabwrap); tl.setContentsMargins(3, 3, 3, 3); tl.setSpacing(3)
        self.tab_prev = button(L("成片预览", "Preview"), "tab", lambda: self.set_mode("preview"))
        self.tab_check = button(L("原片检查", "Original"), "tab", lambda: self.set_mode("check"))
        for b in (self.tab_prev, self.tab_check):
            b.setCheckable(True)
            b.setMinimumWidth(L(0, 92))   # 英文选中后加粗会变宽，先留够
            tl.addWidget(b)
        self.tab_prev.setChecked(True)
        row.addWidget(tabwrap)
        # 分割/选段的引导和临时提示：放在画面上方，离进度条近，也不挤底栏按钮
        self.lbl_split_hint = label("")
        self.lbl_split_hint.setStyleSheet("color:#a9c6f5; font-size:13px; padding-left:12px;")
        self.lbl_split_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.lbl_split_hint, 1)
        self.lbl_where = label("", "muted")
        row.addWidget(self.lbl_where)
        cl.addLayout(row)
        if self.video_w is None:   # 换语言重搭界面时接着用同一个画面和播放器：关播放器可能要卡几十秒
            self.video_w = QWidget()
            self.video_w.setAttribute(Qt.WA_DontCreateNativeAncestors)
            self.video_w.setAttribute(Qt.WA_NativeWindow)
            self.video_w.setStyleSheet("background:#000;")
            self.video_w.setMinimumHeight(300)
        cl.addWidget(self.video_w, 1)
        cl.addWidget(self._build_empty(), 1)
        ctl = QHBoxLayout()
        ctl.setSpacing(12)
        self.btn_play = button(ICON_PLAY, None, self.toggle_play)
        self.btn_play.setStyleSheet("font-family:'Segoe MDL2 Assets'; font-size:15px; padding:0;")
        self.btn_play.setFixedSize(44, 38)
        self.slider = CutBar()
        self.slider.cuts_changed.connect(self.on_bar_cuts)
        self.slider.part_clicked.connect(self.on_part_clicked)
        self.slider.cut_dragging.connect(lambda c: self._seek(c, "absolute+keyframes"))
        self.slider.badge_tip = self.badge_tip
        self.slider.badge_hover.connect(self.on_badge_hover)
        self.slider.sliderPressed.connect(lambda: setattr(self, "dragging", True))
        self.slider.sliderReleased.connect(self.on_slider_release)
        self.slider.sliderMoved.connect(self.on_slider_move)
        self.lbl_time = label("00:00 / 00:00")
        self.lbl_time.setStyleSheet("font-size:14px;")
        self.btn_mute = button(ICON_VOL, None, self.toggle_mute)
        self.btn_mute.setStyleSheet("font-family:'Segoe MDL2 Assets'; font-size:15px; padding:0;")
        self.btn_mute.setFixedSize(44, 38)
        self.btn_mute.setToolTip(L("静音（M）", "Mute (M)"))
        self.sl_vol = QSlider(Qt.Horizontal)
        self.sl_vol.setRange(0, 100)
        self.sl_vol.setValue(int(self.settings.get("volume", 80)))
        self.sl_vol.setFixedWidth(110)
        self.sl_vol.setObjectName("big")
        self.sl_vol.setFixedHeight(26)
        self.sl_vol.setFocusPolicy(Qt.NoFocus)
        self.sl_vol.valueChanged.connect(self.on_volume)
        if self.sl_vol.value() == 0:   # 上次把音量拉到 0：一打开就显示静音图标，免得以为没声音是坏了
            self.btn_mute.setText(ICON_MUTE)
            self.btn_mute.setToolTip(L("打开声音（M）", "Unmute (M)"))
        ctl.addWidget(self.btn_play)
        ctl.addWidget(self.slider, 1)
        ctl.addWidget(self.lbl_time)
        ctl.addWidget(self.btn_mute)
        ctl.addWidget(self.sl_vol)
        cl.addLayout(ctl)
        row = QHBoxLayout()
        row.setContentsMargins(0, 6, 0, 0)
        row.setSpacing(6)
        row.addWidget(label(L("<b style='font-size:13px'>原片时间轴</b>", "<b style='font-size:13px'>Timeline</b>")))
        row.addSpacing(14)
        for k, t in ((L("空格", "Space"), L("播放", "Play")), ("C", L("分割", "Split")), ("Ctrl+Z", L("撤销", "Undo"))):   # 只留最常用的，其余点开看
            row.addWidget(label(k, "key"))
            row.addWidget(label(t, "muted"))
            row.addSpacing(6)
        self.keys_pop = KeysPop(self)
        self.btn_keys = button(L("全部快捷键", "Shortcuts"), "ghost", lambda: self.keys_pop.toggle(self.btn_keys))
        self.btn_keys.setStyleSheet("padding:3px 10px; font-size:12px; color:#a9c6f5;")
        row.addWidget(self.btn_keys)
        row.addStretch()
        for t in (L(f"<span style='color:{C_KEEP}'>■</span> 成片", f"<span style='color:{C_KEEP}'>■</span> In result"), L(f"<span style='color:{C_KEEP}'>□</span> 未选", f"<span style='color:{C_KEEP}'>□</span> Off"),
                  L(f"<span style='color:{C_BAD}'>▬</span> 侧脸/低头", f"<span style='color:{C_BAD}'>▬</span> Turned"), L(f"<span style='color:{C_ABSENT}'>▬</span> 不在/远景", f"<span style='color:{C_ABSENT}'>▬</span> Away")):
            row.addWidget(label(t, "muted"))
        cl.addLayout(row)
        self.timeline = Timeline()
        self.timeline.clicked.connect(self.on_timeline)
        self.timeline.tip = self.reason_short
        cl.addWidget(self.timeline)
        main.addWidget(center, 1)

        # ---------- 右：片段
        right, rl = panel()
        right.setFixedWidth(370)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.lbl_seg_head = label(L("<b style='font-size:14px'>片段</b>", "<b style='font-size:14px'>Clips</b>"))
        row.addWidget(self.lbl_seg_head, 1)
        self.btn_fold_all = button(L("全部收起", "Collapse all"), None, self.fold_all)
        self.btn_fold_all.setStyleSheet("padding:5px 10px; font-size:12px;")
        self.btn_fold_all.setVisible(False)
        row.addWidget(self.btn_fold_all)
        rl.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(6)
        for t, v in ((L("全选", "All"), True), (L("全不选", "None"), False), (L("反选", "Invert"), None)):
            b = button(t, None, lambda _=False, v=v: self.set_all(v))
            b.setStyleSheet("padding:5px 10px; font-size:12px;")
            row.addWidget(b)
        row.addStretch()
        rl.addLayout(row)
        tip = label(L("点方块 勾选/取消　·　<b>按住上下拖</b> 连选　·　<b>Shift+点</b> 选一串", "Click a box to select · <b>drag</b> or <b>Shift+click</b> for more"), wrap=True)
        tip.setStyleSheet("background:#142033; border:1px solid #24406a; border-radius:6px; padding:6px 10px; font-size:12px; color:#a9c6f5;")
        rl.addWidget(tip)
        self.seg_scroll = QScrollArea()
        self.seg_scroll.setWidgetResizable(True)
        self.seg_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)   # 只上下滚
        self.seg_box = QWidget()
        self.seg_box.setObjectName("segbox")
        self.seg_box.setStyleSheet("QWidget#segbox { background: transparent; }")
        self.seg_scroll.viewport().setStyleSheet("background: transparent;")
        self.seg_layout = QVBoxLayout(self.seg_box)
        self.seg_layout.setContentsMargins(0, 0, 4, 0)
        self.seg_layout.setSpacing(6)
        self.seg_layout.addStretch()
        self.seg_scroll.setWidget(self.seg_box)
        rl.addWidget(self.seg_scroll, 1)
        main.addWidget(right)
        self.right_panel = right
        return page

    def _build_empty(self):
        """画面位置的提示：没有片段可看时，说清原因并给出下一步。"""
        self.empty_w = QWidget()
        self.empty_w.setObjectName("empty")
        ev = QVBoxLayout(self.empty_w)
        ev.setSpacing(14)
        ev.addStretch()
        self.empty_title = label("")
        self.empty_title.setStyleSheet("font-size:22px; font-weight:bold;")
        self.empty_sub = label("", "muted")
        self.empty_sub.setStyleSheet("font-size:14px;")
        for l in (self.empty_title, self.empty_sub):
            l.setAlignment(Qt.AlignCenter)
            ev.addWidget(l)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addStretch()
        self.empty_do = None        # 蓝色按钮点了做什么
        self.empty_b1 = button("", "big", lambda: self.empty_do and self.empty_do())
        self.empty_b2 = button(L("换个人物", "Try another person"), None, self.next_person)
        self.empty_b2.setStyleSheet("font-size:15px; padding:10px 24px;")
        row.addWidget(self.empty_b1)
        row.addWidget(self.empty_b2)
        row.addStretch()
        ev.addLayout(row)
        ev.addStretch()
        self.empty_w.setVisible(False)
        return self.empty_w

    def _show_empty(self, title="", sub="", do=None, text="", other=False):
        """title 为空 = 收起提示，露出画面。"""
        self.empty_title.setText(title)
        self.empty_sub.setText(sub)
        self.empty_do = do
        self.empty_b1.setText(text)
        self.empty_b1.setVisible(do is not None)
        self.empty_b2.setVisible(other)
        self.video_w.setVisible(not title)
        self.empty_w.setVisible(bool(title))

    def _show_no_segs(self):
        """一个片段都没挑出来：先试标准，再试宽松，哪个能挑出片段就给哪个按钮。"""
        if self.target is None:
            self._show_empty(L("没有找到清楚的人脸", "No clear faces found"), L("这个视频里的人脸太小、太模糊，或者没有人", "Faces in this video are too small or blurry, or there are none"), self.open_video, L("导入别的视频", "Import another video"))
            return
        ru = self.rules()
        far = L(f" · {self.far_group.checkedButton().text()}", f" · {self.far_group.checkedButton().text().lower()}") if ru.min_face else ""
        sub = L(f"现在的要求：侧脸 ≤ {ru.yaw}° · 低头 ≤ {ru.pitch}°{far} · 最短 {ru.min_len:g} 秒", f"Current rules: side ≤ {ru.yaw}° · tilt ≤ {ru.pitch}°{far} · at least {ru.min_len:g}s")
        do, text = None, ""
        for k, t in ((1, L("恢复标准要求", "Use standard rules")), (0, L("改用宽松要求", "Use loose rules"))):
            yaw, pitch = list(R.PRESETS.values())[k]
            if R.segments(self.d, self.target, replace(ru, yaw=yaw, pitch=pitch, tolerance=1.7, min_len=1.5, min_face=0.0), self.cuts):
                do, text = (lambda k=k: self.reset_rules(k)), t
                break
        else:
            sub += L("\n放宽要求也挑不出来，这个人的正脸镜头太少", "\nEven loose rules find nothing. This person has too few frontal shots")
        self._show_empty(L("没有符合要求的片段", "No clips match"), sub, do, text, other=len(self.main_persons) > 1)

    def reset_rules(self, k):
        self.sl_strict.setValue(40)
        self.sp_min.setValue(1.5)
        self.far_group.button(0).setChecked(True)
        self.on_preset(k)

    def next_person(self):
        ks = self.main_persons
        self.select_person(ks[(ks.index(self.person_k) + 1) % len(ks)] if self.person_k in ks else ks[0])

    # ---------- 左栏：人头展开/收起
    def toggle_head(self):
        self.head_user = self.head_w.isHidden()
        self._fit_left()

    def _fit_left(self):
        """左栏放得下就展开人头，放不下就收成一行、间距收紧一点。"""
        def height(show):
            self.head_w.setVisible(show)
            self.left_lay.setSpacing(10 if show else 8)
            self.left_lay.setContentsMargins(14, 14 if show else 12, 14, 14 if show else 8)
            self.left_lay.activate()
            return self.left_lay.sizeHint().height()
        if self.head_user is not None:
            height(self.head_user)
        elif height(True) > self.left_scroll.viewport().height():
            height(False)
        self._sync_head_text()

    def _sync_head_text(self):
        self.btn_head.setText(L(f"拖人头细调角度　侧 {self.sp_yaw.value()}° · 低 {self.sp_pitch.value()}°　{'▾' if self.head_w.isHidden() else '▴'}", f"Fine-tune angle: side {self.sp_yaw.value()}° · tilt {self.sp_pitch.value()}° {'▾' if self.head_w.isHidden() else '▴'}"))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QTimer.singleShot(0, self._fit_window)   # 等布局排好再量

    def _fit_window(self):
        if self.pages.currentIndex() == 1:
            self._fit_left()
        full = self.lbl_out_dir.toolTip()
        w = self.lbl_out_dir.width()
        d = str(Path(full).parent).rstrip(os.sep) + os.sep if full else ""
        self.lbl_out_dir.setText(self.lbl_out_dir.fontMetrics().elidedText(d, Qt.ElideMiddle, w) if w >= 60 else "")   # 太窄就不显示半截路径

    # ================================================================ 页面状态
    def show_page_drop(self):
        has = self.video is not None
        busy = self.analyze_worker is not None
        self.pages.setCurrentIndex(0)
        self.drop_title.setText(Path(self.video).name if has else L("把视频拖到这里", "Drop a video here"))
        if has and self.info:
            done = self.has_cache()
            self.drop_sub.setText(f"{min(self.info.width, self.info.height)}p · {self.info.fps:.0f}fps" + (L("　·　已分析过", " · already analyzed") if done else ""))
            self.drop_dur.setText(fmt(self.info.duration))
            self.drop_dur.adjustSize()
            self.drop_dur.move(400 - self.drop_dur.width() - 8, 225 - self.drop_dur.height() - 8)
        else:
            self.drop_sub.setText(L("或点「＋ 导入」", "or click Import"))
        self.drop_icon.setVisible(not has)
        self.thumb_box.setVisible(has)
        self.thumb_cap.setVisible(has)
        self.thumb_cap.setText(L("点右上角可显示画面", "Use the top-right button to show the picture") if self.settings.get("hide_thumb") else L("点右上角可隐藏画面", "Use the top-right button to hide the picture"))
        self.mascot_w.setVisible(busy)
        self.ana_w.setVisible(busy)
        self.drop_title.setVisible(not busy)
        self.drop_sub.setVisible(not busy)
        self.drop_go.setVisible(has and not busy)
        self.drop_cancel.setVisible(busy)
        self.steps_w.setVisible(not has)
        self.btn_analyze.setEnabled(has and not busy)
        self.btn_analyze.setText(L("▶ 开始分析", "▶ Analyze"))
        self.btn_clear.setEnabled(has and not busy)
        self.btn_open.setEnabled(not busy)
        self.btn_lang.setEnabled(not busy)
        self.btn_open.setObjectName("" if has else "primary")
        repolish(self.btn_open)
        self.chip_file.setVisible(has)
        self.chip_time.setVisible(False)
        self.btn_out.setEnabled(has)
        self.btn_dir.setEnabled(has)
        self.update_summary()

    def show_page_work(self):
        self.pages.setCurrentIndex(1)
        self.btn_analyze.setEnabled(True)
        self.btn_analyze.setText(L("↻ 重新分析", "↻ Analyze again"))
        self.btn_clear.setEnabled(True)
        self.btn_open.setEnabled(True)
        self.btn_lang.setEnabled(True)
        QTimer.singleShot(0, self._fit_window)

    def switch_lang(self):
        """换语言：界面按新语言重新搭一遍，选的人、勾选、分割、播放位置都接着用。"""
        if self.analyze_worker is not None or self.export_worker is not None:
            return
        self.recompute_timer.stop()
        self.settings["lang"] = L("en", "zh")
        self._save_rules()
        apply_lang(self.settings["lang"])
        src_t, mode, each, out = self.current_source_time(), self.mode, self.split_each(), self.ed_out.text()
        for w in self.thumb_workers.values():
            w.cancel = True
        self.keys_pop.deleteLater()
        self.person_cards, self.seg_cards, self.group_heads = [], [], []
        self._build()
        self.lbl_strict.setText(L(f"转头 {self.tolerance():.1f} 秒内不剪断", f"keep turns under {self.tolerance():.1f}s"))
        self.setWindowTitle(L("正脸剪辑", "Frontal Face Cut") + (f" — {Path(self.video).name}" if self.video else ""))
        if self.video:
            self._show_chip_file()
            self.ed_out.setText(out)
            self.run_thumbs("c", [(("c", 0), self.info.duration * 0.15, None, 398, 223)])
        self.mode_group.button(int(each)).setChecked(True)
        if self.player._p is not None:
            self._show_vol_icon()
        if self.d is None:
            self.show_page_drop()
            return
        self.show_page_work()
        self._show_chip_time()
        self._pos, self._load_src, self._want, self.mode = None, src_t, None, "preview"
        self._fill_people()
        if not self.persons:
            self._show_no_segs()
            self.update_summary()
            return
        self.select_person(self.person_k or 0)
        if mode == "check":
            self.set_mode("check", at=src_t)

    # ================================================================ 拖放 / 导入 / 清除
    def dragEnterEvent(self, e):
        if self.analyze_worker is None and self.export_worker is None and self._drop_path(e.mimeData()):
            e.acceptProposedAction()
            self.drop.setProperty("hot", True)
            repolish(self.drop)

    def dragLeaveEvent(self, e):
        self.drop.setProperty("hot", False)
        repolish(self.drop)

    def dropEvent(self, e):
        self.drop.setProperty("hot", False)
        repolish(self.drop)
        p = self._drop_path(e.mimeData())
        if p:
            QTimer.singleShot(0, lambda: self.load(p))  # 先让拖放结束，再弹确认框

    @staticmethod
    def _drop_path(mime):
        for u in mime.urls():
            p = u.toLocalFile()
            if p and Path(p).suffix.lower() in VIDEO_EXT:
                return p
        return None

    def open_video(self):
        start = str(Path(self.video).parent) if self.video else ""
        path, _ = QFileDialog.getOpenFileName(self, L("选择视频", "Choose a video"), start,
                                              L("视频", "Videos") + " (*.mp4 *.mov *.mkv *.avi *.m4v *.ts *.flv *.webm *.wmv *.mts *.m2ts);;" + L("所有文件", "All files") + " (*)")
        if path:
            self.load(path)

    def load(self, path):
        if self.analyze_worker is not None or self.export_worker is not None:
            return
        if self.video and os.path.abspath(path) == os.path.abspath(self.video):
            return
        if self.d is not None:
            r = QMessageBox.question(self, L("替换当前工作", "Replace current work"),
                                     L(f"导入「{Path(path).name}」会替换当前的工作（选人、勾选的片段）。\n{self.cache_note()}\n\n继续吗？",
                                       f"Importing “{Path(path).name}” replaces your current work (person and selected clips).\n{self.cache_note()}\n\nContinue?"),
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if r != QMessageBox.Yes:
                return
        try:
            info = probe(path)
            if not info.width:
                raise RuntimeError(L("没有画面", "no video stream"))
        except Exception as e:
            if not os.path.exists(path):
                why = L("文件不见了，可能被移走、改名或删掉了。", "The file is gone. It may have been moved, renamed or deleted.")
            elif isinstance(e, FileNotFoundError):
                why = L("软件少了读视频用的组件（ffprobe），请重新安装软件。", "ffprobe is missing. Install FFmpeg and add it to PATH.")
            else:
                why = L("文件可能损坏、没下载完，或者不是视频。\n先用播放器试试能不能播放，不能播放就换一个文件。", "It may be damaged, incomplete, or not a video.\nCheck whether it plays in a video player. If not, try another file.")
            QMessageBox.warning(self, L("打不开", "Can't open"), L(f"读不了这个视频：\n{Path(path).name}\n\n{why}", f"This video can't be read:\n{Path(path).name}\n\n{why}"))
            return
        self.reset_work()
        self.video, self.info = path, info
        self.setWindowTitle(L(f"正脸剪辑 — {Path(path).name}", f"Frontal Face Cut — {Path(path).name}"))
        self._show_chip_file()
        src = Path(path)
        self.out_custom = False
        self.ed_out.setText(self.default_out())
        self.show_toast(False)
        self.drop_thumb.clear()
        self.run_thumbs("c", [(("c", 0), info.duration * 0.15, None, 398, 223)])
        self.show_page_drop()
        if not cache_path(path).exists():  # 没分析过：趁用户还没点“开始分析”，后台先把识别模型加载好
            self.prewarm(info.height > info.width)
        else:
            if self.analyzer:
                self.analyzer.close()  # 分析过的视频直接读结果，用不到识别进程：关掉释放显存
            QTimer.singleShot(0, self.start_analyze)  # 分析过的直接读结果进入挑选，不用再点一次

    def _show_chip_file(self):
        i = self.info
        self.chip_file.setText(f"<span style='color:#EEF1F5'>{Path(self.video).name}</span> · {i.width}×{i.height} · {i.fps:.0f}fps · {fmt(i.duration)}")

    def prewarm(self, portrait=False):
        """后台加载识别进程和模型（约 5 秒），不卡界面。开软件时先按横屏加载，导入竖屏视频会自动换。"""
        if self.analyze_worker is not None:
            return
        if self.analyzer is None:
            self.analyzer = Analyzer()
        self.analyzer.warm(portrait)

    def reset_work(self):
        for w in self.thumb_workers.values():
            w.cancel = True
        self._pos = self._load_src = self._want = None
        self.player.command("stop")
        self.clear_overlay()
        self.d = None
        self.cuts = self.tid = self.target = self.reasons = None
        self.persons, self.segs, self.offsets = [], [], []
        self.removed, self.splits, self.part_off = [], [], set()
        self.split_undo, self.split_redo, self.person_k = [], [], None
        self.person_edits, self.dirty = {}, False
        self.user_keep = {}
        self.folded = set()
        self.total = 0.0
        self._clear_people()
        self._clear_segs()
        self.mode = "preview"
        self.tab_prev.setChecked(True)
        self.tab_check.setChecked(False)
        self.lbl_where.setText("")
        self.timeline.pos = -1
        self.timeline.set_data(0.0, [], None, 5.0)
        self.slider.cuts = []

    def has_cache(self):
        """当前视频有没有存下分析结果（原片不见了也算没有）。"""
        try:
            return cache_path(self.video).exists()
        except OSError:
            return False

    def cache_note(self):
        return (L("当前视频的分析结果会保留，以后再打开不用重新分析。", "The analysis is kept, so opening this video again is instant.") if self.has_cache() else
                L("当前视频的分析结果没有保留，以后再打开要重新分析。", "The analysis is not kept, so this video must be analyzed again next time."))

    def clear_work(self):
        if self.video is None or self.analyze_worker is not None or self.export_worker is not None:
            return
        if self.d is not None:
            r = QMessageBox.question(self, L("清除", "Clear"), L(f"清除当前工作，回到开始界面？\n{self.cache_note()}", f"Clear the current work and go back to the start?\n{self.cache_note()}"),
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if r != QMessageBox.Yes:
                return
        self.reset_work()
        if self.analyzer:
            self.analyzer.close()  # 回到开始界面：预加载好的识别进程也关掉，释放显存
        self.video = self.info = None
        self.setWindowTitle(L("正脸剪辑", "Frontal Face Cut"))
        self.ed_out.setText("")
        self.show_toast(False)
        self.show_page_drop()

    # ================================================================ 分析
    def start_analyze(self):
        if self.video is None or self.analyze_worker is not None or self.export_worker is not None:
            return
        if not os.path.exists(self.video):
            QMessageBox.warning(self, L("找不到原视频", "Original video not found"), L(f"原视频被移走、改名或删掉了：\n{self.video}\n\n放回原处再试，或重新导入。", f"The original video was moved, renamed or deleted:\n{self.video}\n\nPut it back and try again, or import it again."))
            return
        if self.d is not None:
            if QMessageBox.question(self, L("重新分析", "Analyze again"), L("用同一个视频重新分析一遍？（会覆盖之前的分析结果）", "Analyze this video again? This replaces the previous analysis."),
                                    QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
                return
            try:
                cache_path(self.video).unlink()
            except OSError:
                pass
            v, info = self.video, self.info
            self.reset_work()
            self.video, self.info = v, info
        if self.analyzer is None:
            self.analyzer = Analyzer()
        self.t_analyze = time.perf_counter()
        self.analyze_worker = AnalyzeWorker(self.analyzer, self.video)
        self.analyze_worker.progress.connect(self.on_analyze_progress)
        self.analyze_worker.done.connect(self.on_analyzed)
        self.analyze_worker.failed.connect(self.on_analyze_failed)
        self.ana_t0, self.ana_t1 = time.perf_counter(), None
        self.drop_prog.setValue(0)
        self.steps.set_state(0, [L("首次使用：为显卡生成加速引擎，约 1～3 分钟，只需一次", "First run: building the GPU engine, 1–3 min, only once") if not trt_ready() else L("加载识别模型", "Loading models"),
                                 L("找人脸 · 认人 · 判断朝向", "Faces · people · angles"), L("几秒钟", "A few seconds"), ""])
        self.mascot.text = L("准备中…", "Preparing…")
        self.lbl_ana_left.setText(L("正在启动识别…", "Starting…"))
        self.lbl_ana_right.setText("")
        self._set_stats(0, 0, 0)
        self.show_page_drop()
        self._start_thread(self.analyze_worker)

    def _start_thread(self, worker):
        th = WorkerThread(worker, self)
        th.finished.connect(self._thread_done)
        self._threads.append((th, worker))
        th.start()

    def _thread_done(self):
        """后台任务做完就把线程收掉，不越积越多。"""
        th = self.sender()
        self._threads = [x for x in self._threads if x[0] is not th]
        th.wait()
        th.deleteLater()

    def _set_stats(self, faces, frames, speed):
        big = "<span style='font-size:20px; font-weight:bold'>{}</span><br><span style='color:#9AA6B5; font-size:12px'>{}</span>"
        self.stat_faces.setText(big.format(f"{faces:,}", L("找到的人脸", "Faces found")))
        self.stat_seen.setText(big.format(f"{frames:,}", L("看过的画面", "Frames scanned")))
        self.stat_speed.setText(big.format(L(f"{speed:.0f} 倍", f"{speed:.0f}×") if speed > 0 else "—", L("速度", "Speed")))

    def on_analyze_progress(self, done, total, speed, faces):
        if self.analyze_worker is None or self.analyze_worker.cancel or total <= 0:
            return
        if self.ana_t1 is None:  # 第一次收到进度 = 模型加载好了
            self.ana_t1 = time.perf_counter()
            self.steps.set_sub(0, L(f"用时 {human(self.ana_t1 - self.ana_t0)}", f"Took {human(self.ana_t1 - self.ana_t0)}"))
        cur = 2 if done >= total - 0.01 else 1
        self.steps.set_state(cur)
        self.mascot.text = L("在找正脸…", "Finding faces…") if cur == 1 else L("整理一下…", "Tidying up…")
        self.drop_prog.setValue(int(done / total * 1000))
        self.lbl_ana_left.setText(L(f"已看 <b>{fmt(done)}</b> / {fmt(total)}", f"Scanned <b>{fmt(done)}</b> / {fmt(total)}"))
        if cur == 2:
            self.lbl_ana_right.setText(L("马上好", "Almost done"))
        elif speed > 0 and done > total * 0.03:   # 刚开始几秒速度还没上来，估出来会偏大很多
            self.lbl_ana_right.setText(L(f"约剩 <b>{human((total - done) / speed)}</b>", f"About <b>{human((total - done) / speed)}</b> left"))
        else:
            self.lbl_ana_right.setText(L("正在估算时间…", "Estimating time…"))
        self._set_stats(faces, int(done * 5), speed if done > 0 else 0)

    def cancel_analyze(self):
        if self.analyze_worker:
            self.analyze_worker.cancel = True
            self.mascot.text = L("正在取消…", "Cancelling…")
            self.lbl_ana_left.setText(L("正在取消…", "Cancelling…"))

    def on_analyze_failed(self, msg, detail=""):
        self.analyze_worker = None
        if self.analyzer:
            self.analyzer.close()
        self.show_page_drop()
        if msg != "已取消":
            self._fail(L("分析失败", "Analysis failed"), msg, detail)

    def on_analyzed(self, d):
        cached, prep = self.analyze_worker.cached, self.analyze_worker.prep
        self.analyze_worker = None
        el = time.perf_counter() - self.t_analyze
        self.d = d
        self.cuts, self.tid, self.persons = prep
        self.show_page_work()
        self.ana_info = (cached, el)
        self._show_chip_time()
        if self.analyzer:
            self.analyzer.close()  # 识别进程用完就关，释放约 5GB 内存
        self._fill_people()
        if not self.persons:
            self._show_no_segs()
            self.update_summary()
            return
        self.select_person(0)

    def _show_chip_time(self):
        cached, el = self.ana_info
        x = float(self.d["duration"]) / max(el, 0.1)
        self.chip_time.setText(L("已分析过", "Already analyzed") if cached else L(f"分析 <span style='color:#EEF1F5'>{fmt(el)}</span> · {x:.0f}倍速",
                                                        f"Analyzed in <span style='color:#EEF1F5'>{fmt(el)}</span> · {x:.0f}×"))
        self.chip_time.setVisible(True)

    # ================================================================ 人物
    def _clear_people(self):
        for grid in (self.people_grid, self.others_grid):
            while grid.count():
                w = grid.takeAt(0).widget()
                if w:
                    w.deleteLater()
        self.person_cards = []
        self.btn_more.setVisible(False)
        self.others_w.setVisible(False)

    def _fill_people(self):
        self._clear_people()
        main = [k for k, p in enumerate(self.persons) if p.share >= R.MAIN_SHARE][:12]
        if not main:
            main = list(range(min(3, len(self.persons))))
        others = [k for k in range(len(self.persons)) if k not in main][:18]
        self.main_persons = main
        jobs = []
        for k, p in enumerate(self.persons):
            if k not in main and k not in others:
                self.person_cards.append(None)
                continue
            c = PersonCard(k, p)
            c.clicked.connect(self.select_person)
            self.person_cards.append(c)
            grid, n = (self.people_grid, main.index(k)) if k in main else (self.others_grid, others.index(k))
            grid.addWidget(c, n // 3, n % 3)
            jobs.append((("p", k), float(self.d["frame"][p.rep]) / float(self.d["fps"]), tuple(self.d["box"][p.rep]), 76, 92))
        self.btn_more.setVisible(bool(others))
        self.btn_more.setText(L(f"其他 {len(others)} 人（出现很少）▾", f"{len(others)} more (rarely seen) ▾"))
        self.run_thumbs("p", jobs)
        QTimer.singleShot(0, self._fit_window)   # 人物多一排少一排，左栏高度会变

    def toggle_others(self):
        v = not self.others_w.isVisible()
        self.others_w.setVisible(v)
        self.btn_more.setText(self.btn_more.text()[:-1] + ("▴" if v else "▾"))

    def select_person(self, k):
        if self.d is None or k >= len(self.persons):
            return
        for c in self.person_cards:
            if c:
                c.set_selected(c.idx == k)
        if k != self.person_k:
            # 分割是按这个人的成片切的，不能带到别人身上：各人存各人的，点回来再还原
            if self.person_k is not None:
                self.person_edits[self.person_k] = (self.splits, self.part_off, self.split_undo, self.split_redo,
                                                    self.user_keep, self.folded, self.dirty)
            (self.splits, self.part_off, self.split_undo, self.split_redo,
             self.user_keep, self.folded, self.dirty) = self.person_edits.pop(k, ([], set(), [], [], {}, set(), False))
            self.person_k = k
        self.target, _ = R.lock(self.d, self.persons[k].center, self.tid)
        self._prepare_head_faces()
        self.recompute()

    # ================================================================ 规则 / 片段
    def tolerance(self):
        return round(0.2 + 3.8 * self.sl_strict.value() / 100, 1)  # 连贯：往右越连贯

    def far_key(self):
        return list(R.FAR)[max(0, self.far_group.checkedId())]

    def rules(self):
        k = self.len_group.checkedId()
        target = [0, 60, 180, 300, 600, self.sp_len.value() * 60][k] if k >= 0 else 0
        return R.Rules(yaw=self.sp_yaw.value(), pitch=self.sp_pitch.value(), tolerance=self.tolerance(),
                       min_len=self.sp_min.value(), target=float(target), min_face=float(R.FAR[self.far_key()]))

    def _seg_buttons(self, texts):
        wrap = QFrame()
        wrap.setObjectName("segwrap")
        wl = QHBoxLayout(wrap)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.setSpacing(0)
        g = QButtonGroup(self)
        for k, t in enumerate(texts):
            b = button(t, "seg")
            b.setCheckable(True)
            g.addButton(b, k)
            wl.addWidget(b)
        return g, wrap

    def _sync_preset(self):
        """角度和哪个「正脸标准」一致就点亮哪个；都不一致（细调过）就都不亮。"""
        cur = (self.sp_yaw.value(), self.sp_pitch.value())
        self.preset_group.setExclusive(False)
        for k, v in enumerate(R.PRESETS.values()):
            self.preset_group.button(k).setChecked(v == cur)
        self.preset_group.setExclusive(True)
        self._sync_head_text()
        self.btn_adv.setText(L(f"细调　最短片段 {self.sp_min.value():g} 秒　{'▴' if self.adv_w.isVisible() else '▾'}", f"More: shortest clip {self.sp_min.value():g}s {'▴' if self.adv_w.isVisible() else '▾'}"))

    def _set_angles(self, yaw, pitch):
        for w, v in ((self.sp_yaw, yaw), (self.sp_pitch, pitch)):
            w.blockSignals(True); w.setValue(v); w.blockSignals(False)
        self._sync_head_text()

    def on_preset(self, k):
        yaw, pitch = list(R.PRESETS.values())[k]
        self._set_angles(yaw, pitch)
        self.head.set_limits(yaw, pitch, "demo")
        self._sync_preset()
        self.schedule_recompute()

    def on_angle_edit(self, axis=None):
        """在数字框里改了角度：人头转过去给你看。"""
        self.head.set_limits(self.sp_yaw.value(), self.sp_pitch.value(), axis)
        self._sync_preset()
        self.schedule_recompute()

    def on_head_live(self, yaw, pitch):
        """拖人头时数字跟着变；松手才重新挑片段。"""
        self._set_angles(yaw, pitch)

    def on_head_release(self, yaw, pitch):
        self._set_angles(yaw, pitch)
        self._sync_preset()
        self.schedule_recompute()

    # ---------------------------------------------------------------- 人头旁边：视频里这个角度的样子
    def _prepare_head_faces(self):
        self.head_pix, self.head_want = {}, None
        self.head_faces = None
        if self.d is not None and self.target is not None:
            idx = self.target[self.target >= 0]
            if len(idx):
                fh = R.face_hs(self.d, idx)
                self.head_faces = (idx, self.d["yaw"][idx], self.d["pitch"][idx], fh)
        self.update_head_photo()

    def update_head_photo(self):
        a, b = self.head.cur
        side = abs(b) <= abs(a)
        v = a if side else b
        key = ("y" if side else "p", int(round(v / 5) * 5))
        if side:
            word = L("正面", "front") if key[1] == 0 else L(f"侧 {abs(key[1])}°", f"side {abs(key[1])}°")
        else:
            word = L(f"{'低头' if key[1] > 0 else '抬头'} {abs(key[1])}°", f"{'down' if key[1] > 0 else 'up'} {abs(key[1])}°")
        if self.head_faces is None or self.d is None:
            self.head_want = None
            self.head_photo.setPixmap(QPixmap())
            self.head_photo.setText(L("识别视频后\n这里显示\n真实画面", "A real frame\nshows here\nafter analysis"))
            self.head_cap.setText(word)
            return
        self.head_want = key
        if key not in self.head_pix:
            idx, Y, P, fh = self.head_faces
            # 图片里的左右和画面方向相反：鼻尖往画面右 = 识别结果里的负角度
            want, main, other = (-key[1], Y, P) if side else (key[1], P, Y)
            ok = np.abs(other) < 20
            j = None
            if ok.any():
                cand = np.where(ok)[0]
                c = cand[np.argmin(np.abs(main[cand] - want) * 3 - fh[cand] / 100)]
                if abs(main[c] - want) <= 6:
                    j = int(idx[c])
            if j is None:
                self.head_pix[key] = None
            else:
                for k2 in [k2 for k2, v2 in self.head_pix.items() if isinstance(v2, str)]:
                    del self.head_pix[k2]   # 上一张还没取完就被新任务顶掉了，下次再取
                self.head_pix[key] = "loading"
                t = float(self.d["frame"][j]) / float(self.d["fps"])
                self.run_thumbs("h", [(("h", key), t, tuple(self.d["box"][j]), 96, 96)])
        pix = self.head_pix.get(key)
        if pix is None:
            self.head_photo.setPixmap(QPixmap())
            self.head_photo.setText(L("视频里\n没有这个\n角度的脸", "No face at\nthis angle\nin the video"))
            self.head_cap.setText(L(f"<span style='color:#F2A33A'>没有{word}</span>", f"<span style='color:#F2A33A'>no {word}</span>"))
        elif isinstance(pix, QPixmap):
            self.head_photo.setPixmap(pix)
            self.head_cap.setText(L(f"片中{word}", f"seen: {word}"))
        else:   # 还在读图：先显示读取中，免得和说明对不上
            self.head_photo.setPixmap(QPixmap())
            self.head_photo.setText(L("读取中…", "Loading…"))
            self.head_cap.setText(L(f"片中{word}", f"seen: {word}"))

    def toggle_adv(self):
        self.adv_w.setVisible(not self.adv_w.isVisible())
        self._sync_preset()

    def on_len_mode(self, k):
        self.sp_len.setVisible(k == 5)
        self.schedule_recompute()

    def schedule_recompute(self):
        self.lbl_strict.setText(L(f"转头 {self.tolerance():.1f} 秒内不剪断", f"keep turns under {self.tolerance():.1f}s"))
        self._sync_preset()
        self.recompute_timer.start(150)

    def _save_rules(self):
        self.settings.update(yaw=self.sp_yaw.value(), pitch=self.sp_pitch.value(), keep=self.sl_strict.value(), far=self.far_key(),
                             min_len=self.sp_min.value(), len_mode=self.len_group.checkedId(), len_custom=self.sp_len.value())
        save_settings(self.settings)

    def recompute(self):
        self._save_rules()
        if self.d is None or self.target is None:
            return
        ru = self.rules()
        src_t = self.current_source_time()
        self.segs = R.segments(self.d, self.target, ru, self.cuts)
        self._apply_user_keep()
        self.reasons = R.frame_reasons(self.d, self.target, ru)
        self._overlay_key = None
        self._fill_segs()
        self.update_timeline()
        self.update_summary()
        if self.mode == "preview":
            self.rebuild_preview(src_t)

    def _clear_segs(self):
        for c in self.seg_cards:
            c.deleteLater()
        self.seg_cards = []

    def _fill_segs(self):
        for c in self.seg_cards[len(self.segs):]:
            c.deleteLater()
        del self.seg_cards[len(self.segs):]
        jobs = []
        for i, s in enumerate(self.segs):
            if i < len(self.seg_cards):
                self.seg_cards[i].bind(i, s)
            else:
                c = SegCard(i, s)
                c.toggle_press.connect(self.on_toggle_press)
                c.drag_to.connect(self.on_drag_to)
                c.drag_end.connect(self.on_drag_end)
                c.clicked.connect(self.on_seg_click)
                self.seg_layout.insertWidget(self.seg_layout.count() - 1, c)
                self.seg_cards.append(c)
            if i < 300:
                jobs.append((("s", i), s.start + min(1.0, s.length / 2), None, 112, 63))
        self.run_thumbs("s", jobs)

    def update_summary(self):
        kept = self.kept()
        ok = bool(kept) and self.export_worker is None and self.d is not None
        self.btn_export.setEnabled(ok)
        free = self.export_worker is None
        for b in (self.btn_split, self.btn_clear_split):   # 没有成片时分割无从谈起，灰掉
            b.setEnabled(free and bool(kept))
        self.btn_undo.setEnabled(free and bool(self.split_undo))
        self.btn_redo.setEnabled(free and bool(self.split_redo))
        self.lbl_go1.setStyleSheet(f"font-size:18px; font-weight:bold; color:{'#FFFFFF' if ok else '#565E6A'}; background:transparent;")
        self.lbl_go2.setStyleSheet(f"font-size:12px; color:{'#dce9ff' if ok else '#565E6A'}; background:transparent;")
        parts = self.parts()
        picked = [pt for pt in parts if pt[2] not in self.part_off]
        total = sum(b - a for a, b, _ in picked)
        self.mode_wrap.setVisible(len(picked) >= 2)
        groups = len(parts) if len(parts) >= 2 and self.segs else 0
        files = self.split_each() and len(picked) >= 2
        split = L(f" · 分 {groups} {'个文件' if files else '段'}", f" · {many(groups, 'file' if files else 'part')}") if groups else ""
        self.lbl_seg_head.setText(L("<b style='font-size:14px'>片段</b>", "<b style='font-size:14px'>Clips</b>") + "  <span style='color:#9AA6B5;font-size:12px'>"
                                  + L(f"{len(self.segs)} 个 · 已选 {len(kept)}", f"{len(self.segs)} · {len(kept)} selected") + split + "</span>")
        self._layout_groups(parts)
        n = len(picked) if self.split_each() else min(1, len(picked))
        if kept and not picked:
            self.btn_export.setEnabled(False)
        self._show_split_hint()
        self.slider.show_cuts = self.mode == "preview"
        self.slider.cuts = [a for a, _, _ in parts[1:]]
        self.slider.off = [(a, b) for a, b, k in parts if k in self.part_off]
        self.slider.update()
        if not self.info or total <= 0:
            self.lbl_sum.setText("<span style='font-size:22px; font-weight:bold'>00:00</span>"
                                 f"<span style='color:#9AA6B5; font-size:12px'>　{L('分析后显示', 'after analysis') if self.d is None else L('还没有要导出的内容', 'nothing to export')}</span>")
            self.lbl_go2.setText("" if self.d is None else L("所有段都不要了", "All parts skipped") if kept else L("先勾选片段", "Select clips first") if self.segs else L("没有可导出的片段", "Nothing to export"))
            return
        px = self.info.width * self.info.height / (1920 * 1080)
        fps = self.info.fps or 30.0
        est_size = total * 10e6 * px * fps / 30 / 8   # 显卡编码 1080p 30 帧约 10Mbps，画面越大、帧率越高越大
        est_time = 1.5 + total * fps * px / 750       # 实测每秒约编 750 张 1080p 画面（4K 60 帧约 3.5 倍速）
        self.lbl_sum.setText(f"<span style='font-size:22px; font-weight:bold'>{fmt(total)}</span>"
                             f"<span style='color:#9AA6B5; font-size:12px'>　{L('约', '~')} {size_text(est_size)} · {L('原画质 ', '')}{min(self.info.width, self.info.height)}p</span>")
        if kept and not picked:
            self.lbl_go2.setText(L("所有段都不要了", "All parts skipped"))
        elif kept:
            self.lbl_go2.setText((L(f"{n} 个文件 · ", f"{many(n, 'file')} · ") if len(picked) > 1 else "") + L(f"约 {human(est_time)}", f"about {human(est_time)}"))
        else:
            self.lbl_go2.setText(L("先勾选片段", "Select clips first") if self.d is not None else "")

    def update_timeline(self):
        fps = float(self.d["fps"])
        dur = float(self.d["duration"]) or len(self.reasons) / fps
        bad = np.isin(self.reasons, (R.SIDE, R.PITCH, R.FRONT)).astype(int)  # 橙：人在但不合格；灰：不在/远景
        self.timeline.removed = [(max(a, s.start), min(b, s.end)) for s in self.segs if s.keep
                                 for a, b in self.removed if a < s.end and b > s.start]
        self.timeline.set_data(dur, [(s.start, s.end, s.keep) for s in self.segs], bad, fps)

    def _after_keep_change(self, src_t):
        self._overlay_key = None
        self.show_toast(False)
        self.update_timeline()
        self.update_summary()
        if self.mode == "preview":
            self.rebuild_preview(src_t)

    def _set_keep(self, k, v):
        s = self.segs[k]
        self.user_keep = {r: x for r, x in self.user_keep.items() if not (r[0] < s.end and r[1] > s.start)}
        self.user_keep[(s.start, s.end)] = v
        if s.keep != v:
            s.keep = v
            self.seg_cards[k].set_keep(v)

    def _apply_user_keep(self):
        """规则变了片段会重算：和手动改过的片段重叠一半以上的，沿用手动的选择。"""
        for s in self.segs:
            best, val = 0.0, None
            for (a, b), v in self.user_keep.items():
                ov = min(b, s.end) - max(a, s.start)
                if ov > best and ov >= 0.5 * min(s.length, b - a):   # 新段大半落在旧段里，或旧段大半落在新段里
                    best, val = ov, v
            if val is not None:
                s.keep = val

    def on_toggle_press(self, i, shift):
        """点开关：切换这一段，并开始“拖动连选”；Shift+点：从上次点的那段到这段，全部设成同一个状态。"""
        if not 0 <= i < len(self.segs):
            return
        v = not self.segs[i].keep
        self.push_undo()   # 勾选也能 Ctrl+Z（一次拖动连选算一步）
        self._src_before = self.current_source_time()
        if shift and self.last_toggle is not None and self.last_toggle < len(self.segs):
            a, b = sorted((self.last_toggle, i))
            for k in range(a, b + 1):
                self._set_keep(k, v)
            self.last_toggle = i
            self._after_keep_change(self._src_before)
            return
        self.paint_val = v
        self._set_keep(i, v)
        self.last_toggle = i
        self.update_timeline()
        self.update_summary()

    def on_drag_to(self, gp):
        if self.paint_val is None:
            return
        vp = self.seg_scroll.viewport()
        y = vp.mapFromGlobal(gp).y()
        sb = self.seg_scroll.verticalScrollBar()
        if y < 24:
            sb.setValue(sb.value() - 18)  # 拖到边上自动滚动
        elif y > vp.height() - 24:
            sb.setValue(sb.value() + 18)
        w = QApplication.widgetAt(gp)
        while w is not None and not isinstance(w, SegCard):
            w = w.parentWidget()
        if w is not None and w.idx < len(self.segs) and self.segs[w.idx].keep != self.paint_val:
            self._set_keep(w.idx, self.paint_val)
            self.last_toggle = w.idx
            self.update_timeline()
            self.update_summary()

    def on_drag_end(self):
        if self.paint_val is not None:
            self.paint_val = None
            self._after_keep_change(self._src_before)  # 松手后才重建预览，拖动时不卡

    def set_all(self, v):
        """v=True 全选，False 全不选，None 反选。"""
        if not self.segs:
            return
        self.push_undo()
        src_t = self.current_source_time()
        for k, sg in enumerate(self.segs):
            self._set_keep(k, (not sg.keep) if v is None else v)
        self._after_keep_change(src_t)

    def on_seg_click(self, i):
        if 0 <= i < len(self.segs):
            s = self.segs[i]
            if self.mode == "preview" and s.keep:
                self.seek_source(s.start)
            elif self.mode == "check":
                self.seek_source(s.start)
            else:
                self.set_mode("check", at=s.start)
                self.flash(L("这段没勾选，已切到「原片检查」给你看", "Clip not selected, showing the original"), 4)

    def run_thumbs(self, kind, jobs):
        old = self.thumb_workers.get(kind)
        if old:
            old.cancel = True
        w = ThumbWorker(self.video, jobs)
        w.ready.connect(self.on_thumb)
        self.thumb_workers[kind] = w
        self._start_thread(w)

    def on_thumb(self, key, pix):
        if self.sender() is not self.thumb_workers.get(key[0]):
            return  # 旧任务的结果
        kind, k = key
        if kind == "c":
            self.drop_thumb.setPixmap(pix)
        elif kind == "p" and k < len(self.person_cards) and self.person_cards[k]:
            self.person_cards[k].set_pix(pix)
        elif kind == "s" and k < len(self.seg_cards):
            self.seg_cards[k].set_pix(pix)
        elif kind == "h":
            self.head_pix[k] = pix
            if k == self.head_want:
                self.head_photo.setPixmap(pix)

    # ================================================================ 播放：成片预览（mpv EDL）/ 原片检查
    def kept(self):
        """成片片段：勾选的片段减去手动去掉的范围（剩下不到 0.3 秒的碎块不要）。"""
        out = []
        for s in self.segs:
            if not s.keep:
                continue
            pieces = [(s.start, s.end)]
            for a, b in self.removed:
                pieces = [q for x, y in pieces for q in ((x, min(y, a)), (max(x, b), y)) if q[1] - q[0] >= 0.3]
            out += [replace(s, start=x, end=y) for x, y in pieces]
        return out

    def flash(self, text, sec=3.0):
        """分割区里的临时提示。"""
        self.lbl_split_hint.setText(text)
        self._hint_id = getattr(self, "_hint_id", 0) + 1
        hid = self._hint_id
        QTimer.singleShot(int(sec * 1000), lambda: hid == self._hint_id and self._show_split_hint())

    def _show_split_hint(self):
        """常驻引导：没分割时教怎么分，分了以后教怎么选段。"""
        if self.export_worker is not None:
            text = L("正在导出，导完就能继续改；现在可以先播放看看", "Exporting. Editing is paused")
        elif self.d is None or not self.kept():
            text = ""
        elif self.mode == "check":
            text = L("在绿色成片部分也能按 C 分割", "Press C on green to split")
        elif not self.splits:
            text = L("想分成几段？播到分界处按 C", "Press C to split at a boundary")
        else:
            text = L("点段号：要/不要这段　·　右键白线删除", "Click a number to keep/skip it")
        self.lbl_split_hint.setText(text)

    # ---------- 分割段：成片时间 <-> 原片时间
    def src_to_comp(self, src):
        acc = 0.0
        for s in self.kept():
            if src < s.start:
                return acc
            if src <= s.end:
                return acc + src - s.start
            acc += s.length
        return acc

    def comp_to_src(self, c):
        acc, last = 0.0, 0.0
        for s in self.kept():
            if c < acc + s.length:
                return s.start + max(0.0, c - acc)
            acc += s.length
            last = s.end
        return last

    def parts(self):
        """成片按分割线分成的段：[(成片开始, 成片结束, 记号)]，记号=开头那条线的原片秒（第 1 段为 None）。"""
        total = sum(s.length for s in self.kept())
        edges = []
        for src in sorted(self.splits):
            c = self.src_to_comp(src)
            if 1.0 <= c <= total - 1.0 and (not edges or c - edges[-1][0] >= 1.0):
                edges.append((c, src))
        bounds = [(0.0, None)] + edges + [(total, None)]
        return [(bounds[k][0], bounds[k + 1][0], bounds[k][1]) for k in range(len(bounds) - 1)]

    def _seek(self, t, how="absolute+exact"):
        """跳到播放器时间 t。视频还在载入时播放器不接受跳转：先记下来，载入完由 _tick 补跳。"""
        if self._pos is not None:
            try:
                self.player.seek(t, how)
                self._want = None
                return
            except SystemError:   # 位置是上一次载入留下的，其实还没载入完
                pass
        self._want = t
        self._load_src = t if self.mode == "check" else self.comp_to_src(t)

    def seek_comp(self, c):
        if self.mode == "check":
            self.seek_source(self.comp_to_src(c))
        else:
            self._seek(c)

    def toggle_part(self, k, on):
        self.push_undo()
        (self.part_off.discard if on else self.part_off.add)(k)
        self.update_summary()

    def _snap(self):
        """撤销用的快照：分割线、不要的段、每个片段勾没勾。"""
        return list(self.splits), set(self.part_off), {(sg.start, sg.end): sg.keep for sg in self.segs}, dict(self.user_keep)

    def _restore(self, snap):
        self.splits, self.part_off, keeps, self.user_keep = snap
        # 按片段的起止时间对上号（改过规则后片段变了，对不上的就不动）
        want = [keeps.get((sg.start, sg.end), sg.keep) for sg in self.segs]
        if any(sg.keep != v for sg, v in zip(self.segs, want)):
            src_t = self.current_source_time()
            for sg, c, v in zip(self.segs, self.seg_cards, want):
                if sg.keep != v:
                    sg.keep = v
                    c.set_keep(v)
            self._after_keep_change(src_t)
        else:
            self.update_summary()

    def push_undo(self):
        self.dirty = True
        self.show_toast(False)   # 导出提示让位，露出成片时长
        self.split_undo.append(self._snap())
        del self.split_undo[:-50]
        self.split_redo = []     # 做了新操作，之前撤销的就不能再恢复了

    def undo_split(self):
        if self.export_worker is not None:
            return
        if not self.split_undo:
            self.flash(L("没有可以撤销的操作", "Nothing to undo"))
            return
        self.show_toast(False)
        self.dirty = True
        self.split_redo.append(self._snap())
        self._restore(self.split_undo.pop())
        self.flash(L("已撤销", "Undone"))

    def redo_split(self):
        if self.export_worker is not None:
            return
        if not self.split_redo:
            self.flash(L("没有可以恢复的操作", "Nothing to redo"))
            return
        self.show_toast(False)
        self.dirty = True
        self.split_undo.append(self._snap())
        self._restore(self.split_redo.pop())
        self.flash(L("已恢复", "Redone"))

    def clear_splits(self):
        if not self.splits and not self.part_off:
            self.flash(L("现在没有分割", "There are no splits"))
            return
        self.push_undo()
        self.splits, self.part_off = [], set()
        self.update_summary()
        self.flash(L("已清空分割（Ctrl+Z 可撤回）", "Splits cleared (Ctrl+Z to undo)"))

    def split_each(self):
        """分开导出（每段一个文件）；默认合并成一个。"""
        return self.mode_group.checkedId() == 1

    def on_part_clicked(self, i):
        """进度条上点段号：要/不要这一段。"""
        parts = self.parts()
        if 0 <= i < len(parts):
            k = parts[i][2]
            self.toggle_part(k, k in self.part_off)

    # ---------- 片段列表按段分组
    def _layout_groups(self, parts=None):
        """右边片段按进度条的分割线分组：每组前面插一个标题，收起的组把卡片藏起来。没分割时和原来一样。"""
        import bisect
        parts = self.parts() if parts is None else parts
        for h in self.group_heads:
            self.seg_layout.removeWidget(h)
            h.hide()
        n_groups = len(parts) if len(parts) >= 2 and self.segs else 0
        self.btn_fold_all.setVisible(n_groups > 0)
        if not n_groups:
            for c in self.seg_cards:
                c.setVisible(True)
                c.set_span("")
            return
        while len(self.group_heads) < n_groups:
            h = GroupHeader()
            h.clicked.connect(self.on_group_click)
            h.toggled.connect(self.on_part_clicked)
            h.folded.connect(self.on_group_fold)
            h.hovered.connect(self.on_group_hover)
            self.group_heads.append(h)
        keys = [k for _, _, k in parts]
        bounds = keys[1:]   # 分割线的原片秒，从小到大
        gi = [bisect.bisect_right(bounds, sg.start) for sg in self.segs]
        count, sel = [0] * n_groups, [0] * n_groups
        for sg, g, c in zip(self.segs, gi, self.seg_cards):
            last = bisect.bisect_left(bounds, sg.end - 0.01)   # 跨过分割线的片段，后面的组也算上它
            for g2 in range(g, max(g, last) + 1):
                count[g2] += 1
                sel[g2] += sg.keep
            j = next((j for j, b in enumerate(bounds) if sg.start < b < sg.end - 0.01), None)
            c.set_span(L(f"后半在第 {j + 2} 段", f"into part {j + 2}") if j is not None else "")
            c.setVisible(keys[g] not in self.folded)
        picked = [k for k in keys if k not in self.part_off]
        each = self.split_each() and len(picked) >= 2
        for g in reversed(range(n_groups)):
            k, on = keys[g], keys[g] not in self.part_off
            title = L(f"文件 {picked.index(k) + 1}", f"File {picked.index(k) + 1}") if each and on else L(f"第 {g + 1} 段", f"Part {g + 1}")
            info = (L(f"{count[g]} 个片段 · 已选 {sel[g]} · {fmt(parts[g][1] - parts[g][0])}", f"{many(count[g], 'clip')} · {sel[g]} on · {fmt(parts[g][1] - parts[g][0])}") if on
                    else L(f"{count[g]} 个片段 · 不导出", f"{many(count[g], 'clip')} · skipped"))
            h = self.group_heads[g]
            h.set_data(g, title, info, on, k in self.folded, g == self.hot_group)
            at = next((i for i, x in enumerate(gi) if x >= g), len(self.segs))
            self.seg_layout.insertWidget(at, h)
            h.show()
        self.btn_fold_all.setText(L("全部展开", "Expand all") if all(k in self.folded for k in keys) else L("全部收起", "Collapse all"))

    def on_group_click(self, g):
        parts = self.parts()
        if 0 <= g < len(parts):
            self.seek_comp(parts[g][0] + 0.01)

    def on_group_fold(self, g):
        parts = self.parts()
        if 0 <= g < len(parts):
            k = parts[g][2]
            (self.folded.discard if k in self.folded else self.folded.add)(k)
            self._layout_groups(parts)

    def fold_all(self):
        keys = [k for _, _, k in self.parts()]
        self.folded = set() if all(k in self.folded for k in keys) else set(keys)
        self._layout_groups()

    def on_group_hover(self, g):
        """鼠标停在组标题上：进度条对应的段号加橙圈。"""
        self.slider.hot = g
        self.slider.update()

    def on_badge_hover(self, g):
        """鼠标停在进度条段号上：右边对应的组标题加橙框。"""
        if g != self.hot_group:
            self.hot_group = g
            self._layout_groups()

    def badge_tip(self, i):
        """进度条段号的悬停提示：分开导出时每段就是一个文件，说清楚。"""
        parts = self.parts()
        if not 0 <= i < len(parts):
            return ""
        if parts[i][2] in self.part_off:
            return L(f"第 {i + 1} 段：不要，不导出\n点一下：重新要这段", f"Part {i + 1}: skipped, not exported\nClick to keep it again")
        picked = [k for _, _, k in parts if k not in self.part_off]
        if self.split_each() and len(picked) >= 2:
            return L(f"第 {i + 1} 段 → 导出成第 {picked.index(parts[i][2]) + 1} 个文件\n点一下：不要这段", f"Part {i + 1} → file {picked.index(parts[i][2]) + 1}\nClick to skip it")
        return L(f"第 {i + 1} 段（要的段合并成 1 个文件）\n点一下：不要这段", f"Part {i + 1} (kept parts are merged into 1 file)\nClick to skip it")

    def on_bar_cuts(self):
        """进度条上拖动或右键删掉了分割线：换算回原片时间，勾选状态跟着线走。"""
        self.push_undo()
        old = [k for _, _, k in self.parts()[1:]]
        new = list(self.slider.cuts)
        if len(new) == len(old):
            moved = [self.comp_to_src(c) for c in new]
            remap = dict(zip(old, moved))
            self.part_off = {remap.get(k, k) for k in self.part_off}
            self.splits = moved
        else:
            gone = next((i for i in range(len(old)) if i >= len(new) or abs(self.src_to_comp(old[i]) - new[i]) > 0.01),
                        len(old) - 1)
            self.part_off.discard(old[gone])
            self.splits = old[:gone] + old[gone + 1:]
        self.update_summary()

    def explain(self, t):
        """R.explain 加上「删掉的段」。"""
        if any(a <= t < b for a, b in self.removed) and any(s.keep and s.start <= t < s.end for s in self.segs):
            return L("✂ 删掉的段", "✂ removed part"), R.CUT
        return R.explain(self.d, self.target, self.reasons, self.segs, self.rules(), t)

    def set_mode(self, mode, at=None):
        if self.d is None:
            self.tab_prev.setChecked(self.mode == "preview")
            self.tab_check.setChecked(self.mode == "check")
            return
        src_t = at if at is not None else self.current_source_time()
        self.mode = mode
        self.tab_prev.setChecked(mode == "preview")
        self.tab_check.setChecked(mode == "check")
        paused = bool(self.player.pause)
        if mode == "preview":
            self.clear_overlay()
            self.rebuild_preview(src_t)
        else:
            self.offsets, self.total = [], float(self.d["duration"])
            self.slider.setRange(0, int(self.total * 10))
            self._overlay_key = None
            self._show_empty()
            self._pos, self._load_src, self._want = None, src_t, None
            self.player.loadfile(self.video, start=f"{(src_t or 0.0):.3f}")
        self.player.pause = paused
        self.update_summary()

    def rebuild_preview(self, src_t=None):
        kept = self.kept()
        self.offsets, acc = [], 0.0
        for s in kept:
            self.offsets.append(acc)
            acc += s.length
        self.total = acc
        self.slider.setRange(0, int(acc * 10))
        if not kept:
            self.player.command("stop")
            self.lbl_time.setText("00:00 / 00:00")
            self.lbl_where.setText("")
            if self.segs:
                self._show_empty(L("还没勾选片段", "No clips selected"), L("在右边勾选想要的片段，这里就能预览成片", "Select clips on the right to preview the result here"), lambda: self.set_all(True), L("全选", "All"))
            else:
                self._show_no_segs()
            return
        self._show_empty()
        self._want = None
        path = Path(self.video).as_posix()
        n = len(path.encode("utf-8"))
        edl = "edl://" + ";".join(f"%{n}%{path},{s.start:.3f},{s.length:.3f}" for s in kept)
        pos = self.composite_of(src_t) if src_t is not None else 0.0
        paused = bool(self.player.pause)
        self._pos, self._load_src = None, src_t
        self.player.loadfile(edl, start=f"{pos:.3f}")
        self.player.pause = paused

    def composite_of(self, src_t):
        """原片时间 -> 成片时间（落在没选的地方就跳到下一段开头）。"""
        for off, s in zip(self.offsets, self.kept()):
            if src_t < s.start:
                return off
            if src_t <= s.end:
                return off + src_t - s.start
        return 0.0

    def current_source_time(self):
        if self.video is None:
            return None
        pos = self._pos
        if pos is None or self._want is not None:
            return self._load_src   # 还在载入：就当已经到了要去的地方
        if self.mode == "check":
            return pos
        for off, s in zip(self.offsets, self.kept()):
            if pos < off + s.length:
                return s.start + pos - off
        return None

    def seek_source(self, src_t):
        if self.mode == "check":
            self._seek(src_t)
        elif self.offsets:
            self._seek(self.composite_of(src_t))

    def on_timeline(self, t):
        if self.d is None:
            return
        inside = any(s.start <= t < s.end for s in self.kept())
        if self.mode == "check" or (self.mode == "preview" and inside):
            self.seek_source(t)
        else:
            self.set_mode("check", at=t)  # 点到剪掉的地方：切到原片检查看原因

    def toggle_play(self):
        if self.d is not None and (self.offsets or self.mode == "check"):
            self.player.pause = not self.player.pause

    def step(self, sec):
        if self._want is not None:
            pos = self._want
        elif self._pos is None and self._load_src is not None:   # 还在载入：从要去的位置算起（问播放器会拿到旧位置）
            pos = self._load_src if self.mode == "check" else self.composite_of(self._load_src)
        else:
            pos = self.player.time_pos
        if pos is not None and self.total > 0:
            self._seek(max(0.0, min(self.total - 0.05, pos + sec)))

    def toggle_mute(self):
        if self.sl_vol.value() == 0:   # 音量拉到 0 时点喇叭 = 把声音打开
            self.player.mute = False
            self.sl_vol.setValue(50)
            return
        self.player.mute = not self.player.mute
        self._show_vol_icon()

    def _show_vol_icon(self):
        silent = self.sl_vol.value() == 0 or bool(self.player.mute)
        self.btn_mute.setText(ICON_MUTE if silent else ICON_VOL)
        self.btn_mute.setToolTip(L("打开声音（M）", "Unmute (M)") if silent else L("静音（M）", "Mute (M)"))

    def on_volume(self, v):
        self.player.volume = v
        if self.player.mute and v > 0:
            self.player.mute = False
        self._show_vol_icon()
        self.settings["volume"] = v
        save_settings(self.settings)

    def on_slider_move(self, v):
        self._seek(v / 10, "absolute+keyframes")

    def on_slider_release(self):
        self.dragging = False
        self._seek(self.slider.value() / 10)

    def reason_short(self, t):
        if self.d is None or self.reasons is None:
            return ""
        return self.explain(t)[0]

    # ---------- 原片检查：在 mpv 画面上画原因框和人脸框（ASS）
    def clear_overlay(self):
        try:
            self.player.command("osd-overlay", 1, "none", "")
        except Exception:
            pass
        self._overlay_key = None

    def draw_overlay(self, t):
        d = self.d
        n = min(len(self.target) - 1, max(0, int(t * float(d["fps"]))))
        title, kind = self.explain(t)
        try:
            dims = self.player.osd_dimensions
        except Exception:
            dims = None
        if not dims or not dims.get("w"):
            return
        key = (n, title, dims.get("w"), dims.get("h"))
        if self._overlay_key == key:
            return
        self._overlay_key = key
        W, H = int(dims["w"]), int(dims["h"])
        ml, mr, mt, mb = (float(dims.get(k, 0)) for k in ("ml", "mr", "mt", "mb"))
        sx, sy = (W - ml - mr) / self.info.width, (H - mt - mb) / self.info.height
        col = {R.KEEP: "&H97DC3D&", R.UNSEL: "&HB5A69A&"}.get(kind, "&H3AA3F2&")  # ASS 颜色是 BGR
        fs = max(14, int(H / 30))
        ev = []
        i = int(self.target[n])
        if i >= 0:
            x1, y1, x2, y2 = d["box"][i]
            x1, x2 = ml + x1 * sx, ml + x2 * sx
            y1, y2 = mt + y1 * sy, mt + y2 * sy
            ev.append(f"{{\\an7\\pos(0,0)\\shad0\\bord3\\1a&HFF&\\3c{col}\\p1}}"
                      f"m {x1:.0f} {y1:.0f} l {x2:.0f} {y1:.0f} l {x2:.0f} {y2:.0f} l {x1:.0f} {y2:.0f} l {x1:.0f} {y1:.0f}{{\\p0}}")
            tag = L(f"左右 {abs(float(d['yaw'][i])):.0f}° · {'低头' if d['pitch'][i] > 0 else '抬头'} {abs(float(d['pitch'][i])):.0f}°", f"side {abs(float(d['yaw'][i])):.0f}° · {'down' if d['pitch'][i] > 0 else 'up'} {abs(float(d['pitch'][i])):.0f}°")
            ev.append(f"{{\\an7\\pos({x1:.0f},{y2 + 6:.0f})\\fs{int(fs * 0.75)}\\bord2\\shad0\\3c&H000000&\\1c{col}\\b1}}{tag}")
        bw = int(fs * 0.62 * sum(2 if ord(c) > 255 else 1 for c in title) + 28)
        bh = fs * 1.9
        ev.append(f"{{\\an7\\pos(0,0)\\bord0\\shad0\\1c&H100C0A&\\1a&H38&\\p1}}m 16 16 l {16 + bw} 16 l {16 + bw} {16 + bh:.0f} l 16 {16 + bh:.0f}{{\\p0}}")
        ev.append(f"{{\\an7\\pos(30,{16 + fs * 0.4:.0f})\\fs{fs}\\bord0\\shad0\\b1\\1c{col}}}{title}")
        try:
            self.player.command("osd-overlay", 1, "ass-events", "\n".join(ev), W, H, 0, "no", "no")
        except Exception:
            pass

    def _tick(self):
        if self.d is None or self.pages.currentIndex() != 1:
            return
        self.btn_play.setText(ICON_PLAY if self._paused else ICON_PAUSE)
        pos = self._pos
        if pos is None:
            return
        if self._want is not None:   # 载入完了：补上载入中拖到的位置
            self._seek(self._want)
            return
        if not self.dragging:
            self.slider.blockSignals(True)
            self.slider.setValue(int(pos * 10))
            self.slider.blockSignals(False)
        if self.mode == "preview" and self.part_off and not self._paused and not self.dragging:
            # 播放时跳过不要的段：看到的就是导出的
            parts = self.parts()
            for a, b, k in parts:
                if k in self.part_off and a <= pos < b - 0.05:
                    nxt = next((a2 for a2, _, k2 in parts if k2 not in self.part_off and a2 >= b), None)
                    if nxt is None:
                        self.player.pause = True
                    else:
                        self._seek(nxt)
                    return
        if self.mode == "preview" and self.part_off:
            # 成片时间只算要导出的段
            picked = [(a, b) for a, b, k in self.parts() if k not in self.part_off]
            done = sum(max(0.0, min(b, pos) - a) for a, b in picked)
            self.lbl_time.setText(f"{fmt(done)} / {fmt(sum(b - a for a, b in picked))}")
        else:
            self.lbl_time.setText(f"{fmt(pos)} / {fmt(self.total)}")
        st = self.current_source_time()
        new_pos = st if st is not None else -1
        if abs(new_pos - self.timeline.pos) > 0.05:
            self.timeline.pos = new_pos
            self.timeline.update()
        for s, c in zip(self.segs, self.seg_cards):
            c.set_current(st is not None and s.start <= st < s.end)
        if st is None:
            return
        if self.mode == "check":
            text = L(f"原片 {fmt(st)} · {self.reason_short(st)}", f"Original {fmt(st)} · {self.reason_short(st)}")
            self.draw_overlay(st)
        else:
            text = L(f"成片 {fmt(pos)} ← 原片 {fmt(st)}", f"Result {fmt(pos)} ← original {fmt(st)}")
        self.lbl_where.setText(text)

    # ================================================================ 快捷键
    def eventFilter(self, obj, e):
        if e.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease) and isinstance(obj, QWidget):
            # 数字框改完，点别处或点它的上下箭头后就交还键盘，不然空格、← → 一直不管用
            fw = QApplication.focusWidget()
            if isinstance(fw, QAbstractSpinBox):
                pos = fw.mapFromGlobal(e.globalPosition().toPoint())
                inside = fw.rect().contains(pos)
                if not inside or (e.type() == QEvent.MouseButtonRelease and not fw.lineEdit().geometry().contains(pos)):
                    fw.clearFocus()
        if e.type() == QEvent.KeyPress and self.isActiveWindow() and self.pages.currentIndex() == 1:
            k = e.key()
            fw = QApplication.focusWidget()
            typing = isinstance(fw, QLineEdit) and not fw.isReadOnly()
            # 分割和撤销最常用：光标停在数字框里也要能用（数字框本来不收字母）
            if not typing and k == Qt.Key_C and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
                self.add_cut()
                return True
            ctrl, shift = e.modifiers() & Qt.ControlModifier, e.modifiers() & Qt.ShiftModifier
            if not typing and ctrl and (k == Qt.Key_Y or (k == Qt.Key_Z and shift)):
                self.redo_split()
                return True
            if not typing and ctrl and k == Qt.Key_Z:
                self.undo_split()
                return True
            if isinstance(fw, QAbstractSpinBox):
                if k in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):   # 输完按回车：数字生效，键盘交还
                    fw.clearFocus()
                    return True
                if k not in (Qt.Key_Space, Qt.Key_Tab, Qt.Key_Backtab, Qt.Key_M):   # 数字、← → 留给数字框
                    return False
            elif isinstance(fw, QLineEdit):
                return False
            if k == Qt.Key_Space:
                self.toggle_play()
                return True
            if k in (Qt.Key_Left, Qt.Key_Right):   # ← → 5 秒；Shift+← → 一帧（放分割线用）
                frame = 1 / max(1.0, self.info.fps if self.info else 30.0)
                self.step((frame if shift else 5) * (-1 if k == Qt.Key_Left else 1))
                return True
            if k in (Qt.Key_Tab, Qt.Key_Backtab):
                self.set_mode("check" if self.mode == "preview" else "preview")
                return True
            if k == Qt.Key_M:
                self.toggle_mute()
                return True
        return False

    # ================================================================ 导出
    def choose_out(self):
        if not self.video:
            return
        cur = self.ed_out.text() or self.default_out()
        out, _ = QFileDialog.getSaveFileName(self, L("成片保存到", "Save the result as"), cur, "MP4 (*.mp4)")
        if out:
            self.ed_out.setText(out)
            self.out_custom = True

    def _show_out(self, text):
        if text:
            self.lbl_out_name.setText(Path(text).name)
            self.lbl_out_dir.setToolTip(text)
            QTimer.singleShot(0, self._fit_window)
        else:
            self.lbl_out_name.setText(L("导入视频后自动生成", "Set after import"))
            self.lbl_out_dir.setText("")
            self.lbl_out_dir.setToolTip("")

    def open_out_dir(self):
        d = Path(self.ed_out.text()).parent if self.ed_out.text() else None
        if d and d.exists():
            os.startfile(str(d))
        elif d:
            QMessageBox.information(self, L("还没有这个文件夹", "Folder not created yet"), L(f"{d}\n\n导出时会自动创建。", f"{d}\n\nIt will be created when you export."))

    def add_cut(self):
        """在播放位置分割（成片预览、原片检查都能用）。"""
        if self.d is None or self.export_worker is not None:
            return
        kept = self.kept()
        pos = self.player.time_pos
        if not kept or pos is None:
            return
        if self.mode == "check":
            if not any(sg.start <= pos < sg.end for sg in kept):
                self.flash(L("这里不在成片里，播到成片部分再分割", "Not in the result. Split on green"))
                return
            src, c = pos, self.src_to_comp(pos)
        else:
            c = pos
            src = self.comp_to_src(c)
        total = sum(sg.length for sg in kept)
        if c < 1.0 or c > total - 1.0:
            self.flash(L("开头和结尾本来就是分界，不用分割", "Already a boundary here"))
            return
        if any(abs(c - a) < 1.0 for a, _, _ in self.parts()[1:]):
            self.flash(L("这里已经分割过了", "There is already a split here"))
            return
        self.push_undo()
        self.splits.append(float(src))
        self.update_summary()

    def show_toast(self, v):
        self.lbl_toast.setVisible(v)
        self.box_sum.setVisible(not v and self.export_worker is None)

    def toggle_thumb_hidden(self):
        self.settings["hide_thumb"] = not self.settings.get("hide_thumb", False)
        save_settings(self.settings)
        self._apply_thumb_hidden()
        self.thumb_cap.setText(L("点右上角可显示画面", "Use the top-right button to show the picture") if self.settings["hide_thumb"] else L("点右上角可隐藏画面", "Use the top-right button to hide the picture"))

    def _apply_thumb_hidden(self):
        h = bool(self.settings.get("hide_thumb", False))
        self.thumb_blur.setEnabled(h)
        self.thumb_hidden.setVisible(h)
        self.eye_icon.setPixmap(eye_pixmap(not h, 16))
        self.eye_text.setText(L("显示画面", "Show") if h else L("隐藏画面", "Hide"))
        self.eye.adjustSize()
        self.eye.setFixedHeight(30)
        self.eye.move(400 - self.eye.width() - 8, 8)
        self.eye.raise_()

    def default_out(self):
        """默认存到 视频/正脸剪辑2，文件名 月日-当天第几次.mp4（分段导出时同名文件夹也算占用）。"""
        d, day = Path(OUT_ROOT), time.strftime("%m%d")
        n = 1
        while (d / f"{day}-{n}.mp4").exists() or (d / f"{day}-{n}").exists():
            n += 1
        return str(d / f"{day}-{n}.mp4")

    def do_export(self):
        kept = self.kept()
        if not kept or self.export_worker is not None:
            return
        out = self.ed_out.text()
        if not out:
            self.choose_out()
            out = self.ed_out.text()
            if not out:
                return
        if os.path.abspath(out) == os.path.abspath(self.video):
            QMessageBox.warning(self, L("不能覆盖原片", "Can't overwrite the original"), L("请换一个文件名", "Choose another file name"))
            return
        parts = self.parts()
        cuts = [a for a, _, _ in parts[1:]]
        pick = [i for i, (_, _, k) in enumerate(parts) if k not in self.part_off]
        if not pick:
            return
        merge = not self.split_each()
        n = 1 if merge else len(pick)
        names = part_paths(out, n)
        exist = [Path(f).name for f in names if os.path.exists(f)]
        if exist:
            if QMessageBox.question(self, L("文件已存在", "File exists"), L(f"{'、'.join(exist[:3])}{' 等' if len(exist) > 3 else ''} 已经存在，覆盖吗？", f"{', '.join(exist[:3])}{' and more' if len(exist) > 3 else ''} already exist. Overwrite?"),
                                    QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
                return
        try:
            Path(names[0]).parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            QMessageBox.warning(self, L("存不了", "Can't save"), L(f"这个保存位置用不了：\n{Path(names[0]).parent}\n\n检查硬盘是否接好，或点「更改…」换个位置。", f"This location can't be used:\n{Path(names[0]).parent}\n\nCheck that the drive is connected, or click “Change…”."))
            return
        self.player.pause = True
        for b in (self.btn_open, self.btn_analyze, self.btn_clear, self.btn_lang):
            b.setEnabled(False)
        self.export_dirty, self.dirty = self.dirty, False   # 导出中又改的，会重新记成没导出
        self.export_parts = n
        self.export_out = out
        self.export_worker = ExportWorker(self.video, [(s.start, s.end) for s in kept], out, self.info, cuts, pick, merge)
        for w in (self.box_save, self.box_split, self.box_sum, self.btn_export, self.lbl_toast):
            w.setVisible(False)
        self.box_exp.setVisible(True)
        self.btn_cancel_export.setVisible(True)
        self._lock_edit(True)
        self._show_split_hint()
        self.exp_t0, self.exp_p = time.perf_counter(), 0.0
        self.on_export_progress(0.0, L("准备中…", "Preparing…"))
        self.exp_timer.start(1000)
        self.export_worker.progress.connect(self.on_export_progress)
        self.export_worker.done.connect(self.on_exported)
        self.export_worker.failed.connect(self.on_export_failed)
        self._start_thread(self.export_worker)

    def on_export_progress(self, p, text):
        if not self.export_worker or self.export_worker.cancel:
            return
        self.exp_p = p
        self.progress.setValue(int(p * 1000))
        name = text.rsplit(" ", 1)[0] if text.endswith("%") else text
        self.lbl_exp_stage.setText(f"<b>{name}</b>　{p:.0%}")
        stages = [L("准备", "Prepare"), L("生成画面", "Video"), L("处理声音", "Audio"), L(f"合成 {self.export_parts} 个文件", f"Finish {self.export_parts} files") if self.export_parts > 1 else L("合成成片", "Finish")]
        steps = ((3, ("合成", "Finishing")), (2, ("声音", "audio")), (1, ("画面", "video")), (4, ("完成", "Done")))
        cur = next((i for i, words in steps if any(x in text for x in words)), 0)
        self.lbl_exp_steps.setText("　　".join(
            f"<span style='color:#3DDC97'>✓ {t}</span>" if i < cur else
            f"<b style='color:#FFFFFF'>● {t}</b>" if i == cur else f"○ {t}" for i, t in enumerate(stages)))
        self._exp_tick()

    def _exp_tick(self):
        if not self.export_worker:
            return
        el = time.perf_counter() - self.exp_t0
        rem = el * (1 - self.exp_p) / self.exp_p if self.exp_p > 0.05 else None
        self.lbl_exp_time.setText(L(f"已用 {human(el)}　·　约剩 <b>{human(rem)}</b>", f"{human(el)} elapsed · about <b>{human(rem)}</b> left"))

    def _lock_edit(self, v):
        """导出中：左右两栏变灰、不能改，预览照样能播放。"""
        for w in (self.left_scroll, self.right_panel):
            w.setEnabled(not v)
            fx = QGraphicsOpacityEffect(w) if v else None
            if fx:
                fx.setOpacity(0.5)
            w.setGraphicsEffect(fx)
        self.slider.locked = v

    def cancel_export(self):
        if self.export_worker:
            self.export_worker.cancel = True
            self.lbl_exp_stage.setText(L("<b>正在取消…</b>　已做好的部分会保留", "<b>Cancelling…</b> Finished parts are kept"))

    def _export_ui_back(self):
        self.export_worker = None
        self._lock_edit(False)
        self.exp_timer.stop()
        self.box_exp.setVisible(False)
        self.btn_cancel_export.setVisible(False)
        for w in (self.box_save, self.box_split, self.box_sum, self.btn_export):
            w.setVisible(True)
        for b in (self.btn_open, self.btn_analyze, self.btn_clear, self.btn_lang):
            b.setEnabled(True)
        self.update_summary()

    def on_exported(self, enc, secs, outs):
        """导出完成：不弹窗，底栏显示一条提示，可以继续操作。"""
        self._export_ui_back()
        name = Path(outs[0]).name if len(outs) == 1 else L(f"{len(outs)} 个文件", many(len(outs), 'file'))
        short = name if len(name) <= 18 else name[:8] + "…" + name[-8:]
        self.lbl_toast.setToolTip(str(outs[0]) if len(outs) == 1 else str(Path(outs[0]).parent))
        self.lbl_toast.setText(f"<b>✓ {L('已导出', 'Exported')} {short}</b><br>{L('用时 ', '')}{fmt(secs)}　"
                               f"<a href='dir' style='color:#EEF1F5'>{L('打开文件夹', 'Open folder')}</a>　<a href='play' style='color:#EEF1F5'>{L('播放', 'Play')}</a>")
        self.show_toast(True)
        self.last_export = outs[0]
        try:  # 不留痕：导出成功后删掉这个视频的分析缓存
            cache_path(self.video).unlink(missing_ok=True)
        except OSError:
            pass
        if not self.out_custom:
            self.ed_out.setText(self.default_out())  # 下次导出换新名字，不会覆盖这次的

    def on_toast_link(self, what):
        f = os.path.normpath(getattr(self, "last_export", ""))
        if not os.path.exists(f):
            return
        if what == "dir":
            subprocess.Popen(["explorer", "/select,", f])
        else:
            os.startfile(f)

    def on_export_failed(self, msg, detail=""):
        self._export_ui_back()
        self.dirty = self.dirty or self.export_dirty
        if msg != "已取消":
            self._fail(L("导出失败", "Export failed"), msg + L("\n\n已做好的部分都保留着，再点一次“导出成片”会接着做。",
                                                          "\n\nFinished parts are kept. Click “Export” again to continue."), detail)

    def _fail(self, title, text, detail):
        box = QMessageBox(QMessageBox.Warning, title, text, QMessageBox.Ok, self)
        if detail:
            box.setDetailedText(detail)   # 英文技术信息默认收着，点“详细信息”才看得到
        box.exec()

    # ================================================================ 关闭
    def closeEvent(self, e):
        if self.export_worker is not None:
            if QMessageBox.question(self, L("正在导出", "Exporting"), L("正在导出成片，确定要退出吗？", "An export is running. Quit anyway?"),
                                    QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
                e.ignore()
                return
        elif self.dirty or any(x[-1] for x in self.person_edits.values()):
            if QMessageBox.question(self, L("还没导出", "Not exported yet"), L("勾选和分割还没导出，关掉就没了。确定要退出吗？", "Your selections and splits aren't exported and will be lost. Quit anyway?"),
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                e.ignore()
                return
        for w in (self.analyze_worker, self.export_worker, *self.thumb_workers.values()):
            if w is not None:
                w.cancel = True
        for th, _ in self._threads:
            th.quit()
            th.wait(3000)
        if self.analyzer:
            self.analyzer.close()
        if self.player._p is not None:
            self.player.terminate()
        super().closeEvent(e)


def apply_lang(code):
    """定下界面语言；中文时对话框按钮也显示中文（是/否/取消）。"""
    set_lang(code)
    app = QApplication.instance()
    tr = getattr(app, "zh_buttons", None)
    if tr is None:
        tr = app.zh_buttons = QTranslator(app)
        tr.load("qtbase_zh_CN", QLibraryInfo.path(QLibraryInfo.TranslationsPath))
    app.removeTranslator(tr)
    if L(True, False):
        app.installTranslator(tr)


def set_taskbar_icon(hwnd, ico):
    """商店版 Python 启动的程序，任务栏会显示成 Python 图标；给窗口单独登记名字和图标就正常了。"""
    import ctypes
    from uuid import UUID

    class Key(ctypes.Structure):
        _fields_ = [("fmtid", ctypes.c_byte * 16), ("pid", ctypes.c_ulong)]

    class Value(ctypes.Structure):
        _fields_ = [("vt", ctypes.c_ushort), ("pad", ctypes.c_ushort * 3), ("text", ctypes.c_wchar_p), ("pad2", ctypes.c_void_p)]

    guid = lambda t: (ctypes.c_byte * 16).from_buffer_copy(UUID(t).bytes_le)
    store = ctypes.c_void_p()
    get = ctypes.windll.shell32.SHGetPropertyStoreForWindow
    get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    if get(hwnd, guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"), ctypes.byref(store)) != 0:
        return
    vt = ctypes.cast(ctypes.cast(store, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    put = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(vt[6])
    run = f'"{Path(sys.executable).with_name("pythonw.exe")}" "{ROOT / "app" / "launch.pyw"}"'
    for pid, text in ((2, run), (4, L("正脸剪辑", "Frontal Face Cut")), (3, f"{ico},0"), (5, "ZhengLian.App.2")):   # 固定到任务栏后的启动命令、名字、图标、标识
        k = Key(guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"), pid)
        put(store, ctypes.byref(k), ctypes.byref(Value(31, (0, 0, 0), text, None)))
    ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vt[2])(store)   # 用完释放


class JumpStyle(QProxyStyle):
    """滑块点哪跳哪（默认是一格一格挪）。"""

    def styleHint(self, hint, opt=None, widget=None, ret=None):
        if hint == QStyle.SH_Slider_AbsoluteSetButtons:
            return int(Qt.LeftButton.value)
        return super().styleHint(hint, opt, widget, ret)


def main():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ZhengLian.App.2")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setStyle(JumpStyle(app.style()))
    ico = ROOT / "assets" / "zhenglian.ico"
    if ico.exists():
        app.setWindowIcon(QIcon(str(ico)))  # 任务栏、窗口、对话框统一用这个图标
    app.setStyleSheet(STYLE)
    w = Main()
    if sys.platform == "win32" and ico.exists():
        try:
            set_taskbar_icon(int(w.winId()), ico)
        except Exception:
            pass   # 只影响图标，不耽误用
    w.showMaximized()
    QTimer.singleShot(50, w.player.get)  # 窗口先出来，再在后台加载播放器
    if len(sys.argv) <= 1:
        QTimer.singleShot(1000, w.prewarm)  # 用户挑视频的时候，后台先把识别模型加载好，点“开始分析”马上开始
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        QTimer.singleShot(300, lambda: w.load(sys.argv[1]))
    sys.exit(app.exec())
