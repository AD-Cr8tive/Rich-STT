"""Rich-STT: offline Persian speech-to-text (faster-whisper + PySide6)."""
import json
import math
import os
import sys
import threading
import time
import traceback
from collections import deque
from datetime import datetime

FROZEN = getattr(sys, "frozen", False)
BASE_DIR = os.path.dirname(sys.executable) if FROZEN else os.path.dirname(os.path.abspath(__file__))
RES_DIR = getattr(sys, "_MEIPASS", BASE_DIR)  # bundled read-only files (assets)
ASSETS = os.path.join(RES_DIR, "assets")
LOCAL_DATA = os.path.join(os.environ.get("LOCALAPPDATA", BASE_DIR), "Rich-STT")
# Installed/portable build: keep the model in a shared per-user folder so that
# new versions of the app never download it again. From source: next to app.py.
DEFAULT_MODEL_DIR = os.path.join(LOCAL_DATA, "model") if FROZEN else os.path.join(BASE_DIR, "model")
MODEL_REPO = "Nimruz/Nava-ct2"
MODEL_SIZE = 1.62e9  # approximate download size in bytes (for the progress bar)
SETTINGS_PATH = os.path.join(BASE_DIR, "settings.json")
HISTORY_PATH = os.path.join(BASE_DIR, "history.json")
GITHUB_URL = "https://github.com/AD-Cr8tive/Rich-STT"  # <- change to your repo
VERSION = "1.0.0"


def _log_crash(exc_type, exc, tb):
    try:
        with open(os.path.join(BASE_DIR, "error.log"), "a", encoding="utf-8") as f:
            f.write("".join(traceback.format_exception(exc_type, exc, tb)) + "\n")
    except Exception:
        pass


sys.excepthook = _log_crash

# a windowed (no console) exe has no stdout/stderr; libraries that print would crash
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

# --- NVIDIA DLLs (must be registered before importing faster_whisper) ---
HAVE_CUDA_LIBS = False
for _nv in (os.path.join(sys.prefix, "Lib", "site-packages", "nvidia"),
            os.path.join(BASE_DIR, "nvidia")):
    for _sub in ("cublas", "cudnn"):
        _p = os.path.join(_nv, _sub, "bin")
        if os.path.isdir(_p):
            os.add_dll_directory(_p)
            os.environ["PATH"] = _p + os.pathsep + os.environ["PATH"]
            if _sub == "cublas":
                HAVE_CUDA_LIBS = True

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from PySide6.QtCore import (
    Property, QPointF, QPropertyAnimation, QRectF, Qt, QThread, QTimer, QUrl, Signal,
)
from PySide6.QtGui import (
    QColor, QDesktopServices, QFont, QFontDatabase, QGuiApplication,
    QIcon, QKeySequence, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap,
    QRadialGradient, QShortcut, QTextCursor,
)
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QButtonGroup, QProgressBar, QFileDialog, QFrame, QGraphicsOpacityEffect,
    QGridLayout, QHBoxLayout, QLabel, QListWidget, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QStackedWidget, QTextEdit, QVBoxLayout, QWidget,
)

SAMPLE_RATE = 16000
AUDIO_EXT = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mp4", ".mkv", ".webm", ".aac", ".wma")
IDLE, REC, BUSY = 0, 1, 2

# ---- palette: deep petrol blue + vivid green/teal ----
GREEN = "#18D985"
TEAL = "#19D3C5"
TEXT = "#E8F5F2"
MUTED = "#7FA6A9"
CORAL = "#FF6B5E"
CYAN = "#22B8F0"

# ---------------- settings / history ----------------
DEFAULTS = {"model_dir": "", "mode": "accurate", "auto_copy": False, "vad": True, "history": True, "lines": False}
BEAMS = {"fast": 1, "balanced": 3, "accurate": 5}


def load_settings():
    cfg = dict(DEFAULTS)
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            cfg.update(json.load(f))
    except Exception:
        pass
    return cfg


def save_settings(cfg):
    try:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def load_history():
    try:
        with open(HISTORY_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_history(items):
    try:
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(items[-100:], f, ensure_ascii=False, indent=1)
    except Exception:
        pass


# ---------------- model ----------------
_model = None
_device = ""
_lock = threading.Lock()


def load_model():
    """Load once. Uses the GPU when possible, otherwise falls back to CPU."""
    global _model, _device
    with _lock:
        if _model is None:
            path = find_model()
            if path is None:
                raise RuntimeError("Model not found")
            use_gpu = False
            if HAVE_CUDA_LIBS:
                try:
                    import ctranslate2
                    use_gpu = ctranslate2.get_cuda_device_count() > 0
                except Exception:
                    use_gpu = False
            if use_gpu:
                try:
                    _model = WhisperModel(path, device="cuda", compute_type="float16")
                    _device = "GPU"
                except Exception:
                    _model = None
            if _model is None:
                _model = WhisperModel(path, device="cpu", compute_type="int8")
                _device = "CPU"
    return _model


def find_model():
    """Return the first folder that contains a downloaded model, or None."""
    dirs = [load_settings().get("model_dir") or "", os.path.join(BASE_DIR, "model"), DEFAULT_MODEL_DIR]
    for d in dirs:
        if d and os.path.isfile(os.path.join(d, "model.bin")):
            return d
    return None


def model_ready():
    return find_model() is not None


class Downloader(QThread):
    done = Signal()
    failed = Signal(str)

    def run(self):
        try:
            from huggingface_hub import snapshot_download
            os.makedirs(DEFAULT_MODEL_DIR, exist_ok=True)
            snapshot_download(MODEL_REPO, local_dir=DEFAULT_MODEL_DIR)
            self.done.emit()
        except Exception as e:
            self.failed.emit(str(e))


class Loader(QThread):
    ready = Signal(str)
    failed = Signal(str)

    def run(self):
        try:
            load_model()
            self.ready.emit(_device)
        except Exception as e:
            self.failed.emit(str(e))


class Worker(QThread):
    status = Signal(str)
    chunk = Signal(str)
    progress = Signal(int)
    device = Signal(str)
    stats = Signal(float, float)
    done = Signal()
    failed = Signal(str)

    def __init__(self, source, beam, vad):
        super().__init__()
        self.source, self.beam, self.vad = source, beam, vad

    def run(self):
        try:
            self.status.emit("در حال بارگذاری مدل...")
            model = load_model()
            self.device.emit(_device)
            self.status.emit("در حال تبدیل گفتار به متن...")
            t0 = time.time()
            segments, info = model.transcribe(
                self.source, language="fa", beam_size=self.beam,
                without_timestamps=True, condition_on_previous_text=False,
                vad_filter=self.vad)
            total = info.duration or 1
            for seg in segments:
                text = seg.text.strip()
                if text:
                    self.chunk.emit(text)
                self.progress.emit(min(100, int(seg.end / total * 100)))
            self.stats.emit(float(total), time.time() - t0)
            self.done.emit()
        except Exception as e:
            self.failed.emit(str(e))


# ---------------- vector icons ----------------
def draw_icon(p, name, rect, color, w=1.8):
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    col = QColor(color)
    p.setPen(QPen(col, w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    s = min(rect.width(), rect.height())
    u = s / 24.0
    x = rect.x() + (rect.width() - s) / 2
    y = rect.y() + (rect.height() - s) / 2

    def P(a, b):
        return QPointF(x + a * u, y + b * u)

    def R(a, b, c, d):
        return QRectF(x + a * u, y + b * u, c * u, d * u)

    def poly(pts, close=False, fill=False):
        path = QPainterPath()
        path.moveTo(P(*pts[0]))
        for q in pts[1:]:
            path.lineTo(P(*q))
        if close:
            path.closeSubpath()
        if fill:
            p.setBrush(col)
        p.drawPath(path)
        p.setBrush(Qt.NoBrush)

    if name == "mic":
        p.drawRoundedRect(R(9, 3, 6, 11), 3 * u, 3 * u)
        p.drawArc(R(5.5, 6.5, 13, 11.5), 180 * 16, 180 * 16)
        p.drawLine(P(12, 18), P(12, 21))
        p.drawLine(P(9, 21), P(15, 21))
    elif name == "home":
        poly([(3, 11.5), (12, 4), (21, 11.5)])
        poly([(5.5, 10), (5.5, 20), (18.5, 20), (18.5, 10)])
        poly([(10, 20), (10, 14.5), (14, 14.5), (14, 20)])
    elif name in ("file", "doc"):
        poly([(6, 3), (14, 3), (19, 8), (19, 21), (6, 21)], close=True)
        poly([(14, 3), (14, 8), (19, 8)])
        if name == "file":
            for xx, hh in ((9.3, 3), (12, 6), (14.7, 4)):
                p.drawLine(P(xx, 16.5 - hh / 2), P(xx, 16.5 + hh / 2))
        else:
            p.drawLine(P(9, 12.5), P(16, 12.5))
            p.drawLine(P(9, 16), P(16, 16))
    elif name == "clock":
        p.drawEllipse(R(3, 3, 18, 18))
        poly([(12, 7), (12, 12), (15.5, 14)])
    elif name == "info":
        p.drawEllipse(R(3, 3, 18, 18))
        p.drawLine(P(12, 11), P(12, 16.5))
        p.drawPoint(P(12, 7.8))
    elif name == "check":
        p.drawEllipse(R(3, 3, 18, 18))
        poly([(8, 12.5), (11, 15.5), (16.5, 9)])
    elif name == "copy":
        p.drawRoundedRect(R(9, 9, 11, 11), 2.5 * u, 2.5 * u)
        poly([(15, 9), (15, 6.5), (12.5, 4), (6.5, 4), (4, 6.5), (4, 12.5), (6.5, 15), (9, 15)])
    elif name == "save":
        p.drawLine(P(12, 4), P(12, 15))
        poly([(7.5, 10.5), (12, 15), (16.5, 10.5)])
        poly([(5, 16), (5, 20), (19, 20), (19, 16)])
    elif name == "trash":
        p.drawLine(P(5, 7), P(19, 7))
        p.drawRoundedRect(R(7, 7, 10, 13), 2 * u, 2 * u)
        poly([(10, 7), (10, 4.5), (14, 4.5), (14, 7)])
    elif name == "bolt":
        poly([(13, 3), (6, 13.5), (11.5, 13.5), (10.5, 21), (18, 10), (12.5, 10)], close=True)
    elif name == "chip":
        p.drawRoundedRect(R(7, 7, 10, 10), 2 * u, 2 * u)
        for t in (10, 14):
            p.drawLine(P(t, 4), P(t, 7))
            p.drawLine(P(t, 17), P(t, 20))
            p.drawLine(P(4, t), P(7, t))
            p.drawLine(P(17, t), P(20, t))
    elif name == "play":
        poly([(8, 5), (19, 12), (8, 19)], close=True, fill=True)
    elif name == "stop":
        p.setBrush(col)
        p.drawRoundedRect(R(6.5, 6.5, 11, 11), 2 * u, 2 * u)
    elif name == "text":
        for yy, ww in ((6, 14), (10.5, 10), (15, 14), (19.5, 7)):
            p.drawLine(P(5, yy), P(5 + ww, yy))
    elif name == "star":
        pts = []
        for i in range(10):
            r = 9 if i % 2 == 0 else 4
            a = -math.pi / 2 + i * math.pi / 5
            pts.append((12 + r * math.cos(a), 12.5 + r * math.sin(a)))
        poly(pts, close=True)
    elif name == "upload":
        p.drawLine(P(12, 16), P(12, 4.5))
        poly([(7.5, 9), (12, 4.5), (16.5, 9)])
        poly([(5, 15), (5, 20), (19, 20), (19, 15)])
    elif name == "plus":
        p.drawLine(P(12, 5), P(12, 19))
        p.drawLine(P(5, 12), P(19, 12))
    p.restore()


def make_icon(name, color, size=22, color_on=None):
    ic = QIcon()
    for c, state in ((color, QIcon.Off), (color_on or color, QIcon.On)):
        pm = QPixmap(size * 2, size * 2)
        pm.fill(Qt.transparent)
        pm.setDevicePixelRatio(2)
        pt = QPainter(pm)
        draw_icon(pt, name, QRectF(0, 0, size, size), c)
        pt.end()
        ic.addPixmap(pm, QIcon.Normal, state)
        ic.addPixmap(pm, QIcon.Disabled, state)
    return ic


class IconLabel(QWidget):
    def __init__(self, name, color=TEAL, size=22):
        super().__init__()
        self.name, self.color = name, color
        self.setFixedSize(size, size)

    def set_icon(self, name, color=None):
        self.name = name
        self.color = color or self.color
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        draw_icon(p, self.name, QRectF(self.rect()), self.color)


# ---------------- custom widgets ----------------
class Bg(QWidget):
    """Window background: deep petrol gradient with two soft colour glows."""

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        g = QLinearGradient(0, 0, w, h)
        g.setColorAt(0, QColor("#06222C"))
        g.setColorAt(0.55, QColor("#071A24"))
        g.setColorAt(1, QColor("#04111A"))
        p.fillRect(self.rect(), g)
        for fx, fy, r, col in ((0.30, 0.05, 0.55, (24, 217, 170, 40)),
                               (0.85, 0.95, 0.60, (20, 130, 190, 46))):
            rg = QRadialGradient(w * fx, h * fy, max(w, h) * r)
            rg.setColorAt(0, QColor(*col))
            rg.setColorAt(1, QColor(0, 0, 0, 0))
            p.fillRect(self.rect(), rg)


class HeroCard(QFrame):
    """Card with soft flowing wave lines drawn behind its content."""

    def __init__(self):
        super().__init__()
        self.setObjectName("hero")
        self.phase = 0.0
        self.t = QTimer(self)
        self.t.timeout.connect(self._step)
        self.t.start(40)

    def _step(self):
        self.phase += 0.04
        if self.isVisible():
            self.update()

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 20, 20)
        p.setClipPath(clip)
        w, h = self.width(), self.height()
        for k, (amp, alpha, spd) in enumerate(((26, 52, 1.0), (18, 34, -1.4), (34, 22, 0.7))):
            path = QPainterPath()
            for x in range(0, w + 8, 8):
                y = h * 0.62 + amp * math.sin(x / 150 + self.phase * spd + k) \
                    + amp * 0.4 * math.sin(x / 63 - self.phase * spd)
                if x == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            p.setPen(QPen(QColor(25, 211, 197, alpha), 1.4))
            p.drawPath(path)


class Core(QWidget):
    """Animated 'speech core': orbiting dots, pulsing rings, progress arc."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(200, 200)
        self.mode = IDLE
        self.level_in = 0.0
        self.smooth = 0.0
        self.progress = 0.0
        self.phase = 0.0
        self.t = QTimer(self)
        self.t.timeout.connect(self._step)
        self.t.start(33)

    def _step(self):
        self.phase += 0.033
        target = min(1.0, (self.level_in * 9.0) ** 0.7) if self.mode == REC else 0.0
        self.smooth += (target - self.smooth) * (0.5 if target > self.smooth else 0.15)
        if self.isVisible():
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        W = self.width()
        k = W / 200.0
        cx = cy = W / 2
        ph = self.phase
        accent = QColor(CORAL) if self.mode == REC else QColor(GREEN)
        if self.mode == BUSY:
            accent = QColor(TEAL)

        # plate
        p.setPen(QPen(QColor(90, 200, 200, 55), 1))
        p.setBrush(QColor(255, 255, 255, 10))
        p.drawRoundedRect(QRectF(4, 4, W - 8, W - 8), 30 * k, 30 * k)

        # glow
        breathe = 0.5 + 0.5 * math.sin(ph * 1.6)
        rad = (62 + 26 * (self.smooth if self.mode == REC else breathe * 0.4)) * k
        rg = QRadialGradient(cx, cy, rad * 1.6)
        c0 = QColor(accent)
        c0.setAlpha(90 if self.mode != IDLE else 55)
        rg.setColorAt(0, c0)
        rg.setColorAt(1, QColor(0, 0, 0, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(rg)
        p.drawEllipse(QPointF(cx, cy), rad * 1.6, rad * 1.6)

        # static rings
        p.setBrush(Qt.NoBrush)
        for r, a in ((84, 40), (68, 55)):
            p.setPen(QPen(QColor(60, 210, 200, a), 1))
            p.drawEllipse(QPointF(cx, cy), r * k, r * k)

        # rotating dashed ring
        pen = QPen(QColor(24, 217, 160, 150), 1.6 * k)
        pen.setDashPattern([1.5, 7])
        pen.setDashOffset(-ph * 12)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawEllipse(QPointF(cx, cy), 76 * k, 76 * k)

        # orbiting dots
        for i in range(3):
            a = ph * (1.1 if self.mode != BUSY else 2.6) + i * 2 * math.pi / 3
            d = QPointF(cx + 84 * k * math.cos(a), cy + 84 * k * math.sin(a))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(TEAL))
            p.drawEllipse(d, 3.2 * k, 3.2 * k)
        a = -ph * 0.7
        p.setBrush(QColor(255, 255, 255, 170))
        p.drawEllipse(QPointF(cx + 68 * k * math.cos(a), cy + 68 * k * math.sin(a)), 2.2 * k, 2.2 * k)

        # mode ring
        if self.mode == REC:
            r = (46 + 14 * self.smooth) * k
            ring = QColor(accent)
            ring.setAlpha(int(90 + 140 * self.smooth))
            p.setPen(QPen(ring, 2.2 * k))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(cx, cy), r, r)
        elif self.mode == BUSY:
            r = 52 * k
            box = QRectF(cx - r, cy - r, 2 * r, 2 * r)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255, 30), 4 * k))
            p.drawEllipse(box)
            p.setPen(QPen(QColor(GREEN), 4 * k, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(box, 90 * 16, int(-self.progress * 360 * 16))
            p.setPen(QPen(QColor(TEAL), 4 * k, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(box, int(-ph * 260 * 16), 40 * 16)

        # centre disc + icon
        disc = QRadialGradient(cx - 8 * k, cy - 10 * k, 40 * k)
        if self.mode == REC:
            disc.setColorAt(0, QColor("#FF9A8F"))
            disc.setColorAt(1, QColor("#E5493B"))
        else:
            disc.setColorAt(0, QColor("#4BF0B0"))
            disc.setColorAt(1, QColor("#0FA66A"))
        p.setPen(Qt.NoPen)
        p.setBrush(disc)
        p.drawEllipse(QPointF(cx, cy), 31 * k, 31 * k)
        draw_icon(p, "stop" if self.mode == REC else "mic",
                  QRectF(cx - 15 * k, cy - 15 * k, 30 * k, 30 * k), "#05281A", 2.0)

        # caption
        p.setPen(QColor(MUTED))
        f = QFont(self.font())
        f.setPointSizeF(7.5)
        f.setLetterSpacing(QFont.AbsoluteSpacing, 1.5)
        p.setFont(f)
        p.drawText(QRectF(0, W - 30 * k, W, 20 * k), Qt.AlignCenter, "SPEECH CORE")


class Wave(QWidget):
    """Voice-memo style bars: scrolling levels while recording."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(40)
        self.mode = IDLE
        self.level_in = 0.0
        self.smooth = 0.0
        self.progress = 0.0
        self.phase = 0.0
        self.levels = deque(maxlen=600)
        self.t = QTimer(self)
        self.t.timeout.connect(self._step)
        self.t.start(33)

    def set_mode(self, mode):
        self.mode = mode
        if mode == REC:
            self.levels.clear()
            self.smooth = 0.0

    def _step(self):
        self.phase += 0.033
        if self.mode == REC:
            target = min(1.0, (self.level_in * 9.0) ** 0.7)
            self.smooth += (target - self.smooth) * (0.65 if target > self.smooth else 0.22)
            self.levels.append(self.smooth)
        if self.isVisible():
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        bw, pitch = 4.0, 8.0
        n = max(1, int(w // pitch))
        x0 = (w - n * pitch) / 2 + (pitch - bw) / 2
        max_h = h - 6
        p.setPen(Qt.NoPen)
        for i in range(n):
            if self.mode == REC:
                k = n - 1 - i
                v = self.levels[-1 - k] if k < len(self.levels) else 0.0
                color = QColor(255, 107, 94, int(60 + 195 * (i / n)))
            elif self.mode == BUSY:
                wave = (math.sin(self.phase * 5 - i * 0.32) + 1) / 2
                v = 0.12 + 0.6 * wave * (0.6 + 0.4 * math.sin(i * 0.11 + self.phase))
                color = QColor(24, 217, 133) if i / n <= self.progress else QColor(42, 107, 120)
            else:
                v = 0.05 + 0.05 * (math.sin(self.phase * 1.6 + i * 0.28) + 1) / 2
                color = QColor(42, 120, 130, 170)
            bh = max(bw, v * max_h)
            p.setBrush(color)
            p.drawRoundedRect(QRectF(x0 + i * pitch, (h - bh) / 2, bw, bh), bw / 2, bw / 2)


class Switch(QAbstractButton):
    def __init__(self, checked=False):
        super().__init__()
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(50, 26)
        self.setCursor(Qt.PointingHandCursor)
        self._off = 1.0 if checked else 0.0
        self.anim = QPropertyAnimation(self, b"offset", self)
        self.anim.setDuration(170)
        self.toggled.connect(self._go)

    def _go(self, on):
        self.anim.stop()
        self.anim.setStartValue(self._off)
        self.anim.setEndValue(1.0 if on else 0.0)
        self.anim.start()

    def _get(self):
        return self._off

    def _set(self, v):
        self._off = v
        self.update()

    offset = Property(float, _get, _set)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = self._off
        w, h = self.width(), self.height()
        c = QColor(int(28 + (24 - 28) * t), int(74 + (205 - 74) * t), int(88 + (150 - 88) * t))
        p.setPen(QPen(QColor(90, 200, 200, 70), 1))
        p.setBrush(c)
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), h / 2, h / 2)
        d = h - 8
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("white") if t > 0.5 else QColor("#CFE6E6"))
        p.drawEllipse(QRectF(4 + t * (w - d - 8), 4, d, d))


class ToggleRow(QFrame):
    def __init__(self, icon, text, checked):
        super().__init__()
        self.setObjectName("row")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 8, 16, 8)
        lay.setSpacing(10)
        lay.addWidget(IconLabel(icon, TEAL, 20))
        lay.addWidget(QLabel(text))
        lay.addStretch(1)
        self.sw = Switch(checked)
        lay.addWidget(self.sw)
        self.setFixedHeight(44)


class Tile(QFrame):
    def __init__(self, icon, title, value="—", unit=""):
        super().__init__()
        self.setObjectName("tile")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 8, 16, 8)
        lay.setSpacing(0)
        top = QHBoxLayout()
        top.addWidget(IconLabel(icon, TEAL, 18))
        t = QLabel(title)
        t.setObjectName("tiletitle")
        top.addWidget(t)
        top.addStretch(1)
        lay.addLayout(top)
        self.val = QLabel()
        self.val.setObjectName("tileval")
        self.val.setLayoutDirection(Qt.LeftToRight)
        lay.addWidget(self.val)
        self.set(value, unit)

    def set(self, value, unit=""):
        self.val.setText(f'{value}<span style="font-size:12px;color:{MUTED}"> {unit}</span>')


def card(obj="card"):
    f = QFrame()
    f.setObjectName(obj)
    return f


# ---------------- styling ----------------
STYLE = f"""
QWidget {{ color: {TEXT}; }}
QLabel {{ background: transparent; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QFrame#card {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:1,
    stop:0 rgba(17,56,70,210), stop:1 rgba(8,30,42,215));
    border: 1px solid rgba(70,210,200,70); border-radius: 20px; }}
QFrame#hero {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:1,
    stop:0 rgba(14,58,74,225), stop:1 rgba(7,28,40,230));
    border: 1px solid rgba(70,220,205,115); border-radius: 20px; }}
QFrame#tile {{ background: rgba(10,40,52,200); border: 1px solid rgba(70,210,200,55);
    border-radius: 16px; }}
QFrame#row {{ background: rgba(10,40,52,190); border: 1px solid rgba(70,210,200,50);
    border-radius: 14px; }}
QFrame#seg {{ background: rgba(4,20,28,150); border-radius: 18px; }}
QLabel#h1 {{ font-size: 24px; font-weight: 700; }}
QLabel#over {{ color: {TEAL}; font-size: 12px; }}
QLabel#muted {{ color: {MUTED}; font-size: 13px; }}
QLabel#brand {{ font-size: 21px; font-weight: 700; }}
QLabel#tiny {{ color: {MUTED}; font-size: 11px; }}
QLabel#engine {{ color: {TEAL}; font-size: 11px; }}
QLabel#hero_title {{ font-size: 40px; font-weight: 700; }}
QLabel#timer {{ font-size: 30px; font-weight: 700; color: {GREEN}; }}
QLabel#tiletitle {{ color: {MUTED}; font-size: 13px; }}
QLabel#tileval {{ font-size: 24px; font-weight: 700; }}
QLabel#pill {{ background: rgba(4,20,28,170); border: 1px solid rgba(70,210,200,70);
    border-radius: 17px; padding: 7px 16px; font-size: 13px; }}
QPushButton {{ background: rgba(20,70,86,190); border: 1px solid rgba(70,210,200,75);
    border-radius: 12px; padding: 10px 18px; font-size: 14px; color: {TEXT}; }}
QPushButton:hover {{ background: rgba(30,100,118,220); border-color: rgba(90,235,220,150); }}
QPushButton:pressed {{ background: rgba(16,60,74,230); }}
QPushButton:disabled {{ color: #4E7479; background: rgba(12,40,50,170); }}
QPushButton#primary, QPushButton#grad {{ border: none; color: #04261B; font-weight: 700;
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #1FE08F, stop:1 #19C9D6); }}
QPushButton#primary:hover, QPushButton#grad:hover {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #44F0A8, stop:1 #3DDCE8); }}
QPushButton#primary:disabled {{ background: rgba(30,100,90,170); color: #5E9A87; }}
QPushButton#primary {{ border-radius: 26px; font-size: 17px; min-height: 52px; padding: 0 30px; }}
QPushButton#grad {{ border-radius: 16px; font-size: 14px; padding: 12px 22px; }}
QPushButton#primary[rec="true"] {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #FF7A6E, stop:1 #F2503F); color: white; }}
QPushButton#file {{ border-radius: 26px; min-height: 52px; padding: 0 24px; font-size: 15px; }}
QPushButton#nav {{ background: transparent; border: 1px solid transparent; border-radius: 16px;
    padding: 12px 16px; font-size: 15px; color: #A9C9CB; text-align: right; }}
QPushButton#nav:hover {{ background: rgba(60,200,190,28); }}
QPushButton#nav:checked {{ color: white; border: 1px solid rgba(40,230,190,160);
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(24,217,160,12), stop:1 rgba(24,217,160,80)); }}
QPushButton#seg {{ background: transparent; border: none; border-radius: 14px; padding: 7px 14px;
    font-size: 13px; color: #A9C9CB; }}
QPushButton#seg:checked {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
    stop:0 #1FE08F, stop:1 #19C9D6); color: #04261B; font-weight: 700; }}
QTextEdit {{ background: transparent; border: none; font-size: 17px; color: {TEXT};
    selection-background-color: #0FA66A; selection-color: white; }}
QListWidget {{ background: transparent; border: none; font-size: 14px; outline: none; }}
QListWidget::item {{ background: rgba(10,40,52,190); border: 1px solid rgba(70,210,200,45);
    border-radius: 12px; padding: 12px; margin-bottom: 8px; }}
QListWidget::item:selected {{ border: 1px solid rgba(40,230,190,170); color: white;
    background: rgba(24,217,160,40); }}
QProgressBar {{ background: rgba(4,20,28,170); border: none; border-radius: 4px;
    min-height: 8px; max-height: 8px; }}
QProgressBar::chunk {{ border-radius: 4px; background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
    stop:0 #1FE08F, stop:1 #19C9D6); }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 4px; }}
QScrollBar::handle:vertical {{ background: rgba(70,210,200,70); border-radius: 3px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QMessageBox {{ background: #0D2C37; }}
"""


def tint_titlebar(win):
    """Dark title bar on Windows 10/11 (ignored elsewhere)."""
    try:
        import ctypes
        hwnd = int(win.winId())
        dwm = ctypes.windll.dwmapi
        one = ctypes.c_int(1)
        for attr in (20, 19):
            dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(one), 4)
        color = ctypes.c_int(0x00221A06)
        dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(color), 4)
    except Exception:
        pass


STATE_TEXT = {
    IDLE: ("میکروفون آماده است", "آماده ضبط است",
           "برای شروع ضبط کلیک کن، یا فایل صوتی را داخل پنجره بکش.", "آماده", GREEN),
    REC: ("ضبط فعال", "در حال ضبط...",
          "واضح صحبت کن. برای پایان، دوباره کلیک کن.", "در حال ضبط", CORAL),
    BUSY: ("پردازش فعال", "در حال تبدیل به متن",
           "لطفاً چند لحظه صبر کن. متن همین‌جا ظاهر می‌شود.", "در حال پردازش", CYAN),
}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Rich-STT")
        self.setWindowIcon(QIcon(os.path.join(ASSETS, "icon.ico")))
        self.resize(1280, 940)
        self.setMinimumSize(1080, 700)
        self.setAcceptDrops(True)
        self.cfg = load_settings()
        self.history = load_history()
        self.stream = None
        self.frames = []
        self.t0 = 0.0
        self.worker = None
        self.loader = None
        self.job_text = []
        self.state = IDLE

        root = Bg()
        self.setCentralWidget(root)
        row = QHBoxLayout(root)
        row.setContentsMargins(20, 18, 20, 18)
        row.setSpacing(18)
        row.addWidget(self.build_sidebar())
        self.stack = QStackedWidget()
        row.addWidget(self.stack, 1)
        for page in (self.build_home(), self.build_files(), self.build_history(), self.build_about()):
            self.stack.addWidget(page)

        QShortcut(QKeySequence("Ctrl+R"), self, activated=self.toggle_record)
        self.clock = QTimer(self)
        self.clock.timeout.connect(self.tick)
        self.set_state(IDLE)

        self.dl = None
        self.dl_timer = QTimer(self)
        self.dl_timer.timeout.connect(self.poll_download)
        if model_ready():
            self.start_loader()

    def start_loader(self):
        self.loader = Loader()
        self.loader.ready.connect(self.on_model_ready)
        self.loader.failed.connect(self.on_model_failed)
        self.loader.start()

    # ---------- model download ----------
    def start_download(self):
        self.model_btn.setEnabled(False)
        self.model_bar.setValue(0)
        self.model_bar.show()
        self.model_title.setText("در حال دانلود مدل فارسی...")
        self.model_sub.setText("این کار فقط یک‌بار انجام می‌شود. پنجره را نبند.")
        self.dl = Downloader()
        self.dl.done.connect(self.on_download_done)
        self.dl.failed.connect(self.on_download_failed)
        self.dl.start()
        self.dl_timer.start(700)

    def manual_download(self):
        os.makedirs(DEFAULT_MODEL_DIR, exist_ok=True)
        QDesktopServices.openUrl(QUrl("https://huggingface.co/Nimruz/Nava-ct2/tree/main"))
        QDesktopServices.openUrl(QUrl.fromLocalFile(DEFAULT_MODEL_DIR))
        self.model_title.setText("دانلود دستی مدل")
        self.model_sub.setText("همه فایل‌های صفحه‌ای که باز شد را دانلود کن (مثلاً با IDM) و داخل پوشه‌ای "
                               "که باز شد بگذار. بعد دکمه «انتخاب پوشه مدل» را بزن.")

    def pick_model_dir(self):
        d = QFileDialog.getExistingDirectory(self, "پوشه‌ای که model.bin در آن است", DEFAULT_MODEL_DIR)
        if not d:
            return
        if not os.path.isfile(os.path.join(d, "model.bin")):
            self.model_title.setText("مدل پیدا نشد")
            self.model_sub.setText("در پوشه انتخاب‌شده فایل model.bin وجود ندارد.")
            return
        self.set_cfg("model_dir", d)
        self.model_card.hide()
        self.set_activity("مدل پیدا شد. در حال آماده‌سازی...")
        self.start_loader()

    def poll_download(self):
        total = 0
        for root, _, files in os.walk(DEFAULT_MODEL_DIR):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        self.model_bar.setValue(min(99, int(total / MODEL_SIZE * 100)))

    def on_download_done(self):
        self.dl_timer.stop()
        self.model_card.hide()
        self.set_activity("مدل دانلود شد. حالا آماده‌ای.")
        self.start_loader()

    def on_download_failed(self, msg):
        self.dl_timer.stop()
        self.model_bar.hide()
        self.model_btn.setEnabled(True)
        self.model_title.setText("دانلود انجام نشد")
        self.model_sub.setText("اتصال به Hugging Face برقرار نشد. اینترنت را بررسی کن "
                               "(در صورت نیاز VPN را روشن کن) و دوباره تلاش کن.")

    # ---------- sidebar ----------
    def build_sidebar(self):
        side = QWidget()
        side.setFixedWidth(268)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        brand = card()
        bl = QVBoxLayout(brand)
        bl.setContentsMargins(16, 16, 16, 14)
        bl.setSpacing(12)
        top = QHBoxLayout()
        top.setSpacing(12)
        logo = QLabel()
        logo.setPixmap(QPixmap(os.path.join(ASSETS, "logo.png")).scaled(
            50, 50, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        names = QVBoxLayout()
        names.setSpacing(1)
        b = QLabel("Rich-STT")
        b.setObjectName("brand")
        b.setLayoutDirection(Qt.LeftToRight)
        v = QLabel(f"DESKTOP  ·  v{VERSION}")
        v.setObjectName("tiny")
        v.setLayoutDirection(Qt.LeftToRight)
        e = QLabel(f'<span style="color:{GREEN}">●</span> WHISPER ENGINE')
        e.setObjectName("engine")
        e.setLayoutDirection(Qt.LeftToRight)
        for w in (b, v, e):
            names.addWidget(w)
        top.addWidget(logo)
        top.addLayout(names)
        top.addStretch(1)
        bl.addLayout(top)

        seg = QFrame()
        seg.setObjectName("seg")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(5, 5, 5, 5)
        sl.setSpacing(2)
        self.seg_group = QButtonGroup(self)
        for key, label in (("fast", "سریع"), ("balanced", "متعادل"), ("accurate", "دقیق")):
            btn = QPushButton(label)
            btn.setObjectName("seg")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setChecked(self.cfg["mode"] == key)
            btn.clicked.connect(lambda _=False, k=key: self.set_cfg("mode", k))
            self.seg_group.addButton(btn)
            sl.addWidget(btn)
        bl.addWidget(seg)
        lay.addWidget(brand)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        lay.addSpacing(4)
        for i, (icon, label) in enumerate((("home", "خانه"), ("file", "فایل صوتی"),
                                           ("clock", "تاریخچه"), ("info", "درباره"))):
            btn = QPushButton(" " + label)
            btn.setObjectName("nav")
            btn.setCheckable(True)
            btn.setChecked(i == 0)
            btn.setIcon(make_icon(icon, "#8FB6B8", 22, TEAL))
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, n=i: self.go(n))
            self.nav_group.addButton(btn)
            lay.addWidget(btn)
        lay.addStretch(1)

        star = card()
        sl2 = QVBoxLayout(star)
        sl2.setContentsMargins(16, 14, 16, 14)
        sl2.setSpacing(6)
        t = QLabel("از Rich-STT راضی هستید؟")
        t.setStyleSheet("font-weight:700; font-size:14px;")
        d = QLabel("با یک ستاره از پروژه حمایت کنید.")
        d.setObjectName("muted")
        d.setWordWrap(True)
        sb = QPushButton(" ستاره در گیت‌هاب")
        sb.setIcon(make_icon("star", TEAL, 18))
        sb.setCursor(Qt.PointingHandCursor)
        sb.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(GITHUB_URL)))
        for w in (t, d, sb):
            sl2.addWidget(w)
        lay.addWidget(star)
        return side

    def go(self, i):
        if i == self.stack.currentIndex():
            return
        self.stack.setCurrentIndex(i)
        for j, b in enumerate(self.nav_group.buttons()):
            b.setChecked(j == i)
        w = self.stack.currentWidget()
        eff = QGraphicsOpacityEffect(w)
        w.setGraphicsEffect(eff)
        a = QPropertyAnimation(eff, b"opacity", w)
        a.setDuration(240)
        a.setStartValue(0.0)
        a.setEndValue(1.0)
        a.finished.connect(lambda: w.setGraphicsEffect(None))
        a.start(QPropertyAnimation.DeleteWhenStopped)

    # ---------- home ----------
    def build_home(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        page = QWidget()
        scroll.setWidget(page)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(10)

        # model download card (only shown when the model is missing)
        self.model_card = card("hero")
        mcl = QHBoxLayout(self.model_card)
        mcl.setContentsMargins(20, 14, 20, 14)
        mcl.setSpacing(14)
        mcl.addWidget(IconLabel("upload", CORAL, 28))
        mcol = QVBoxLayout()
        mcol.setSpacing(4)
        self.model_title = QLabel("مدل فارسی هنوز دانلود نشده است")
        self.model_title.setStyleSheet("font-weight:700; font-size:16px;")
        self.model_sub = QLabel("برای شروع، مدل Nava (حدود ۱٫۶ گیگابایت) یک‌بار دانلود می‌شود. "
                                "بعد از آن برنامه کاملاً آفلاین کار می‌کند.")
        self.model_sub.setObjectName("muted")
        self.model_sub.setWordWrap(True)
        self.model_bar = QProgressBar()
        self.model_bar.setRange(0, 100)
        self.model_bar.setTextVisible(False)
        self.model_bar.hide()
        for w in (self.model_title, self.model_sub, self.model_bar):
            mcol.addWidget(w)
        mcl.addLayout(mcol, 1)
        self.model_btn = QPushButton(" دانلود مدل")
        self.model_btn.setObjectName("grad")
        self.model_btn.setIcon(make_icon("save", "#04261B", 18))
        self.model_btn.setCursor(Qt.PointingHandCursor)
        self.model_btn.clicked.connect(self.start_download)
        self.model_manual = QPushButton(" دانلود دستی")
        self.model_manual.setIcon(make_icon("upload", TEXT, 18))
        self.model_manual.setCursor(Qt.PointingHandCursor)
        self.model_manual.setToolTip("برای اینترنت کند: با دانلودمنیجر فایل‌ها را بگیر")
        self.model_manual.clicked.connect(self.manual_download)
        self.model_pick = QPushButton(" انتخاب پوشه مدل")
        self.model_pick.setIcon(make_icon("file", TEXT, 18))
        self.model_pick.setCursor(Qt.PointingHandCursor)
        self.model_pick.clicked.connect(self.pick_model_dir)
        mbtns = QVBoxLayout()
        mbtns.setSpacing(8)
        for b in (self.model_btn, self.model_manual, self.model_pick):
            mbtns.addWidget(b)
        mcl.addLayout(mbtns)
        self.model_card.setVisible(not model_ready())
        lay.addWidget(self.model_card)

        # control bar
        bar = card()
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(20, 8, 20, 8)
        bl.setSpacing(14)
        bl.addWidget(IconLabel("mic", TEAL, 30))
        tcol = QVBoxLayout()
        tcol.setSpacing(0)
        o = QLabel("فرماندهی گفتار")
        o.setObjectName("over")
        h = QLabel("کنترل ضبط و تبدیل")
        h.setObjectName("h1")
        sub = QLabel("Whisper فارسی، ضبط میکروفون و تقسیم هوشمند سکوت")
        sub.setObjectName("muted")
        for w in (o, h, sub):
            tcol.addWidget(w)
        bl.addLayout(tcol)
        bl.addStretch(1)
        self.pill = QLabel()
        self.pill.setObjectName("pill")
        self.pill.setFixedHeight(36)
        self.new_btn = QPushButton(" متن جدید")
        self.new_btn.setObjectName("grad")
        self.new_btn.setIcon(make_icon("plus", "#04261B", 18))
        self.new_btn.setCursor(Qt.PointingHandCursor)
        self.new_btn.clicked.connect(self.new_text)
        bl.addWidget(self.pill)
        bl.addWidget(self.new_btn)
        lay.addWidget(bar)

        # hero
        hero = HeroCard()
        hl = QVBoxLayout(hero)
        hl.setContentsMargins(28, 16, 28, 8)
        hl.setSpacing(6)
        toprow = QHBoxLayout()
        toprow.setSpacing(24)
        col = QVBoxLayout()
        col.setSpacing(6)
        ov = QHBoxLayout()
        ov.setSpacing(8)
        self.ov_icon = IconLabel("mic", TEAL, 16)
        self.ov_text = QLabel()
        self.ov_text.setObjectName("over")
        ov.addWidget(self.ov_icon)
        ov.addWidget(self.ov_text)
        ov.addStretch(1)
        col.addLayout(ov)
        self.hero_title = QLabel()
        self.hero_title.setObjectName("hero_title")
        self.hero_sub = QLabel()
        self.hero_sub.setObjectName("muted")
        self.hero_sub.setWordWrap(True)
        col.addWidget(self.hero_title)
        col.addWidget(self.hero_sub)
        col.addStretch(1)
        brow = QHBoxLayout()
        brow.setSpacing(12)
        self.rec_btn = QPushButton("شروع ضبط")
        self.rec_btn.setObjectName("primary")
        self.rec_btn.setProperty("rec", False)
        self.rec_btn.setCursor(Qt.PointingHandCursor)
        self.rec_btn.setToolTip("Ctrl+R")
        self.file_btn = QPushButton(" انتخاب فایل")
        self.file_btn.setObjectName("file")
        self.file_btn.setIcon(make_icon("upload", TEXT, 20))
        self.file_btn.setCursor(Qt.PointingHandCursor)
        self.timer_lbl = QLabel("00:00")
        self.timer_lbl.setObjectName("timer")
        self.timer_lbl.setLayoutDirection(Qt.LeftToRight)
        brow.addWidget(self.rec_btn)
        brow.addWidget(self.file_btn)
        brow.addSpacing(10)
        brow.addWidget(self.timer_lbl)
        brow.addStretch(1)
        col.addLayout(brow)
        toprow.addLayout(col, 1)
        self.core = Core()
        toprow.addWidget(self.core)
        hl.addLayout(toprow)
        self.wave = Wave()
        hl.addWidget(self.wave)
        lay.addWidget(hero)

        # tiles
        tiles = QHBoxLayout()
        tiles.setSpacing(12)
        self.t_dur = Tile("clock", "مدت صدا", "00:00")
        self.t_words = Tile("text", "تعداد کلمه", "0")
        self.t_speed = Tile("bolt", "سرعت تبدیل", "—", "×")
        self.t_dev = Tile("chip", "پردازنده", "—")
        self.t_model = Tile("mic", "مدل", "Nava")
        for t in (self.t_dur, self.t_words, self.t_speed, self.t_dev, self.t_model):
            tiles.addWidget(t, 1)
        lay.addLayout(tiles)

        # quick settings
        qs = card()
        ql = QVBoxLayout(qs)
        ql.setContentsMargins(18, 10, 18, 12)
        ql.setSpacing(10)
        qh = QHBoxLayout()
        qh.addWidget(IconLabel("bolt", TEAL, 18))
        qt = QLabel("تنظیمات سریع")
        qt.setStyleSheet("font-weight:700; font-size:15px;")
        qh.addWidget(qt)
        qh.addStretch(1)
        ql.addLayout(qh)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        items = (("check", "حذف خودکار سکوت‌ها", "vad"),
                 ("copy", "کپی خودکار متن بعد از تبدیل", "auto_copy"),
                 ("clock", "ذخیره در تاریخچه", "history"),
                 ("text", "هر جمله در یک خط", "lines"))
        for i, (ic, label, key) in enumerate(items):
            r = ToggleRow(ic, label, self.cfg[key])
            r.sw.toggled.connect(lambda on, k=key: self.set_cfg(k, on))
            grid.addWidget(r, i // 2, i % 2)
        ql.addLayout(grid)
        lay.addWidget(qs)

        # result
        res = card()
        rl = QVBoxLayout(res)
        rl.setContentsMargins(18, 14, 18, 12)
        rl.setSpacing(8)
        self.text = QTextEdit()
        self.text.setMinimumHeight(120)
        self.text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.text.setLayoutDirection(Qt.RightToLeft)
        self.text.setPlaceholderText("متن اینجا نمایش داده می‌شود. می‌توانی آن را ویرایش کنی.")
        rl.addWidget(self.text, 1)
        acts = QHBoxLayout()
        acts.setSpacing(8)
        self.count = QLabel("0 کلمه")
        self.count.setObjectName("tiny")
        acts.addWidget(self.count)
        acts.addStretch(1)
        specs = (("copy", " کپی", self.copy_text), ("save", " TXT", self.save_txt),
                 ("doc", " Word", self.save_docx), ("trash", " پاک کردن", self.text_clear))
        for ic, label, fn in specs:
            b = QPushButton(label)
            b.setIcon(make_icon(ic, CORAL if ic == "trash" else TEXT, 18))
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(fn)
            acts.addWidget(b)
        rl.addLayout(acts)
        lay.addWidget(res, 1)

        # activity
        act = card()
        al = QHBoxLayout(act)
        al.setContentsMargins(20, 6, 20, 6)
        al.setSpacing(12)
        self.act_icon = IconLabel("check", GREEN, 26)
        acol = QVBoxLayout()
        acol.setSpacing(0)
        ao = QLabel("فعالیت فعلی")
        ao.setObjectName("over")
        self.status = QLabel("آماده؛ هیچ عملیاتی در حال اجرا نیست.")
        self.status.setObjectName("muted")
        acol.addWidget(ao)
        acol.addWidget(self.status)
        al.addLayout(acol)
        al.addStretch(1)
        al.addWidget(self.act_icon)
        lay.addWidget(act)

        self.rec_btn.clicked.connect(self.toggle_record)
        self.file_btn.clicked.connect(self.pick_file)
        self.text.textChanged.connect(self.update_count)
        return scroll

    # ---------- other pages ----------
    def build_files(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        c = card("hero")
        cl = QVBoxLayout(c)
        cl.setAlignment(Qt.AlignCenter)
        cl.setSpacing(14)
        cl.addWidget(IconLabel("upload", TEAL, 64), 0, Qt.AlignCenter)
        t = QLabel("فایل صوتی یا ویدیویی را اینجا رها کن")
        t.setObjectName("h1")
        d = QLabel("mp3 · wav · m4a · ogg · flac · mp4 · mkv · webm")
        d.setObjectName("muted")
        d.setLayoutDirection(Qt.LeftToRight)
        b = QPushButton(" انتخاب فایل")
        b.setObjectName("grad")
        b.setIcon(make_icon("file", "#04261B", 20))
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(self.pick_file)
        b.setMinimumWidth(200)
        for w in (t, d):
            cl.addWidget(w, 0, Qt.AlignCenter)
        cl.addWidget(b, 0, Qt.AlignCenter)
        lay.addWidget(c, 1)
        return page

    def build_history(self):
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)
        left = card()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(16, 16, 16, 16)
        h = QLabel("تاریخچه تبدیل‌ها")
        h.setObjectName("h1")
        self.hist_list = QListWidget()
        ll.addWidget(h)
        ll.addWidget(self.hist_list, 1)
        right = card()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(16, 16, 16, 14)
        self.hist_view = QTextEdit()
        self.hist_view.setReadOnly(True)
        self.hist_view.setLayoutDirection(Qt.RightToLeft)
        self.hist_view.setPlaceholderText("یک مورد را از لیست انتخاب کن.")
        rl.addWidget(self.hist_view, 1)
        br = QHBoxLayout()
        load = QPushButton(" بازگردانی به ویرایشگر")
        load.setObjectName("grad")
        load.setIcon(make_icon("upload", "#04261B", 18))
        dele = QPushButton(" حذف")
        dele.setIcon(make_icon("trash", CORAL, 18))
        for b in (load, dele):
            b.setCursor(Qt.PointingHandCursor)
            br.addWidget(b)
        br.addStretch(1)
        rl.addLayout(br)
        lay.addWidget(left, 2)
        lay.addWidget(right, 3)
        self.hist_list.currentRowChanged.connect(self.show_history)
        load.clicked.connect(self.restore_history)
        dele.clicked.connect(self.delete_history)
        self.refresh_history()
        return page

    def build_about(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        c = card("hero")
        cl = QVBoxLayout(c)
        cl.setContentsMargins(40, 32, 40, 32)
        cl.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(QPixmap(os.path.join(ASSETS, "logo.png")).scaled(
            96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        t = QLabel("Rich-STT")
        t.setObjectName("hero_title")
        t.setLayoutDirection(Qt.LeftToRight)
        d = QLabel("برنامه آفلاین تبدیل گفتار فارسی به متن، ساخته‌شده با Python.\n"
                   "همه‌چیز روی کامپیوتر خودت اجرا می‌شود و صدایی به اینترنت ارسال نمی‌شود.")
        d.setObjectName("muted")
        d.setWordWrap(True)
        tech = QLabel("faster-whisper  ·  Nava (Persian Whisper large-v3-turbo)  ·  PySide6  ·  sounddevice  ·  python-docx")
        tech.setObjectName("over")
        tech.setLayoutDirection(Qt.LeftToRight)
        tech.setWordWrap(True)
        gh = QPushButton(" مشاهده در گیت‌هاب")
        gh.setObjectName("grad")
        gh.setIcon(make_icon("star", "#04261B", 18))
        gh.setCursor(Qt.PointingHandCursor)
        gh.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(GITHUB_URL)))
        for w in (logo, t, d, tech):
            cl.addWidget(w)
        cl.addSpacing(8)
        row = QHBoxLayout()
        row.addWidget(gh)
        row.addStretch(1)
        cl.addLayout(row)
        cl.addStretch(1)
        lay.addWidget(c, 1)
        return page

    # ---------- state ----------
    def set_state(self, st):
        self.state = st
        ov, title, sub, pill, color = STATE_TEXT[st]
        self.ov_text.setText(ov)
        self.hero_title.setText(title)
        self.hero_sub.setText(sub)
        self.pill.setText(f'<span style="color:{color}">●</span>&nbsp; وضعیت: {pill}')
        self.core.mode = st
        self.wave.set_mode(st)
        self.ov_icon.set_icon("mic" if st != BUSY else "bolt", CORAL if st == REC else TEAL)
        rec = st == REC
        self.rec_btn.setProperty("rec", rec)
        self.rec_btn.style().unpolish(self.rec_btn)
        self.rec_btn.style().polish(self.rec_btn)
        self.rec_btn.setText(" پایان ضبط" if rec else " شروع ضبط")
        self.rec_btn.setIcon(make_icon("stop" if rec else "play", "white" if rec else "#04261B", 20))
        self.rec_btn.setEnabled(st != BUSY)
        self.file_btn.setEnabled(st == IDLE)

    def set_activity(self, text, icon="check", color=GREEN):
        self.status.setText(text)
        self.act_icon.set_icon(icon, color)

    def set_cfg(self, key, value):
        self.cfg[key] = value
        save_settings(self.cfg)

    def busy(self):
        return self.worker is not None and self.worker.isRunning()

    def update_count(self):
        self.count.setText(f"{len(self.text.toPlainText().split())} کلمه")

    def on_model_ready(self, device):
        self.t_dev.set("GPU" if device == "GPU" else "CPU")

    def on_model_failed(self, msg):
        self.t_dev.set("—")
        self.set_activity("مدل پیدا نشد. setup.bat را اجرا کن و پوشه model را بررسی کن.", "info", CORAL)

    # ---------- recording ----------
    def _on_audio(self, indata, frames, time_info, status):
        self.frames.append(indata.copy())
        lvl = float(np.sqrt(np.mean(indata ** 2)))
        self.wave.level_in = lvl
        self.core.level_in = lvl

    def need_model(self):
        if model_ready():
            return False
        self.go(0)
        self.set_activity("اول مدل فارسی را دانلود کن (دکمه بالای صفحه).", "info", CORAL)
        return True

    def toggle_record(self):
        if self.busy() or (self.stream is None and self.need_model()):
            return
        if self.stream is None:
            try:
                self.frames = []
                self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                                             dtype="float32", callback=self._on_audio)
                self.stream.start()
            except Exception as e:
                self.stream = None
                QMessageBox.warning(self, "خطای میکروفون",
                                    "میکروفون باز نشد. دسترسی میکروفون را در تنظیمات ویندوز بررسی کن.\n\n" + str(e))
                return
            self.go(0)
            self.t0 = time.time()
            self.clock.start(200)
            self.set_state(REC)
            self.set_activity("در حال ضبط از میکروفون...", "mic", CORAL)
        else:
            self.clock.stop()
            self.stream.stop()
            self.stream.close()
            self.stream = None
            self.wave.level_in = self.core.level_in = 0.0
            total = sum(f.shape[0] for f in self.frames)
            if total < SAMPLE_RATE * 0.5:
                self.timer_lbl.setText("00:00")
                self.set_state(IDLE)
                self.set_activity("ضبط خیلی کوتاه بود. دوباره امتحان کن.", "info", CORAL)
                return
            self.start_worker(np.concatenate(self.frames)[:, 0])

    def tick(self):
        s = int(time.time() - self.t0)
        self.timer_lbl.setText(f"{s // 60:02d}:{s % 60:02d}")

    # ---------- files ----------
    def pick_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "انتخاب فایل صوتی", "",
            "Audio/Video (*.mp3 *.wav *.m4a *.ogg *.flac *.aac *.mp4 *.mkv *.webm);;All files (*.*)")
        if path:
            self.start_worker(path)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        if self.busy() or self.stream is not None:
            return
        urls = e.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path.lower().endswith(AUDIO_EXT):
                self.start_worker(path)
            else:
                self.set_activity("این نوع فایل پشتیبانی نمی‌شود.", "info", CORAL)

    # ---------- transcription ----------
    def start_worker(self, source):
        if self.need_model():
            return
        self.go(0)
        self.job_text = []
        self.timer_lbl.setText("···")
        self.wave.progress = self.core.progress = 0.0
        self.set_state(BUSY)
        self.worker = Worker(source, BEAMS[self.cfg["mode"]], self.cfg["vad"])
        self.worker.status.connect(lambda s: self.set_activity(s, "bolt", CYAN))
        self.worker.device.connect(self.on_model_ready)
        self.worker.chunk.connect(self.add_text)
        self.worker.progress.connect(self.on_progress)
        self.worker.stats.connect(self.on_stats)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def on_progress(self, v):
        self.wave.progress = self.core.progress = v / 100

    def add_text(self, t):
        self.job_text.append(t)
        self.text.moveCursor(QTextCursor.End)
        self.text.insertPlainText(t + ("\n" if self.cfg["lines"] else " "))

    def on_stats(self, dur, elapsed):
        self.t_dur.set(f"{int(dur) // 60:02d}:{int(dur) % 60:02d}")
        self.t_speed.set(f"{dur / max(elapsed, 0.01):.1f}", "×")

    def on_done(self):
        text = " ".join(self.job_text).strip()
        self.t_words.set(str(len(text.split())))
        self.text.moveCursor(QTextCursor.End)
        self.text.insertPlainText("\n")
        if self.cfg["auto_copy"] and text:
            QGuiApplication.clipboard().setText(self.text.toPlainText())
        if self.cfg["history"] and text:
            self.history.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "text": text})
            save_history(self.history)
            self.refresh_history()
        self.timer_lbl.setText("00:00")
        self.set_state(IDLE)
        self.set_activity("تمام شد. متن را ویرایش یا ذخیره کن."
                          + (" (کپی شد)" if self.cfg["auto_copy"] else ""))

    def on_failed(self, msg):
        self.timer_lbl.setText("00:00")
        self.set_state(IDLE)
        self.set_activity("خطا در تبدیل", "info", CORAL)
        QMessageBox.critical(self, "خطا", msg)

    # ---------- history ----------
    def refresh_history(self):
        self.hist_list.clear()
        for it in reversed(self.history):
            self.hist_list.addItem(f"{it['time']}\n{it['text'][:70]}")

    def _hist_item(self):
        r = self.hist_list.currentRow()
        if r < 0:
            return None
        return len(self.history) - 1 - r

    def show_history(self, _):
        i = self._hist_item()
        self.hist_view.setPlainText(self.history[i]["text"] if i is not None else "")

    def restore_history(self):
        i = self._hist_item()
        if i is not None:
            self.text.setPlainText(self.history[i]["text"])
            self.go(0)

    def delete_history(self):
        i = self._hist_item()
        if i is not None:
            del self.history[i]
            save_history(self.history)
            self.refresh_history()
            self.hist_view.clear()

    # ---------- export ----------
    def new_text(self):
        self.text.clear()
        self.t_words.set("0")
        self.t_dur.set("00:00")
        self.t_speed.set("—", "×")
        self.set_activity("آماده؛ هیچ عملیاتی در حال اجرا نیست.")

    def text_clear(self):
        self.text.clear()

    def copy_text(self):
        QGuiApplication.clipboard().setText(self.text.toPlainText())
        self.set_activity("متن کپی شد.")

    def save_txt(self):
        path, _ = QFileDialog.getSaveFileName(self, "ذخیره", "result.txt", "Text (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.text.toPlainText())
            self.set_activity("فایل TXT ذخیره شد.")

    def save_docx(self):
        path, _ = QFileDialog.getSaveFileName(self, "ذخیره", "result.docx", "Word (*.docx)")
        if not path:
            return
        from docx import Document
        from docx.oxml import OxmlElement
        doc = Document()
        for line in self.text.toPlainText().split("\n"):
            para = doc.add_paragraph(line)
            para._p.get_or_add_pPr().insert(0, OxmlElement("w:bidi"))
            for r in para.runs:
                r.font.rtl = True
        doc.save(path)
        self.set_activity("فایل Word ذخیره شد.")

    def closeEvent(self, e):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
        if self.dl is not None and self.dl.isRunning():
            self.dl.terminate()
            self.dl.wait()
        for t in (self.worker, self.loader):
            if t is not None and t.isRunning():
                t.wait()
        e.accept()


def main():
    try:  # proper taskbar icon on Windows
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("richstt.app")
    except Exception:
        pass
    app = QApplication(sys.argv)
    for name in ("Regular", "Medium", "Bold"):
        QFontDatabase.addApplicationFont(os.path.join(ASSETS, "fonts", f"Vazirmatn-{name}.ttf"))
    family = "Vazirmatn" if "Vazirmatn" in QFontDatabase.families() else "Segoe UI"
    app.setFont(QFont(family, 11))
    app.setLayoutDirection(Qt.RightToLeft)
    app.setStyleSheet(STYLE)
    win = MainWindow()
    win.show()
    tint_titlebar(win)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
