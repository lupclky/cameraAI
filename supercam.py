"""
SuperCam — IP Camera Scanner & Face Capture Tool
=================================================

Install dependencies (once):
    pip install PyQt5 opencv-python numpy requests

Optional — richer ONVIF support (not required, plain SOAP is used by default):
    pip install onvif-zeep

Run:
    python supercam.py
"""

import sys
import os
import re
import socket
import time
import datetime
import math
from typing import Optional, List, Tuple, Dict

import cv2
import numpy as np

try:
    import requests
    from requests.auth import HTTPDigestAuth
    _HAS_REQUESTS = True
except ImportError:
    _HAS_REQUESTS = False

try:
    import openpyxl
    _HAS_OPENPYXL = True
except ImportError:
    _HAS_OPENPYXL = False

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QLineEdit, QPushButton, QToolButton,
    QSplitter, QTextEdit, QProgressBar, QGroupBox,
    QSizePolicy, QFileDialog, QSpacerItem, QMessageBox,
    QFrame,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QMutex, QMutexLocker
from PyQt5.QtGui import QImage, QPixmap, QTextCursor


# ═══════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════

SCAN_PORTS   = [554, 80, 8080, 8554]
SCAN_TIMEOUT = 0.5          # seconds per host:port probe
CAPTURE_DIR  = "captured_faces"

# Common RTSP path suffixes tried in order
RTSP_PATHS = [
    "/stream1",
    "/h264",
    "/live",
    "/live/main",
    "/live/ch0_0",
    "/cam/realmonitor?channel=1&subtype=0",
    "/videoMain",
    "/video1",
    "/Streaming/Channels/101",
    "/channel1",
    "/media/video1",
    "/0",
    "/1",
    "",
]

# ─────────────────────────────────────────────────────────
# ONVIF SOAP envelope for GetDeviceInformation.
#
# Design notes:
#   • Authentication is handled at the HTTP transport layer (HTTP Digest
#     Auth, RFC 2617).  We do NOT embed WS-Security username tokens in the
#     SOAP header because most consumer-grade cameras accept Digest Auth
#     without requiring WS-Security tokens.
#   • The service endpoint /onvif/device_service is mandated by the ONVIF
#     Core Specification 2.0 §5.2.
#   • SOAP 1.2 is used (application/soap+xml) per ONVIF requirements.
# ─────────────────────────────────────────────────────────
_ONVIF_GET_DEVICE_INFO_SOAP = """\
<?xml version="1.0" encoding="utf-8"?>
<soap:Envelope
    xmlns:soap="http://www.w3.org/2003/05/soap-envelope"
    xmlns:tds="http://www.onvif.org/ver10/device/wsdl">
  <soap:Body>
    <tds:GetDeviceInformation/>
  </soap:Body>
</soap:Envelope>"""


# ═══════════════════════════════════════════════════════════
#  Algorithm 1 — Image Quality Analyser
# ═══════════════════════════════════════════════════════════

class ImageQualityAnalyzer:
    """
    Computes a perceptual image-quality score (0–100) from a BGR frame.

    Three independent sub-scores are blended with fixed weights:

    ┌─────────────┬─────────────────────────────────────────────────────┐
    │ Sub-score   │ Method                                              │
    ├─────────────┼─────────────────────────────────────────────────────┤
    │ Sharpness   │ Variance of the Laplacian applied to the luma       │
    │  (60 %)     │ channel.  A blurry image → low variance → low score.│
    ├─────────────┼─────────────────────────────────────────────────────┤
    │ Brightness  │ Mean luma value.  Frames outside [50, 200] are      │
    │  (25 %)     │ penalised linearly (under- or over-exposed).        │
    ├─────────────┼─────────────────────────────────────────────────────┤
    │ Contrast    │ Standard deviation of the luma channel.  Flat /     │
    │  (15 %)     │ low-contrast frames score poorly.                   │
    └─────────────┴─────────────────────────────────────────────────────┘

    All three sub-scores are individually clamped to [0, 100] before
    blending, so the composite is also guaranteed to be in [0, 100].
    """

    # ── Calibration ──────────────────────────────────────
    # Laplacian variance considered "perfectly sharp" → sub-score 100.
    # Typical blurry webcam frames: < 50.  Sharp camera: 300–1 000+.
    SHARP_NORM   = 500.0

    BRIGHT_LOW   = 50     # luma ≤ this   → underexposed
    BRIGHT_HIGH  = 200    # luma ≥ this   → overexposed

    # Std-dev below this value → contrast sub-score 0.
    CONTRAST_MIN = 25.0

    # Blend weights (must sum to 1.0)
    W_SHARP    = 0.60
    W_BRIGHT   = 0.25
    W_CONTRAST = 0.15

    @classmethod
    def compute(cls, frame: np.ndarray) -> int:
        """Return image quality score 0–100 for the given BGR frame."""
        if frame is None or frame.size == 0:
            return 0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1 · Sharpness via Laplacian variance
        lap_var   = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharp     = min(100.0, (lap_var / cls.SHARP_NORM) * 100.0)

        # 2 · Brightness — penalise linearly outside [BRIGHT_LOW, BRIGHT_HIGH]
        mean_luma = float(gray.mean())
        if mean_luma < cls.BRIGHT_LOW:
            bright = (mean_luma / cls.BRIGHT_LOW) * 100.0
        elif mean_luma > cls.BRIGHT_HIGH:
            overshoot = (mean_luma - cls.BRIGHT_HIGH) / (255.0 - cls.BRIGHT_HIGH)
            bright    = max(0.0, 100.0 - overshoot * 100.0)
        else:
            bright = 100.0

        # 3 · Contrast via luma standard deviation
        contrast = min(100.0, (float(gray.std()) / cls.CONTRAST_MIN) * 100.0)

        score = cls.W_SHARP * sharp + cls.W_BRIGHT * bright + cls.W_CONTRAST * contrast
        return max(0, min(100, int(round(score))))


# ═══════════════════════════════════════════════════════════
#  Algorithm 2 — Face Recognition Quality Analyser
# ═══════════════════════════════════════════════════════════

class FaceRecognitionAnalyzer:
    """
    Estimates how "recognisable" a single detected face is (score 0–100).

    Four sub-scores are blended:

    ┌──────────────────┬─────────────────────────────────────────────────┐
    │ Sub-score        │ Method                                          │
    ├──────────────────┼─────────────────────────────────────────────────┤
    │ Size     (35 %)  │ Face-bbox area / frame area.  A larger face     │
    │                  │ relative to the frame is easier to recognise.   │
    ├──────────────────┼─────────────────────────────────────────────────┤
    │ Centering (25 %) │ Euclidean distance of the face centre from the  │
    │                  │ frame centre (normalised).  Off-axis faces are  │
    │                  │ penalised; centred faces are ideal.             │
    ├──────────────────┼─────────────────────────────────────────────────┤
    │ Aspect   (20 %)  │ h / w ratio of the detected bounding box.      │
    │                  │ Ideal ≈ 1.25 (slightly taller than wide).      │
    │                  │ Very wide or very tall detections score lower.  │
    ├──────────────────┼─────────────────────────────────────────────────┤
    │ Crop blur (20 %) │ Laplacian variance of the face-crop itself.     │
    │                  │ A blurry face crop lowers recognition confidence│
    └──────────────────┴─────────────────────────────────────────────────┘
    """

    # Face-bbox area / frame area at which size_score reaches 100
    MAX_FACE_RATIO  = 0.30
    IDEAL_ASPECT    = 1.25   # h / w
    CROP_SHARP_NORM = 300.0  # Laplacian variance → crop sharpness 100

    @classmethod
    def compute(
        cls,
        frame: np.ndarray,
        face_rect: Tuple[int, int, int, int],
    ) -> int:
        """
        Parameters
        ----------
        frame     : BGR frame (full resolution)
        face_rect : (x, y, w, h) from the Haar/DNN detector

        Returns
        -------
        int in [0, 100]
        """
        if frame is None or frame.size == 0:
            return 0

        fh, fw = frame.shape[:2]
        if fw == 0 or fh == 0:
            return 0

        x, y, w, h = face_rect

        # 1 · Size score
        area_ratio = (w * h) / (fw * fh)
        size_score = min(100.0, (area_ratio / cls.MAX_FACE_RATIO) * 100.0)

        # 2 · Centering score
        cx, cy   = x + w / 2, y + h / 2
        fcx, fcy = fw / 2, fh / 2
        max_dist = math.hypot(fcx, fcy)
        dist     = math.hypot(cx - fcx, cy - fcy)
        center_score = max(0.0, 100.0 - (dist / max_dist) * 100.0)

        # 3 · Aspect-ratio score — penalise deviation from IDEAL_ASPECT
        aspect       = h / w if w > 0 else 0.0
        aspect_score = max(0.0, 100.0 - abs(aspect - cls.IDEAL_ASPECT) * 80.0)

        # 4 · Face-crop sharpness
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw, x + w), min(fh, y + h)
        crop    = frame[y1:y2, x1:x2]
        if crop.size > 0:
            gray_crop   = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            crop_sharp  = min(
                100.0,
                cv2.Laplacian(gray_crop, cv2.CV_64F).var() / cls.CROP_SHARP_NORM * 100.0,
            )
        else:
            crop_sharp = 0.0

        score = (
            0.35 * size_score
            + 0.25 * center_score
            + 0.20 * aspect_score
            + 0.20 * crop_sharp
        )
        return max(0, min(100, int(round(score))))


# ═══════════════════════════════════════════════════════════
#  ONVIF / Network Utilities
# ═══════════════════════════════════════════════════════════

def _soap_field(xml: str, tag: str) -> str:
    """
    Extract the text content of a SOAP element regardless of namespace prefix.

    Example: <tds:SerialNumber>XYZ-123</tds:SerialNumber>  →  "XYZ-123"

    We intentionally avoid xml.etree.ElementTree here because the namespace
    prefixes differ across manufacturers (tds:, tt:, ns1:, …).  A greedy
    regex is safer and faster for this narrow use-case.
    """
    pattern = rf"<(?:\w+:)?{re.escape(tag)}[^>]*>(.*?)</(?:\w+:)?{re.escape(tag)}>"
    m = re.search(pattern, xml, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def fetch_onvif_device_info(
    ip: str,
    port: int,
    user: str,
    password: str,
    timeout: int = 5,
) -> Dict[str, str]:
    """
    Call ONVIF GetDeviceInformation via a raw SOAP/HTTP POST.

    Implementation notes
    ────────────────────
    • We deliberately avoid the onvif-zeep package to minimise dependencies.
      The same result is achievable with a plain HTTP POST whose body is a
      SOAP 1.2 envelope — the ONVIF spec does not mandate any particular
      SOAP toolkit.

    • ONVIF mandates HTTP Digest Auth (RFC 2617).  requests.auth.HTTPDigestAuth
      negotiates the nonce/response hash transparently.

    • The standard service URL is  http://<ip>:<port>/onvif/device_service
      per ONVIF Core Spec §5.2.  Ports 80 and 8080 are the most common;
      some cameras also listen on 2020 or 8000.

    Returns
    -------
    dict with keys: Manufacturer, Model, FirmwareVersion, SerialNumber,
    HardwareId.  Any field absent from the response is returned as "".
    An empty dict is returned if requests is unavailable or the call fails.
    """
    if not _HAS_REQUESTS:
        return {}

    url     = f"http://{ip}:{port}/onvif/device_service"
    headers = {
        "Content-Type": "application/soap+xml; charset=utf-8",
        # SOAPAction header required by ONVIF spec
        "SOAPAction": (
            '"http://www.onvif.org/ver10/device/wsdl/GetDeviceInformation"'
        ),
    }
    result: Dict[str, str] = {
        k: "" for k in
        ("Manufacturer", "Model", "FirmwareVersion", "SerialNumber", "HardwareId")
    }
    try:
        resp = requests.post(
            url,
            data=_ONVIF_GET_DEVICE_INFO_SOAP.encode("utf-8"),
            headers=headers,
            auth=HTTPDigestAuth(user, password),
            timeout=timeout,
        )
        if resp.status_code == 200:
            for key in result:
                result[key] = _soap_field(resp.text, key)
    except Exception:
        pass
    return result


def probe_rtsp(url: str, timeout_ms: int = 3000) -> bool:
    """Return True if the RTSP URL yields at least one readable frame."""
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms)
    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok = False
    if cap.isOpened():
        ret, _ = cap.read()
        ok = ret
    cap.release()
    return ok


def find_rtsp_url(ip: str, username: str, password: str) -> Optional[str]:
    """Try every entry in RTSP_PATHS; return the first working URL or None."""
    auth = f"{username}:{password}@" if username else ""
    for path in RTSP_PATHS:
        url = f"rtsp://{auth}{ip}:554{path}"
        if probe_rtsp(url):
            return url
    return None


# ═══════════════════════════════════════════════════════════
#  QThread Workers
# ═══════════════════════════════════════════════════════════

class PortScanWorker(QThread):
    """
    Scans <subnet>.1–254 for open camera ports (554 / 80 / 8080 / 8554).

    The first discovered IP is emitted immediately via camera_found so the
    rest of the pipeline (ONVIF query + RTSP probe) can start without waiting
    for the full scan to finish.
    """

    progress     = pyqtSignal(int, str)   # (percent 0–100, status text)
    camera_found = pyqtSignal(str)        # first discovered IP
    finished     = pyqtSignal(list)       # all discovered IPs
    log          = pyqtSignal(str)

    def __init__(self, subnet: str, username: str, password: str, parent=None):
        super().__init__(parent)
        self.subnet   = subnet
        self.username = username
        self.password = password
        self._stop          = False
        self._first_emitted = False

    def stop(self):
        self._stop = True

    def run(self):
        found: List[str] = []
        for i in range(1, 255):
            if self._stop:
                break
            ip  = f"{self.subnet}.{i}"
            pct = int((i / 254) * 100)
            self.progress.emit(pct, f"Đang quét {ip} …")
            for port in SCAN_PORTS:
                if self._port_open(ip, port):
                    self.log.emit(f"[SCAN] Cổng mở: {ip}:{port}")
                    if ip not in found:
                        found.append(ip)
                        if not self._first_emitted:
                            self._first_emitted = True
                            self.camera_found.emit(ip)
                    break

        self.progress.emit(100, f"Hoàn tất — {len(found)} thiết bị")
        self.finished.emit(found)

    @staticmethod
    def _port_open(ip: str, port: int) -> bool:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(SCAN_TIMEOUT)
            ok = s.connect_ex((ip, port)) == 0
            s.close()
            return ok
        except Exception:
            return False


class OnvifWorker(QThread):
    """
    Fetches ONVIF GetDeviceInformation in a background thread.

    Tries ports 80, 8080, 8000, 2020 in order; stops at the first success.
    If none succeed it emits an empty dict — the GUI handles this gracefully.
    """

    device_info_ready = pyqtSignal(dict)
    log               = pyqtSignal(str)

    def __init__(self, ip: str, username: str, password: str, parent=None):
        super().__init__(parent)
        self.ip       = ip
        self.username = username
        self.password = password

    def run(self):
        self.log.emit(f"[ONVIF] Đang truy vấn {self.ip} …")
        for port in (80, 8080, 8000, 2020):
            info = fetch_onvif_device_info(self.ip, port, self.username, self.password)
            if any(info.values()):
                self.log.emit(
                    f"[ONVIF] OK (port {port})  "
                    f"Serial: {info.get('SerialNumber', '—')}"
                )
                self.device_info_ready.emit(info)
                return
        self.log.emit(
            f"[ONVIF] {self.ip} không hỗ trợ ONVIF "
            f"hoặc thông tin xác thực không đúng."
        )
        self.device_info_ready.emit({})


class RtspProbeWorker(QThread):
    """
    Tries common RTSP paths for a given IP in a background thread.
    Emits rtsp_found(url) on success, rtsp_failed(ip) on failure.
    """

    rtsp_found  = pyqtSignal(str)   # working RTSP URL
    rtsp_failed = pyqtSignal(str)   # ip, no URL found
    log         = pyqtSignal(str)

    def __init__(self, ip: str, username: str, password: str, parent=None):
        super().__init__(parent)
        self.ip       = ip
        self.username = username
        self.password = password

    def run(self):
        self.log.emit(f"[RTSP] Thử các đường dẫn cho {self.ip} …")
        url = find_rtsp_url(self.ip, self.username, self.password)
        if url:
            self.log.emit(f"[RTSP] URL hoạt động: {url}")
            self.rtsp_found.emit(url)
        else:
            self.log.emit(f"[RTSP] Không tìm được URL cho {self.ip}")
            self.rtsp_failed.emit(self.ip)


class CameraStreamWorker(QThread):
    """
    Opens an RTSP stream, runs Haar-cascade face detection on every frame,
    and emits two signals per frame:

        frame_ready(QImage, face_rects, frame_w, frame_h)
            Annotated display image (green bounding boxes drawn on a copy).

        metrics_updated(quality, recognition, largest_face_w, largest_face_h)
            Results of ImageQualityAnalyzer and FaceRecognitionAnalyzer.

    The clean (un-annotated) frame is kept in _raw_frame under a QMutex so
    the main thread can safely grab a snapshot for high-res saving.
    """

    frame_ready     = pyqtSignal(QImage, list, int, int)
    metrics_updated = pyqtSignal(int, int, int, int)
    log             = pyqtSignal(str)
    error           = pyqtSignal(str)
    disconnected    = pyqtSignal()

    def __init__(self, rtsp_url: str, parent=None):
        super().__init__(parent)
        self.rtsp_url  = rtsp_url
        self._stop     = False
        self._mutex    = QMutex()
        self._raw_frame: Optional[np.ndarray] = None

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(cascade_path)

    def stop(self):
        with QMutexLocker(self._mutex):
            self._stop = True

    def get_raw_frame(self) -> Optional[np.ndarray]:
        """Thread-safe snapshot of the latest clean (un-annotated) frame."""
        with QMutexLocker(self._mutex):
            return self._raw_frame.copy() if self._raw_frame is not None else None

    def run(self):
        cap = self._open_capture()
        if cap is None:
            self.error.emit(f"Không thể kết nối: {self.rtsp_url}")
            return

        self.log.emit(f"[STREAM] Kết nối thành công: {self.rtsp_url}")
        failures = 0

        while True:
            with QMutexLocker(self._mutex):
                if self._stop:
                    break

            ret, frame = cap.read()
            if not ret:
                failures += 1
                if failures >= 30:
                    self.log.emit("[STREAM] Mất kết nối — đang thử lại …")
                    cap.release()
                    time.sleep(2)
                    cap = self._open_capture()
                    if cap is None:
                        self.error.emit("[STREAM] Không thể kết nối lại.")
                        self.disconnected.emit()
                        return
                    failures = 0
                continue

            failures = 0

            # Store the clean frame for later capture
            with QMutexLocker(self._mutex):
                self._raw_frame = frame.copy()

            # ── Face detection ──────────────────────────────────
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
            face_list: List[Tuple[int, ...]] = (
                [tuple(int(v) for v in f) for f in faces]
                if len(faces) > 0 else []
            )

            # ── Annotate a display copy only (original stays clean) ──
            display = frame.copy()
            for (fx, fy, fw, fh) in face_list:
                cv2.rectangle(display, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
                cv2.putText(
                    display, "Face",
                    (fx, max(0, fy - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
                )

            # ── Metrics ─────────────────────────────────────────
            quality     = ImageQualityAnalyzer.compute(frame)
            recognition = 0
            best_w = best_h = 0
            if face_list:
                best        = max(face_list, key=lambda f: f[2] * f[3])
                recognition = FaceRecognitionAnalyzer.compute(frame, best)
                best_w, best_h = best[2], best[3]

            self.metrics_updated.emit(quality, recognition, best_w, best_h)

            # ── Convert annotated frame to QImage ───────────────
            rgb  = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
            self.frame_ready.emit(qimg, face_list, w, h)

        cap.release()
        self.log.emit("[STREAM] Stream đã dừng.")

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
        if not cap.isOpened():
            cap.release()
            return None
        return cap


# ═══════════════════════════════════════════════════════════
#  UI Helpers
# ═══════════════════════════════════════════════════════════

class LogWidget(QTextEdit):
    """Auto-scrolling, read-only log panel with timestamps."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.document().setMaximumBlockCount(600)
        self.setStyleSheet(
            "QTextEdit {"
            "  background-color: #1A1A1A;"
            "  color: #B0B0B0;"
            "  border: 1px solid #3A3A3A;"
            "  border-radius: 4px;"
            "  font-family: Consolas, 'Courier New', monospace;"
            "  font-size: 11px;"
            "}"
        )

    def append_log(self, msg: str):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self.append(f"[{ts}]  {msg}")
        self.moveCursor(QTextCursor.End)


def _score_color(score: int) -> str:
    """CSS colour that reflects score quality: green ≥ 80, amber ≥ 60, red < 60."""
    if score >= 80:
        return "#4CAF50"
    if score >= 60:
        return "#FFC107"
    return "#F44336"


# ═══════════════════════════════════════════════════════════
#  Main Window
# ═══════════════════════════════════════════════════════════

class SuperCamWindow(QMainWindow):
    """Main application window."""

    # ── Colour palette ───────────────────────────────────
    C_BG     = "#2B2B2B"
    C_PANEL  = "#333333"
    C_BORDER = "#4A4A4A"
    C_TEXT   = "#F0F0F0"
    C_MUTED  = "#888888"
    C_ACCENT = "#7B68EE"   # medium-slate-blue

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Siêu camera hàng đầu Việt Nam - Công ty TNHH TQL")
        self.setMinimumSize(1200, 760)

        # ── Workers ──────────────────────────────────────
        self._scan_worker:   Optional[PortScanWorker]     = None
        self._onvif_worker:  Optional[OnvifWorker]        = None
        self._rtsp_worker:   Optional[RtspProbeWorker]    = None
        self._stream_worker: Optional[CameraStreamWorker] = None

        # ── State ────────────────────────────────────────
        self._last_faces:  List[Tuple] = []
        self._frame_size:  Tuple[int, int] = (0, 0)
        self._pending_capture: Optional[np.ndarray] = None

        # ── Student list state ────────────────────────────
        self._students: List[Dict] = []          # [{"stt":1, "name":"...", "id":"..."}]
        self._current_student_idx: int = -1

        # Dedicated face cascade for high-res capture (separate from stream)
        _cas = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._capture_cascade = cv2.CascadeClassifier(_cas)

        self._apply_stylesheet()
        self._build_ui()

    # ── Global stylesheet ─────────────────────────────────

    def _apply_stylesheet(self):
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background-color: {self.C_BG};
                color: {self.C_TEXT};
                font-family: "Segoe UI", "SF Pro Text", Arial, sans-serif;
                font-size: 13px;
            }}
            QGroupBox {{
                border: 1px solid {self.C_BORDER};
                border-radius: 6px;
                margin-top: 12px;
                padding: 10px 6px 6px 6px;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
                color: {self.C_MUTED};
                font-size: 11px;
                letter-spacing: 1px;
            }}
            QLineEdit {{
                background-color: #404040;
                color: {self.C_TEXT};
                border: 1px solid {self.C_BORDER};
                border-radius: 4px;
                padding: 4px 8px;
            }}
            QLineEdit:focus {{ border-color: {self.C_ACCENT}; }}
            QPushButton {{
                background-color: {self.C_ACCENT};
                color: #FFFFFF;
                border: none;
                border-radius: 5px;
                padding: 7px 18px;
                font-weight: bold;
            }}
            QPushButton:hover   {{ background-color: #9A8CF0; }}
            QPushButton:pressed {{ background-color: #5A50CC; }}
            QPushButton:disabled {{ background-color: #484848; color: #777; }}
            QToolButton {{
                background-color: #404040;
                color: {self.C_TEXT};
                border: 1px solid {self.C_BORDER};
                border-radius: 4px;
                padding: 3px 8px;
            }}
            QToolButton:hover {{ background-color: #505050; }}
            QProgressBar {{
                background-color: #303030;
                border: 1px solid {self.C_BORDER};
                border-radius: 4px;
                text-align: center;
                color: {self.C_TEXT};
                font-size: 10px;
            }}
            QProgressBar::chunk {{
                background-color: {self.C_ACCENT};
                border-radius: 3px;
            }}
            QScrollBar:vertical {{
                background: #2A2A2A; width: 8px; border-radius: 4px;
            }}
            QScrollBar::handle:vertical {{
                background: #555; border-radius: 4px; min-height: 20px;
            }}
            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {{ height: 0px; }}
        """)

    # ── UI Construction ───────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(4)
        splitter.setStyleSheet("QSplitter::handle { background: #444; }")
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setSizes([380, 820])

        root.addWidget(splitter)

    # ── Left Panel ────────────────────────────────────────

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(340)
        panel.setMaximumWidth(440)
        v = QVBoxLayout(panel)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        v.addWidget(self._build_scan_group())
        v.addWidget(self._build_device_info_group())
        v.addWidget(self._build_metrics_group())
        v.addWidget(self._build_save_group())
        v.addWidget(self._build_student_list_group())

        log_box = QGroupBox("Nhật ký hoạt động")
        lb = QVBoxLayout(log_box)
        self.log_widget = LogWidget()
        self.log_widget.setMinimumHeight(130)
        lb.addWidget(self.log_widget)
        v.addWidget(log_box, stretch=1)

        return panel

    def _build_scan_group(self) -> QGroupBox:
        box = QGroupBox("Kết nối Camera")
        g   = QGridLayout(box)
        g.setColumnStretch(1, 1)
        g.setVerticalSpacing(6)

        g.addWidget(QLabel("Subnet"), 0, 0)
        self.subnet_edit = QLineEdit("192.168.1")
        self.subnet_edit.setPlaceholderText("192.168.x")
        g.addWidget(self.subnet_edit, 0, 1)

        g.addWidget(QLabel("Tên đăng nhập"), 1, 0)
        self.user_edit = QLineEdit("admin")
        g.addWidget(self.user_edit, 1, 1)

        g.addWidget(QLabel("Mật khẩu"), 2, 0)
        self.pass_edit = QLineEdit()
        self.pass_edit.setEchoMode(QLineEdit.Password)
        self.pass_edit.setPlaceholderText("••••••••")
        g.addWidget(self.pass_edit, 2, 1)

        g.addWidget(QLabel("RTSP trực tiếp"), 3, 0)
        self.rtsp_edit = QLineEdit()
        self.rtsp_edit.setPlaceholderText("rtsp://user:pass@ip:554/…  (bỏ qua quét)")
        g.addWidget(self.rtsp_edit, 3, 1)

        self.scan_btn = QPushButton("Quét & Kết nối")
        self.scan_btn.clicked.connect(self._on_scan_clicked)
        g.addWidget(self.scan_btn, 4, 0, 1, 2)

        self.scan_progress = QProgressBar()
        self.scan_progress.setVisible(False)
        self.scan_progress.setFixedHeight(14)
        g.addWidget(self.scan_progress, 5, 0, 1, 2)

        return box

    def _build_device_info_group(self) -> QGroupBox:
        box = QGroupBox("Thông tin thiết bị")
        g   = QGridLayout(box)
        g.setColumnStretch(1, 1)
        g.setVerticalSpacing(5)

        key_style = f"color: {self.C_MUTED}; font-size: 12px;"
        val_style = f"color: {self.C_TEXT}; font-size: 13px;"

        def _row(label: str, attr: str, style: str = val_style):
            r = g.rowCount()
            k = QLabel(label)
            k.setStyleSheet(key_style)
            v = QLabel("—")
            v.setStyleSheet(style)
            v.setTextInteractionFlags(Qt.TextSelectableByMouse)
            g.addWidget(k, r, 0)
            g.addWidget(v, r, 1)
            setattr(self, attr, v)

        _row("IP",            "di_ip_lbl")
        _row("Nhà sản xuất",  "di_manufacturer_lbl")
        _row("Model",         "di_model_lbl")
        _row("Firmware",      "di_firmware_lbl")

        # P2P / Serial — highlighted in gold
        _row(
            "P2P / Serial",
            "di_serial_lbl",
            "color: #FFD700; font-size: 14px; font-weight: bold;",
        )

        return box

    def _build_metrics_group(self) -> QGroupBox:
        box = QGroupBox("Thông số khung hình hiện tại")
        g   = QGridLayout(box)
        g.setColumnStretch(1, 1)
        g.setVerticalSpacing(6)

        metric_base = "font-size: 14px; font-weight: bold;"
        self.quality_lbl     = QLabel("—")
        self.quality_lbl.setStyleSheet(metric_base)
        self.recognition_lbl = QLabel("—")
        self.recognition_lbl.setStyleSheet(metric_base)
        self.facesize_lbl    = QLabel("—")
        self.framesize_lbl   = QLabel("—")

        rows = [
            ("Chất lượng",           self.quality_lbl),
            ("Mức độ nhận dạng",     self.recognition_lbl),
            ("Kích thước khuôn mặt", self.facesize_lbl),
            ("Kích thước khung hình",self.framesize_lbl),
        ]
        for r, (lbl_text, widget) in enumerate(rows):
            lbl = QLabel(lbl_text)
            lbl.setStyleSheet(f"color: {self.C_MUTED}; font-size: 12px;")
            g.addWidget(lbl,    r, 0)
            g.addWidget(widget, r, 1)

        return box

    def _build_save_group(self) -> QGroupBox:
        box = QGroupBox("Lưu ảnh")
        g   = QGridLayout(box)
        g.setColumnStretch(1, 1)
        g.setVerticalSpacing(6)

        g.addWidget(QLabel("Thư mục"), 0, 0)
        pw = QWidget()
        ph = QHBoxLayout(pw)
        ph.setContentsMargins(0, 0, 0, 0)
        ph.setSpacing(4)
        self.save_path_edit = QLineEdit(os.path.abspath(CAPTURE_DIR))
        ph.addWidget(self.save_path_edit)
        browse_btn = QToolButton()
        browse_btn.setText("…")
        browse_btn.setFixedSize(28, 28)
        browse_btn.clicked.connect(self._browse_save_dir)
        ph.addWidget(browse_btn)
        g.addWidget(pw, 0, 1)

        g.addWidget(QLabel("Tên"), 1, 0)
        self.save_name_edit = QLineEdit()
        self.save_name_edit.setPlaceholderText("Nhập tên đối tượng …")
        g.addWidget(self.save_name_edit, 1, 1)

        bw = QWidget()
        bh = QHBoxLayout(bw)
        bh.setContentsMargins(0, 0, 0, 0)
        bh.setSpacing(8)
        self.capture_btn = QPushButton("Chụp nhanh")
        self.capture_btn.setEnabled(False)
        self.capture_btn.clicked.connect(self._on_capture)
        self.save_btn = QPushButton("Lưu")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._on_save)
        bh.addWidget(self.capture_btn)
        bh.addWidget(self.save_btn)
        bh.addStretch()
        g.addWidget(bw, 2, 0, 1, 2)

        note = QLabel("Khuyến nghị: kích thước > 280×280, chất lượng > 80")
        note.setStyleSheet(
            f"color: {self.C_MUTED}; font-size: 11px; font-style: italic;"
        )
        note.setWordWrap(True)
        g.addWidget(note, 3, 0, 1, 2)

        return box

    def _build_student_list_group(self) -> QGroupBox:
        box = QGroupBox("Danh sách học sinh")
        v = QVBoxLayout(box)
        v.setSpacing(6)

        # Import button row
        top_row = QHBoxLayout()
        self.import_excel_btn = QPushButton("Nhập Excel …")
        self.import_excel_btn.clicked.connect(self._import_student_excel)
        self.student_count_lbl = QLabel("Chưa tải danh sách")
        self.student_count_lbl.setStyleSheet(
            f"color: {self.C_MUTED}; font-size: 12px;"
        )
        top_row.addWidget(self.import_excel_btn)
        top_row.addWidget(self.student_count_lbl, stretch=1)
        v.addLayout(top_row)

        # Divider
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet(f"color: {self.C_BORDER};")
        v.addWidget(line)

        # Current student display
        self.student_index_lbl = QLabel("— / —")
        self.student_index_lbl.setAlignment(Qt.AlignCenter)
        self.student_index_lbl.setStyleSheet(
            f"color: {self.C_MUTED}; font-size: 12px;"
        )
        v.addWidget(self.student_index_lbl)

        self.student_name_lbl = QLabel("—")
        self.student_name_lbl.setAlignment(Qt.AlignCenter)
        self.student_name_lbl.setWordWrap(True)
        self.student_name_lbl.setStyleSheet(
            "color: #FFFFFF; font-size: 18px; font-weight: bold;"
            "padding: 6px 4px;"
        )
        v.addWidget(self.student_name_lbl)

        self.student_id_lbl = QLabel("—")
        self.student_id_lbl.setAlignment(Qt.AlignCenter)
        self.student_id_lbl.setStyleSheet(
            "color: #FFD700; font-size: 13px; font-weight: bold;"
        )
        v.addWidget(self.student_id_lbl)

        # Action buttons
        btn_row = QHBoxLayout()
        self.skip_student_btn = QPushButton("Bỏ qua →")
        self.skip_student_btn.setEnabled(False)
        self.skip_student_btn.setStyleSheet(
            "QPushButton { background-color: #666; color: #FFF;"
            "  border-radius: 5px; padding: 7px 14px; font-weight: bold; }"
            "QPushButton:hover { background-color: #888; }"
            "QPushButton:pressed { background-color: #444; }"
            "QPushButton:disabled { background-color: #484848; color: #777; }"
        )
        self.skip_student_btn.clicked.connect(self._skip_student)

        self.capture_student_btn = QPushButton("Chụp & Tiếp →")
        self.capture_student_btn.setEnabled(False)
        self.capture_student_btn.setStyleSheet(
            "QPushButton { background-color: #2E7D32; color: #FFF;"
            "  border-radius: 5px; padding: 7px 14px; font-weight: bold; }"
            "QPushButton:hover { background-color: #388E3C; }"
            "QPushButton:pressed { background-color: #1B5E20; }"
            "QPushButton:disabled { background-color: #484848; color: #777; }"
        )
        self.capture_student_btn.clicked.connect(self._capture_student)

        btn_row.addWidget(self.skip_student_btn)
        btn_row.addWidget(self.capture_student_btn)
        v.addLayout(btn_row)

        return box

    # ── Right Panel ───────────────────────────────────────

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        v = QVBoxLayout(panel)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        # ── Live video feed (65 %) ────────────────────────
        video_box = QGroupBox("Luồng camera trực tiếp  (phát hiện khuôn mặt)")
        vb = QVBoxLayout(video_box)
        self.video_lbl = QLabel("Chưa có luồng camera")
        self.video_lbl.setAlignment(Qt.AlignCenter)
        self.video_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_lbl.setMinimumSize(640, 360)
        self.video_lbl.setStyleSheet(
            "QLabel {"
            "  border: 2px solid #7B68EE;"
            "  border-radius: 6px;"
            "  background-color: #111111;"
            "  color: #444444;"
            "  font-size: 16px;"
            "}"
        )
        vb.addWidget(self.video_lbl)
        v.addWidget(video_box, stretch=65)

        # ── Capture preview (35 %) ────────────────────────
        preview_box = QGroupBox("Khuôn mặt được chụp  (ảnh sạch, không bounding box)")
        pb = QHBoxLayout(preview_box)
        pb.setSpacing(12)

        self.preview_lbl = QLabel("Chưa có ảnh")
        self.preview_lbl.setAlignment(Qt.AlignCenter)
        self.preview_lbl.setFixedSize(210, 210)
        self.preview_lbl.setStyleSheet(
            "QLabel {"
            "  border: 2px solid #4285F4;"
            "  border-radius: 6px;"
            "  background-color: #141414;"
            "  color: #444;"
            "}"
        )
        pb.addWidget(self.preview_lbl)

        self.capture_info_lbl = QLabel(
            "Nhấn  \"Chụp nhanh\"  để xem trước.\n"
            "Nhấn  \"Lưu\"  để ghi ra đĩa (full 1080p\n"
            "kèm file crop khuôn mặt)."
        )
        self.capture_info_lbl.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.capture_info_lbl.setStyleSheet(
            f"color: {self.C_MUTED}; font-size: 12px; padding: 4px;"
        )
        self.capture_info_lbl.setWordWrap(True)
        pb.addWidget(self.capture_info_lbl, stretch=1)

        v.addWidget(preview_box, stretch=35)
        return panel

    # ── Slots ─────────────────────────────────────────────

    def _log(self, msg: str):
        self.log_widget.append_log(msg)

    # ── Scan / Connect ─────────────────────────────────

    def _on_scan_clicked(self):
        rtsp_direct = self.rtsp_edit.text().strip()
        if rtsp_direct:
            self._log(f"[MANUAL] Kết nối trực tiếp: {rtsp_direct}")
            self._start_stream(rtsp_direct)
            return

        subnet = self.subnet_edit.text().strip()
        if not subnet:
            self._log("[LỖI] Vui lòng nhập subnet (VD: 192.168.1).")
            return

        self._stop_all_workers()
        self.scan_btn.setEnabled(False)
        self.scan_progress.setVisible(True)
        self.scan_progress.setValue(0)

        self._scan_worker = PortScanWorker(
            subnet,
            self.user_edit.text().strip(),
            self.pass_edit.text(),
        )
        self._scan_worker.progress.connect(self._on_scan_progress)
        self._scan_worker.camera_found.connect(self._on_camera_found)
        self._scan_worker.finished.connect(self._on_scan_finished)
        self._scan_worker.log.connect(self._log)
        self._scan_worker.start()

    def _on_scan_progress(self, pct: int, msg: str):
        self.scan_progress.setValue(pct)
        self.scan_progress.setFormat(msg)

    def _on_camera_found(self, ip: str):
        self._log(f"[SCAN] Camera đầu tiên: {ip}")
        self.di_ip_lbl.setText(ip)

        user = self.user_edit.text().strip()
        pwd  = self.pass_edit.text()

        # ONVIF query — runs in parallel with RTSP probe
        self._onvif_worker = OnvifWorker(ip, user, pwd)
        self._onvif_worker.device_info_ready.connect(self._on_device_info)
        self._onvif_worker.log.connect(self._log)
        self._onvif_worker.start()

        # RTSP probe
        self._rtsp_worker = RtspProbeWorker(ip, user, pwd)
        self._rtsp_worker.rtsp_found.connect(self._start_stream)
        self._rtsp_worker.rtsp_failed.connect(
            lambda _ip: self._log(f"[RTSP] Không tìm thấy URL cho {_ip}")
        )
        self._rtsp_worker.log.connect(self._log)
        self._rtsp_worker.start()

    def _on_scan_finished(self, found: list):
        self.scan_btn.setEnabled(True)
        self.scan_progress.setVisible(False)
        summary = ", ".join(found) if found else "không có"
        self._log(f"[SCAN] Hoàn tất — {len(found)} thiết bị: {summary}")

    # ── Device info ────────────────────────────────────

    def _on_device_info(self, info: dict):
        self.di_manufacturer_lbl.setText(info.get("Manufacturer") or "—")
        self.di_model_lbl.setText(info.get("Model") or "—")
        self.di_firmware_lbl.setText(info.get("FirmwareVersion") or "—")
        serial = (
            info.get("SerialNumber")
            or info.get("HardwareId")
            or "—"
        )
        self.di_serial_lbl.setText(serial)

    # ── Streaming ──────────────────────────────────────

    def _start_stream(self, rtsp_url: str):
        if self._stream_worker and self._stream_worker.isRunning():
            self._stream_worker.stop()
            self._stream_worker.wait(3000)

        self._stream_worker = CameraStreamWorker(rtsp_url)
        self._stream_worker.frame_ready.connect(self._on_frame)
        self._stream_worker.metrics_updated.connect(self._on_metrics)
        self._stream_worker.log.connect(self._log)
        self._stream_worker.error.connect(self._log)
        self._stream_worker.start()

        self.capture_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        # Re-evaluate student capture button
        if self._students and 0 <= self._current_student_idx < len(self._students):
            self.capture_student_btn.setEnabled(True)

    def _on_frame(self, qimg: QImage, faces: list, fw: int, fh: int):
        self._last_faces = faces
        self._frame_size = (fw, fh)
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.video_lbl.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.video_lbl.setPixmap(pixmap)

    def _on_metrics(self, quality: int, recognition: int, fw: int, fh: int):
        self.quality_lbl.setStyleSheet(
            f"font-size: 14px; font-weight: bold; color: {_score_color(quality)};"
        )
        self.quality_lbl.setText(str(quality))

        self.recognition_lbl.setStyleSheet(
            f"font-size: 14px; font-weight: bold; color: {_score_color(recognition)};"
        )
        self.recognition_lbl.setText(str(recognition) if recognition > 0 else "—")

        self.facesize_lbl.setText(f"{fw}×{fh}" if fw > 0 else "—")
        if self._frame_size[0] > 0:
            self.framesize_lbl.setText(
                f"{self._frame_size[0]}×{self._frame_size[1]}"
            )

    # ── Capture / Save ─────────────────────────────────

    def _on_capture(self):
        self._do_capture(save=False)

    def _on_save(self):
        self._do_capture(save=True)

    def _do_capture(self, save: bool):
        if self._stream_worker is None:
            return

        raw = self._stream_worker.get_raw_frame()
        if raw is None:
            self._log("[CAPTURE] Chưa nhận được frame từ camera.")
            return

        # Upscale clean frame to 1920×1080
        frame_1080 = cv2.resize(raw, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)

        # Detect faces in the high-res frame for an accurate crop
        gray  = cv2.cvtColor(frame_1080, cv2.COLOR_BGR2GRAY)
        faces = self._capture_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100)
        )

        ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        name = self.save_name_edit.text().strip().replace(" ", "_") or "person"
        save_dir = self.save_path_edit.text().strip() or CAPTURE_DIR
        os.makedirs(save_dir, exist_ok=True)

        face_crop  = None
        crop_info  = "Không phát hiện được khuôn mặt trong frame."
        face_quality = face_recog = 0

        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            pad = int(max(fw, fh) * 0.25)
            x1  = max(0, fx - pad)
            y1  = max(0, fy - pad)
            x2  = min(1920, fx + fw + pad)
            y2  = min(1080, fy + fh + pad)
            face_crop    = frame_1080[y1:y2, x1:x2]
            face_quality = ImageQualityAnalyzer.compute(face_crop)
            face_recog   = FaceRecognitionAnalyzer.compute(
                frame_1080, (fx, fy, fw, fh)
            )
            crop_info = (
                f"Khuôn mặt: {fw}×{fh} px\n"
                f"Vị trí: ({fx}, {fy})\n"
                f"Chất lượng: {face_quality}\n"
                f"Mức nhận dạng: {face_recog}\n"
            )

        preview_frame = face_crop if (face_crop is not None and face_crop.size > 0) else frame_1080
        self._show_preview(preview_frame, crop_info)

        if save:
            full_path = os.path.join(save_dir, f"{name}_{ts}_1080p.jpg")
            cv2.imwrite(full_path, frame_1080, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self._log(f"[LƯU] Full 1080p → {full_path}")

            if face_crop is not None and face_crop.size > 0:
                crop_path = os.path.join(save_dir, f"{name}_{ts}_face.jpg")
                cv2.imwrite(crop_path, face_crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                self._log(f"[LƯU] Face crop → {crop_path}")
        else:
            self._log("[CAPTURE] Xem trước đã cập nhật.")

    def _show_preview(self, frame: np.ndarray, info: str = ""):
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.preview_lbl.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.preview_lbl.setPixmap(pixmap)
        if info:
            self.capture_info_lbl.setText(info)

    # ── Student list handlers ──────────────────────────

    def _import_student_excel(self):
        if not _HAS_OPENPYXL:
            QMessageBox.warning(
                self, "Thiếu thư viện",
                "Cần cài thư viện openpyxl:\n\n    pip install openpyxl\n\nSau đó khởi động lại ứng dụng.",
            )
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn file Excel danh sách học sinh",
            "", "Excel files (*.xlsx *.xls *.xlsm)",
        )
        if not path:
            return

        try:
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            ws = wb.active
            students: List[Dict] = []
            for row in ws.iter_rows(values_only=True):
                if not any(row):
                    continue
                stt_val, name_val, id_val = (
                    row[0] if len(row) > 0 else None,
                    row[1] if len(row) > 1 else None,
                    row[2] if len(row) > 2 else None,
                )
                # Skip header row
                if str(stt_val).strip().lower() in ("stt", "số thứ tự", "tt", "#"):
                    continue
                # Skip rows missing name or id
                name_str = str(name_val).strip() if name_val is not None else ""
                id_str   = str(id_val).strip()   if id_val   is not None else ""
                if not name_str or not id_str or name_str == "None" or id_str == "None":
                    continue
                try:
                    stt = int(str(stt_val).strip())
                except (ValueError, TypeError):
                    stt = len(students) + 1
                students.append({"stt": stt, "name": name_str, "id": id_str})
            wb.close()
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi đọc file", str(exc))
            return

        if not students:
            QMessageBox.warning(
                self, "Danh sách trống",
                "Không tìm thấy dữ liệu học sinh trong file.\n\n"
                "File cần có 3 cột: STT | Họ và tên | Mã học sinh",
            )
            return

        self._students = students
        self._current_student_idx = 0
        self.student_count_lbl.setText(f"{len(students)} học sinh")
        self._load_student_at_index(0)
        self._log(f"[EXCEL] Đã tải {len(students)} học sinh từ {os.path.basename(path)}")

    def _load_student_at_index(self, idx: int):
        if idx < 0 or idx >= len(self._students):
            # All students done
            self.student_index_lbl.setText("✓  Hoàn tất")
            self.student_name_lbl.setText("Đã chụp xong tất cả!")
            self.student_name_lbl.setStyleSheet(
                "color: #4CAF50; font-size: 16px; font-weight: bold; padding: 6px 4px;"
            )
            self.student_id_lbl.setText("")
            self.skip_student_btn.setEnabled(False)
            self.capture_student_btn.setEnabled(False)
            self.save_name_edit.clear()
            self._log("[DANH SÁCH] Đã hoàn tất tất cả học sinh.")
            return

        s = self._students[idx]
        total = len(self._students)
        self.student_index_lbl.setText(f"{idx + 1}  /  {total}")
        self.student_name_lbl.setText(s["name"])
        self.student_name_lbl.setStyleSheet(
            "color: #FFFFFF; font-size: 18px; font-weight: bold; padding: 6px 4px;"
        )
        self.student_id_lbl.setText(f"Mã HS: {s['id']}")
        # Auto-fill the save name field
        safe_name = s["name"].replace(" ", "_")
        self.save_name_edit.setText(f"{s['id']}_{safe_name}")

        # Enable action buttons only when stream is active
        stream_active = (
            self._stream_worker is not None
            and self._stream_worker.isRunning()
        )
        self.skip_student_btn.setEnabled(True)
        self.capture_student_btn.setEnabled(stream_active)

    def _skip_student(self):
        if not self._students:
            return
        s = self._students[self._current_student_idx]
        self._log(
            f"[BỎ QUA] #{s['stt']}  {s['name']}  ({s['id']})"
        )
        self._current_student_idx += 1
        self._load_student_at_index(self._current_student_idx)

    def _capture_student(self):
        if not self._students or self._current_student_idx < 0:
            return
        s = self._students[self._current_student_idx]
        self._log(
            f"[CHỤP] #{s['stt']}  {s['name']}  ({s['id']})"
        )
        # Reuse existing save logic (save=True) with name already set
        self._do_capture(save=True)
        # Advance to next student
        self._current_student_idx += 1
        self._load_student_at_index(self._current_student_idx)

    def _browse_save_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu ảnh")
        if path:
            self.save_path_edit.setText(path)

    # ── Worker lifecycle ───────────────────────────────

    def _stop_all_workers(self):
        for w in (self._scan_worker, self._rtsp_worker,
                  self._onvif_worker, self._stream_worker):
            if w and w.isRunning():
                if hasattr(w, "stop"):
                    w.stop()
                else:
                    w.quit()
                w.wait(2000)

    def closeEvent(self, event):
        self._stop_all_workers()
        event.accept()


# ═══════════════════════════════════════════════════════════
#  Entry Point
# ═══════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = SuperCamWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
