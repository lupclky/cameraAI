import sys
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QLineEdit, QToolButton, QPushButton,
    QScrollArea, QSizePolicy, QFrame, QSpacerItem,
)
from PyQt5.QtGui import QPixmap, QPainter, QColor, QFont
from PyQt5.QtCore import Qt, QSize


# ──────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────

def make_placeholder_face(width: int, height: int, bg: str, label: str) -> QPixmap:
    """Generate a simple coloured rectangle with a centred label as a placeholder image."""
    pixmap = QPixmap(width, height)
    pixmap.fill(QColor(bg))
    painter = QPainter(pixmap)
    painter.setPen(QColor("#FFFFFF"))
    font = QFont("Arial", 10, QFont.Bold)
    painter.setFont(font)
    painter.drawText(pixmap.rect(), Qt.AlignCenter, label)
    painter.end()
    return pixmap


def make_video_placeholder(width: int, height: int) -> QPixmap:
    """Generate a dark placeholder for the video feed area."""
    pixmap = QPixmap(width, height)
    pixmap.fill(QColor("#1A1A1A"))
    painter = QPainter(pixmap)
    painter.setPen(QColor("#888888"))
    font = QFont("Arial", 18)
    painter.setFont(font)
    painter.drawText(pixmap.rect(), Qt.AlignCenter, "Live Video Feed")
    painter.end()
    return pixmap


# ──────────────────────────────────────────────
#  Thumbnail Widget
# ──────────────────────────────────────────────

class ThumbnailLabel(QLabel):
    """A fixed-size QLabel that shows a face thumbnail with optional selection border."""

    THUMB_SIZE = 150

    def __init__(self, pixmap: QPixmap, selected: bool = False, parent=None):
        super().__init__(parent)
        self.setFixedSize(self.THUMB_SIZE, self.THUMB_SIZE)
        self.setAlignment(Qt.AlignCenter)
        self.setPixmap(pixmap.scaled(
            self.THUMB_SIZE, self.THUMB_SIZE,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        ))
        self.setScaledContents(False)
        if selected:
            self.setStyleSheet(
                "border: 4px solid #4285F4;"
                "border-radius: 4px;"
                "background-color: #2C2C2C;"
            )
        else:
            self.setStyleSheet(
                "border: 2px solid #666666;"
                "border-radius: 4px;"
                "background-color: #2C2C2C;"
            )


# ──────────────────────────────────────────────
#  Main Window
# ──────────────────────────────────────────────

class FaceAcquisitionWindow(QMainWindow):
    """Main window for the Face Acquisition application."""

    # ── Palette ──────────────────────────────
    COLOR_BG           = "#3C3C3C"
    COLOR_PANEL        = "#4A4A4A"
    COLOR_INPUT_BG     = "#5A5A5A"
    COLOR_INPUT_BORDER = "#6A6A6A"
    COLOR_TEXT_PRIMARY = "#F0F0F0"
    COLOR_TEXT_MUTED   = "#AAAAAA"
    COLOR_ACCENT       = "#9B59B6"   # purple for video border
    COLOR_BTN_FG       = "#1E1E1E"

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Thu thập ảnh")
        self.setMinimumSize(960, 700)
        self._apply_global_stylesheet()
        self._build_ui()

    # ── Stylesheet ───────────────────────────

    def _apply_global_stylesheet(self):
        self.setStyleSheet(f"""
            QMainWindow {{
                background-color: {self.COLOR_BG};
            }}
            QWidget#centralWidget {{
                background-color: {self.COLOR_BG};
            }}
            QLabel {{
                color: {self.COLOR_TEXT_PRIMARY};
                font-size: 13px;
            }}
            QLineEdit {{
                background-color: {self.COLOR_INPUT_BG};
                color: {self.COLOR_TEXT_PRIMARY};
                border: 1px solid {self.COLOR_INPUT_BORDER};
                border-radius: 4px;
                padding: 4px 8px;
                font-size: 13px;
            }}
            QLineEdit:focus {{
                border: 1px solid #9B59B6;
            }}
            QToolButton {{
                background-color: {self.COLOR_INPUT_BG};
                color: {self.COLOR_TEXT_PRIMARY};
                border: 1px solid {self.COLOR_INPUT_BORDER};
                border-radius: 4px;
                padding: 4px 8px;
                font-size: 13px;
            }}
            QToolButton:hover {{
                background-color: #6A6A6A;
            }}
            QScrollArea {{
                background-color: {self.COLOR_PANEL};
                border: none;
            }}
            QScrollBar:horizontal {{
                background: #3C3C3C;
                height: 8px;
                border-radius: 4px;
            }}
            QScrollBar::handle:horizontal {{
                background: #7A7A7A;
                border-radius: 4px;
                min-width: 30px;
            }}
            QScrollBar::add-line:horizontal,
            QScrollBar::sub-line:horizontal {{
                width: 0px;
            }}
        """)

    # ── UI Construction ───────────────────────

    def _build_ui(self):
        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(10)

        # ── TOP PANEL (70%) ──────────────────
        top_panel = self._build_top_panel()
        root_layout.addWidget(top_panel, stretch=70)

        # ── SEPARATOR ────────────────────────
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setStyleSheet("color: #5A5A5A;")
        root_layout.addWidget(separator)

        # ── BOTTOM PANEL (30%) ───────────────
        bottom_panel = self._build_bottom_panel()
        root_layout.addWidget(bottom_panel, stretch=30)

    # ── Top Panel ────────────────────────────

    def _build_top_panel(self) -> QWidget:
        panel = QWidget()
        panel.setStyleSheet(f"background-color: {self.COLOR_PANEL}; border-radius: 6px;")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.setMinimumHeight(300)
        self.video_label.setStyleSheet(
            f"border: 2px solid {self.COLOR_ACCENT};"
            "border-radius: 6px;"
            f"background-color: #1A1A1A;"
        )
        # Placeholder video frame
        placeholder = make_video_placeholder(800, 400)
        self.video_label.setPixmap(placeholder)
        self.video_label.setScaledContents(True)

        layout.addWidget(self.video_label)
        return panel

    # ── Bottom Panel ─────────────────────────

    def _build_bottom_panel(self) -> QWidget:
        panel = QWidget()
        panel.setStyleSheet(f"background-color: {self.COLOR_PANEL}; border-radius: 6px;")

        h_layout = QHBoxLayout(panel)
        h_layout.setContentsMargins(8, 8, 8, 8)
        h_layout.setSpacing(12)

        # Left: thumbnail gallery (50% width)
        gallery = self._build_gallery()
        h_layout.addWidget(gallery, stretch=1)

        # Vertical divider
        divider = QFrame()
        divider.setFrameShape(QFrame.VLine)
        divider.setStyleSheet("color: #5A5A5A;")
        h_layout.addWidget(divider)

        # Right: control form (50% width)
        form = self._build_control_form()
        h_layout.addWidget(form, stretch=1)

        return panel

    # ── Gallery ──────────────────────────────

    def _build_gallery(self) -> QWidget:
        container = QWidget()
        v = QVBoxLayout(container)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)

        title = QLabel("Ảnh đã chụp")
        title.setStyleSheet(f"color: {self.COLOR_TEXT_MUTED}; font-size: 11px;")
        v.addWidget(title)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.setFixedHeight(175)
        scroll_area.setStyleSheet(
            f"background-color: #3C3C3C; border: 1px solid #5A5A5A; border-radius: 4px;"
        )

        thumb_container = QWidget()
        thumb_container.setStyleSheet("background-color: #3C3C3C;")
        thumb_layout = QHBoxLayout(thumb_container)
        thumb_layout.setContentsMargins(8, 8, 8, 8)
        thumb_layout.setSpacing(10)
        thumb_layout.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        # Dummy thumbnail data: (bg_colour, label_text, is_selected)
        dummies = [
            ("#5C4A7A", "Face 1", True),
            ("#3A5C4A", "Face 2", False),
            ("#4A3A5C", "Face 3", False),
        ]
        for bg, label_text, selected in dummies:
            pixmap = make_placeholder_face(150, 150, bg, label_text)
            thumb = ThumbnailLabel(pixmap, selected=selected)
            thumb_layout.addWidget(thumb)

        thumb_layout.addSpacerItem(
            QSpacerItem(20, 0, QSizePolicy.Expanding, QSizePolicy.Minimum)
        )

        scroll_area.setWidget(thumb_container)
        v.addWidget(scroll_area)
        return container

    # ── Control Form ─────────────────────────

    def _build_control_form(self) -> QWidget:
        container = QWidget()
        grid = QGridLayout(container)
        grid.setContentsMargins(4, 0, 4, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        lbl_style      = f"color: {self.COLOR_TEXT_PRIMARY}; font-size: 13px;"
        muted_style    = f"color: {self.COLOR_TEXT_MUTED};  font-size: 12px;"
        value_style    = f"color: #D0D0D0; font-size: 13px;"
        metric_style   = f"color: #B0E0FF; font-size: 13px; font-weight: bold;"
        note_style     = f"color: {self.COLOR_TEXT_MUTED}; font-size: 11px; font-style: italic;"

        row = 0

        # ── Row 0: Tên thiết bị ──────────────
        grid.addWidget(self._lbl("Tên thiết bị", lbl_style), row, 0)
        grid.addWidget(self._lbl("192.168.1.200", value_style), row, 1)
        row += 1

        # ── Row 1: Đường dẫn ─────────────────
        grid.addWidget(self._lbl("Đường dẫn", lbl_style), row, 0)
        path_widget = QWidget()
        path_h = QHBoxLayout(path_widget)
        path_h.setContentsMargins(0, 0, 0, 0)
        path_h.setSpacing(4)
        self.path_edit = QLineEdit("C:/Users/.../face_acq")
        path_h.addWidget(self.path_edit)
        browse_btn = QToolButton()
        browse_btn.setText("...")
        browse_btn.setFixedSize(QSize(28, 28))
        path_h.addWidget(browse_btn)
        grid.addWidget(path_widget, row, 1)
        row += 1

        # ── Row 2: Tên ───────────────────────
        grid.addWidget(self._lbl("Tên", lbl_style), row, 0)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Nhập tên...")
        grid.addWidget(self.name_edit, row, 1)
        row += 1

        # ── Row 3: Metrics (quality + recognition) ──
        metrics_widget = QWidget()
        metrics_h = QHBoxLayout(metrics_widget)
        metrics_h.setContentsMargins(0, 0, 0, 0)
        metrics_h.setSpacing(16)
        metrics_h.addWidget(self._lbl("Chất lượng: 89", metric_style))
        metrics_h.addWidget(self._lbl("Mức độ nhận dạng: 88", metric_style))
        metrics_h.addStretch()
        grid.addWidget(metrics_widget, row, 0, 1, 2)
        row += 1

        # ── Row 4: Kích thước ─────────────────
        grid.addWidget(self._lbl("Kích thước: 512x448", value_style), row, 0, 1, 2)
        row += 1

        # ── Row 5: Action buttons ─────────────
        btn_widget = QWidget()
        btn_h = QHBoxLayout(btn_widget)
        btn_h.setContentsMargins(0, 0, 0, 0)
        btn_h.setSpacing(10)

        btn_capture = QPushButton("Chụp nhanh")
        btn_save    = QPushButton("Lưu")
        btn_style = (
            "QPushButton {"
            "  background-color: #F0F0F0;"
            f"  color: {self.COLOR_BTN_FG};"
            "  border: none;"
            "  border-radius: 5px;"
            "  padding: 7px 20px;"
            "  font-size: 13px;"
            "  font-weight: bold;"
            "}"
            "QPushButton:hover {"
            "  background-color: #FFFFFF;"
            "}"
            "QPushButton:pressed {"
            "  background-color: #CCCCCC;"
            "}"
        )
        btn_capture.setStyleSheet(btn_style)
        btn_save.setStyleSheet(btn_style)
        btn_h.addWidget(btn_capture)
        btn_h.addWidget(btn_save)
        btn_h.addStretch()
        grid.addWidget(btn_widget, row, 0, 1, 2)
        row += 1

        # ── Row 6: Recommendation note ────────
        note = self._lbl(
            "Khuyến nghị kích thước > 280x280, chất lượng > 80",
            note_style,
        )
        note.setWordWrap(True)
        grid.addWidget(note, row, 0, 1, 2)
        row += 1

        # Push rows to top
        grid.setRowStretch(row, 1)

        return container

    # ── Utility ──────────────────────────────

    @staticmethod
    def _lbl(text: str, style: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet(style)
        return label


# ──────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = FaceAcquisitionWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
