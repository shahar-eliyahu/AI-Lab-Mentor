"""Main desktop window: live video on the left, information panel on the right."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.performance import FpsMeter
from src.pipeline import DetectionSettings
from src.ui.detection_worker import DetectionWorker, FrameUpdate


STOP_TIMEOUT_MS = 3000  # how long closing the window waits for the worker
NO_VALUE = "—"

# Detection modes: interface text and the value used in configs/detection.yaml.
DETECTION_MODES = (("Full Frame", "full_frame"), ("Scan Zone", "scan_zone"))

# Width of the information panel; the user can drag the splitter between these limits.
PANEL_DEFAULT_WIDTH = 440
PANEL_MIN_WIDTH = 360
PANEL_MAX_WIDTH = 720
TABLE_ROW_HEIGHT = 34

STATUS_COLORS = {
    "Idle": "#9aa4b2",
    "Starting": "#fbbf24",
    "Warming up": "#fbbf24",
    "Opening camera": "#fbbf24",
    "Opening": "#fbbf24",
    "Running": "#4ade80",
    "Open": "#4ade80",
    "Stopping": "#fbbf24",
    "Stopped": "#9aa4b2",
    "Closed": "#9aa4b2",
    "Error": "#f87171",
}

DARK_STYLE = """
QWidget { background-color: #0f1115; color: #e6e8eb; font-size: 15px; }
QScrollArea, QScrollArea > QWidget > QWidget { background-color: transparent; border: none; }
QGroupBox {
    border: 1px solid #262b33; border-radius: 8px; margin-top: 14px; padding: 8px 12px 8px 12px;
    background-color: #161a20; font-size: 14px; font-weight: 600;
}
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; color: #9aa4b2; }
QGroupBox QLabel { background-color: transparent; font-weight: 400; }
QLabel#videoView { background-color: #08090b; border: 1px solid #262b33; border-radius: 8px; color: #6b7480; }
QLabel#metric { font-size: 17px; font-weight: 600; }
QFrame#metricTile { background-color: #0f1115; border: 1px solid #262b33; border-radius: 8px; }
QLabel#metricCaption { color: #9aa4b2; font-size: 13px; }
QLabel#metricValue { font-size: 28px; font-weight: 700; color: #f3f4f6; }
QLabel#errorLabel { color: #f87171; }
QPushButton {
    background-color: #2563eb; color: white; border: none; border-radius: 6px;
    padding: 10px 18px; font-size: 15px; font-weight: 600;
}
QPushButton:hover { background-color: #1d4ed8; }
QPushButton#stopButton { background-color: #dc2626; }
QPushButton#stopButton:hover { background-color: #b91c1c; }
QPushButton:disabled { background-color: #262b33; color: #6b7480; }
QComboBox {
    background-color: #1c2128; border: 1px solid #2f3640; border-radius: 6px; padding: 6px 10px;
}
QComboBox:hover { border-color: #2563eb; }
QComboBox QAbstractItemView {
    background-color: #1c2128; border: 1px solid #2f3640;
    selection-background-color: #2563eb; outline: none;
}
QSplitter::handle { background-color: #1c2128; border-radius: 3px; }
QSplitter::handle:hover { background-color: #2563eb; }
QTableWidget {
    background-color: #0f1115; alternate-background-color: #151920; border: 1px solid #262b33;
    border-radius: 6px; font-size: 15px;
}
QTableWidget::item { padding: 0 10px; border: none; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #2f3640; border-radius: 3px; min-height: 24px; }
QScrollBar::handle:vertical:hover { background: #3b4450; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QHeaderView::section {
    background-color: #1c2128; color: #9aa4b2; border: none; padding: 8px 10px;
    font-size: 13px; font-weight: 600;
}
"""


def format_number(value: float | None, unit: str = "", decimals: int = 1) -> str:
    """Format a measurement, or a dash when it is not available yet."""

    if value is None:
        return NO_VALUE

    text = f"{value:.{decimals}f}"
    return f"{text} {unit}" if unit else text


class VideoView(QLabel):
    """Shows the latest frame, scaled to the widget while keeping the aspect ratio."""

    def __init__(self):
        super().__init__("Press Start to open the camera")
        self.setObjectName("videoView")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Ignored lets the window shrink below the frame size; the frame is scaled instead.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(320, 240)
        self._pixmap = None

    def set_frame(self, image: QImage) -> None:
        self._pixmap = QPixmap.fromImage(image)
        self._show_scaled()

    def has_frame(self) -> bool:
        return self._pixmap is not None

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._show_scaled()

    def _show_scaled(self) -> None:
        if self._pixmap is None:
            return

        scaled = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)


class MainWindow(QMainWindow):
    """Starts and stops one DetectionWorker and shows what it sends."""

    def __init__(self, model, settings: DetectionSettings, parent=None):
        super().__init__(parent)
        self._model = model
        self._settings = settings
        self._worker = None
        self._stop_requested = False
        self._close_requested = False
        self._had_error = False
        self._display_fps = FpsMeter()

        self.setWindowTitle("AI-Lab-Mentor")
        self.setStyleSheet(DARK_STYLE)
        self.resize(1280, 760)
        self.setMinimumSize(820, 520)

        self._build_layout()
        self._set_status("Idle", "Closed")
        self._update_buttons()

    # ---------- layout ----------

    def _build_layout(self) -> None:
        self.video_view = VideoView()

        side_panel = QWidget()
        panel_layout = QVBoxLayout(side_panel)
        panel_layout.setContentsMargins(0, 0, 4, 0)
        panel_layout.setSpacing(6)
        panel_layout.addLayout(self._build_buttons())
        panel_layout.addWidget(self._build_mode_group())
        panel_layout.addWidget(self._build_model_group())
        panel_layout.addWidget(self._build_status_group())
        panel_layout.addWidget(self._build_performance_group())
        panel_layout.addWidget(self._build_detections_group(), stretch=1)

        # The panel scrolls vertically when the window is too short for it.
        self.side_panel = QScrollArea()
        self.side_panel.setWidget(side_panel)
        self.side_panel.setWidgetResizable(True)
        self.side_panel.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.side_panel.setMinimumWidth(PANEL_MIN_WIDTH)
        self.side_panel.setMaximumWidth(PANEL_MAX_WIDTH)

        # Dragging the handle moves width between the video and the panel.
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.video_view)
        self.splitter.addWidget(self.side_panel)
        self.splitter.setHandleWidth(6)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setStretchFactor(0, 1)  # extra window width goes to the video
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setSizes([self.width() - PANEL_DEFAULT_WIDTH, PANEL_DEFAULT_WIDTH])

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(self.splitter)
        self.setCentralWidget(central)

    def _build_buttons(self) -> QHBoxLayout:
        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("stopButton")
        self.start_button.clicked.connect(self.start_detection)
        self.stop_button.clicked.connect(self.stop_detection)

        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        return buttons

    def _build_mode_group(self) -> QGroupBox:
        group = QGroupBox("Detection mode")
        layout = QVBoxLayout(group)

        self.mode_selector = QComboBox()
        for text, value in DETECTION_MODES:
            self.mode_selector.addItem(text, value)
        self.mode_selector.setCurrentIndex(self.mode_selector.findData(self._settings.detection_mode))
        # Connected after the start-up mode is set: it can be switched at any time, also while running.
        self.mode_selector.currentIndexChanged.connect(self._on_mode_changed)

        layout.addWidget(self.mode_selector)
        return group

    def _build_model_group(self) -> QGroupBox:
        group = QGroupBox("Model")
        form = QFormLayout(group)
        self.model_id_label = QLabel(self._settings.model_id)
        self.device_label = QLabel(self._settings.device)
        self.confidence_label = QLabel(f"{self._settings.confidence:.3f}")
        self.image_size_label = QLabel(f"{self._settings.image_size} px")
        form.addRow("Model ID", self.model_id_label)
        form.addRow("Device", self.device_label)
        form.addRow("Confidence threshold", self.confidence_label)
        form.addRow("Image size", self.image_size_label)
        return group

    def _build_status_group(self) -> QGroupBox:
        group = QGroupBox("Status")
        form = QFormLayout(group)
        self.system_status_label = QLabel()
        self.camera_status_label = QLabel()
        self.error_label = QLabel()
        self.error_label.setObjectName("errorLabel")
        self.error_label.setWordWrap(True)
        self.error_label.hide()
        form.addRow("System", self.system_status_label)
        form.addRow("Camera", self.camera_status_label)
        form.addRow(self.error_label)
        return group

    def _build_performance_group(self) -> QGroupBox:
        group = QGroupBox("Performance")
        grid = QGridLayout(group)
        grid.setSpacing(8)
        self.processing_fps_label = self._add_metric_tile(grid, 0, 0, "Processing FPS")
        self.display_fps_label = self._add_metric_tile(grid, 0, 1, "Display FPS")
        self.inference_label = self._add_metric_tile(grid, 1, 0, "Inference latency")
        self.frame_time_label = self._add_metric_tile(grid, 1, 1, "Frame time")
        return group

    @staticmethod
    def _add_metric_tile(grid: QGridLayout, row: int, column: int, caption: str) -> QLabel:
        """A small card with a caption and a large value; returns the value label."""

        tile = QFrame()
        tile.setObjectName("metricTile")
        tile_layout = QVBoxLayout(tile)
        tile_layout.setContentsMargins(12, 6, 12, 6)
        tile_layout.setSpacing(0)

        caption_label = QLabel(caption)
        caption_label.setObjectName("metricCaption")
        value_label = QLabel(NO_VALUE)
        value_label.setObjectName("metricValue")

        tile_layout.addWidget(caption_label)
        tile_layout.addWidget(value_label)
        grid.addWidget(tile, row, column)
        return value_label

    def _build_detections_group(self) -> QGroupBox:
        group = QGroupBox("Detections")
        layout = QVBoxLayout(group)
        self.detection_count_label = self._metric_label()

        self.detections_table = QTableWidget(0, 2)
        self.detections_table.setHorizontalHeaderLabels(["Component", "Confidence"])
        self.detections_table.verticalHeader().hide()
        self.detections_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.detections_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.detections_table.setAlternatingRowColors(True)
        self.detections_table.setShowGrid(False)
        self.detections_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.detections_table.setWordWrap(False)
        self.detections_table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.detections_table.verticalHeader().setDefaultSectionSize(TABLE_ROW_HEIGHT)
        header = self.detections_table.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        # The confidence header is right-aligned, like its values.
        self.detections_table.horizontalHeaderItem(1).setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        count_row = QFormLayout()
        count_row.addRow("Components in frame", self.detection_count_label)
        layout.addLayout(count_row)
        layout.addWidget(self.detections_table)
        return group

    @staticmethod
    def _metric_label() -> QLabel:
        label = QLabel(NO_VALUE)
        label.setObjectName("metric")
        return label

    # ---------- state ----------

    def scan_zone_selected(self) -> bool:
        return self.mode_selector.currentData() == "scan_zone"

    def is_running(self) -> bool:
        return self._worker is not None

    def _update_buttons(self) -> None:
        running = self.is_running()
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running and not self._stop_requested)

    def _set_status(self, system: str | None = None, camera: str | None = None) -> None:
        if system is not None:
            self.system_status_label.setText(system)
            self.system_status_label.setStyleSheet(f"color: {STATUS_COLORS.get(system, '#e6e8eb')};")
        if camera is not None:
            self.camera_status_label.setText(camera)
            self.camera_status_label.setStyleSheet(f"color: {STATUS_COLORS.get(camera, '#e6e8eb')};")

    def _reset_metrics(self) -> None:
        self._display_fps.reset()
        for label in (self.processing_fps_label, self.display_fps_label,
                      self.inference_label, self.frame_time_label, self.detection_count_label):
            label.setText(NO_VALUE)
        self.detections_table.setRowCount(0)

    # ---------- actions ----------

    def start_detection(self) -> None:
        """Start one worker; ignored while a worker exists (also while it is still stopping)."""

        if self._worker is not None:
            return

        self._had_error = False
        self._stop_requested = False
        self.error_label.hide()
        self._reset_metrics()

        worker = DetectionWorker(self._model, self._settings)
        worker.set_scan_zone_enabled(self.scan_zone_selected())
        worker.frame_ready.connect(self._on_frame_ready)
        worker.status_changed.connect(self._on_status_changed)
        worker.error_occurred.connect(self._on_error)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker

        self._set_status("Starting", "Closed")
        self._update_buttons()
        worker.start()

    def stop_detection(self) -> None:
        """Ask the worker to stop; the camera is released when it finishes."""

        if self._worker is None:
            return

        self._request_worker_stop()

    def _on_mode_changed(self) -> None:
        """Pass the new mode to the running worker; the camera and the model stay as they are."""

        if self._worker is not None:
            self._worker.set_scan_zone_enabled(self.scan_zone_selected())

    def _request_worker_stop(self) -> None:
        self._worker.request_stop()
        self._stop_requested = True
        self._set_status("Stopping")
        self._update_buttons()

    # ---------- worker signals ----------

    def _on_status_changed(self, status: str) -> None:
        if self._stop_requested:
            return  # keep showing "Stopping" until the worker has finished

        camera = {"Opening camera": "Opening", "Running": "Open"}.get(status)
        self._set_status(status, camera)

    def _on_error(self, message: str) -> None:
        self._had_error = True
        self.error_label.setText(message)
        self.error_label.show()

    def _on_frame_ready(self, update: FrameUpdate) -> None:
        if self._worker is None:
            return  # a frame that arrived after the worker finished

        # Image, metrics and table come from the same update, so they always match.
        self.video_view.set_frame(update.image)
        self._display_fps.tick()

        self.processing_fps_label.setText(format_number(update.processing_fps))
        self.display_fps_label.setText(format_number(self._display_fps.fps()))
        self.inference_label.setText(format_number(update.inference_ms, "ms"))
        self.frame_time_label.setText(format_number(update.frame_ms, "ms"))
        self.detection_count_label.setText(str(len(update.detections)))
        self._show_detections(update.detections)

        self._worker.frame_displayed()

    def _show_detections(self, detections) -> None:
        self.detections_table.setRowCount(len(detections))
        for row, detection in enumerate(detections):
            name_item = QTableWidgetItem(detection.class_name)
            name_item.setToolTip(detection.class_name)  # full name when it is elided
            confidence_item = QTableWidgetItem(f"{detection.confidence:.2f}")
            confidence_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.detections_table.setItem(row, 0, name_item)
            self.detections_table.setItem(row, 1, confidence_item)

    def _on_worker_finished(self) -> None:
        """The thread has ended and the camera is released: now the worker can be deleted."""

        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

        self._stop_requested = False
        self._set_status("Error" if self._had_error else "Stopped", "Closed")
        self._update_buttons()

        if self._close_requested:
            self.close()

    # ---------- closing ----------

    def closeEvent(self, event) -> None:
        if self._worker is None:
            event.accept()
            return

        self._request_worker_stop()

        if self._worker.wait(STOP_TIMEOUT_MS):
            event.accept()
            return

        # The thread is still running (for example a blocked camera read). A running QThread
        # must not be destroyed, so the window stays open and closes when the worker finishes.
        self._close_requested = True
        self.error_label.setText("Waiting for the camera to stop; the window closes when it does.")
        self.error_label.show()
        event.ignore()
