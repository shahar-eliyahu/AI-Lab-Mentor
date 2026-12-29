"""Shared helpers for the unit tests (not a test module itself)."""

import copy
import csv
import hashlib
from pathlib import Path


VALID_CONFIG = {
    "model": {
        "id": "yolo26n_v1",
        "registry": "models/model_registry.csv",
    },
    "inference": {
        "confidence": "auto",
        "image_size": 640,
        "device": "auto",
    },
    "camera": {
        "index": 0,
        "flip_horizontal": False,
    },
    "detection": {
        "mode": "full_frame",
        "scan_zone": {"x1": 0.25, "y1": 0.2, "x2": 0.75, "y2": 0.8},
    },
}

REGISTRY_COLUMNS = ["model_id", "weights_path", "sha256", "val_best_f1_conf"]


def make_config() -> dict:
    """Return a fresh, valid configuration that a test may change freely."""

    return copy.deepcopy(VALID_CONFIG)


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, computed independently of the code under test."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_registry(path: Path, rows: list[dict], encoding: str = "utf-8") -> None:
    """Write a small registry CSV with the columns the model loader reads."""

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding=encoding, newline="") as file:
        writer = csv.DictWriter(file, fieldnames=REGISTRY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_fake_weights(path: Path, content: bytes = b"fake weights") -> Path:
    """Write a small file that stands in for a weights file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def qt_app():
    """One QApplication for all Qt tests, without a visible window (offscreen platform)."""

    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def wait_until(condition, timeout_s: float = 3.0) -> bool:
    """Process Qt events until condition() is true or the timeout passes."""

    import time
    from PySide6.QtWidgets import QApplication

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if condition():
            return True
        time.sleep(0.005)

    QApplication.processEvents()
    return condition()


def make_settings(**changes):
    """DetectionSettings for tests (CPU, camera 0)."""

    from src.pipeline import DetectionSettings

    values = {
        "model_id": "yolo26n_v1",
        "confidence": 0.422,
        "image_size": 640,
        "device": "cpu",
        "camera_index": 0,
        "flip_horizontal": False,
        "detection_mode": "full_frame",
        "scan_zone": (0.25, 0.2, 0.75, 0.8),
    }
    values.update(changes)
    return DetectionSettings(**values)
