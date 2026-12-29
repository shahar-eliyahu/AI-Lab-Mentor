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
