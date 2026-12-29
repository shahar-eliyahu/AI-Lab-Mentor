import csv
import hashlib
from pathlib import Path
import torch
from ultralytics import YOLO

from src.config_loader import PROJECT_ROOT, is_valid_confidence


def get_model_record(config: dict) -> dict:
    """Find the selected model in the registry."""

    model_id = config["model"]["id"]
    registry_path = PROJECT_ROOT / config["model"]["registry"]

    # utf-8-sig also reads files that Excel saves with a byte order mark (BOM).
    with open(registry_path, "r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    matches = [row for row in rows if row["model_id"] == model_id]

    if not matches:
        available_ids = ", ".join(row["model_id"] for row in rows) or "none"
        raise ValueError(
            f"Model ID not found in {registry_path.name}: {model_id!r} "
            f"(available: {available_ids})"
        )

    if len(matches) > 1:
        raise ValueError(
            f"Duplicate model ID in {registry_path.name}: {model_id!r} "
            f"appears {len(matches)} times"
        )

    return matches[0]


def verify_weights(model_record: dict) -> Path:
    """Verify that the model weights exist and match the registry."""

    weights_path = PROJECT_ROOT / model_record["weights_path"]

    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    with open(weights_path, "rb") as file:
        actual_hash = hashlib.file_digest(file, "sha256").hexdigest()

    expected_hash = model_record["sha256"]

    if actual_hash != expected_hash:
        raise ValueError(
            f"SHA-256 mismatch: {weights_path}\n"
            f"  expected (registry): {expected_hash}\n"
            f"  actual (file):       {actual_hash}"
        )

    return weights_path


def resolve_confidence(config: dict, model_record: dict) -> float:
    """Resolve the confidence threshold."""

    confidence = config["inference"]["confidence"]

    if confidence != "auto":
        if not is_valid_confidence(confidence):
            raise ValueError(
                f"Invalid confidence threshold: {confidence!r} (expected a number from 0 to 1)"
            )
        return float(confidence)

    registry_value = model_record["val_best_f1_conf"]

    try:
        confidence = float(registry_value)
    except ValueError:
        confidence = None

    if confidence is None or not is_valid_confidence(confidence):
        raise ValueError(
            f"confidence is 'auto', but val_best_f1_conf of {model_record['model_id']!r} "
            f"in the registry is not a number from 0 to 1: {registry_value!r}. "
            "Set inference.confidence to a number in configs/detection.yaml."
        )

    return confidence


def resolve_device(config: dict) -> str:
    """Resolve the inference device."""

    device = config["inference"]["device"]

    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    if device == "cpu":
        return "cpu"

    if not torch.cuda.is_available():
        raise RuntimeError(f"GPU {device} requested, but CUDA is not available.")

    gpu_count = torch.cuda.device_count()

    if int(device) >= gpu_count:
        raise ValueError(f"Requested GPU {device} does not exist ({gpu_count} GPU(s) found).")

    return f"cuda:{device}"


def load_model(config: dict) -> tuple[YOLO, dict, float, str]:
    """Verify and load the selected model.

    Returns the model, its registry record, the confidence threshold and the device.
    """

    model_record = get_model_record(config)
    weights_path = verify_weights(model_record)
    confidence = resolve_confidence(config, model_record)
    device = resolve_device(config)

    model = YOLO(str(weights_path))
    model.to(device)

    return model, model_record, confidence, device
