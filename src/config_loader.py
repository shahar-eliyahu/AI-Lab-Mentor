from pathlib import Path
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "detection.yaml"

DETECTION_MODES = ("full_frame", "scan_zone")
SCAN_ZONE_KEYS = ("x1", "y1", "x2", "y2")


def is_fraction(value) -> bool:
    """Check that a value is a number (not bool) from 0 to 1, inclusive."""

    return type(value) in (int, float) and 0 <= value <= 1


def is_valid_confidence(value) -> bool:
    """Check that a confidence threshold is a number from 0 to 1, inclusive."""

    return is_fraction(value)


def validate_model_config(model: dict) -> None:
    """Validate model settings."""

    if not isinstance(model, dict):
        raise ValueError(f"Missing or invalid 'model' section: {model!r}")

    model_id = model.get("id")

    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError(f"Invalid model.id: {model_id!r} (expected a non-empty string)")

    registry = model.get("registry")

    if not isinstance(registry, str) or not registry.strip():
        raise ValueError(f"Invalid model.registry: {registry!r} (expected a non-empty path)")


def validate_inference_config(inference: dict) -> None:
    """Validate inference settings."""

    if not isinstance(inference, dict):
        raise ValueError(f"Missing or invalid 'inference' section: {inference!r}")

    confidence = inference.get("confidence")

    if confidence != "auto" and not is_valid_confidence(confidence):
        raise ValueError(
            f"Invalid inference.confidence: {confidence!r} "
            "(expected 'auto' or a number from 0 to 1)"
        )

    image_size = inference.get("image_size")

    if type(image_size) is not int or image_size <= 0:
        raise ValueError(
            f"Invalid inference.image_size: {image_size!r} (expected a positive integer)"
        )

    device = inference.get("device")

    if not isinstance(device, str) or (device not in ("auto", "cpu") and not device.isdigit()):
        raise ValueError(
            f"Invalid inference.device: {device!r} "
            "(expected 'auto', 'cpu' or a quoted GPU index such as '0')"
        )


def validate_camera_config(camera: dict) -> None:
    """Validate camera settings."""

    if not isinstance(camera, dict):
        raise ValueError(f"Missing or invalid 'camera' section: {camera!r}")

    camera_index = camera.get("index")

    if type(camera_index) is not int or camera_index < 0:
        raise ValueError(
            f"Invalid camera.index: {camera_index!r} (expected an integer of 0 or more)"
        )

    flip_horizontal = camera.get("flip_horizontal")

    if not isinstance(flip_horizontal, bool):
        raise ValueError(
            f"Invalid camera.flip_horizontal: {flip_horizontal!r} (expected true or false)"
        )


def validate_detection_config(detection: dict) -> None:
    """Validate the detection mode and the Scan Zone rectangle (normalized coordinates)."""

    if not isinstance(detection, dict):
        raise ValueError(f"Missing or invalid 'detection' section: {detection!r}")

    mode = detection.get("mode")

    if mode not in DETECTION_MODES:
        raise ValueError(
            f"Invalid detection.mode: {mode!r} (expected 'full_frame' or 'scan_zone')"
        )

    scan_zone = detection.get("scan_zone")

    if not isinstance(scan_zone, dict):
        raise ValueError(f"Missing or invalid 'detection.scan_zone' section: {scan_zone!r}")

    for key in SCAN_ZONE_KEYS:
        value = scan_zone.get(key)

        if not is_fraction(value):
            raise ValueError(
                f"Invalid detection.scan_zone.{key}: {value!r} (expected a number from 0 to 1)"
            )

    # The left edge must be left of the right edge, and the top above the bottom.
    if scan_zone["x1"] >= scan_zone["x2"] or scan_zone["y1"] >= scan_zone["y2"]:
        raise ValueError(
            f"Invalid detection.scan_zone: {scan_zone!r} "
            "(expected x1 < x2 and y1 < y2, so that the zone is not empty)"
        )


def validate_config(config: dict) -> None:
    """Validate the complete detection configuration."""

    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a dictionary, got: {type(config).__name__}")

    validate_model_config(config.get("model"))
    validate_inference_config(config.get("inference"))
    validate_camera_config(config.get("camera"))
    validate_detection_config(config.get("detection"))


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Load and validate the detection configuration (default: configs/detection.yaml)."""

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    validate_config(config)

    return config
