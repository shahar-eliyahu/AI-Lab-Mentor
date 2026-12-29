"""AI-Lab-Mentor desktop application. Run from the project root: python main.py"""

import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from src.config_loader import load_config
from src.model_loader import load_model
from src.pipeline import build_settings
from src.ui.main_window import MainWindow


def print_startup_summary(config, model, model_record, confidence, device):
    """Print which model and settings are used."""

    if config["inference"]["confidence"] == "auto":
        confidence_source = "auto (registry val_best_f1_conf)"
    else:
        confidence_source = "manual (configs/detection.yaml)"

    print("Model:", model_record["model_id"])
    print("Weights:", model_record["weights_path"])
    print("SHA-256:", model_record["sha256"][:12], "(verified)")
    print("Confidence:", confidence, "-", confidence_source)
    print("Image size:", config["inference"]["image_size"])
    print("Device:", device)
    print("Number of classes:", len(model.names))
    print("Camera:", config["camera"]["index"],
          "| flip horizontal:", config["camera"]["flip_horizontal"])


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # The model is loaded once, here; every start of the detection reuses it.
    try:
        config = load_config()
        model, model_record, confidence, device = load_model(config)
    except Exception as error:
        QMessageBox.critical(None, "AI-Lab-Mentor", f"Startup failed:\n\n{type(error).__name__}: {error}")
        return 1

    print_startup_summary(config, model, model_record, confidence, device)

    settings = build_settings(config, model_record, confidence, device)

    window = MainWindow(model, settings)
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
