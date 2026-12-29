from src.config_loader import load_config
from src.model_loader import load_model
from src.camera import open_camera, read_frame
from src.visualizer import create_window, show_frame, is_window_open, close_windows


def print_startup_summary(config, model, model_record, confidence, device):
    """Print which model and settings are used, so a run can be traced without opening files."""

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
    print("Camera:", config["camera"]["index"], "| flip horizontal:", config["camera"]["flip_horizontal"])


def main():
    # Load configuration
    config = load_config()

    # Load the trained model
    model, model_record, confidence, device = load_model(config)

    print_startup_summary(config, model, model_record, confidence, device)

    # Open camera
    camera = open_camera(config["camera"]["index"])

    try:
        frame = read_frame(
            camera,
            config["camera"]["flip_horizontal"]
        )

        create_window(frame)

        while True:
            frame = read_frame(
                camera,
                config["camera"]["flip_horizontal"]
            )

            key = show_frame(frame)

            if key in (ord("q"), ord("Q"), 27):
                break

            if not is_window_open():
                break

    finally:
        camera.release()
        close_windows()


if __name__ == "__main__":
    main()
