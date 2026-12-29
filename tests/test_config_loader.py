import inspect
import tempfile
import unittest
from pathlib import Path

from src import config_loader
from src.config_loader import is_valid_confidence, load_config, validate_config

from helpers import make_config


class TestConfigLoader(unittest.TestCase):
    """Original tests, kept. The fixture now includes the camera section,
    which validate_config requires since camera settings were added."""

    def setUp(self):
        self.config = make_config()

    def test_valid_config(self):
        validate_config(self.config)

    def test_missing_model(self):
        del self.config["model"]

        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_invalid_confidence(self):
        self.config["inference"]["confidence"] = 1.5

        with self.assertRaises(ValueError):
            validate_config(self.config)


class TestTopLevelStructure(unittest.TestCase):

    def test_config_must_be_a_dictionary(self):
        for value in (None, [], "text", 1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_config(value)

    def test_each_section_is_required(self):
        for section in ("model", "inference", "camera", "detection"):
            with self.subTest(section=section):
                config = make_config()
                del config[section]
                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_section_must_be_a_dictionary(self):
        for section in ("model", "inference", "camera", "detection"):
            with self.subTest(section=section):
                config = make_config()
                config[section] = "not a section"
                with self.assertRaises(ValueError):
                    validate_config(config)


class TestModelSection(unittest.TestCase):

    def test_invalid_model_id(self):
        for value in (None, "", "   ", 5):
            with self.subTest(value=value):
                config = make_config()
                config["model"]["id"] = value
                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_missing_model_id(self):
        config = make_config()
        del config["model"]["id"]
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_invalid_registry_path(self):
        for value in (None, "", "  ", 3):
            with self.subTest(value=value):
                config = make_config()
                config["model"]["registry"] = value
                with self.assertRaises(ValueError):
                    validate_config(config)


class TestInferenceSection(unittest.TestCase):

    def check_valid(self, key, value):
        config = make_config()
        config["inference"][key] = value
        validate_config(config)

    def check_invalid(self, key, value):
        config = make_config()
        config["inference"][key] = value
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_confidence_auto_and_manual_values(self):
        for value in ("auto", 0.5, 0.25, 1):
            with self.subTest(value=value):
                self.check_valid("confidence", value)

    def test_confidence_boundaries_are_accepted(self):
        # The range is 0 to 1, inclusive, in code and in models/README.md (CR-07).
        for value in (0, 0.0, 1.0):
            with self.subTest(value=value):
                self.check_valid("confidence", value)

    def test_invalid_confidence_values(self):
        invalid = (-0.1, 1.01, "0.5", "Auto", "AUTO", None, True, False, float("nan"), [0.5])
        for value in invalid:
            with self.subTest(value=value):
                self.check_invalid("confidence", value)

    def test_missing_confidence(self):
        config = make_config()
        del config["inference"]["confidence"]
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_valid_image_size(self):
        for value in (640, 320, 1):
            with self.subTest(value=value):
                self.check_valid("image_size", value)

    def test_invalid_image_size(self):
        for value in (0, -640, 640.0, "640", None, True):
            with self.subTest(value=value):
                self.check_invalid("image_size", value)

    def test_valid_device(self):
        for value in ("auto", "cpu", "0", "1"):
            with self.subTest(value=value):
                self.check_valid("device", value)

    def test_invalid_device(self):
        for value in ("gpu", "cuda", "cuda:0", "CPU", "", "-1", "0,1", None):
            with self.subTest(value=value):
                self.check_invalid("device", value)

    def test_unquoted_integer_device_is_rejected(self):
        # YAML `device: 0` gives an int and is still rejected; only the quoted
        # "0" is accepted (CR-04, open). The message now says so (CR-05).
        self.check_invalid("device", 0)


class TestIsValidConfidence(unittest.TestCase):
    """The single definition of the confidence range, shared by the config
    validation and the registry value check (CR-07)."""

    def test_valid_values(self):
        for value in (0, 0.0, 0.422, 1, 1.0):
            with self.subTest(value=value):
                self.assertTrue(is_valid_confidence(value))

    def test_invalid_values(self):
        for value in (-0.001, 1.001, float("nan"), float("inf"), "0.5", None, True, False):
            with self.subTest(value=value):
                self.assertFalse(is_valid_confidence(value))


class TestErrorMessages(unittest.TestCase):
    """Messages name the setting and show the invalid value (CR-05)."""

    def check_message(self, section, key, value, expected_parts):
        config = make_config()
        config[section][key] = value
        with self.assertRaises(ValueError) as context:
            validate_config(config)
        for part in expected_parts:
            self.assertIn(part, str(context.exception))

    def test_confidence_message(self):
        self.check_message("inference", "confidence", 1.5, ["inference.confidence", "1.5", "0 to 1"])

    def test_unquoted_device_message_explains_quotes(self):
        self.check_message("inference", "device", 0, ["inference.device", "0", "quoted"])

    def test_image_size_message(self):
        self.check_message("inference", "image_size", "640", ["inference.image_size", "'640'"])

    def test_camera_index_message(self):
        self.check_message("camera", "index", -1, ["camera.index", "-1"])

    def test_flip_message(self):
        self.check_message("camera", "flip_horizontal", "yes", ["camera.flip_horizontal", "'yes'"])

    def test_model_id_message(self):
        self.check_message("model", "id", "", ["model.id"])

    def test_missing_section_message(self):
        config = make_config()
        del config["camera"]
        with self.assertRaises(ValueError) as context:
            validate_config(config)
        self.assertIn("'camera'", str(context.exception))


class TestCameraSection(unittest.TestCase):

    def test_valid_camera(self):
        for index in (0, 1, 5):
            for flip in (True, False):
                with self.subTest(index=index, flip=flip):
                    config = make_config()
                    config["camera"] = {"index": index, "flip_horizontal": flip}
                    validate_config(config)

    def test_invalid_camera_index(self):
        for value in (-1, 1.0, "0", None, True):
            with self.subTest(value=value):
                config = make_config()
                config["camera"]["index"] = value
                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_invalid_flip_horizontal(self):
        for value in (1, 0, "true", "yes", None):
            with self.subTest(value=value):
                config = make_config()
                config["camera"]["flip_horizontal"] = value
                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_missing_camera_keys(self):
        for key in ("index", "flip_horizontal"):
            with self.subTest(key=key):
                config = make_config()
                del config["camera"][key]
                with self.assertRaises(ValueError):
                    validate_config(config)


class TestDetectionSection(unittest.TestCase):
    """detection.mode and the normalized Scan Zone rectangle."""

    def config_with_zone(self, **zone_changes):
        config = make_config()
        config["detection"]["scan_zone"].update(zone_changes)
        return config

    def test_valid_detection_section(self):
        for mode in ("full_frame", "scan_zone"):
            with self.subTest(mode=mode):
                config = make_config()
                config["detection"]["mode"] = mode
                validate_config(config)

    def test_invalid_mode(self):
        for value in ("Full Frame", "roi", "", None, True, 1):
            with self.subTest(value=value):
                config = make_config()
                config["detection"]["mode"] = value
                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_whole_frame_and_integer_edges_are_accepted(self):
        validate_config(self.config_with_zone(x1=0, y1=0, x2=1, y2=1))
        validate_config(self.config_with_zone(x1=0.0, y1=0.0, x2=1.0, y2=1.0))

    def test_invalid_coordinate_types(self):
        for value in ("0.5", None, True, False, [0.5], {"value": 0.5}):
            for key in ("x1", "y1", "x2", "y2"):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        validate_config(self.config_with_zone(**{key: value}))

    def test_coordinates_outside_0_to_1(self):
        for value in (-0.01, 1.01, -1, 2, float("nan"), float("inf")):
            for key in ("x1", "y1", "x2", "y2"):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        validate_config(self.config_with_zone(**{key: value}))

    def test_empty_or_inverted_rectangles(self):
        cases = [
            {"x1": 0.5, "x2": 0.5},    # zero width
            {"y1": 0.4, "y2": 0.4},    # zero height
            {"x1": 0.8, "x2": 0.2},    # left edge right of the right edge
            {"y1": 0.9, "y2": 0.1},    # top edge below the bottom edge
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError) as context:
                    validate_config(self.config_with_zone(**changes))
                self.assertIn("x1 < x2 and y1 < y2", str(context.exception))

    def test_missing_fields(self):
        for key in ("x1", "y1", "x2", "y2"):
            with self.subTest(key=key):
                config = make_config()
                del config["detection"]["scan_zone"][key]
                with self.assertRaises(ValueError) as context:
                    validate_config(config)
                self.assertIn(f"detection.scan_zone.{key}", str(context.exception))

        for key in ("mode", "scan_zone"):
            with self.subTest(key=key):
                config = make_config()
                del config["detection"][key]
                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_scan_zone_must_be_a_mapping(self):
        for value in ([0.25, 0.2, 0.75, 0.8], "center", None):
            with self.subTest(value=value):
                config = make_config()
                config["detection"]["scan_zone"] = value
                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_messages_name_the_setting_and_value(self):
        with self.assertRaises(ValueError) as context:
            validate_config(self.config_with_zone(x2=1.5))
        self.assertIn("detection.scan_zone.x2", str(context.exception))
        self.assertIn("1.5", str(context.exception))

        config = make_config()
        config["detection"]["mode"] = "roi"
        with self.assertRaises(ValueError) as context:
            validate_config(config)
        self.assertIn("detection.mode", str(context.exception))
        self.assertIn("'roi'", str(context.exception))


class TestLoadConfigFromFile(unittest.TestCase):
    """load_config(config_path) reads a temporary file (CR-10)."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = Path(self.temp_dir.name) / "detection.yaml"

    def tearDown(self):
        self.temp_dir.cleanup()

    def load(self, text):
        self.config_path.write_text(text, encoding="utf-8")
        return load_config(self.config_path)

    def test_valid_yaml(self):
        config = self.load(
            "model:\n"
            "  id: yolo26s_v1\n"
            "  registry: models/model_registry.csv\n"
            "inference:\n"
            "  confidence: 0.3\n"
            "  image_size: 640\n"
            "  device: cpu\n"
            "camera:\n"
            "  index: 1\n"
            "  flip_horizontal: true\n"
            "detection:\n"
            "  mode: scan_zone\n"
            "  scan_zone: {x1: 0.1, y1: 0.2, x2: 0.9, y2: 0.8}\n"
        )
        self.assertEqual(config["model"]["id"], "yolo26s_v1")
        self.assertEqual(config["inference"]["confidence"], 0.3)
        self.assertIs(config["camera"]["flip_horizontal"], True)
        self.assertEqual(config["detection"]["mode"], "scan_zone")
        self.assertEqual(config["detection"]["scan_zone"]["x2"], 0.9)

    def test_empty_file(self):
        with self.assertRaises(ValueError):
            self.load("")

    def test_yaml_that_is_not_a_mapping(self):
        with self.assertRaises(ValueError):
            self.load("- just\n- a list\n")

    def test_invalid_value_in_file(self):
        text = (
            "model: {id: yolo26n_v1, registry: models/model_registry.csv}\n"
            "inference: {confidence: 2, image_size: 640, device: auto}\n"
            "camera: {index: 0, flip_horizontal: false}\n"
        )
        with self.assertRaises(ValueError):
            self.load(text)

    def test_yaml_syntax_error(self):
        import yaml
        with self.assertRaises(yaml.YAMLError):
            self.load("model: [unclosed\n")

    def test_missing_file(self):
        missing = Path(self.temp_dir.name) / "missing.yaml"
        with self.assertRaises(FileNotFoundError):
            load_config(missing)

    def test_accepts_a_string_path(self):
        self.config_path.write_text(
            "model: {id: yolo26n_v1, registry: models/model_registry.csv}\n"
            "inference: {confidence: auto, image_size: 640, device: auto}\n"
            "camera: {index: 0, flip_horizontal: false}\n"
            "detection: {mode: full_frame, scan_zone: {x1: 0.25, y1: 0.2, x2: 0.75, y2: 0.8}}\n",
            encoding="utf-8",
        )
        self.assertEqual(load_config(str(self.config_path))["model"]["id"], "yolo26n_v1")


class TestProjectConfigFile(unittest.TestCase):
    """The real configs/detection.yaml must load and match the code."""

    def test_default_path_is_the_project_config(self):
        default = inspect.signature(load_config).parameters["config_path"].default
        self.assertEqual(default, config_loader.CONFIG_PATH)

    def test_project_config_is_valid(self):
        config = load_config()
        self.assertEqual(config["inference"]["confidence"], "auto")
        self.assertEqual(config["inference"]["image_size"], 640)

    def test_config_path_points_inside_the_project(self):
        self.assertEqual(config_loader.CONFIG_PATH.parent.name, "configs")
        self.assertTrue((config_loader.PROJECT_ROOT / "main.py").is_file())


if __name__ == "__main__":
    unittest.main()
