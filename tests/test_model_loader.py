"""Tests for src/model_loader.py.

No trained weights, GPU or real YOLO model are used: the registry and the
weights are small temporary files, PROJECT_ROOT points at a temporary folder,
torch.cuda and YOLO are mocked.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import model_loader
from src.config_loader import PROJECT_ROOT
from src.model_loader import (
    get_model_record,
    load_model,
    resolve_confidence,
    resolve_device,
    verify_weights,
)

from helpers import make_config, sha256_of, write_fake_weights, write_registry


class TempProjectTestCase(unittest.TestCase):
    """A temporary project root with models/ and a registry."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.registry_path = self.root / "models" / "model_registry.csv"

        patcher = mock.patch.object(model_loader, "PROJECT_ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.config = make_config()

    def tearDown(self):
        self.temp_dir.cleanup()

    def add_model(self, model_id, content=b"fake weights", conf="0.422"):
        weights = write_fake_weights(self.root / "models" / f"{model_id}.pt", content)
        return {
            "model_id": model_id,
            "weights_path": f"models/{model_id}.pt",
            "sha256": sha256_of(weights),
            "val_best_f1_conf": conf,
        }


class TestGetModelRecord(TempProjectTestCase):

    def test_finds_the_selected_model(self):
        rows = [self.add_model("yolo26n_v1"), self.add_model("yolo26s_v1", b"s")]
        write_registry(self.registry_path, rows)

        record = get_model_record(self.config)

        self.assertEqual(record["model_id"], "yolo26n_v1")
        self.assertEqual(record["weights_path"], "models/yolo26n_v1.pt")

    def test_missing_model_id(self):
        write_registry(self.registry_path, [self.add_model("yolo26s_v1"), self.add_model("yolo26m_v1")])

        with self.assertRaises(ValueError) as context:
            get_model_record(self.config)

        message = str(context.exception)
        self.assertIn("not found", message)
        self.assertIn("'yolo26n_v1'", message)
        self.assertIn("available: yolo26s_v1, yolo26m_v1", message)

    def test_duplicate_model_id(self):
        row = self.add_model("yolo26n_v1")
        write_registry(self.registry_path, [row, dict(row)])

        with self.assertRaises(ValueError) as context:
            get_model_record(self.config)

        message = str(context.exception)
        self.assertIn("Duplicate", message)
        self.assertIn("'yolo26n_v1'", message)
        self.assertIn("2 times", message)
        self.assertNotIn("not found", message)

    def test_empty_registry(self):
        write_registry(self.registry_path, [])

        with self.assertRaises(ValueError) as context:
            get_model_record(self.config)

        self.assertIn("available: none", str(context.exception))

    def test_model_id_is_case_sensitive(self):
        write_registry(self.registry_path, [self.add_model("yolo26n_v1")])
        self.config["model"]["id"] = "YOLO26n_v1"

        with self.assertRaises(ValueError):
            get_model_record(self.config)

    def test_model_id_with_spaces_does_not_match(self):
        write_registry(self.registry_path, [self.add_model("yolo26n_v1")])
        self.config["model"]["id"] = " yolo26n_v1 "

        with self.assertRaises(ValueError):
            get_model_record(self.config)

    def test_missing_registry_file(self):
        with self.assertRaises(FileNotFoundError):
            get_model_record(self.config)

    def test_registry_without_model_id_column(self):
        self.registry_path.parent.mkdir(parents=True)
        self.registry_path.write_text("id,weights_path\nyolo26n_v1,x.pt\n", encoding="utf-8")

        with self.assertRaises(KeyError):
            get_model_record(self.config)

    def test_registry_saved_with_bom(self):
        # CR-01 (fixed): Excel saves CSV as UTF-8 with a BOM; it must still be read.
        write_registry(self.registry_path, [self.add_model("yolo26n_v1")], encoding="utf-8-sig")

        record = get_model_record(self.config)

        self.assertEqual(record["model_id"], "yolo26n_v1")


class TestDynamicModelSwitching(TempProjectTestCase):
    """Changing only model.id selects another weights file and threshold."""

    def test_switch_by_model_id_only(self):
        rows = [
            self.add_model("yolo26n_v1", b"n", conf="0.422"),
            self.add_model("yolo26s_v1", b"s", conf="0.361"),
        ]
        write_registry(self.registry_path, rows)

        results = {}
        for model_id in ("yolo26n_v1", "yolo26s_v1"):
            self.config["model"]["id"] = model_id
            record = get_model_record(self.config)
            results[model_id] = (verify_weights(record).name, resolve_confidence(self.config, record))

        self.assertEqual(results["yolo26n_v1"], ("yolo26n_v1.pt", 0.422))
        self.assertEqual(results["yolo26s_v1"], ("yolo26s_v1.pt", 0.361))


class TestVerifyWeights(TempProjectTestCase):

    def test_valid_weights_return_absolute_path(self):
        record = self.add_model("yolo26n_v1")

        path = verify_weights(record)

        self.assertEqual(path, self.root / "models" / "yolo26n_v1.pt")
        self.assertTrue(path.is_absolute())

    def test_missing_weights_file(self):
        record = self.add_model("yolo26n_v1")
        (self.root / record["weights_path"]).unlink()

        with self.assertRaises(FileNotFoundError):
            verify_weights(record)

    def test_weights_path_is_a_directory(self):
        record = self.add_model("yolo26n_v1")
        record["weights_path"] = "models"

        with self.assertRaises(FileNotFoundError):
            verify_weights(record)

    def test_sha256_mismatch(self):
        record = self.add_model("yolo26n_v1")
        changed = write_fake_weights(self.root / record["weights_path"], b"changed content")

        with self.assertRaises(ValueError) as context:
            verify_weights(record)

        message = str(context.exception)
        self.assertIn("SHA-256 mismatch", message)
        self.assertIn(record["sha256"], message)
        self.assertIn(sha256_of(changed), message)

    def test_empty_expected_hash(self):
        record = self.add_model("yolo26n_v1")
        record["sha256"] = ""

        with self.assertRaises(ValueError):
            verify_weights(record)

    def test_uppercase_hash_is_rejected(self):
        # Current behavior: the comparison is case-sensitive (registry uses lowercase).
        record = self.add_model("yolo26n_v1")
        record["sha256"] = record["sha256"].upper()

        with self.assertRaises(ValueError):
            verify_weights(record)

    def test_empty_weights_file(self):
        record = self.add_model("yolo26n_v1", content=b"")

        self.assertEqual(verify_weights(record).stat().st_size, 0)


class TestResolveConfidence(unittest.TestCase):

    def setUp(self):
        self.config = make_config()
        self.record = {"model_id": "yolo26n_v1", "val_best_f1_conf": "0.422"}

    def test_auto_uses_registry_value(self):
        confidence = resolve_confidence(self.config, self.record)

        self.assertEqual(confidence, 0.422)
        self.assertIsInstance(confidence, float)

    def test_manual_value_overrides_registry(self):
        self.config["inference"]["confidence"] = 0.6

        self.assertEqual(resolve_confidence(self.config, self.record), 0.6)

    def test_manual_integer_returns_float(self):
        self.config["inference"]["confidence"] = 1

        confidence = resolve_confidence(self.config, self.record)

        self.assertEqual(confidence, 1.0)
        self.assertIsInstance(confidence, float)

    def test_manual_value_ignores_invalid_registry_cell(self):
        self.config["inference"]["confidence"] = 0.5
        self.record["val_best_f1_conf"] = ""

        self.assertEqual(resolve_confidence(self.config, self.record), 0.5)

    def test_manual_boundaries_are_accepted(self):
        # The range is 0 to 1, inclusive (CR-07).
        for value in (0, 1.0):
            with self.subTest(value=value):
                self.config["inference"]["confidence"] = value
                self.assertEqual(resolve_confidence(self.config, self.record), float(value))

    def test_manual_out_of_range(self):
        for value in (-0.1, 1.1):
            with self.subTest(value=value):
                self.config["inference"]["confidence"] = value
                with self.assertRaises(ValueError) as context:
                    resolve_confidence(self.config, self.record)
                self.assertIn(repr(value), str(context.exception))

    def test_auto_registry_boundaries_are_accepted(self):
        for value, expected in (("0", 0.0), ("1", 1.0), (" 0.5 ", 0.5)):
            with self.subTest(value=value):
                self.record["val_best_f1_conf"] = value
                self.assertEqual(resolve_confidence(self.config, self.record), expected)

    def test_auto_with_invalid_registry_value(self):
        # CR-06: one clear message for empty, text and out-of-range values.
        for value in ("", "n/a", "1.5", "-0.2", "nan", "inf"):
            with self.subTest(value=value):
                self.record["val_best_f1_conf"] = value
                with self.assertRaises(ValueError) as context:
                    resolve_confidence(self.config, self.record)
                message = str(context.exception)
                self.assertIn("val_best_f1_conf", message)
                self.assertIn("'yolo26n_v1'", message)
                self.assertIn(repr(value), message)
                self.assertIn("Set inference.confidence to a number", message)


class TestResolveDevice(unittest.TestCase):
    """torch.cuda is mocked, so the tests do not depend on a real GPU."""

    def resolve(self, device, cuda_available, device_count=1):
        config = make_config()
        config["inference"]["device"] = device
        with mock.patch.object(model_loader.torch.cuda, "is_available", return_value=cuda_available), \
                mock.patch.object(model_loader.torch.cuda, "device_count", return_value=device_count):
            return resolve_device(config)

    def test_auto_with_gpu(self):
        self.assertEqual(self.resolve("auto", cuda_available=True), "cuda:0")

    def test_auto_without_gpu(self):
        self.assertEqual(self.resolve("auto", cuda_available=False, device_count=0), "cpu")

    def test_cpu_even_when_gpu_exists(self):
        self.assertEqual(self.resolve("cpu", cuda_available=True), "cpu")

    def test_gpu_index(self):
        self.assertEqual(self.resolve("0", cuda_available=True), "cuda:0")
        self.assertEqual(self.resolve("1", cuda_available=True, device_count=2), "cuda:1")

    def test_gpu_requested_without_cuda(self):
        with self.assertRaises(RuntimeError) as context:
            self.resolve("0", cuda_available=False, device_count=0)

        self.assertIn("CUDA is not available", str(context.exception))

    def test_gpu_index_out_of_range(self):
        with self.assertRaises(ValueError) as context:
            self.resolve("1", cuda_available=True, device_count=1)

        self.assertIn("GPU 1", str(context.exception))
        self.assertIn("1 GPU(s) found", str(context.exception))


class TestLoadModel(TempProjectTestCase):
    """YOLO is mocked: no weights are deserialized and nothing goes to a GPU."""

    def setUp(self):
        super().setUp()
        write_registry(self.registry_path, [self.add_model("yolo26n_v1", conf="0.422")])

        yolo_patcher = mock.patch.object(model_loader, "YOLO")
        self.yolo_class = yolo_patcher.start()
        self.addCleanup(yolo_patcher.stop)

        device_patcher = mock.patch.object(model_loader, "resolve_device", return_value="cpu")
        device_patcher.start()
        self.addCleanup(device_patcher.stop)

    def test_loads_verified_weights_on_resolved_device(self):
        model, model_record, confidence, device = load_model(self.config)

        expected_path = str(self.root / "models" / "yolo26n_v1.pt")
        self.yolo_class.assert_called_once_with(expected_path)
        model.to.assert_called_once_with("cpu")
        self.assertIs(model, self.yolo_class.return_value)
        self.assertEqual((confidence, device), (0.422, "cpu"))

    def test_returns_the_registry_record(self):
        # main.py prints weights path and hash from this record (CR-08).
        _, model_record, _, _ = load_model(self.config)

        self.assertEqual(model_record["model_id"], "yolo26n_v1")
        self.assertEqual(model_record["weights_path"], "models/yolo26n_v1.pt")
        self.assertEqual(model_record["sha256"], sha256_of(self.root / "models" / "yolo26n_v1.pt"))

    def test_hash_mismatch_stops_before_loading(self):
        write_fake_weights(self.root / "models" / "yolo26n_v1.pt", b"tampered")

        with self.assertRaises(ValueError):
            load_model(self.config)

        self.yolo_class.assert_not_called()

    def test_unknown_model_stops_before_loading(self):
        self.config["model"]["id"] = "yolo99_v1"

        with self.assertRaises(ValueError):
            load_model(self.config)

        self.yolo_class.assert_not_called()


class TestProjectRegistry(unittest.TestCase):
    """The real registry (CSV only; the weights are not read)."""

    def test_both_registered_models_are_found(self):
        config = make_config()
        expected = {"yolo26n_v1": 0.422, "yolo26s_v1": 0.361}

        for model_id, expected_conf in expected.items():
            with self.subTest(model_id=model_id):
                config["model"]["id"] = model_id
                record = get_model_record(config)
                self.assertEqual(record["weights_path"], f"models/{model_id}.pt")
                self.assertEqual(len(record["sha256"]), 64)
                self.assertEqual(resolve_confidence(config, record), expected_conf)

    def test_project_root_is_the_repository(self):
        self.assertTrue((PROJECT_ROOT / "configs" / "detection.yaml").is_file())


if __name__ == "__main__":
    unittest.main()
