"""Infrastructure helpers shared by the modeling notebooks.

This module only handles the environment, paths, versions, seeds, the dataset version,
and the experiment log. It contains no model, training, inference, or evaluation code.

On Kaggle, upload this file as a utility script so that the notebooks can import it.
"""
import csv
import hashlib
import json
import os
import platform
import random
from datetime import datetime
from pathlib import Path

import numpy as np

# Project-wide random seed, the same as in the exploration and preprocessing stages.
SEED = 42

# The approved split (preprocessing report, section 5). It stays fixed for the initial experiments.
APPROVED_SPLIT_SIZES = {"train": 1472, "valid": 314, "test": 335}
SPLITS = ["train", "valid", "test"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# Dataset version of the approved dataset, as computed by 00_environment_setup.ipynb.
# A different value means that an image, a label, data.yaml, or the split has changed.
EXPECTED_DATA_VERSION = "1081d38a3130ba22d4713a8e8270536e"

# Columns of experiments/experiment_log.csv: one row per run.
LOG_COLUMNS = [
    "run_id",             # unique name of the run, from new_run_id()
    "date",               # date and time of the run
    "notebook",           # notebook that produced the run
    "environment",        # local or kaggle
    "device",             # GPU name, or CPU
    "data_version",       # dataset_version() of the data used
    "seed",               # random seed
    "eval_split",         # split the metrics come from: valid (test only once, in notebook 04)
    "model",              # model name
    "num_parameters",     # number of model parameters
    "input_size",         # input resolution in pixels
    "settings",           # short description of the other settings
    "training_time_min",  # training time in minutes
    "precision",
    "recall",
    "map50",
    "map50_95",
    "inference_ms",       # inference time per image in milliseconds
    "notes",
]


# --- Environment and paths ---------------------------------------------------------------

def detect_environment():
    """Return 'kaggle' when running in a Kaggle notebook, otherwise 'local'."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/input").exists():
        return "kaggle"
    return "local"


def get_paths(environment, kaggle_dataset_dir=None):
    """Return the main project paths for the given environment.

    Locally, paths are relative to the project root. On Kaggle, the dataset is read from
    /kaggle/input (read-only) and every output is written to /kaggle/working.
    kaggle_dataset_dir is the folder that contains data.yaml; if it is not given,
    the first data.yaml found under /kaggle/input is used.
    """
    if environment == "local":
        project_root = Path(__file__).resolve().parents[2]
        output_root = project_root
        dataset_dir = project_root / "data" / "processed" / "yolo_dataset"
    else:
        output_root = Path("/kaggle/working")
        project_root = None
        if kaggle_dataset_dir is not None:
            dataset_dir = Path(kaggle_dataset_dir)
        else:
            found = sorted(Path("/kaggle/input").glob("**/data.yaml"))
            if not found:
                raise FileNotFoundError("No data.yaml found under /kaggle/input. Add the dataset to the notebook.")
            dataset_dir = found[0].parent

    paths = {
        "project_root": project_root,
        "dataset_dir": dataset_dir,
        "data_yaml": dataset_dir / "data.yaml",
        "experiments_dir": output_root / "experiments",
        "experiment_log": output_root / "experiments" / "experiment_log.csv",
        "models_dir": output_root / "models",
        "reports_dir": output_root / "reports" / "modeling",
        "figures_dir": output_root / "reports" / "figures",
    }
    # The split assignment (with sessions) exists only in the local project.
    if project_root is not None:
        paths["split_assignment"] = project_root / "reports" / "preprocessing" / "split_assignment.csv"
    return paths


# --- Hardware, versions, and seeds -------------------------------------------------------

def get_hardware_info():
    """Describe the CPU and, if available, the GPU."""
    import torch

    info = {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores": os.cpu_count(),
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_memory_gb": None,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    if info["gpu_available"]:
        properties = torch.cuda.get_device_properties(0)
        info["gpu_name"] = properties.name
        info["gpu_memory_gb"] = round(properties.total_memory / 1024**3, 1)
    return info


def get_library_versions():
    """Return the versions of the main libraries."""
    import cv2
    import matplotlib
    import pandas
    import torch
    import torchvision
    import ultralytics

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "ultralytics": ultralytics.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "pandas": pandas.__version__,
        "matplotlib": matplotlib.__version__,
    }


def set_seeds(seed=SEED):
    """Fix the random seeds of Python, NumPy, and PyTorch."""
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --- Dataset version ---------------------------------------------------------------------

def count_split_files(dataset_dir):
    """Count images and label files in each split of the YOLO dataset."""
    counts = {}
    for split in SPLITS:
        images = [p for p in (dataset_dir / split / "images").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
        labels = list((dataset_dir / split / "labels").glob("*.txt"))
        counts[split] = {"images": len(images), "labels": len(labels)}
    return counts


def dataset_version(dataset_dir):
    """Compute one fingerprint of the whole YOLO dataset.

    The fingerprint combines the relative path and the MD5 hash of every image, label file,
    and data.yaml. It therefore changes when an image or a label changes, when a file is
    added or removed, when a file moves to another split, or when data.yaml changes.
    Cache files written by Ultralytics (*.cache) are ignored.
    """
    dataset_dir = Path(dataset_dir)
    combined = hashlib.md5()
    file_count = 0
    for path in sorted(dataset_dir.rglob("*")):
        if not path.is_file() or path.suffix == ".cache":
            continue
        relative_path = path.relative_to(dataset_dir).as_posix()
        file_hash = hashlib.md5(path.read_bytes()).hexdigest()
        combined.update(f"{relative_path}:{file_hash}\n".encode())
        file_count += 1
    return combined.hexdigest(), file_count


def check_dataset(dataset_dir):
    """Check that the dataset is the approved one, and return its version.

    Prints the result of each check, so that a changed dataset is noticed before a run.
    """
    counts = count_split_files(dataset_dir)
    sizes_ok = all(counts[s]["images"] == APPROVED_SPLIT_SIZES[s] for s in SPLITS)
    labels_ok = all(counts[s]["images"] == counts[s]["labels"] for s in SPLITS)
    version, file_count = dataset_version(dataset_dir)

    print("Images per split:", {s: counts[s]["images"] for s in SPLITS})
    print("Split sizes equal to the approved split:", sizes_ok)
    print("One label file per image:", labels_ok)
    print(f"Dataset version: {version} ({file_count} files)")
    if EXPECTED_DATA_VERSION is None:
        print("No expected dataset version recorded yet (set it after running notebook 00).")
    elif version == EXPECTED_DATA_VERSION:
        print("Dataset version equal to the approved dataset: True")
    else:
        print("WARNING: the dataset differs from the approved dataset. Do not compare results across versions.")
    return version


# --- Experiment runs and log -------------------------------------------------------------

def new_run_id(experiment_id, short_name):
    """Build a unique run name, for example 'E01_baseline_20270105-1430'."""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M")
    return f"{experiment_id}_{short_name}_{timestamp}"


def create_run_dir(experiments_dir, run_id):
    """Create the folder of one run and return its path. Refuses to overwrite a run."""
    run_dir = Path(experiments_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_json(data, path):
    """Save a dictionary as a readable JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, default=str)


def append_to_log(log_path, row):
    """Add one run to the experiment log. Missing columns are left empty."""
    unknown = set(row) - set(LOG_COLUMNS)
    if unknown:
        raise KeyError(f"Unknown log columns: {sorted(unknown)}")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    is_new_file = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=LOG_COLUMNS)
        if is_new_file:
            writer.writeheader()
        writer.writerow(row)
