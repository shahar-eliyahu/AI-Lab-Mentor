# Models

This folder holds the trained models that the system can use. Research, training runs and
experiments stay in `notebooks/` and `runs/`. A model is copied here only when it is a candidate
for the system.

| File | In Git | Purpose |
|---|---|---|
| `model_registry.csv` | Yes | One row per model: weights, training source, validation metrics, speed, size, SHA-256 |
| `README.md` | Yes | This guide |
| `*.pt` | No | Model weights (git-ignored, see below) |

The active model is **not** marked in the registry. It is set only in
[`configs/detection.yaml`](../configs/detection.yaml).

## Weights are not backed up by Git

Every file in this folder except `model_registry.csv` and `README.md` is git-ignored. These copies
are kept inside the project for convenience. They are **not** a backup: copy `models/*.pt` to
external storage too, such as a cloud drive or an external disk. The `sha256` column lets you check
a restored file.

## Registry columns

| Column | Meaning |
|---|---|
| `model_id` | Unique ID, `<architecture>_v<version>` in lowercase; also the file name of the weights |
| `version` | Version of this architecture (1, 2, ...); a new training run gets a new version |
| `architecture` | Model family and size, for example YOLO26n |
| `weights_path` | Path to the weights, relative to the project root |
| `sha256`, `file_size_bytes` | Identity of the weights file |
| `params_m`, `gflops` | Model size (millions of parameters) and compute |
| `base_weights` | Pretrained starting point |
| `source_run`, `source_best_epoch` | Original training output the file was copied from |
| `training_notebook` | Notebook that trained the model |
| `dataset` | Data and split used for training |
| `train_date` | Date of the training run |
| `eval_split` | Split the metrics come from (always `valid` until the final test evaluation) |
| `val_precision` ... `val_map50_95` | Validation metrics at default thresholds |
| `val_best_f1_conf` | Confidence threshold with the best mean F1 on valid; used when `confidence: auto` |
| `latency_mean_ms`, `latency_p95_ms`, `fps` | Inference speed |
| `speed_hardware`, `speed_source` | Where and how the speed was measured |
| `notes` | Experiment ID and short remarks |

Fill in only measured results. Leave a cell empty when a value was not measured.

## Adding a new model

1. Train and evaluate the model in a notebook, as usual, with the output in `runs/`.
2. Copy its `best.pt` to this folder as `<architecture>_v<version>.pt`, for example
   `yolo26n_v2.pt`. Do not move or overwrite the original file in `runs/`.
3. Check that the copy is identical:
   `sha256sum runs/<run>/weights/best.pt models/<model_id>.pt`
4. Add one row to `model_registry.csv` with the values from the notebook. Do not change existing
   rows: a retrained model is a new version, never a replacement of an old one.
5. Record the experiment in `PROJECT_TRACKER.md` (Experiment Log).

## Changing the active model

1. Choose a row in `model_registry.csv`.
2. In `configs/detection.yaml`, set `model.id` to its `model_id`. Nothing else changes: the weights
   path comes from the registry, and with `confidence: auto` the threshold follows the model
   (its `val_best_f1_conf`).
3. If `confidence` is set to a number, check that the number still fits the new model, or set it
   back to `auto`. A manual threshold belongs to one model.
4. Record the change and the reason in `PROJECT_TRACKER.md` (Technical Decisions).

To go back, set the previous `model.id` again. The registry and the weights do not change.

## Required behavior of the detection code

The detection code must read the configuration as follows. Every rule is checked at
startup, and any failure stops the program with a clear error message. It never falls back
silently to another model or threshold.

1. **Read** `configs/detection.yaml`, with paths relative to the project root, never to the
   current working directory.
2. **Find the model:** look up `model.id` in the file named by `model.registry`. Exactly one row
   must match. A missing or duplicate `model_id` is an error.
3. **Weights:** take `weights_path` from that row. The file must exist. Check its SHA-256 against
   the `sha256` column, and stop if they differ.
4. **Confidence:**
   - `auto`: use `val_best_f1_conf` from the row. If that cell is empty or not a number from 0
     to 1, stop with an error that asks for a manual value.
   - A number: use it as a manual override. It must be from 0 to 1, inclusive (the same range for
     the registry value).
   - Any other value is an error.
5. **Image size:** use `image_size` for inference. A value different from the training size (640
   for the current models) must be a deliberate choice.
6. **Device:** `auto` means the first CUDA GPU if available, otherwise CPU. `cpu` or a GPU index,
   such as `0`, is used as given.
7. **Log at startup:** model ID, weights path, short hash, confidence and its source (`auto` from
   the registry or manual), image size, the resolved device, number of classes and camera
   settings. This shows what ran without opening any file.

Rules 1-4, 6 and 7 are implemented in `src/config_loader.py`, `src/model_loader.py` and `main.py`
(see `reports/realtime_detection_report.md`). Rule 5 applies once inference is connected.
