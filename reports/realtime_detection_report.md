# Real-Time Detection: Initial Infrastructure Report

**Date:** 2026-12-29
**Scope:** code written after commit `289e493` (not committed yet): `src/`, `main.py`, the
`camera` section of `configs/detection.yaml`, and `tests/`.
**Status:** camera capture, display and model loading work. **YOLO inference is not yet connected
to the video loop.** The model is loaded and verified at startup, but no frame is passed to it.
**Update 2026-12-29:** review findings CR-01 and CR-05 to CR-10 are fixed (section 7). The other
findings stay open for later development.

## Contents

1. [Objective](#1-objective)
2. [Folder and Module Structure](#2-folder-and-module-structure)
3. [Function Responsibilities](#3-function-responsibilities)
4. [Data Flow](#4-data-flow)
5. [Configuration and Model Management](#5-configuration-and-model-management)
6. [Testing](#6-testing)
7. [Code Review Findings](#7-code-review-findings)
8. [Limitations and Next Tasks](#8-limitations-and-next-tasks)

## 1. Objective

This stage builds the skeleton of the real-time application around the selected model
(`yolo26n_v1`, see `reports/modeling_report.md`). The skeleton covers four steps:

- load and validate the configuration;
- find the active model in the registry, verify its weights and load it;
- open the camera and read frames, with an optional horizontal flip;
- show the frames in a window until the user quits with Q, Esc or the window's X button.

Object detection on the frames, drawing boxes and assembly guidance are **not part of this
stage**.

## 2. Folder and Module Structure

```
AI-Lab-Mentor/
├── main.py                  Entry point: startup and the video loop
├── configs/
│   └── detection.yaml       Active model, inference and camera settings
├── models/
│   ├── model_registry.csv   Available models: weights path, SHA-256, metrics
│   ├── README.md            Registry guide and the required loader behavior
│   └── *.pt                 Weights (git-ignored)
├── src/
│   ├── __init__.py          Empty; makes src a package
│   ├── config_loader.py     Reads and validates detection.yaml
│   ├── model_loader.py      Registry lookup, SHA-256 check, confidence, device, YOLO loading
│   ├── camera.py            Opens the camera and reads frames
│   ├── visualizer.py        OpenCV window: create, show, check, close
│   └── detector.py          Empty placeholder for the future inference code
└── tests/
    ├── helpers.py           Shared test helpers (valid config, temporary registry and weights)
    ├── test_config_loader.py
    ├── test_model_loader.py
    ├── test_camera.py
    ├── test_visualizer.py
    └── test_main.py
```

Dependencies, all already installed: PyYAML 6.0.5, OpenCV (`opencv-python` 5.1.0), NumPy 2.5.5,
PyTorch 2.11.0+cu128 and Ultralytics 8.4.244, on Python 3.12.2.

## 3. Function Responsibilities

| Module | Function | Responsibility | Errors raised |
|---|---|---|---|
| `config_loader` | `PROJECT_ROOT`, `CONFIG_PATH` | Project root (parent of `src/`) and the default config path | - |
| | `is_valid_confidence` | The only definition of the confidence range: a number (not bool) from 0 to 1, inclusive. Used for the config value and the registry value | - |
| | `validate_model_config` | `id` and `registry` are non-empty strings | `ValueError` |
| | `validate_inference_config` | `confidence` is `"auto"` or a number in [0, 1]; `image_size` is a positive int; `device` is `"auto"`, `"cpu"` or a digit string | `ValueError` |

Every validation message names the setting, shows the invalid value and says what is expected.
For example: `Invalid inference.confidence: 1.5 (expected 'auto' or a number from 0 to 1)`.

| Module | Function | Responsibility | Errors raised |
|---|---|---|---|
| | `validate_camera_config` | `index` is an int ≥ 0; `flip_horizontal` is a bool | `ValueError` |
| | `validate_config` | Top level is a dict; validates the three sections | `ValueError` |
| | `load_config(config_path=CONFIG_PATH)` | Reads the given YAML file (default `configs/detection.yaml`) with `yaml.safe_load`, validates it, returns the dict | `FileNotFoundError`, `yaml.YAMLError`, `ValueError` |
| `model_loader` | `get_model_record` | Reads the registry (`utf-8-sig`, so files with a BOM are also read). Exactly one row with `model_id` must match; separate messages for a missing ID (with the available IDs) and a duplicate ID (with the count) | `ValueError`, `FileNotFoundError`, `KeyError` |
| | `verify_weights` | Weights file exists; its SHA-256 equals the registry value (the mismatch message shows both hashes); returns the absolute path | `FileNotFoundError`, `ValueError` |
| | `resolve_confidence` | A number → range check, used as given; `auto` → `val_best_f1_conf` from the registry, which must be a number from 0 to 1. Otherwise the error names the model and the cell and asks for a manual value | `ValueError` |
| | `resolve_device` | `auto` → `cuda:0` or `cpu`; `cpu`; digit → `cuda:<n>` if CUDA and that GPU exist (message gives the GPU count) | `RuntimeError`, `ValueError` |
| | `load_model` | Runs the four steps in order, then `YOLO(path)` and `.to(device)`; returns `(model, model_record, confidence, device)` | as above |
| `camera` | `open_camera` | `cv2.VideoCapture(index)`; releases and raises if it did not open | `RuntimeError` |
| | `read_frame` | Reads one frame; flips it horizontally if requested | `RuntimeError` |
| `visualizer` | `create_window` | Resizable window (`WINDOW_NORMAL`) at the frame's size | - |
| | `show_frame` | `imshow`, then `waitKey(delay)`; returns the key code masked to 8 bits | - |
| | `is_window_open` | `WND_PROP_VISIBLE ≥ 1`; `False` if the window no longer exists | - |
| | `close_windows` | `destroyAllWindows` | - |
| `main` | `print_startup_summary` | Prints model ID, weights path, short SHA-256, confidence and its source (auto or manual), image size, device, number of classes, camera settings | - |
| | `main` | Startup, summary, video loop, release in `finally` | propagates |

## 4. Data Flow

```
configs/detection.yaml ──load_config(path)──► config (dict, validated)
                                           │
              models/model_registry.csv ◄──┤ model.id
                         │                 │
             get_model_record ──► record ──┼─► verify_weights ──► weights path (hash checked)
                                           ├─► resolve_confidence ──► confidence (float)
                                           └─► resolve_device ──► "cuda:0" | "cpu"
                                                     │
                                     YOLO(path).to(device) ──► model   (loaded, NOT used yet)
                                                     │
                     print_startup_summary(config, model, record, confidence, device)

camera.index ──open_camera──► VideoCapture
                                  │
             ┌──────── loop ──────┤
             │      read_frame(flip_horizontal) ──► frame
             │      show_frame(frame) ──► key
             │      key in {q, Q, Esc}  or  window closed (X) ──► exit
             └────────────────────┘
finally: camera.release(), close_windows()
```

Startup is fail-fast. The model is verified and loaded before the camera opens. Any error in the
configuration, the registry or the weights stops the program before a camera or window exists. The
loop checks the window right after `waitKey` and before the next `imshow`, so a window closed with
X is not recreated.

## 5. Configuration and Model Management

`configs/detection.yaml` remains the single source of truth for the active model:

| Key | Value | Used by |
|---|---|---|
| `model.id` | `yolo26n_v1` | `get_model_record` |
| `model.registry` | `models/model_registry.csv` | `get_model_record` |
| `inference.confidence` | `auto` (→ 0.422 from the registry) | `resolve_confidence` |
| `inference.image_size` | 640 | validated only; **not used yet** (no inference) |
| `inference.device` | `auto` | `resolve_device` |
| `camera.index` | 0 | `open_camera` (new section) |
| `camera.flip_horizontal` | `false` | `read_frame` (new section) |

- **Changing the model** requires only `model.id`. The weights path, hash and default confidence come
  from the registry. This was checked with both registered models (section 6.2).
- **Weights** are referenced only through the registry, relative to `PROJECT_ROOT`, so the program
  does not depend on the working directory. The SHA-256 check runs before `YOLO()` is called. This
  also prevents Ultralytics from trying to download a model whose file is missing.
- **Comparison with `models/README.md` (required loader behavior):** rules 1 to 4, 6 and 7 are
  implemented. Rule 4 now states the inclusive range 0 to 1, as the code does (CR-07). Rule 7
  lists the printed items (CR-08). Rule 5 (image size) has no effect until inference exists.
- **Startup output** (verified with the real model, without the camera):

  ```
  Model: yolo26n_v1
  Weights: models/yolo26n_v1.pt
  SHA-256: 07bb6fa04a6e (verified)
  Confidence: 0.422 - auto (registry val_best_f1_conf)
  Image size: 640
  Device: cuda:0
  Number of classes: 61
  Camera: 0 | flip horizontal: False
  ```

## 6. Testing

### 6.1 Automated tests (verified)

Run from the project root: `python -m unittest discover -s tests -v`

**Result after the fixes (2026-12-29): 113 tests, all passed (`OK`), in 0.11-0.16 s.** Many tests
check several values with `subTest`. In the first review run there were 96 tests: 95 passed and 1
expected failure, which documented bug CR-01. CR-01 is now fixed, so `@unittest.expectedFailure`
was removed and the test passes as an ordinary test.

The tests do not need a camera, a GPU or trained weights:

- `cv2.VideoCapture`, every OpenCV GUI call, `torch.cuda` and `YOLO` are mocked;
- the registry and the weights are small files in a temporary folder, with `PROJECT_ROOT` patched
  to point there;
- the loop tests in `test_main.py` mock every function that `main()` calls;
- `cv2.flip` runs for real, on a small NumPy array.

| File | Tests | What is covered |
|---|---|---|
| `test_config_loader.py` | 41 | The three original tests, kept with an updated fixture; structure and missing sections; every field's valid, invalid and boundary values (bool, NaN, strings, quoted and unquoted device); `is_valid_confidence`, including 0 and 1 inclusive; message content (setting name and value); `load_config(path)` with temporary files (valid, empty, list, syntax error, missing file, string path); the default path; the real `detection.yaml` |
| `test_model_loader.py` | 37 | Registry: found, missing ID (message lists the available IDs), duplicate ID (message gives the count), empty, case, spaces, missing file, missing column, BOM; dynamic switching by `model.id` only; weights: valid, missing, directory, SHA-256 mismatch (both hashes in the message), empty hash, uppercase hash; confidence: auto, manual, int, boundaries 0 and 1, out of range, invalid registry values (empty, text, out of range, NaN, inf) with a clear message; device: auto with and without GPU, cpu, index, no CUDA, index out of range; `load_model` with mocked YOLO: returned record, no load after a hash mismatch; the real registry (CSV only) |
| `test_camera.py` | 9 | Open success and failure (released, error names the index); read without flip, with flip (mirror check), double flip; failed read raises and does not flip |
| `test_visualizer.py` | 11 | `imshow` and `waitKey` arguments; key codes (q, Q, Esc, no key = 255, extended codes); window visible, closed (0 or -1), destroyed (`cv2.error`); window size from color and grayscale frames; `destroyAllWindows` |
| `test_main.py` | 15 | Quitting with q, Q, Esc and X; other keys keep the loop running; window created once from the first frame; camera settings come from the config; release and close after a read error, a first-frame error and Ctrl+C; startup order (model before camera); startup summary with auto and manual confidence, printed before the camera opens, and with only the short hash; the model is not called in the loop |

The original test `test_valid_config` **failed before this review**. Its fixture had no `camera`
section, which `validate_config` has required since the camera settings were added. Only the
fixture was changed, now shared through `tests/helpers.py`. The three test names and their intent
are unchanged.

### 6.2 Manual checks run during the review (verified)

Read-only. No camera, no window, no inference.

| Check | Result |
|---|---|
| `load_config()` on the real `detection.yaml` | Valid; camera `{index: 0, flip_horizontal: false}` |
| `resolve_device` with `device: auto` | `cuda:0` (RTX 3050 Ti) |
| `load_model` with `model.id: yolo26n_v1` | Hash OK, confidence 0.422, parameters on `cuda:0`, 61 classes |
| `load_model` with `model.id: yolo26s_v1` (in memory, file unchanged) | Hash OK, confidence 0.361, parameters on `cuda:0`, 61 classes |
| After the fixes: `print_startup_summary` with the real `yolo26n_v1` | Output as in section 5 |
| After the fixes: real error messages | `Model ID not found in model_registry.csv: 'YOLO26n_v1' (available: yolo26n_v1, yolo26s_v1)`; `Invalid inference.device: 0 (expected 'auto', 'cpu' or a quoted GPU index such as '0')`; empty registry confidence → message asking to set `inference.confidence` |
| Ultralytics 8.4.244 source, `BasePredictor.setup_model` | Builds `AutoBackend(device=self.args.device)`; with no device given, the GPU is preferred (CR-03) |

### 6.3 Not verified yet (needs a manual run of `python main.py`)

The reviewer did not open the camera or show a window. These behaviors are covered only by mocked
tests and still need a manual check on the real camera:

- The camera opens at index 0 and frames are shown at the expected size and speed.
- `flip_horizontal: true` corrects a mirrored image.
- Q, Esc and the X button close the program, and the camera is released (its light turns off).
- The quit key with a Hebrew keyboard layout (CR-12).
- Behavior when the camera is unplugged during the loop (CR-11).

## 7. Code Review Findings

Severity: **High** = wrong results or a crash in normal use; **Medium** = fails in a realistic but
less common case; **Low** = clarity, maintainability or small mismatches. Type: **Bug**,
**Improvement**, **Future** (relevant when the next capabilities are built). No system code was
changed during the review. CR-01 and CR-05 to CR-10 were then fixed with the user's approval;
the **Status** column shows this.

### 7.1 Bugs

| ID | Severity | Location | Finding | Evidence | Fix | Status |
|---|---|---|---|---|---|---|
| CR-01 | Medium | `model_loader.get_model_record` | A registry saved by Excel as "CSV UTF-8" begins with a BOM. The first header is then read as `\ufeffmodel_id`, and the lookup fails with `KeyError: 'model_id'` before it reaches the clear "exactly one model" error | `test_registry_saved_with_bom` (was an expected failure); reproduced directly | The registry is opened with `encoding="utf-8-sig"`, which also reads plain UTF-8 | **Fixed**; test passes without `expectedFailure` |
| CR-02 | Medium (test) | `tests/test_config_loader.py` | The original `test_valid_config` failed: its fixture had no `camera` section | Failed before the review; passes after the fixture update | Fixture updated (test file only) | **Fixed** |

### 7.2 Improvements

| ID | Severity | Location | Finding | Suggestion / fix | Status |
|---|---|---|---|---|---|
| CR-04 | Low | `validate_inference_config` | `device: 0` written without quotes in YAML is an int and is rejected, although `0` is the natural way to write it. The comment in the YAML file shows `"0"` with quotes | Accept a non-negative int | Open. The message now explains that the GPU index must be quoted (CR-05) |
| CR-05 | Low | all validators, `get_model_record` | Error messages did not show the invalid value. `get_model_record` gave the same message for a missing and a duplicate ID and did not list the available IDs | Every validation message names the setting, the value and what is expected. Separate messages for a missing ID (with the available IDs) and a duplicate (with the count). The SHA-256 mismatch shows both hashes, and the device errors give the GPU count | **Fixed** |
| CR-06 | Low | `resolve_confidence` | `auto` with an empty `val_best_f1_conf` stopped with Python's message `could not convert string to float: ''` | One message for an empty, text or out-of-range registry value. It names the model and the cell and asks to set `inference.confidence` to a number | **Fixed** |
| CR-07 | Low | `validate_inference_config`, `resolve_confidence`, `models/README.md` | The code accepted 0 and 1, while the README said 0 < confidence < 1 | One rule, 0 to 1 inclusive, defined once in `is_valid_confidence` and used for the config value and the registry value. README rule 4 was updated. The YAML comment ("between 0 and 1") was left unchanged, because the config file is outside this change | **Fixed** |
| CR-08 | Low | `main.py` | The startup output lacked the weights path, a short hash, the source of the confidence and the image size (README rule 7) | `print_startup_summary` prints all of them, plus the camera settings. `load_model` also returns the registry record, so the registry is not read twice | **Fixed** |
| CR-09 | Low | `main.py` lines 3-6, several files | The visualizer functions were imported three times (DRY), and there were runs of empty lines | One import statement; empty runs removed (at most two blank lines between functions) | **Fixed** |
| CR-10 | Low | `config_loader` | `load_config()` took no path, so tests had to patch the module constant | `load_config(config_path=CONFIG_PATH)`; the default behavior is unchanged. `PROJECT_ROOT` stays in `config_loader` (YAGNI) | **Fixed** |
| CR-11 | Low | `camera.read_frame`, `main` | One failed read ends the program with a traceback. Some webcams return empty frames for a moment after opening, or on a USB hiccup (not observed with this camera) | Decide the policy after the manual test: for example allow a few consecutive failures, or print one clear message | Open |
| CR-12 | Low | `main.py` quit keys | `waitKey` returns the typed character. With a Hebrew keyboard layout the Q key types `/`, so only Esc and X close the window (expected OpenCV behavior; not tested on this machine) | Mention it in the on-screen help, or also accept `/` | Open |
| CR-13 | Low | `main.py` | Startup errors (config, hash, camera) are shown as full tracebacks | Optional: catch the known error types in `if __name__ == "__main__"` and print one line | Open |
| CR-14 | Low | `visualizer.close_windows` | On some OpenCV GUI backends a window closes only after one more `waitKey` call following `destroyAllWindows` (not observed; Windows backend) | Add `cv2.waitKey(1)` only if a window stays open in the manual test | Open |
| CR-15 | Nit | `src/detector.py` | Empty file (placeholder) | Fine as a marker; fill it in the next stage | Open |

### 7.3 Future (when inference is connected)

| ID | Severity | Finding | Recommendation |
|---|---|---|---|
| CR-03 | High (once inference is added) | `model.to(device)` does not set the device for prediction. `BasePredictor.setup_model` builds its backend with `device=self.args.device` (checked in the Ultralytics 8.4.244 source), and with no device given it prefers the GPU. `device: cpu` would then be ignored. The same applies to `conf` and `imgsz`, which `predict` does not read from the loader | Pass `conf=confidence`, `imgsz=image_size` and `device=device` to every `predict`/`track` call. Add a test that checks these arguments |
| F-01 | - | `load_model` now returns a 4-tuple (model, record, confidence, device). Inference will also need `image_size` | If one more value is needed, replace the tuple with a small dataclass (for example `LoadedModel`) |
| F-02 | - | The number of classes is printed but not checked | Optional: check that `len(model.names)` is 61 and that the names match `data.yaml` |
| F-03 | - | Speed in the loop is not measured | Show FPS on the frame; LIM-07 and FE-11 need it on the target device |

### 7.4 Design assessment

- **Separation of responsibilities (SRP):** clear. Each module has one concern: configuration,
  model, camera or display. `main.py` only wires them together. `model_loader` has four small
  steps, but they all serve "which verified model runs, and how". Splitting it now would add files
  without benefit.
- **KISS / YAGNI:** good. There are plain functions, no classes and no framework. The empty
  `detector.py` is the only speculative element.
- **DRY:** the duplicate imports in `main.py` (CR-09) were the only repetition and are removed. The
  confidence range is defined once (`is_valid_confidence`) and applied to both the config value and
  the registry value.
- **Error handling:** fail-fast everywhere, with the right exception types and no silent fallback,
  as `models/README.md` requires. After CR-05 and CR-06, each message names the setting and shows
  the value.
- **Resources:** the camera is released when opening fails and in `finally` (also on Ctrl+C), and
  windows are closed in `finally`. The camera opens only after the model loaded successfully.
- **Type checks:** `type(x) is int` and `type(x) in (int, float)` correctly reject YAML booleans
  (`true` is an `int` in Python).

## 8. Limitations and Next Tasks

**Limitations of the current stage**

- **YOLO inference is not connected to the video loop.** No detection, boxes or labels are shown.
- `inference.image_size` is validated but not used.
- The camera, the window and the quit paths are verified only with mocks (section 6.3).
- The confidence threshold 0.422 is still preliminary until camera tests (FE-01).
- The program has no command-line options; the config path is fixed.

**Next tasks (suggested order)**

1. Manual run of `python main.py`: the checks in section 6.3.
2. Open review findings, to be decided during further development: CR-04 (unquoted GPU index),
   CR-11 to CR-15, and CR-03 together with inference.
3. Implement `detector.py`: inference per frame, with `conf`, `imgsz` and `device` passed explicitly
   (CR-03), and boxes drawn by the visualizer.
4. Measure FPS in the loop (F-03) and tune the confidence threshold on real camera frames (FE-01).
5. Add tests for the detector with a mocked model, following the pattern in `test_model_loader.py`.
