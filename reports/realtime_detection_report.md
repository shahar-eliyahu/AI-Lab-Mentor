# Real-Time Detection Report

**Last updated:** 2026-12-29

| Part | Commit | Status |
|---|---|---|
| Infrastructure: configuration, model loading, camera, OpenCV window (removed later), tests | `9036a2c` (pushed) | Complete; review fixes CR-01, CR-05 to CR-10 included |
| Inference in the video loop: `detector.py`, `pipeline.py` | not committed | Written by the user; detection works in the user's manual camera test |
| Desktop interface (PySide6), shared frame processing, performance measurement | not committed | Implemented after the review (CR-16 to CR-20); manual check pending (section 8.4) |
| Single entry point: the desktop interface in `main.py`; OpenCV window removed | not committed | Works with the real camera (user, section 8.3) |
| Interface readability: resizable panel (splitter), larger text, metric tiles, clearer table | not committed | 166 automated tests pass (section 8.1); manual look pending (section 8.4) |

**YOLO inference is connected to the video loop.** The PySide6 desktop interface is the only
interface of the system, and it has one run command, from the project root:

```
python main.py
```

The earlier OpenCV window (the development tool) and the separate `gui.py` entry point were removed
(2026-12-29, user decision): see section 2.

## Contents

1. [Objective](#1-objective)
2. [Folder and Module Structure](#2-folder-and-module-structure)
3. [Function Responsibilities](#3-function-responsibilities)
4. [Data Flow](#4-data-flow)
5. [Desktop Interface](#5-desktop-interface)
6. [Performance Measurement](#6-performance-measurement)
7. [Configuration and Model Management](#7-configuration-and-model-management)
8. [Testing](#8-testing)
9. [Code Review Findings](#9-code-review-findings)
10. [Limitations and Next Tasks](#10-limitations-and-next-tasks)

## 1. Objective

The goal is to run the selected model (`yolo26n_v1`, see `reports/modeling_report.md`) live on
camera frames. Every run should be traceable: which model, which weights and which settings.
The work builds the parts the later MVP will need:

- load and validate the configuration; find the active model in the registry, verify its weights
  and load it **once**;
- capture frames, detect components and draw boxes, names and confidence scores;
- a desktop interface that stays responsive during inference and shows the model settings, the
  measured speed and the current detections.

Not part of this stage: tracking, hand detection, changing the threshold at run time, an AI
assistant, ESP32 integration, and saving images, video or results. Assembly guidance is not part
of it either.

## 2. Folder and Module Structure

```
AI-Lab-Mentor/
├── main.py                    The only entry point: loads the model, opens the desktop window
├── configs/detection.yaml     Active model, inference and camera settings
├── models/
│   ├── model_registry.csv     Available models: weights path, SHA-256, metrics
│   ├── README.md              Registry guide and the required loader behavior
│   └── *.pt                   Weights (git-ignored)
├── src/                       No Qt imports anywhere in src/ except src/ui/
│   ├── config_loader.py       Reads and validates detection.yaml
│   ├── model_loader.py        Registry lookup, SHA-256 check, confidence, device, YOLO loading
│   ├── camera.py              Opens the camera and reads frames
│   ├── detector.py            Inference on one frame; Detection dataclass
│   ├── visualizer.py          Drawing (draw_detections)
│   ├── pipeline.py            DetectionSettings, FrameResult, build_settings, warm_up_model, process_frame
│   ├── performance.py         FpsMeter, RollingAverage
│   └── ui/
│       ├── detection_worker.py  QThread that runs process_frame; FrameUpdate; to_qimage
│       └── main_window.py       Main window: video view, information panel, Start / Stop
└── tests/                     unittest, 166 tests (section 8)
```

**Dependencies:**
- PySide6 6.12.1 (Qt 6.12.1), new. It is installed together with `PySide6_Addons`,
  `PySide6_Essentials`, `shiboken6` and the two packages it requires itself, `PySide6_Pdf` and
  `PySide6_WebEngine`.
- Existing: PyYAML 6.0.5, `opencv-python` 5.1.0, NumPy 2.5.5, PyTorch 2.11.0+cu128 and
  Ultralytics 8.4.244, on Python 3.12.2.

`requirements.txt` was converted from UTF-16 to UTF-8. All 124 earlier entries are unchanged, and
the 6 PySide6 entries were added, for 130 in total.

**Dependency direction:**
- `src/ui/` → `src/pipeline.py` → `camera`, `detector`, `visualizer`.
- The pipeline and the detector do not know that a desktop interface exists.

**Simplification to one entry point (2026-12-29).** The desktop interface became the main and
only interface, so, following KISS, DRY and YAGNI:

- The interface startup moved from `gui.py` to `main.py`, and `gui.py` was deleted.
- The OpenCV display loop `run_detection_pipeline` and the constant `QUIT_KEYS` were removed from
  `pipeline.py`.
- The OpenCV window functions `create_window`, `show_frame`, `is_window_open` and `close_windows`
  were removed from `visualizer.py`.

These were checked with a search before removal: nothing else used them. Kept, because the
interface needs them: `draw_detections`, `process_frame`, `warm_up_model`, `build_settings`, the
camera functions and the startup summary in the console (rule 7 in `models/README.md`). The
interface design, the detection behavior and the model settings are unchanged.

## 3. Function Responsibilities

**Configuration and model** (unchanged since `9036a2c`)

| Module | Function | Responsibility | Errors raised |
|---|---|---|---|
| `config_loader` | `is_valid_confidence` | The only definition of the confidence range: a number (not bool) from 0 to 1, inclusive | - |
| | `validate_*_config`, `validate_config` | Validate the `model`, `inference` and `camera` sections; every message names the setting and the value | `ValueError` |
| | `load_config(config_path=CONFIG_PATH)` | Reads and validates the YAML file (default `configs/detection.yaml`) | `FileNotFoundError`, `yaml.YAMLError`, `ValueError` |
| `model_loader` | `get_model_record` | Registry (`utf-8-sig`); exactly one row per `model_id`; separate messages for missing and duplicate IDs | `ValueError`, `FileNotFoundError`, `KeyError` |
| | `verify_weights` | Weights exist and match the registry SHA-256 | `FileNotFoundError`, `ValueError` |
| | `resolve_confidence`, `resolve_device` | `auto` or manual threshold; `auto`, `cpu` or GPU index | `ValueError`, `RuntimeError` |
| | `load_model` | The steps above, then `YOLO(path).to(device)`; returns `(model, model_record, confidence, device)` | as above |

**Frames and detection**

| Module | Function / class | Responsibility |
|---|---|---|
| `camera` | `open_camera`, `read_frame` | Open (release on failure); read one frame, optional horizontal flip |
| `detector` | `Detection` (frozen dataclass) | `class_name`, `confidence`, `box` (x1, y1, x2, y2 in pixels), with no Ultralytics types |
| | `detect_components` | `model.predict(source, conf, imgsz, device, verbose=False, save=False)`; returns the first `Results` |
| | `to_detections` | `Results` → list of `Detection`, highest confidence first |
| `visualizer` | `draw_detections` | `result.plot()`: boxes, names and confidence on a copy of the frame |
| `pipeline` | `DetectionSettings` (frozen dataclass) | Resolved settings: model ID, confidence, image size, device, camera index, flip |
| | `FrameResult` (frozen dataclass) | `annotated_frame`, `detections`, `inference_ms`, `frame_ms` |
| | `build_settings` | Config, registry record and resolved values → `DetectionSettings` |
| | `warm_up_model` | One inference on a blank image of `image_size` |
| | **`process_frame`** | **The single per-frame logic:** read → detect → convert → draw, with timing. Used by the desktop worker |
| `performance` | `FpsMeter` | Frame rate over the last 30 frames; the clock can be injected for tests |
| | `RollingAverage` | Mean of the last 30 values |

**Desktop interface**

| Module | Function / class | Responsibility |
|---|---|---|
| `ui.detection_worker` | `DetectionWorker(QThread)` | In `run()`: warm-up, open the camera, `process_frame` loop with measurements, release in `finally`. Signals `frame_ready(FrameUpdate)`, `status_changed(str)`, `error_occurred(str)`, and QThread's own `finished` |
| | `request_stop`, `frame_displayed` | Non-blocking stop request; acknowledgement from the interface that it showed the last frame |
| | `FrameUpdate` (frozen dataclass) | One frame as a `QImage` together with its detections and metrics |
| | `to_qimage` | BGR NumPy frame → `QImage` that owns a copy of the pixels |
| `ui.main_window` | `MainWindow` | Starts and stops one worker, shows frames, metrics, detections and status, handles closing |
| | `VideoView` | Shows the latest frame scaled to the widget, keeping the aspect ratio |
| | `format_number` | Measurement as text, `—` when not yet available |
| `main` | `main` | `QApplication`, `load_config` and `load_model` **once**, error dialog on failure, console summary, `build_settings`, `MainWindow` |
| | `print_startup_summary` | Prints the model, weights, short hash, confidence and its source, image size, device, classes and camera (rule 7) |

## 4. Data Flow

```
configs/detection.yaml ─► load_config ─► config
models/model_registry.csv ─► load_model(config) ─► model, record, confidence, device     (once)
                                     │
                  build_settings ─► DetectionSettings (immutable)
                                     │
                                     │
             main.py: MainWindow ── Start ──► DetectionWorker (QThread)
                                                │ warm_up_model
                                                │ open_camera
                     process_frame(camera, model, settings) ◄─┘ loop until Stop
                           read_frame ─► detect_components ─► to_detections, draw_detections
                           └─► FrameResult(annotated_frame, detections, inference_ms, frame_ms)

Worker → interface (queued Qt signal, at most one frame waiting):
   FrameUpdate(QImage, detections, mean inference ms, mean frame ms, processing FPS)
   MainWindow: show image + metrics + table from the same update ─► worker.frame_displayed()
```

## 5. Desktop Interface

**Layout (dark theme, all text in English)**

- **Left:** a large video view. The frame is scaled to the available space and keeps the camera's
  aspect ratio, also while the window or the splitter is resized. Before the first frame it shows
  "Press Start to open the camera".
- **Between them, a `QSplitter`:** drag the handle to change the width of the two panels. The
  information panel opens at 440 px and can be dragged from 360 to 720 px. Neither panel can be
  collapsed, and extra window width goes to the video.
- **Right**, the information panel, from top to bottom. It scrolls vertically if the window is too
  short:
  - **Start** and **Stop** buttons;
  - **Model:** Model ID, Device, Confidence threshold, Image size;
  - **Status:** System (Idle, Starting, Warming up, Opening camera, Running, Stopping, Stopped,
    Error) and Camera (Closed, Opening, Open), colored by state, with a line for error messages;
  - **Performance:** four tiles, Processing FPS, Display FPS, Inference latency and Frame time,
    each a small caption over a large value (28 px, bold);
  - **Detections:** number of components in the frame and a table of Component and Confidence,
    highest first. Rows are 34 px with alternating colors and no grid lines. Confidence is
    right-aligned under a right-aligned header, and a long name is cut with "…" and shown in
    full in its tooltip.
- **Text:** body text 15 px (was 13), group titles and table headers 13–14 px in a muted color;
  dark scroll bars to match the theme.
- **Size:** the window can be resized freely. It opens at 1280 × 760 and the minimum is 820 × 520.
- **Readability change (2026-12-29):** only `src/ui/main_window.py` changed (layout, stylesheet,
  table settings). Detection, measurement, camera handling and the worker thread are unchanged,
  and so are the names of the widgets and the values they show.

**Engineering decisions**

| Requirement | Solution |
|---|---|
| Model loaded once | `main.py` loads it before the window opens; every Start reuses the same object. Only one thread uses it at a time |
| Interface does not freeze | Camera reads and inference run in `DetectionWorker` (a `QThread`). Qt signals carry the results to the interface thread. `QPixmap` is created only in the interface thread |
| One camera at a time | Start is disabled from the moment it is clicked until the worker's `finished` signal (camera released). A second `start_detection()` is ignored while a worker exists |
| No queue build-up | The worker sends a frame only after the interface called `frame_displayed()` for the previous one, so at most one frame waits. Frames processed in between are measured but not sent |
| Image and detections in sync | They travel together in one `FrameUpdate`; the interface updates the image, metrics and table in one slot |
| No disk output | `predict(save=False)`; no file is written anywhere in the code |
| Release in every case | The worker releases the camera in `finally`, after Stop, a read error, a model error or a camera error. A camera that failed to open is released by `open_camera` itself |
| Stopping and closing | Stop is non-blocking. Closing the window asks the worker to stop and waits up to 3 s. **If the thread is still running after the timeout, it is not destroyed:** the window stays open, explains this, and closes itself when `finished` arrives |
| Errors | Startup errors (configuration, registry, weights) appear in a dialog and no window opens. Run-time errors appear in the panel with status "Error" |

**Why `QThread.run()` and not a worker object moved to a thread:** the work is one blocking loop.
Overriding `run()` is the simplest form of this in Qt (KISS). The loop never needs the thread's
own event loop.

## 6. Performance Measurement

| Value | What it measures | Where |
|---|---|---|
| Inference latency | `perf_counter` around `model.predict` only. This includes Ultralytics' preprocessing (letterbox), the network and postprocessing (NMS). It is accurate on the GPU because the results are copied to the CPU before `predict` returns, and Ultralytics synchronizes the device in its profiler (checked in its source) | `process_frame` |
| Frame time | The whole frame in the worker: camera read, inference, conversion and drawing. This is the "total processing time", kept separate from inference | `process_frame` |
| Processing FPS | Frames completed by the worker per second, including frames that were not displayed | Worker, `FpsMeter` |
| Display FPS | Frames actually shown per second | Window, `FpsMeter` |

- Latency and frame time are shown as the mean of the last 30 frames, and the FPS values over the
  last 30 frames, so the numbers do not jump.
- Each Start creates new meters, and a warm-up inference runs before measuring (LIM-11). The
  check in section 8.2 shows why this matters: the first inference without warm-up took about
  1,040 ms, and later ones about 12 ms.
- **Processing and display FPS differ** when the interface cannot keep up. The worker then drops
  frames instead of queueing them, so display FPS falls below processing FPS. Similar values
  suggest that few frames, or none, were skipped, but do not prove it: both are rolling rates over
  different 30-frame windows, and no counter of skipped frames exists. Frames dropped by the camera
  driver before `read()` are not visible to either value.
- With a real camera, frame time includes the time spent waiting for the camera's next frame. The
  camera's own frame rate (often 30 FPS) can therefore limit processing FPS, even when inference is
  much faster.

## 7. Configuration and Model Management

`configs/detection.yaml` is the single source of truth: `model.id`, `model.registry`,
`inference.confidence`, `inference.image_size`, `inference.device`, `camera.index` and
`camera.flip_horizontal`.

- `build_settings` resolves them once into an immutable `DetectionSettings`, which the worker passes
  to `process_frame`.
- The desktop panel shows exactly these resolved values.
- `inference.image_size` is used now: it is passed to `predict` as `imgsz`, and it sets the size of
  the warm-up image.
- The rules in `models/README.md` are unchanged and all apply. Rule 5 (image size) now takes effect.
- Changing the model still requires only `model.id`. Verified at `9036a2c` with both registered
  models.

## 8. Testing

### 8.1 Automated tests (verified)

Run from the project root: `python -m unittest discover -s tests -v`

**Result (2026-12-29, after the readability change): 166 tests, all passed (`OK`), in about
0.7 s.** The suite was run three times in a row with the same result.

- The readability change added 9 layout tests in `test_main_window.py` (157 → 166).
- The single-entry-point change before it went from 180 to 157:
  - The 23 tests of the removed OpenCV code were deleted with it: 11 window tests in
    `test_visualizer.py` (`show_frame`, `is_window_open`, `create_window`, `close_windows`) and
    12 loop tests in `test_pipeline.py` (`run_detection_pipeline`: quit keys, closing with X, window
    creation, showing the frame, release after errors and Ctrl+C).
  - The 2 tests of `test_gui.py` moved into `test_main.py`, which now tests the new entry point.
  - **Checked before the commit:** every deleted test exercised only a removed function. A search
    finds no remaining use of those functions in `src/`, `tests/` or `main.py`. The behavior that
    the interface still needs is tested elsewhere: frame processing in `test_pipeline.py`, camera
    release in `test_detection_worker.py`, startup errors in `test_main.py`.
  - Count: 41 + 37 + 9 + 1 + 7 + 8 + 10 + 13 + 24 + 7 = 157, plus 9 new layout tests = 166.
- Before the desktop interface was added, 15 tests in `test_main.py` failed (CR-16), because the loop
  had moved from `main.py` to `pipeline.py`.

No camera, GPU, trained weights or visible window is needed:

- Qt runs on the `offscreen` platform.
- The camera, `torch.cuda` and YOLO are mocked. The registry and weights
  are temporary files.
- **The worker tests run the real `QThread`.** The fake input produces numbered frames: the pixel
  value and the detection name carry the same number. This shows that every image arrives with its
  own detections.

| File | Tests | What is covered |
|---|---|---|
| `test_config_loader.py` | 41 | Unchanged (validation, messages, `load_config(path)`, the real config) |
| `test_model_loader.py` | 37 | Unchanged (registry, SHA-256, confidence, device, `load_model`, the real registry) |
| `test_camera.py` | 9 | Unchanged |
| `test_visualizer.py` | 1 | `draw_detections` (the OpenCV window tests were removed with the window) |
| `test_detector.py` | 7 (new) | `predict` arguments, including `save=False`; `to_detections`: names, rounding, types, order, empty result, repeated class; `Detection` is immutable |
| `test_pipeline.py` | 8 (new) | `build_settings`; `DetectionSettings` is immutable; `process_frame`: outputs, settings passed on, **inference time separate from frame time** (fake clock: 25 ms and 50 ms), errors before and during detection; warm-up image |
| `test_performance.py` | 10 (new) | FPS: fewer than two frames, constant rate, sliding window, equal timestamps, reset; rolling average: mean, window, reset |
| `test_detection_worker.py` | 13 (new) | **Real thread:** work runs off the main thread; clean stop; camera opened once and released once; status order; warm-up before camera; image and detections from the same frame; metrics; **at most one frame waits** (30+ frames processed, 1 sent without acknowledgement); acknowledgement releases the next frame; stop before start. Errors: camera open failure (nothing to release), read failure while running (camera released, thread ends by itself), warm-up failure (camera never opened). `to_qimage`: size, BGR order, own copy of the pixels, non-contiguous input |
| `test_main_window.py` | 33 (new) | Initial state and model information; resizing; **layout:** panel opens at 440 px, splitter drag changes it, limits 360–720 px, panels cannot collapse, extra width goes to the video, the video keeps its aspect ratio after each drag, metric values at least 10 px larger than body text, table row height and no grid, tooltip with the full name; start creates and starts exactly one worker; a second Start is ignored; status from the worker; Stop (non-blocking, "Stopping" kept until `finished`, buttons); restart reuses the same model; errors shown and cleared; frame updates the view, metrics and table; table shrinks; display FPS measured in the window; reset on Start; a late frame after `finished` is ignored; closing with no worker and while running; **close timeout: the running thread is kept, the window stays open and closes when `finished` arrives**; aspect ratio of the video view; **integration with the real worker thread** (Start → Running → table → Stop → camera released; closing while running releases the camera) |
| `test_main.py` | 7 (rewritten) | The entry point: model loaded once and the window shown; the window receives the model and the resolved settings; startup summary (auto and manual confidence) printed before the window is created; a model or configuration error shows a dialog, returns 1 and opens no window |

### 8.2 Checks with the real model and a synthetic camera (verified)

These checks used the real `yolo26n_v1` on `cuda:0`, the real `DetectionWorker` thread and the real
`MainWindow` (offscreen). The camera was replaced by synthetic noise frames of 640 × 480. **No
dataset image was used, and the test split was not touched.**

| Check | Result |
|---|---|
| `process_frame`, first frame without warm-up | Output 480 × 640 × 3, 0 detections (noise), inference 1,040 ms (warm-up cost) |
| Window with real worker, 4 s run | Status Running / camera Open; processing FPS 57.0, display FPS 56.7, inference 11.8 ms, frame time 17.3 ms |
| Stop | Status Stopped / camera Closed; 224 frames read; camera released once; thread finished |
| `to_detections` and `draw_detections` on a real Ultralytics `Results` with 2 boxes | Correct names, confidences and rounded boxes, highest confidence first; boxes drawn |

**Startup of `python main.py` (after the single-entry-point change):** the real configuration and
`yolo26n_v1` were loaded on `cuda:0`, the summary was printed, and `MainWindow` was shown (offscreen)
and closed after 1 s with exit code 0. Detection was not started, so the camera was not opened.

**Readability change:** the window was rendered offscreen with the system fonts and simulated
values, and the screenshot was checked: panel at 440 px, the four tiles readable, about five table
rows at 1280 × 760, and a 4:3 frame with bars above and below, not stretched. Offscreen rendering
uses another font than the real Windows window, so the exact look is part of the manual check.

The speed values come from noise frames and a synthetic camera, which does not wait for real
frames, so **they are not a benchmark**. With a real camera, FPS is limited by the camera's frame
rate. The earlier measurement (22.6 ms, notebook 04, 9.1) used a different protocol.

### 8.3 Manual camera tests by the user (reported, not measured here)

- Before the desktop interface: detection works, but there are false positives and missed
  components in real conditions (CR-21).
- **After the single-entry-point change (2026-12-29):** the user ran `python main.py` with the real
  camera and `yolo26n_v1`, and reported that the system works.

**First real-time measurement, read from the panel by the user:**

| Model | Device | Confidence | Processing FPS | Display FPS | Inference latency | Frame time |
|---|---|---|---|---|---|---|
| `yolo26n_v1` | `cuda:0` | 0.422 | 29.8 | 29.9 | 14.5 ms | 33.2 ms |

What these values suggest (interpretations, **not proven**):

- **The camera is the likely bottleneck, not the model (estimated).** A frame time of 33.2 ms is
  about 1 / 30 s, a common camera rate, and inference takes only 14.5 ms of it. The rest is probably
  waiting for the camera's next frame (section 6). This was not measured: the time of
  `camera.read()` is not recorded separately, and the camera's actual frame rate was not checked.
- **Few or no frames seem to be skipped by the interface (not proven).** Display FPS (29.9) and
  processing FPS (29.8) are close. Both are rolling rates over different 30-frame windows, and the
  worker has no counter of frames it did not send, so similar values do not prove that no frame
  was skipped. Frames dropped by the camera driver are not visible here at all.
- **Above the MVP target** of 10 FPS (notebook 01), in this one reading.

**Limitations of this measurement:**

- It is one reading at one moment, in one session and one scene, as the user noted, so it is not
  a benchmark.
- The panel shows means over the last 30 frames, about 1 s. There is no spread, P95, longer run or
  repetition.
- It is limited by a camera of about 30 FPS, so it says nothing about the model's maximum speed.
- It used a different protocol from the latency measurement in notebook 04, section 9.1
  (22.6 ms), so the two numbers are not directly comparable.
- It was taken before the readability change. That change does not touch detection or
  measurement, and is not expected to change these values (not verified).

### 8.4 Manual checks of the desktop interface

The user reported that the system works with the real camera (section 8.3). The items below were
not reported one by one, and items 10 to 12 are new with the readability change.

1. `python main.py` opens the window and prints the startup summary in the console; model information shows `yolo26n_v1`, `cuda:0`, `0.422`,
   `640 px`.
2. Start: status goes through Warming up → Opening camera → Running and the camera shows Open.
   Boxes, names and confidences appear, and the table matches the boxes in the same frame.
3. The window stays responsive while running: drag it, resize it, maximize it. The video keeps its
   aspect ratio and is not distorted.
4. Processing FPS, display FPS, inference latency and frame time are plausible. Display FPS is
   close to processing FPS.
5. Stop: status Stopped, camera Closed, the **camera light turns off**, and Start works again.
   Repeat Start / Stop several times quickly; the camera must never be opened twice.
6. Close the window while running: it closes and the camera light turns off.
7. Unplug the camera while running: an error is shown in the panel, status Error, and the window
   does not freeze.
8. Start with the camera in use by another program: a clear error, status Error.
9. Optional: `device: cpu` in the config gives slower values, and the interface stays responsive.
10. Drag the splitter handle: the panel width changes between its limits, the video follows, and
    the image keeps its proportions.
11. The text, the four metric tiles and the table are easy to read at the normal viewing distance.
12. A small window (for example 900 × 600): the panel scrolls, and nothing is cut off.

## 9. Code Review Findings

Severity: **High**, **Medium**, **Low**, **Nit**, **Info**. Earlier IDs are kept. Findings
CR-01 to CR-15 come from the infrastructure review; CR-16 to CR-21 from the review of
`detector.py` and `pipeline.py`.

| ID | Severity | Finding | Status |
|---|---|---|---|
| CR-01 | Medium | Registry saved with a BOM failed with `KeyError` | Fixed (`9036a2c`): `utf-8-sig` |
| CR-02 | Medium (test) | Outdated test fixture without `camera` | Fixed (`9036a2c`) |
| CR-03 | High | `model.to(device)` alone does not set the prediction device; `conf` and `imgsz` must be passed | **Fixed** by the user's `detect_components`: `conf`, `imgsz`, `device` passed to every `predict`; covered by `test_detector.py` |
| CR-04 | Low | `device: 0` without quotes is rejected | Open (the message explains the quotes) |
| CR-05 to CR-10 | Low | Error messages, registry confidence message, confidence range, startup summary, duplicate imports, `load_config(path)` | Fixed (`9036a2c`) |
| CR-11 | Low | One failed camera read ends the run | Open. In the desktop interface it now ends with status Error and a message, without a traceback |
| CR-12 | Low | With a Hebrew keyboard layout, Q types `/` in the OpenCV window | Resolved: the OpenCV window was removed; the interface uses buttons |
| CR-13 | Low | Startup errors as tracebacks in `main.py` | **Fixed:** `main.py` shows them in a dialog (`test_main.py`) |
| CR-14 | Low | `destroyAllWindows` may need one more `waitKey` on some backends | Resolved: the OpenCV window was removed |
| CR-15 | Nit | Empty `detector.py` | Resolved: implemented by the user |
| CR-16 | High (tests) | 15 tests in `test_main.py` failed after the loop moved to `pipeline.py`; no tests for `detector.py`, `pipeline.py`, `draw_detections` | **Fixed:** loop tests moved to `test_pipeline.py`, new tests for all three |
| CR-17 | Medium | `run_detection_pipeline` mixed camera, inference, drawing, display and keys, so the desktop interface could not reuse it | **Fixed:** `process_frame` is the shared per-frame logic |
| CR-18 | Medium | The interface would have depended on Ultralytics `Results` | **Fixed:** `Detection` dataclass and `to_detections` |
| CR-19 | Low | `run_detection_pipeline(config, model, confidence, device)` mixed the raw config with resolved values | **Fixed:** `DetectionSettings`, built once by `build_settings` |
| CR-20 | Nit | `visualizer.py`: trailing spaces, no blank line after the docstring | **Fixed** |
| CR-21 | Info | False positives and misses with the real camera | Open, not a code defect. Likely causes: preliminary threshold 0.422 (FE-01); **LIM-05**, where the training images were stretched to 640 × 640 while camera frames are letterboxed at inference (confirmed in the Ultralytics predictor); new conditions (LIM-06); 15 weak classes. To be investigated with real kit photos, not tuned by eye |
| F-01 | - | `load_model` returns a 4-tuple | Unchanged (no new value needed; `DetectionSettings` holds the resolved values) |
| F-02 | - | Number of classes not checked | Open |
| F-03 | - | Speed in the loop not measured | **Fixed** in the desktop interface (section 6) |

**Design assessment of this change**

- **SRP:** each piece has one job.
  - The camera reads, the detector predicts and converts, and the visualizer draws.
  - The pipeline combines them for one frame, and the performance module only measures.
  - The worker runs the loop in a thread, and the window only displays.
- **DRY:** one `process_frame`, one `build_settings` and one entry point, `main.py`.
- **KISS / YAGNI:** plain functions and dataclasses; one `QThread` subclass; no second interface
  to maintain. There is no framework,
  no plugin system and no configurable layout.
- **Dependency inversion:** the dependency points from the interface to the core. `src/` outside
  `src/ui/` does not import Qt, and the tests use this: the pipeline is tested without Qt.

## 10. Limitations and Next Tasks

**Limitations**

- False positives and misses in real conditions (CR-21); the threshold is still preliminary (FE-01).
- The interface works with the real camera (user report). Only one point-in-time speed reading
  exists (section 8.3); a repeated measurement over a longer run is not done yet. The
  readability change has been checked offscreen only.
- A camera read that blocks forever (for example a driver that hangs) keeps the thread running.
  The window then stays open until the read returns; it does not destroy the thread.
- The OpenCV camera buffer can add delay when processing is slower than the camera (not observed;
  depends on the backend).
- On Linux, `opencv-python` and PySide6 ship separate Qt plugins that can conflict. This does not
  apply on Windows (the current machine).

**Next tasks**

1. Manual check of the readability change (section 8.4, items 10 to 12).
2. Collect real photos of the kit components and analyze CR-21 with them (FE-01, FE-03, LIM-05).
3. Open findings: CR-04, CR-11, F-02.
