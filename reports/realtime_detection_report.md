# Real-Time Detection Report

**Last updated:** 2026-12-29

| Part | Commit | Status |
|---|---|---|
| Infrastructure: configuration, model loading, camera, OpenCV window (removed later), tests | `9036a2c` (pushed) | Complete; review fixes CR-01, CR-05 to CR-10 included |
| Inference in the video loop: `detector.py`, `pipeline.py` | `044a6b6` (pushed) | Written by the user; detection works in the user's manual camera test |
| Desktop interface (PySide6), shared frame processing, performance measurement | `044a6b6` (pushed) | Implemented after the review (CR-16 to CR-20) |
| Single entry point: the desktop interface in `main.py`; OpenCV window removed | `044a6b6` (pushed) | Works with the real camera (user, section 8.3) |
| Interface readability: resizable panel (splitter), larger text, metric tiles, clearer table | `044a6b6` (pushed) | Checked and approved by the user |
| **Scan Zone (ROI): Full Frame / Scan Zone modes, switchable while running** | Committed with this stage (see Git log) | 237 automated tests pass; both modes work in the user's manual camera test; accuracy comparison not done (section 11.8) |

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
11. [Scan Zone (Region of Interest)](#11-scan-zone-region-of-interest)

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
├── configs/detection.yaml     Active model, inference, camera and detection-mode settings
├── models/
│   ├── model_registry.csv     Available models: weights path, SHA-256, metrics
│   ├── README.md              Registry guide and the required loader behavior
│   └── *.pt                   Weights (git-ignored)
├── src/                       No Qt imports anywhere in src/ except src/ui/
│   ├── config_loader.py       Reads and validates detection.yaml
│   ├── model_loader.py        Registry lookup, SHA-256 check, confidence, device, YOLO loading
│   ├── camera.py              Opens the camera and reads frames
│   ├── roi.py                 Scan Zone geometry: normalized zone -> pixels, crop, box offset
│   ├── detector.py            Inference on one frame; Detection dataclass; result_in_frame
│   ├── visualizer.py          Drawing (draw_detections, draw_scan_zone)
│   ├── pipeline.py            DetectionSettings, FrameResult, build_settings, warm_up_model, process_frame
│   ├── performance.py         FpsMeter, RollingAverage
│   └── ui/
│       ├── detection_worker.py  QThread that runs process_frame; FrameUpdate; to_qimage
│       └── main_window.py       Main window: video view, information panel, Start / Stop
└── tests/                     unittest, 237 tests (sections 8 and 11)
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
| | `result_in_frame` | Result of a cropped zone → new `Results` on the full frame, boxes shifted by the zone offset (section 11) |
| `roi` | `fraction_to_pixel`, `scan_zone_to_pixels` | Normalized zone → pixel edges of the current frame; an empty zone is an error |
| | `crop_to_zone` | `frame[y1:y2, x1:x2]` (a view, no copy) |
| | `boxes_to_frame` | Adds the zone's left and top edge to x1, x2 and y1, y2 |
| `visualizer` | `draw_detections` | `result.plot()`: boxes, names and confidence on a copy of the frame |
| | `draw_scan_zone` | Darkens the frame outside the zone and outlines it; returns a new image |
| `pipeline` | `DetectionSettings` (frozen dataclass) | Resolved settings: model ID, confidence, image size, device, camera index, flip, start-up detection mode, normalized Scan Zone |
| | `FrameResult` (frozen dataclass) | `annotated_frame`, `detections`, `inference_ms`, `frame_ms` |
| | `build_settings` | Config, registry record and resolved values → `DetectionSettings` |
| | `warm_up_model` | One inference on a blank image of `image_size` |
| | **`process_frame`** | **The single per-frame logic:** read → (Scan Zone: crop) → detect → (Scan Zone: map boxes back) → convert → draw, with timing. One function for both modes; used by the desktop worker |
| `performance` | `FpsMeter` | Frame rate over the last 30 frames; the clock can be injected for tests |
| | `RollingAverage` | Mean of the last 30 values |

**Desktop interface**

| Module | Function / class | Responsibility |
|---|---|---|
| `ui.detection_worker` | `DetectionWorker(QThread)` | In `run()`: warm-up, open the camera, `process_frame` loop with measurements, release in `finally`. Signals `frame_ready(FrameUpdate)`, `status_changed(str)`, `error_occurred(str)`, and QThread's own `finished` |
| | `request_stop`, `frame_displayed` | Non-blocking stop request; acknowledgement from the interface that it showed the last frame |
| | `set_scan_zone_enabled` | Thread-safe mode switch (a `threading.Event`), read once at the start of each frame |
| | `FrameUpdate` (frozen dataclass) | One frame as a `QImage` together with its detections and metrics |
| | `to_qimage` | BGR NumPy frame → `QImage` that owns a copy of the pixels |
| `ui.main_window` | `MainWindow` | Starts and stops one worker, shows frames, metrics, detections and status, handles closing; the Detection mode selector |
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
                     process_frame(camera, model, settings, use_scan_zone) ◄─┘ loop until Stop
                           read_frame ─► [Scan Zone: crop] ─► detect_components ─► [Scan Zone: result_in_frame]
                                     ─► to_detections, draw_detections ─► [Scan Zone: draw_scan_zone]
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
`inference.confidence`, `inference.image_size`, `inference.device`, `camera.index`,
`camera.flip_horizontal`, `detection.mode` and `detection.scan_zone` (section 11.4).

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

**Result (2026-12-29, after the Scan Zone change): 237 tests, all passed (`OK`), in about
1.0 s.** The suite was run three times in a row with the same result.

- The Scan Zone change added 71 tests (166 → 237); none was removed. See section 11.6.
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
| `test_config_loader.py` | 50 | Validation, messages, `load_config(path)`, the real config; **+9 for the `detection` section** (section 11.6) |
| `test_model_loader.py` | 37 | Unchanged (registry, SHA-256, confidence, device, `load_model`, the real registry) |
| `test_camera.py` | 9 | Unchanged |
| `test_visualizer.py` | 5 | `draw_detections`; **+4 for `draw_scan_zone`** (the OpenCV window tests were removed with the window) |
| `test_detector.py` | 14 (+7 for `result_in_frame`, section 11.6) | `predict` arguments, including `save=False`; `to_detections`: names, rounding, types, order, empty result, repeated class; `Detection` is immutable |
| `test_pipeline.py` | 18 (+10 for Scan Zone, section 11.6) | `build_settings`; `DetectionSettings` is immutable; `process_frame`: outputs, settings passed on, **inference time separate from frame time** (fake clock: 25 ms and 50 ms), errors before and during detection; warm-up image |
| `test_performance.py` | 10 (new) | FPS: fewer than two frames, constant rate, sliding window, equal timestamps, reset; rolling average: mean, window, reset |
| `test_detection_worker.py` | 17 (+4 for mode switching, section 11.6) | **Real thread:** work runs off the main thread; clean stop; camera opened once and released once; status order; warm-up before camera; image and detections from the same frame; metrics; **at most one frame waits** (30+ frames processed, 1 sent without acknowledgement); acknowledgement releases the next frame; stop before start. Errors: camera open failure (nothing to release), read failure while running (camera released, thread ends by itself), warm-up failure (camera never opened). `to_qimage`: size, BGR order, own copy of the pixels, non-contiguous input |
| `test_main_window.py` | 42 (+9 for the mode selector, section 11.6) | Initial state and model information; resizing; **layout:** panel opens at 440 px, splitter drag changes it, limits 360–720 px, panels cannot collapse, extra width goes to the video, the video keeps its aspect ratio after each drag, metric values at least 10 px larger than body text, table row height and no grid, tooltip with the full name; start creates and starts exactly one worker; a second Start is ignored; status from the worker; Stop (non-blocking, "Stopping" kept until `finished`, buttons); restart reuses the same model; errors shown and cleared; frame updates the view, metrics and table; table shrinks; display FPS measured in the window; reset on Start; a late frame after `finished` is ignored; closing with no worker and while running; **close timeout: the running thread is kept, the window stays open and closes when `finished` arrives**; aspect ratio of the video view; **integration with the real worker thread** (Start → Running → table → Stop → camera released; closing while running releases the camera) |
| `test_roi.py` | 28 (new) | Scan Zone geometry, cropping and box mapping (section 11.6) |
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

1. Temporal Filtering and Component Locking (proposed next stage, not started): stable recognition
   across consecutive frames.
2. Measured comparison of Full Frame and Scan Zone (section 11.9).
3. Collect real photos of the kit components and analyze CR-21 with them (FE-01, FE-03, LIM-05).
4. Open findings: CR-04, CR-11, F-02.

## 11. Scan Zone (Region of Interest)

**Stage:** Interactive Component Recognition, first step (2026-12-29). Manually verified by the user
with the real camera and committed.

### 11.1 Purpose and hypothesis

The Scan Zone restricts where the model searches: a fixed rectangle in the centre of the camera
frame. The user places a component in the zone, and the model sees only that part of the image.
Nothing about the model changes: the same weights, threshold, image size and device.

**Hypothesis, not a result:** restricting the search area may reduce false positives (CR-21) and
may improve recognition in real conditions. This has **not been measured**. Section 11.9 describes
how to test it. Until then, this report makes no claim that the Scan Zone improves accuracy or speed.

### 11.2 Detection modes

| Mode | What the model receives | What the interface shows |
|---|---|---|
| **Full Frame** (default) | The whole camera frame, as before | Unchanged |
| **Scan Zone** | Only the zone, cropped **before** inference (not a filter applied after detecting on the whole frame) | The whole frame; the zone outlined in light blue, the area outside at half brightness; boxes at their real position in the frame; the table lists only the detections inside the zone |

- **Switching:** the selector "Detection mode" in the panel switches at any time, also while
  running. The model is not reloaded, the camera is not reopened and the worker is not restarted.
  When idle, the choice applies at the next Start.
- **Start-up mode:** `detection.mode` in the config. The default is `full_frame`, so the system
  behaves exactly as before until the user switches.
- **Continuous:** inference still runs on every frame. Event-triggered inference is a later stage.

### 11.3 Architecture and implementation

No new class and no second inference path. `process_frame` gains one parameter,
`use_scan_zone`; with `False` (the default) it runs exactly the code it ran before.

```
process_frame(camera, model, settings, use_scan_zone)
  frame = read_frame(...)                                  full frame, e.g. 720 x 1280
  if use_scan_zone:
      zone  = scan_zone_to_pixels(settings.scan_zone, w, h)    roi.py     e.g. (320, 144, 960, 576)
      input = crop_to_zone(frame, zone)                        roi.py     frame[144:576, 320:960]
  result = detect_components(model, input, ...)            detector.py  Ultralytics letterbox and
                                                                        un-letterbox: boxes in crop pixels
  if use_scan_zone:
      result = result_in_frame(result, frame, zone)        detector.py  + (320, 144): boxes in frame pixels
  detections = to_detections(result)                       unchanged    table
  annotated  = draw_detections(result)                     unchanged    boxes drawn on the full frame
  if use_scan_zone:
      annotated = draw_scan_zone(annotated, zone)          visualizer.py darken outside, outline
```

| Module | Change | Responsibility |
|---|---|---|
| `src/roi.py` (new) | `fraction_to_pixel`, `scan_zone_to_pixels`, `crop_to_zone`, `boxes_to_frame` | Pure geometry with NumPy; knows nothing about YOLO or Qt |
| `src/detector.py` | `result_in_frame` | The only place that builds an Ultralytics `Results`: same boxes, confidences and classes, shifted, on the full frame |
| `src/visualizer.py` | `draw_scan_zone` | Display only, applied after inference, on a new image |
| `src/pipeline.py` | `process_frame(..., use_scan_zone=False)`; `DetectionSettings.detection_mode`, `.scan_zone` | Combines the steps above for one frame |
| `src/config_loader.py` | `validate_detection_config`; `is_fraction` (shared by the confidence check) | Validates the new section |
| `src/ui/detection_worker.py` | `set_scan_zone_enabled` | Thread-safe switch |
| `src/ui/main_window.py` | "Detection mode" selector | Sends the selection to the worker |

**Coordinate conventions** (stated in `src/roi.py`): a rectangle is `(x1, y1, x2, y2)`, x is the
column and y the row; the end edges are exclusive, like NumPy slices. So the zone's size is
`(x2 - x1) × (y2 - y1)`, and it is cut as `frame[y1:y2, x1:x2]` (rows first).

**Rounding:** `fraction_to_pixel` takes the nearest pixel edge, halves up (`int(f × size + 0.5)`).
This avoids Python's `round()`, which rounds halves to even, and floating-point noise such as
`0.3 × 1280 = 384.00000000000006`. A valid zone that rounds to zero pixels in a tiny frame raises a
clear error.

**What Ultralytics already does** (checked in the installed source, 8.4.244): `predict` letterboxes
any input to 640 × 640 (`auto=False`, scale-up allowed, grey padding 114), runs the model, and
`scale_boxes` maps the boxes back to the pixels of the image it was given (the crop), clipped to
it. The code does **not** undo the letterbox again; it only adds the zone offset.

**Synchronization and thread safety:**
- The worker reads the mode once at the start of each frame (`threading.Event`, set or cleared by
  the interface thread). A frame is therefore cropped, detected, mapped, drawn and listed in one
  mode only, and the image and the table always travel together in one `FrameUpdate`.
- A switch takes effect from the next frame. The frame in progress finishes in the old mode.
- The single-pending-frame mechanism, the camera release in `finally` and the stop/close handling
  are unchanged.
- The zone is converted to pixels for every frame, from the frame's actual size, so it stays
  correct if the camera resolution differs from what was expected.

### 11.4 Configuration

```yaml
detection:
  mode: full_frame        # full_frame (default) or scan_zone: mode at start-up
  scan_zone:              # normalized: x from 0 (left) to 1 (right), y from 0 (top) to 1 (bottom)
    x1: 0.25
    y1: 0.20
    x2: 0.75
    y2: 0.80
```

- The default zone is centred: half the width and 60 % of the height. It is
  `(320, 144, 960, 576)`, or 640 × 432 px, in a 1280 × 720 frame and `(160, 96, 480, 384)` in
  640 × 480.
- **Validation:** the section is required (fail-fast, like the other sections). The mode must be
  `full_frame` or `scan_zone`. Each coordinate must be a number from 0 to 1 (not a bool, not a
  string, not NaN). `x1 < x2` and `y1 < y2` are required. Every message names the setting and its
  value.
- `model`, `inference` and `camera` are unchanged.

### 11.5 Checks with the real model and a synthetic camera (verified)

These checks used the real `yolo26n_v1` on `cuda:0`. The camera was replaced by random-noise frames
of 1280 × 720. No dataset image was used and nothing was saved.

| Check | Result |
|---|---|
| `predict` on the crop view (not contiguous in memory) | Works; result shape 432 × 640; **the camera frame is unchanged** (SHA-256 before and after) |
| `process_frame` in both modes | Annotated frame 720 × 1280 × 3 in both; 0 detections (noise) |
| Real window and worker, mode switched while running | Full Frame: 59.5 FPS, inference 11.3 ms, frame 15.9 ms. Scan Zone: 53.0 FPS, inference 11.5 ms, frame 17.8 ms. Stop: Stopped / Closed; camera opened once and released once; 293 frames read |
| Screenshot (offscreen) | Full 16:9 frame with its aspect ratio kept; zone outlined; outside darkened |

**These numbers are not a benchmark.** The frames are noise and the camera does not wait. They
show one thing that follows from the letterbox: the model receives 640 × 640 in both modes, so
inference time was about the same. Frame time was a little higher in Scan Zone, because cropping,
building the full-frame result and darkening add work.

### 11.6 Tests

237 tests, all pass, in three runs in a row: 166 before, plus 71 new, with none removed. No camera,
GPU, weights or dataset is needed.

| File | New | What is covered |
|---|---|---|
| `test_roi.py` (new) | 28 | Normalized → pixel (1280 × 720, 640 × 480, 1920 × 1080, odd sizes), halves up, float noise, x uses width and y uses height, whole frame, empty after rounding. Crop: size, exact first and last pixel (frames that store each pixel's own position), resolutions, whole frame, bottom-right edge, a view and not a copy, grayscale. Mapping: one box, separate x / y offsets, size kept, boxes on the zone boundary, several boxes with confidence and class kept, no boxes, input unchanged |
| `test_config_loader.py` | 9 | Both modes; invalid modes; edges 0 and 1; invalid types; outside 0 to 1, NaN, inf; empty and inverted rectangles; missing fields; zone not a mapping; messages. The section is required and must be a mapping (existing tests extended) |
| `test_detector.py` | 7 | `result_in_frame` with a real `Results` (NumPy and torch boxes): shifted boxes, confidence, class, names kept, result on the full frame, original unchanged, no detections, `to_detections` and `plot()` in frame coordinates |
| `test_visualizer.py` | 4 | Outside darkened, inside unchanged, outline on all four edges (last row and column `y2 - 1`, `x2 - 1`), new image, input unchanged, whole-frame zone |
| `test_pipeline.py` | 10 | Settings read the mode and zone in x1, y1, x2, y2 order. Full Frame is the default and does not crop. Scan Zone: only the crop reaches the detector, with the same model, confidence, image size and device; boxes are mapped before the table and the drawing; the zone follows the resolution; custom zone; inference time covers only the detector. End to end, with only the model fake: box (100, 50, 180, 120) in the crop is shown at (420, 194, 500, 264), and Full Frame boxes are not shifted |
| `test_detection_worker.py` | 4 | Real thread: Full Frame by default; mode set before Start used from the first frame; **switch while running:** each update's image and detections show the same mode, the mode changes exactly twice (Full → Zone → Full), camera opened and released once, warm-up once, the same camera and model in every call; stop after a switch releases the camera |
| `test_main_window.py` | 9 | Selector texts in English; Full Frame by default; start-up mode from settings; mode passed before the thread starts; switch while running goes to the same worker (no new worker, no stop); switch while idle creates no worker; mode kept for the next Start; selector enabled while running; **integration with the real worker:** switch twice while running, still Running / Open, camera opened once and released once |

Existing tests changed only where the new structure required it: the `detection` section in the
test configuration and the two YAML-file fixtures, the new fields of `DetectionSettings`, and the
fakes (`FakeProcessFrame`, `FakeWorker`), which accept and record the mode.

### 11.7 Limitations and risks

- **Unproven benefit.** Fewer false positives is a hypothesis (section 11.1).
- **The zone also changes the scale the model sees.** The letterbox fits the input into 640 × 640:
  - A 1280 × 720 frame is scaled by 0.5.
  - The 640 × 432 zone is scaled by 1.0.
  - In a 640 × 480 frame, the 320 × 288 zone is scaled up by 2.0.

  Components therefore look larger to the model in Scan Zone mode. This may help or hurt, and it
  interacts with LIM-05 (stretched training images). A difference between the modes can come from
  the scale, not only from the smaller area.
- **No speed gain is expected from the model.** It always receives 640 × 640 (section 11.5). Frame
  time can be slightly higher in Scan Zone.
- **Components on the edge of the zone are cut.** The model sees only part of them, so it may miss
  or misclassify them, and their boxes are clipped to the zone.
- **Fixed zone.** The zone is in the config, not movable in the interface. Components must be
  placed inside it.
- **Metrics after a switch.** FPS and latency are rolling over 30 frames, so for about one second
  after a switch they mix both modes.
- **Display only.** The darkening and the outline are drawn after inference, on a new image, so they
  never reach the model. Box labels that extend beyond the zone are drawn darker.
- **Checked so far:** synthetic frames and the user's manual camera test (section 11.8). No measured
  comparison of the modes.

### 11.8 Manual verification

1. Start with the default config: the selector shows **Full Frame**, and the interface looks and
   behaves as before.
2. Start, then switch to **Scan Zone** while running: the zone appears at once, the outside darkens,
   the status stays Running / Open, and the camera light stays on (not reopened).
3. Put a component inside the zone: its box, name and confidence appear at its real position, and
   the table lists it.
4. Put a component only outside the zone: no box and no table row for it.
5. Move a component across the zone edge: note how it behaves when it is partly inside.
6. Resize the window and drag the splitter: the frame and the zone keep their proportions; the zone
   stays at the same place on the image.
7. Switch back to **Full Frame**: the darkening disappears and the whole frame is searched again.
8. Switch several times quickly, then Stop and close: no freeze, the camera light turns off.
9. Optional: set `detection.mode: scan_zone`; at the next start the selector shows Scan Zone. An
   invalid zone (for example `x1: 0.8, x2: 0.2`) stops the start-up with a clear message.

**Result of the user's manual test with the real camera (2026-12-29, reported, not measured here):**

- Both modes work: Full Frame and Scan Zone run with the real camera and the switch works.
- Open issues seen in both modes:
  - occasional false positives;
  - missed detections;
  - intermittent recognition: a component is recognized in some frames and not in others.
- No counts were recorded, so this test says nothing about whether the Scan Zone changes accuracy.
  The hypothesis in section 11.1 is still untested.
- Intermittent recognition is the motivation for the proposed next stage, Temporal Filtering and
  Component Locking (not started).

### 11.9 Comparing Full Frame and Scan Zone (proposed, not done)

**Identical conditions:**
- The same camera position, lighting, background, model, threshold and image size.
- The components are placed **inside the zone area** in both modes, so the comparison is about the
  same objects.
- Use a written list of what is actually in the scene (ground truth). Alternate the modes on the
  same static scene, for example several scenes with 1, 3 and 5 components, plus an empty scene.
- After every switch, wait at least 2 s before reading the panel (section 11.7).

**What to record per scene and mode** (by observation; the system saves nothing):

| Metric | Definition |
|---|---|
| Correct recognitions (TP) | A component in the scene, detected with the right class |
| False positives (FP) | A box with no component, or with the wrong class. In Full Frame, count those **inside** and **outside** the zone area separately: the outside ones are removed by the Scan Zone by definition, so only the inside ones show whether the model itself behaves differently |
| Missed components (FN) | A component in the scene without a correct box |
| Precision, recall | TP / (TP + FP) and TP / (TP + FN), from the counts above |
| Processing FPS, display FPS | Panel values, read after 2 s of steady state |
| Inference latency, frame time | Panel values (means of the last 30 frames) |

- **Speed:** a statement about speed needs a longer measurement with spread and P95 (section 10).
  The panel shows only rolling means.
- **Interpretation:** a difference between the modes can come from the area **or** from the scale
  (section 11.7). The protocol does not separate the two.
