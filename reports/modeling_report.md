# Modeling Report: ElectroCom61

This report summarizes the initial modeling stage of the AI Lab Mentor system: a working
end-to-end system that detects electronic components and guides assembly in real time. It
continues the [preprocessing report](preprocessing_report.md) and uses the approved split without
change. Every number comes from a notebook output or from the CSV files listed in section 12.

**Status (2026-12-22):** initial modeling complete. YOLO26n is selected for initial system
integration. All results are on the **validation set**; the test set has **not been used**.

| Notebook | Main question |
|---|---|
| [`01_baseline_yolo26n_training.ipynb`](../notebooks/modeling/01_baseline_yolo26n_training.ipynb) | Can a baseline model detect the components well enough for the MVP? |
| [`02_baseline_yolo26n_evaluation.ipynb`](../notebooks/modeling/02_baseline_yolo26n_evaluation.ipynb) | Is the baseline good enough, and which errors does it make? |
| [`03_yolo26s_training.ipynb`](../notebooks/modeling/03_yolo26s_training.ipynb) | Does YOLO26s, trained like the baseline, do better on valid? |
| [`04_model_comparison.ipynb`](../notebooks/modeling/04_model_comparison.ipynb) | Which model goes into the system? |
| [`05_future_experiments.ipynb`](../notebooks/modeling/05_future_experiments.ipynb) | Which improvements to try later, and in what order? (plan only) |

## Contents

1. [Executive Summary](#1-executive-summary)
2. [MVP Success Criteria](#2-mvp-success-criteria)
3. [Setup](#3-setup)
4. [Baseline Model and Training](#4-baseline-model-and-training)
5. [Validation Results](#5-validation-results)
6. [Error Analysis](#6-error-analysis)
7. [MVP Decision](#7-mvp-decision)
8. [Model Comparison and Selection](#8-model-comparison-and-selection)
9. [Final Test Evaluation](#9-final-test-evaluation)
10. [Limitations and Open Issues](#10-limitations-and-open-issues)
11. [Next Steps](#11-next-steps)
12. [Outputs and Saved Models](#12-outputs-and-saved-models)

## 1. Executive Summary

- **Baseline:** YOLO26n, COCO-pretrained, trained with Ultralytics defaults (imgsz 640, batch 8,
  seed 42). On valid: **P 0.908, R 0.894, mAP50 0.938, mAP50-95 0.625**, about 44 FPS on the local
  GPU. It meets every initial MVP target overall.
- **Weak spots:** 15 of 61 classes miss at least one per-class MVP threshold. These are mostly
  small components (Zener-Diode, Push-Switch, Buzzer, Tact-Switch, Trimmer-Potentiometer). Most
  errors are missed components and false detections on the background, not confusions between
  classes. Object size relates much more strongly to performance than training frequency does.
- **YOLO26s,** trained with identical settings, reaches **mAP50-95 0.632** (+0.008) and **R 0.915**
  (+0.020), but P 0.897 (-0.011).
  - Classes meeting all MVP thresholds: 41 against 46 for YOLO26n.
  - At its operating threshold it makes fewer missed detections (170 against 204), but more false
    detections (159 against 108) and more class confusions (29 against 18).
  - It needs 3.9x the parameters and 3.7x the GFLOPs.
- **Decision:** **YOLO26n** is selected for initial system integration. Both trained models are
  kept for future experiments and real-world evaluation.
- **Not yet known:** test performance, which is reserved for the final model, and performance on
  new real-world images.

## 2. MVP Success Criteria

The user defined these criteria before training ([notebook 01](../notebooks/modeling/01_baseline_yolo26n_training.ipynb),
section 2). They are initial targets, not strict requirements, and are applied both overall and
per class.

| Metric | Target |
|---|---|
| mAP50 | >= 0.80 |
| mAP50-95 | >= 0.50 |
| Precision | >= 0.80 |
| Recall | >= 0.75 |
| Speed | >= 10 FPS |

**Functional requirements:**

- detect several components in one image, including small ones;
- detect the ESP32 kit components reliably;
- handle lighting, orientation and distance;
- run in real time from a camera.

## 3. Setup

| Item | Value |
|---|---|
| Dataset | `data/processed/yolo_dataset/` (approved optimized scene split, 1,472 / 314 / 335 images, 61 classes) |
| Random seed | 42, `deterministic=True` |
| Hardware | NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB), Windows, `workers=0` |
| Library versions | Ultralytics 8.4.244, PyTorch 2.11.0+cu128, Python 3.12.2 (`requirements.txt`) |
| Evaluation rule | Decisions on valid only; test used once, after the model is fixed |

## 4. Baseline Model and Training

**Why YOLO26n** ([notebook 01](../notebooks/modeling/01_baseline_yolo26n_training.ipynb), section 3):
- it is lightweight and suited to real time, with low compute and memory needs;
- it is COCO-pretrained, so it can be transferred to the 61 classes.

**Actual settings.** These are read from the checkpoint `train_args`, after Ultralytics resolves
`auto`. Both runs used them; see section 8.4.

| Setting | Value |
|---|---|
| epochs / patience | 100 / 20 (early stopping) |
| imgsz / batch / nbs | 640 / 8 / 64 (gradients accumulated to an effective batch of 64) |
| optimizer | `auto`, resolved to **AdamW, lr0 0.000154**, beta1 0.9 (chosen because the run has fewer than 10,000 optimizer steps) |
| Augmentation | Ultralytics defaults (mosaic 1.0, scale 0.5, translate 0.1, HSV, fliplr 0.5, randaugment, erasing 0.4), `close_mosaic=10` |
| AMP / cache | True / False |

**Training course:**
- Early stopping at epoch 84; the best epoch was 64, with validation mAP50-95 0.625.
- The curve levelled off from about epoch 43.
- Training time: 2.14 h.
- The run stopped before epoch 91, where `close_mosaic` would have turned mosaic off, so the model
  **never trained without mosaic**.

## 5. Validation Results

These results use the default validation settings, imgsz 640
([notebook 02](../notebooks/modeling/02_baseline_yolo26n_evaluation.ipynb), sections 3, 4 and 6).

| Model | Params | GFLOPs | P | R | mAP50 | mAP50-95 | Latency mean / P95 (ms) | FPS | Training time |
|---|---|---|---|---|---|---|---|---|---|
| YOLO26n | 2.56 M | 6.2 | 0.908 | 0.894 | 0.938 | 0.625 | 22.7 / 30.3 | 44 | 2.14 h |

Latency covers preprocessing, inference and postprocessing for one image (batch 1), measured over
the 314 validation images after a warm-up.

**Per class, 15 classes miss at least one MVP threshold.** Lowest mAP50-95:

| Class | mAP50-95 |
|---|---|
| Zener-Diode | 0.21 |
| Push-Switch | 0.31 |
| Buzzer | 0.35 |
| Trimmer-Potentiometer | 0.37 |
| Low-Voltage-Ceramic-Capacitor | 0.42 |
| BJT-Transistor | 0.42 |
| Tact-Switch | 0.43 |
| Keypad | 0.44 |

The full per-class table is in notebook 02, section 4, and in `model_comparison_per_class.csv`.

## 6. Error Analysis

These are the findings of notebook 02, section 5, on valid.

| Finding | Evidence | Section |
|---|---|---|
| Operating threshold | Highest mean F1 0.900 at confidence 0.422 (P 0.920, R 0.887) | 5.1 |
| Error type | Most errors are missed components or false detections on the background (for example Buzzer missed 16 times, background detected as Push-Switch 15 times), not class confusions | 5.1 |
| Box accuracy | 34 of 61 classes have an AP50-AP75 gap of 0.20 or more | 5.2 |
| Object size | Strongly related to mAP50-95 (Spearman 0.70) and to the AP gap (-0.78) | 5.3 |
| Training frequency | Weakly related to mAP50-95 (-0.13) and to the AP gap (0.10) | 5.4 |
| Box conventions | LED-Light boxes include the legs; the Keypad prediction includes the ribbon cable, its label does not | 5.5 |

**Interpretation:**
- Small components and box conventions explain more of the weak results than class imbalance does.
- Collecting more images of the same kind is therefore not the first remedy.
- These are correlations, and the visual examples are selected cases.

## 7. MVP Decision

The baseline meets every overall MVP target, and is accepted as the model for system integration
(notebook 02, section 7). Optimization is postponed until the system works end to end. A larger
model (YOLO26s) was then trained to measure the accuracy-cost trade-off before integration
(section 8).

## 8. Model Comparison and Selection

### 8.1 Method

YOLO26s was trained in notebook 03 with the baseline's settings; only the model and the run name
changed. Notebook 04 evaluated both models from their weights:
- the same evaluation function, on valid, on the same hardware;
- an operating threshold for each model at its highest mean F1;
- the class groups defined from the baseline before the comparison:
  - **weak:** misses any MVP threshold;
  - **small:** the smallest quarter of classes by median box area.

### 8.2 Results

| | YOLO26n | YOLO26s | Change |
|---|---|---|---|
| P | 0.908 | 0.897 | -0.011 |
| R | 0.894 | 0.915 | +0.020 |
| mAP50 | 0.938 | 0.948 | +0.010 |
| mAP50-95 | 0.625 | 0.632 | +0.008 |
| Classes meeting all MVP thresholds (of 61) | 46 | 41 | -5 |
| Operating confidence (max F1) | 0.422 | 0.361 | |
| Missed components at operating confidence | 204 | 170 | -34 |
| False detections at operating confidence | 108 | 159 | +51 |
| Confused classes at operating confidence | 18 | 29 | +11 |
| Parameters / GFLOPs / file size | 2.56 M / 6.2 / 5.3 MB | 10.0 M / 23.0 / 19.5 MB | 3.9x / 3.7x / 3.7x |
| Latency mean / P95 (ms), repeated measurement | 22.6 / 35.3 (44 FPS) | 26.1 / 37.5 (38 FPS) | +3.6 ms |
| Epochs run (best) / training time | 84 (64) / 2.14 h | 43 (23) / 1.20 h | |

**Per class (mAP50-95):**
- 22 classes improved by more than 0.01, 17 stayed within 0.01, and 22 became worse; the mean change
  is +0.008.
- YOLO26s raises recall in most classes, but lowers precision in many.
- Largest gains: Arduino-Uno +0.19 (only 10 validation instances), Keypad +0.12,
  7-Segment-Display +0.12, Zener-Diode +0.09, Push-Switch +0.09.
- Largest losses: Inductor -0.09, IGBT -0.08, Pin-Header, Fuse and Tact-Switch -0.05 each.
- **Classes that lose "meets all thresholds" with YOLO26s:** IC-Base-14-Pin, Inductor,
  MLC-Capacitor, Pin-Header, Sonar-Sensor and Taper-Potentiometer. Only Capacitor-10mf gains it.

**Groups (mean mAP50-95; classes meeting all thresholds):**

| Group | YOLO26n | YOLO26s |
|---|---|---|
| Weak (15) | 0.431; 0 classes | 0.460; 1 class |
| Small (16) | 0.485; 6 classes | 0.497; 3 classes |
| ESP32 kit, preliminary list (10) | 0.611 | 0.620 |

In the weak group, YOLO26s raises mean recall from 0.72 to 0.82, but mean precision falls from
0.78 to 0.76. Buzzer and LED-Light stay weak with both models (mAP50-95 about 0.35 and 0.47).

**Speed measurement.** The first measurement in notebook 04, section 8, gave YOLO26n 37.4 ms and
YOLO26s 32.4 ms, which made the smaller model look slower. Section 9.1 repeated it in reverse
order and gave 22.6 and 26.1 ms. The repeated YOLO26n value matches notebook 02 (22.7 ms), so the
first measurement of the session was slowed by GPU warm-up. The repeated values are the ones used
here. `model_comparison_cost.csv` still holds the first measurement; see section 10.2.

### 8.3 Selection

**YOLO26n is selected for initial system integration.**

**Reasons** (notebook 04, section 10):
1. Both models meet every overall MVP target. YOLO26s's overall gain (+0.008 mAP50-95) is small:
   it lies within the per-class spread of a single run per model, and is not established as a real
   difference.
2. YOLO26s trades missed components for false detections and confusions. More classes meet all MVP
   thresholds with YOLO26n (46 against 41).
3. YOLO26n is 3.9x smaller, needs 3.7x fewer GFLOPs, and runs faster in the repeated measurement.
   This leaves headroom for the target device, which is still undefined (LIM-07).
4. YOLO26s helps some weak classes (Keypad, Zener-Diode, Push-Switch). It remains the candidate if
   real-world testing shows that recall on these classes limits the application.

Both trained models are kept (section 12). The test set stays untouched until the final model is
fixed.

### 8.4 Run Differences

- **Settings:** the actual settings of the two runs differ only in `model` and `name`
  (`model_comparison_run_settings.csv`). This includes the resolved optimizer, AdamW with
  lr0 0.000154 for both runs. Batch 8 fitted in the 4 GB GPU for YOLO26s.
- **Training course:**
  - YOLO26s peaked early (epoch 23) and stopped at epoch 43; YOLO26n peaked at epoch 64 and stopped
    at 84.
  - Neither run reached the phase without mosaic (epoch 91), so this phase is not a difference
    between them.
  - Both runs therefore differ from the intended schedule in the same way (FE-02).

## 9. Final Test Evaluation

**Not done.** The test set has not been used for any evaluation or decision. It will be used once,
for the final model. Its result will be reported as an estimate that may be optimistic, because of
session-level leakage (section 10). Notebook 02, Part B, is reserved for it.

## 10. Limitations and Open Issues

### 10.1 Data

| ID | Limitation | Effect on modeling results |
|---|---|---|
| LIM-01, DQ-05 | Few capture sessions (14). Every session is shared between train, valid and test | Validation (and later test) results may be optimistic for new components, backgrounds and cameras |
| LIM-02 | Three backgrounds, four phones | Robustness to other conditions is not measured |
| LIM-03 | 22 classes photographed in one session | Their results are the most likely to be optimistic |
| LIM-04 | Small components (16.9% of boxes under 1% of the image area) | The main source of weak classes (section 6) |
| LIM-05 | Images stretched to 640 x 640; original aspect ratio unknown | Camera frames are letterboxed at inference, so their geometry differs |
| LIM-08 | Inconsistent box conventions (LED-Light legs, Keypad cable) | Lowers mAP75 and mAP50-95; extent not measured |
| LIM-09 | Few validation instances in some classes (Arduino-Uno 10, Resistor 11 in 3 images) | Per-class scores and changes are uncertain |

### 10.2 Evaluation

| ID | Limitation | Effect |
|---|---|---|
| LIM-06 | No real-world images yet | Generalization to the application's camera is unknown |
| LIM-07 | Target device and real-time target not defined | Speeds are local-GPU estimates only |
| LIM-10 | One training run per model, no repeat with another seed | Differences of about 0.01 (overall or per class) cannot be told apart from run-to-run noise |
| LIM-11 | Latency depends on GPU warm-up and measurement order | Single measurements can be off by about 15 ms; repeated measurements are needed |
| - | The comparison covers only training with Ultralytics defaults at imgsz 640 | Gains from resolution, augmentation or a no-mosaic phase are untested (notebook 05) |

### 10.3 Open Issues in the Notebooks

These issues are recorded here; no code has been changed.
- **Notebook 03:** the saved file has no outputs. The training evidence is in `runs/yolo26s`
  (`args.yaml`, `results.csv`, weights) and in notebook 04, sections 8 and 9.
- **Notebook 04:**
  - `model_comparison_cost.csv` holds the first, warm-up-affected latency. The repeated
    measurement (section 9.1) is shown in the notebook only, not saved.
  - Section 9.2 refers to the two model names directly. It must be generalized before a third model
    is added.
  - The preliminary kit list there is not part of the group table of section 7.
- **Notebook 02:** placeholder cells remain in section 7 ("To be decided after Part A") and in
  section 9 (Conclusions).

## 11. Next Steps

1. **Integrate YOLO26n** into the MVP application: real-time camera detection, at the operating
   threshold chosen for the application (notebook 05, FE-01).
2. **Define the target device and the ESP32 kit list** (LIM-07, FE-09).
3. **Test on new real-world photos** of the kit components (FE-03). These decide whether to
   optimize, or to switch to YOLO26s.
4. **After the model is fixed,** evaluate it once on test (notebook 02, Part B).
5. **Return to notebook 05 only if needed.** Its priorities are updated with this stage's findings.

## 12. Outputs and Saved Models

**Comparison tables** (`reports/modeling/`, written by notebook 04):

| File | Content |
|---|---|
| `model_comparison_overall.csv` | Overall metrics, operating threshold, error counts, MVP checks |
| `model_comparison_per_class.csv` | Instances, P, R, mAP50, mAP50-95 per class and model |
| `model_comparison_groups.csv` | Weak, small and all-class group means |
| `model_comparison_cost.csv` | Size, first latency measurement, training course |
| `model_comparison_run_settings.csv` | Full actual training settings of both runs, without local paths |

**Trained models.** These are stored locally in `runs/`; they are git-ignored and not backed up by
Git.

| Model | Weights | MD5 |
|---|---|---|
| YOLO26n (selected) | `runs/yolo26n_baseline/weights/best.pt` | `4bd68b66ec46740cad68f482338bdbb9` |
| YOLO26s | `runs/yolo26s/weights/best.pt` | `7d2ce196da96fb52715edca6bfd2c74f` |

Each run folder also contains `last.pt`, `args.yaml` and `results.csv`, which are enough to repeat
the comparison.

**Model registry (added after this stage).** Both `best.pt` files are copied, unchanged, to
`models/yolo26n_v1.pt` and `models/yolo26s_v1.pt` (verified by SHA-256 and the MD5 values above).
`models/model_registry.csv` lists them with their source, validation metrics, speed, size and hash.
The model the system uses is set only in `configs/detection.yaml` (`model.id`; weights path and
default confidence come from the registry). `models/README.md` explains how to add a model, how to
change the active one, and how the future detection code must read the configuration. The weights
stay git-ignored and need an external backup.
