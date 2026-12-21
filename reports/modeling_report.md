# Modeling Report: ElectroCom61 Baseline

> **Template.** Sections are filled in as the baseline notebooks are completed. Every number
> must come from a notebook output; mark anything unverified as such.

This report summarizes the baseline model for the MVP of the AI Lab Mentor system: a working
end-to-end system that detects electronic components and guides assembly in real time. It
continues the [preprocessing report](preprocessing_report.md) and uses the approved split without
change. Advanced experiments are deferred until the system works, or until the baseline proves
insufficient.

| Notebook | Main question |
|---|---|
| [`01_baseline_training.ipynb`](../notebooks/modeling/01_baseline_training.ipynb) | Can a baseline model detect the components well enough for the MVP? |
| [`02_baseline_evaluation.ipynb`](../notebooks/modeling/02_baseline_evaluation.ipynb) | Is the baseline good enough, and how does it perform on the reserved test set? |

## Contents

1. [Executive Summary](#1-executive-summary)
2. [MVP Success Criteria](#2-mvp-success-criteria)
3. [Setup](#3-setup)
4. [Baseline Model and Training](#4-baseline-model-and-training)
5. [Validation Results](#5-validation-results)
6. [Error Analysis](#6-error-analysis)
7. [MVP Decision](#7-mvp-decision)
8. [Final Test Evaluation](#8-final-test-evaluation)
9. [Limitations and Open Issues](#9-limitations-and-open-issues)
10. [Next Steps](#10-next-steps)

## 1. Executive Summary

*To be completed: the baseline model, its results on valid and test (test results may be
optimistic), its speed, and whether it meets the MVP criteria.*

## 2. MVP Success Criteria

*To be completed: the accuracy and speed targets, defined before training (notebook 01, section 2).*

## 3. Setup

| Item | Value |
|---|---|
| Dataset | `data/processed/yolo_dataset/` (approved split, 1,472 / 314 / 335 images, 61 classes) |
| Random seed | 42 |
| Environment and hardware | *to be completed* |
| Library versions | *to be completed* |
| Evaluation rule | Decisions on valid only; test used once, after the model is fixed |

## 4. Baseline Model and Training

*To be completed: the model and why it was chosen, the training settings, training time, and the
training curves.*

## 5. Validation Results

| Model | Input size | Parameters | Precision | Recall | mAP50 | mAP50-95 | Inference (ms) | Training time (min) |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

*To be completed: overall and per-class results on valid, with box counts.*

## 6. Error Analysis

*To be completed: missed components, false detections, confused classes, and their relation to
component size, background, and device.*

## 7. MVP Decision

*To be completed: whether the baseline meets the criteria of section 2, and why.*

## 8. Final Test Evaluation

*To be completed after the MVP decision: overall and per-class results on test, compared with
valid. Reported as an estimate that may be optimistic, because of session-level leakage.*

## 9. Limitations and Open Issues

*To be completed. Carried over from preprocessing: session-level leakage (LIM-01, DQ-05), classes
with few evaluation boxes, small components (LIM-04), stretched images (LIM-05), real-world
generalization (LIM-06), and the real-time target (LIM-07).*

## 10. Next Steps

*To be completed: integration into the application, real-world testing, and which future
experiments (listed in the project tracker) are needed.*
