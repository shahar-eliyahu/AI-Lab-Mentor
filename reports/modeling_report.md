# Modeling Report: ElectroCom61

> **Template.** Sections are filled in as the modeling notebooks are completed. Every number
> must come from a notebook output or the experiment log; mark anything unverified as such.

This report summarizes the modeling stage of the AI Lab Mentor project: the baseline, the
experiments, the leakage experiment, and the final evaluation. It continues the
[preprocessing report](preprocessing_report.md) and uses the approved split without change.

| Notebook | Main question |
|---|---|
| [`00_environment_setup.ipynb`](../notebooks/modeling/00_environment_setup.ipynb) | Is the environment ready for reproducible experiments? |
| [`01_baseline.ipynb`](../notebooks/modeling/01_baseline.ipynb) | How well does a baseline model perform, and which errors does it make? |
| [`02_experiments.ipynb`](../notebooks/modeling/02_experiments.ipynb) | Which changes improve on the baseline, and at what cost? |
| [`03_leakage_experiment.ipynb`](../notebooks/modeling/03_leakage_experiment.ipynb) | How much does session-level leakage inflate the results? |
| [`04_evaluation.ipynb`](../notebooks/modeling/04_evaluation.ipynb) | How well and how robustly does the final model perform on the test set? |

## Contents

1. [Executive Summary](#1-executive-summary)
2. [Objectives and Research Questions](#2-objectives-and-research-questions)
3. [Experimental Setup](#3-experimental-setup)
4. [Baseline](#4-baseline)
5. [Model Comparison](#5-model-comparison)
6. [Ablation Study](#6-ablation-study)
7. [Robustness Experiments](#7-robustness-experiments)
8. [Leakage Experiment](#8-leakage-experiment)
9. [Final Model and Test Evaluation](#9-final-model-and-test-evaluation)
10. [Error Analysis](#10-error-analysis)
11. [Decisions and Rationale](#11-decisions-and-rationale)
12. [Limitations and Open Issues](#12-limitations-and-open-issues)
13. [Conclusions and Recommendations](#13-conclusions-and-recommendations)
14. [References to Notebooks and Runs](#14-references-to-notebooks-and-runs)

## 1. Executive Summary

*To be completed: the final model, its main results on valid and test (with the caution that test
results may be optimistic), speed, and the most important findings.*

## 2. Objectives and Research Questions

*To be completed: the objectives of the modeling stage and the research questions of each notebook.*

## 3. Experimental Setup

| Item | Value |
|---|---|
| Dataset | `data/processed/yolo_dataset/` (approved split, 1,472 / 314 / 335 images, 61 classes) |
| Dataset version | `1081d38a3130ba22d4713a8e8270536e` (computed by notebook 00) |
| Random seed | 42 |
| Environment | *local and/or Kaggle, to be completed* |
| Hardware | *to be completed from `environment.json`* |
| Library versions | *to be completed from `environment.json`* |
| Comparison rule | Experiments are compared on valid only; test is used once, in notebook 04 |

Experiment log: `experiments/experiment_log.csv`. Each run folder holds `run_config.json`,
`environment.json`, and the training outputs.

## 4. Baseline

*To be completed: the model and why it was chosen, settings, training curves, overall and
per-class results on valid, speed, and training time.*

| Run ID | Model | Parameters | Input size | Precision | Recall | mAP50 | mAP50-95 | Inference (ms) | Training time (min) |
|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | |

## 5. Model Comparison

*To be completed: the models compared, with identical settings, and the trade-off between
accuracy, speed, size, and training time (on valid).*

## 6. Ablation Study

*To be completed: one row per single change, its hypothesis, the reference run, and the effect on
valid (overall and on the weakest classes).*

| Experiment | Hypothesis | Change | Reference run | Effect on valid | Conclusion |
|---|---|---|---|---|---|
| | | | | | |

## 7. Robustness Experiments

*To be completed: the conditions and strengths, and the drop in performance on valid for each
candidate model.*

## 8. Leakage Experiment

*To be completed: the design (held-out sessions, classes, built from train and valid only, test
not used), the difference between seen-session and held-out-session performance, and the
implication for interpreting the other results.*

## 9. Final Model and Test Evaluation

*To be completed: the frozen final configuration, the one-time test results (overall and per
class, with box counts), speed on the target device, and the final robustness evaluation. Test
results are reported as an estimate that may be optimistic.*

## 10. Error Analysis

*To be completed: the main error types on valid (missed components, false detections, confused
classes), their relation to box size, background, and device, with example figures.*

## 11. Decisions and Rationale

| Decision | Rationale | Evidence (notebook, run) |
|---|---|---|
| | | |

## 12. Limitations and Open Issues

*To be completed. Carried over from preprocessing: session-level leakage (LIM-01, DQ-05), classes
with few evaluation boxes, small components (LIM-04), stretched images (LIM-05), real-world
generalization (LIM-06), and the real-time target (LIM-07).*

## 13. Conclusions and Recommendations

*To be completed: conclusions supported by the results, and recommendations for real-world
testing and deployment.*

## 14. References to Notebooks and Runs

| Topic | Notebook and section | Run IDs |
|---|---|---|
| | | |

**Supporting files:** `experiments/experiment_log.csv`, `reports/modeling/` (summary CSV files),
`reports/figures/modeling_*.jpg`.
