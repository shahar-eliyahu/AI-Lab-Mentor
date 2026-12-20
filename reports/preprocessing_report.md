# Preprocessing Report: ElectroCom61

This report summarizes the preprocessing stage of the AI Lab Mentor project. The stage covers
three notebooks: one cleans the data, one splits it, and one examines image preprocessing. The
report is written to be read on its own, and each section links to the notebook section with the
full analysis. It continues the
[exploration report](exploration_report.md), and follows every finding (DQ-01 to DQ-09) and
limitation found there.

| Notebook | Main question |
|---|---|
| [`01_data_cleaning.ipynb`](../notebooks/preprocessing/01_data_cleaning.ipynb) | How are the verified problems fixed? |
| [`02_data_splitting.ipynb`](../notebooks/preprocessing/02_data_splitting.ipynb) | Which split can be trusted for training and evaluation? |
| [`03_image_preprocessing.ipynb`](../notebooks/preprocessing/03_image_preprocessing.ipynb) | How should images be prepared and augmented? |

No model has been trained. Settings that depend on training results are left to the modeling
stage. These include the input size, filters, and augmentation strengths.

## Contents

1. [Executive Summary](#1-executive-summary)
2. [Objectives](#2-objectives)
3. [Methodology](#3-methodology)
4. [Data Cleaning Results](#4-data-cleaning-results)
5. [Data Splitting Strategy and Results](#5-data-splitting-strategy-and-results)
6. [Image Preprocessing and Augmentation](#6-image-preprocessing-and-augmentation)
7. [Findings Traceability Table](#7-findings-traceability-table)
8. [Before and After Comparisons](#8-before-and-after-comparisons)
9. [Final Dataset Structure](#9-final-dataset-structure)
10. [Decisions and Rationale](#10-decisions-and-rationale)
11. [Limitations and Open Issues](#11-limitations-and-open-issues)
12. [Conclusions and Recommendations for Modeling](#12-conclusions-and-recommendations-for-modeling)
13. [References to Notebooks](#13-references-to-notebooks)

## 1. Executive Summary

- **The data was cleaned with minimal changes.**
  - The only change to the labels was removing 2 duplicate boxes, which leaves 12,935 boxes.
  - The metadata was corrected (spaces, names, quantities, internal errors), and 124 changes were
    logged.
  - No image was removed, and the raw data was verified to be unchanged.
- **A new split was built and exported:** an optimized scene-level split, 70/15/15, with 1,472
  training, 314 validation, and 335 test images.
  - All 61 classes appear in every split, with at least 10 boxes in both valid and test. The
    published split had 16 classes missing from valid or test.
  - No scene and no same-session near-duplicate pair is split apart.
  - Consecutive photos taken less than a minute apart fall into different splits in only 59
    cases, down from 633 in the published split.
- **Leakage risk remains at the session level.** Every test image comes from a capture session
  that also has images in train. Results on valid and test are therefore **estimates that may be
  optimistic** for new components and conditions. The drop in split-apart consecutive photos is
  only an indirect measure of lower leakage risk.
- **No image preprocessing is needed before training.** YOLO already reads, resizes, converts,
  and normalizes the images. Several settings are listed as experiments for the modeling stage:
  - the input size;
  - stretched versus letterboxed input;
  - additional augmentations.
- **Status of the findings:**
  - Resolved: 6 of the 9 data-quality findings.
  - Partially resolved: 2 (DQ-05 leakage, DQ-08 metadata).
  - Accepted as a limitation: 1 (DQ-01).
  - The seven dataset limitations each have a decision or a plan.

## 2. Objectives

1. Fix the data-quality problems found in the exploration stage, without deleting data that is
   not proven wrong, and keep the raw data unchanged.
2. Build a split that can be trusted for training **and** evaluation, with these priorities,
   agreed with the project owner:
   1. prevent leakage as far as possible;
   2. cover all classes;
   3. keep enough evaluation data;
   4. keep as much training data as possible.
3. Decide which image preprocessing is needed, and which methods should be tested in the
   modeling stage, without repeating what YOLO already does.
4. Give every exploration finding and limitation a documented action, evidence, and status.

## 3. Methodology

- **Evidence first.** Every action is based on a finding from the exploration stage. After each
  change, the checks that found the problem are run again.
- **Traceability.** Every changed value is recorded in a change log, with its finding ID and the
  reason for the change. Every finding has a status:
  - Resolved
  - Partially Resolved
  - Accepted Limitation
  - Deferred
  - Open
- **Data stages.**
  - `data/raw/` is never modified. It is checked with MD5 hashes of all 4,246 files.
  - `data/cleaned/` holds the cleaned labels and metadata. Images are not copied there.
  - `data/processed/yolo_dataset/` holds the training-ready dataset. Images are copied only once,
    into this folder.
- **Reproducibility.** The split search uses a fixed random seed (42), and every output folder is
  recreated by its notebook. The whole pipeline was run twice, in order, from clean kernels, and
  produced identical output files (6,367 files compared by MD5).
- **Decisions.** The class set, the split strategy, and the ratio were presented as options with
  a recommendation, and approved by the project owner before the export.

## 4. Data Cleaning Results

Source: [`01_data_cleaning.ipynb`](../notebooks/preprocessing/01_data_cleaning.ipynb).

| Finding | Action | Result |
|---|---|---|
| DQ-04 Extra spaces | Stripped leading, trailing, and repeated spaces | 91 records changed: the 89 found in exploration, plus 2 with only repeated spaces. Backgrounds 4 → 3 values, devices 5 → 4 |
| DQ-07 Misspelled names | Every component name rewritten with the official class name | 340 records corrected; 0 unmatched names |
| DQ-07 Internal errors | Repeated class removed; `TYPE_OF_OBJECTS` recomputed | 2 records fixed (types 5 → 4 and 7 → 6) |
| DQ-06 Missing quantities | Taken from the labels | 2 records filled with 1 |
| DQ-01 No metadata | Images kept; background and device set to `Unknown` | 50 images kept |
| DQ-02 `DATA_TYPE` mismatch | Column dropped; the folder is kept as `original_split` | Column removed |
| DQ-09 Duplicate boxes | Overlap check repeated; smaller box of each pair removed | 12,937 → 12,935 boxes; 0 same-class pairs with IoU above 0.5 |
| Duplicate images | Exact duplicates checked again; near-duplicates kept, and handled in the split | 0 exact duplicates; 41 candidate pairs kept |

All post-cleaning checks return zero problems. These cover the label format, class IDs,
coordinates, box sizes, duplicate boxes, metadata spaces, names, quantities, and record
consistency.

**Duplicate boxes, visual check.** In each pair, the two boxes differ by only a few pixels. The
larger box encloses the whole component, including the edge of the Arduino-Mega board and the
tips of the Push-Switch legs, so it was kept.

![Duplicate boxes](figures/preprocessing_duplicate_boxes.jpg)

*Figure 1: Kept (green) and removed (red) box for each duplicate pair. Source: Notebook 01,
section 3.*

**Metadata and labels (DQ-08).**

| | Before cleaning | After cleaning |
|---|---:|---:|
| Same classes and quantities | 2,051 | 2,049 |
| Different quantities | 13 | 15 |
| Different classes | 7 | 7 |

The two new disagreements are the two images with duplicate boxes. Their metadata lists the
duplicates too: `ArduinoMega_2` and `PushSwitch_3`. This suggests that **the metadata was
produced from the labels**, so agreement between the two does not prove the labels correct. The
labels are the source of truth for image content. The 22 records that disagree are flagged in
`images.csv` (`metadata_matches_labels = False`). One capacitor label (10mf or 470mf) cannot be
verified from its image.

## 5. Data Splitting Strategy and Results

Source: [`02_data_splitting.ipynb`](../notebooks/preprocessing/02_data_splitting.ipynb).

### 5.1 Class Set

**All 61 classes are kept (approved).** The ESP32-kit classes will be evaluated as a subgroup. A
model trained only on kit classes can be tested by experiment: the notebook can export any subset
by renumbering the class IDs, and this was tested.

### 5.2 Groups That Must Stay Together

| Grouping | Groups | Used for |
|---|---:|---|
| Capture session (the two iPhone sessions merged, since they have no dates and the same components) | 13 | Leakage measurement |
| Scene: session, background, and the same set of classes | 572 | **Unit of the split** |
| Near-duplicate pairs from the same session, merged into one group | 33 of 41 pairs | Kept in one split. The 8 pairs from different sessions were false matches |

With the iPhone sessions merged, only 18 classes were photographed in three or more sessions,
22 in one session, and 21 in two.

### 5.3 Strategy Comparison

Three strategies were compared, each at 70/20/10, 70/15/15, and 60/20/20.

| Strategy | Classes in all splits | Classes missing from train | Shared scenes | Main problem |
|---|---:|---:|---:|---|
| Published split | 45 | 0 | 109 | 16 classes not evaluable; leakage |
| Session | 14-16 | 9-11 | 0 | Cannot train or evaluate most classes |
| Scene | 61 | 0 | 0 | Sessions shared |
| Hybrid | 45 | 0-6 | 0 | Fewer classes, still leaks |

A split by session is the only leak-free option, but this dataset does not support it. The
**scene strategy was approved.**

![Class coverage](figures/preprocessing_class_coverage.jpg)

*Figure 2: Number of classes with at least N boxes in both valid and test, for each strategy
(random search, before optimization). Source: Notebook 02, section 5.*

### 5.4 Optimization Algorithm

The split is found in two steps, both with a fixed seed.

1. **Random search.**
   - The 572 groups are taken in a random order.
   - Each group goes to the split that is furthest below its target size.
   - This is repeated 2,000 times, and the best result is kept.
2. **Refinement (hill climbing).**
   - For 30,000 steps, one random group is moved to another random split.
   - The move is kept if the split does not get worse.

Two splits are compared by these criteria, **in order**. A later criterion only decides between
splits that are equal on the earlier ones.

1. **Coverage and evaluation:** the number of classes with at least 1 box in train and at least
   10 boxes in both valid and test.
2. **Size:** the distance from the target ratio. Up to 1 percentage point per split counts as on
   target.
3. **Balance:** the largest difference between splits in the share of any background or device.
   Up to 10 percentage points counts as reasonable.
4. **Leakage:** the number of **neighbor pairs** in different splits. A neighbor pair is two
   consecutive photos of one session taken less than 60 seconds apart. For iPhone photos,
   consecutive sequence numbers count as neighbors.

Groups are moved only as a whole. Shared scenes and same-session near-duplicates therefore
cannot occur, so these two kinds of leakage act as hard constraints.

The neighbor criterion targets the main weakness of scene grouping. When a component is added or
moved out of the frame, the next photo starts a new scene, although it was taken seconds later on
the same table. Of 2,052 neighbor pairs, 929 fall into two different scenes. The confirmed
near-duplicate pair from the exploration stage was such a case.

This order follows the agreed priorities:

- **Leakage:** scene and near-duplicate leakage is excluded by the grouping, and neighbor
  leakage is minimized within the other goals.
- **Coverage and evaluation data:** criterion 1.
- **Training data:** the ratio, criterion 2.

Balance was added as a "reasonable" threshold, after a first version of the optimization produced
background gaps of up to 50 percentage points.

### 5.5 Comparison of the Alternatives (Optimized)

| | **70/15/15 (approved)** | 65/17.5/17.5 | 60/20/20 |
|---|---|---|---|
| Images: train / valid / test | **1,472 / 314 / 335** | 1,376 / 389 / 356 | 1,269 / 441 / 411 |
| Share (%) | 69.4 / 14.8 / 15.8 | 64.9 / 18.3 / 16.8 | 59.8 / 20.8 / 19.4 |
| Classes with 10+ boxes in valid and test | 61 | 61 | 61 |
| Fewest boxes of a class in valid or test | 10 | 10 | 10 |
| Largest background / device gap (pp) | 9.8 / 9.5 | 9.6 / 9.6 | 8.2 / 9.7 |
| Shared scenes / near-duplicate pairs split apart | 0 / 0 | 0 / 0 | 0 / 0 |
| Neighbor pairs split apart (of 2,052) | 59 | 50 | 65 |
| Sessions shared / test images from a session seen in train | 13 / 100% | 13 / 100% | 13 / 100% |

All three meet every goal. **70/15/15 was approved**, because it keeps the most training images
for a small dataset with 61 classes. The 65/17.5/17.5 compromise would cost about 100 training
images to avoid 9 more neighbor pairs.

### 5.6 Improvement over the Published Split

| | Published split | Scene split, random search | **Approved split** |
|---|---:|---:|---:|
| Images: train / valid / test | 1,478 / 438 / 205 | 1,482 / 320 / 319 | **1,472 / 314 / 335** |
| Classes in all splits | 45 | 61 | **61** |
| Classes with 10+ boxes in valid and test | 36 | 58 | **61** |
| Scenes in more than one split | 109 | 0 | **0** |
| Near-duplicate pairs split apart | 1 | 0 | **0** |
| Neighbor pairs split apart | 633 | 420 | **59** |
| Background / device gap (pp) | 10.7 / 25.9 | 7.8 / 10.2 | **9.8 / 9.5** |
| Sessions shared between splits | 9 | 13 | **13** |
| Test images from a session seen in train | 100% | 100% | **100%** |

The approved split takes about half of its images from each original folder. For example, 1,052
of its 1,472 training images were in the published train folder.

### 5.7 Remaining Leakage Risk

**The reduction in neighbor pairs is an indirect measure.** It shows that fewer photos of the
same moment are separated. It does not measure how much the leakage inflates the results, and it
does not cover all leakage.

**Session-level leakage remains.**

- All 13 session groups have images in more than one split, and every test image comes from a
  session that also has images in train.
- Photos in one session show the same physical components, on the same table and in the same
  light. Several sessions also share their components with other sessions; S04, for example,
  contains exactly the classes of S03.
- The model may therefore partly learn the specific physical components and conditions, rather
  than the general look of each class.

This is a property of the data: too few classes were photographed in enough sessions to separate
them. It is handled as follows:

1. Results on valid and test are reported as **estimates that may be optimistic** for new
   components and conditions, not as a guaranteed upper bound.
2. The size of the effect is measured in the modeling stage with a **leave-session-out
   experiment** on the 18 classes that appear in three or more sessions.
3. The final evaluation uses **new real-world photos** of the ESP32-kit components.

Online data augmentation, planned for training, increases the variety of the training images.
It is **not** a remedy for this leakage.

### 5.8 Export Validation

The checks below read the exported files themselves:

| Check | Result |
|---|---|
| Images exported / images per split equal to the approved split | 2,121 / yes (1,472 / 314 / 335) |
| Images without a label file / images different from the raw file | 0 / 0 |
| Boxes exported / boxes per class equal to the cleaned labels | 12,935 / yes |
| Class IDs outside `data.yaml` / names equal to the selected classes | 0 / yes |
| Image contents in two splits | 0 |
| Near-duplicate pairs across splits, recomputed on the exported images | 2, both from different sessions; visually confirmed false matches |
| Near-duplicate pairs across splits from the same session | 0 |
| Ultralytics reads `data.yaml` and finds the image folders | Yes |

![Exported samples](figures/preprocessing_exported_samples.jpg)

*Figure 3: One random image of each split, drawn from the exported image and label files. The
boxes and class names match the components. Source: Notebook 02, section 7.1.*

## 6. Image Preprocessing and Augmentation

Source: [`03_image_preprocessing.ipynb`](../notebooks/preprocessing/03_image_preprocessing.ipynb).

### 6.1 What YOLO Already Does

YOLO (Ultralytics 8.4) handles the following steps itself, so they are **not repeated**:

- It reads images with OpenCV in BGR order.
- It resizes them with linear interpolation, letterboxing at inference.
- It converts BGR to RGB and divides by 255.
- During training, it applies mosaic, scaling (±50%), translation (±10%), HSV changes, and
  horizontal flips.

Its Albumentations stage (blur, CLAHE, grayscale at 1%) is inactive, because that library is not
installed.

### 6.2 Measured Evidence

| Topic | Measurement | Implication |
|---|---|---|
| Small components | At 640, median short side 92 px; 0.1% of boxes under 16 px. At 320, 4.2% under 16 px, including **57% of MLC-Capacitor**, 29% of Fuse, 19% of Push-Switch, and 17% of Tact-Switch boxes | The input size trades speed against these classes; to be tested |
| Stretch versus letterbox | The dataset images were stretched to 640 x 640; YOLO letterboxes camera frames. A 16:9 frame stretched to a square makes components 1.78 times taller | Possible shape mismatch between training and inference (suspected); to be tested |
| Brightness and contrast | Brightness median 166 of 255 (90% between 109 and 203); contrast narrow (90% between 41 and 66) | Images are already adjusted; dark scenes are rare |
| Sharpness | Median Laplacian variance 1,085; lowest 16 | Most images are sharp; some are naturally blurred |
| Processing time on this CPU | Resize under 1 ms; CLAHE about 3 ms; sharpening about 1 ms; **denoising about 400 ms** | Denoising is excluded for real-time use |
| Rotating boxes | The enclosing box grows by a median of 18% at 5°, 52% at 15°, and 105% at 45° | Prefer small angles or 90° rotations if rotation is tested |
| Box transformation checks | Identity, letterbox round trip, and double flip: 0.0 px error | The box transformations are exact |

![Stretch versus letterbox](figures/preprocessing_stretch_letterbox.jpg)

*Figure 4: A wide frame, stretched to a square (as the dataset was prepared) and letterboxed (as
YOLO prepares a camera frame). Source: Notebook 03, section 3.3.*

![Image statistics](figures/preprocessing_image_statistics.jpg)

*Figure 5: Brightness, contrast, and sharpness of all 2,121 images. Source: Notebook 03,
section 5.*

### 6.3 Decisions

| Method | Decision | Reason |
|---|---|---|
| Color conversion, normalization, resizing | Left to YOLO | Avoids duplicate processing and a mismatch with inference |
| Grayscale, mean/std normalization | Not used | Color separates several classes; pretrained weights expect values from 0 to 1 |
| Equalization, CLAHE | Not applied | Images are already adjusted. An experiment only if real-world images are darker; it would also have to run at inference |
| Blur, denoising, sharpening as preprocessing | Not applied | Loss of detail; denoising is too slow |
| Input size, augmentation strengths | **Not decided** | To be chosen by experiments in the modeling stage |

Augmentation candidates for the modeling stage are tested one at a time against YOLO's default
augmentation, which serves as the baseline:

- rotation (small angles or 90°);
- vertical flip;
- noise and motion blur;
- occlusion.

Random augmentation is applied to training images only. It is not stored as files.

![Augmentation](figures/preprocessing_augmentation.jpg)

*Figure 6: Random combinations of augmentations with their transformed boxes (illustrative
strengths, not training settings). Source: Notebook 03, section 9.*

## 7. Findings Traceability Table

Statuses: Resolved, Partially Resolved, Accepted Limitation, Deferred, Open. "Prep" refers to
the preprocessing notebooks.

| Finding ID | Original Issue | Action Taken | Before | After | Validation | Notebook | Status |
|---|---|---|---|---|---|---|---|
| DQ-01 | Images without a metadata record | Images kept; background and device `Unknown` | 50 images without metadata | 50 images kept, valid | Image and label checks pass; excluded only from background and device balance | Prep 01, 2.3 | Accepted Limitation |
| DQ-02 | `DATA_TYPE` differs from the image folder | Column dropped; folder kept as `original_split`; new split made | 600 images disagree | Column removed | Column absent from `images.csv` | Prep 01, 2.4 | Resolved |
| DQ-03 | Classes missing from valid or test | Optimized scene split | 45 classes in all splits; 36 with 10+ evaluation boxes | 61 in all splits; 61 with 10+ boxes in valid and test | Recounted on the exported label files | Prep 02, 4.1 and 7.1 | Resolved |
| DQ-04 | Extra spaces in the metadata | Stripped | 91 records (3 backgrounds counted as 4, 4 devices as 5) | 0 | Space check repeated: 0 | Prep 01, 2.1 | Resolved |
| DQ-05 | Leakage between splits | Scene groups; same-session near-duplicates merged; neighbor pairs minimized | 109 shared scenes, 1 near-duplicate pair, 633 neighbor pairs split apart | 0, 0, 59 | Recomputed on the export; near-duplicate search repeated on exported images | Prep 02, 6 and 7.1 | Partially Resolved: all 13 sessions still shared |
| DQ-06 | Missing component quantities | Taken from the labels | 2 records | 0 | Quantity check repeated: 0 | Prep 01, 2.3 | Resolved |
| DQ-07 | Misspelled names; 2 records with internal errors | Official class names; duplicate entry removed; type count recomputed | 340 + 2 records | 0 unmatched names, 0 inconsistent records | Name and consistency checks repeated: 0 | Prep 01, 2.2 | Resolved |
| DQ-08 | Metadata disagrees with the labels | Labels are the source of truth; disagreeing records flagged | 20 records | 22 flagged (2 caused by removing DQ-09 boxes) | Comparison repeated before and after | Prep 01, 5.2 | Partially Resolved: metadata still wrong for 22 records; 1 capacitor label unverifiable |
| DQ-09 | Duplicate boxes on the same object | Smaller box of each pair removed | 12,937 boxes; 2 same-class pairs with IoU above 0.5 | 12,935 boxes; 0 pairs | Overlap check repeated; visual close-up check | Prep 01, 3 and 5.1 | Resolved |
| LIM-01 | Few capture sessions | Scene split; session leakage documented; leave-session-out experiment planned | 14 sessions (13 groups) | Unchanged; effect not yet measured | Session sharing measured: 13 of 13 | Prep 02, 6 | Accepted Limitation |
| LIM-02 | Few backgrounds and devices | Balanced across splits; augmentation candidates listed | Background / device gap 10.7 / 25.9 pp | 9.8 / 9.5 pp | Recomputed on the final split | Prep 02, 4.1; Prep 03, 7 | Accepted Limitation |
| LIM-03 | Classes photographed in only one session | Scene split gives them evaluation data; results flagged as possibly optimistic | 22 single-session classes; in the published split 16 classes (of all 61) missing from valid or test | All 61 classes evaluable (10+ boxes in valid and test) | Per-class counts in the export | Prep 02, 5 | Accepted Limitation |
| LIM-04 | Small components | Sizes measured per input size; affected classes identified | 16.9% of boxes under 1% of the image area | No change to the data | Measurement only | Prep 03, 3.2 | Deferred (modeling: input size experiment) |
| LIM-05 | Images stretched to 640 x 640 by the authors | Difference from letterboxed inference shown | Original aspect ratio unknown | No change to the data | Visual comparison | Prep 03, 3.3 | Deferred (modeling: stretch vs letterbox test) |
| LIM-06 | Generalization to the real world | Session leakage documented; real-world test planned | Not measurable with this dataset | Not measured yet | - | Prep 02, 6 | Deferred (evaluation: new photos of kit components) |
| LIM-07 | Real-time target not defined | Processing times measured; slow methods excluded | No target device or speed | Denoising (about 400 ms) excluded | Timings on this CPU | Prep 03, 6 | Open: device and speed to be defined |

No finding or limitation from the exploration stage is left without an action, a decision, or a
plan.

## 8. Before and After Comparisons

| Aspect | Before (raw, published split) | After (cleaned, approved split) |
|---|---|---|
| Images | 2,121 | 2,121 (none removed) |
| Boxes | 12,937 | 12,935 |
| Duplicate boxes (same class, IoU above 0.5) | 2 | 0 |
| Metadata records with space problems / misspelled names | 91 / 340 | 0 / 0 |
| Metadata records disagreeing with labels | 20 | 22 (flagged; labels are the source of truth) |
| Split sizes | 1,478 / 438 / 205 | 1,472 / 314 / 335 |
| Classes in all splits | 45 | 61 |
| Fewest boxes of a class in valid or test | 0 | 10 |
| Boxes per split | - | 8,910 / 1,973 / 2,052 |
| Shared scenes / near-duplicate pairs / neighbor pairs split apart | 109 / 1 / 633 | 0 / 0 / 59 |
| Test images from a session seen in train | 100% | 100% (remaining risk) |

## 9. Final Dataset Structure

```text
data/
├── raw/                          unchanged (4,246 files, verified by MD5)
├── cleaned/
│   ├── labels/                   2,121 YOLO label files (12,935 boxes)
│   └── images.csv                one row per image: raw image path, cleaned metadata, flags
└── processed/
    └── yolo_dataset/             ready for training (about 145 MB)
        ├── data.yaml             nc: 61, class names in ID order, relative paths
        ├── train/images, labels  1,472 images, 8,910 boxes
        ├── valid/images, labels    314 images, 1,973 boxes
        └── test/images, labels     335 images, 2,052 boxes
```

`data.yaml` keeps the original class order and IDs (0-60). It has no `path` entry, so
Ultralytics resolves the image folders relative to the file itself. The `data/` folder is not
stored in Git; it is rebuilt by running the three notebooks in order.

**Supporting reports** in [`preprocessing/`](preprocessing/):

| File | Content | Created by |
|---|---|---|
| `cleaning_changes.csv` | All 124 changes: finding, item, field, before, after, reason | Notebook 01, 6 |
| `split_assignment.csv` | Split, original split, session, scene, and group of every image | Notebook 02, 7 |

## 10. Decisions and Rationale

| Decision | Rationale | Decided by |
|---|---|---|
| Keep all 61 classes | Uses all data; a kit subset can be derived and tested later | Project owner |
| Split by scene groups | The only strategy that covers all classes with no shared scenes | Project owner |
| Optimized 70/15/15 split (1,472 / 314 / 335) | Meets every goal and keeps the most training data | Project owner |
| Test results are estimates that may be optimistic | Session-level leakage remains | Project owner |
| The test set is never used to choose models or settings; experiments are compared on valid | Keeps the final test unbiased | Project owner |
| Input size, filters, and augmentations are decided by experiments | Effects on accuracy can only be measured by training | Project owner |
| Online augmentation is for variety, not for leakage | It does not separate the physical components | Project owner |
| Labels are the source of truth; metadata only for analysis | Labels were correct in every checkable case; metadata appears derived from them | Technical, from evidence |
| Keep the larger box of each duplicate pair | It encloses the whole component (visual check) | Technical, from evidence |
| Keep near-duplicate images; group them instead | They are separate photos; leakage is handled by grouping | Technical |
| Merge only same-session near-duplicate pairs; treat the two iPhone sessions as one group | Cross-session pairs were false matches; iPhone sessions have no dates | Technical |
| Optimization criteria and thresholds (1 pp size, 10 pp balance, 60 s neighbors) | Follow the agreed priorities; thresholds chosen as reasonable, not tuned | Technical |
| Do not copy images into `data/cleaned/` | Cleaning changes no image; avoids duplicate large files | Technical |
| No image preprocessing before training; Albumentations not installed | Avoids duplicate processing; enabling it is an experiment | Technical |

## 11. Limitations and Open Issues

- **Session-level leakage (DQ-05, LIM-01):** every test image comes from a session seen in
  training. Its effect is unknown until the leave-session-out experiment is run.
- **Few evaluation boxes for some classes:** several classes have only 10-15 boxes in valid or
  test (for example Arduino-Uno with 10 in valid). Their scores are uncertain and should be
  reported with their counts.
- **Metadata:** 22 records still disagree with the labels, 50 images have no metadata, and one
  capacitor label cannot be verified from its image. Training is not affected.
- **Thresholds are judgment calls.** The 60-second neighbor definition, the 10 pp balance
  threshold, and the dHash distance of 8 are reasonable choices; they were not tuned.
- **The optimization finds a good split, not a proven best one.** It is a seeded local search.
- **Open:** the real-time target (device and speed), the components of the ESP32 kit, the
  collection of new real-world photos, and the training environment.

## 12. Conclusions and Recommendations for Modeling

**Conclusion.** The dataset is clean, and its new split can be used for training and for
comparing experiments. Every class can be evaluated. Scene-level leakage and near-duplicate
leakage are removed, and most consecutive photos stay together. The remaining session-level
leakage means that results on valid and test may be optimistic. Generalization must be confirmed
on new real-world photos.

**Recommendations for the modeling stage:**

1. **Baseline:** train with YOLO's default settings on `data/processed/yolo_dataset/data.yaml`.
2. **Use valid only** to compare experiments and choose settings. Use test **once**, for the
   final model, and report it as an estimate that may be optimistic.
3. **Report per-class results** with box counts, especially for the small classes (MLC-Capacitor,
   Fuse, Push-Switch, Tact-Switch) and for the classes with few evaluation boxes.
4. **Planned experiments**, one change at a time against the baseline:
   - input size, comparing accuracy on the small classes and speed;
   - stretched versus letterboxed inference on real camera images;
   - additional augmentations: small-angle or 90° rotation, vertical flip, noise, motion blur,
     occlusion;
   - a model trained only on the ESP32-kit classes against the 61-class model evaluated on those
     classes.
5. **Measure the leakage effect** with a leave-session-out experiment on the 18 classes that
   appear in three or more sessions.
6. **Collect new photos** of the kit components, under new conditions, as the final real-world
   test set.
7. **Define the real-time target** (device and frames per second) before choosing the model size
   and input size.

## 13. References to Notebooks

| Topic | Notebook and section |
|---|---|
| Raw data fingerprint and loading | Prep 01, 1 |
| Metadata cleaning (DQ-04, DQ-07, DQ-06, DQ-01, DQ-02) | Prep 01, 2.1-2.4 |
| Duplicate boxes (DQ-09) | Prep 01, 3 |
| Duplicate images decision | Prep 01, 4 |
| Post-cleaning validation; metadata and labels (DQ-08) | Prep 01, 5.1-5.2 |
| Cleaned export and raw-data check | Prep 01, 6 |
| Class set options | Prep 02, 2 |
| Grouping strategies, session overlap, neighbor pairs | Prep 02, 3 |
| Strategy comparison | Prep 02, 4 |
| Optimization and ratio comparison | Prep 02, 4.1 |
| Coverage, balance, fewest evaluation boxes | Prep 02, 5 |
| Leakage validation, near-duplicate visual check, remaining session risk | Prep 02, 6 |
| Export and validation of the YOLO dataset | Prep 02, 7-7.1 |
| What YOLO already does | Prep 03, introduction |
| Image representation, resizing, small components, letterbox | Prep 03, 2-3 |
| Color, normalization, enhancement, filtering | Prep 03, 4-6 |
| Augmentation and box transformation | Prep 03, 7-9 |
| Recommendations | Prep 03, 10 |
