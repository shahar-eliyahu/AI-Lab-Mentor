# Exploration Report: ElectroCom61

This report summarizes the exploration stage of the AI Lab Mentor project: three notebooks that
describe the dataset, check its quality, and check for leakage between the splits. It is written
to be read on its own; each section links to the notebook section with the full analysis.

| Notebook | Main question |
|---|---|
| [`01_dataset_overview.ipynb`](../notebooks/exploration/01_dataset_overview.ipynb) | What is in the data? |
| [`02_data_quality.ipynb`](../notebooks/exploration/02_data_quality.ipynb) | Are the files, labels, and metadata valid? |
| [`03_data_leakage.ipynb`](../notebooks/exploration/03_data_leakage.ipynb) | Do related images leak between train, valid, and test? |

No data was modified during this stage. All findings are recommendations for the next stages.

## Contents

1. [Summary](#1-summary)
2. [Objective of the Exploration](#2-objective-of-the-exploration)
3. [Dataset Description](#3-dataset-description)
4. [Key Statistics and Distributions](#4-key-statistics-and-distributions)
5. [Data Quality Findings](#5-data-quality-findings)
6. [Duplicates and Data Leakage](#6-duplicates-and-data-leakage)
7. [All Findings (DQ-01 to DQ-09)](#7-all-findings-dq-01-to-dq-09)
8. [Dataset Limitations](#8-dataset-limitations)
9. [Open Decisions](#9-open-decisions)
10. [Recommendations for Preprocessing](#10-recommendations-for-preprocessing)
11. [Supporting Reports](#11-supporting-reports)

## 1. Summary

- **The dataset is technically clean.** All 2,121 images and 12,937 boxes are valid, and the
  labels are of high quality. Only 2 boxes are duplicates.
- **The metadata CSV has errors.** These include formatting problems, misspelled names, and
  records that disagree with the labels. It is not used for training, so the errors affect
  only the analysis.
- **The current split cannot be used for evaluation:**
  - 16 classes are missing from valid, test, or both (DQ-03).
  - Most capture sessions are spread across the splits, so the test set contains the same
    physical components as the training set (DQ-05).
- **The main weakness is limited diversity.** The data comes from only 14 capture sessions,
  and 20 of the 61 classes were photographed in a single session.
- **Verdict:** the dataset is suitable for training, after a new group-aware split. The final
  model must also be tested on new real-world photos.

## 2. Objective of the Exploration

The project goal is real-time detection of electronic components. The exploration stage
answers one question before any model is trained: **can this dataset support that goal, and
what must be fixed or decided first?** In practice:

- Describe the content, the split, and the capture conditions.
- Verify that the files, labels, and metadata are valid.
- Check whether the train, valid, and test sets are truly independent.
- Record every problem with a stable ID (DQ-xx), a severity, and a recommendation, without
  fixing anything yet.

## 3. Dataset Description

| | |
|---|---|
| Name | ElectroCom61, version 2 |
| Source | Mendeley Data, DOI 10.17632/6scy6h8sjz.2 |
| License | CC BY 4.0 |
| Task | Object detection, YOLO format bounding boxes |
| Classes | 61 electronic components (for example Arduino-Uno, Buzzer, MOSFET, Zener-Diode) |
| Images | 2,121 JPEG images, 640x640 RGB |
| Preprocessing by the authors | Resized to 640x640 (stretched), auto-contrast, no augmentation |
| Metadata | `Metadata_ElectroCom61.csv`: one record per original photo (2,071 records) |

The metadata records the components in each photo, the background, the phone used, and a
split column (`DATA_TYPE`). Records are matched to image files by the original file name
(Notebook 01, 3.2).

![Annotated examples](figures/annotated_examples.jpg)

*Figure 1: One annotated image for each background, for two of the phones. Images usually
show several components together. Source: Notebook 01, 4.1.*

## 4. Key Statistics and Distributions

### Split

| Split | Images | Share |
|---|---:|---:|
| train | 1,478 | 69.7% |
| valid | 438 | 20.7% |
| test | 205 | 9.7% |
| **Total** | **2,121** | |

### Capture Conditions (from the metadata, 2,071 records)

| Background | Share | | Device | Share |
|---|---:|---|---|---:|
| Wooden | 47.7% | | REDMI | 57.0% |
| Tile | 27.6% | | ONEPLUS_NORD | 18.9% |
| Black | 24.7% | | X | 15.0% |
| | | | iPhone | 9.1% |

There are only three backgrounds, and one phone took more than half of the photos
(Notebook 01, 3.1).

### Image Content

- 12,937 boxes, 6.1 per image on average.
- 1 to 16 component types per image; 5 is the median (Notebook 01, 3.3).

### Class Distribution

Over the whole dataset, the classes are fairly balanced: from 153 boxes (RFID-Scanner) to 339
(IC-Chip), with a median of 211. Per split the picture is very different (Notebook 01, 4.2):

| Split | Min boxes per class | Median | Classes with 0 boxes | Classes with 1-9 boxes |
|---|---:|---:|---:|---:|
| train | 50 | 158 | 0 | 0 |
| valid | 0 | 33 | 16 | 6 |
| test | 0 | 17 | 15 | 10 |

![Class distribution](figures/class_distribution.jpg)

*Figure 2: Boxes per class and split. The classes at the top with a train-only bar have no
boxes in valid or test (DQ-03). Source: Notebook 01, 4.2.*

### Box Sizes

- The median box has a longest side of **21% of the image side**.
- 10.4% of boxes have a longest side under 10% of the image.
- **16.9% of boxes cover less than 1% of the image area.**
- The smallest classes are MLC-Capacitor (median area 0.30%), Push-Switch, and Fuse
  (Notebook 01, 4.3).

![Box size distribution](figures/box_size_distribution.jpg)

*Figure 3: Longest box side as a percentage of the image side. Most components are small to
medium; few cover most of the image. Source: Notebook 01, 4.3.*

## 5. Data Quality Findings

### Files (Notebook 02, 2)

All checks passed. Every image is a valid 640x640 RGB JPEG with a matching label file. No
original photo was exported more than once.

### Labels (Notebook 02, 3)

- **Format:** all 12,937 label lines are valid: 5 values each, class IDs 0-60, and coordinates
  inside the image (3.1).
- **Overlapping boxes:** 10 pairs overlap with IoU > 0.5 (3.2).
  - **2 pairs are duplicate boxes on the same object**: Arduino-Mega, IoU 0.967, and
    Push-Switch, IoU 0.777 (**DQ-09**).
  - The other 8 pairs are different components stacked on each other, and are correct.
- **Unusual sizes:** the smallest box side is 12 pixels. 30 boxes cover more than half of
  the image, and 9 are at least 10 times longer than wide. A visual check found these to be
  real components (3.3).
- **Class spot check:** one random box per class was reviewed visually, and no wrong class
  was found (3.4).

![Overlapping boxes](figures/overlapping_boxes.jpg)

*Figure 4: The 10 overlapping box pairs. The first two are duplicates (DQ-09); the rest are
stacked components. Source: Notebook 02, 3.2.*

### Metadata (Notebook 02, 4)

| ID | Finding | Detail |
|---|---|---|
| DQ-04 | Extra spaces | 89 records. `BACKGROUND` (64), `OBJECT_NAME` (37 trailing, 5 repeated), `DEVICE_NAME` (13) |
| DQ-07 | Misspelled component names | 340 records. `9VolteBattery`, `HighVoltageCeramicCpacitor`, `15VoltageBattery`, `ervoMotor`. In addition, one record lists 4 types but says 5, and another lists PinHeader twice |
| DQ-06 | Missing quantity | 2 records list FilmCapacitor without a number. The labels show 1 in each (resolved) |
| DQ-08 | Metadata disagrees with labels | 2,051 of 2,071 records agree exactly. 13 differ by one object in quantity. 7 list a different class; in every case that could be decided from the image, the labels were correct |
| DQ-01 | Images without metadata | 50 images, all taken on 2024-11-18 (35 train, 10 valid, 5 test). Their files and labels are valid |
| DQ-02 | `DATA_TYPE` differs from the folder | 600 images. The rest of the metadata is equally reliable for these images, so `DATA_TYPE` probably describes an earlier split |

**Conclusion:** the labels, not the metadata, are the source of truth for image content.

## 6. Duplicates and Data Leakage

### Exact and Near Duplicates (Notebook 03, 2-3)

- **No two image files are identical** (MD5 hash).
- Near-duplicates were found with a perceptual hash (dHash, 64 bits); the distance threshold
  of 8 bits was calibrated visually.
  - 41 candidate pairs: 34 within one split, 7 across splits.
  - Of the 7 cross-split pairs, **only one is a real near-duplicate**:
    `IMG_20240228_123921` (train) and `IMG_20240228_123928` (test).
  - The other 6 are false matches.

![Cross-split near-duplicate candidates](figures/cross_split_near_duplicates.jpg)

*Figure 5: The 7 cross-split candidate pairs. Only the last pair shows the same scene.
Source: Notebook 03, 3.*

### Capture Sessions (Notebook 03, 4)

Images were grouped into capture sessions using the time in their file names: a gap of more
than 10 minutes starts a new session. iPhone files have only a sequence number, so a gap of
more than 5 numbers starts a new session.

- **12 timed sessions and 2 iPhone sessions.**
- The count is stable for thresholds between 5 and 30 minutes (13 to 11 sessions).
- **9 of the 12 timed sessions are spread across two or three splits (1,346 images).**
- The first three sessions and both iPhone sessions are in train only.

### Scenes (Notebook 03, 5)

A scene is a session, a background, and an exact set of classes. Of 576 scenes, **109 appear
in more than one split (914 images)**. This is a lower bound: a component that leaves the
frame changes the class set, so the confirmed near-duplicate pair falls into two different
scenes.

### Classes per Session (Notebook 03, 6)

- **20 classes appear in only one session**, 21 in two, 11 in three, and 9 in four.
- 15 of the 16 classes missing from valid or test come only from train-only sessions. The
  exception is ESP32.
- This explains DQ-03. It also means that a strict split by session cannot place these 20
  classes in more than one split.

**Conclusion:** the current split leaks at the session level, with at least one
near-duplicate between train and test. Results on the current valid and test sets would be
optimistic; the size of this effect has not been measured.

## 7. All Findings (DQ-01 to DQ-09)

Severity criteria:

- **High:** can make training or evaluation results misleading.
- **Medium:** limited effect on the training data.
- **Low:** affects only the metadata, which is not used for training.

| ID | Finding | Affected | Severity | Status | Recommendation | Details |
|---|---|---|---|---|---|---|
| DQ-01 | Images without a metadata record (all taken on 2024-11-18) | 50 images | Low | Investigated | Keep the images; their image and label files are valid | 02, 4.4 |
| DQ-02 | `DATA_TYPE` differs from the image folder | 600 images | Low | Investigated | Ignore `DATA_TYPE`; the folders define the split | 02, 4.4 |
| DQ-03 | Classes missing from valid or test; 20 classes appear in only one session | 16 classes | **High** | Investigated | Choose a grouping strategy for the new split (section 9) | 01, 4.2; 03, 6 |
| DQ-04 | Leading, trailing, or repeated spaces in the metadata | 89 records | Low | Investigated | Strip spaces in the cleaned metadata | 02, 4.1 |
| DQ-05 | Leakage: 9 of 12 sessions span several splits; 1 near-duplicate pair across splits | 1,346 images | **High** | Verified | Group-aware split; treat current results as optimistic | 03, 2-5 |
| DQ-06 | Missing FilmCapacitor quantity; the labels show 1 | 2 records | Low | Resolved | Take the quantity from the labels | 02, 4.3 |
| DQ-07 | Misspelled component names, plus 2 records with internal errors | 340 records | Low | Investigated | Correct the names in the cleaned metadata | 02, 4.2 |
| DQ-08 | Metadata lists different classes or quantities than the labels | 20 records | Low | Investigated | Use the labels as the source of truth | 02, 4.3 |
| DQ-09 | Duplicate box on the same object (Arduino-Mega, Push-Switch) | 2 boxes | Medium | Verified | Remove the duplicate boxes in the cleaning stage | 02, 3.2 |

## 8. Dataset Limitations

These are properties of the dataset itself, not errors that cleaning can fix.

- **Limited diversity.** The data comes from 14 capture sessions, three backgrounds, and four
  phones, and many classes appear in one or two sessions. A model may learn the specific
  physical components and their surroundings rather than the general look of each class
  (suspected, not verified).
- **Stretched images.** The authors resized all images to 640x640 without keeping the aspect
  ratio, so component shapes may be distorted. The original photos are not available.
- **Small objects.** About 17% of boxes cover less than 1% of the image. Reducing the input
  size for speed is likely to hurt the smallest classes first.
- **Evaluation will remain partial.** Any split of this data measures generalization to new
  components and conditions only partly. A real test requires new photos.

The analysis itself also has limits:

- iPhone images have no date, so they may belong to one of the timed sessions.
- Scene grouping misses related images when a component is out of frame.
- The near-duplicate threshold was calibrated visually on examples.
- Label correctness was spot-checked, not reviewed for every box.

## 9. Open Decisions

None of these is decided yet. They will be made after reviewing the findings and, where
possible, based on experiments:

1. **Grouping level for the new split** (DQ-03, DQ-05):

   | Option | Advantage | Disadvantage |
   |---|---|---|
   | By session | Strongest protection against leakage | 20 classes could appear in only one split and could not be evaluated |
   | By scene | Every class can appear in every split | Photos of the same physical components stay in different splits |
   | Hybrid | By session where possible, by scene only for single-session classes | Results for those classes must be reported separately as less reliable |

2. **Collecting new photos** of the single-session classes, which would allow a fair split
   and a real-world test set.
3. **Real-time target:** the target device and required speed are not yet defined. They
   affect the choice of input size, given the small objects.
4. **Training input size:** to be chosen by experiments, with attention to the smallest classes.

## 10. Recommendations for Preprocessing

These are recommendations for the next stages, not decisions. The split strategy, the input
size, and the real-time target remain open (section 9).

| Stage | Recommendation | Related |
|---|---|---|
| Cleaning | Remove the 2 duplicate boxes | DQ-09 |
| Cleaning | Create a cleaned copy of the metadata: strip spaces, correct names, take missing quantities from the labels | DQ-04, DQ-06, DQ-07 |
| Cleaning | Keep the 50 images without metadata; use the labels as the source of truth for image content | DQ-01, DQ-08 |
| Cleaning | Ignore `DATA_TYPE`; the folders define the current split | DQ-02 |
| Splitting | Build a new, group-aware split from `data_quality/image_groups.csv`, after the grouping decision | DQ-03, DQ-05 |
| Splitting | Keep the confirmed near-duplicate pair in the same split | DQ-05 |
| Splitting | Check that every class appears in every split, or document the exceptions | DQ-03 |
| Training | Measure the effect of the input size on the smallest classes before reducing it, and report their results separately | Section 4 |
| Evaluation | Treat any result on the current split as optimistic; test the final model on new photos | DQ-03, DQ-05 |

The raw data in `data/raw/` stays unchanged. All cleaned data goes to `data/processed/`.

## 11. Supporting Reports

The detailed results behind this report are saved as CSV files in
[`data_quality/`](data_quality/). The notebooks regenerate them.

| File | Content | Created by |
|---|---|---|
| `quality_findings.csv` | Findings DQ-01, 02, 04, 06, 07, 08, 09 | Notebook 02, 5 |
| `overlapping_boxes.csv` | The 10 box pairs with IoU > 0.5 | Notebook 02, 3.2 |
| `leakage_findings.csv` | Findings DQ-03 and DQ-05 | Notebook 03, 7 |
| `near_duplicate_candidates.csv` | The 41 near-duplicate candidate pairs | Notebook 03, 3 |
| `image_groups.csv` | Session, background, class set, and scene for every image; the input for the new split | Notebook 03, 4-5 |

The figures in [`figures/`](figures/) are copied from the notebook outputs.
