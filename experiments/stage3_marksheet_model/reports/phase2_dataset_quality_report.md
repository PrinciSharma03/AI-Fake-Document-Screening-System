# Stage 3 Phase 2 — Dataset Quality & Split Verification Report

- **Total usable marksheet images:** `2600`
- **Unique document groups:** `1300`
- **Class distribution:** Genuine (`0`) = `1300`, Manipulated (`1`) = `1300`
- **Corrupt images:** `0`
- **Exact SHA-256 duplicates:** `0`
- **Cross-group tight perceptual pairs (reviewed; template siblings kept separate):** `12832`
- **QA & Privacy Passed:** `True`

## Split Distribution
{
  "test": {
    "0": 195,
    "1": 195
  },
  "train": {
    "0": 910,
    "1": 910
  },
  "validation": {
    "0": 195,
    "1": 195
  }
}

## Evaluation Cohorts
{
  "e3v1_train": {
    "0": 60,
    "1": 60
  },
  "e3v1_unseen_resample": {
    "0": 40,
    "1": 40
  },
  "familiar_test": {
    "0": 35,
    "1": 35
  },
  "familiar_train": {
    "0": 850,
    "1": 850
  },
  "familiar_val": {
    "0": 65,
    "1": 65
  },
  "unseen_test_template": {
    "0": 120,
    "1": 120
  },
  "unseen_val_template": {
    "0": 130,
    "1": 130
  }
}

## Manipulation Type Counts
{
  "none": 1300,
  "retype_patch": 200,
  "copy_move_patch": 200,
  "resample_jpeg_patch": 200,
  "erase_and_overwrite": 200,
  "brightness_contrast_splice": 200,
  "local_sharpen_or_blur_tamper": 200,
  "e3v1_paste": 30,
  "e3v1_retype": 30,
  "e3v1_resample": 40
}