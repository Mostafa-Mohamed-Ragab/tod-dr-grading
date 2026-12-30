# Data preparation

The experiment scripts start from a 224 px image cache (see `build_cache_224.py`). This file records how the images and tables behind that cache were prepared from the raw downloads. The preparation was done with Google Colab cells, which are in `data/preprocessing/` (`01_preprocess.py` for section 2, `02_dedupe_groups_folds.py` for section 3, `04_messidor2_prepare.py` for section 4; they come from the companion study and were used unchanged). Set `DUP_THR = 0.95` in `02_dedupe_groups_folds.py`. The steps and parameters below are those used.

## 1. Datasets
EyePACS, DDR, APTOS 2019, DeepDRiD and IDRiD (training and held-out folds in the leave-one-domain-out protocol) and Messidor-2 (held-out only). Grades are the 0 to 4 ICDR scale in every dataset. Images and grades are not redistributed; download them from the providers and follow their terms:

| Dataset | Terms |
|---|---|
| EyePACS | Kaggle Diabetic Retinopathy Detection competition terms |
| APTOS 2019 | Kaggle APTOS 2019 Blindness Detection rules (non-commercial research) |
| DDR | CC BY-NC-SA 4.0 |
| DeepDRiD | CC BY-SA 4.0 |
| IDRiD | CC BY 4.0 |
| Messidor-2 | ADCIS licence agreement (images from ADCIS; adjudicated grades of Krause et al. 2018) |

Unified table (one row per image): `dataset, image_id, path, label, orig_split, patient, quality, source`. DeepDRiD: 11 images with conflicting eye-laterality labels were dropped; the DeepDRiD quality flag is kept in the table but not used by any script here.

## 2. Preprocessing (to 384 px)
- JPEG files are decoded at reduced resolution (the largest reduction that keeps both sides at least 576 px); the crop box is found on a 4-fold subsample of the image.
- Background colour: channel-wise median of four corner patches of side k = max(3, floor(min(H, W) / 20)). This handles black and grey surrounds.
- A pixel is foreground if its largest channel difference from the background exceeds 12 (0 to 255 scale). A row or column is kept if more than 2% of its pixels are foreground. If fewer than five sampled rows or columns qualify, the full image is used.
- Crop to the first and last kept row and column, pad with black to a square with the content centred, resize to 384 x 384 (bilinear), save as JPEG with quality 95.
- 53,415 images were processed; their paths are listed in `processed.csv`. Per dataset: EyePACS 35,126; DDR 12,522; APTOS 3,662; DeepDRiD 1,589; IDRiD 516.

## 3. Duplicate removal, groups and folds
- Fingerprint of each processed image: 32 x 32 green channel, Gaussian high-pass (sigma 2), eroded content mask (3 iterations), L2-normalised. All pairs are compared by cosine similarity.
- Threshold 0.95, within and across datasets. At or above 0.95: 401 pairs inside one dataset and 0 across datasets (at 0.93: 10 cross-dataset pairs, visually distinct). In 58 of the 401 pairs the two labels differ.
- Removed 470 images (EyePACS 77, DDR 180, APTOS 176, DeepDRiD 28, IDRiD 9): 39 near-black images (EyePACS 38, DDR 1); 322 extra copies of images whose duplicates agree in label (one copy kept); 109 images whose duplicates disagree in label (all copies dropped). Where a duplicate crosses datasets the copy in the smaller dataset is kept (priority IDRiD, DeepDRiD, APTOS, DDR, EyePACS).
- Result: 52,945 images (EyePACS 35,049; DDR 12,342; APTOS 3,486; DeepDRiD 1,561; IDRiD 507).
- Images linked by a duplicate or by the same patient form a group (34,291 groups, largest 4 images). Folds were made with `StratifiedGroupKFold(5, shuffle=True, random_state=0)` per dataset. The leave-one-domain-out experiments do not use the folds; they hold out whole datasets.
- Output `unified/final_table.csv` with columns `dataset, image_id, proc_path, label, group, fold, quality, source, orig_split`.

## 4. Messidor-2 (held-out only)
- 1,748 graded images; the 4 images graded ungradable were removed, leaving 1,744 images from 874 patients. Grades: the adjudicated ICDR grades of Krause et al. 2018; patient groups from the left/right pairs in the provider's pairing file.
- Same crop, pad and resize to 384 px as above. Comparison with the fingerprints of the other five datasets at 0.95 found no cross-dataset duplicate (highest similarity below 0.93) and 7 similar pairs inside Messidor-2.
- Grade counts: 0: 1,017; 1: 270; 2: 347; 3: 75; 4: 35 (referable DR, grade 2 or higher: 457, 26.2%).
- Saved as `cache/img384_messidor2.u8` (N x 384 x 384 x 3 uint8) and `cache/messidor2_table.csv`. The experiment scripts resize it to 224 px on load.

## 5. 224 px training cache
`build_cache_224.py` reads `unified/final_table.csv`, resizes every processed image to 224 x 224 (Lanczos) and writes `cache/img224.u8` and `cache/cache_table.csv` (row i of the table is image i of the array).

[TODO before release: add the original preprocessing, deduplication and Messidor-2 scripts to this folder.]
