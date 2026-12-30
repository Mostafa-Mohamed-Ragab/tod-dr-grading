# Ordinal self-distillation with fixed cutpoints (TOD) for cross-dataset diabetic retinopathy grading

Code for the paper *Ordinal Self-Distillation with Fixed Cutpoints Improves Cross-Dataset Diabetic Retinopathy Grading* (under preparation).

TOD combines a cumulative-link ordinal head with learned, shared cutpoints and distillation from an EMA teacher on the per-threshold probabilities. It is evaluated by leave-one-domain-out (LODO) training over six public datasets, with quadratic weighted kappa (QWK) on the held-out dataset.

## Naming note
In the code, result files and arm keys the method is still called **COMBO** (its earlier name). Everywhere in the paper it is **TOD**. They are the same thing. `ORD` is the same head without distillation, `REG` is regression with fixed cutpoints, `REG_KD` is regression with the same distillation, `ERM` is softmax cross-entropy.

## Data (not included)
Images are not redistributed. Download the public datasets from their original sources and respect their licenses: EyePACS, DDR, APTOS 2019, DeepDRiD, IDRiD and Messidor-2.

The experiment scripts read a cache that you build once from those images:
- `cache/cache_table.csv` (columns `dataset`, `idx`, `label`) and `cache/img224.u8` (uint8 memmap of N x 224 x 224 x 3)
- `cache/messidor2_table.csv` and `cache/img384_messidor2.u8` (Messidor-2 at 384 px, resized to 224 on load)

`data/build_cache_224.py` builds the 224 px array and `cache_table.csv` from `unified/final_table.csv`. How that table, the 384 px preprocessed images and the Messidor-2 cache were produced is described in `data/DATA_PREPARATION.md`. The preprocessing, deduplication and Messidor-2 scripts are in `data/preprocessing/` (`01_preprocess.py`, `02_dedupe_groups_folds.py`, `04_messidor2_prepare.py`); they are the scripts of the companion study (Ragab et al., under review) and were used unchanged. In `02_dedupe_groups_folds.py` set `DUP_THR = 0.95` (the value used).

All scripts take the data root from the environment variable `PILOT_ROOT` (default: `/content/drive/MyDrive/datasets` on Google Colab) and write results under it.

## Layout
| Folder | Content |
|---|---|
| `experiments/` | the scripts behind the reported results (see table below) |
| `pilots/` | the earlier exploratory runs from which TOD was chosen (kept for transparency; the paper says TOD was chosen after pilots) |
| `data/` | builds the 224 px image cache |
| `analysis/` | dataset statistics and paired statistics (t-interval and two-way bootstrap CIs, sign-flip and Wilcoxon p-values; `Holm_primary_comparisons.py` gives the Holm-adjusted p-values of the seven primary comparisons) |
| `figures/` | figure and table scripts |

| Script | What it does |
|---|---|
| `R_full_scale_vit.py`, `S_seeds34_regkd_clinical.py` | main ViT-B/16 experiment: ERM, REG, REG_KD, ORD, TOD; 6 targets x 5 seeds; clinical metrics |
| `U_published_methods.py` | GDRNet, DRGen and DGM-DR re-implemented on the same protocol (3 seeds) |
| `W_ord_ablation.py` | ORD arm (head without distillation), completes the 2x2 ablation |
| `X_swin_t.py`, `Z2_swin_t_seeds34.py` | second backbone (Swin-T) |
| `Y_mechanism_cutpoints_calibration.py` | cutpoint trajectories and calibration, ORD vs TOD (descriptive) |
| `Z3_hyperparameter_sensitivity.py` | one-at-a-time sensitivity of TOD (not used for tuning) |
| `Z4_controls_fixed_cuts_distribution_kd.py` | controls: TOD with fixed cutpoints (the final method) and distillation on the grade distribution (seeds 0-2) |
| `Z5_tod_fixed_seeds34_vit.py` | independent check of the final method on new seeds 3-4 (ViT-B/16) |
| `Z6_tod_fixed_swin_t.py` | final method on Swin-T, seeds 0-4 |
| `Z8_distribution_kd_fixed_cuts.py` | control: fixed cutpoints with distillation of the grade distribution instead of the threshold probabilities (seeds 0-2) |
| `Z9_ord_fixed_control.py` | control: cumulative-link head with fixed cutpoints and no distillation (ORD-fixed, `ORDFIX` in the saved files), 6 targets x 5 seeds; added after the main experiments |
| `Z10_ema_weight_averaging_control.py` | control: REG with an EMA copy (`REG_EMA`) and TOD (`TODFIX`), reporting both the student and the EMA copy (`qwk_ema_model`), seeds 0-2 |
| `Z11_todl_matched_init_control.py` | control: TOD-L with the cutpoints initialised at 0.5, 1.5, 2.5, 3.5 (`TODL_M`, cutpoint lr 1e-2; `TODL_M_LOWLR`, lr 1e-3), seeds 0-2 |
| `analysis/Z7_final_statistics_vit.py` | final ViT-B/16 statistics: paired intervals, Holm over 8 comparisons |
| `analysis/Z10_ema_control_summary.py` | reads the saved Z10 runs and prints student vs EMA copy, and TOD minus REG |
| `analysis/Z12_paired_statistics_ord_fixed.py` | per-seed means and paired differences (95% t-intervals over seeds) of ORD-fixed against the other ViT-B/16 arms |
| `analysis/Z13_seed0_extra_metrics_bootstrap.py` | seed-0 clinical metrics (macro-F1, balanced accuracy, over/under-grading, AUC), DDR analysis, image-level bootstrap of TOD minus REG, reliability diagram (Additional file 3 of the paper) |
| `analysis/Z14_patient_level_bootstrap.py` | patient-clustered bootstrap of TOD minus REG for EyePACS and DeepDRiD (the two datasets with a patient identifier) |

Each script is self-contained and was run as one cell in Google Colab (A100). They are resumable: finished runs are skipped. Set `PILOT_SMOKE=1` for a tiny end-to-end check.

## Protocol
LODO over the six datasets; ViT-B/16 (torchvision `IMAGENET1K_V1`), 224 px, batch 32 sampled uniformly over source domains, AdamW (backbone lr 3e-5, weight decay 0.05, head lr x10), cosine schedule with warmup, fp16, gradient clipping 1.0, flips and brightness/contrast jitter, 6000 steps. The metric is QWK on the whole held-out dataset. The recipe is the same for every arm and was not tuned per target.

## Reproducing
```bash
pip install -r requirements.txt   # pinned to the versions of the last Colab runtime (Python 3.13, torch 2.14.1, torchvision 0.29.1; one NVIDIA A100 80 GB)
export PILOT_ROOT=/path/to/datasets      # contains cache/
python experiments/R_full_scale_vit.py   # etc.
python analysis/T_paired_statistics.py
```
Runtime on one A100: about 6 to 8 minutes per run.

## Status of the results
Results are reported in the paper. Experiments `Z2` to `Z11` were added after the main experiment; their outputs are reported in the paper as they stand. The ORD-fixed control (`Z9`) and the controls `Z10` and `Z11` were specified after the main results; the paper says so and does not use them to select the method.

## Citation
See `CITATION.cff`. Archived release: https://doi.org/10.5281/zenodo.25730824

## License
MIT (code only). The datasets have their own licenses.


Naming: in the code and in the saved JSON files the learned-cutpoint arm is `COMBO` (TOD-L in the paper), the final fixed-cutpoint method is `TODFIX` (TOD in the paper) and the fixed-cutpoint head without distillation is `ORDFIX` (ORD-fixed in the paper).

Figures: `figures/V_threshold_shift_figures.py` (Fig. 6a, b, d, e, seed 0 of the final method), `figures/Headroom_fig6c_final.py` (Fig. 6c), `figures/H_fig1_concept.py` (Fig. 1), `figures/F2_fig4_fig5_fig7_final.py` (Figs. 4, 5 and 7), `figures/G_dataset_samples.py` (Fig. 2) and `figures/F_paper_figures_tables.py` (earlier tables). The figures of the revised manuscript come from `figures/H2_fig1_concept_revised.py` (Fig. 1), `figures/D2_fig3_grade_composition.py` (Fig. 3), `figures/F3_fig4_fig5_with_ord_fixed.py` (Figs. 4 and 5, with ORD-fixed), `figures/F4_fig6_score_distributions.py` (Fig. 6) and `figures/F5_fig7b_headroom_large.py` (Fig. 7b).
