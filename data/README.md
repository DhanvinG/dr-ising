# Derived dataset

Region-level ("agent") tables built from the public dataset
[usama10/retinal-dr-longitudinal](https://huggingface.co/datasets/usama10/retinal-dr-longitudinal).

**Licence and credit.** The source dataset is CC BY-NC 4.0 (Usama, Pazo, Li and Liu; images acquired at Tianjin
Medical University Eye Hospital). The files here are adapted from it and are shared under the same licence:
non-commercial use only, with credit to the source dataset. The photographs themselves are not included, because
the dataset card does not allow raw images to be redistributed; `scripts/01_download.py` fetches them into `data/raw/`.

## Files

| File | Rows | What it is |
|---|---|---|
| `processed/patients.csv` | one per patient | clinical values from the source spreadsheet, eligibility and the frozen train / val / test split |
| `processed/pairs.csv` | one per image pair | the pairing found by matching every baseline image against every follow-up image of the same patient |
| `processed/pairs_final.csv` | 858 | the eye pairs that passed alignment quality control, with their transform and split |
| `processed/agents_g{G}.parquet` | one per region | measurements of every region at grid size G (6, 8, 10, 12, 16, 20, 24): vessel density, area of each lesion type at both visits, position |
| `processed/labelled_g{G}.parquet` | one per region | the same plus patient covariates, the worsening score `s` and the label `z` (1 = worsened) |
| `interim/registration.csv` | one per baseline image | alignment result and quality measures for every candidate pair |

The per-image segmentation masks (vessels, four lesion types, usable field; 1,738 files, 56 MB) are attached to the
repository's release as `masks.zip`. Unzip them into `data/interim/masks/` to rerun scripts 06 onward.

## Main columns of `labelled_g{G}.parquet`

- `key`, `patient_num`: eye pair and patient
- `row`, `col`, `valid`: position of the region in the G×G grid and whether at least half of it is usable retina
- `V`: vessel density at baseline; `MA_count`: microaneurysm count at baseline
- `{MA,HEM,EX,CWS}_base`, `_follow`, `d_`: fraction of the region covered by each lesion type at baseline, at
  follow-up, and the change
- `split`: `train`, `val` or `test` (by patient); `stable`, `progressed`: clinical grade did not change / increased
- `s`: worsening score; `z`: label, 1 if `s` is above the 95th percentile of stable training eyes

The labels are noisy: the two visits used different cameras, and the label follows clinical progression only weakly
(AUC about 0.63). See the report before using them for anything else.
