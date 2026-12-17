# Quantum-inspired agent-based modelling of diabetic retinopathy progression

**A matched comparison of Monte Carlo and simulated bifurcation for two-year spatial prediction**

Dhanvin Ganeshkumar · QLab, Thomas Jefferson High School for Science and Technology · Supervisor: Dr. Mark Hannum

This repository holds the code, the derived dataset, the fitted models, the results and the written report of a
three-part research project. Parts 1 and 2 are finished; part 3 is in progress. It is research code only and must not be used for clinical decisions.

## The three questions

| Part | Question | Answer |
|---|---|---|
| 1 | Can paired fundus photographs taken two years apart be turned into aligned regional "agents" with a worsened / not-worsened label? | Yes: 858 eye pairs from 508 patients, at seven grid sizes. The labels are noisy. |
| 2 | Does a spatial Ising model, in which neighbouring regions influence each other, predict worsening better than the same model without that influence? | No. On the held-out test eyes the two models gave identical maps (difference in Dice 0.000). |
| 3 | Is simulated bifurcation, a quantum-inspired solver, faster than Monte Carlo simulated annealing on the same problems, computer and time? | In progress. Not reported yet. |

The full account is in [`report/report.pdf`](report/report.pdf). A short version is in
[`results/RESULTS_SUMMARY.md`](results/RESULTS_SUMMARY.md) and the long one, including what went wrong along the way,
in [`results/FINDINGS.md`](results/FINDINGS.md).

## Results at a glance

All 21 tested models (three kinds at each of seven grid sizes) on the 90 held-out test eyes:

![All models and metrics](report/figures/all_models_metrics.png)

Final test at the primary 6×6 grid (53 patients, 90 eye pairs, test set read once):

| Model | Dice | Brier skill | AUC (any worsening) |
|---|---|---|---|
| Independent Ising (J = 0) | 0.516 | 5.2% | 0.670 |
| Spatial Ising (J = 0.1) | 0.516 | 5.3% | 0.666 |
| XGBoost | 0.514 | 5.9% | 0.672 |
| Always-empty map (no model) | 0.509 | – | – |

Half of the test eyes have no worsened region, and an eye with no worsening scores a Dice of 1 for an empty
prediction. That is why predicting nothing already scores 0.509.

## How a region gets its label

![Pipeline on one training eye](report/figures/pipeline_example_masks.png)

The baseline image is aligned to the follow-up image of the same eye, vessels and four lesion types are segmented on
both, the eye is cut into a grid, and a region is labelled *worsened* if its lesion area grew by more than is usual
in clinically stable eyes.

## What is in this repository

```
configs/protocol.yaml   every fixed protocol value (split seed, QC limits, ...)
src/drising/            the library: alignment, segmentation, regions, labels, Ising model, statistics
scripts/                the pipeline, numbered in the order it was run
tests/                  unit tests
data/                   the derived dataset (see data/README.md)
models/                 the fitted weights of all 21 tested models (see models/README.md)
results/                every result table, figure and log
report/                 the written report (LaTeX source, figures, PDF)
docs/PLAN.md            the implementation plan written before the work started
DEVIATIONS.md           every change from the original proposal, with its reason
```

## Reproducing the work

The derived tables in `data/` are enough to refit the models and rebuild the figures without the photographs.

```
# 1. environment (Windows PowerShell; needs Python 3.11 and, for segmentation, an NVIDIA GPU)
.\scripts\setup_env.ps1 -VenvDir C:\venvs\drising
$env:PYTHONPATH = "src"

# 2. optional: the photographs (2.4 GB) and the full pipeline from them
python scripts/01_download.py data        # then 02 ... 07

# 3. models, design freeze, final test
python scripts/08_fit_models.py
python scripts/14_freeze_design.py
python scripts/15_final_test.py           # refuses to run if a final test result already exists
```

Each script's header says what it reads and writes. `results/frozen_design.json` records every choice that was made
before the test set was read, and `results/frozen_design.sha256` its hash.

## Data and credits

- **Images:** [Retinal DR Longitudinal](https://huggingface.co/datasets/usama10/retinal-dr-longitudinal)
  (Usama, Pazo, Li and Liu, Tianjin Medical University Eye Hospital), licence CC BY-NC 4.0. The photographs are
  **not** in this repository, because the dataset card does not allow them to be redistributed. Everything under
  `data/` and `models/` is derived from that dataset and is shared under the same non-commercial licence; see
  [`data/README.md`](data/README.md).
- **Segmentation:** [fundus-lesions-toolkit](https://github.com/ClementPla/fundus-lesions-toolkit) and the released
  checkpoint of fundus-vessels-toolkit (MAPLES-DR).
- **Simulated bifurcation:** the [`simulated-bifurcation`](https://pypi.org/project/simulated-bifurcation/)
  package, version 2.0.0, and Goto et al., *Science Advances* 2019 and 2021.

## Limits

One dataset and 53 test patients; the two visits were photographed on different cameras, which inflates the measured
worsening; there is no ground truth for the segmentations.
