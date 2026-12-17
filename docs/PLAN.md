# Implementation and run plan

**Project:** Quantum-Inspired Agent-Based Modeling of Diabetic Retinopathy Progression — a matched comparison of Monte Carlo and simulated bifurcation for two-year spatial prediction.

**Sources:** the QLab research proposal (13 pp.) and the "Research Project" working notes (14 pp.). Where they differ, the proposal is treated as the protocol; the notes add one requirement the proposal lacks (an XGBoost non-agent baseline).

---

## 1. What the study is

Three questions, deliberately kept separate:

| Goal | Question | Comparison |
|---|---|---|
| 1 | Can paired fundus photos be turned into aligned regional "agents" with a defensible worsened / not-worsened label? | — (dataset construction + QC) |
| 2 | Do interactions between neighbouring regions' outcomes improve prediction? | Spatial Ising (J learned) vs. independent Ising (J = 0), plus XGBoost |
| 3 | On the same frozen energy, does simulated bifurcation (SB) beat Glauber simulated annealing (MC)? | SB vs. MC, same QUBO, device, wall-clock budget |

Fixed protocol values from the proposal:

- **Data:** Retinal DR Longitudinal (Hugging Face `usama10/retinal-dr-longitudinal`), 574 patients, up to 1,148 same-eye pairs via `corrected_manifest.csv`. Exclude DR grades 6 and 7. CC BY-NC 4.0 (non-commercial use, with credit), no redistribution of raw images.
- **Split:** patient-level 80/10/10, stratified by progression label, both eyes together.
- **Registration:** CLAHE green channel → SIFT → RANSAC affine → ECC refinement, follow-up warped onto baseline; the same transform applied to masks. Keep a pair only if common retinal area ≥ 80 % and median inlier reprojection error < 20 px at 1024-px reference width.
- **Segmentation:** MAPLES-DR toolkits — vessels, microaneurysms (MA), haemorrhages (H), exudates (E), cotton-wool spots (CWS) — run before aggressive resizing, documented defaults.
- **Grid:** 8×8, 12×12, 16×16 candidates in the proposal, widened to seven sizes (see §3.9); a cell is an agent if ≥ 50 % valid retina. Choose by validation Brier score with the one-standard-error rule (prefer coarser).
- **Agent state:** `x_i = [V, MA, H, E, CWS]` (vessel density + four lesion area fractions).
- **Label:** `s_i = Σ_k max(0, Δf_ik / σ_k)` over the four lesion classes; `σ_k` = SD of `Δf_ik` over valid regions of clinically stable training eyes (floor 1e-6); `τ` = 95th percentile of `s_i` in those same eyes; `z_i = 1` if `s_i > τ`.
- **Model:** `E(z | X, c) = −Σ h_i z_i − J Σ_(i,j) w_ij z_i z_j`, `h_i = βᵀφ_i`, 8-neighbour grid with `w = 1` orthogonal and `1/√2` diagonal, fitted by L2-regularised maximum pseudolikelihood, each patient given equal total weight.
- **Solvers:** single-site Glauber SA with geometric inverse-temperature schedule vs. `simulated-bifurcation` 2.0.0. Primary budget 1 s per eye; secondary 0.1, 0.5, 1, 5 s; 20 seeded repetitions; timing excludes load/compile/warm-up.
- **Endpoints:** spatial Dice (primary; both empty = 1, one empty = 0); normalised Hamming, worsening-fraction error, lowest energy, time to best. Patient-level bootstrap 95 % CI and two-sided Wilcoxon signed-rank. Secondary high-progression subgroup (> 80th percentile of training-eye burden).

## 2. What I checked on this machine and online

| Item | Finding | Consequence |
|---|---|---|
| Hardware | RTX 4060 Laptop (8 GB), i7-14650HX (16 cores), 32 GB RAM, 123 GB free | Whole study runs locally; no cloud needed |
| Software | Python 3.11, git, VS Build Tools 2022; torch, OpenCV, numba, scikit-learn, scikit-image, pandas, huggingface_hub already present; xgboost missing | Use a fresh virtual environment with pinned versions anyway |
| Dataset | Public, ungated, 2,435 files, **2.44 GB**; manifest columns `key, patient_id, baseline_index, followup_index, baseline_path, followup_path, quality, method, reassigned` | One `snapshot_download` call |
| Lesion toolkit | `ClementPla/fundus-lesions-toolkit` (PyPI copy is an old beta — install from GitHub). `segment(img, device, weights='ALL')`, U-Net/ResNeSt-50, weights pulled from Hugging Face Hub | "ALL" = the combined-data weights the proposal specifies |
| Vessel toolkit | `gabriel-lepetitaimon/fundus-vessels-toolkit`, GitHub only, **compiles Cython extensions**; `segment(raw)`, U-Net/ResNet-34 trained on FIVES | Needs the C++ compiler (present). Fallback: load its checkpoint directly with `segmentation-models-pytorch` |
| SB package | `simulated-bifurcation` 2.0.0 on PyPI, needs `numpy ≥ 2.0`, `torch ≥ 2.2` | NumPy 2 must be compatible with both toolkits — first thing to verify in the environment |

Not yet verified (first tasks in Phase 0–1): the exact call signature of `simulated-bifurcation` 2.0.0 (the API changed between 1.x and 2.0), and whether the clinical spreadsheet records DR grade per patient or per eye.

## 3. Findings that affect the design

These come from working through the maths and the dataset card. None changes the protocol; each adds a check or a reference so the result is interpretable.

1. **Pseudolikelihood reduces to logistic regression.** For `z ∈ {0,1}`, `P(z_i = 1 | rest) = σ(h_i + J Σ_j w_ij z_j)`. So the spatial model is a weighted logistic regression on `[φ_i, n_i]` where `n_i` is the weighted sum of the *true* neighbour labels, and the coefficient on `n_i` is `J`. The J = 0 ablation is the same regression without that column. One code path, one flag — which is exactly the "otherwise identical" ablation the proposal asks for.
2. **An exact optimum is available, so add it as a reference.** If the learned `J ≥ 0` the energy is submodular and the global minimum is found exactly by min-cut in milliseconds (otherwise a small integer programme does it at 64–256 variables). Adding this gives a true optimality gap and "time to optimum" for both solvers, and lets Goal 2 use the exact map so the J question is not contaminated by solver error. It also sets expectations: at this size both solvers may reach the optimum well inside 0.1 s, in which case the informative results are the short-budget curves and time-to-optimum, not the 1 s Dice.
3. **The lowest-energy map of the J = 0 model is just `p_i > 0.5`.** With worsening at roughly 5–8 % of cells, most cells sit far below 0.5, so predicted maps may be largely empty and Dice becomes dominated by the empty-map convention. This must be measured on validation before anything is frozen (fraction of empty predicted and empty observed maps per grid). If it is severe, the options are a validation-chosen bias on `h` or reporting Dice on non-empty eyes as a secondary — a protocol decision for you and Dr. Hannum, to be made before the test set is opened.
4. **By construction, 5 % of cells in stable eyes are labelled "worsened".** That is ~3 cells per stable eye at 8×8 and ~13 at 16×16 if spread evenly — label noise that no model can predict. Add a label-validity check: eye-level worsened-cell burden should separate clinically progressing from stable eyes (report AUC on training data). If it does not, the problem is in registration or segmentation, not the Ising model.
5. **Baseline and follow-up come from different cameras/resolutions** (2992×2000 vs 3472×2320). A systematic shift in segmentation sensitivity would look like progression everywhere. Check `Δf_k` distributions in stable eyes are centred near zero per lesion class; this is also what the proposal's Challenge 2 sensitivity analysis is for.
6. **Fair timing needs care on a laptop.** Run the benchmark on mains power, single-threaded, one job at a time, with solver order randomised within each eye and repetition so thermal throttling cannot favour one solver. Use CPU for both as the primary device (GPU overhead dominates at ≤ 256 variables); a GPU curve can be secondary. Report work-normalised units (sweeps / integration steps) alongside wall-clock, because MC will be Numba-compiled and SB runs in PyTorch — an implementation difference the wall-clock number alone would hide.
7. **Eye laterality is unknown,** so "normalised position" means different anatomy in left and right eyes. Optional, pre-registered improvement: detect the optic-disc side and mirror to a canonical orientation. Decide before fitting.
8. **Schedule.** The proposal's Milestone 1 (late October) and Milestone 2 (mid-December) are the first two phases below; today is 7 December. The compute is small enough (≈ 2 days of machine time in total) that the pipeline through the frozen model is achievable in about two weeks of work.

9. **Wider grid sweep (decided 7 Dec; deviation from the proposal, to be confirmed with Dr. Hannum).** The proposal compares 8×8, 12×12 and 16×16. Agent tables are cheap to build, so the sweep is widened to **6, 8, 10, 12, 16, 20, 24** per side (36 to 576 agents). Three things keep it honest:
   - **Selection stays on validation only,** with the proposal's rule (Brier score, one-standard-error, prefer coarser). More candidates means more chances to pick a lucky one, which is what the one-standard-error rule guards against.
   - **Brier scores are not directly comparable across grids,** because each grid has its own labels, its own `τ` and its own worsening prevalence. Report a Brier *skill* score (improvement over always predicting that grid's training prevalence) alongside the raw score, and use the skill score to break the comparison if the two disagree.
   - **Registration accuracy caps how fine the grid can go.** The QC limit is 20 px at 1024-px width; a 24×24 cell is only about 40 px wide, a 16×16 cell about 60 px. Report median registration error as a fraction of cell width for every grid; a grid where it exceeds roughly a quarter of a cell is producing label noise, not localisation.

   The sweep also helps Goal 3: small problems may be trivial for both solvers, so run a reduced solver benchmark on every grid (0.1 s and 1 s budgets, 5 seeds, about 20 minutes per grid) as a pre-specified **scaling analysis**. The primary solver comparison stays on the one grid chosen by validation.

## 4. Repository layout

```
dr-ising/
  pyproject.toml            pinned environment
  configs/
    protocol.yaml           every protocol value in §1, one place
    frozen.yaml             written once at freeze: grid, λ, σ_k, τ, solver settings, git hash
  data/                     git-ignored
    raw/                    Hugging Face snapshot
    interim/                masks, transforms, registered masks, QC images
    processed/              agent tables (parquet) per grid
  src/drising/
    cohort.py               manifest + clinical sheet → eye table, exclusions, split
    registration.py         FOV mask, CLAHE, SIFT, RANSAC, ECC, QC metrics
    segmentation.py         wrappers around the two toolkits, caching
    agents.py               grid, valid cells, features, Δf, neighbour graph
    labels.py               σ_k, τ, s_i, z_i (training-only statistics)
    features.py             φ_i: regional, neighbour, position, clinical; imputation, scaling
    ising.py                energy, QUBO ⇄ spin mapping, pseudolikelihood fit, Gibbs sampler
    baselines.py            XGBoost
    solvers/
      exact.py              min-cut / integer programme reference
      glauber_sa.py         Numba single-site Glauber annealing with time budget
      sb.py                 wrapper around simulated-bifurcation with time budget
      harness.py            matched-budget runner, seeds, timing, trace logging
    metrics.py              Dice, Hamming, burden error, Brier, calibration
    stats.py                patient-level bootstrap, Wilcoxon, subgroup
    plots.py
  scripts/                  01_download … 10_report, one per stage, each resumable
  tests/
  results/                  tables, figures, run logs (git-tracked, no images of patients)
```

Every stage reads a config, writes its outputs with a content hash, and skips work already done, so any stage can be rerun alone.

## 5. Phases

### Phase 0 — Environment and scaffolding (½ day)
- Create the virtual environment; install CUDA build of PyTorch, both toolkits from GitHub at pinned commits, `simulated-bifurcation==2.0.0`, xgboost, numba, OpenCV, scikit-learn, pymaxflow, OR-Tools.
- **Gate:** a smoke test imports everything together under NumPy 2 and segments one image with each toolkit on the GPU. If the vessel toolkit will not build or clashes, switch to loading its checkpoint directly.
- Git repository, `protocol.yaml`, fixed global seed list (20 solver seeds, split seed, bootstrap seed).

### Phase 1 — Cohort audit and frozen split (½ day) → *proposal Milestone 1*
- Download the dataset (2.44 GB). Parse both spreadsheet sheets; join to the manifest by patient folder.
- Establish whether DR grade is per patient or per eye; define the progression label (follow-up grade > baseline grade) and "clinically stable" accordingly. Exclude grade 6/7 at either visit.
- Patient-level stratified 80/10/10 split, saved as a file and hashed. Test-patient IDs are never loaded by any script except the final evaluation.
- **Output:** cohort audit table (counts at each exclusion, grade distribution, missingness per clinical variable, eyes per patient, split balance).

### Phase 2 — Segmentation and registration with QC (2–3 days, ~4 h compute)
- Field-of-view mask per image (threshold + largest component + erosion).
- Segment all ~2,300 images at native-aspect high resolution on the GPU; cache per-class masks losslessly. Estimated 1–2 h.
- Register each pair: both images scaled to 1024-px width for feature matching, transform rescaled to full resolution, ECC refinement, masks warped with nearest-neighbour. Parallel on CPU, ~1 h.
- Record per pair: inlier count, median reprojection error, ECC correlation, common-area fraction, pass/fail.
- QC review set: stratified 10 % sample plus all lesion-burden outliers, rendered as checkerboard and vessel-overlay contact sheets, reviewed against the fixed checklist with progression labels hidden.
- **Output:** QC report; list of retained pairs; rerun flag for the stricter-threshold sensitivity analysis.

### Phase 3 — Agent dataset and labels (1–2 days) → *first half of Milestone 2*
- For each grid: valid-cell mask on the common field, per-cell vessel density, four lesion area fractions at both visits, MA count as an extra feature, `Δf_ik`.
- Compute `σ_k` and `τ` from stable **training** eyes only; apply to all splits.
- Build `φ_i`: own features, weighted mean of neighbours' baseline features, normalised position, DR grade, age, sex, HbA1c, fasting glucose, hypertension; training-median/mode imputation with missingness indicators; training-only standardisation.
- Checks from §3: label prevalence per grid and per eye, the label-validity AUC, and the stable-eye `Δf` centring check.
- **Output:** one parquet agent table per grid; label report.

### Phase 4 — Models, grid selection, freeze (2–3 days) → *Milestone 2 complete*
- Unit tests first: energy function; QUBO ⇄ spin mapping `z = (r + 1)/2` equal on random configurations; pseudolikelihood gradient against finite differences; recovery of known `β, J` from data sampled from a synthetic Ising model.
- Fit independent and spatial models per grid over an L2 grid; XGBoost on the same `φ_i` with patient-grouped validation.
- Validation probabilities by Gibbs sampling exactly as specified (4 chains, 1,000 burn-in sweeps, 10,000 retained configurations in total); Brier score averaged within eye, then across patients; one-standard-error rule for the grid.
- Report `J` with a patient-level bootstrap interval, calibration curves, and the empty-map diagnostic from §3.3.
- **Freeze:** write `frozen.yaml` (grid, λ, β, J, σ_k, τ, subgroup threshold, git hash). Nothing after this point may change it.

### Phase 5 — Solvers and tuning (3–4 days) → *start of Milestone 3*
- Exact reference solver; brute-force cross-check for N ≤ 16.
- Glauber SA: Numba kernel with incremental energy updates, geometric β schedule, restarts until the time budget expires, best-so-far tracking with timestamps.
- SB wrapper: verify the 2.0.0 API, feed the spin-form problem, restarts within the budget, best-so-far with timestamps; cross-check its returned energy against our own energy function.
- Correctness gate: on small random and real training instances both solvers reach the exact optimum given generous time.
- Tune schedule parameters, SB settings and restart allocation on training/validation instances only; add them to `frozen.yaml`.

### Phase 6 — Matched benchmark on the test set (overnight run)
- Per test eye: build the QUBO from baseline data only, warm up both solvers, then for each budget × 20 seeds run MC and SB in randomised order; keep the lowest-energy configuration (chosen without the follow-up), its energy, time-to-best, and the trace.
- Cost: ~115 test eyes × 20 repetitions × 2 solvers × 6.6 s of budgets ≈ **8–9 hours**, sequential and single-threaded. Checkpointed per eye so it can resume.
- Goal 2 on the test set in the same run: J = 0 map, spatial map at the exact optimum, XGBoost map.

### Phase 7 — Statistics, figures, sensitivity (3–4 days) → *Milestones 3–4*
- Average repetitions within eye, eyes within patient; patient-level bootstrap 95 % CI, median paired difference, Wilcoxon signed-rank for `Dice_SB − Dice_MC` and for spatial − independent.
- Secondary metrics, compute-budget curves, optimality gap and time-to-optimum, high-progression subgroup.
- Sensitivity reruns (all on frozen settings): stricter registration QC, alternative τ percentiles, dropping a lesion class if its segmentation fails systematically.
- Figures regenerated from archived outputs: example observed vs. predicted maps, calibration, energy-vs-time curves, Dice difference distribution.

### Phase 8 — Reproducibility package
- One command regenerates every table and figure from raw data; environment lock file; deviations log recording any change from the proposal with its reason.

## 6. Compute and time budget

| Stage | Machine time | Working time |
|---|---|---|
| Download + environment | ~30 min | ½ day |
| Segmentation (GPU) | 1–2 h | — |
| Registration (CPU, parallel) | ~1 h | — |
| QC review | — | 1 day (yours: needs a human looking at images) |
| Agent tables, three grids | ~15 min | 1–2 days |
| Model fitting + Gibbs validation | ~1 h | 2–3 days |
| Solver tuning | 2–3 h | 3–4 days |
| Test benchmark | 8–9 h (overnight) | — |
| Sensitivity reruns | ~1 day | 3–4 days |

Total disk: about 2.5 GB raw plus 10–20 GB of cached masks.

## 7. Decisions needed from you (and Dr. Hannum)

1. **Empty-map handling** (§3.3) — decided after the validation diagnostic, before the test set is opened.
2. **Exact-optimum reference** (§3.2) — recommended as an addition; it strengthens the solver comparison without changing it.
3. **Canonical eye orientation** (§3.7) — in or out, before fitting.
4. **Solver device** — CPU primary as recommended, or GPU.
5. **Grid sweep** (§3.9) — **decided: seven sizes, 6×6 to 24×24.** Still to do: record it in the deviations log and confirm with Dr. Hannum before any validation result is seen.
6. **The QC image review** can only be done by a person; the pipeline will prepare the contact sheets and checklist.

## 8. Rules that protect the result

- Test patients are never read before `frozen.yaml` exists; the evaluation script refuses to run without it.
- Every statistic used for scaling, imputation, `σ_k`, `τ` or the subgroup cut-off comes from training data.
- Solvers never see the follow-up; the lowest-energy configuration is selected on energy alone.
- Null and negative results are reported as findings.
- Outputs are research-only; no raw images leave the machine.
