# Findings so far (14 December 2026)

Part 3 of the project (simulated bifurcation against Monte Carlo as solvers) is in progress and is not reported here. Sections on the solver work have been taken out, so section numbers have gaps.

Status: the pipeline runs end to end from raw images to fitted models scored on the
**validation** set. The test set (53 patients, 90 eye pairs) has not been read by any
model. Nothing below is a final result; it is what the training and
validation data say about whether the design in the proposal can work as written.

Detailed tables: `cohort_audit.md`, `registration_audit.md`, `label_report.md`,
`model_selection.md` in this folder.

## 1. What was built and run

| Step | Outcome |
|---|---|
| Cohort | 624 patients on the baseline sheet → 562 eligible (grades recorded, no grade 6/7) |
| Split | Patient-level 80/10/10, stratified by progression, frozen (hash in `split.sha256`) |
| Pairing and registration | 1,234 baseline images in 620 folders; 1,004 registered; 869 pass QC |
| Analytic cohort | **858 eye pairs in 508 patients** (train 685 / validation 83 / test 90 pairs) |
| Segmentation | Vessels and four lesion classes for all 1,738 retained images |
| Agents and labels | Regional tables and worsening labels for 7 grid sizes (6 to 24 per side) |
| Models | Spatial (J learned) and independent (J = 0) models fitted on every grid, scored on validation |

## 2. Findings that affect the design

### 2.1 The dataset's "corrected" pair list is not reliable
288 of the 1,115 listed pairs (26%) fail registration QC as given. Some are different
eyes of the same patient. Re-pairing inside each patient recovered 42 pairs the list
had matched differently. Of the 408 pairs the dataset authors never registered, only
51% pass.

### 2.2 The worsening threshold τ collapses to zero
The proposal sets τ at the 95th percentile of the worsening score in stable eyes.
Lesions are rare: 96–99% of regions in stable eyes have a score of exactly 0 on every
grid from 8×8 up. So τ = 0 and the label becomes "any measured increase in any lesion
class", however small. Only the 6×6 grid gets a non-zero τ.

### 2.3 The label is only weakly related to clinical progression
An eye's share of worsened regions separates patients whose DR grade increased from
those whose grade did not with AUC ≈ 0.63 on training data and ≈ 0.53 on validation
(48 patients, so that second number is very uncertain). Worsened regions make up 3.3%
of cells in progressed patients against 2.1% in stable ones (12×12).

### 2.4 The two visits are not segmented alike
In clinically stable eyes the detected haemorrhage and exudate area is about 2.5 times
larger at follow-up than at baseline, while microaneurysm area falls. The visits were
photographed on visibly different cameras. Part of what the label calls "worsening" is
therefore likely a camera effect, not disease.

### 2.5 About 45% of eyes have no worsened region at all
Under the protocol's Dice convention an empty prediction scores 1 on those eyes.
Predicting "nothing worsens" for everyone scores a validation Dice of 0.26–0.35.

### 2.6 Baseline features carry little regional signal
The independent model improves on "predict the training prevalence everywhere" by
1–6% in Brier score (best at 6×6, shrinking as the grid gets finer). Its most probable
map is empty for 95–99% of validation eyes.

### 2.7 The spatial model, as written, breaks down
Neighbouring regions really do worsen together: a region with no worsened neighbour
worsens 0.3% of the time (16×16), one with three or four worsened neighbours 59–75% of
the time. The fitted coupling is correspondingly large (J = 1.1 to 2.1).

But that coupling is learned from each region *given its observed neighbours*. Used as
a joint model for the whole eye, it tips over:

* **10×10 and finer:** the lowest-energy map is large blocks of "worsened" covering
  most of the eye. Sampled probabilities average 0.2–0.96 against an observed rate of
  1–4%. Validation Brier is far worse than predicting nothing (skill −2.6 to −84).
* **6×6 and 8×8:** the lowest-energy map is empty for every validation eye.

This is a known property of this model form (the uncentred autologistic model with
strong positive coupling). It was verified directly from the energies, not only from
the sampler. On no grid does the spatial model beat the independent one on validation.

## 3. What this means

Goal 1 (an aligned regional dataset) is done, with caveats 2.1–2.4.
Goal 2 cannot be answered meaningfully without changing something in the
design. These are choices for the investigator and supervisor, and all can still be
made cleanly because the test set is untouched.

## 4. Options to decide (none applied yet)

| Issue | Option | Trade-off |
|---|---|---|
| Model tips over (2.7) | Centred autologistic form: couple to (z_j − μ_j) instead of z_j | Standard fix; keeps the QUBO form; changes the model equation in the proposal |
| | Cap or penalise J so the joint model stays below its transition | Simple; throws away part of the real clustering |
| | Fit J by matching sampled prevalence (contrastive divergence) rather than pseudolikelihood | Closer to the joint model; slower; departs from the stated estimator |
| Dice dominated by empty eyes (2.5) | Report Dice on eyes with at least one worsened region, plus a separate "any worsening" accuracy | Clearer; a change to the primary endpoint |
| τ = 0 (2.2) | Threshold at a percentile of non-zero scores, or require a minimum area | Removes single-pixel labels; lowers prevalence further |
| Camera shift (2.4) | Normalise each lesion class by its visit-level distribution in stable eyes, or restrict to strict-QC pairs and same-camera subsets | Reduces false worsening; needs care not to remove true change |

## 5. Limits of what has been checked

* Registration error is measured on matched landmarks, which are within 5 px by
  construction; true error away from landmarks is not measured. The transform is
  affine and cannot follow retinal curvature.
* Segmentation masks were inspected by eye on a handful of images only. There is no
  ground truth for this dataset. A human should review a sample of the QC panels.
* "Stable" and "progressed" are defined per patient, because image files carry no
  left/right eye marker.
* Bright rim artefacts (eyelid or light leak) stay inside the usable field mask.
* Validation has 48 patients (10 progressed); every validation number is noisy.

## 6. Prototype fixes (14 December, exploratory)

Run on training and validation data only; the test set is still unread. Nothing in
`configs/protocol.yaml` was changed. Several choices were made while looking at
validation numbers, so these guide the design decision and are not results.
Full tables: `prototype_fixes.md`.

### 6.1 Label thresholds
Taking τ from the non-zero scores (so the smallest half of measured increases no
longer count) roughly halves prevalence and raises the share of eyes with no worsened
region from about 46% to about 65%. The contrast between progressed and stable
patients improves only slightly (ratio of worsened cells 1.5–1.6 → 1.6–1.9) and the
eye-level AUC stays near 0.63. By lesion class, microaneurysms, haemorrhages and
cotton-wool spots are each about twice as likely to increase in progressed patients;
**exudates are not (ratio 1.02)** and they are the most frequent source of "worsening".
Exudate change looks like noise, most likely the camera effect in 2.4.

### 6.2 Model
* **Holding the coupling low works mechanically.** With J fixed anywhere from 0.1 to
  1.0 (and the other coefficients refitted) the model no longer tips over: predicted
  prevalence stays within about one and a half percentage points of observed.
* **It does not improve prediction.** Under the protocol label the best coupling on
  every grid is the smallest one tried, and its validation Brier is indistinguishable
  from the independent model (differences around 0.00001 against a standard error
  around 0.005). Under the stricter label a larger coupling is nominally best at 8×8
  (J = 1), again by far less than the standard error (0.02699 against 0.02705).
* **The centred form does not help.** It fits almost the same J as the proposal's
  model and tips over the same way, because the centring term is tiny when worsening
  is rare.

Why coupling adds nothing here: the clustering in the data is "a new lesion spans
neighbouring regions at follow-up". That helps only if some follow-up regions are
already known. Predicting from baseline alone, no neighbour's outcome is known, and
the neighbour averages of baseline features already give the independent model the
same spatial information.

### 6.3 Read-out and endpoints
Adding a constant to every field (tuned on training eyes for Dice) gives non-empty
maps for 1–23% of eyes, but validation Dice stays at the always-empty level
(for example 0.369 against 0.354 at 6×6) and Dice on eyes that actually worsened is
0.00–0.09 for both models. Spatial minus independent is zero within noise in five of
six comparisons; the sixth (8×8, stricter label) is +0.014 (95% CI +0.001 to +0.038,
p = 0.07), too small and too isolated to rely on. Eye-level "does this eye worsen
anywhere" AUC is 0.63–0.68 for every model that does not tip over.
**Baseline images and covariates do not tell us where an eye will worsen**, at least
with these labels.

### 6.5 Where this leaves the three goals
1. **Dataset:** done, with the caveats in section 2.
2. **Does spatial coupling improve prediction?** On validation, no, under every
   variant tried. The proposal's analysis can still be run once on the test set as
   planned and reported as a negative result.
3. **Monte Carlo versus simulated bifurcation:** in progress, not reported here.

### 6.6 Recommended direction (for Dr. Hannum's decision)
* Keep the pre-specified analysis and report it honestly as negative, with J held on a
  validation-chosen value so the model is at least well-behaved.
* If a clinical angle is wanted, drop exudates from the label or use same-camera
  pairs, and consider the "fill in the rest of the map from a partly observed
  follow-up" task, which is where coupling can actually help.
* Not yet tried: fitting J by matching sampled statistics (contrastive divergence)
  and the XGBoost baseline on the regional task.

## 8. Design freeze and final test (16–17 December)

The investigator decided on 16 December to go ahead without further changes to the labels ("option B"):
the coupling is held at a validation-chosen value, everything else stays as in the proposal
(DEVIATIONS 12 to 14). `scripts/14_freeze_design.py` fixed every remaining choice from training and
validation eyes at 23:45 (`frozen_design.json`); `scripts/15_final_test.py` was first dry-run on the
validation eyes, where it reproduced the numbers of section 2, and then run once on the test set.

### 8.1 What was frozen
* Coupling: J = 0.1 on every grid (the lowest validation Brier of the six values tried; the smallest value tried).
* XGBoost: depth 2 to 4, learning rate 0.03 on every grid. On validation it is slightly better than both
  Ising models on Brier (6×6: 0.0625 against 0.0636) and on eye-level AUC (0.72 against 0.66).
* Primary grid 6×6 (protocol rule).

### 8.2 Test set: 53 patients, 90 eye pairs, 6×6
44 of 90 eyes have at least one worsened region; 6.4% of regions worsened.

| Model | Dice, most probable map | Maps empty | Dice, eyes that worsened | Brier ± SE | Skill | Any-worsening AUC |
|---|---|---|---|---|---|---|
| Independent (J = 0) | 0.516 | 98% | 0.017 | 0.05489 ± 0.01068 | +0.0524 | 0.670 |
| Spatial (J = 0.1) | 0.516 | 98% | 0.017 | 0.05488 ± 0.01068 | +0.0526 | 0.666 |
| XGBoost | 0.514 | 99% | 0.007 | 0.05451 ± 0.01054 | +0.0590 | 0.672 |
| Always-empty map | 0.509 | 100% | 0.000 | | | |

* **Primary: spatial minus independent Dice = 0.000** (95% CI 0.000 to 0.000; 0 of 53 patients differ).
  The two models return the same most probable map for every test eye.
* Brier difference −0.00001 (95% CI −0.00007 to +0.00005).
* With the validation-tuned threshold: independent 0.533, spatial 0.524, XGBoost 0.494; spatial minus
  independent −0.009 (95% CI −0.034 to +0.008). Dice on eyes that worsened is about 0.15 for the Ising models.
* Other grid sizes (secondary): the Dice difference is 0.000 on all seven. Brier skill falls from about
  +0.05 at 6×6 to +0.009 at 24×24 for the Ising models, as on validation.
* XGBoost's validation advantage on eye-level AUC (0.72) did not hold on the test set (0.67 at 6×6, 0.60 to
  0.62 on finer grids, below the Ising models there). Its Brier skill is the highest on all seven grids,
  but the difference is well within one standard error at 6×6.

Dice is higher than on validation (0.52 against 0.36) only because more test eyes have no worsening at all
(51% against 35%), and the protocol scores an empty prediction on such an eye as 1.

### 8.3 Reading
Coupling adds nothing to prediction from baseline, as section 6.2 anticipated. All three models are
within 0.007 Dice of predicting no worsening anywhere. What the baseline features do carry is a weak
eye-level signal (AUC about 0.67) and a 5 to 6% gain in probability accuracy over the average rate.
The plain summary is in `RESULTS_SUMMARY.md`; the full tables are in `final_test.md`.

## 9. A correction to section 2.7

Section 2.7 says a region with three or four worsened neighbours worsens 59–75% of the time. That count was made
by hand on 14 December and the code was not kept. The count that can be reproduced
(`scripts/17_report_figures.py`, 16×16, training eyes, the 8 neighbours counted equally) gives 0.3% with no worsened
neighbour, 9% with one, 13% with two, 50% with three and 65% with four or more. The conclusion is unchanged; the
reproducible numbers are the ones used in the report and the slides.
