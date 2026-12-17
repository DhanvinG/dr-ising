# Results summary

**Quantum-inspired agent-based modelling of diabetic retinopathy progression: a matched comparison of Monte Carlo and simulated bifurcation**

Status on 17 December 2026. Parts 1 and 2 are final. Part 3 of the project (simulated bifurcation against Monte Carlo as solvers) is in progress and is not reported here.

## In one paragraph

Paired baseline and two-year fundus photographs of 508 patients were aligned, segmented and cut into regional "agents" with a worsened / not-worsened label. A spatial Ising model (neighbouring regions influence each other) was compared with the same model without neighbour influence and with XGBoost. **On the held-out test eyes the spatial model predicted exactly the same maps as the independent model: neighbour coupling added nothing.** None of the three models predicts *where* an eye worsens much better than predicting no worsening at all.

## Part 1: the regional dataset

| Step | Result |
|---|---|
| Patients | 624 on the baseline sheet; 562 eligible (grades recorded, no grade 6 or 7) |
| Split | By patient, 80/10/10, stratified by progression, frozen before any modelling |
| Alignment | 1,004 image pairs registered; 869 pass quality control |
| Final cohort | **858 eye pairs from 508 patients**: 685 training, 83 validation, 90 test |
| Segmentation | Vessels and four lesion types (microaneurysms, haemorrhages, exudates, cotton-wool spots) on all 1,738 images |
| Agents | Each eye cut into a grid at seven sizes: 6, 8, 10, 12, 16, 20 and 24 regions per side |
| Label | Region score = sum over lesion types of the *increase* in area fraction, each divided by its typical fluctuation in stable eyes. Worsened = score above the 95th percentile in stable training eyes |

Things to know about the labels:

- **The threshold is 0 on every grid except 6×6.** Lesions are rare, so 96–99% of regions in stable eyes score exactly 0. "Worsened" then means "any measured increase".
- **The two visits were photographed on different cameras.** In clinically stable eyes, detected haemorrhage and exudate area is about 2.5 times larger at follow-up. Part of the "worsening" is a camera effect.
- **The label tracks clinical progression only weakly** (eye-level AUC about 0.63 in training). Exudate increases are no more common in progressed patients than in stable ones (ratio 1.02).
- **About half of all eyes have no worsened region.**
- The dataset's own list of image pairs was unreliable (26% failed quality control; some pairs were different eyes), so images were re-paired within each patient.

## Part 2: does neighbour coupling improve prediction?

### Models

| Model | What it is |
|---|---|
| Independent | Ising model with coupling J = 0: every region predicted from its own baseline features |
| Spatial | Same model with coupling between the 8 neighbours |
| XGBoost | Gradient-boosted trees on the same features |

All see only baseline information: the region's lesion areas, microaneurysm count and vessel density, the same averaged over its neighbours, its position, and the patient's age, HbA1c, fasting glucose and baseline grade.

### What happened on validation

Fourteen models were fitted as the proposal specifies (two per grid size). The spatial model failed:

- Neighbouring regions really do worsen together. At 16×16 a region with no worsened neighbour worsens 0.3% of the time; with three worsened neighbours, 50%; with four or more, 65% (training eyes).
- The fitted coupling was therefore large (J = 1.1 to 2.1), and a model with coupling that strong predicts all-or-nothing: an empty map on coarse grids, most of the eye on fine ones. Its validation error (Brier score) was up to 85 times that of simply guessing the average rate.
- The cause is a mismatch. The coupling is learned with each region's neighbours *known*; when predicting from baseline, no neighbour's outcome is known.

**Decision (16 December, before the test set was read):** hold the coupling at the value from {0.1, 0.2, 0.3, 0.5, 0.75, 1.0} that scores best on validation, and refit the other weights. Validation chose J = 0.1 at every grid size. The labels and everything else stayed as in the proposal.

### Final test (53 patients, 90 eye pairs, 6×6 grid, read once)

44 of the 90 test eyes have at least one worsened region; 6.4% of regions worsened.

| Model | Dice, most probable map | Predicted maps that are empty | Dice on eyes that worsened | Brier score | Brier skill | Any-worsening AUC |
|---|---|---|---|---|---|---|
| Independent (J = 0) | 0.516 | 98% | 0.017 | 0.05489 | +0.052 | 0.670 |
| Spatial (J = 0.1) | 0.516 | 98% | 0.017 | 0.05488 | +0.053 | 0.666 |
| XGBoost | 0.514 | 99% | 0.007 | 0.05451 | +0.059 | 0.672 |
| Always-empty map | 0.509 | 100% | 0.000 | | | |

- **Primary result. Spatial minus independent, Dice: 0.000** (95% CI 0.000 to 0.000; no patient's map differs between the two models).
- Brier, spatial minus independent: −0.00001 (95% CI −0.00007 to +0.00005).
- XGBoost is not distinguishable from either (Dice difference +0.002, 95% CI −0.006 to +0.011).
- With a probability threshold tuned on validation eyes, maps are less often empty and Dice on eyes that worsened rises to about 0.15, but spatial is still no better than independent (difference −0.009, 95% CI −0.034 to +0.008).
- The same holds at the other six grid sizes (secondary table in `final_test.md`): the spatial-minus-independent Dice difference is 0.000 at every size.

How to read the Dice column: by the protocol's convention an eye with no worsening scores 1 for an empty prediction and 0 for any other. Half the test eyes have no worsening, so predicting nothing everywhere already scores 0.509. All three models sit within 0.007 of that.

### Conclusion for part 2

Neighbour coupling does not improve two-year regional prediction from baseline photographs in this dataset. More broadly, baseline features carry little information about *where* worsening will appear: the models are 5–6% better than the average rate on probability accuracy, and can tell *whether* an eye will worsen somewhat (AUC about 0.67), but not where.

## Changes from the proposal

All are logged with reasons in `DEVIATIONS.md`.

| Change | Why |
|---|---|
| Seven grid sizes instead of three | Shows where finer localisation stops paying |
| Images re-paired within each patient; stricter alignment checks | The published pair list contained wrong pairs; the 20-pixel rule cannot reject a wrong alignment |
| "Stable" defined per patient, not per eye | Image files carry no left/right marker |
| Coupling held at a validation-chosen value instead of fitted freely | The freely fitted coupling makes the model predict all-or-nothing |
| Secondary endpoints and a secondary table of all grid sizes | Declared before the test set was read; the primary Dice alone cannot separate models when most maps are empty |
| Exact most probable map computed by min-cut | The predicted map is exact, with no solver error |

## Limits

- One dataset, 53 test patients. Small differences cannot be detected.
- No ground truth for the segmentations; masks were checked by eye on a handful of images.
- Different cameras at the two visits inflate measured worsening.
- Alignment is affine and its error away from matched landmarks is not measured.

## What could come next

- Remove the camera effect from the label (normalise each lesion type per visit, or drop exudates), then repeat part 2.
- Use coupling where it can help: filling in the rest of a map when part of the follow-up is already observed.
- Fit the coupling by matching sampled statistics (contrastive divergence) instead of holding it.

## Files

| File | Contents |
|---|---|
| `FINDINGS.md` | Full account of every step, including what went wrong |
| `final_test.md` | Complete test-set tables |
| `model_selection.md` | The 14 validation models |
| `../DEVIATIONS.md` | Every change from the proposal |
