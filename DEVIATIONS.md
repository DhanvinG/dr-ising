# Deviations from the proposal

Every change from the written proposal, with its reason and its effect on comparability.
None was made after looking at test outcomes. Items marked **to confirm** need Dr. Hannum's agreement.

| # | Date | Proposal said | What is done instead | Why | Effect |
|---|---|---|---|---|---|
| 1 | 2026-12-07 | Compare 8×8, 12×12, 16×16 grids | Compare 6, 8, 10, 12, 16, 20, 24 per side; same selection rule (validation Brier, one-standard-error, prefer coarser); Brier skill score reported alongside | Cheap to add; shows where localisation stops paying | More candidates → more selection noise, handled by the one-SE rule. **To confirm** |
| 2 | 2026-12-07 | Compare MC and SB only | Also compute the exact minimum-energy map (min-cut when J ≥ 0) as a reference | Lets Goal 2 be evaluated on the exact most probable map | Adds a reference |
| 3 | 2026-12-07 | Independent vs spatial Ising | XGBoost on the same features added as a non-agent baseline | Requested in the project notes ("establish a strong non-agent baseline") | Adds a comparator only |
| 4 | 2026-12-14 | Use the dataset's `corrected_manifest.csv` pairs | Re-pair within each patient: every baseline image is matched against every follow-up image and the one-to-one assignment with most RANSAC inliers is kept | Trial run found manifest pairs that are different eyes (optic disc on opposite sides); 408 of 1,115 manifest pairs were never registered by the dataset authors (`method = none`) | Pairs differ from the manifest for some patients; agreement with the manifest is reported. **To confirm** |
| 5 | 2026-12-14 | Keep pairs with ≥ 80 % common area and median inlier reprojection error < 20 px | Same two criteria **plus** ≥ 12 inliers, scale within 0.75–1.30, rotation ≤ 25°; ECC is accepted only if it does not move the SIFT landmarks by more than 1 px | RANSAC inliers lie within 5 px by construction, so the 20 px rule cannot reject a wrong transform; ECC was seen to diverge (126° rotation) while "improving" correlation | Stricter exclusion; fewer, cleaner pairs. **To confirm** |
| 6 | 2026-12-14 | Strict-QC sensitivity analysis (threshold unspecified) | Strict threshold set to median error < 2 px | Needed a number; chosen before any outcome was examined | Sensitivity analysis only |
| 7 | 2026-12-14 | "An eye is clinically stable when its recorded DR grade does not increase" | Defined at **patient** level for now: stable = neither eye's grade increased | Grades are recorded per eye (OS/OD) but the image files carry no left/right marker, so an image cannot yet be tied to its own eye's grade | More conservative reference set for σ and τ. Revisit if laterality detection is added. **To confirm** |
| 8 | 2026-12-14 | Cohort "up to 1,148 pairs" | The manifest on Hugging Face holds 1,115 pairs from 572 patients | Dataset as published | Smaller starting cohort |
| 9 | 2026-12-14 | Vessels from the fundus-vessels-toolkit package | The package does not build at the pinned commit (its graph-matching Cython code fails to compile on Windows). Its released segmentation checkpoint (U-Net/ResNet-34, FIVES) is loaded directly with segmentation-models-pytorch and the toolkit's own inference steps are reproduced: same weights, same input scaling and channel order, same 0.5 threshold | Only the segmentation model is needed; the failing code is unrelated to it | Same model and weights; not the toolkit's own wrapper function |
| 10 | 2026-12-14 | Lesions from fundus-lesions-toolkit with defaults | The toolkit's auto-crop helper fails under OpenCV 5. That one step is reproduced in `segmentation.py` and the toolkit is called with its own auto-crop off; model, weights (all datasets), 1024-px resolution, normalisation and mapping back to the original image are the toolkit's | Avoids editing an installed package or downgrading OpenCV after registration was run | None expected: the reproduced step is the same arithmetic |
| 12 | 2026-12-16 | Coupling J estimated by maximum pseudolikelihood | J is **held** at the value of {0.1, 0.2, 0.3, 0.5, 0.75, 1.0} with the lowest validation Brier; the other coefficients are refitted by pseudolikelihood at the independent model's L2 strength | The freely fitted J (1.1 to 2.1) makes the joint model predict an empty or a nearly full map on every grid (FINDINGS 2.7). Decided by the investigator on 16 December, before the test set was read | The spatial model is well-behaved; the comparison with J = 0 is still one change only. Validation says the gain is expected to be nil |
| 13 | 2026-12-16 | One grid tested | Primary analysis at 6×6 (protocol selection rule). The other six grids are tested too, as a **secondary** table declared before the test set was read | Shows whether the validation pattern holds on new eyes | The 6×6 result is the reported primary result whatever the others show |
| 14 | 2026-12-16 | Endpoints: Dice of the most probable map (primary), Brier | Unchanged, plus secondary endpoints declared before the test set was read: Dice on eyes with observed worsening; Dice with a probability threshold tuned per model on validation eyes; eye-level "any worsening" AUC; Dice of the always-empty map as a reference | About 45% of eyes have no worsened region and most predicted maps are empty, so the primary Dice alone cannot separate the models (FINDINGS 2.5) | Secondary only |

## Design freeze (2026-12-16, 23:45)

The investigator confirmed the final design ("option B") on 16 December: entries 12 to 14 above, the labels and
every other protocol value unchanged. `scripts/14_freeze_design.py` computes every remaining choice from
training and validation eyes only and writes `results/frozen_design.json` with its hash;
`scripts/15_final_test.py` then reads the test set once. Not adopted: the stricter label threshold, dropping
exudates from the label, the centred model form (all remain exploratory, FINDINGS 6).

## Exploratory work that is not part of the protocol

2026-12-14: `scripts/09_prototype_fixes.py` tried alternative label
thresholds, held and centred couplings, and a shifted read-out, on training and
validation data only. None of these has been adopted. Adopting any of them is a deviation to be decided with
Dr. Hannum and logged above before the test set is used.

Part 3 of the project (simulated bifurcation against Monte Carlo as solvers) is in progress and is not reported here. Changes that concern it will be logged here when it is reported.
