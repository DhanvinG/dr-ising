"""Copy the frozen model weights into models/, one tidy file per model family and grid size.

Nothing is fitted here and no data are read: the weights come from results/frozen_design.json
(checked against its recorded hash) and results/frozen_models/xgb_g*.json, both written by
scripts/14_freeze_design.py before the test set was read.

Writes  models/ising_g{G}.json   independent and spatial Ising models (coefficients, J, feature scaling)
        models/xgb_g{G}.json     XGBoost model (native XGBoost JSON)
        models/index.json        one line per model
"""
import json
import shutil
from pathlib import Path

from drising.final import load_frozen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models"


def main():
    frozen = load_frozen()
    OUT.mkdir(exist_ok=True)
    index = []
    for g, d in frozen["grids"].items():
        names = d["spec"]["names"]
        ising = {
            "grid": int(g),
            "frozen_at": frozen["frozen_at"],
            "feature_names": names,
            "feature_scaling": {k: d["spec"][k] for k in ("impute", "mean", "std")},
            "l2": d["l2"],
            "independent": {"J": 0.0, "beta": dict(zip(names, d["beta_independent"]))},
            "spatial": {"J": d["J"], "beta": dict(zip(names, d["beta_spatial"]))},
            "neighbour_weights": {"side": 1.0, "diagonal": 2 ** -0.5},
            "train_prevalence": d["train_prevalence"],
        }
        (OUT / f"ising_g{g}.json").write_text(json.dumps(ising, indent=1), encoding="utf-8")
        shutil.copyfile(ROOT / "results" / "frozen_models" / d["xgb_file"], OUT / f"xgb_g{g}.json")
        index += [
            {"grid": int(g), "model": "independent", "file": f"ising_g{g}.json", "J": 0.0, "n_coefficients": len(names)},
            {"grid": int(g), "model": "spatial", "file": f"ising_g{g}.json", "J": d["J"], "n_coefficients": len(names)},
            {"grid": int(g), "model": "xgboost", "file": f"xgb_g{g}.json", **d["xgb_params"]},
        ]
    (OUT / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(f"wrote {len(index)} models to {OUT}")


if __name__ == "__main__":
    main()
