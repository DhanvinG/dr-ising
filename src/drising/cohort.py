"""Cohort construction: clinical spreadsheet + corrected manifest -> eye table, exclusions, split.

Facts about the spreadsheet established on 2026-12-14:
  * DR grade is recorded PER EYE (OS and OD columns) at both visits, plus a
    worse-eye grade and, on the follow-up sheet, a patient-level
    "Progression (1=No; 2=Yes)" flag.
  * The image files carry no left/right marker, so an image cannot be tied to
    its own eye's grade without detecting laterality from the photograph.
    Until that exists, everything here is defined at PATIENT level.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_COLS = {
    "ID": "patient_num",
    "sex": "sex",
    "age": "age",
    "high-blood-pressure": "hypertension",
    "GLU": "fasting_glucose",
    "HbA1c": "hba1c",
}


def _find(df: pd.DataFrame, prefix: str) -> str:
    hits = [c for c in df.columns if str(c).strip().lower().startswith(prefix.lower())]
    if not hits:
        raise KeyError(f"no column starting with {prefix!r}")
    return hits[0]  # first occurrence (the baseline sheet repeats 'ID')


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")  # '#NULL!' and blanks -> NaN


def load_clinical(xlsx: Path) -> pd.DataFrame:
    """One row per patient with baseline covariates and both visits' grades."""
    sheets = pd.read_excel(xlsx, sheet_name=None, dtype=object)
    names = list(sheets)
    base, foll = sheets[names[0]], sheets[names[1]]

    out = pd.DataFrame({new: _num(base[_find(base, old)]) for old, new in BASE_COLS.items()})
    out["grade_os_base"] = _num(base[_find(base, "OS Grade")])
    out["grade_od_base"] = _num(base[_find(base, "OD Grade")])
    out["grade_worse_base"] = _num(base[_find(base, "At-risk Eye Grade")])
    out = out.dropna(subset=["patient_num"]).copy()
    out["patient_num"] = out["patient_num"].astype(int)
    n_dup_base = int(out["patient_num"].duplicated().sum())
    out = out.drop_duplicates("patient_num", keep="first")

    f = pd.DataFrame(
        {
            "patient_num": _num(foll[_find(foll, "ID")]),
            "grade_os_follow": _num(foll[_find(foll, "OS Grade")]),
            "grade_od_follow": _num(foll[_find(foll, "OD Grade")]),
            "grade_worse_follow": _num(foll[_find(foll, "At-risk Eye Grade")]),
            "progression_flag": _num(foll[_find(foll, "Progression")]),
        }
    ).dropna(subset=["patient_num"])
    f["patient_num"] = f["patient_num"].astype(int)
    n_dup_follow = int(f["patient_num"].duplicated().sum())
    f = f.drop_duplicates("patient_num", keep="first")

    df = out.merge(f, on="patient_num", how="left", indicator="in_followup_sheet")
    df["in_followup_sheet"] = df["in_followup_sheet"] == "both"
    df["sex"] = df["sex"].map({1: "male", 2: "female"})
    df.attrs["n_dup_base"], df.attrs["n_dup_follow"] = n_dup_base, n_dup_follow
    return df


def load_manifest(csv: Path) -> pd.DataFrame:
    m = pd.read_csv(csv, dtype={"patient_id": str, "key": str})
    m["patient_num"] = m["patient_id"].astype(int)
    return m


def patient_table(clin: pd.DataFrame, excluded_grades=(6, 7)) -> pd.DataFrame:
    """Add exclusion flags and patient-level outcome definitions."""
    df = clin.copy()
    grade_cols = ["grade_os_base", "grade_od_base", "grade_os_follow", "grade_od_follow"]
    g = df[grade_cols]
    df["any_excluded_grade"] = g.isin(list(excluded_grades)).any(axis=1)
    df["any_missing_grade"] = g.isna().any(axis=1)
    inc_os = df["grade_os_follow"] > df["grade_os_base"]
    inc_od = df["grade_od_follow"] > df["grade_od_base"]
    # progressed: either eye's grade increased. stable: neither did (and all four grades usable).
    df["progressed"] = (inc_os | inc_od).astype("boolean")
    usable = ~df["any_excluded_grade"] & ~df["any_missing_grade"]
    df.loc[~usable, "progressed"] = pd.NA
    df["stable"] = (df["progressed"] == False) & usable  # noqa: E712
    df["eligible"] = usable
    return df


def stratified_patient_split(patients: pd.DataFrame, fractions: dict, seed: int) -> pd.Series:
    """Patient-level split stratified by `progressed`. Returns a Series patient_num -> split."""
    rng = np.random.default_rng(seed)
    out = {}
    for _, grp in patients.groupby("progressed"):
        ids = np.sort(grp["patient_num"].to_numpy())  # sort first: order-independent of input row order
        ids = rng.permutation(ids)
        n = len(ids)
        n_test = int(round(fractions["test"] * n))
        n_val = int(round(fractions["val"] * n))
        for k, pid in enumerate(ids):
            out[int(pid)] = "test" if k < n_test else ("val" if k < n_test + n_val else "train")
    return pd.Series(out, name="split").rename_axis("patient_num")
