"""Shared logic: feature definitions, cleaning, model loading, scoring and explanations.

Cleaning and feature layout match Milestone_5_final.ipynb exactly, so the models trained by
train.py behave like the ones in the notebook.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "LengthOfStay.csv"
MODEL_DIR = ROOT / "models"
ART_DIR = ROOT / "artifacts"
LOS_MODEL_PATH = MODEL_DIR / "catboost_los.cbm"
STAY_MODEL_PATH = MODEL_DIR / "lightgbm_overstay.txt"
META_PATH = ART_DIR / "meta.json"
PRED_PATH = ART_DIR / "predictions.csv.gz"

SEED = 42
LONG_STAY_DAYS = 6
FACILITIES = ["A", "B", "C", "D", "E"]

FLAG_COLS = ["dialysisrenalendstage", "asthma", "irondef", "pneum", "substancedependence",
             "psychologicaldisordermajor", "depress", "psychother", "fibrosisandother",
             "malnutrition", "hemo"]
LAB_COLS = ["hematocrit", "neutrophils", "sodium", "glucose", "bloodureanitro",
            "creatinine", "bmi", "pulse", "respiration"]
FAC_COLS = [f"facid_{f}" for f in FACILITIES]

# Same order the notebook's X ends up in after get_dummies
FEATURES = (["rcount", "gender"] + FLAG_COLS + LAB_COLS + ["secondarydiagnosisnonicd9"] + FAC_COLS)

RAW_REQUIRED = (["rcount", "gender"] + FLAG_COLS + LAB_COLS + ["secondarydiagnosisnonicd9", "facid"])

LABELS = {
    "rcount": "Readmissions (past 180 days)",
    "gender": "Gender (male)",
    "dialysisrenalendstage": "Renal disease / dialysis",
    "asthma": "Asthma",
    "irondef": "Iron deficiency",
    "pneum": "Pneumonia",
    "substancedependence": "Substance dependence",
    "psychologicaldisordermajor": "Major psychological disorder",
    "depress": "Depression",
    "psychother": "Other psychological disorder",
    "fibrosisandother": "Fibrosis",
    "malnutrition": "Malnutrition",
    "hemo": "Blood disorder",
    "hematocrit": "Hematocrit (g/dL)",
    "neutrophils": "Neutrophils",
    "sodium": "Sodium (mmol/L)",
    "glucose": "Glucose (mg/dL)",
    "bloodureanitro": "Blood urea nitrogen",
    "creatinine": "Creatinine (mg/dL)",
    "bmi": "BMI",
    "pulse": "Pulse (bpm)",
    "respiration": "Respiration",
    "secondarydiagnosisnonicd9": "Secondary diagnoses",
    **{f"facid_{f}": f"Facility {f}" for f in FACILITIES},
}

# Groups a hospital can act on (from the notebook's "Where the hospital should focus")
AREAS = {
    "Readmission history": ["rcount"],
    "Facility": FAC_COLS,
    "Psychiatric conditions": ["psychologicaldisordermajor", "psychother", "depress", "substancedependence"],
    "Anemia and blood": ["hemo", "irondef", "hematocrit"],
    "Kidneys and nutrition": ["dialysisrenalendstage", "malnutrition", "bloodureanitro", "creatinine"],
    "Lungs": ["pneum", "asthma", "fibrosisandother", "respiration"],
    "Secondary diagnoses": ["secondarydiagnosisnonicd9"],
    "Other labs and vitals": ["neutrophils", "sodium", "glucose", "bmi", "pulse"],
    "Gender": ["gender"],
}

# Business defaults from the notebook (section 6)
COST_PER_DAY = 1000
DAYS_SAVED = 0.73
PLAN_COST = 250
ADMISSIONS_PER_YEAR = 100_000


# ----------------------------------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------------------------------
def load_raw(path: Path | str = DATA_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Notebook cleaning: parse dates, 5+ -> 5, drop negative glucose, add long_stay.
    Keeps gender as 'F'/'M' and facid as a letter (human-readable); features are built by to_features."""
    df = df.copy()
    for c in ("vdate", "discharged"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], format="mixed", errors="coerce")
    df["rcount"] = df["rcount"].astype(str).str.strip().replace("5+", "5").astype(float).clip(0, 5).astype(int)
    if "glucose" in df.columns:
        df = df[df["glucose"] >= 0]
    if "lengthofstay" in df.columns:
        df["long_stay"] = (df["lengthofstay"] >= LONG_STAY_DAYS).astype(int)
    df["gender"] = df["gender"].map(lambda g: "M" if str(g).strip().upper() in ("M", "1", "MALE") else "F")
    df["facid"] = df["facid"].astype(str).str.strip().str.upper()
    df["num_conditions"] = df[FLAG_COLS].sum(axis=1)
    return df.reset_index(drop=True)


def to_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn cleaned rows into the 28-column matrix the models expect (same order as training)."""
    X = pd.DataFrame(index=df.index)
    X["rcount"] = df["rcount"].astype(int)
    X["gender"] = (df["gender"].astype(str).str.upper().isin(["M", "1"])).astype(int)
    for c in FLAG_COLS:
        X[c] = df[c].astype(int)
    for c in LAB_COLS:
        X[c] = df[c].astype(float)
    X["secondarydiagnosisnonicd9"] = df["secondarydiagnosisnonicd9"].astype(int)
    for f in FACILITIES:
        X[f"facid_{f}"] = (df["facid"] == f).astype(int)
    return X[FEATURES]


def validate_upload(df: pd.DataFrame) -> list[str]:
    """Return a list of problems with an uploaded file (empty list = fine)."""
    problems = []
    missing = [c for c in RAW_REQUIRED if c not in df.columns]
    if missing:
        problems.append("Missing columns: " + ", ".join(missing))
        return problems
    bad_fac = sorted(set(df["facid"].astype(str).str.strip().str.upper()) - set(FACILITIES))
    if bad_fac:
        problems.append(f"Unknown facility codes {bad_fac[:5]}; the models know A–E only.")
    for c in FLAG_COLS:
        if not df[c].isin([0, 1]).all():
            problems.append(f"Column '{c}' should only contain 0 or 1.")
    for c in LAB_COLS:
        if not pd.api.types.is_numeric_dtype(df[c]):
            problems.append(f"Column '{c}' should be numeric.")
    return problems


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_models():
    from catboost import CatBoostRegressor
    import lightgbm as lgb

    los = CatBoostRegressor()
    los.load_model(str(LOS_MODEL_PATH))
    stay = lgb.Booster(model_file=str(STAY_MODEL_PATH))
    return los, stay


@lru_cache(maxsize=1)
def load_meta() -> dict:
    return json.loads(META_PATH.read_text())


def threshold() -> float:
    return float(load_meta()["threshold"])


def predict(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Predicted length of stay (days) and probability of a 6+ day stay."""
    los, stay = load_models()
    X = X[FEATURES]
    days = np.clip(los.predict(X), 1, None)
    prob = stay.predict(X)
    return days, prob


def explain_los(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """SHAP values in days from CatBoost's built-in TreeSHAP. Returns (contributions, base_value)."""
    from catboost import Pool

    los, _ = load_models()
    sv = los.get_feature_importance(Pool(X[FEATURES]), type="ShapValues")
    return sv[:, :-1], sv[:, -1]


def explain_stay(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """SHAP values in log-odds from LightGBM's built-in TreeSHAP. Returns (contributions, base_value)."""
    _, stay = load_models()
    sv = stay.predict(X[FEATURES], pred_contrib=True)
    return sv[:, :-1], sv[:, -1]


def describe_value(feature: str, value) -> str:
    """Readable 'feature = value' for explanations."""
    if feature.startswith("facid_"):
        return LABELS[feature] if value == 1 else f"Not {LABELS[feature].lower()}"
    if feature in FLAG_COLS:
        return LABELS[feature] if value == 1 else f"No {LABELS[feature].lower()}"
    if feature == "gender":
        return "Male" if value == 1 else "Female"
    if feature == "rcount":
        v = int(value)
        return f"{'5+' if v >= 5 else v} readmission{'s' if v != 1 else ''}"
    if feature == "secondarydiagnosisnonicd9":
        return f"{int(value)} secondary diagnoses"
    return f"{LABELS[feature]} {value:.1f}"


def top_reasons(contrib_row: np.ndarray, x_row: pd.Series, k: int = 3, positive_only: bool = True):
    """The k features pushing hardest toward a long stay, as (text, value) pairs.
    Facility dummies are merged into one 'Facility X' contribution."""
    s = pd.Series(contrib_row, index=FEATURES)
    fac = s[FAC_COLS].sum()
    s = s.drop(FAC_COLS)
    active_fac = next((c for c in FAC_COLS if x_row[c] == 1), None)
    names = {f: describe_value(f, x_row[f]) for f in s.index}
    if active_fac:
        s[active_fac] = fac
        names[active_fac] = LABELS[active_fac]
    s = s.sort_values(ascending=False)
    if positive_only:
        s = s[s > 0]
    return [(names[f], float(v)) for f, v in s.head(k).items()]


def reasons_bulk(contrib: np.ndarray, X: pd.DataFrame, k: int = 3) -> list[str]:
    """Vectorised top_reasons for many rows: '; '-joined text of the k strongest positive pushes."""
    base_feats = [f for f in FEATURES if f not in FAC_COLS]
    idx = [FEATURES.index(f) for f in base_feats]
    fac_idx = [FEATURES.index(f) for f in FAC_COLS]
    M = np.column_stack([contrib[:, idx], contrib[:, fac_idx].sum(axis=1)])
    names = base_feats + ["__facility__"]
    order = np.argsort(-M, axis=1)[:, :k]
    Xv = X[FEATURES].to_numpy()
    fac_letter = np.array(FACILITIES)[Xv[:, fac_idx].argmax(axis=1)]
    out = []
    for i in range(len(M)):
        parts = []
        for j in order[i]:
            if M[i, j] <= 0:
                break
            f = names[j]
            parts.append(f"Facility {fac_letter[i]}" if f == "__facility__" else describe_value(f, Xv[i, FEATURES.index(f)]))
        out.append("; ".join(parts))
    return out


def status_for(prob: float, thr: float | None = None) -> tuple[str, str, str]:
    """(label, css class, icon) for an overstay probability."""
    thr = threshold() if thr is None else thr
    if prob >= max(0.8, thr):
        return "High risk", "critical", "bi-exclamation-octagon-fill"
    if prob >= thr:
        return "Flagged", "serious", "bi-flag-fill"
    if prob >= thr / 2:
        return "Watch", "warning", "bi-eye-fill"
    return "Low risk", "good", "bi-check-circle-fill"
