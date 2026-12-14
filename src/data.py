"""Everything loaded once at start-up: cleaned admissions, stored predictions, SHAP samples, census."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core

if not (core.LOS_MODEL_PATH.exists() and core.STAY_MODEL_PATH.exists() and core.META_PATH.exists()):
    raise SystemExit("Models not found. Run `python train.py` first (takes about a minute).")

META = core.load_meta()
THR = float(META["threshold"])

DF = core.clean(core.load_raw())
_pred = pd.read_csv(core.PRED_PATH)
DF = DF.merge(_pred, on="eid", how="left", validate="one_to_one")
DF["flag"] = (DF["p_overstay"] >= THR).astype(int)
DF["month"] = DF["vdate"].dt.to_period("M").dt.to_timestamp()
DF["stay_group"] = np.where(DF["long_stay"] == 1, "6+ days", "Under 6 days")
X = core.to_features(DF)

TEST_LOS = DF[DF["split_los"] == "test"]
TEST_STAY = DF[DF["split_stay"] == "test"]
VAL_STAY = DF[DF["split_stay"] == "val"]

# Patients neither model trained on, in arrival order: the replay pool for the live feed
LIVE_POOL = (DF[(DF["split_los"] != "train") & (DF["split_stay"] != "train")]
             .sort_values(["vdate", "eid"]).index.to_numpy())

SHAP_LOS = pd.read_csv(core.ART_DIR / "shap_los.csv.gz")
SHAP_STAY = pd.read_csv(core.ART_DIR / "shap_stay.csv.gz")

# Training distributions used for drift checks on the live feed
TRAIN_ROWS = DF[DF["split_stay"] == "train"]
RCOUNT_DIST = TRAIN_ROWS["rcount"].value_counts(normalize=True).reindex(range(6), fill_value=0).to_numpy()
COND_DIST = TRAIN_ROWS["num_conditions"].clip(upper=4).value_counts(normalize=True).reindex(range(5), fill_value=0).to_numpy()
FAC_DIST = TRAIN_ROWS["facid"].value_counts(normalize=True).reindex(core.FACILITIES, fill_value=0).to_numpy()

# Typical patient (medians / modes) for the risk calculator
TYPICAL = {
    "facid": "E", "gender": "F", "rcount": 0, "secondarydiagnosisnonicd9": 1,
    **{c: 0 for c in core.FLAG_COLS},
    **{c: round(float(DF[c].median()), 2) for c in core.LAB_COLS},
}
LAB_RANGE = {c: (float(DF[c].quantile(0.005)), float(DF[c].quantile(0.995))) for c in core.LAB_COLS}

FIRST_DAY = DF["vdate"].min()
LAST_DAY = DF["vdate"].max()


def _daily_census() -> pd.DataFrame:
    """Occupied beds per facility per day from admission and discharge dates."""
    start = DF["vdate"].min()
    end = DF["discharged"].max()
    n = (end - start).days + 2
    out = {}
    a = (DF["vdate"] - start).dt.days.to_numpy()
    d = (DF["discharged"] - start).dt.days.to_numpy()
    for f in core.FACILITIES:
        m = (DF["facid"] == f).to_numpy()
        diff = np.zeros(n)
        np.add.at(diff, a[m], 1)
        np.add.at(diff, d[m], -1)
        out[f] = np.cumsum(diff)[:-1]
    c = pd.DataFrame(out, index=pd.date_range(start, periods=n - 1, freq="D"))
    # drop the first 17 days (warm-up: patients admitted before 2012 are not in the data) and the tail
    return c.loc[start + pd.Timedelta(days=17): pd.Timestamp("2012-12-31")]


CENSUS = _daily_census()


def filter_df(df: pd.DataFrame, facilities=None, months=None, gender=None, rcount=None,
              conditions=None, group=None) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    if facilities:
        m &= df["facid"].isin(facilities)
    if months and len(months) == 2:
        lo, hi = months
        mo = df["vdate"].dt.month.where(df["vdate"].dt.year == 2012, 12)
        m &= mo.between(lo, hi)
    if gender in ("F", "M"):
        m &= df["gender"] == gender
    if rcount and len(rcount) == 2:
        m &= df["rcount"].between(rcount[0], rcount[1])
    if conditions:
        for c in conditions:
            m &= df[c] == 1
    if group == "long":
        m &= df["long_stay"] == 1
    elif group == "short":
        m &= df["long_stay"] == 0
    return df[m]
