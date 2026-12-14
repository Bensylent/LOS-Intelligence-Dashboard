"""Rebuild the two final models from Milestone_5_final.ipynb and the artifacts the dashboard reads.

    python train.py

Same cleaning, same seeded 70/15/15 splits, same hyper-parameters, same cut-off rule as the notebook.
Takes 1-3 minutes, mostly CatBoost. Writes:
    models/catboost_los.cbm            length-of-stay regressor (CatBoost native format)
    models/lightgbm_overstay.txt       6+ day overstay classifier (LightGBM native format)
    artifacts/predictions.csv.gz       both models' predictions for every admission + split labels
    artifacts/shap_los.csv.gz          SHAP values (days) for 2,000 test patients
    artifacts/shap_stay.csv.gz         SHAP values (log-odds) for 2,000 test patients
    artifacts/meta.json                cut-off, test metrics, settings, notebook comparison tables
"""
from __future__ import annotations

import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, fbeta_score,
                             mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

from src import core

LOS_PARAMS = dict(iterations=800, depth=7, learning_rate=0.1, l2_leaf_reg=4)
STAY_PARAMS = dict(n_estimators=300, num_leaves=31, learning_rate=0.1, subsample=0.85, subsample_freq=1,
                   colsample_bytree=0.7, min_child_samples=50)


def main():
    t0 = time.time()
    core.MODEL_DIR.mkdir(exist_ok=True)
    core.ART_DIR.mkdir(exist_ok=True)

    # ---- data, exactly like the notebook -------------------------------------------------
    df = core.clean(core.load_raw())
    X = core.to_features(df)
    y_los, y_long = df["lengthofstay"], df["long_stay"]
    print(f"{len(df):,} admissions, {X.shape[1]} features")

    Xr_tr, Xh, yr_tr, yh = train_test_split(X, y_los, test_size=0.3, random_state=core.SEED)
    Xr_va, Xr_te, yr_va, yr_te = train_test_split(Xh, yh, test_size=0.5, random_state=core.SEED)
    Xc_tr, Xh, yc_tr, yh = train_test_split(X, y_long, test_size=0.3, stratify=y_long, random_state=core.SEED)
    Xc_va, Xc_te, yc_va, yc_te = train_test_split(Xh, yh, test_size=0.5, stratify=yh, random_state=core.SEED)

    # ---- models ----------------------------------------------------------------------------
    print("Training CatBoost length-of-stay model...")
    los = CatBoostRegressor(**LOS_PARAMS, random_seed=core.SEED, verbose=0, thread_count=-1)
    los.fit(Xr_tr, yr_tr)
    los.save_model(str(core.LOS_MODEL_PATH))

    print("Training LightGBM overstay model...")
    stay = LGBMClassifier(**STAY_PARAMS, verbose=-1)
    stay.fit(Xc_tr, yc_tr)
    stay.booster_.save_model(str(core.STAY_MODEL_PATH))

    # ---- cut-off: best F2 on validation, precision >= 0.65 -------------------------------------
    p_va = stay.predict_proba(Xc_va)[:, 1]
    p_te = stay.predict_proba(Xc_te)[:, 1]
    cutoffs = np.linspace(0.05, 0.95, 181)
    f2 = [fbeta_score(yc_va, p_va >= c, beta=2) for c in cutoffs]
    precise = [c for c in cutoffs if precision_score(yc_va, p_va >= c, zero_division=0) >= 0.65]
    thr = float(round(max(cutoffs[int(np.argmax(f2))], min(precise, default=0)), 4))

    pred_te = los.predict(Xr_te)
    flag = p_te >= thr
    tn, fp, fn, tp = confusion_matrix(yc_te, flag).ravel()

    metrics = {
        "los": {
            "MAE": mean_absolute_error(yr_te, pred_te),
            "RMSE": float(np.sqrt(mean_squared_error(yr_te, pred_te))),
            "R2": r2_score(yr_te, pred_te),
            "MAPE": mean_absolute_percentage_error(yr_te, pred_te),
            "n_test": int(len(yr_te)),
        },
        "stay": {
            "recall": recall_score(yc_te, flag),
            "precision": precision_score(yc_te, flag),
            "f2": fbeta_score(yc_te, flag, beta=2),
            "roc_auc": roc_auc_score(yc_te, p_te),
            "pr_auc": average_precision_score(yc_te, p_te),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "n_test": int(len(yc_te)),
        },
    }
    print(f"Cut-off {thr:.2f} | LOS MAE {metrics['los']['MAE']:.3f} R2 {metrics['los']['R2']:.3f} | "
          f"recall {metrics['stay']['recall']:.3f} precision {metrics['stay']['precision']:.3f}")

    # ---- predictions for every admission + which split it was in ------------------------------
    days_all = los.predict(X)
    prob_all = stay.predict_proba(X)[:, 1]
    split_r = pd.Series("test", index=X.index)
    split_r[Xr_tr.index] = "train"
    split_r[Xr_va.index] = "val"
    split_c = pd.Series("test", index=X.index)
    split_c[Xc_tr.index] = "train"
    split_c[Xc_va.index] = "val"
    pd.DataFrame({
        "eid": df["eid"], "pred_los": days_all.round(4), "p_overstay": prob_all.round(6),
        "split_los": split_r, "split_stay": split_c,
    }).to_csv(core.PRED_PATH, index=False, compression="gzip")

    # ---- SHAP samples for the explanation charts -----------------------------------------------
    Xr_s = Xr_te.sample(2000, random_state=core.SEED)
    Xc_s = Xc_te.sample(2000, random_state=core.SEED)
    from catboost import Pool
    sv = los.get_feature_importance(Pool(Xr_s), type="ShapValues")
    sv_los, base_los = sv[:, :-1], float(sv[0, -1])
    sc = stay.booster_.predict(Xc_s, pred_contrib=True)
    sv_stay, base_stay = sc[:, :-1], float(sc[0, -1])
    for name, vals, Xs in (("shap_los", sv_los, Xr_s), ("shap_stay", sv_stay, Xc_s)):
        out = pd.DataFrame(vals, columns=[f"shap_{c}" for c in core.FEATURES], index=Xs.index)
        out = pd.concat([Xs, out], axis=1)
        out.insert(0, "eid", df.loc[Xs.index, "eid"].values)
        out.to_csv(core.ART_DIR / f"{name}.csv.gz", index=False, compression="gzip")

    def area_effect(vals):
        c = pd.DataFrame(vals, columns=core.FEATURES)
        return {a: float(c[cols].sum(axis=1).abs().mean()) for a, cols in core.AREAS.items()}

    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "threshold": thr,
        "features": core.FEATURES,
        "los_params": LOS_PARAMS,
        "stay_params": STAY_PARAMS,
        "metrics": metrics,
        "shap_base": {"los": base_los, "stay": base_stay},
        "areas_los_days": area_effect(sv_los),
        "areas_stay": area_effect(sv_stay),
        "train_los_mean": float(yr_tr.mean()),
        # Model comparison tables reported in the main project notebook (validation set)
        "notebook_regression": [
            {"Model": "CatBoost (tuned)", "MAE": 0.2816, "RMSE": 0.3838, "R2": 0.9737, "MAPE %": 9.71},
            {"Model": "LightGBM (tuned)", "MAE": 0.3057, "RMSE": 0.4098, "R2": 0.9700, "MAPE %": 10.79},
            {"Model": "XGBoost (tuned)", "MAE": 0.3130, "RMSE": 0.4114, "R2": 0.9698, "MAPE %": 11.10},
            {"Model": "Decision Tree (tuned)", "MAE": 0.4929, "RMSE": 0.8109, "R2": 0.8825, "MAPE %": 13.45},
            {"Model": "Linear Regression", "MAE": 0.8770, "RMSE": 1.1536, "R2": 0.7623, "MAPE %": 32.60},
        ],
        "notebook_classification": [
            {"Model": "LightGBM (tuned)", "PR-AUC": 0.9911, "ROC-AUC": 0.9969},
            {"Model": "Hist Gradient Boosting (tuned)", "PR-AUC": 0.9891, "ROC-AUC": 0.9961},
            {"Model": "Decision Tree (tuned)", "PR-AUC": 0.9227, "ROC-AUC": 0.9613},
            {"Model": "Logistic Regression (tuned)", "PR-AUC": 0.8952, "ROC-AUC": 0.9399},
        ],
        "robustness": {
            "cv5_pr_auc": "0.991 ± 0.001",
            "pr_auc_without_rcount": 0.571,
            "temporal_holdout_pr_auc": 0.990,
        },
    }
    core.META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"Done in {time.time() - t0:.0f}s. Models in {core.MODEL_DIR}, artifacts in {core.ART_DIR}")


if __name__ == "__main__":
    main()
