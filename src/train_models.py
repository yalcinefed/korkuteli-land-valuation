"""Train, tune and compare RF, XGBoost and LightGBM with spatial block cross-validation."""

import json
from datetime import date
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import GroupKFold, ParameterSampler  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

from build_dataset import MODEL_FEATURES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "regression_dataset.csv"
MODELS = ROOT / "models"
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"
SEED = 42
BLOCK_M = 5000
OUTER_FOLDS = 5
INNER_FOLDS = 4
N_CANDIDATES = 20
MODEL_VERSION = "v1"

MODEL_SPECS = {
    "RandomForest": (
        RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=-1),
        {"max_depth": [None, 6, 10, 16], "min_samples_leaf": [1, 2, 4, 8],
         "max_features": [0.3, 0.5, 0.7, 1.0], "n_estimators": [300, 500, 800]},
    ),
    "XGBoost": (
        XGBRegressor(n_estimators=400, learning_rate=0.05, random_state=SEED, n_jobs=8,
                     tree_method="hist"),
        {"n_estimators": [200, 400, 800], "learning_rate": [0.02, 0.05, 0.1],
         "max_depth": [2, 3, 4, 6], "subsample": [0.6, 0.8, 1.0],
         "colsample_bytree": [0.5, 0.7, 1.0], "min_child_weight": [1, 3, 5, 10],
         "reg_lambda": [0.5, 1.0, 5.0]},
    ),
    "LightGBM": (
        lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, random_state=SEED, n_jobs=8,
                          verbose=-1),
        {"n_estimators": [200, 400, 800], "learning_rate": [0.02, 0.05, 0.1],
         "num_leaves": [4, 8, 15, 31], "min_child_samples": [5, 10, 20, 30],
         "subsample": [0.6, 0.8, 1.0], "subsample_freq": [1],
         "colsample_bytree": [0.5, 0.7, 1.0], "reg_lambda": [0.0, 1.0, 5.0]},
    ),
}


def spatial_blocks(df: pd.DataFrame, size: float = BLOCK_M) -> np.ndarray:
    bx = np.floor(df["x"] / size).astype(int)
    by = np.floor(df["y"] / size).astype(int)
    return (bx.astype(str) + "_" + by.astype(str)).to_numpy()


def rmse(a, b) -> float:
    return float(np.sqrt(mean_squared_error(a, b)))


def metrics(y_log, p_log) -> dict:
    y, p = np.exp(y_log), np.exp(p_log)
    return {"r2_tl_m2": r2_score(y, p), "rmse_tl_m2": rmse(y, p), "mae_tl_m2": mean_absolute_error(y, p),
            "r2_log": r2_score(y_log, p_log), "rmse_log": rmse(y_log, p_log)}


def cv_rmse_log(model, X, y, groups, folds, seed) -> float:
    cv = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    errs = []
    for tr, te in cv.split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y[tr])
        errs.append(rmse(y[te], m.predict(X.iloc[te])))
    return float(np.mean(errs))


def candidates(grid: dict) -> list[dict]:
    return list(ParameterSampler(grid, n_iter=N_CANDIDATES, random_state=SEED))


def tune(base, grid, X, y, groups, folds, seed) -> tuple[dict, list[dict]]:
    rows = []
    for i, params in enumerate(candidates(grid)):
        score = cv_rmse_log(clone(base).set_params(**params), X, y, groups, folds, seed)
        rows.append({"candidate": i, "cv_rmse_log": score, **params})
    best = min(rows, key=lambda r: r["cv_rmse_log"])
    return {k: best[k] for k in grid}, rows


def nested_cv(base, grid, X, y, groups) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    pred_tuned = np.empty_like(y)
    pred_default = np.empty_like(y)
    chosen = []
    for fold, (tr, te) in enumerate(outer.split(X, y, groups)):
        best, _ = tune(base, grid, X.iloc[tr], y[tr], groups[tr], INNER_FOLDS, SEED + fold)
        chosen.append({"fold": fold, **best})
        pred_tuned[te] = clone(base).set_params(**best).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        pred_default[te] = clone(base).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return pred_tuned, pred_default, chosen


def baseline_oof(y, groups) -> np.ndarray:
    outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    pred = np.empty_like(y)
    for tr, te in outer.split(y, y, groups):
        pred[te] = np.median(y[tr])
    return pred


def shap_outputs(model, X: pd.DataFrame, name: str) -> pd.DataFrame:
    values = shap.TreeExplainer(model).shap_values(X)
    imp = pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(values).mean(axis=0)})
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(TABLES / "shap_importance.csv", index=False)
    plt.figure()
    shap.summary_plot(values, X, show=False, max_display=20)
    plt.title(f"SHAP values, {name} (log TL/m²)")
    plt.tight_layout()
    plt.savefig(FIGS / "shap_summary.png", dpi=200, bbox_inches="tight")
    plt.close("all")
    plt.figure()
    shap.summary_plot(values, X, plot_type="bar", show=False, max_display=20)
    plt.title(f"Mean |SHAP|, {name}")
    plt.tight_layout()
    plt.savefig(FIGS / "shap_importance.png", dpi=200, bbox_inches="tight")
    plt.close("all")
    return imp


def main() -> None:
    for d in (MODELS, TABLES, FIGS):
        d.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    X = df[MODEL_FEATURES]
    y = np.log(df["unit_tl_m2"].to_numpy())
    groups = spatial_blocks(df)
    print(f"{len(df)} points, {len(set(groups))} spatial blocks of {BLOCK_M / 1000:.0f} km")

    rows, oof, tuning_rows, chosen_rows = [], {"point_id": df["point_id"], "observed_tl_m2": np.exp(y)}, [], []
    base_pred = baseline_oof(y, groups)
    rows.append({"model": "Baseline (training median)", "tuning": "-", **metrics(y, base_pred)})
    final_params = {}
    for name, (base, grid) in MODEL_SPECS.items():
        tuned, default, chosen = nested_cv(base, grid, X, y, groups)
        rows.append({"model": name, "tuning": "default parameters", **metrics(y, default)})
        rows.append({"model": name, "tuning": "tuned (nested spatial CV)", **metrics(y, tuned)})
        chosen_rows += [{"model": name, **c} for c in chosen]
        oof[f"{name}_tl_m2"] = np.exp(tuned)
        best, cand = tune(base, grid, X, y, groups, OUTER_FOLDS, SEED)
        final_params[name] = best
        tuning_rows += [{"model": name, **c} for c in cand]
        print(f"{name}: done")

    comp = pd.DataFrame(rows)
    comp.to_csv(TABLES / "model_comparison.csv", index=False, float_format="%.4f")
    pd.DataFrame(tuning_rows).to_csv(TABLES / "tuning_results.csv", index=False, float_format="%.4f")
    pd.DataFrame(chosen_rows).to_csv(TABLES / "nested_cv_chosen_params.csv", index=False)
    pd.DataFrame(oof).to_csv(TABLES / "oof_predictions.csv", index=False, float_format="%.2f")
    print(comp.round(3).to_string(index=False))

    tuned_rows = comp[comp["tuning"].str.startswith("tuned")]
    best_name = tuned_rows.sort_values("rmse_tl_m2").iloc[0]["model"]
    base, _ = MODEL_SPECS[best_name]
    model = clone(base).set_params(**final_params[best_name]).fit(X, y)
    joblib.dump(model, MODELS / "best_model.joblib")
    best_metrics = tuned_rows.set_index("model").loc[best_name].drop("tuning").to_dict()
    meta = {
        "model": best_name, "version": MODEL_VERSION, "trained_on": date.today().isoformat(),
        "target": "log(unit_tl_m2); predictions are exp(model output) in TL/m2",
        "features": MODEL_FEATURES, "params": final_params[best_name], "n_training": len(df),
        "validation": f"nested spatial block CV, {BLOCK_M / 1000:.0f} km blocks, "
                      f"{OUTER_FOLDS} outer x {INNER_FOLDS} inner folds, {N_CANDIDATES} candidates",
        "cv_metrics": {k: round(float(v), 4) for k, v in best_metrics.items()},
    }
    (MODELS / "model_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    imp = shap_outputs(model, X, best_name)
    print(f"best: {best_name}", final_params[best_name])
    print(imp.head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
