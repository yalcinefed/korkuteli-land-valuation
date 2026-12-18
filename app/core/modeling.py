"""Retraining the valuation model with uploaded listings and layers."""

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from core import config as cfg
from core.engine import ModelVersion
from build_dataset import MODEL_FEATURES
from features import FEATURE_COLUMNS

PENDING = cfg.RUNTIME / "pending_listings.csv"


class RetrainError(ValueError):
    """Raised when the data cannot be used to retrain the model."""


def spatial_blocks(df: pd.DataFrame, size: float = cfg.BLOCK_M) -> np.ndarray:
    bx = np.floor(df["x"] / size).astype(int).astype(str)
    by = np.floor(df["y"] / size).astype(int).astype(str)
    return (bx + "_" + by).to_numpy()


def spatial_cv(model, df: pd.DataFrame) -> tuple[dict, pd.Series]:
    """Spatial block cross-validation; returns metrics and out-of-fold predictions in TL/m²."""
    X, y = df[MODEL_FEATURES], np.log(df["unit_tl_m2"].to_numpy())
    groups = spatial_blocks(df)
    folds = min(cfg.CV_FOLDS, len(set(groups)))
    if folds < 2:
        raise RetrainError("Spatial cross-validation needs listings in at least two 5 km blocks.")
    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=folds, shuffle=True, random_state=cfg.SEED).split(X, y, groups):
        pred[te] = clone(model).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    obs, est = np.exp(y), np.exp(pred)
    metrics = {"n_listings": len(df), "r2_tl_m2": r2_score(obs, est),
               "rmse_tl_m2": float(np.sqrt(mean_squared_error(obs, est))),
               "mae_tl_m2": mean_absolute_error(obs, est), "r2_log": r2_score(y, pred)}
    return metrics, pd.Series(est, index=df["point_id"].to_numpy())


def refresh_location_features(df: pd.DataFrame, builder) -> pd.DataFrame:
    out = df.copy()
    loc = builder.build_xy(out["x"].to_numpy(), out["y"].to_numpy())
    for col in FEATURE_COLUMNS:
        out[col] = loc[col].to_numpy()
    return out


def next_version(meta: dict) -> str:
    return f"v{int(str(meta['version']).removeprefix('v')) + 1}"


@dataclass
class RetrainResult:
    version: ModelVersion
    before: dict
    after: dict


def retrain(current: ModelVersion, new_listings: pd.DataFrame, builder) -> RetrainResult:
    """Train the same model type and parameters on the current and new listings."""
    old = current.listings
    parts = [old] if new_listings.empty else [old, new_listings]
    combined = refresh_location_features(pd.concat(parts, ignore_index=True), builder)
    if combined["point_id"].duplicated().any():
        raise RetrainError("Some listings share the same point_id; discard the waiting listings and upload again.")
    if combined[[c for c in MODEL_FEATURES if c not in ("kaks", "gabari_m")]].isna().any().any():
        raise RetrainError("Some listings have no feature values; check that they are inside the study area.")
    before, _ = spatial_cv(current.model, refresh_location_features(old, builder))
    after, oof = spatial_cv(current.model, combined)
    model = clone(current.model).fit(combined[MODEL_FEATURES], np.log(combined["unit_tl_m2"]))
    meta = {**current.meta, "version": next_version(current.meta), "trained_on": date.today().isoformat(),
            "n_training": len(combined), "previous_version": current.meta["version"],
            "validation": f"spatial block CV, {cfg.BLOCK_M / 1000:.0f} km blocks, {cfg.CV_FOLDS} folds, "
                          "parameters of the previous version",
            "cv_metrics": {k: round(float(v), 4) for k, v in after.items() if k != "n_listings"}}
    return RetrainResult(ModelVersion(model, meta, combined, oof), before, after)


def load_pending() -> pd.DataFrame:
    return pd.read_csv(PENDING) if PENDING.exists() else pd.DataFrame()


def add_pending(df: pd.DataFrame) -> int:
    pending = pd.concat([load_pending(), df], ignore_index=True)
    PENDING.parent.mkdir(parents=True, exist_ok=True)
    pending.to_csv(PENDING, index=False)
    return len(pending)


def clear_pending() -> None:
    PENDING.unlink(missing_ok=True)
