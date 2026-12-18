"""Cached access to the backend objects shared by all pages."""

import numpy as np
import pandas as pd
import streamlit as st

from core import config as cfg
from core.engine import (AppFeatureBuilder, ModelVersion, active_version, build_grid, layers_signature,
                         saved_versions)


def _version_key() -> tuple:
    return tuple((p.name, (p / "meta.json").stat().st_mtime_ns) for p in saved_versions())


@st.cache_resource(show_spinner="Loading feature layers...")
def _builder(signature: tuple) -> AppFeatureBuilder:
    return AppFeatureBuilder()


@st.cache_resource(show_spinner=f"Computing location features on the {cfg.GRID_RES_M} m grid...")
def _grid(signature: tuple):
    return build_grid(_builder(signature))


@st.cache_resource(show_spinner="Loading the model...")
def _version(key: tuple) -> ModelVersion:
    return active_version()


@st.cache_resource(show_spinner="Predicting land value on the grid...", max_entries=64)
def _grid_values(key: tuple, signature: tuple, group: str, m2: float, tapu: int) -> np.ndarray:
    return _grid(signature).predict(_version(key).model, group, m2, tapu)


def builder() -> AppFeatureBuilder:
    return _builder(layers_signature())


def grid():
    return _grid(layers_signature())


def version() -> ModelVersion:
    return _version(_version_key())


def listings() -> pd.DataFrame:
    return version().listings_with_predictions()


def reference_m2(group: str) -> float:
    df = version().listings
    sel = df.loc[df["imar_grup"] == group, "m2"]
    return float(sel.median()) if len(sel) else float(df["m2"].median())


def grid_values(group: str, m2: float | None = None, tapu: int = 1) -> np.ndarray:
    m2 = reference_m2(group) if m2 is None else m2
    return _grid_values(_version_key(), layers_signature(), group, round(float(m2), 1), int(tapu))


def price_index(values: np.ndarray) -> tuple[np.ndarray, float]:
    median = float(np.median(values))
    return values / median * 100, median


def clear_caches() -> None:
    st.cache_resource.clear()
    st.cache_data.clear()
