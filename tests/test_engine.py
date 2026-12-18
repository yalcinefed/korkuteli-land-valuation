import numpy as np
import pandas as pd
import pytest

from core import config as cfg
from core.engine import ad_features, classify, inside_boundary
from core.mapping import latest_click, nearest_listing, value_breaks
from core.modeling import RetrainError, next_version, spatial_blocks, spatial_cv
from build_dataset import MODEL_FEATURES  # noqa: E402


@pytest.mark.parametrize("asking, expected", [
    (80, "Underpriced"), (85, "Fair"), (100, "Fair"), (115, "Fair"), (120, "Overpriced"),
])
def test_classify_uses_fair_band(asking, expected):
    assert classify([asking], [100], band=0.15)[0] == expected


def test_ad_features_for_unzoned_land():
    ad = ad_features("tarla_arazi", 1000)
    assert ad["log_m2"] == pytest.approx(np.log(1000))
    assert ad["imarli"] == 0
    assert ad["imar_konut"] == ad["imar_bag_bahce"] == ad["imar_ticari_diger"] == 0
    assert np.isnan(ad["kaks"]) and np.isnan(ad["gabari_m"])


def test_ad_features_sets_one_zoning_dummy():
    ad = ad_features("konut", 500, tapu_mustakil=0, kaks=0.6, gabari_m=6.5)
    assert ad["imar_konut"] == 1 and ad["imarli"] == 1
    assert ad["tapu_mustakil"] == 0 and ad["kaks"] == 0.6


def test_ad_features_rejects_unknown_group():
    with pytest.raises(ValueError):
        ad_features("airport", 1000)


def test_every_group_produces_model_ad_columns():
    for group in cfg.GROUPS:
        assert set(ad_features(group, 100)) >= {"log_m2", "imarli", "tapu_mustakil"}


def test_inside_boundary():
    inside = inside_boundary(np.array([37.0658, 39.9]), np.array([30.1956, 32.8]))
    assert inside.tolist() == [True, False]


def test_value_breaks_are_rounded_and_increasing():
    values = np.random.default_rng(0).lognormal(6, 0.5, 5000)
    breaks = value_breaks(values)
    assert np.all(np.diff(breaks) > 0)
    assert breaks[0] == pytest.approx(values.min())
    assert breaks[-1] > values.max()
    assert all(float(f"{b:.2g}") == b for b in breaks[1:-1])


def test_value_breaks_constant_input():
    assert len(value_breaks(np.full(10, 1.0))) == 2


def test_latest_click_prefers_newest_click():
    state = {}
    obj = {"lat": 37.1, "lng": 30.2}
    assert latest_click({"last_object_clicked": obj, "last_clicked": obj}, state, "k") == ("object", 37.1, 30.2)
    assert latest_click({"last_object_clicked": obj, "last_clicked": {"lat": 37.0, "lng": 30.0}}, state, "k") \
        == ("map", 37.0, 30.0)
    assert latest_click({"last_object_clicked": obj, "last_clicked": {"lat": 37.0, "lng": 30.0}}, state, "k") \
        == ("map", 37.0, 30.0)
    assert latest_click(None, {}, "k") is None


def test_nearest_listing_respects_tolerance():
    df = pd.DataFrame({"point_id": [1, 2], "latitude": [37.0, 37.1], "longitude": [30.0, 30.1]})
    assert nearest_listing(df, 37.00001, 30.0)["point_id"] == 1
    assert nearest_listing(df, 37.05, 30.05) is None


@pytest.mark.parametrize("version, expected", [("v1", "v2"), ("v9", "v10"), (3, "v4")])
def test_next_version(version, expected):
    assert next_version({"version": version}) == expected


def test_spatial_blocks_group_points_by_5_km():
    df = pd.DataFrame({"x": [100.0, 4_900.0, 5_100.0], "y": [0.0, 0.0, 0.0]})
    blocks = spatial_blocks(df)
    assert blocks[0] == blocks[1] != blocks[2]


def test_spatial_cv_needs_two_blocks():
    df = pd.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0], "unit_tl_m2": [100.0, 200.0], "point_id": [1, 2]})
    for col in MODEL_FEATURES:
        df[col] = 0.0
    with pytest.raises(RetrainError):
        spatial_cv(None, df)
