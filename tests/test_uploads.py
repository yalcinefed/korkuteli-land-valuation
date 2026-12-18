import pandas as pd
import pytest

from core import config as cfg
from core.uploads import MAX_FILE_BYTES, MAX_LISTING_ROWS, UploadError, read_table, validate_listings


def errors_of(df, existing=None) -> list[str]:
    with pytest.raises(UploadError) as exc:
        validate_listings(df, existing)
    return exc.value.errors


def test_valid_listings_pass(listing_rows):
    out = validate_listings(listing_rows)
    assert len(out) == 2
    assert out["tapu_durumu"].tolist() == ["Müstakil Tapulu", "Hisseli Tapu"]


def test_template_files_pass():
    for name in ("listings_template.csv", "listings_template.geojson"):
        path = cfg.ROOT / "app" / "templates" / name
        assert len(validate_listings(read_table(name, path.read_bytes()))) > 0


def test_missing_column_is_reported(listing_rows):
    errors = errors_of(listing_rows.drop(columns="fiyat_tl"))
    assert "fiyat_tl" in errors[0]


def test_blank_and_text_cells_get_separate_messages(listing_rows):
    df = listing_rows.astype({"m2": object})
    df.loc[0, "m2"] = ""
    df.loc[1, "m2"] = "abc"
    errors = errors_of(df)
    assert "Column 'm2' is empty (row 1)" in errors
    assert "Column 'm2' must be a number (row 2)" in errors


def test_decimal_comma_is_accepted(listing_rows):
    df = listing_rows.astype({"kaks": object})
    df.loc[0, "kaks"] = "0,6"
    assert validate_listings(df).loc[0, "kaks"] == pytest.approx(0.6)


def test_implausible_unit_price_is_rejected(listing_rows):
    df = listing_rows.copy()
    df.loc[0, "fiyat_tl"] = 1
    assert any("fiyat_tl / m2" in e for e in errors_of(df))


def test_point_outside_study_area_is_rejected(listing_rows):
    df = listing_rows.copy()
    df.loc[0, ["latitude", "longitude"]] = [39.9, 32.8]
    assert any("outside the Korkuteli study area" in e for e in errors_of(df))


def test_swapped_coordinates_are_rejected(listing_rows):
    df = listing_rows.copy()
    df[["latitude", "longitude"]] = df[["longitude", "latitude"]].to_numpy()
    assert any("outside the Korkuteli study area" in e for e in errors_of(df))


def test_unknown_zoning_and_tapu_are_rejected(listing_rows):
    df = listing_rows.copy()
    df.loc[0, "imar_durumu"] = "Havalimanı"
    df.loc[1, "tapu_durumu"] = "Kat mülkiyeti"
    errors = errors_of(df)
    assert any(e.startswith("imar_durumu must be one of") for e in errors)
    assert any(e.startswith("tapu_durumu must be one of") for e in errors)


def test_bad_date_is_rejected(listing_rows):
    df = listing_rows.copy()
    df.loc[1, "ilan_tarihi"] = "yesterday"
    assert any("ilan_tarihi" in e and "row 2" in e for e in errors_of(df))


def test_duplicate_within_file_is_rejected(listing_rows):
    df = pd.concat([listing_rows, listing_rows.iloc[[0]]], ignore_index=True)
    assert any("more than once" in e and "row 3" in e for e in errors_of(df))


def test_duplicate_of_existing_listing_is_rejected(listing_rows):
    errors = errors_of(listing_rows, existing=listing_rows.iloc[[1]])
    assert any("already in the training data" in e and "row 2" in e for e in errors)


def test_too_many_rows_is_rejected(listing_rows):
    df = listing_rows.sample(MAX_LISTING_ROWS + 1, replace=True, random_state=0)
    assert "at most" in errors_of(df)[0]


@pytest.mark.parametrize("name, data, message", [
    ("a.csv", b"", "empty"),
    ("a.csv", b"x" * (MAX_FILE_BYTES + 1), "larger than"),
    ("a.xlsx", b"data", "Only .csv and .geojson"),
], ids=["empty", "too-large", "wrong-type"])
def test_read_table_rejects_bad_files(name, data, message):
    with pytest.raises(UploadError) as exc:
        read_table(name, data)
    assert message in exc.value.errors[0]


def test_csv_with_semicolons_and_turkish_encoding_is_read(listing_rows):
    data = listing_rows.to_csv(sep=";", index=False).encode("cp1254")
    assert len(validate_listings(read_table("a.csv", data))) == 2
