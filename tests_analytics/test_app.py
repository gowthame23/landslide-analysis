"""Tests for the website (app/): every page renders, and the upload checks work.

The pages run in Streamlit's built-in test runner, so no browser or server is needed.
"""

import io
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.dont_write_bytecode = True

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = BASE_DIR / "app"
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(BASE_DIR))

from checks import UploadError, clean, fill_countries, load_world, read_upload, template_csv  # noqa: E402

streamlit_testing = pytest.importorskip("streamlit.testing.v1")


def _page(app_dir, name):
    import sys

    sys.dont_write_bytecode = True
    sys.path.insert(0, app_dir)
    import views

    getattr(views, name)()


def _run_page(name):
    at = streamlit_testing.AppTest.from_function(_page, args=(str(APP_DIR), name), default_timeout=300)
    at.run()
    return at


def _problems(at):
    return [e.value for e in at.exception] + [e.value for e in at.error]


def test_findings_page_renders():
    at = _run_page("page_findings")
    assert not _problems(at)
    assert at.title[0].value == "Where are landslides really deadly?"
    assert len(at.subheader) >= 5


def test_method_page_renders():
    at = _run_page("page_method")
    assert not _problems(at)
    assert at.title[0].value == "How it was done"


def test_upload_page_with_the_sample_file():
    at = _run_page("page_upload")
    assert not _problems(at)
    sample_button = [b for b in at.button if b.label == "Use a sample file"][0]
    sample_button.click().run()
    assert not _problems(at)
    assert any("usable rows" in s.value for s in at.success)
    assert any(s.value.startswith("1. Data checks") for s in at.subheader)


def _csv(text):
    return io.BytesIO(text.encode("utf-8"))


def test_missing_columns_give_a_clear_message():
    with pytest.raises(UploadError, match="Missing: latitude, longitude"):
        read_upload(_csv("event_date,place\n2017-01-01,somewhere\n"))


def test_other_column_names_are_understood():
    df = read_upload(_csv("Date,Lat,Lon,Deaths\n2017-01-01,10,20,1\n"))
    assert {"event_date", "latitude", "longitude", "fatality_count"} <= set(df.columns)


def test_bad_rows_are_counted_and_dropped():
    text = (
        "event_date,latitude,longitude,fatality_count\n"
        "2017-01-01,10,20,1\n"
        "2017-01-01,10,20,1\n"      # exact copy
        "not a date,10,20,0\n"      # unreadable date
        "2017-02-01,95,20,0\n"      # latitude off the map
        "2017-03-01,,20,0\n"        # no latitude
        "2017-04-01,11,21,-3\n"     # negative deaths
    )
    data, report = clean(read_upload(_csv(text)))
    found = {c.name: c.problems for c in report.checks}
    assert found["No repeated rows"] == 1
    assert found["Every row has a date I can read"] == 1
    assert found["Locations are on the map"] == 1
    assert found["Every row has a location"] == 1
    assert found["Death counts are not negative"] == 1
    assert report.rows_out == 2
    assert data["fatality_count"].isna().sum() == 1  # the negative count became unknown


def test_template_runs_end_to_end():
    from analytics.models import fit_death_model, predict_death_risk

    data, report = clean(read_upload(_csv(template_csv())))
    world = load_world(BASE_DIR / "data" / "external" / "ne_110m_admin_0_countries.geojson")
    data, filled = fill_countries(data, world)
    assert filled == 1  # the Kerala row has no country
    assert data.loc[1, "country_name"] == "India"

    catalog = pd.read_csv(BASE_DIR / "data" / "raw" / "nasa_global_landslide_catalog_raw.csv", low_memory=False)
    catalog["event_date"] = pd.to_datetime(catalog["event_date"], format="%m/%d/%Y %I:%M:%S %p")
    risk = predict_death_risk(fit_death_model(catalog), data)
    assert len(risk) == 3 and ((risk >= 0) & (risk <= 1)).all()


def test_too_many_rows_are_refused():
    text = "event_date,latitude,longitude\n" + "2017-01-01,1,1\n" * 11
    with pytest.raises(UploadError, match="more than 10 rows"):
        read_upload(_csv(text), max_rows=10)
