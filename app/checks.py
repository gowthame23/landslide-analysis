"""Checks and clean-up for a landslide file someone uploads to the website.

The pipeline in analytics/ is written for NASA's exact columns. Uploaded files can
be smaller, so this module only needs three columns (event_date, latitude,
longitude) and uses the others when they are there.

Everything runs in memory: nothing uploaded is saved.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

REQUIRED = ["event_date", "latitude", "longitude"]
OPTIONAL = [
    "country_name",
    "landslide_trigger",
    "landslide_category",
    "landslide_size",
    "landslide_setting",
    "location_accuracy",
    "fatality_count",
    "location_description",
]
ROUGH_ACCURACY = {"25km", "50km", "100km", "250km", "unknown"}
MAX_ROWS = 100_000

# Common other spellings people use for the required columns
ALIASES = {
    "date": "event_date",
    "event date": "event_date",
    "lat": "latitude",
    "lon": "longitude",
    "lng": "longitude",
    "long": "longitude",
    "country": "country_name",
    "trigger": "landslide_trigger",
    "size": "landslide_size",
    "deaths": "fatality_count",
    "fatalities": "fatality_count",
}


# Natural Earth spells some countries differently from most landslide files
COUNTRY_NAMES = {
    "United States of America": "United States",
    "United Republic of Tanzania": "Tanzania",
    "Democratic Republic of the Congo": "DR Congo",
    "Republic of the Congo": "Congo",
    "Republic of Serbia": "Serbia",
    "The Bahamas": "Bahamas",
    "Czechia": "Czech Republic",
    "eSwatini": "Eswatini",
    "Timor-Leste": "East Timor",
    "Macedonia": "North Macedonia",
}


def rows(n: int) -> str:
    """'1 row' / '3 rows'."""
    return f"{n:,} row" if n == 1 else f"{n:,} rows"


class UploadError(ValueError):
    """A problem with the file that the user can fix. The message is shown as is."""


@dataclass
class CheckResult:
    name: str
    problems: int
    detail: str

    @property
    def passed(self) -> bool:
        return self.problems == 0


@dataclass
class CleanReport:
    rows_in: int
    rows_out: int
    checks: List[CheckResult] = field(default_factory=list)
    countries_filled: int = 0
    notes: List[str] = field(default_factory=list)


def read_upload(file, max_rows: int = MAX_ROWS) -> pd.DataFrame:
    """Read an uploaded CSV and give the columns standard names."""
    try:
        df = pd.read_csv(file, low_memory=False, nrows=max_rows + 1)
    except UnicodeDecodeError:
        file.seek(0)
        df = pd.read_csv(file, low_memory=False, nrows=max_rows + 1, encoding="latin-1")
    except Exception as e:  # noqa: BLE001 - any parse error becomes a friendly message
        raise UploadError(f"This doesn't look like a CSV file I can read ({type(e).__name__}).") from e
    if len(df) > max_rows:
        raise UploadError(f"The file has more than {max_rows:,} rows. Please upload a smaller file.")
    if df.empty:
        raise UploadError("The file has no rows.")

    renames = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in REQUIRED or key in OPTIONAL:
            renames[col] = key
        elif key in ALIASES:
            renames[col] = ALIASES[key]
    df = df.rename(columns=renames)
    df = df.loc[:, ~df.columns.duplicated()]

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise UploadError(
            "The file needs these columns: " + ", ".join(REQUIRED)
            + ". Missing: " + ", ".join(missing) + "."
        )
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, CleanReport]:
    """Run the quality checks, drop rows that can't be used, and report what happened."""
    out = df.copy()
    report = CleanReport(rows_in=len(out), rows_out=len(out))

    out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")
    out["event_date"] = pd.to_datetime(out["event_date"], errors="coerce", format="mixed")
    if "fatality_count" in out.columns:
        out["fatality_count"] = pd.to_numeric(out["fatality_count"], errors="coerce")

    no_date = int(out["event_date"].isna().sum())
    report.checks.append(CheckResult("Every row has a date I can read", no_date,
                                     f"{rows(no_date)} with a missing or unreadable date."))

    no_coords = out["latitude"].isna() | out["longitude"].isna()
    bad_coords = ~no_coords & ~(out["latitude"].between(-90, 90) & out["longitude"].between(-180, 180))
    report.checks.append(CheckResult("Every row has a location", int(no_coords.sum()),
                                     f"{rows(int(no_coords.sum()))} with no latitude or longitude."))
    report.checks.append(CheckResult("Locations are on the map", int(bad_coords.sum()),
                                     f"{rows(int(bad_coords.sum()))} with a latitude outside -90..90 "
                                     "or a longitude outside -180..180."))

    exact_dups = int(out.duplicated().sum())
    report.checks.append(CheckResult("No repeated rows", exact_dups,
                                     f"{rows(exact_dups)} that exactly copy another row."))

    distinct = out.drop_duplicates()
    near = distinct.assign(_d=distinct["event_date"].dt.date, _la=distinct["latitude"].round(2),
                           _lo=distinct["longitude"].round(2))
    near_mask = near.duplicated(subset=["_d", "_la", "_lo"], keep=False) & near["_d"].notna() & near["_la"].notna()
    near_count = int(near_mask.sum())
    report.checks.append(CheckResult("No likely double reports", near_count,
                                     f"{rows(near_count)} sharing a date and a spot (about 1 km) with another row. "
                                     "They may be the same landslide reported twice. They are kept, but worth a look."))

    if "fatality_count" in out.columns:
        missing_deaths = int(out["fatality_count"].isna().sum())
        negative = int((out["fatality_count"] < 0).sum())
        report.checks.append(CheckResult("Death counts are filled in", missing_deaths,
                                         f"{rows(missing_deaths)} with no death count. They are kept as unknown, "
                                         "not as zero: unknown is not the same as nobody died."))
        report.checks.append(CheckResult("Death counts are not negative", negative,
                                         f"{rows(negative)} with a negative death count. Those counts were set to unknown."))
        out.loc[out["fatality_count"] < 0, "fatality_count"] = np.nan
    else:
        report.notes.append("There is no fatality_count column, so death numbers can't be shown for this file.")

    if "location_accuracy" in out.columns:
        acc = out["location_accuracy"].fillna("unknown").astype(str).str.lower().str.strip()
        rough = int(acc.isin(ROUGH_ACCURACY).sum())
        report.checks.append(CheckResult("Locations are precise", rough,
                                         f"{rows(rough)} only accurate to 25 km or worse (or unknown), "
                                         "so small-area maps will be blurry."))

    usable = out["event_date"].notna() & ~no_coords & ~bad_coords
    out = out[usable].drop_duplicates().reset_index(drop=True)
    report.rows_out = len(out)
    if report.rows_out == 0:
        raise UploadError("No rows are left after removing rows without a readable date and location.")
    return out, report


def fill_countries(df: pd.DataFrame, world) -> tuple[pd.DataFrame, int]:
    """Fill missing country names from the coordinates (which border the point falls inside)."""
    import geopandas as gpd

    out = df.copy()
    if "country_name" not in out.columns:
        out["country_name"] = np.nan
    raw = out["country_name"].astype("string").str.strip()
    missing = raw.isna() | raw.str.lower().isin(["", "unknown", "none", "nan"])
    if not missing.any():
        out["country_name"] = raw
        return out, 0

    pts = gpd.GeoDataFrame(
        out.loc[missing, ["latitude", "longitude"]],
        geometry=gpd.points_from_xy(out.loc[missing, "longitude"], out.loc[missing, "latitude"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(pts, world[["name", "geometry"]], how="left", predicate="intersects")
    joined = joined[~joined.index.duplicated(keep="first")]
    found = joined["name"].dropna().map(lambda n: COUNTRY_NAMES.get(n, n))
    # Use the file's own spelling when it already has that country (any letter case)
    existing = {str(n).lower(): n for n in raw.dropna().unique()}
    found = found.map(lambda n: existing.get(n.lower(), n))
    raw = raw.astype(object)
    raw.loc[found.index] = found.values
    out["country_name"] = raw.fillna("Unknown")
    return out, int(len(found))


def load_world(path: Path):
    import geopandas as gpd

    world = gpd.read_file(path)
    if world.crs is None:
        world = world.set_crs(epsg=4326)
    elif world.crs.to_epsg() != 4326:
        world = world.to_crs(epsg=4326)
    return world


def template_csv() -> str:
    """A tiny example file with the expected columns."""
    rows = [
        ["2017-07-29", 27.70, 85.32, "Nepal", "monsoon", "landslide", "medium", "mountain", "5km", 3, "Near Kathmandu"],
        ["2017-08-14", 10.02, 76.31, "", "downpour", "mudslide", "large", "above_road", "1km", 0, "Kerala hills"],
        ["2017-01-05", 44.05, -123.09, "United States", "rain", "landslide", "small", "above_road", "exact", 0, "Oregon highway"],
    ]
    cols = ["event_date", "latitude", "longitude", "country_name", "landslide_trigger", "landslide_category",
            "landslide_size", "landslide_setting", "location_accuracy", "fatality_count", "location_description"]
    return pd.DataFrame(rows, columns=cols).to_csv(index=False)


def risk_band(p: Optional[float]) -> str:
    if p is None or pd.isna(p):
        return "unknown"
    if p >= 0.5:
        return "high"
    if p >= 0.2:
        return "medium"
    return "low"
