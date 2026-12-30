"""The three pages of the landslide analysis website (see streamlit_app.py).

Three pages: what the analysis found, a page where anyone can upload their own
landslide CSV and get the same checks and the death-risk model, and how it was done.
No login. Uploaded files stay in memory and are never saved.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analytics.models import fit_death_model, predict_death_risk  # noqa: E402
from style import hero, tag  # noqa: E402
from checks import (  # noqa: E402
    MAX_ROWS,
    OPTIONAL,
    REQUIRED,
    UploadError,
    clean,
    fill_countries,
    load_world,
    read_upload,
    risk_band,
    template_csv,
)

GITHUB = "https://github.com/gowthame23/landslide-analysis"
RESEARCH_GITHUB = "https://github.com/gowthame23/IED-GCN"
BLUE, RED, GREY = "#2563eb", "#dc2626", "#94a3b8"

# ---------- data (loaded once and shared by every visitor) ----------

@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_sql(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "sql" / "outputs" / name)


@st.cache_data(show_spinner=False)
def load_catalog() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "raw" / "nasa_global_landslide_catalog_raw.csv", low_memory=False)
    df["date"] = pd.to_datetime(df["event_date"], errors="coerce", format="%m/%d/%Y %I:%M:%S %p")
    return df


@st.cache_resource(show_spinner="Training the death-risk model on the NASA data...")
def death_model():
    catalog = load_catalog().copy()
    catalog["event_date"] = catalog["date"]  # already parsed with NASA's exact date format
    return fit_death_model(catalog)


@st.cache_resource(show_spinner="Loading country borders...")
def world():
    return load_world(ROOT / "data" / "external" / "ne_110m_admin_0_countries.geojson")


def tidy(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", title_text=""),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, title_text=None)
    fig.update_yaxes(gridcolor="#eef2f7")
    return fig


# ---------- page 1: findings ----------

def page_findings():
    m = load_metrics()
    cat = load_catalog()
    rb = m["reporting_bias"]
    sev = m["severity_prediction_model"]

    with hero():
        tag("REAL NASA DATA · 1988-2017")
        st.title("Where are landslides really deadly?")
        st.markdown(
            "An analysis of **NASA's Global Landslide Catalog**: 11,033 landslides reported around the world "
            "from 1988 to 2017. Real data, cleaned and checked before any conclusion."
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Landslides analysed", f"{m['dataset']['raw_record_count']:,}")
        c2.metric("Landslides that killed someone", f"{m['casualties']['regime_reported_only']['fatal_events_count']:,}")
        c3.metric("Missing countries filled in", f"{m['spatial_assignment']['assignment_methods_breakdown']['point_in_polygon']:,}")
        c4.metric("Death-risk model score (ROC-AUC)", f"{sev['random_forest_ensemble']['roc_auc']:.2f}",
                  help="0.5 is a coin flip, 1.0 is perfect.")

    st.divider()

    # Finding 1
    st.subheader("1. The most recorded countries are not the deadliest")
    st.markdown(
        f"The **United States** has **{rb['united_states']['event_share_pct']:.1f}%** of all recorded landslides but only "
        f"**{rb['united_states']['fatality_share_pct']:.1f}%** of the deaths. **India** has "
        f"**{rb['india']['event_share_pct']:.1f}%** of the landslides and **{rb['india']['fatality_share_pct']:.1f}%** "
        "of the deaths. A map of raw counts mostly shows where landslides get *reported* (Oregon's road department "
        "alone logged over 800), not where people are at risk."
    )
    countries = load_sql("03_country_concentration_pareto.csv").head(12)
    total_events = m["dataset"]["raw_record_count"]
    total_deaths = rb["united_states"]["fatalities"] / (rb["united_states"]["fatality_share_pct"] / 100)
    countries["Share of landslides (%)"] = countries["event_count"] / total_events * 100
    countries["Share of deaths (%)"] = countries["total_fatalities"] / total_deaths * 100
    long = countries.melt(id_vars="country_name", value_vars=["Share of landslides (%)", "Share of deaths (%)"],
                          var_name="Measure", value_name="%")
    fig = px.bar(long, x="country_name", y="%", color="Measure", barmode="group",
                 color_discrete_sequence=[BLUE, RED], labels={"country_name": ""},
                 title="Share of recorded landslides vs share of deaths, top 12 countries")
    st.plotly_chart(tidy(fig, 420), width="stretch")

    # Finding 2
    st.subheader("2. More records after 2006 means more reporting, not more landslides")
    years = cat.dropna(subset=["date"]).groupby(cat["date"].dt.year).size().reset_index(name="Landslides")
    years.columns = ["Year", "Landslides"]
    fig = px.bar(years, x="Year", y="Landslides", color_discrete_sequence=[BLUE],
                 title="Recorded landslides per year")
    fig.add_vline(x=2006.5, line_dash="dash", line_color=GREY)
    fig.add_annotation(x=2006.5, y=years["Landslides"].max(), text="reporting jumps (late 2006)",
                       showarrow=False, xanchor="right", font=dict(color="#475569"))
    st.plotly_chart(tidy(fig), width="stretch")
    st.caption(
        f"A changepoint test finds the jump on {m['effective_window']['pettitt_changepoint']['changepoint_month']}. "
        f"{m['effective_window']['effective_window_share_pct']:.0f}% of records are from 2010-2017, so trends use only those years."
    )

    # Finding 3
    st.subheader("3. Outside the US, landslides peak in late July: the monsoon")
    dated = cat.dropna(subset=["date"]).copy()
    dated["Month"] = dated["date"].dt.month
    dated["Where"] = dated["country_name"].eq("United States").map({True: "United States", False: "Rest of the world"})
    months = dated.groupby(["Month", "Where"]).size().reset_index(name="Landslides")
    months["Month"] = months["Month"].map(lambda i: pd.Timestamp(2000, i, 1).strftime("%b"))
    fig = px.line(months, x="Month", y="Landslides", color="Where", markers=True,
                  color_discrete_sequence=[BLUE, GREY], title="Landslides by month")
    st.plotly_chart(tidy(fig), width="stretch")
    st.caption("Without the US, the busiest day of the year is around 29 July, when the South and Southeast Asian monsoon is strongest.")

    # Finding 4
    st.subheader("4. Rain causes most landslides; monsoons and cyclones are the most often deadly")
    trig = load_sql("02_trigger_and_fatality_impact.csv")
    trig = trig[trig["event_count"] >= 100].copy()
    trig["landslide_trigger"] = trig["landslide_trigger"].str.replace("_", " ")
    fig = go.Figure()
    fig.add_bar(x=trig["landslide_trigger"], y=trig["event_share_pct"], name="Share of landslides (%)", marker_color=BLUE)
    fig.add_bar(x=trig["landslide_trigger"], y=trig["lethality_rate_pct"], name="Share that killed someone (%)", marker_color=RED)
    fig.update_layout(barmode="group", title="Causes with at least 100 landslides: how common vs how often deadly")
    st.plotly_chart(tidy(fig), width="stretch")
    st.caption("Rarer causes such as mining (93 landslides) look even deadlier, but they are too few to compare fairly, "
               "so they are left out of this chart.")

    # Finding 5
    st.subheader("5. A model can flag which landslides are likely to be deadly")
    st.markdown(
        f"A **random forest** was trained on landslides up to 2015 and tested on {sev['test_samples']:,} landslides from "
        f"2016-2017 that it had never seen. It uses only facts known when a landslide is reported: cause, type, size, "
        f"setting, month, hemisphere and how exact the location is."
    )
    left, right = st.columns(2)
    scores = pd.DataFrame({
        "Model": ["Simple rule", "Logistic regression", "Random forest"],
        "ROC-AUC": [sev["heuristic_rule_baseline"]["roc_auc"], sev["logistic_regression"]["roc_auc"],
                    sev["random_forest_ensemble"]["roc_auc"]],
    })
    fig = px.bar(scores, x="Model", y="ROC-AUC", color="Model", color_discrete_sequence=[GREY, "#60a5fa", BLUE],
                 title="Score on 2016-2017 (0.5 = coin flip)", text_auto=".2f")
    fig.update_yaxes(range=[0.5, 1])
    fig.update_layout(showlegend=False)
    left.plotly_chart(tidy(fig), width="stretch")
    feats = pd.Series(sev["random_forest_ensemble"]["top_predictive_features"])
    feats.index = [i.replace("landslide_", "").replace("_", " ") for i in feats.index]
    fig = px.bar(feats[::-1], orientation="h", color_discrete_sequence=[BLUE],
                 title="What the model relies on most", labels={"value": "Importance", "index": ""})
    fig.update_layout(showlegend=False)
    right.plotly_chart(tidy(fig), width="stretch")
    st.caption(
        f"Guessing \"nobody dies\" every time is {sev['majority_class_baseline']['accuracy'] * 100:.0f}% accurate, because most "
        "landslides kill no one. That is why the score is ROC-AUC, not accuracy."
    )

    st.divider()
    st.subheader("Every landslide on the map")
    mapped = cat.dropna(subset=["latitude", "longitude"]).copy()
    mapped["Killed someone"] = mapped["fatality_count"].fillna(-1).map(
        lambda v: "unknown" if v < 0 else ("yes" if v > 0 else "no"))
    fig = px.scatter_geo(mapped, lat="latitude", lon="longitude", color="Killed someone",
                         color_discrete_map={"yes": RED, "no": BLUE, "unknown": GREY},
                         hover_name="location_description", hover_data={"event_date": True, "fatality_count": True,
                                                                        "latitude": False, "longitude": False},
                         opacity=0.55, projection="natural earth")
    fig.update_traces(marker=dict(size=4))
    st.plotly_chart(tidy(fig, 520), width="stretch")

    st.subheader("The deadliest landslides in the catalogue")
    top = load_sql("04_deadliest_events_ranking.csv").head(10)
    top["date"] = pd.to_datetime(top["parsed_date"], format="%m/%d/%Y %I:%M:%S %p").dt.date
    st.dataframe(top[["date", "country_name", "location_description", "landslide_trigger", "fatalities"]]
                 .rename(columns={"country_name": "country", "location_description": "place",
                                  "landslide_trigger": "cause", "fatalities": "deaths"}),
                 hide_index=True, width="stretch")

    st.divider()
    st.subheader("What I cleaned and checked first")
    dq = m["data_quality"]
    st.markdown(
        f"- **8 data checks** on every row: missing values, repeated rows, likely double reports, rough locations, missing deaths.\n"
        f"- **{dq['near_duplicates_flagged']:,} likely double reports** found (same date and spot), kept but flagged.\n"
        f"- **{dq['coarse_accuracy_count']:,} rows ({dq['coarse_accuracy_pct']:.1f}%)** are only accurate to 25 km or worse.\n"
        f"- **{m['spatial_assignment']['assignment_methods_breakdown']['point_in_polygon']:,} missing countries** filled in from the "
        f"coordinates. On rows where the country was already known, this was right "
        f"**{m['spatial_assignment']['validation_accuracy_score'] * 100:.1f}%** of the time.\n"
        f"- **{dq['fatality_null_count']:,} rows have no death count.** They are kept as unknown, not zero, because unknown is not the "
        "same as nobody died."
    )
    st.info("Want to try it on your own data? Open **Try your own data** in the menu.")


# ---------- page 2: upload ----------

def page_upload():
    with hero():
        tag("UPLOAD A CSV · NOTHING IS SAVED")
        st.title("Try it on your own data")
        st.markdown(
            "Upload a CSV of landslides and the site runs the same steps as the analysis: data checks, "
            "filling in missing countries from the coordinates, charts, and the death-risk model for every row. "
            "**Nothing you upload is saved.**"
        )
    with st.expander("What should the file look like?", expanded=False):
        st.markdown(
            f"**Needed:** `{'`, `'.join(REQUIRED)}`.\n\n"
            f"**Used when present:** `{'`, `'.join(OPTIONAL)}`.\n\n"
            f"Up to {MAX_ROWS:,} rows and 20 MB. Columns named like NASA's catalogue work as they are, and "
            "`date`, `lat`, `lon`, `country`, `deaths` are understood too."
        )
        st.download_button("Download a template CSV", template_csv(), "landslide_template.csv", "text/csv")

    c1, c2 = st.columns([3, 1])
    uploaded = c1.file_uploader("Upload a landslide CSV", type=["csv"])
    if c2.button("Use a sample file", help="1,000 rows from the NASA catalogue", width="stretch"):
        st.session_state["source"] = "sample"
    if uploaded is not None:
        st.session_state["source"] = "upload"

    source = st.session_state.get("source")
    if source is None:
        st.info("Upload a file, or press **Use a sample file** to see how it works.")
        return

    try:
        if source == "upload" and uploaded is not None:
            raw = read_upload(uploaded)
            label = uploaded.name
        else:
            with open(ROOT / "data" / "sample" / "landslides_sample.csv", "rb") as f:
                raw = read_upload(f)
            label = "sample from the NASA catalogue (1,000 rows)"
        with st.spinner("Checking and cleaning the data..."):
            data, report = clean(raw)
            data, filled = fill_countries(data, world())
            data["death_risk"] = predict_death_risk(death_model(), data)
            data["risk_level"] = data["death_risk"].map(risk_band)
    except UploadError as e:
        st.error(str(e))
        return
    except Exception as e:  # noqa: BLE001 - never show a stack trace to visitors
        st.error(f"Something went wrong while reading this file ({type(e).__name__}). "
                 "Please check it matches the template and try again.")
        return

    st.success(f"Loaded **{label}**: {report.rows_in:,} rows in, {report.rows_out:,} usable rows.")

    st.subheader("1. Data checks")
    checks = pd.DataFrame([{"": "✅" if c.passed else "⚠️", "Check": c.name, "Rows affected": c.problems,
                            "What it means": "All good." if c.passed else c.detail} for c in report.checks])
    st.dataframe(checks, hide_index=True, width="stretch")
    if filled:
        st.markdown(f"**{filled:,} missing countries were filled in** from the coordinates.")
    for note in report.notes:
        st.caption(note)

    st.subheader("2. What's in your data")
    has_deaths = "fatality_count" in data.columns and data["fatality_count"].notna().any()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Landslides", f"{len(data):,}")
    k2.metric("Countries", f"{data['country_name'].nunique():,}")
    k3.metric("Date range", f"{data['event_date'].min():%Y} to {data['event_date'].max():%Y}")
    if has_deaths:
        k4.metric("Total deaths reported", f"{int(data['fatality_count'].sum()):,}")
    else:
        k4.metric("Predicted high-risk landslides", f"{int((data['risk_level'] == 'high').sum()):,}")

    left, right = st.columns(2)
    by_year = data.groupby(data["event_date"].dt.year).size().reset_index(name="Landslides")
    by_year.columns = ["Year", "Landslides"]
    left.plotly_chart(tidy(px.bar(by_year, x="Year", y="Landslides", color_discrete_sequence=[BLUE],
                                  title="Landslides per year")), width="stretch")
    by_month = data.groupby(data["event_date"].dt.month).size().reindex(range(1, 13), fill_value=0)
    by_month.index = [pd.Timestamp(2000, i, 1).strftime("%b") for i in by_month.index]
    right.plotly_chart(tidy(px.line(by_month, markers=True, color_discrete_sequence=[BLUE],
                                    title="Landslides by month", labels={"index": "", "value": "Landslides"})
                            .update_layout(showlegend=False)), width="stretch")

    left, right = st.columns(2)
    agg = {"Landslides": ("event_date", "size")}
    if has_deaths:
        agg["Deaths"] = ("fatality_count", "sum")
    by_country = data.groupby("country_name").agg(**agg).sort_values("Landslides", ascending=False).head(10).reset_index()
    fig = px.bar(by_country, x="country_name", y=[c for c in ["Landslides", "Deaths"] if c in by_country],
                 barmode="group", color_discrete_sequence=[BLUE, RED], title="Top countries",
                 labels={"country_name": "", "value": "", "variable": ""})
    left.plotly_chart(tidy(fig), width="stretch")
    if "landslide_trigger" in data.columns:
        trig = data["landslide_trigger"].fillna("unknown").astype(str).str.lower().value_counts().head(8)
        right.plotly_chart(tidy(px.bar(trig, color_discrete_sequence=[BLUE], title="Top causes",
                                       labels={"index": "", "value": "Landslides"}).update_layout(showlegend=False)),
                           width="stretch")
    else:
        right.info("Add a `landslide_trigger` column to see the causes.")

    st.subheader("3. Predicted death risk for every landslide")
    bundle = death_model()
    st.markdown(
        f"The random forest from the analysis, trained on all {bundle['n_rows']:,} NASA landslides with a known death count, "
        "gives each row a chance that someone died. It only uses cause, type, size, setting, month, hemisphere and "
        "location accuracy, so columns you don't have count as *unknown* and the guess gets less sharp."
    )
    fig = px.scatter_geo(data, lat="latitude", lon="longitude", color="risk_level",
                         color_discrete_map={"high": RED, "medium": "#f59e0b", "low": BLUE},
                         category_orders={"risk_level": ["high", "medium", "low"]},
                         hover_name="country_name", hover_data={"death_risk": ":.2f", "latitude": False, "longitude": False},
                         projection="natural earth", title="Risk level: high (50%+), medium (20-50%), low (under 20%)")
    fig.update_traces(marker=dict(size=6, opacity=0.7))
    fig.update_geos(fitbounds=False, lataxis_range=[-60, 85])
    st.plotly_chart(tidy(fig, 480), width="stretch")

    if has_deaths:
        known = data.dropna(subset=["fatality_count"])
        truth = (known["fatality_count"] > 0).astype(int)
        if truth.nunique() == 2 and len(known) >= 20:
            auc = roc_auc_score(truth, known["death_risk"])
            msg = (f"On the {len(known):,} rows of your file that have a death count, the model scores "
                   f"**ROC-AUC {auc:.2f}** (0.5 = coin flip, 1.0 = perfect).")
            if source == "sample":
                msg += (" These sample rows were part of the data the model learned from, so this is not a fair "
                        "test. The fair score, on years the model never saw, is 0.84.")
            st.markdown(msg)

    names = {"event_date": "date", "country_name": "country", "location_description": "place",
             "landslide_trigger": "cause", "landslide_size": "size", "fatality_count": "deaths",
             "death_risk": "death_risk", "risk_level": "risk level"}
    top = data.sort_values("death_risk", ascending=False).head(15)
    top = top[[c for c in names if c in top.columns]].rename(columns=names)
    top["date"] = top["date"].dt.date
    st.markdown("**Highest predicted risk**")
    st.dataframe(top, hide_index=True, width="stretch",
                 column_config={"death_risk": st.column_config.ProgressColumn("death risk", min_value=0, max_value=1,
                                                                               format="%.2f")})

    out = data.copy()
    out["event_date"] = out["event_date"].dt.strftime("%Y-%m-%d")
    st.download_button("Download the cleaned file with predictions", out.to_csv(index=False),
                       "landslides_cleaned_with_risk.csv", "text/csv", type="primary")


# ---------- page 3: how it was done ----------

def page_method():
    m = load_metrics()
    sev = m["severity_prediction_model"]
    with hero():
        tag("METHOD · ONE COMMAND REBUILDS EVERYTHING")
        st.title("How it was done")
        st.markdown(
            "Everything on this site comes from the code in the "
            f"[GitHub repo]({GITHUB}). One command (`python run_all.py`) rebuilds every number, chart and notebook, "
            "and runs the tests."
        )
    st.subheader("Steps")
    st.markdown(
        "1. **Load** NASA's Global Landslide Catalog (11,033 rows, public domain).\n"
        "2. **Check the data** with 8 rules and write a data quality report.\n"
        "3. **Fill in missing countries** by checking which country's border each point falls inside (Natural Earth borders).\n"
        "4. **Flip the seasons** for the southern half of the world, so 'summer' means summer everywhere.\n"
        "5. **Build a SQLite database** and run 5 SQL reports (per year, by cause, by country, deadliest, who reports most).\n"
        "6. **Run statistics**: when reporting changed (Pettitt test), whether there is a season (chi-square and Rayleigh tests), "
        "whether rain landslides are deadlier (Mann-Whitney test), how uneven countries are (Gini).\n"
        "7. **Train the death-risk model** and compare it with simple baselines.\n"
        "8. **Build the dashboards**: this site, an HTML dashboard, two maps and a Power BI file."
    )
    st.subheader("The model")
    st.markdown(
        f"- **What it predicts:** did this landslide kill anyone? (yes / no)\n"
        f"- **Model:** random forest (scikit-learn, 100 trees, at most 8 levels deep). Logistic regression is trained alongside to compare.\n"
        f"- **Inputs:** cause, type, size, setting, location accuracy, month, hemisphere. Text columns are one-hot encoded.\n"
        f"- **Fair test:** trained on {sev['train_samples']:,} landslides up to 2015, tested on {sev['test_samples']:,} from 2016-2017.\n"
        f"- **Left out:** {sev['rows_dropped_missing_fatality_count']:,} rows with no death count (unknown is not zero).\n"
        f"- **Scores (ROC-AUC):** random forest {sev['random_forest_ensemble']['roc_auc']:.2f}, logistic regression "
        f"{sev['logistic_regression']['roc_auc']:.2f}, simple rule {sev['heuristic_rule_baseline']['roc_auc']:.2f}."
    )
    st.subheader("Limits")
    st.markdown(
        "- The catalogue is built from news and agency reports, so quiet, remote landslides are often missing.\n"
        "- About a quarter of the locations are only accurate to 25 km or worse.\n"
        "- The model was tested on two years (2016-2017); its score could shift on other years.\n"
        "- The model shows what predicts a deadly report, not what causes deaths."
    )
    st.subheader("Links")
    st.markdown(
        f"- Code and notebooks: [{GITHUB.replace('https://', '')}]({GITHUB})\n"
        f"- My separate research project on landslide risk maps (IED-GCN): [{RESEARCH_GITHUB.replace('https://', '')}]({RESEARCH_GITHUB})\n"
        "- Data: [NASA Global Landslide Catalog](https://data.nasa.gov/Earth-Science/Global-Landslide-Catalog-Export/h9d8-neg4) (public domain)"
    )
