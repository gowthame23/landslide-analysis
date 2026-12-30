# Landslide Risk Analysis

A data analysis of NASA's global landslide records (11,033 real events, 1988 to 2017). Where do landslides happen, when, what triggers them, which ones turn deadly, and how good is the data?

The main finding: the countries with the most *recorded* landslides are not the deadliest. The US has 33% of the records but 0.3% of the deaths; India has 14% of the records and 23% of the deaths.

My separate research project on landslide risk maps (IED-GCN) is in its own repo: [gowthame23/IED-GCN](https://github.com/gowthame23/IED-GCN).

The full method details are in [docs/METHODS.md](docs/METHODS.md).

## Website

**Live site:** https://landslide-analysis-gowtham.streamlit.app (no login)

- **Findings:** the main results with charts, a map of every landslide, and what was cleaned first.
- **Try your own data:** upload a landslide CSV (or press *Use a sample file*). The site runs the same data checks, fills in missing countries from the coordinates, draws charts, and gives every row a death-risk score from the random forest. You can download the cleaned file. Nothing you upload is saved.
- **How it was done:** the steps, the model and the limits.

The site is in `app/` (Streamlit). Run it on your computer with `streamlit run app/streamlit_app.py`; it opens in your browser.

## Screenshots

The dashboards open straight from your computer: `dashboard/index.html` and the two map files next to it.

| Overview | Reporting bias | Death-risk model |
| :---: | :---: | :---: |
| ![Overview](docs/screenshots/dashboard_overview.png) | ![Reporting bias](docs/screenshots/reporting_bias_gini.png) | ![Death-risk model](docs/screenshots/death_risk_model.png) |

## What it does

- **Checks data quality** with 8 rules. It found 307 near-duplicate records and 2,849 events with only a rough location.
- **Fills in missing countries** (1,527 of them) by checking which country's border each point falls inside. Tested on rows where the country was known, this was right 99.7% of the time.
- **Runs statistics:** season patterns (with seasons flipped for the southern half of the world), when the reporting changed over time, and which triggers are deadliest.
- **Builds a small SQL database** with 5 SQL reports.
- **Makes dashboards:** an HTML dashboard, two maps, and a Power BI report.
- **Predicts which landslides are deadly** with a random forest, trained on earlier years and tested on later ones.

## How it's built

| Part | Tools |
| --- | --- |
| Data and stats | Python, pandas, NumPy, SciPy |
| Maps | GeoPandas, Shapely, Folium |
| Models | scikit-learn (random forest, logistic regression) |
| Database | SQLite and SQL |
| Dashboards | Plotly, Power BI |
| Tests | pytest |

```mermaid
flowchart LR
    Raw["NASA data"] --> Clean["Clean and check"]
    Clean --> DB["SQLite"]
    DB --> Stats["SQL and statistics"]
    DB --> Models["Models"]
    Stats --> Dash["Dashboards"]
    Models --> Dash
```

A few choices worth explaining:

- **Test on later years, not a random sample.** The death model is trained on events up to 2015 and tested on 2016 to 2017, so it is scored on years it has never seen.
- **Use only what is known at report time.** The model's inputs are trigger, type, size, setting, month, hemisphere and location accuracy, nothing learned after the event.
- **Compare against simple baselines.** A model only counts if it beats a hand-written rule and the "nobody dies" guess.
- **Check when reporting changed before reading trends.** The records jump in late 2006 because reporting changed, not because the climate did. Trend results use 2010 to 2017 only.
- **"Unknown deaths" is not "zero deaths".** Missing death counts are kept apart from real zeros.

## What I found

Each result comes with its catch:

- **The data is very uneven.** The US has 33% of the recorded events but only 0.3% of the deaths. India has 14% of the events and 23% of the deaths. *Catch:* this shows who records landslides (US road agencies log a lot), not only where they happen.
- **Landslides peak in late July** outside the US, in the monsoon season. *Catch:* about a quarter of the locations are rough.
- **Deadly events can be predicted for future years.** Trained on data up to 2015 and tested on 2016 to 2017, a random forest scored ROC-AUC 0.84, against 0.57 for a simple rule. *Catch:* events with no death count were left out.
- **Rain-triggered landslides kill more on average** (3.2 vs 1.2 deaths), but the effect is small. A few disasters, like Kedarnath in 2013, pull the averages up.

## More detail

- [All findings, with numbers](reports/FINDINGS.md)
- [What each model score means](reports/METRICS.md)
- [How each step works](docs/METHODS.md)
- [Data quality report](reports/DATA_QUALITY_REPORT.md)
- [What each column means](data/data_dictionary.md)
- [Opening the Power BI report](dashboard/POWERBI_BUILD_GUIDE.md)

## Run it

You need Python 3.12.

```powershell
py -3.12 -m venv ..\landslide-venv
..\landslide-venv\Scripts\Activate.ps1
pip install -r requirements-analytics.txt
python run_all.py --site
```

`run_all.py` runs everything: cleaning, the database, statistics, models, dashboards, notebooks and the tests. With `--site` it then opens the website in your browser (leave it out to only run the analysis). Last run: it finished with no errors, and all 16 tests passed (8 for the analysis, 8 for the website).

## Data and credit

- **Landslide events:** NASA Global Landslide Catalog. This is real data, and public domain. See [data/SOURCE.md](data/SOURCE.md).
- **Map borders and earthquakes:** Natural Earth and USGS (both public domain).

## Timeline

- **Late Nov to Dec 2026:** the NASA data analysis, database and dashboards. I first pushed it on 28 Dec 2026 inside my IED-GCN repo, split into commits by topic.
- **30 Dec 2026:** moved into this repo of its own, so the analysis and the research are no longer mixed. The earlier commit history stays in the IED-GCN repo.
