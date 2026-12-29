# Disaster Predictor

Scores the risk of flood, fire, drought and landslide for 250 regions in 18 countries, from satellite and weather data. A dashboard shows where risk is elevated and explains each case in two plain sentences: recent conditions and the week ahead.

![Dashboard: a world map coloured by each region's highest risk, a list of the most at-risk regions, and the scores, explanations and weather for Katima Mulilo in Namibia](docs/dashboard.png)

*Real output from the latest full run (21 June 2026).*

## How it works

```mermaid
flowchart LR
    subgraph sources[Sources]
        era5[ERA5-Land<br/>temperature, rain,<br/>soil moisture]
        viirs[VIIRS<br/>fire hotspots]
        landsat[Landsat<br/>vegetation index]
        om[Open-Meteo<br/>7-day forecast,<br/>GloFAS river discharge]
    end

    subgraph airflow[Airflow on Astronomer, Docker]
        ingest[daily_ingestion<br/>20 parallel chunk tasks]
        assess[risk_assessment<br/>4 Random Forest models]
        interpret[risk_interpretation<br/>local LLM via Ollama]
    end

    bq[(BigQuery)]
    app[Streamlit dashboard]

    sources --> ingest
    ingest -- Airflow Dataset --> assess
    assess --> interpret
    ingest <--> bq
    assess <--> bq
    interpret <--> bq
    bq --> app
```

1. **`daily_ingestion`** pulls each source in five parallel chunks and loads it into BigQuery.
2. **`risk_assessment`** starts when ingestion publishes its Airflow Dataset. It builds the features, scores every region from 0 (no risk) to 3 (high) for each hazard, and skips what is already scored, so a rerun is safe.
3. **`risk_interpretation`** sends elevated scores (2 and 3), with the weather behind them, to a local LLM that writes the explanation. The LLM never sets the score.

The DAGs have no schedule: I start a run when I want fresh scores.

## Models

There is one Random Forest per hazard, trained on 0.8 to 1.4 million rows (one region on one day). The longest history goes back to 1981. Inputs combine daily weather, rolling totals and dozens of fixed traits of each region, such as slope, soil, land cover and distance to water.

The models train on 80% of the regions and are tested on the rest, so the results show how well they carry over to places they have not seen. Half of the test rows set the alert thresholds, and the other half gives these results:

| Hazard | ROC AUC (any risk vs none) | F1, medium risk | F1, high risk | Where the training labels come from |
|---|---|---|---|---|
| Fire | 0.89 | 0.75 | 1.00 | VIIRS hotspots on the day or up to 5 days either side |
| Drought | 0.86 | 0.60 | 0.63 | Rainfall index, soil moisture and vegetation thresholds |
| Flood | 0.66 | 0.16 | 0.30 | Recorded flood events, plus unusually high river discharge |
| Landslide | 0.57 | 0.17 | n/a | Recorded landslides, plus extreme 30-day rain and discharge |

### How to read these numbers

- **Fire's 1.00 is not a forecast.** "High" means a hotspot was seen that day, and the hotspot count is also an input, so the model only confirms what the satellite saw. The medium level is the more meaningful test.
- **Drought labels are rules** over data the model also sees. The score shows how well it reproduces that definition.
- **Flood and landslide are weak.** Recorded events are rare, and for landslides the model is only slightly better than chance. Treat both as experimental.

- **Nothing here tests later dates.** The split was meant to be by time, but rows are sorted by region first, so it separates regions instead. The code and results file still call it chronological. A split by date is the first thing to fix before retraining.

Full results are in [`models/validation_results_v1_3.json`](models/validation_results_v1_3.json).

## Repository layout

| Folder | Contents |
|---|---|
| `airflow/` | The three DAGs, the ingestion code and the Docker setup |
| `utils/` | Clients for each data source, BigQuery and Earth Engine helpers |
| `ml_training/` | Labels, feature engineering, training and validation |
| `risk_assessment/` | Daily scoring and the LLM explanations |
| `risk_monitor/` | The Streamlit dashboard and its tests |
| `templates/` | One-off jobs: climate history and region setup |
| `models/` | Model metadata and validation results |

## Running it

This is a portfolio project, not a package. The trained models (0.4 to 1.1 GB each) and the BigQuery tables are not in the repo, so a full run means building the climate history and training the models first.

You need Python 3, Docker, the [Astro CLI](https://www.astronomer.io/docs/astro/cli/install-cli), [Ollama](https://ollama.com), and a Google Cloud service account with BigQuery and Earth Engine access.

```bash
pip install -r requirements.txt
# config/service_account.json    your service account key
# .env                           PROJECT_ID=<your Google Cloud project>

cd airflow
make sync          # copies the shared modules into the Airflow build
astro dev start    # Airflow at http://localhost:8080

cd ..
streamlit run risk_monitor/app.py
```

## Built with

Python, Airflow (Astronomer), BigQuery, Google Earth Engine, scikit-learn, Ollama, Streamlit, Docker
