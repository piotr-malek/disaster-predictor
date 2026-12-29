"""
Disaster risk monitor: single-page Streamlit app.

Run from the repository root::

  streamlit run risk_monitor/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
import streamlit as st

from risk_monitor import components as ui
from risk_monitor.bq_loaders import (
    full_dates,
    latest_full_date,
    load_explanations,
    load_region_weather,
    load_regions,
    load_scores,
)
from risk_monitor.config import ELEVATED, HAZARD_HEX, HAZARDS, REPO_URL, VALIDATION_RESULTS
from risk_monitor.heuristics import as_sentence, lead_hazard, nearest_region, rank_regions

EXPERIMENTAL = ("flood", "landslide")
MODEL_NOTES = {
    "fire": "Reliable at spotting current fire activity: satellite hotspots are both an input and the label.",
    "drought": "Reproduces a rule-based definition built from rain, soil moisture and vegetation.",
    "flood": "Weak: recorded floods are rare, so treat the scores as experimental.",
    "landslide": "Only slightly better than chance, because recorded landslides are very rare.",
}
STEPS = [
    ("1. Collect", "Airflow pulls ERA5-Land, VIIRS, Landsat and Open-Meteo data in 20 parallel tasks."),
    ("2. Store", "BigQuery holds the daily weather, climate history and traits of every region."),
    ("3. Score", "Four Random Forest models rate each hazard from none to high for every region."),
    ("4. Explain", "A local LLM (Qwen3 14B on Ollama) describes the data behind each elevated score."),
    ("5. Show", "This Streamlit page puts the scores, explanations and weather in one place."),
]


def scores_on(scores: pd.DataFrame, date: pd.Timestamp) -> dict:
    wide = scores[scores["date"] == date].pivot(index="region", columns="hazard", values="score").fillna(0).astype(int)
    return wide.to_dict("index")


st.set_page_config(page_title="Disaster risk monitor", page_icon="🌍", layout="wide")
ui.html(ui.CSS)

with st.spinner("Loading the latest scores"):
    regions = load_regions()
    scores = load_scores()
latest = latest_full_date(scores)
if regions.empty or latest is None:
    st.error("No regions or scores found in BigQuery.")
    st.stop()

dates = full_dates(scores)
now = scores_on(scores, latest)
before = scores_on(scores, dates[-2]) if len(dates) > 1 else {}
region_info = regions.set_index("region").to_dict("index")
explanations = {
    (r.region, r.hazard): {"recent": as_sentence(r.recent), "ahead": as_sentence(r.ahead)}
    for r in load_explanations(f"{latest:%Y-%m-%d}").itertuples()
}

ui.header(latest, len(regions), regions["country"].nunique())

elevated = scores[scores["date"].isin(dates)].assign(elevated=lambda d: d["score"] >= ELEVATED)
trends = elevated.pivot_table(index="date", columns="hazard", values="elevated", aggfunc="sum").astype(int)
ui.html(
    f'<div class="rm-small" style="margin-top:.6rem">Regions at medium or high risk, and how that count moved over '
    f"{len(dates)} assessments since {ui.day(dates[0])}</div>"
)
for column, hazard in zip(st.columns(4), HAZARDS):
    with column:
        ui.hazard_card(hazard, trends[hazard], sum(s.get(hazard) == 3 for s in now.values()), hazard in EXPERIMENTAL)

if "region" not in st.session_state:
    st.session_state.region = (rank_regions(now) or list(region_info))[0]
click = (st.session_state.get("risk_map") or {}).get("last_object_clicked")
if click and click != st.session_state.get("handled_click"):
    st.session_state.handled_click = click
    st.session_state.region = nearest_region(click["lat"], click["lng"], regions.to_dict("records"))

map_column, region_column = st.columns([1.9, 1], gap="medium")
with map_column:
    choice = st.segmented_control(
        "Hazard", ["All hazards"] + [h.title() for h in HAZARDS], default="All hazards", label_visibility="collapsed", key="hazard"
    )
    hazard = choice.lower() if choice and choice != "All hazards" else None
with region_column:
    region = st.selectbox(
        "Region",
        list(region_info),
        format_func=lambda r: f"{region_info[r]['name']}, {region_info[r]['country']}",
        label_visibility="collapsed",
        key="region",
    )
    ui.region_panel(
        region_info[region]["name"],
        region_info[region]["country"],
        now.get(region, {}),
        before.get(region, {}),
        {h: explanations[(region, h)] for h in HAZARDS if (region, h) in explanations},
        latest,
    )
with map_column:
    with st.container(key="map"):
        ui.risk_map(regions, now, hazard, region, height=470)
    ui.map_legend(hazard)

ranked = rank_regions(now, hazard)
ui.heading(
    f"Highest {hazard + ' ' if hazard else ''}risk on {ui.day(latest)}",
    f"{len(ranked)} of {len(regions)} regions have an elevated {hazard + ' ' if hazard else ''}score. The most severe come first.",
)
table_rows = [
    {**region_info[r], "scores": now[r], "text": explanations.get((r, hazard or lead_hazard(now[r])), {}).get("recent", "")}
    for r in ranked
]
if table_rows:
    ui.risk_table(table_rows[:6])
    with st.expander("Show all elevated regions"):
        st.dataframe(
            pd.DataFrame([{"Region": r["name"], "Country": r["country"], **{h.title(): r["scores"].get(h, 0) for h in HAZARDS}, "What the data showed": r["text"]} for r in table_rows]),
            hide_index=True,
            width="stretch",
        )

ui.heading(f"Behind the scores: {region_info[region]['name']}", "Daily observations around the latest assessment. Gaps are days with no data.")
weather = load_region_weather(region, f"{latest - pd.Timedelta(days=30):%Y-%m-%d}")
with st.container(border=True, key="charts"):
    ui.history_chart(scores[(scores["region"] == region) & scores["date"].isin(dates)])
    if not weather.empty:
        charts = [
            ("rain_mm", "Rain", "mm per day", HAZARD_HEX["flood"], True),
            ("river_m3s", "River flow", "m³/s", HAZARD_HEX["flood"], False),
            ("temp_max_c", "Highest temperature", "°C", HAZARD_HEX["fire"], False),
            ("hotspots", "Fire hotspots seen by satellite", "per day", HAZARD_HEX["fire"], True),
        ]
        for pair in (charts[:2], charts[2:]):
            for column, (field, title, unit, color, bars) in zip(st.columns(2, gap="large"), pair):
                with column:
                    ui.weather_chart(weather, field, title, unit, color, latest, bars)

ui.heading("How it works", f"{len(scores):,} scores produced since {ui.day(scores['date'].min())} {scores['date'].min().year}.")
ui.pipeline_steps(STEPS)

ui.heading("How good the models are", "Tested on regions the models never saw in training. 0.5 is a coin flip, 1.0 is perfect.")
validation = json.loads(VALIDATION_RESULTS.read_text())["by_hazard"]
ui.model_table(
    [{"hazard": h, "auc": validation[h]["roc_auc"], "note": MODEL_NOTES[h]} for h in sorted(HAZARDS, key=lambda h: -validation[h]["roc_auc"])]
)
ui.html(f'<p class="rm-small" style="margin-top:1rem">Code and full results: <a href="{REPO_URL}">{REPO_URL.removeprefix("https://")}</a></p>')
