"""Cached BigQuery loaders for the risk monitor."""

from __future__ import annotations

import json
import sys
from typing import Optional

import pandas as pd
import streamlit as st

from risk_monitor.config import (
    CACHE_TTL_SEC,
    COUNTRY_LABELS,
    INGESTION_DATASET,
    LOCAL_TEXTS_DIR,
    PROJECT_ID,
    REGIONS_DATASET,
    REGIONS_TABLE,
    RISK_DATASET,
    ROOT,
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.bq_utils import load_from_bigquery


def _project_id() -> str:
    if PROJECT_ID:
        return PROJECT_ID
    with open(ROOT / "config" / "service_account.json") as f:
        return json.load(f)["project_id"]


def _sql_str(s: str) -> str:
    return s.replace("\\", "\\\\").replace("'", "\\'")


def _query(sql: str) -> pd.DataFrame:
    df = load_from_bigquery(sql, project_id=_project_id())
    if df is None:
        return pd.DataFrame()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


@st.cache_data(ttl=CACHE_TTL_SEC, show_spinner=False)
def load_regions() -> pd.DataFrame:
    df = _query(f"""
    SELECT
      region,
      COALESCE(display_name, REPLACE(region, '_', ' ')) AS name,
      COALESCE(country, parent_region) AS country,
      COALESCE(centroid_lat, (lat_min + lat_max) / 2) AS lat,
      COALESCE(centroid_lon, (lon_min + lon_max) / 2) AS lon
    FROM `{_project_id()}.{REGIONS_DATASET}.{REGIONS_TABLE}`
    ORDER BY country, name
    """)
    if not df.empty:
        df["country"] = df["country"].replace(COUNTRY_LABELS)
    return df


@st.cache_data(ttl=CACHE_TTL_SEC, show_spinner=False)
def load_scores() -> pd.DataFrame:
    """Every score ever written: one row per date, region and hazard."""
    return _query(f"""
    SELECT date, region, disaster_type AS hazard, MAX(risk_score) AS score
    FROM `{_project_id()}.{RISK_DATASET}.daily_evaluation`
    GROUP BY 1, 2, 3
    ORDER BY 1, 2, 3
    """)


@st.cache_data(ttl=CACHE_TTL_SEC, show_spinner=False)
def load_explanations(eval_date: str) -> pd.DataFrame:
    """Newest LLM text per elevated score on one date, from BigQuery or the texts kept in the repo."""
    stored = _query(f"""
    SELECT region, disaster_type, recent_weather_interpretation, forecast_weather_interpretation, created_at
    FROM `{_project_id()}.{RISK_DATASET}.weather_outlook`
    WHERE date = DATE('{eval_date}')
    """)
    local = LOCAL_TEXTS_DIR / f"weather_outlook_{eval_date}.csv"  # BigQuery is read-only while billing is off
    if local.exists():
        stored = pd.concat([stored, pd.read_csv(local, parse_dates=["created_at"])])
    return (
        stored.sort_values("created_at")
        .drop_duplicates(["region", "disaster_type"], keep="last")
        .rename(columns={
            "disaster_type": "hazard",
            "recent_weather_interpretation": "recent",
            "forecast_weather_interpretation": "ahead",
        })[["region", "hazard", "recent", "ahead"]]
    )


@st.cache_data(ttl=CACHE_TTL_SEC, show_spinner=False)
def load_region_weather(region: str, start: str) -> pd.DataFrame:
    """Daily observations for one region, from Open-Meteo and VIIRS."""
    pid = _project_id()
    r = _sql_str(region)
    return _query(f"""
    WITH weather AS (
      SELECT
        date,
        ANY_VALUE(precipitation_sum) AS rain_mm,
        ANY_VALUE(temperature_2m_max) AS temp_max_c,
        MAX(river_discharge) AS river_m3s
      FROM `{pid}.{INGESTION_DATASET}.openmeteo_weather`
      WHERE region_name = '{r}' AND date >= DATE('{start}')
      GROUP BY 1
    ),
    fires AS (
      SELECT DATE(date) AS date, MAX(IF(region = '{r}', hotspot_count, NULL)) AS hotspots
      FROM `{pid}.{INGESTION_DATASET}.viirs`
      WHERE DATE(date) >= DATE('{start}')
      GROUP BY 1
      HAVING SUM(hotspot_count) > 0 -- failed VIIRS downloads were stored as zeros for every region
    )
    SELECT date, rain_mm, temp_max_c, river_m3s, hotspots
    FROM weather
    FULL JOIN fires USING (date)
    ORDER BY date
    """)


def latest_full_date(scores: pd.DataFrame) -> Optional[pd.Timestamp]:
    """Latest date on which every region was scored (some runs covered only part of them)."""
    dates = full_dates(scores)
    return dates[-1] if dates else None


def full_dates(scores: pd.DataFrame) -> list:
    if scores.empty:
        return []
    covered = scores.groupby("date")["region"].nunique()
    return sorted(covered[covered == covered.max()].index)
