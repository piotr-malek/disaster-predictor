"""HTML, map and chart pieces of the dashboard."""

from __future__ import annotations

from html import escape
from typing import Dict, List, Optional

import altair as alt
import folium
import pandas as pd
import streamlit as st
from branca.element import MacroElement
from jinja2 import Template
from streamlit_folium import st_folium

from risk_monitor.config import CALM_HEX, ELEVATED, HAZARD_HEX, HAZARDS, RISK_LABELS
from risk_monitor.heuristics import change_label, lead_hazard

INK, MUTED, GRID = "#1a1d23", "#5d6673", "#e8eaee"

CSS = """
<style>
.block-container {max-width: 1400px; padding: 2.2rem 2.5rem 3rem;}
[data-testid="stMarkdownContainer"]:has(> [class^="rm-"], > h2.rm-h2) {margin-bottom: 0;}
.st-key-charts {background: #fff;}
.st-key-map iframe {border-radius: 12px; border: 1px solid #e3e6eb;}
.rm-head {display: flex; justify-content: space-between; align-items: flex-end; gap: 2rem;}
.rm-head h1 {font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em; padding: 0; margin: 0;}
.rm-head p {color: #5d6673; margin: .35rem 0 0; font-size: 1.02rem; max-width: 46rem;}
.rm-date {text-align: right; white-space: nowrap; color: #5d6673; font-size: .85rem;}
.rm-date b {display: block; color: #1a1d23; font-size: 1.15rem;}
.rm-card {background: #fff; border: 1px solid #e3e6eb; border-radius: 12px; padding: 1rem 1.15rem;}
.rm-dot {display: inline-block; width: .65rem; height: .65rem; border-radius: 50%; margin-right: .45rem;}
.rm-kpi-top {display: flex; justify-content: space-between; align-items: center; font-weight: 600;}
.rm-tag {font-size: .72rem; font-weight: 500; color: #5d6673; background: #f0f2f5; border-radius: 99px; padding: .1rem .55rem;}
.rm-kpi-row {display: flex; justify-content: space-between; align-items: flex-end; margin-top: .3rem;}
.rm-kpi-num {font-size: 2.3rem; font-weight: 700; line-height: 1.1; letter-spacing: -0.02em;}
.rm-small {color: #5d6673; font-size: .84rem; line-height: 1.4;}
.rm-legend {display: flex; flex-wrap: wrap; gap: .3rem 1.1rem; color: #5d6673; font-size: .84rem; align-items: center;}
.rm-region h3 {font-size: 1.35rem; font-weight: 700; padding: 0; margin: 0;}
.rm-meter-row {display: grid; grid-template-columns: 6.6rem 1fr 8.6rem; align-items: center; gap: .7rem; padding: .32rem 0; font-size: .92rem;}
.rm-meter {display: grid; grid-template-columns: repeat(3, 1fr); gap: 3px;}
.rm-meter i {height: 8px; border-radius: 3px; background: #e8eaee;}
.rm-why {border-top: 1px solid #e8eaee; margin-top: .75rem; padding-top: .7rem; font-size: .93rem; line-height: 1.45;}
.rm-why b {display: block; margin-bottom: .15rem;}
.rm-table {width: 100%; border-collapse: collapse; font-size: .92rem; margin: 0 !important;}
.rm-table thead tr {border-top: 0 !important;}
.rm-table th {text-align: left; color: #5d6673; font-weight: 500; font-size: .82rem; padding: .3rem .8rem .5rem 0; border: 0 !important; border-bottom: 1px solid #e3e6eb !important;}
.rm-table td {padding: .6rem .8rem .6rem 0; border: 0; border-bottom: 1px solid #eff1f4; vertical-align: top; line-height: 1.4;}
.rm-table tr:last-child td {border-bottom: 0;}
.rm-pill {white-space: nowrap; margin-right: .9rem;}
.rm-steps {display: grid; grid-template-columns: repeat(5, 1fr); gap: .8rem;}
.rm-steps b {display: block; margin-bottom: .2rem;}
.rm-bar {position: relative; height: 8px; background: #e8eaee; border-radius: 4px; width: 9rem; margin-top: .45rem;}
.rm-bar i {position: absolute; inset: 0 auto 0 0; border-radius: 4px; background: #465063;}
h2.rm-h2 {font-size: 1.25rem; font-weight: 700; padding: 0; margin: 1.3rem 0 .1rem;}
@media (max-width: 900px) {.rm-steps {grid-template-columns: 1fr;} .rm-head {display: block;} .rm-date {text-align: left; margin-top: .6rem;}}
</style>
"""


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def heading(text: str, note: str = "") -> None:
    html(f'<h2 class="rm-h2">{escape(text)}</h2><div class="rm-small">{escape(note)}</div>')


def day(ts: pd.Timestamp) -> str:
    return f"{ts.day} {ts:%B}"


def dot(hazard: Optional[str]) -> str:
    return f'<span class="rm-dot" style="background:{HAZARD_HEX.get(hazard, CALM_HEX)}"></span>'


def header(latest: pd.Timestamp, n_regions: int, n_countries: int) -> None:
    html(
        '<div class="rm-head"><div><h1>Disaster risk monitor</h1>'
        f"<p>Flood, fire, drought and landslide risk for {n_regions} regions in {n_countries} countries. "
        "Machine learning models score satellite and weather data, and a local LLM explains each elevated score.</p></div>"
        f'<div class="rm-date">Latest scores<b>{day(latest)} {latest.year}</b></div></div>'
    )


def sparkline(series: pd.Series, color: str, width: int = 132, height: int = 40) -> str:
    """One point per assessment, evenly spaced."""
    step, top = (width - 10) / max(len(series) - 1, 1), max(series.max(), 1)
    pts = [f"{4 + i * step:.1f},{height - 5 - v / top * (height - 11):.1f}" for i, v in enumerate(series)]
    x, y = pts[-1].split(",")
    label = f"{day(series.index[0])} to {day(series.index[-1])}: between {series.min()} and {series.max()} regions"
    return (
        f'<svg width="{width}" height="{height}" role="img" aria-label="{label}"><title>{label}</title>'
        f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        f'<circle cx="{x}" cy="{y}" r="4" fill="{color}" stroke="#fff" stroke-width="1.5"/></svg>'
    )


def hazard_card(hazard: str, trend: pd.Series, n_high: int, experimental: bool) -> None:
    now = int(trend.iloc[-1])
    delta = now - int(trend.iloc[-2]) if len(trend) > 1 else 0
    since = (f"{delta:+d}".replace("-", "\u2212") if delta else "no change") + f" since {day(trend.index[-2])}"
    tag = '<span class="rm-tag">experimental model</span>' if experimental else ""
    html(
        f'<div class="rm-card"><div class="rm-kpi-top"><span>{dot(hazard)}{hazard.title()}</span>{tag}</div>'
        f'<div class="rm-kpi-row"><div class="rm-kpi-num">{now}</div>{sparkline(trend, HAZARD_HEX[hazard])}</div>'
        f'<div class="rm-small">{n_high} high, {now - n_high} medium · {since}</div></div>'
    )


def _mute_tiles(m: folium.Map) -> None:
    """Grey out the OpenStreetMap tiles so the risk colours carry the map."""
    mute = MacroElement()
    mute._template = Template(
        "{% macro script(this, kwargs) %}"
        "{{ this._parent.get_name() }}.getPane('tilePane').style.filter = 'grayscale(0.75) brightness(1.12) contrast(0.8)';"
        "{% endmacro %}"
    )
    m.add_child(mute)


def risk_map(regions: pd.DataFrame, scores: Dict[str, Dict[str, int]], hazard: Optional[str], selected: str, height: int):
    m = folium.Map(location=[10, 8], zoom_start=2, min_zoom=2, tiles="OpenStreetMap", world_copy_jump=True)
    _mute_tiles(m)
    group = folium.FeatureGroup(name="risk")
    marks = []
    for row in regions.itertuples():
        s = scores.get(row.region, {})
        shown = hazard if hazard and s.get(hazard, 0) >= ELEVATED else None if hazard else lead_hazard(s)
        marks.append((s.get(shown, 0) if shown else 0, row, s, shown))
    for score, row, s, shown in sorted(marks, key=lambda mark: (mark[1].region == selected, mark[0])):
        levels = "".join(f"<br>{h.title()}: {RISK_LABELS[s.get(h, 0)].lower()}" for h in HAZARDS)
        is_selected = row.region == selected
        folium.CircleMarker(
            [row.lat, row.lon],
            radius={0: 3, 2: 5.5, 3: 8}[score] + (2 if is_selected else 0),
            color=INK if is_selected else "#ffffff",
            weight=2.5 if is_selected else 1.2 if shown else 0.6,
            fill=True,
            fill_color=HAZARD_HEX.get(shown, CALM_HEX),
            fill_opacity=0.92 if shown else 0.7,
            tooltip=f"<b>{escape(row.name)}</b>, {escape(row.country)}{levels}",
        ).add_to(group)
    return st_folium(
        m,
        feature_group_to_add=group,
        height=height,
        use_container_width=True,
        returned_objects=["last_object_clicked"],
        key="risk_map",
    )


def map_legend(hazard: Optional[str]) -> None:
    shown = [hazard] if hazard else list(HAZARDS)
    keys = "".join(f"<span>{dot(h)}{h.title()}</span>" for h in shown)
    size = (
        '<span><svg width="34" height="16" style="vertical-align:-3px"><circle cx="6" cy="8" r="5" fill="#5d6673"/>'
        '<circle cx="24" cy="8" r="7.5" fill="#5d6673"/></svg> Medium, high</span>'
    )
    note = "" if hazard else "<span>Colour shows each region's highest risk</span>"
    html(f'<div class="rm-legend">{keys}<span>{dot(None)}Not elevated</span>{size}{note}</div>')


def region_panel(
    name: str, country: str, scores: Dict[str, int], previous: Dict[str, int], texts: Dict[str, dict], latest: pd.Timestamp
) -> None:
    rows = ""
    for h in HAZARDS:
        s = scores.get(h, 0)
        meter = "".join(f'<i style="background:{HAZARD_HEX[h]}"></i>' if i < s else "<i></i>" for i in range(3))
        change = change_label(s, previous.get(h))
        rows += (
            f'<div class="rm-meter-row"><span>{dot(h)}{h.title()}</span><span class="rm-meter">{meter}</span>'
            f'<span><b>{RISK_LABELS[s]}</b> <span class="rm-small">{change}</span></span></div>'
        )
    why = ""
    elevated = sorted((h for h in HAZARDS if scores.get(h, 0) >= ELEVATED), key=lambda h: -scores[h])
    for h in elevated:
        text = texts.get(h)
        body = (
            f"{escape(text['recent'])} <span class='rm-small'>{escape(text['ahead'])}</span>"
            if text else "<span class='rm-small'>No explanation has been generated for this score.</span>"
        )
        why += f'<div class="rm-why"><b>{h.title()}, {RISK_LABELS[scores[h]].lower()}</b>{body}</div>'
    if elevated:
        why += f'<div class="rm-small" style="margin-top:.7rem">Written by a local LLM. Outlooks cover the 7 days after {day(latest)}.</div>'
    else:
        why = '<div class="rm-why rm-small">No elevated risk here, so no explanation is generated.</div>'
    html(
        f'<div class="rm-card rm-region"><h3>{escape(name)}</h3><div class="rm-small" style="margin-bottom:.6rem">'
        f"{escape(country)}</div>{rows}{why}</div>"
    )


def risk_table(rows: List[dict]) -> None:
    body = ""
    for r in rows:
        pills = "".join(
            f'<span class="rm-pill">{dot(h)}{h.title()} <span class="rm-small">{RISK_LABELS[r["scores"][h]].lower()}</span></span>'
            for h in HAZARDS if r["scores"].get(h, 0) >= ELEVATED
        )
        body += (
            f'<tr><td><b>{escape(r["name"])}</b><br><span class="rm-small">{escape(r["country"])}</span></td>'
            f'<td>{pills}</td><td>{escape(r["text"])}</td></tr>'
        )
    html(
        '<div class="rm-card"><table class="rm-table"><thead><tr><th style="width:23%">Region</th>'
        f'<th style="width:25%">Elevated risks</th><th>What the data showed</th></tr></thead><tbody>{body}</tbody></table></div>'
    )


def _base(chart: alt.Chart, title: str, height: int = 150) -> alt.Chart:
    return (
        chart.properties(height=height, title=alt.TitleParams(title, anchor="start", fontSize=13, color=INK, fontWeight=600, offset=10))
        .configure(font="Source Sans, sans-serif", background="#ffffff")
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor=MUTED, gridColor=GRID, domainColor="#cfd4db", tickColor="#cfd4db", labelFontSize=11, title=None)
    )


def weather_chart(df: pd.DataFrame, column: str, title: str, unit: str, color: str, scored: pd.Timestamp, bars: bool) -> None:
    data = df[["date", column]].dropna()
    if data.empty:
        html(f'<div class="rm-small" style="padding:.4rem 0"><b style="color:{INK}">{escape(title)}</b><br>No data for this region.</div>')
        return
    data = data.assign(run=(data["date"].diff().dt.days > 1).cumsum())
    domain = [df["date"].min() - pd.Timedelta(days=1), df["date"].max() + pd.Timedelta(days=1)]
    x = alt.X("date:T", scale=alt.Scale(domain=domain), axis=alt.Axis(format="%-d %b", grid=False, tickCount=6))
    y = alt.Y(f"{column}:Q", scale=alt.Scale(zero=bars, nice=True), axis=alt.Axis(tickCount=4, domain=False, ticks=False))
    tooltip = [alt.Tooltip("date:T", format="%-d %B", title="Date"), alt.Tooltip(f"{column}:Q", format=",.1f", title=unit)]
    base = alt.Chart(data).encode(x=x, y=y, tooltip=tooltip)
    if bars:
        marks = base.mark_bar(size=8, color=color, cornerRadiusEnd=3)
    else:
        marks = base.mark_line(strokeWidth=2, color=color).encode(detail="run:N") + base.mark_circle(size=70, color=color, opacity=0.001)
    rule = alt.Chart(pd.DataFrame({"date": [scored], "label": ["scored"]}))
    marker = rule.mark_rule(color=MUTED, strokeDash=[6, 4], strokeWidth=1.5).encode(x=x)
    label = rule.mark_text(align="left", dx=5, baseline="top", color=MUTED, fontSize=11).encode(x=x, y=alt.value(0), text="label")
    st.altair_chart(_base(marker + marks + label, f"{title} ({unit})"), width="stretch", theme=None)


def _tint(hazard: str, score: int) -> str:
    """The hazard's colour mixed with white, stronger for a higher score."""
    if not score:
        return "#eceef2"
    share = {1: 0.28, 2: 0.58, 3: 1.0}[score]
    channels = (int(HAZARD_HEX[hazard][i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(255 - (255 - c) * share):02x}" for c in channels)


def history_chart(history: pd.DataFrame) -> None:
    data = history.assign(
        hazard=history["hazard"].str.title(),
        level=history["score"].map(RISK_LABELS),
        fill=[_tint(h, s) for h, s in zip(history["hazard"], history["score"])],
        day=history["date"].map(lambda d: f"{d.day} {d:%b}"),
    )
    order = list(data.sort_values("date")["day"].unique())
    names = [h.title() for h in HAZARDS]
    x = alt.X("day:N", sort=order, axis=alt.Axis(labelAngle=0, labelOverlap=True, domain=False, ticks=False))
    y = alt.Y("hazard:N", sort=names, axis=alt.Axis(domain=False, ticks=False, labelFontSize=12, labelColor=INK))
    tooltip = [alt.Tooltip("day:N", title="Assessed"), alt.Tooltip("hazard:N", title="Hazard"), alt.Tooltip("level:N", title="Risk")]
    cells = alt.Chart(data).encode(x=x, y=y, tooltip=tooltip)
    chart = cells.mark_rect(stroke="#fff", strokeWidth=2, cornerRadius=3).encode(color=alt.Color("fill:N", scale=None))
    st.altair_chart(_base(chart, "Risk at each assessment (stronger colour, higher risk)", 132), width="stretch", theme=None)


def pipeline_steps(steps: List[tuple]) -> None:
    html('<div class="rm-steps">' + "".join(
        f'<div class="rm-card"><b>{escape(title)}</b><span class="rm-small">{escape(text)}</span></div>' for title, text in steps
    ) + "</div>")


def model_table(rows: List[dict]) -> None:
    body = "".join(
        f'<tr><td>{dot(r["hazard"])}{r["hazard"].title()}</td>'
        f'<td><b>{r["auc"]:.2f}</b></td><td><div class="rm-bar"><i style="width:{max(r["auc"] - 0.5, 0) * 200:.0f}%"></i></div></td>'
        f'<td>{escape(r["note"])}</td></tr>'
        for r in rows
    )
    html(
        '<div class="rm-card"><table class="rm-table"><thead><tr><th style="width:14%">Model</th><th style="width:8%">ROC AUC</th>'
        f'<th style="width:16%">From chance to perfect</th><th>How to read it</th></tr></thead><tbody>{body}</tbody></table></div>'
    )
