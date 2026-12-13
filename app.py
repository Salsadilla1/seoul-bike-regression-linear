"""
Seoul Bike Dashboard
====================
Aplikasi demo Prediksi Jumlah Sewa Sepeda per Jam (Seoul Bike Sharing Demand).

Menjalankan:
    streamlit run app.py

Model: Polinomial derajat 2 + Ridge (model.joblib), metrik dari hasil_model.csv.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Konfigurasi halaman
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Seoul Bike Dashboard",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
PERFORMANCE_PATH = BASE_DIR / "hasil_model.csv"
DATASET_PATH = BASE_DIR / "SeoulBikeData.csv"

TARGET = "Rented Bike Count"
NUMERIC_FEATURES = [
    "Hour",
    "Temperature(\u00b0C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Visibility (10m)",
    "Dew point temperature(\u00b0C)",
    "Solar Radiation (MJ/m2)",
    "Rainfall(mm)",
    "Snowfall (cm)",
    "Month",
    "DayOfWeek",
]
CATEGORICAL_FEATURES = ["Seasons", "Holiday", "Functioning Day"]

TEMP = "Temperature(\u00b0C)"
HUMIDITY = "Humidity(%)"
WIND = "Wind speed (m/s)"
VISIBILITY = "Visibility (10m)"
DEW = "Dew point temperature(\u00b0C)"
SOLAR = "Solar Radiation (MJ/m2)"
RAIN = "Rainfall(mm)"
SNOW = "Snowfall (cm)"

FEATURE_LABELS = {
    TEMP: "Suhu udara",
    HUMIDITY: "Kelembapan",
    WIND: "Kecepatan angin",
    VISIBILITY: "Jarak pandang",
    DEW: "Suhu titik embun",
    SOLAR: "Radiasi matahari",
    RAIN: "Curah hujan",
    SNOW: "Salju",
}

CORR_LABELS = {
    "Hour": "Jam",
    "Month": "Bulan",
    "DayOfWeek": "Hari",
    TEMP: "Suhu",
    HUMIDITY: "Kelembapan",
    WIND: "Angin",
    VISIBILITY: "Visibilitas",
    DEW: "Titik embun",
    SOLAR: "Radiasi",
    RAIN: "Hujan",
    SNOW: "Salju",
    TARGET: "Sewa",
}

RAW_COLUMNS = [
    "Date", TARGET, "Hour", TEMP, HUMIDITY, WIND, VISIBILITY, DEW, SOLAR, RAIN, SNOW,
    "Seasons", "Holiday", "Functioning Day",
]

TRAIN_RANGES = {
    TEMP: (-17.8, 39.4),
    HUMIDITY: (0.0, 98.0),
    WIND: (0.0, 7.4),
    VISIBILITY: (27.0, 2000.0),
    DEW: (-30.6, 27.2),
    SOLAR: (0.0, 3.52),
    RAIN: (0.0, 35.0),
    SNOW: (0.0, 8.8),
}

SEASON_OPTIONS = ["Winter", "Spring", "Summer", "Autumn"]
SEASON_LABELS = {
    "Winter": "Musim dingin",
    "Spring": "Musim semi",
    "Summer": "Musim panas",
    "Autumn": "Musim gugur",
}
SEASON_BY_MONTH = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}
MONTH_NAMES = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April", 5: "Mei", 6: "Juni",
    7: "Juli", 8: "Agustus", 9: "September", 10: "Oktober", 11: "November",
    12: "Desember",
}
MONTH_SHORT = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
DAY_NAMES = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
HOLIDAY_OPTIONS = ["No Holiday", "Holiday"]

SEASON_COLORS = {
    "Winter": "#3b82f6",
    "Spring": "#22c55e",
    "Summer": "#f59e0b",
    "Autumn": "#f97316",
}

CATEGORY_COLORS = {
    "Rendah": "#10b981",
    "Sedang": "#f59e0b",
    "Tinggi": "#f97316",
    "Sangat tinggi": "#f43f5e",
}

DEFAULTS = {
    "hour": 18,
    "month": 6,
    "day_of_week": 4,
    "season": "Summer",
    "holiday": "No Holiday",
    "functioning": "Yes",
    "temperature": 25.0,
    "humidity": 55,
    "wind_speed": 1.5,
    "visibility": 2000,
    "dew_point": 14.0,
    "solar": 1.2,
    "rainfall": 0.0,
    "snowfall": 0.0,
}

PRESETS = {
    "Pagi sibuk": {
        "hour": 8, "month": 6, "day_of_week": 4, "season": "Summer",
        "temperature": 22.0, "humidity": 62, "wind_speed": 1.4,
        "visibility": 2000, "dew_point": 13.0, "solar": 0.7,
        "rainfall": 0.0, "snowfall": 0.0,
    },
    "Sore sibuk": {
        "hour": 18, "month": 6, "day_of_week": 4, "season": "Summer",
        "temperature": 26.0, "humidity": 52, "wind_speed": 1.8,
        "visibility": 2000, "dew_point": 15.0, "solar": 1.0,
        "rainfall": 0.0, "snowfall": 0.0,
    },
    "Malam sepi": {
        "hour": 3, "month": 1, "day_of_week": 2, "season": "Winter",
        "temperature": -4.0, "humidity": 68, "wind_speed": 1.2,
        "visibility": 1800, "dew_point": -8.0, "solar": 0.0,
        "rainfall": 0.0, "snowfall": 0.0,
    },
    "Hujan": {
        "hour": 17, "month": 7, "day_of_week": 4, "season": "Summer",
        "temperature": 24.0, "humidity": 78, "wind_speed": 2.0,
        "visibility": 1600, "dew_point": 20.0, "solar": 0.4,
        "rainfall": 2.5, "snowfall": 0.0,
    },
    "Dingin": {
        "hour": 12, "month": 1, "day_of_week": 2, "season": "Winter",
        "temperature": -6.0, "humidity": 58, "wind_speed": 2.4,
        "visibility": 2000, "dew_point": -11.0, "solar": 0.6,
        "rainfall": 0.0, "snowfall": 1.2,
    },
    "Akhir pekan": {
        "hour": 11, "month": 9, "day_of_week": 6, "season": "Autumn",
        "temperature": 21.0, "humidity": 58, "wind_speed": 1.6,
        "visibility": 2000, "dew_point": 12.0, "solar": 1.0,
        "rainfall": 0.0, "snowfall": 0.0,
    },
}

PAGES = ["Ringkasan", "Prediksi", "Analisis Data", "Performa Model"]

# ---------------------------------------------------------------------------
# Palet dan CSS
# ---------------------------------------------------------------------------
def init_theme() -> None:
    if "theme" not in st.session_state:
        context_theme = (st.context.theme or {}).get("type")
        st.session_state["theme"] = "Gelap" if context_theme == "dark" else "Terang"


def palette(dark: bool) -> dict[str, str]:
    if dark:
        return {
            "bg": "#0b1220",
            "bg_glow": "radial-gradient(900px 520px at 100% -10%, rgba(79, 70, 229, 0.24), transparent 60%), radial-gradient(820px 520px at -10% 0%, rgba(13, 148, 136, 0.20), transparent 55%), radial-gradient(760px 520px at 50% 112%, rgba(219, 39, 119, 0.12), transparent 62%)",
            "surface": "#121b2e",
            "surface2": "#0f1728",
            "nav": "rgba(18, 27, 46, 0.86)",
            "text": "#e6edf7",
            "muted": "#94a3b8",
            "border": "#22304a",
            "grid": "rgba(148, 163, 184, 0.13)",
            "brand": "#2dd4bf",
            "brand2": "#818cf8",
            "brand_fill": "rgba(45, 212, 191, 0.14)",
            "teal_soft": "rgba(45, 212, 191, 0.14)",
            "indigo": "#818cf8",
            "indigo_soft": "rgba(129, 140, 248, 0.16)",
            "amber": "#fbbf24",
            "amber_soft": "rgba(251, 191, 36, 0.15)",
            "rose": "#fb7185",
            "rose_soft": "rgba(251, 113, 133, 0.15)",
            "shadow": "0 18px 45px -28px rgba(0, 0, 0, 0.85)",
            "warn_bg": "rgba(245, 158, 11, 0.13)",
            "warn_border": "rgba(245, 158, 11, 0.38)",
            "warn_text": "#fcd34d",
            "info_bg": "rgba(56, 189, 248, 0.12)",
            "info_border": "rgba(56, 189, 248, 0.35)",
            "info_text": "#7dd3fc",
            "danger_bg": "rgba(244, 63, 94, 0.14)",
            "danger_border": "rgba(244, 63, 94, 0.4)",
            "danger_text": "#fda4af",
            "ok_bg": "rgba(16, 185, 129, 0.14)",
            "ok_border": "rgba(16, 185, 129, 0.38)",
            "ok_text": "#6ee7b7",
        }
    return {
        "bg": "#f5f7fb",
        "bg_glow": "radial-gradient(900px 520px at 100% -10%, rgba(79, 70, 229, 0.10), transparent 60%), radial-gradient(820px 520px at -10% 0%, rgba(13, 148, 136, 0.10), transparent 55%), radial-gradient(760px 520px at 50% 112%, rgba(219, 39, 119, 0.06), transparent 62%)",
        "surface": "#ffffff",
        "surface2": "#f1f5f9",
        "nav": "rgba(255, 255, 255, 0.88)",
        "text": "#0f172a",
        "muted": "#64748b",
        "border": "#e3e8f0",
        "grid": "rgba(15, 23, 42, 0.07)",
        "brand": "#0d9488",
        "brand2": "#4f46e5",
        "brand_fill": "rgba(13, 148, 136, 0.12)",
        "teal_soft": "rgba(13, 148, 136, 0.11)",
        "indigo": "#4f46e5",
        "indigo_soft": "rgba(99, 102, 241, 0.12)",
        "amber": "#d97706",
        "amber_soft": "rgba(245, 158, 11, 0.15)",
        "rose": "#e11d48",
        "rose_soft": "rgba(244, 63, 94, 0.11)",
        "shadow": "0 18px 45px -30px rgba(15, 23, 42, 0.45)",
        "warn_bg": "rgba(245, 158, 11, 0.10)",
        "warn_border": "rgba(245, 158, 11, 0.35)",
        "warn_text": "#92400e",
        "info_bg": "rgba(14, 165, 233, 0.09)",
        "info_border": "rgba(14, 165, 233, 0.30)",
        "info_text": "#075985",
        "danger_bg": "rgba(244, 63, 94, 0.08)",
        "danger_border": "rgba(244, 63, 94, 0.30)",
        "danger_text": "#9f1239",
        "ok_bg": "rgba(16, 185, 129, 0.10)",
        "ok_border": "rgba(16, 185, 129, 0.32)",
        "ok_text": "#047857",
    }


CSS_TEMPLATE = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

:root {
  --sb-bg: [[BG]];
  --sb-surface: [[SURFACE]];
  --sb-surface2: [[SURFACE2]];
  --sb-nav: [[NAV]];
  --sb-text: [[TEXT]];
  --sb-muted: [[MUTED]];
  --sb-border: [[BORDER]];
  --sb-brand: [[BRAND]];
  --sb-brand2: [[BRAND2]];
  --sb-brand-fill: [[BRAND_FILL]];
  --sb-teal-soft: [[TEAL_SOFT]];
  --sb-indigo: [[INDIGO]];
  --sb-indigo-soft: [[INDIGO_SOFT]];
  --sb-amber: [[AMBER]];
  --sb-amber-soft: [[AMBER_SOFT]];
  --sb-rose: [[ROSE]];
  --sb-rose-soft: [[ROSE_SOFT]];
  --sb-shadow: [[SHADOW]];
  --sb-warn-bg: [[WARN_BG]];
  --sb-warn-border: [[WARN_BORDER]];
  --sb-warn-text: [[WARN_TEXT]];
  --sb-info-bg: [[INFO_BG]];
  --sb-info-border: [[INFO_BORDER]];
  --sb-info-text: [[INFO_TEXT]];
  --sb-danger-bg: [[DANGER_BG]];
  --sb-danger-border: [[DANGER_BORDER]];
  --sb-danger-text: [[DANGER_TEXT]];
  --sb-ok-bg: [[OK_BG]];
  --sb-ok-border: [[OK_BORDER]];
  --sb-ok-text: [[OK_TEXT]];
}

html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
  background-color: var(--sb-bg) !important;
  background-image: [[BG_GLOW]];
  background-repeat: no-repeat;
  background-attachment: fixed;
  color: var(--sb-text);
}

[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
footer, #MainMenu, [data-testid="stMainMenuList"] { display: none !important; }

[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1280px !important;
  padding-left: 2rem !important;
  padding-right: 2rem !important;
  padding-top: 1.3rem !important;
  padding-bottom: 2.5rem !important;
}

::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: var(--sb-border); border-radius: 999px; }

iframe[title="theme-sync"] {
  position: fixed !important; left: 0; bottom: 0;
  width: 1px !important; height: 1px !important;
  opacity: 0; pointer-events: none; border: 0;
}

/* ---------- Navbar ---------- */
.st-key-navbar {
  position: sticky;
  top: 0.55rem;
  z-index: 50;
  background: var(--sb-nav);
  border: 1px solid var(--sb-border);
  border-radius: 18px;
  padding: 0.55rem 0.85rem;
  box-shadow: var(--sb-shadow);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  margin-bottom: 1.35rem;
}
.st-key-navbar [data-testid="stHorizontalBlock"] { align-items: center; }
.st-key-navbar [data-testid="stWidgetLabel"] { display: none; }

.sb-brand { display: flex; align-items: center; gap: 11px; padding-left: 4px; }
.sb-brand-mark {
  flex: 0 0 auto; width: 40px; height: 40px; border-radius: 14px;
  display: flex; align-items: center; justify-content: center;
  color: #ffffff;
  background: linear-gradient(135deg, #0f766e 0%, #0d9488 38%, #4f46e5 74%, #db2777 118%);
  box-shadow: 0 10px 24px -8px rgba(79, 70, 229, 0.7);
}
.sb-brand-name {
  font-family: 'Manrope', sans-serif; font-weight: 800; font-size: 1.02rem;
  letter-spacing: -0.025em; line-height: 1.08;
  background: linear-gradient(135deg, var(--sb-brand) 0%, var(--sb-indigo) 56%, var(--sb-rose) 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.sb-brand-sub { color: var(--sb-muted); font-size: 0.7rem; letter-spacing: 0.01em; margin-top: 1px; }

/* ---------- Hero ---------- */
.sb-hero {
  position: relative; overflow: hidden; border-radius: 26px;
  padding: 38px 40px 34px;
  color: #ffffff;
  background:
    radial-gradient(900px 320px at 92% -30%, rgba(255, 255, 255, 0.22), transparent 62%),
    radial-gradient(700px 300px at 8% 130%, rgba(236, 72, 153, 0.42), transparent 60%),
    radial-gradient(800px 360px at 60% 140%, rgba(129, 140, 248, 0.35), transparent 62%),
    linear-gradient(118deg, #0f766e 0%, #0d9488 36%, #4338ca 82%, #db2777 130%);
  box-shadow: 0 30px 70px -34px rgba(79, 70, 229, 0.7);
  margin-bottom: 18px;
}
.sb-hero::before {
  content: ""; position: absolute; right: -92px; top: -118px;
  width: 330px; height: 330px; border-radius: 50%;
  border: 1px solid rgba(255, 255, 255, 0.22);
}
.sb-hero::after {
  content: ""; position: absolute; right: 26px; bottom: -140px;
  width: 250px; height: 250px; border-radius: 50%;
  background: radial-gradient(circle, rgba(255, 255, 255, 0.14), transparent 68%);
}
.sb-hero .kicker {
  display: inline-flex; align-items: center; gap: 7px;
  font-size: 0.74rem; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase;
  color: #ccfbf1; margin-bottom: 10px;
}
.sb-hero h1 {
  position: relative; z-index: 1;
  font-family: 'Manrope', sans-serif; font-weight: 800;
  font-size: clamp(1.9rem, 3.1vw, 2.6rem); line-height: 1.04; letter-spacing: -0.04em;
  color: #ffffff; margin: 0 0 10px 0; max-width: 760px;
}
.sb-hero p {
  position: relative; z-index: 1;
  color: rgba(255, 255, 255, 0.82); font-size: 1rem; line-height: 1.55;
  max-width: 680px; margin: 0 0 18px 0;
}
.sb-hero .badges { position: relative; z-index: 1; display: flex; flex-wrap: wrap; gap: 8px; }
.sb-badge-hero {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 5px 12px; border-radius: 999px; font-size: 0.76rem; font-weight: 500;
  color: #f0fdfa; background: rgba(255, 255, 255, 0.13);
  border: 1px solid rgba(255, 255, 255, 0.24);
  backdrop-filter: blur(4px);
}

/* ---------- Section heading ---------- */
.sb-section { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; margin: 2px 0 12px; }
.sb-section h2 {
  font-family: 'Manrope', sans-serif; font-size: 1.22rem; font-weight: 800;
  letter-spacing: -0.03em; margin: 0; color: var(--sb-text);
}
.sb-section p { color: var(--sb-muted); font-size: 0.82rem; margin: 3px 0 0 0; }
.sb-eyebrow {
  color: var(--sb-brand); font-size: 0.72rem; font-weight: 700;
  letter-spacing: 0.11em; text-transform: uppercase; margin-bottom: 4px;
}

/* ---------- KPI ---------- */
.sb-kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin: 4px 0 18px; }
.sb-kpi {
  position: relative;
  overflow: hidden;
  background: var(--sb-surface); border: 1px solid var(--sb-border);
  border-radius: 18px; padding: 17px 18px 15px;
  box-shadow: var(--sb-shadow);
  transition: transform 0.18s ease, box-shadow 0.18s ease;
}
.sb-kpi::before {
  content: "";
  position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: linear-gradient(90deg, var(--sb-brand) 0%, var(--sb-indigo) 52%, var(--sb-rose) 100%);
  opacity: 0.85;
}
.sb-kpi:hover { transform: translateY(-2px); box-shadow: 0 22px 44px -26px rgba(15, 23, 42, 0.55); }
.sb-kpi .ic {
  width: 36px; height: 36px; border-radius: 11px;
  display: flex; align-items: center; justify-content: center; margin-bottom: 12px;
}
.sb-kpi .ic.teal { color: var(--sb-brand); background: var(--sb-teal-soft); }
.sb-kpi .ic.indigo { color: var(--sb-indigo); background: var(--sb-indigo-soft); }
.sb-kpi .ic.amber { color: var(--sb-amber); background: var(--sb-amber-soft); }
.sb-kpi .ic.rose { color: var(--sb-rose); background: var(--sb-rose-soft); }
.sb-kpi .label {
  color: var(--sb-muted); font-size: 0.71rem; font-weight: 700;
  letter-spacing: 0.075em; text-transform: uppercase;
}
.sb-kpi .value {
  font-family: 'Manrope', sans-serif; font-size: 1.68rem; font-weight: 800;
  letter-spacing: -0.035em; line-height: 1.15; margin-top: 3px; color: var(--sb-text);
}
.sb-kpi .value small { font-size: 0.82rem; font-weight: 600; color: var(--sb-muted); letter-spacing: 0; }
.sb-kpi .sub { color: var(--sb-muted); font-size: 0.78rem; margin-top: 4px; line-height: 1.4; }

/* ---------- Cards / bordered containers ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--sb-surface);
  border: 1px solid var(--sb-border) !important;
  border-radius: 20px !important;
  box-shadow: var(--sb-shadow);
}
[data-testid="stVerticalBlockBorderWrapper"] > div > [data-testid="stVerticalBlock"] { padding: 0.15rem 0.25rem; }

.sb-chart-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; margin: 0 0 4px; }
.sb-chart-head h3 {
  font-family: 'Manrope', sans-serif; font-size: 0.98rem; font-weight: 800;
  letter-spacing: -0.02em; margin: 0; color: var(--sb-text);
}
.sb-chart-head p { color: var(--sb-muted); font-size: 0.76rem; margin: 2px 0 0 0; }
.sb-chart-tag {
  flex: 0 0 auto; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.05em;
  text-transform: uppercase; color: var(--sb-brand);
  background: var(--sb-teal-soft); border-radius: 999px; padding: 4px 9px;
}

/* ---------- Insight cards ---------- */
.sb-insight-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-top: 2px; }
.sb-insight {
  background: var(--sb-surface); border: 1px solid var(--sb-border);
  border-radius: 18px; padding: 18px; box-shadow: var(--sb-shadow);
}
.sb-insight .icon {
  width: 34px; height: 34px; border-radius: 10px; display: flex;
  align-items: center; justify-content: center; margin-bottom: 11px;
  color: var(--sb-brand); background: var(--sb-teal-soft);
}
.sb-insight h4 { margin: 0 0 5px; font-size: 0.92rem; font-weight: 700; color: var(--sb-text); }
.sb-insight p { color: var(--sb-muted); font-size: 0.81rem; line-height: 1.55; margin: 0; }

/* ---------- Result ---------- */
.sb-result {
  position: relative; overflow: hidden; border-radius: 22px; padding: 26px 28px 24px;
  color: #ffffff;
  background:
    radial-gradient(520px 220px at 100% -20%, rgba(255, 255, 255, 0.2), transparent 60%),
    linear-gradient(135deg, #0f766e 0%, #0d9488 44%, #4f46e5 108%, #db2777 145%);
  box-shadow: 0 26px 55px -30px rgba(13, 148, 136, 0.8);
}
.sb-result .label {
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em;
  text-transform: uppercase; color: #ccfbf1;
}
.sb-result .value {
  font-family: 'Manrope', sans-serif; font-size: clamp(2.4rem, 4vw, 3.35rem);
  font-weight: 800; letter-spacing: -0.05em; line-height: 1.02; margin: 6px 0 2px;
}
.sb-result .unit { color: #ccfbf1; font-size: 0.95rem; margin-bottom: 14px; }
.sb-result .pills { display: flex; flex-wrap: wrap; gap: 7px; }
.sb-result-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 5px 11px; border-radius: 999px; font-size: 0.78rem; font-weight: 500;
  color: #f0fdfa; background: rgba(255, 255, 255, 0.14);
  border: 1px solid rgba(255, 255, 255, 0.24);
}
.sb-result-pill .dot { width: 7px; height: 7px; border-radius: 50%; }
.sb-result .meta { color: rgba(255, 255, 255, 0.82); font-size: 0.84rem; margin-top: 14px; line-height: 1.5; }
.sb-result .meta b { color: #ffffff; }

.sb-empty {
  border: 1.5px dashed var(--sb-border); border-radius: 18px; padding: 30px;
  text-align: center; color: var(--sb-muted); background: var(--sb-surface2);
}
.sb-empty .big { font-size: 2rem; margin-bottom: 6px; }

/* ---------- Alerts ---------- */
.sb-alert {
  display: flex; gap: 10px; align-items: flex-start;
  border-radius: 14px; padding: 12px 14px; margin: 8px 0;
  border: 1px solid var(--sb-info-border); background: var(--sb-info-bg);
  font-size: 0.82rem; line-height: 1.5;
}
.sb-alert .aicon { flex: 0 0 auto; margin-top: 1px; }
.sb-alert .atitle { font-weight: 700; margin-bottom: 2px; color: var(--sb-info-text); }
.sb-alert .atext { color: var(--sb-text); opacity: 0.9; }
.sb-alert.warn { border-color: var(--sb-warn-border); background: var(--sb-warn-bg); }
.sb-alert.warn .atitle { color: var(--sb-warn-text); }
.sb-alert.danger { border-color: var(--sb-danger-border); background: var(--sb-danger-bg); }
.sb-alert.danger .atitle { color: var(--sb-danger-text); }
.sb-alert.ok { border-color: var(--sb-ok-border); background: var(--sb-ok-bg); }
.sb-alert.ok .atitle { color: var(--sb-ok-text); }

/* ---------- Tables ---------- */
.sb-table-wrap {
  overflow: auto; max-height: 420px; border: 1px solid var(--sb-border);
  border-radius: 16px; background: var(--sb-surface);
}
table.sb-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
.sb-table th {
  position: sticky; top: 0; z-index: 1;
  background: var(--sb-surface2); color: var(--sb-muted);
  font-size: 0.67rem; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase;
  text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--sb-border); white-space: nowrap;
}
.sb-table td {
  padding: 10px 12px; border-bottom: 1px solid var(--sb-border);
  color: var(--sb-text); white-space: nowrap;
}
.sb-table tr:last-child td { border-bottom: none; }
.sb-table tbody tr:hover td { background: var(--sb-surface2); }
.sb-table .num { font-variant-numeric: tabular-nums; text-align: right; }
.sb-badge {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 3px 8px; border-radius: 999px; font-size: 0.7rem; font-weight: 700;
  white-space: nowrap;
}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
  border-radius: 999px !important;
  font-weight: 600;
  padding: 0.42rem 1.15rem;
  transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease, border-color 0.16s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  transform: translateY(-2px);
  box-shadow: 0 14px 28px -18px rgba(15, 23, 42, 0.55);
}
.stButton > button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #0d9488 0%, #4f46e5 55%, #db2777 100%);
  border: none;
  box-shadow: 0 12px 28px -14px rgba(79, 70, 229, 0.85);
}
.stButton > button[data-testid="stBaseButton-primary"]:hover {
  filter: brightness(1.07);
  box-shadow: 0 16px 32px -14px rgba(219, 39, 119, 0.55);
}
.stButton > button[data-testid="stBaseButton-secondary"]:hover,
.stDownloadButton > button:hover {
  border-color: var(--sb-brand);
  color: var(--sb-brand);
}

/* ---------- Segmented control & pills ---------- */
[data-testid="stButtonGroup"] {
  background: var(--sb-surface2);
  border: 1px solid var(--sb-border);
  border-radius: 999px;
  padding: 4px;
}
[data-testid="stButtonGroup"] button[data-variant] {
  border-radius: 999px !important;
  border: none !important;
  transition: background 0.18s ease, transform 0.16s ease, box-shadow 0.18s ease;
}
[data-testid="stButtonGroup"] button[data-variant]:hover {
  transform: translateY(-1px);
}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][data-selected="true"],
[data-testid="stButtonGroup"] button[data-variant="pills"][aria-pressed="true"] {
  background: linear-gradient(135deg, #0d9488 0%, #4f46e5 55%, #db2777 100%);
  color: #ffffff;
  box-shadow: 0 8px 18px -10px rgba(79, 70, 229, 0.9);
}
[data-testid="stButtonGroup"] button[data-variant] p {
  color: inherit;
}

/* ---------- Theme toggle (icon only) ---------- */
.st-key-theme_toggle {
  display: flex;
  width: 100%;
  justify-content: flex-end;
}
.st-key-theme_toggle [data-testid="stWidgetLabel"] { display: none; }
.st-key-theme_toggle button {
  width: 42px !important;
  height: 42px !important;
  min-height: 42px !important;
  padding: 0 !important;
  border-radius: 50% !important;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: #ffffff !important;
  border: none !important;
  background: linear-gradient(135deg, #0d9488 0%, #4f46e5 58%, #db2777 100%);
  box-shadow: 0 10px 24px -12px rgba(79, 70, 229, 0.95);
}
.st-key-theme_toggle button p { display: none; }
.st-key-theme_toggle button [data-testid="stIconMaterial"] { color: #ffffff; }
.st-key-theme_toggle button:hover {
  filter: brightness(1.08);
  transform: translateY(-1px) rotate(-8deg);
}

/* ---------- Footer ---------- */
.sb-footer {
  margin-top: 26px; padding-top: 16px; border-top: 1px solid var(--sb-border);
  color: var(--sb-muted); font-size: 0.74rem; line-height: 1.6;
}
.sb-footer b { color: var(--sb-text); font-weight: 600; }

/* ---------- Responsive ---------- */
@media (max-width: 980px) {
  .sb-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .sb-insight-grid { grid-template-columns: 1fr; }
  .sb-hero { padding: 28px 24px; }
}
@media (max-width: 900px) {
  .st-key-navbar { position: static; }
  .st-key-navbar [data-testid="stHorizontalBlock"] {
    flex-direction: column;
    align-items: stretch;
    gap: 0.55rem;
  }
  .st-key-navbar [data-testid="stColumn"] {
    width: 100% !important;
    flex: 1 1 auto !important;
    min-width: 0 !important;
  }
  .st-key-navbar .sb-brand { padding-left: 0; }
  [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]) {
    flex-direction: column;
    gap: 1rem;
  }
  [data-testid="stMainBlockContainer"] [data-testid="stColumn"] {
    width: 100% !important;
    flex: 1 1 auto !important;
    min-width: 0 !important;
  }
}
@media (max-width: 560px) {
  .sb-kpi-grid { grid-template-columns: 1fr; }
  [data-testid="stMainBlockContainer"], .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
}
"""


def build_css(p: dict[str, str]) -> str:
    css = CSS_TEMPLATE
    tokens = {
        "BG": p["bg"], "BG_GLOW": p["bg_glow"], "SURFACE": p["surface"], "SURFACE2": p["surface2"],
        "NAV": p["nav"], "TEXT": p["text"], "MUTED": p["muted"],
        "BORDER": p["border"], "BRAND": p["brand"], "BRAND2": p["brand2"],
        "BRAND_FILL": p["brand_fill"], "TEAL_SOFT": p["teal_soft"],
        "INDIGO": p["indigo"], "INDIGO_SOFT": p["indigo_soft"],
        "AMBER": p["amber"], "AMBER_SOFT": p["amber_soft"],
        "ROSE": p["rose"], "ROSE_SOFT": p["rose_soft"], "SHADOW": p["shadow"],
        "WARN_BG": p["warn_bg"], "WARN_BORDER": p["warn_border"], "WARN_TEXT": p["warn_text"],
        "INFO_BG": p["info_bg"], "INFO_BORDER": p["info_border"], "INFO_TEXT": p["info_text"],
        "DANGER_BG": p["danger_bg"], "DANGER_BORDER": p["danger_border"], "DANGER_TEXT": p["danger_text"],
        "OK_BG": p["ok_bg"], "OK_BORDER": p["ok_border"], "OK_TEXT": p["ok_text"],
    }
    for key, value in tokens.items():
        css = css.replace(f"[[{key}]]", value)
    return css


init_theme()
DARK = st.session_state["theme"] == "Gelap"
P = palette(DARK)
st.markdown(f"<style>{build_css(P)}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Ikon SVG
# ---------------------------------------------------------------------------
def icon(name: str, size: int = 18) -> str:
    paths = {
        "bike": '<circle cx="5.5" cy="17.5" r="3.5"/><circle cx="18.5" cy="17.5" r="3.5"/><path d="M15 6a1 1 0 1 0 0-2 1 1 0 0 0 0 2z"/><path d="M12 17.5V14l-3-3 4-3 2 3h3"/>',
        "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
        "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
        "chart": '<path d="M3 3v18h18"/><path d="M7 15l3-4 3 2 4-6"/>',
        "spark": '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8z"/>',
        "thermo": '<path d="M14 14.8V5a2 2 0 1 0-4 0v9.8a4 4 0 1 0 4 0z"/><path d="M12 9v6"/>',
        "calendar": '<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M8 3v4M16 3v4M3 10h18"/>',
        "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
        "moon": '<path d="M21 12.8A8.5 8.5 0 1 1 11.2 3a6.6 6.6 0 0 0 9.8 9.8z"/>',
        "alert": '<path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
        "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12l2.5 2.5L16 9"/>',
        "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
        "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
        "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
        "layers": '<path d="M12 2l9 5-9 5-9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/>',
        "bookmark": '<path d="M6 3h12a1 1 0 0 1 1 1v17l-7-4-7 4V4a1 1 0 0 1 1-1z"/>',
        "trash": '<path d="M4 7h16M9 7V4h6v3M6 7l1 14h10l1-14M10 11v6M14 11v6"/>',
        "download": '<path d="M12 3v12M7 10l5 5 5-5M4 21h16"/>',
        "refresh": '<path d="M20 11a8 8 0 1 0-2.3 6.7"/><path d="M20 4v7h-7"/>',
        "clock2": '<path d="M12 6v6l4 2"/><circle cx="12" cy="12" r="9"/>',
    }
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths.get(name, paths["spark"])}</svg>'
    )


# ---------------------------------------------------------------------------
# Pemuatan data, model, dan metrik
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="latin1")
    dates = pd.to_datetime(frame["Date"], dayfirst=True)
    frame["Month"] = dates.dt.month.astype(int)
    frame["DayOfWeek"] = dates.dt.day_of_week.astype(int)
    frame["_date"] = dates
    return frame


@st.cache_data(show_spinner=False)
def load_performance(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_model(path: str):
    return joblib.load(path)


def predict_rentals(model, input_df: pd.DataFrame) -> np.ndarray:
    """Prediksi dari DataFrame fitur mentah (pipeline dua tahap)."""
    prep = model.named_steps.get("prep")
    regressor = model.named_steps.get("model")

    if prep is None or regressor is None:
        return np.asarray(model.predict(input_df), dtype=float).ravel()

    matrix = prep.transform(input_df)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()

    feature_names = prep.get_feature_names_out()
    prepared = pd.DataFrame(matrix, columns=feature_names, index=input_df.index)
    return np.asarray(regressor.predict(prepared), dtype=float).ravel()


def fmt(value: float, digits: int = 0) -> str:
    if digits == 0:
        return f"{value:,.0f}".replace(",", ".")
    return f"{value:,.{digits}f}".replace(",", ".").replace(".", ",", 1) if False else f"{value:,.{digits}f}"


def pct(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def demand_category(value: float) -> str:
    if value < Q1:
        return "Rendah"
    if value < MEDIAN:
        return "Sedang"
    if value < Q3:
        return "Tinggi"
    return "Sangat tinggi"


def category_badge(category: str) -> str:
    color = CATEGORY_COLORS.get(category, P["brand"])
    return (
        f'<span class="sb-badge" style="color:{color};background:{color}1f;'
        f'border:1px solid {color}55">{category}</span>'
    )


def alert_html(kind: str, title: str, text: str) -> str:
    icons = {"warn": "alert", "danger": "alert", "ok": "check", "info": "info"}
    return (
        f'<div class="sb-alert {kind}">'
        f'<div class="aicon">{icon(icons.get(kind, "info"), 17)}</div>'
        f'<div><div class="atitle">{title}</div><div class="atext">{text}</div></div></div>'
    )


try:
    model = load_model(str(MODEL_PATH))
except FileNotFoundError:
    st.html(
        alert_html("danger", "model.joblib tidak ditemukan",
                   "Letakkan model.joblib di folder yang sama dengan app.py, lalu muat ulang halaman.")
    )
    st.stop()
except Exception as exc:  # pragma: no cover
    st.html(
        alert_html("danger", "Model gagal dimuat",
                   f"Pastikan scikit-learn 1.6.1 terpasang. Detail: {exc}")
    )
    st.stop()

try:
    df = load_dataset(str(DATASET_PATH))
except Exception as exc:  # pragma: no cover
    st.html(
        alert_html("danger", "Dataset gagal dimuat",
                   f"Letakkan SeoulBikeData.csv di folder aplikasi. Detail: {exc}")
    )
    st.stop()

perf = None
best = None
if PERFORMANCE_PATH.exists():
    try:
        perf = load_performance(str(PERFORMANCE_PATH))
        linear_rows = perf[~perf["Model"].str.contains("Baseline|Decision", case=False, na=False)]
        best = linear_rows.loc[linear_rows["RMSE CV"].idxmin()]
    except Exception:
        perf = None
        best = None

# Statistik ringkas dari dataset.
hourly_mean = df.groupby("Hour")[TARGET].mean()
season_mean = df.groupby("Seasons")[TARGET].mean().reindex(SEASON_OPTIONS)
month_mean = df.groupby("Month")[TARGET].mean().reindex(range(1, 13))
daily_mean = df.groupby("_date")[TARGET].sum().mean()
TARGET_MEAN = float(df[TARGET].mean())
TARGET_MAX = float(df[TARGET].max())
Q1, MEDIAN, Q3 = [float(x) for x in df[TARGET].quantile([0.25, 0.5, 0.75])]
PEAK_HOUR = int(hourly_mean.idxmax())
PEAK_VALUE = float(hourly_mean.max())
LOW_HOUR = int(hourly_mean.idxmin())
MODEL_NAME = best["Model"] if best is not None else "Polinomial derajat 2 + Ridge"

# ---------------------------------------------------------------------------
# Helper UI
# ---------------------------------------------------------------------------
def section(eyebrow: str, title: str, subtitle: str = "") -> None:
    st.html(
        f'<div class="sb-section"><div><div class="sb-eyebrow">{eyebrow}</div>'
        f'<h2>{title}</h2><p>{subtitle}</p></div></div>'
    )


def kpi(icon_name: str, tone: str, label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="sb-kpi"><div class="ic {tone}">{icon(icon_name)}</div>'
        f'<div class="label">{label}</div><div class="value">{value}</div>'
        f'<div class="sub">{sub}</div></div>'
    )


def kpi_grid(cards: list[str]) -> None:
    st.html(f'<div class="sb-kpi-grid">{"".join(cards)}</div>')


def chart_card(key: str, title: str, subtitle: str, fig: go.Figure, tag: str = "") -> None:
    with st.container(border=True, key=key):
        tag_html = f'<span class="sb-chart-tag">{tag}</span>' if tag else ""
        st.html(
            f'<div class="sb-chart-head"><div><h3>{title}</h3><p>{subtitle}</p></div>{tag_html}</div>'
        )
        st.plotly_chart(
            fig,
            width="stretch",
            theme=None,
            config={"displayModeBar": False, "responsive": True},
        )


def style_fig(fig: go.Figure, height: int = 330, showlegend: bool = False) -> go.Figure:
    fig.update_layout(
        template=None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=14, b=8),
        font=dict(family="Inter, sans-serif", size=12, color=P["text"]),
        hoverlabel=dict(
            bgcolor=P["surface"], bordercolor=P["border"],
            font=dict(color=P["text"], family="Inter, sans-serif", size=12),
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=P["muted"]),
        ),
        showlegend=showlegend,
        bargap=0.3,
        hovermode="x unified",
    )
    fig.update_xaxes(
        showgrid=False, zeroline=False, linecolor=P["border"],
        tickfont=dict(color=P["muted"], size=11),
        title_font=dict(color=P["muted"], size=11),
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True, gridcolor=P["grid"], zeroline=False, linecolor="rgba(0,0,0,0)",
        tickfont=dict(color=P["muted"], size=11),
        title_font=dict(color=P["muted"], size=11),
        automargin=True,
    )
    return fig


def current_row() -> dict:
    return {
        NUMERIC_FEATURES[0]: int(st.session_state["hour"]),
        NUMERIC_FEATURES[1]: float(st.session_state["temperature"]),
        NUMERIC_FEATURES[2]: int(st.session_state["humidity"]),
        NUMERIC_FEATURES[3]: float(st.session_state["wind_speed"]),
        NUMERIC_FEATURES[4]: int(st.session_state["visibility"]),
        NUMERIC_FEATURES[5]: float(st.session_state["dew_point"]),
        NUMERIC_FEATURES[6]: float(st.session_state["solar"]),
        NUMERIC_FEATURES[7]: float(st.session_state["rainfall"]),
        NUMERIC_FEATURES[8]: float(st.session_state["snowfall"]),
        NUMERIC_FEATURES[9]: int(st.session_state["month"]),
        NUMERIC_FEATURES[10]: int(st.session_state["day_of_week"]),
        CATEGORICAL_FEATURES[0]: st.session_state["season"],
        CATEGORICAL_FEATURES[1]: st.session_state["holiday"],
        CATEGORICAL_FEATURES[2]: st.session_state["functioning"],
    }


def prediction_warnings(row: dict, raw: float, pred: float, functioning: str) -> list[tuple[str, str, str]]:
    warnings: list[tuple[str, str, str]] = []
    if functioning == "No":
        warnings.append((
            "warn", "Layanan tidak beroperasi",
            "Functioning Day = No. Pada data, kondisi ini selalu menghasilkan 0 sewa, "
            "jadi prediksi ditampilkan 0.",
        ))
    if raw < 0:
        warnings.append((
            "warn", "Prediksi mentah negatif",
            "Nilai model di bawah nol, sehingga ditampilkan 0 karena jumlah sewa tidak mungkin negatif.",
        ))
    elif raw > TARGET_MAX:
        warnings.append((
            "warn", "Di luar jangkauan data",
            f"Prediksi {fmt(raw)} sepeda/jam melebihi maksimum data {fmt(TARGET_MAX)}. "
            "Model sedang melakukan ekstrapolasi; jangan pakai sebagai angka operasional.",
        ))
    outside = []
    for feature, (low, high) in TRAIN_RANGES.items():
        value = row[feature]
        if value < low or value > high:
            label = FEATURE_LABELS.get(feature, feature)
            outside.append(f"{label} = {value:g} (rentang {low:g}–{high:g})")
    if outside:
        warnings.append((
            "warn", "Input di luar rentang data latih",
            "Prediksi merupakan ekstrapolasi: " + "; ".join(outside) + ".",
        ))
    if row[DEW] > row[TEMP]:
        warnings.append((
            "warn", "Titik embun di atas suhu udara",
            "Kondisi ini tidak lazim. Tafsirkan hasil dengan hati-hati.",
        ))
    expected = SEASON_BY_MONTH[int(row["Month"])]
    if row["Seasons"] != expected:
        warnings.append((
            "warn", "Musim dan bulan tidak konsisten",
            f"Bulan {MONTH_NAMES[int(row['Month'])]} pada dataset termasuk {SEASON_LABELS[expected]}, "
            f"bukan {SEASON_LABELS[row['Seasons']]}. Samakan agar input konsisten.",
        ))
    return warnings


# ---------------------------------------------------------------------------
# Chart factory
# ---------------------------------------------------------------------------
def fig_hourly(highlight: int | None = None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(hourly_mean.index), y=hourly_mean.values, mode="lines",
        line=dict(color=P["brand"], width=3, shape="spline", smoothing=1.0),
        fill="tozeroy", fillcolor=P["brand_fill"],
        hovertemplate="Jam %{x}:00<br><b>%{y:,.0f}</b> sepeda/jam<extra></extra>",
        name="Rata-rata",
    ))
    fig.add_trace(go.Scatter(
        x=[int(hourly_mean.idxmax())], y=[float(hourly_mean.max())],
        mode="markers", marker=dict(color=P["brand"], size=9, line=dict(color=P["surface"], width=2)),
        hoverinfo="skip", showlegend=False,
    ))
    fig.add_annotation(
        x=int(hourly_mean.idxmax()), y=float(hourly_mean.max()),
        text=f"Puncak {int(hourly_mean.idxmax()):02d}.00 · {fmt(float(hourly_mean.max()))}",
        showarrow=False, yshift=18,
        font=dict(size=11, color=P["brand"], family="Inter, sans-serif"),
        bgcolor=P["surface"], bordercolor=P["border"], borderwidth=1, borderpad=5,
    )
    if highlight is not None:
        fig.add_vline(
            x=highlight, line_width=2, line_dash="dot", line_color=P["brand2"],
            annotation_text=f"{highlight:02d}.00", annotation_position="top",
            annotation_font=dict(size=10, color=P["brand2"]),
        )
        y_val = float(hourly_mean.get(highlight, 0.0))
        fig.add_trace(go.Scatter(
            x=[highlight], y=[y_val], mode="markers",
            marker=dict(color=P["brand2"], size=11, line=dict(color=P["surface"], width=2)),
            hovertemplate=f"Jam {highlight:02d}:00<br><b>{fmt(y_val)}</b> sepeda/jam<extra></extra>",
            showlegend=False,
        ))
    style_fig(fig, height=310)
    fig.update_xaxes(tickmode="array", tickvals=list(range(0, 24, 2)), ticktext=[f"{h:02d}" for h in range(0, 24, 2)])
    fig.update_yaxes(title_text="sepeda/jam")
    return fig


def fig_season() -> go.Figure:
    values = season_mean.values
    fig = go.Figure(go.Bar(
        x=values, y=[SEASON_LABELS[s] for s in SEASON_OPTIONS], orientation="h",
        marker=dict(color=[SEASON_COLORS[s] for s in SEASON_OPTIONS], line=dict(width=0)),
        text=[fmt(v) for v in values], textposition="outside",
        textfont=dict(color=P["text"], size=11),
        hovertemplate="%{y}<br><b>%{x:,.0f}</b> sepeda/jam<extra></extra>",
    ))
    style_fig(fig, height=310)
    fig.update_xaxes(
        title_text="rata-rata sewa per jam", showgrid=True, gridcolor=P["grid"],
        range=[0, float(np.nanmax(values)) * 1.18],
    )
    fig.update_yaxes(showgrid=False)
    fig.update_layout(margin=dict(l=8, r=12, t=10, b=8))
    return fig


def fig_monthly() -> go.Figure:
    values = month_mean.values
    colors = [P["brand"] if v == np.nanmax(values) else P["brand_fill"] for v in values]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=MONTH_SHORT, y=values, marker=dict(color=colors, line=dict(width=0)),
        hovertemplate="%{x}<br><b>%{y:,.0f}</b> sepeda/jam<extra></extra>", name="Rata-rata",
    ))
    fig.add_trace(go.Scatter(
        x=MONTH_SHORT, y=values, mode="lines+markers",
        line=dict(color=P["brand"], width=2.4), marker=dict(size=6, color=P["brand"]),
        hoverinfo="skip", showlegend=False,
    ))
    style_fig(fig, height=300)
    fig.update_yaxes(title_text="sepeda/jam")
    return fig


def fig_correlation(frame: pd.DataFrame) -> go.Figure:
    cols = [TEMP, HUMIDITY, WIND, VISIBILITY, DEW, SOLAR, RAIN, SNOW, "Hour", "Month"]
    corr = frame[cols + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET).sort_values()
    labels = [FEATURE_LABELS.get(c, "Jam" if c == "Hour" else "Bulan") for c in corr.index]
    colors = [P["brand"] if v >= 0 else "#f43f5e" for v in corr.values]
    fig = go.Figure(go.Bar(
        x=corr.values, y=labels, orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:+.2f}" for v in corr.values], textposition="outside",
        textfont=dict(size=10, color=P["muted"]),
        hovertemplate="%{y}<br>korelasi <b>%{x:.3f}</b><extra></extra>",
    ))
    style_fig(fig, height=330)
    fig.update_xaxes(range=[-0.6, 0.85], title_text="koefisien korelasi Pearson", showgrid=True, gridcolor=P["grid"])
    fig.update_yaxes(showgrid=False)
    fig.update_layout(margin=dict(l=8, r=34, t=8, b=8))
    return fig


def fig_corr_matrix(frame: pd.DataFrame) -> go.Figure:
    cols = [
        "Hour", TEMP, HUMIDITY, WIND, VISIBILITY, DEW, SOLAR, RAIN, SNOW,
        TARGET, "Month", "DayOfWeek",
    ]
    corr = frame[cols].corr(numeric_only=True)
    labels = [CORR_LABELS.get(c, c) for c in corr.columns]
    text = [[f"{v:.2f}" for v in row] for row in corr.values]
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=labels, y=labels, zmin=-1, zmax=1,
        colorscale=[[0.0, P["rose"]], [0.5, P["surface2"]], [1.0, P["brand"]]],
        text=text, texttemplate="%{text}",
        textfont=dict(size=9, color=P["text"]),
        hovertemplate="%{y} × %{x}<br>r = <b>%{z:.3f}</b><extra></extra>",
        colorbar=dict(
            thickness=10, outlinewidth=0, len=0.75,
            tickfont=dict(size=10, color=P["muted"]),
        ),
        xgap=2, ygap=2,
    ))
    style_fig(fig, height=560)
    fig.update_xaxes(showgrid=False, tickangle=-32, tickfont=dict(size=10, color=P["muted"]))
    fig.update_yaxes(showgrid=False, autorange="reversed", tickfont=dict(size=10, color=P["muted"]))
    fig.update_layout(margin=dict(l=8, r=8, t=10, b=8), hovermode="closest")
    return fig


def fig_feature_scatter(
    frame: pd.DataFrame, column: str, x_label: str, color: str, bin_size: float = 1.0,
) -> go.Figure:
    sample = frame.sample(min(len(frame), 1400), random_state=42) if len(frame) > 1400 else frame
    binned = (
        frame.assign(_bin=(frame[column] / bin_size).round() * bin_size)
        .groupby("_bin", observed=True)[TARGET].agg(["mean", "count"]).reset_index()
    )
    binned = binned[binned["count"] >= 15]
    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=sample[column], y=sample[TARGET], mode="markers", name="Observasi",
        marker=dict(color=color, size=5, opacity=0.38, line=dict(width=0)),
        hovertemplate=f"{x_label} %{{x:.1f}}<br><b>%{{y:,.0f}}</b> sepeda/jam<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=binned["_bin"], y=binned["mean"], mode="lines", name="Tren rata-rata",
        line=dict(color=P["text"], width=2.4, shape="spline"),
        hovertemplate=f"{x_label} %{{x:.1f}}<br><b>%{{y:,.0f}}</b> sepeda/jam<extra></extra>",
    ))
    style_fig(fig, height=340, showlegend=True)
    fig.update_xaxes(title_text=x_label, showgrid=False)
    fig.update_yaxes(title_text="sepeda/jam")
    return fig


def fig_flag_bar(
    frame: pd.DataFrame, column: str, order: list[str],
    labels: dict[str, str], colors: list[str],
) -> go.Figure:
    means = frame.groupby(column)[TARGET].mean()
    values = [float(means.get(key, np.nan)) for key in order]
    fig = go.Figure(go.Bar(
        x=[labels[key] for key in order], y=values, width=0.5,
        marker=dict(color=colors, line=dict(width=0)),
        text=[fmt(v) if not np.isnan(v) else "\u2013" for v in values],
        textposition="outside", textfont=dict(size=11, color=P["text"]),
        hovertemplate="%{x}<br><b>%{y:,.0f}</b> sepeda/jam<extra></extra>",
    ))
    style_fig(fig, height=300)
    fig.update_yaxes(title_text="sepeda/jam")
    fig.update_xaxes(showgrid=False)
    fig.update_layout(margin=dict(l=8, r=8, t=30, b=8))
    return fig


def fig_target_hist() -> go.Figure:
    fig = go.Figure(go.Histogram(
        x=df[TARGET], nbinsx=48,
        marker=dict(color=P["brand"], opacity=0.55, line=dict(width=0)),
        hovertemplate="%{x} sepeda/jam<br><b>%{y}</b> observasi<extra></extra>",
    ))
    for value, label, color in [
        (MEDIAN, f"Median {fmt(MEDIAN)}", P["brand2"]),
        (TARGET_MEAN, f"Rata-rata {fmt(TARGET_MEAN)}", P["amber"]),
        (Q3, f"Q3 {fmt(Q3)}", P["rose"]),
    ]:
        fig.add_vline(
            x=value, line_width=1.6, line_dash="dash", line_color=color,
            annotation_text=label, annotation_position="top",
            annotation_font=dict(size=10, color=color),
        )
    style_fig(fig, height=330)
    fig.update_xaxes(title_text="sepeda/jam", showgrid=False)
    fig.update_yaxes(title_text="jumlah observasi")
    fig.update_layout(margin=dict(l=8, r=8, t=28, b=8))
    return fig


def fig_scatter(frame: pd.DataFrame) -> go.Figure:
    sample = frame.sample(min(len(frame), 1400), random_state=42) if len(frame) > 1400 else frame
    fig = go.Figure()
    for season in SEASON_OPTIONS:
        part = sample[sample["Seasons"] == season]
        if part.empty:
            continue
        fig.add_trace(go.Scattergl(
            x=part[TEMP], y=part[TARGET], mode="markers", name=SEASON_LABELS[season],
            marker=dict(color=SEASON_COLORS[season], size=5, opacity=0.55, line=dict(width=0)),
            hovertemplate=f"{SEASON_LABELS[season]}<br>Suhu %{{x:.1f}} °C<br><b>%{{y:,.0f}}</b> sepeda/jam<extra></extra>",
        ))
    binned = (
        frame.assign(_bin=frame[TEMP].round(0))
        .groupby("_bin", observed=True)[TARGET].mean().reset_index()
    )
    fig.add_trace(go.Scatter(
        x=binned["_bin"], y=binned[TARGET], mode="lines",
        line=dict(color=P["text"], width=2.6, shape="spline"), name="Tren rata-rata",
        hovertemplate="Suhu %{x:.0f} °C<br><b>%{y:,.0f}</b> sepeda/jam<extra></extra>",
    ))
    style_fig(fig, height=350, showlegend=True)
    fig.update_xaxes(title_text="suhu udara (°C)", showgrid=False)
    fig.update_yaxes(title_text="sepeda/jam")
    return fig


def fig_hour_season(frame: pd.DataFrame) -> go.Figure:
    pivot = frame.groupby(["Hour", "Seasons"])[TARGET].mean().unstack("Seasons")
    fig = go.Figure()
    for season in SEASON_OPTIONS:
        if season not in pivot.columns:
            continue
        fig.add_trace(go.Scatter(
            x=pivot.index, y=pivot[season], mode="lines", name=SEASON_LABELS[season],
            line=dict(color=SEASON_COLORS[season], width=2.4, shape="spline", smoothing=0.8),
            hovertemplate=f"{SEASON_LABELS[season]} · jam %{{x}}:00<br><b>%{{y:,.0f}}</b> sepeda/jam<extra></extra>",
        ))
    style_fig(fig, height=340, showlegend=True)
    fig.update_xaxes(tickmode="array", tickvals=list(range(0, 24, 3)), ticktext=[f"{h:02d}" for h in range(0, 24, 3)])
    fig.update_yaxes(title_text="sepeda/jam")
    return fig


def fig_gauge(pred: float) -> go.Figure:
    steps = [
        {"range": [0, Q1], "color": "rgba(16, 185, 129, 0.18)"},
        {"range": [Q1, MEDIAN], "color": "rgba(245, 158, 11, 0.18)"},
        {"range": [MEDIAN, Q3], "color": "rgba(249, 115, 22, 0.18)"},
        {"range": [Q3, TARGET_MAX], "color": "rgba(244, 63, 94, 0.18)"},
    ]
    fig = go.Figure(go.Indicator(
        mode="gauge",
        value=pred,
        gauge=dict(
            axis=dict(
                range=[0, TARGET_MAX], tickwidth=0,
                tickfont=dict(size=9, color=P["muted"]),
                tickvals=[0, Q1, MEDIAN, Q3, TARGET_MAX],
                ticktext=["0", fmt(Q1), fmt(MEDIAN), fmt(Q3), fmt(TARGET_MAX)],
            ),
            bar=dict(color=P["brand"], thickness=0.3),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=steps,
            threshold=dict(
                line=dict(color=P["text"], width=3), thickness=0.8, value=pred,
            ),
        ),
        domain=dict(x=[0, 1], y=[0, 1]),
    ))
    fig.update_layout(
        height=210, margin=dict(l=16, r=16, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=P["text"]),
    )
    return fig


def fig_radar(row: dict) -> go.Figure:
    specs = [
        ("Suhu", TEMP, -20, 45),
        ("Kelembapan", HUMIDITY, 0, 100),
        ("Angin", WIND, 0, 10),
        ("Radiasi", SOLAR, 0, 3.6),
        ("Visibilitas", VISIBILITY, 0, 2000),
        ("Hujan", RAIN, 0, 40),
    ]
    theta = [s[0] for s in specs]

    def norm(value: float, low: float, high: float) -> float:
        return max(0.0, min(100.0, (value - low) / (high - low) * 100))

    current = [norm(float(row[f]), lo, hi) for _, f, lo, hi in specs]
    average = [norm(float(df[f].mean()), lo, hi) for _, f, lo, hi in specs]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=average + [average[0]], theta=theta + [theta[0]], mode="lines",
        fill="toself", fillcolor="rgba(148, 163, 184, 0.12)",
        line=dict(color=P["muted"], width=1.4, dash="dot"), name="Rata-rata data",
        hovertemplate="%{theta}: %{r:.0f}/100<extra>Rata-rata data</extra>",
    ))
    fig.add_trace(go.Scatterpolar(
        r=current + [current[0]], theta=theta + [theta[0]], mode="lines+markers",
        fill="toself", fillcolor=P["brand_fill"],
        line=dict(color=P["brand"], width=2.4), marker=dict(size=5, color=P["brand"]),
        name="Kondisi saat ini",
        hovertemplate="%{theta}: %{r:.0f}/100<extra>Kondisi saat ini</extra>",
    ))
    fig.update_layout(
        height=300, margin=dict(l=30, r=30, t=28, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=P["text"], size=11),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, x=0.5, xanchor="center",
                    font=dict(size=10, color=P["muted"]), bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_polars(
        bgcolor="rgba(0,0,0,0)",
        radialaxis=dict(range=[0, 100], showticklabels=False, gridcolor=P["grid"], linecolor=P["border"]),
        angularaxis=dict(gridcolor=P["grid"], linecolor=P["border"], tickfont=dict(color=P["muted"], size=10)),
    )
    return fig


def fig_history(history: list[dict]) -> go.Figure:
    labels = [f"Uji {i + 1}" for i in range(len(history))]
    values = [h["prediksi"] for h in history]
    colors = [CATEGORY_COLORS.get(h["kategori"], P["brand"]) for h in history]
    fig = go.Figure(go.Bar(
        x=labels, y=values, marker=dict(color=colors, line=dict(width=0)),
        text=[fmt(v) for v in values], textposition="outside",
        textfont=dict(size=10, color=P["muted"]),
        customdata=[[h["jam"], h["musim"], h["kategori"]] for h in history],
        hovertemplate="%{x}<br>Jam %{customdata[0]} · %{customdata[1]}<br>"
                      "<b>%{y:,.0f}</b> sepeda/jam · %{customdata[2]}<extra></extra>",
    ))
    fig.add_hline(y=TARGET_MEAN, line_dash="dash", line_color=P["muted"], line_width=1,
                  annotation_text=f"rata-rata data {fmt(TARGET_MEAN)}",
                  annotation_font=dict(size=9, color=P["muted"]))
    style_fig(fig, height=280)
    fig.update_yaxes(title_text="sepeda/jam")
    fig.update_layout(margin=dict(l=8, r=8, t=26, b=8))
    return fig


def fig_model_rmse(frame: pd.DataFrame) -> go.Figure:
    ordered = frame.sort_values("RMSE CV", ascending=True)
    best_name = MODEL_NAME
    labels = [("★ " if m == best_name else "") + m for m in ordered["Model"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=ordered["RMSE CV"], y=labels, orientation="h", name="RMSE CV",
        marker=dict(color=P["brand"], line=dict(width=0)),
        hovertemplate="%{y}<br>RMSE CV <b>%{x:,.1f}</b><extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=ordered["RMSE uji"], y=labels, orientation="h", name="RMSE uji",
        marker=dict(color=P["indigo"], line=dict(width=0)),
        hovertemplate="%{y}<br>RMSE uji <b>%{x:,.1f}</b><extra></extra>",
    ))
    style_fig(fig, height=390, showlegend=True)
    fig.update_xaxes(title_text="RMSE (semakin kecil semakin baik)", showgrid=True, gridcolor=P["grid"])
    fig.update_yaxes(showgrid=False, tickfont=dict(size=10))
    fig.update_layout(barmode="group", margin=dict(l=8, r=8, t=10, b=8))
    return fig


def fig_model_r2(frame: pd.DataFrame) -> go.Figure:
    ordered = frame.sort_values("R2 uji", ascending=True)
    labels = [("★ " if m == MODEL_NAME else "") + m for m in ordered["Model"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=ordered["R2 latih"], y=labels, orientation="h", name="R² latih",
        marker=dict(color=P["indigo"], line=dict(width=0)),
        hovertemplate="%{y}<br>R² latih <b>%{x:.3f}</b><extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=ordered["R2 uji"], y=labels, orientation="h", name="R² uji",
        marker=dict(color=P["brand"], line=dict(width=0)),
        hovertemplate="%{y}<br>R² uji <b>%{x:.3f}</b><extra></extra>",
    ))
    style_fig(fig, height=390, showlegend=True)
    fig.update_xaxes(range=[-0.05, 1.0], title_text="R² (semakin dekat 1 semakin baik)", showgrid=True, gridcolor=P["grid"])
    fig.update_yaxes(showgrid=False, tickfont=dict(size=10))
    fig.update_layout(barmode="group", margin=dict(l=8, r=8, t=10, b=8))
    return fig


# ---------------------------------------------------------------------------
# Navbar
# ---------------------------------------------------------------------------
if "goto_page" in st.session_state:
    st.session_state["nav"] = st.session_state.pop("goto_page")

if "nav" not in st.session_state:
    st.session_state["nav"] = "Ringkasan"
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault("history", [])

with st.container(key="navbar"):
    nav_brand, nav_pages, nav_theme = st.columns([2.05, 2.9, 0.75], vertical_alignment="center")
    with nav_brand:
        st.html(
            '<div class="sb-brand">'
            '<div class="sb-brand-mark">' + icon("bike", 23) + '</div>'
            '<div><div class="sb-brand-name">Seoul Bike</div>'
            '<div class="sb-brand-sub">Demand dashboard · PjBL ML</div></div></div>'
        )
    with nav_pages:
        st.segmented_control(
            "Halaman", PAGES, key="nav", label_visibility="collapsed",
            width="stretch",
        )
    with nav_theme:
        is_dark = st.session_state["theme"] == "Gelap"
        with st.container(key="theme_toggle"):
            if st.button(
                "Ganti tema",
                icon=":material/light_mode:" if is_dark else ":material/dark_mode:",
                key="theme_toggle_btn",
            ):
                st.session_state["theme"] = "Terang" if is_dark else "Gelap"
                st.rerun()

page = st.session_state.get("nav", "Ringkasan")


def goto_page(target: str) -> None:
    st.session_state["goto_page"] = target
    st.rerun()


# ---------------------------------------------------------------------------
# Halaman: Ringkasan
# ---------------------------------------------------------------------------
def render_overview() -> None:
    st.html(
        '<div class="sb-hero">'
        '<div class="kicker">' + icon("spark", 14) + ' Seoul Bike Sharing Demand</div>'
        '<h1>Setiap jam punya ceritanya.<br>Lihat permintaan sewa sepeda dalam satu pandangan.</h1>'
        '<p>Dashboard interaktif untuk membaca pola permintaan sewa sepeda Seoul berdasarkan jam, '
        'musim, dan cuaca — sekaligus mencoba prediksi model regresi terbaik dari penelitian ini.</p>'
        '<div class="badges">'
        '<span class="sb-badge-hero">🚲 8.760 observasi</span>'
        '<span class="sb-badge-hero">📅 Des 2017 – Nov 2018</span>'
        '<span class="sb-badge-hero">✨ Polinomial derajat 2 + Ridge</span>'
        '</div></div>'
    )

    cta1, cta2, _ = st.columns([1.25, 1.3, 4.5], gap="small")
    with cta1:
        if st.button("Mulai prediksi", icon=":material/bolt:", type="primary", width="stretch"):
            goto_page("Prediksi")
    with cta2:
        if st.button("Jelajahi data", icon=":material/insights:", width="stretch"):
            goto_page("Analisis Data")

    r2_text = f"{best['R2 uji']:.3f}" if best is not None else "0,651"
    mae_text = fmt(best["MAE uji"]) if best is not None else "278"
    kpi_grid([
        kpi("database", "teal", "Total observasi", "8.760", "365 hari × 24 jam"),
        kpi("chart", "indigo", "Rata-rata sewa", f"{fmt(TARGET_MEAN)} <small>sepeda/jam</small>",
            f"≈ {fmt(daily_mean)} sepeda per hari"),
        kpi("clock", "amber", "Jam tersibuk", f"{PEAK_HOUR:02d}.00",
            f"{fmt(PEAK_VALUE)} sepeda/jam"),
        kpi("target", "rose", "R² data uji", r2_text, f"MAE {mae_text} sepeda/jam"),
    ])

    section("Pola permintaan", "Kapan sepeda paling banyak disewa?",
            "Rata-rata permintaan per jam dan per musim pada seluruh periode data.")
    chart_card("chart_hourly", "Permintaan per jam", "Puncak terjadi pada jam berangkat dan pulang kerja.",
               fig_hourly(), tag="per jam")
    month_col, season_col = st.columns([1.55, 1.0], gap="medium")
    with month_col:
        chart_card("chart_monthly", "Tren bulanan", "Permintaan memuncak di pertengahan tahun.",
                   fig_monthly(), tag="12 bulan")
    with season_col:
        chart_card("chart_season", "Rata-rata per musim", "Musim panas paling ramai, musim dingin paling sepi.",
                   fig_season(), tag="4 musim")

    section("Sorotan", "Tiga hal yang perlu kamu tahu",
            "Insight singkat dari dataset Seoul Bike Sharing Demand.")
    st.html(
        '<div class="sb-insight-grid">'
        '<div class="sb-insight"><div class="icon">' + icon("clock", 18) + '</div>'
        '<h4>Dua puncak harian</h4><p>Permintaan melonjak pukul <b>08.00</b> dan <b>18.00</b>. '
        f'Puncak tertinggi ada di pukul {PEAK_HOUR:02d}.00 dengan rata-rata {fmt(PEAK_VALUE)} sepeda/jam.</p></div>'
        '<div class="sb-insight"><div class="icon">' + icon("sun", 18) + '</div>'
        '<h4>Musim panas mendominasi</h4><p>Rata-rata musim panas <b>'
        f'{fmt(float(season_mean["Summer"]))}</b> sepeda/jam, sekitar '
        f'{float(season_mean["Summer"] / season_mean["Winter"]):.1f}× musim dingin '
        f'({fmt(float(season_mean["Winter"]))} sepeda/jam).</p></div>'
        '<div class="sb-insight"><div class="icon">' + icon("thermo", 18) + '</div>'
        '<h4>Cuaca ikut menentukan</h4><p>Suhu dan jam menjadi sinyal terkuat. Hujan dan salju '
        'menekan permintaan, sedangkan visibilitas rendah biasanya muncul saat cuaca buruk.</p></div>'
        '</div>'
    )

    section("Model", "Model yang dipakai aplikasi",
            "Model linear terbaik berdasarkan RMSE validasi silang.")
    model_col, note_col = st.columns([1.45, 1.0], gap="medium")
    with model_col:
        with st.container(border=True):
            st.html(
                f'<div class="sb-chart-head"><div><h3>{MODEL_NAME}</h3>'
                '<p>Regresi linear dengan suku kuadrat, interaksi fitur, dan penalti Ridge.</p></div>'
                '<span class="sb-chart-tag">model final</span></div>'
            )
            if best is not None:
                st.html(
                    '<div class="sb-kpi-grid" style="grid-template-columns:repeat(3,minmax(0,1fr));margin-bottom:2px;">'
                    + kpi("chart", "teal", "RMSE uji", fmt(best["RMSE uji"]), "sepeda/jam")
                    + kpi("chart", "indigo", "MAE uji", fmt(best["MAE uji"]), "sepeda/jam")
                    + kpi("target", "amber", "R² uji", f"{best['R2 uji']:.3f}", "variasi terjelaskan")
                    + '</div>'
                )
            if st.button("Lihat perbandingan model", icon=":material/leaderboard:", width="stretch"):
                goto_page("Performa Model")
    with note_col:
        with st.container(border=True):
            st.html(
                '<div class="sb-chart-head"><div><h3>Cara membaca dashboard</h3>'
                '<p>Semua angka dihitung dari dataset yang sama dengan laporan.</p></div></div>'
                '<div style="color:var(--sb-muted);font-size:.84rem;line-height:1.7;margin-top:6px;">'
                '<b style="color:var(--sb-text);">1. Ringkasan</b> — pola umum permintaan.<br>'
                '<b style="color:var(--sb-text);">2. Prediksi</b> — isi kondisi, lihat estimasi langsung.<br>'
                '<b style="color:var(--sb-text);">3. Analisis Data</b> — filter musim dan jam.<br>'
                '<b style="color:var(--sb-text);">4. Performa Model</b> — metrik dan perbandingan.<br><br>'
                'Gunakan tombol <b style="color:var(--sb-text);">☀️ Terang / 🌙 Gelap</b> di navbar untuk mengganti tema.'
                '</div>'
            )


# ---------------------------------------------------------------------------
# Halaman: Prediksi
# ---------------------------------------------------------------------------
def render_prediction() -> None:
    section("Simulator", "Prediksi permintaan sewa",
            "Ubah kondisi di bawah — hasil prediksi, kategori, dan peringatan langsung diperbarui.")

    with st.container(border=True):
        head_col, reset_col = st.columns([5, 1.1], vertical_alignment="center")
        with head_col:
            st.html(
                '<div class="sb-chart-head"><div><h3>Skenario cepat</h3>'
                '<p>Klik untuk mengisi form dengan kondisi yang sudah disiapkan.</p></div></div>'
            )
        with reset_col:
            if st.button("Reset", icon=":material/restart_alt:", width="stretch"):
                for key, value in DEFAULTS.items():
                    st.session_state[key] = value
                st.rerun()

        with st.container(horizontal=True, wrap=True):
            preset_icons = {
                "Pagi sibuk": ":material/wb_sunny:", "Sore sibuk": ":material/wb_twilight:",
                "Malam sepi": ":material/nightlight:", "Hujan": ":material/rainy:",
                "Dingin": ":material/ac_unit:", "Akhir pekan": ":material/weekend:",
            }
            for name, values in PRESETS.items():
                if st.button(name, key=f"preset_{name}", icon=preset_icons.get(name), width="content"):
                    for key, value in values.items():
                        st.session_state[key] = value
                    st.rerun()

    left, right = st.columns([1.04, 0.96], gap="medium")

    with left:
        with st.container(border=True):
            st.html(
                '<div class="sb-chart-head"><div><h3>Atur kondisi</h3>'
                '<p>Waktu, kalender, dan cuaca saat sepeda akan disewa.</p></div>'
                '<span class="sb-chart-tag">input</span></div>'
            )
            st.markdown("**Waktu & kalender**")
            w1, w2 = st.columns(2)
            with w1:
                st.slider("Jam", 0, 23, key="hour", help="Jam dalam sehari (0–23).")
            with w2:
                st.selectbox("Bulan", list(range(1, 13)), key="month",
                             format_func=lambda m: MONTH_NAMES[m])
            c1, c2 = st.columns(2)
            with c1:
                st.selectbox("Hari", list(range(7)), key="day_of_week",
                             format_func=lambda d: DAY_NAMES[d])
            with c2:
                st.selectbox("Musim", SEASON_OPTIONS, key="season",
                             format_func=lambda s: SEASON_LABELS[s])
            c3, c4 = st.columns(2)
            with c3:
                st.segmented_control("Hari libur", HOLIDAY_OPTIONS, key="holiday",
                                     width="stretch",
                                     format_func=lambda v: "Libur" if v == "Holiday" else "Hari biasa")
            with c4:
                st.segmented_control("Layanan beroperasi", ["Yes", "No"], key="functioning",
                                     width="stretch",
                                     format_func=lambda v: "Beroperasi" if v == "Yes" else "Tutup")

            st.markdown("**Kondisi cuaca**")
            q1, q2 = st.columns(2)
            with q1:
                st.slider("Suhu udara (°C)", -20.0, 45.0, step=0.5, key="temperature")
                st.slider("Kelembapan (%)", 0, 100, key="humidity")
                st.slider("Kecepatan angin (m/s)", 0.0, 10.0, step=0.1, key="wind_speed")
                st.slider("Jarak pandang (10 m)", 0, 2000, step=50, key="visibility",
                          help="2000 berarti 20.000 m atau 20 km.")
            with q2:
                st.slider("Suhu titik embun (°C)", -35.0, 35.0, step=0.5, key="dew_point",
                          help="Biasanya sedikit di bawah suhu udara.")
                st.slider("Radiasi matahari (MJ/m²)", 0.0, 3.6, step=0.05, key="solar")
                st.slider("Curah hujan (mm)", 0.0, 40.0, step=0.5, key="rainfall")
                st.slider("Salju (cm)", 0.0, 10.0, step=0.5, key="snowfall")

    row = current_row()
    with st.spinner("Menghitung prediksi..."):
        raw_prediction = float(predict_rentals(model, pd.DataFrame([row]))[0])
    prediction = max(0.0, raw_prediction)
    if row["Functioning Day"] == "No":
        prediction = 0.0
    category = demand_category(prediction)
    cat_color = CATEGORY_COLORS.get(category, P["brand"])
    percentile = float((df[TARGET] <= prediction).mean() * 100)
    diff = prediction - TARGET_MEAN
    diff_pct = (diff / TARGET_MEAN * 100) if TARGET_MEAN else 0.0
    diff_word = "di atas" if diff >= 0 else "di bawah"
    hour_avg = float(hourly_mean.get(int(row["Hour"]), 0.0))
    hour_diff = ((prediction - hour_avg) / hour_avg * 100) if hour_avg else 0.0
    warnings = prediction_warnings(row, raw_prediction, prediction, row["Functioning Day"])

    with right:
        st.html(
            '<div class="sb-result">'
            '<div class="label">Perkiraan jumlah sewa</div>'
            f'<div class="value">{fmt(prediction)}</div>'
            '<div class="unit">sepeda / jam</div>'
            '<div class="pills">'
            f'<span class="sb-result-pill"><span class="dot" style="background:{cat_color}"></span>'
            f'Permintaan {category.lower()}</span>'
            f'<span class="sb-result-pill">Persentil {percentile:.0f}</span>'
            f'<span class="sb-result-pill">Rata-rata data {fmt(TARGET_MEAN)}</span>'
            '</div>'
            f'<div class="meta">Prediksi ini <b>{fmt(abs(diff))}</b> sepeda/jam '
            f'({abs(diff_pct):.0f}%) <b>{diff_word}</b> rata-rata dataset. '
            f'Rata-rata pada jam {int(row["Hour"]):02d}.00 adalah <b>{fmt(hour_avg)}</b> sepeda/jam.</div>'
            '</div>'
        )
        with st.container(border=True):
            st.html(
                '<div class="sb-chart-head"><div><h3>Posisi prediksi</h3>'
                '<p>Skala 0 sampai 3.556 sepeda/jam, dibagi menurut kuartil data.</p></div></div>'
            )
            st.plotly_chart(fig_gauge(prediction), width="stretch", theme=None,
                            config={"displayModeBar": False, "responsive": True})
            st.html(
                '<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 10px;'
                'font-size:.7rem;color:var(--sb-muted);margin-top:-4px;">'
                f'<span>● Rendah &lt; {fmt(Q1)}</span>'
                f'<span>● Sedang {fmt(Q1)}–{fmt(MEDIAN)}</span>'
                f'<span>● Tinggi {fmt(MEDIAN)}–{fmt(Q3)}</span>'
                f'<span>● Sangat tinggi ≥ {fmt(Q3)}</span></div>'
            )
        if warnings:
            st.html("".join(alert_html(kind, title, text) for kind, title, text in warnings))
        else:
            st.html(alert_html("ok", "Input masih wajar",
                               "Semua nilai berada dalam rentang data latih dan konsisten."))

        if st.button("Simpan skenario ke riwayat", icon=":material/bookmark_add:",
                     type="primary", width="stretch"):
            entry = {
                "waktu": datetime.now().strftime("%d/%m/%Y %H:%M"),
                "hari": DAY_NAMES[int(row["DayOfWeek"])],
                "bulan": MONTH_NAMES[int(row["Month"])],
                "jam": f"{int(row['Hour']):02d}:00",
                "musim": SEASON_LABELS[row["Seasons"]],
                "libur": "Libur" if row["Holiday"] == "Holiday" else "Hari biasa",
                "beroperasi": row["Functioning Day"],
                "suhu": float(row[TEMP]),
                "kelembapan": int(row[HUMIDITY]),
                "hujan": float(row[RAIN]),
                "prediksi": int(round(prediction)),
                "kategori": category,
            }
            st.session_state["history"].append(entry)
            st.toast("Skenario disimpan ke riwayat.", icon="✅")

    section("Konteks", "Bagaimana kondisi ini dibandingkan data?",
            "Grafik interaktif: hover untuk detail, klik legenda untuk menyembunyikan seri.")
    tab_hour, tab_profile, tab_history = st.tabs(["Konteks jam", "Profil kondisi", "Riwayat pengujian"])

    with tab_hour:
        chart_card(
            "chart_pred_hour", "Rata-rata permintaan per jam",
            "Garis putus-putus menunjukkan jam yang sedang diprediksi.",
            fig_hourly(highlight=int(row["Hour"])), tag="interaktif",
        )
        st.caption("Tip: ubah slider **Jam** untuk melihat posisi prediksi bergerak mengikuti jam.")

    with tab_profile:
        profile_left, profile_right = st.columns([1.0, 1.0], gap="medium")
        with profile_left:
            chart_card(
                "chart_radar", "Profil kondisi vs rata-rata data",
                "Semua indikator dinormalisasi ke skala 0–100.",
                fig_radar(row), tag="profil",
            )
        with profile_right:
            with st.container(border=True):
                st.html(
                    '<div class="sb-chart-head"><div><h3>Ringkasan input</h3>'
                    '<p>Nilai yang dikirim ke model.</p></div></div>'
                )
                summary_rows = [
                    ("Jam", f"{int(row['Hour']):02d}:00"),
                    ("Hari", DAY_NAMES[int(row["DayOfWeek"])]),
                    ("Bulan", MONTH_NAMES[int(row["Month"])]),
                    ("Musim", SEASON_LABELS[row["Seasons"]]),
                    ("Hari libur", "Libur" if row["Holiday"] == "Holiday" else "Hari biasa"),
                    ("Layanan", "Beroperasi" if row["Functioning Day"] == "Yes" else "Tutup"),
                    ("Suhu", f"{row[TEMP]:.1f} °C"),
                    ("Kelembapan", f"{int(row[HUMIDITY])}%"),
                    ("Angin", f"{row[WIND]:.1f} m/s"),
                    ("Radiasi", f"{row[SOLAR]:.2f} MJ/m²"),
                    ("Hujan", f"{row[RAIN]:.1f} mm"),
                    ("Salju", f"{row[SNOW]:.1f} cm"),
                ]
                body = "".join(
                    f"<tr><td>{key}</td><td class='num'><b>{value}</b></td></tr>"
                    for key, value in summary_rows
                )
                st.html(
                    '<div class="sb-table-wrap" style="max-height:330px;">'
                    '<table class="sb-table"><thead><tr><th>Fitur</th><th class="num">Nilai</th></tr></thead>'
                    f'<tbody>{body}</tbody></table></div>'
                )

    with tab_history:
        history = st.session_state.get("history", [])
        if not history:
            st.html(
                '<div class="sb-empty"><div class="big">🗂️</div>'
                '<b>Belum ada skenario tersimpan</b>'
                '<p style="margin:6px 0 0;">Atur kondisi di atas, lalu tekan '
                '<b>Simpan skenario ke riwayat</b>. Riwayat bisa diunduh sebagai CSV untuk lampiran laporan.</p></div>'
            )
        else:
            chart_card(
                "chart_history", "Perbandingan hasil pengujian",
                "Setiap batang adalah satu skenario yang kamu simpan.",
                fig_history(history), tag=f"{len(history)} skenario",
            )
            rows = []
            for item in reversed(history):
                rows.append(
                    "<tr>"
                    f"<td>{item['waktu']}</td>"
                    f"<td>{item['hari']}, {item['bulan']}</td>"
                    f"<td>{item['jam']}</td>"
                    f"<td>{item['musim']}</td>"
                    f"<td class='num'>{item['suhu']:.1f} °C</td>"
                    f"<td class='num'>{item['kelembapan']}%</td>"
                    f"<td class='num'><b>{fmt(item['prediksi'])}</b></td>"
                    f"<td>{category_badge(item['kategori'])}</td>"
                    "</tr>"
                )
            st.html(
                '<div class="sb-table-wrap">'
                '<table class="sb-table"><thead><tr>'
                '<th>Waktu uji</th><th>Hari</th><th>Jam</th><th>Musim</th>'
                '<th class="num">Suhu</th><th class="num">Kelembapan</th>'
                '<th class="num">Prediksi</th><th>Kategori</th>'
                '</tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table></div>'
            )
            dl1, dl2 = st.columns([1.4, 1.0], gap="small")
            with dl1:
                history_df = pd.DataFrame(history)
                st.download_button(
                    "Unduh riwayat (CSV)",
                    data=history_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="riwayat_prediksi_seoul_bike.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                )
            with dl2:
                if st.button("Hapus riwayat", icon=":material/delete:", width="stretch"):
                    st.session_state["history"] = []
                    st.rerun()


# ---------------------------------------------------------------------------
# Halaman: Analisis Data
# ---------------------------------------------------------------------------
def render_analysis() -> None:
    section("Eksplorasi", "Analisis data interaktif",
            "Pilih musim dan rentang jam, lalu lihat bagaimana pola permintaan berubah.")

    with st.container(border=True):
        f1, f2 = st.columns([1.15, 1.0], gap="medium", vertical_alignment="bottom")
        with f1:
            selected_seasons = st.pills(
                "Musim", SEASON_OPTIONS, selection_mode="multi",
                default=SEASON_OPTIONS, key="analysis_seasons", width="stretch",
                format_func=lambda s: SEASON_LABELS[s],
                help="Pilih satu atau beberapa musim. Jika tidak ada yang dipilih, semua musim ditampilkan.",
            )
        with f2:
            hour_range = st.slider("Rentang jam", 0, 23, (0, 23), key="analysis_hours")
    if not selected_seasons:
        selected_seasons = SEASON_OPTIONS
    filtered = df[
        df["Seasons"].isin(selected_seasons)
        & df["Hour"].between(hour_range[0], hour_range[1])
    ]
    if filtered.empty:
        st.warning("Tidak ada data pada kombinasi filter ini.")
        return

    kpi_grid([
        kpi("database", "teal", "Observasi terfilter", fmt(len(filtered)),
            f"dari total {fmt(len(df))} baris"),
        kpi("chart", "indigo", "Rata-rata permintaan", fmt(filtered[TARGET].mean()),
            "sepeda/jam"),
        kpi("clock", "amber", "Jam tersibuk", f"{int(filtered.groupby('Hour')[TARGET].mean().idxmax()):02d}.00",
            f"{fmt(filtered.groupby('Hour')[TARGET].mean().max())} sepeda/jam"),
        kpi("thermo", "rose", "Suhu rata-rata", f"{filtered[TEMP].mean():.1f} °C",
            f"{fmt(filtered[TARGET].max())} sepeda/jam maksimum"),
    ])

    chart_card(
        "chart_hour_season", "Permintaan per jam menurut musim",
        "Bandingkan bentuk kurva harian antarmusim yang dipilih.",
        fig_hour_season(filtered), tag="multi-seri",
    )
    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        chart_card(
            "chart_scatter", "Suhu vs permintaan",
            "Setiap titik satu observasi; garis gelap adalah tren rata-rata.",
            fig_scatter(filtered), tag="sebaran",
        )
    with col_b:
        chart_card(
            "chart_humidity", "Kelembapan vs permintaan",
            "Makin lembap udaranya, permintaan cenderung menurun.",
            fig_feature_scatter(filtered, HUMIDITY, "kelembapan (%)", P["brand"], bin_size=2),
            tag="sebaran",
        )
    col_e, col_f = st.columns(2, gap="medium")
    with col_e:
        chart_card(
            "chart_rain", "Curah hujan vs permintaan",
            "Sebagian besar jam tanpa hujan; garis mengikuti rata-rata pada curah hujan yang cukup terwakili.",
            fig_feature_scatter(filtered, RAIN, "curah hujan (mm)", P["brand2"]),
            tag="sebaran",
        )
    with col_f:
        chart_card(
            "chart_hist", "Distribusi permintaan",
            "Sebaran target beserta median, rata-rata, dan kuartil atas.",
            fig_target_hist(), tag="distribusi",
        )
    col_c, col_d = st.columns([1.3, 1.0], gap="medium")
    with col_c:
        month_filtered = filtered.groupby("Month")[TARGET].mean().reindex(range(1, 13))
        fig_month = go.Figure(go.Bar(
            x=MONTH_SHORT, y=month_filtered.values,
            marker=dict(color=P["brand"], line=dict(width=0)),
            hovertemplate="%{x}<br><b>%{y:,.0f}</b> sepeda/jam<extra></extra>",
        ))
        style_fig(fig_month, height=330)
        fig_month.update_yaxes(title_text="sepeda/jam")
        chart_card("chart_month_filtered", "Rata-rata per bulan",
                   "Dihitung dari data yang sudah difilter.", fig_month, tag="tren")
    with col_d:
        chart_card(
            "chart_corr", "Korelasi dengan jumlah sewa",
            "Nilai positif berarti searah, negatif berarti berlawanan.",
            fig_correlation(filtered), tag="korelasi",
        )
    chart_card(
        "chart_corr_matrix", "Matriks korelasi antarvariabel",
        "Seluruh fitur numerik dalam satu tampilan, seperti pada notebook EDA. "
        "Nilai mendekati 1 atau -1 berarti hubungan linear kuat.",
        fig_corr_matrix(filtered), tag="heatmap",
    )
    col_g, col_h = st.columns(2, gap="medium")
    with col_g:
        chart_card(
            "chart_operational", "Hari operasional",
            "Rata-rata permintaan saat layanan beroperasi dibandingkan saat tutup.",
            fig_flag_bar(
                filtered, "Functioning Day", ["Yes", "No"],
                {"Yes": "Beroperasi", "No": "Tutup"}, [P["brand"], P["rose"]],
            ),
            tag="kategori",
        )
    with col_h:
        chart_card(
            "chart_holiday", "Hari libur",
            "Rata-rata permintaan pada hari biasa dibandingkan hari libur.",
            fig_flag_bar(
                filtered, "Holiday", ["No Holiday", "Holiday"],
                {"No Holiday": "Hari biasa", "Holiday": "Libur"}, [P["brand2"], P["amber"]],
            ),
            tag="kategori",
        )

    avg = filtered[TARGET].mean()
    sum_avg = filtered[filtered["Seasons"] == "Summer"][TARGET].mean()
    win_avg = filtered[filtered["Seasons"] == "Winter"][TARGET].mean()
    insight = (
        f"Rata-rata permintaan pada filter ini adalah <b>{fmt(avg)} sepeda/jam</b>. "
        f"Jam tersibuk ada di pukul <b>{int(filtered.groupby('Hour')[TARGET].mean().idxmax()):02d}.00</b>."
    )
    if not (np.isnan(sum_avg) or np.isnan(win_avg)) and win_avg > 0:
        insight += (
            f" Musim panas tercatat <b>{sum_avg / win_avg:.1f}×</b> lebih ramai "
            f"daripada musim dingin."
        )
    st.html(alert_html("info", "Bacaan cepat", insight))

    section(
        "Data", "Cuplikan dataset dan perhitungannya",
        "Tabel mentah seperti df.head() pada notebook, dilengkapi ringkasan yang dipakai di laporan.",
    )
    kpi_grid([
        kpi("database", "teal", "Baris data", fmt(len(df)), "observasi per jam"),
        kpi("layers", "indigo", "Kolom", str(len(RAW_COLUMNS)), "termasuk tanggal dan target"),
        kpi("check", "amber", "Missing values",
            fmt(int(df[RAW_COLUMNS].isna().sum().sum())), "seluruh kolom"),
        kpi("alert", "rose", "Data duplikat",
            fmt(int(df[RAW_COLUMNS].duplicated().sum())), "baris identik"),
    ])

    tab_data, tab_stats, tab_season = st.tabs(
        ["Cuplikan data", "Statistik deskriptif", "Perhitungan per musim"]
    )
    with tab_data:
        n_rows = st.pills(
            "Jumlah baris", [5, 10, 25, 50, 100], default=5, key="data_preview_rows",
        ) or 5
        st.dataframe(df[RAW_COLUMNS].head(int(n_rows)), width="stretch", hide_index=True, height=280)
        st.caption(
            "Sumber: SeoulBikeData.csv (8.760 baris, 1 Des 2017–30 Nov 2018). Kolom Seasons "
            "ditampilkan apa adanya sesuai dataset: Winter, Spring, Summer, Autumn."
        )
    with tab_stats:
        stat_cols = [
            TARGET, "Hour", TEMP, HUMIDITY, WIND, VISIBILITY, DEW, SOLAR, RAIN, SNOW,
        ]
        desc = df[stat_cols].describe().T
        stat_rows = []
        for name, row in desc.iterrows():
            label = "Jumlah sewa" if name == TARGET else FEATURE_LABELS.get(name, name)
            stat_rows.append(
                "<tr>"
                f"<td>{label}</td>"
                f"<td class='num'>{fmt(row['count'])}</td>"
                f"<td class='num'>{fmt(row['mean'], 1)}</td>"
                f"<td class='num'>{fmt(row['std'], 1)}</td>"
                f"<td class='num'>{fmt(row['min'], 1)}</td>"
                f"<td class='num'>{fmt(row['50%'], 1)}</td>"
                f"<td class='num'>{fmt(row['max'], 1)}</td>"
                "</tr>"
            )
        st.html(
            '<div class="sb-table-wrap">'
            '<table class="sb-table"><thead><tr>'
            '<th>Variabel</th><th class="num">n</th><th class="num">Mean</th>'
            '<th class="num">Std</th><th class="num">Min</th><th class="num">Median</th>'
            '<th class="num">Maks</th></tr></thead>'
            f'<tbody>{"".join(stat_rows)}</tbody></table></div>'
        )
        st.caption("Statistik dihitung dari seluruh data mentah sebelum preprocessing.")
    with tab_season:
        season_stats = (
            df.groupby("Seasons")[TARGET]
            .agg(["count", "sum", "mean", "min", "max"])
            .reindex(SEASON_OPTIONS)
        )
        season_rows = []
        for season, row in season_stats.iterrows():
            season_rows.append(
                "<tr>"
                f"<td><b>{season}</b> <span style='color:var(--sb-muted);'>"
                f"({SEASON_LABELS[season]})</span></td>"
                f"<td class='num'>{fmt(row['count'])}</td>"
                f"<td class='num'>{fmt(row['sum'])}</td>"
                f"<td class='num'><b>{fmt(row['mean'], 1)}</b></td>"
                f"<td class='num'>{fmt(row['min'])}</td>"
                f"<td class='num'>{fmt(row['max'])}</td>"
                "</tr>"
            )
        st.html(
            '<div class="sb-table-wrap">'
            '<table class="sb-table"><thead><tr>'
            '<th>Musim</th><th class="num">Observasi</th><th class="num">Total sewa</th>'
            '<th class="num">Rata-rata</th><th class="num">Minimum</th><th class="num">Maksimum</th>'
            '</tr></thead>'
            f'<tbody>{"".join(season_rows)}</tbody></table></div>'
        )
        winter = season_stats.loc["Winter"]
        st.html(alert_html(
            "info", "Perhitungan musim dingin",
            f"<b>Winter (musim dingin)</b> mencakup {fmt(winter['count'])} observasi dengan total "
            f"{fmt(winter['sum'])} sewa, rata-rata <b>{fmt(winter['mean'], 1)} sepeda/jam</b>, "
            f"rentang {fmt(winter['min'])}–{fmt(winter['max'])} sepeda/jam. Nilai ini yang dipakai "
            "pada grafik rata-rata per musim di halaman Ringkasan.",
        ))


# ---------------------------------------------------------------------------
# Halaman: Performa Model
# ---------------------------------------------------------------------------
def render_model() -> None:
    section("Evaluasi", "Performa model",
            "Metrik diambil langsung dari hasil_model.csv yang dihasilkan notebook pelatihan.")

    if best is not None:
        kpi_grid([
            kpi("chart", "teal", "RMSE validasi silang", fmt(best["RMSE CV"]),
                "semakin kecil semakin baik"),
            kpi("chart", "indigo", "MAE data uji", fmt(best["MAE uji"]), "sepeda/jam"),
            kpi("chart", "amber", "RMSE data uji", fmt(best["RMSE uji"]), "sepeda/jam"),
            kpi("target", "rose", "R² data uji", f"{best['R2 uji']:.3f}",
                "variasi target terjelaskan"),
        ])
    else:
        st.info("Berkas hasil_model.csv tidak ditemukan, tabel performa tidak ditampilkan.")

    if perf is not None:
        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            chart_card(
                "chart_model_rmse", "RMSE: validasi silang vs data uji",
                "Semakin pendek batang, semakin kecil galat prediksi.",
                fig_model_rmse(perf), tag="galat",
            )
        with col_b:
            chart_card(
                "chart_model_r2", "R²: latih vs uji",
                "Mendekati 1 berarti model menjelaskan variasi data dengan baik.",
                fig_model_r2(perf), tag="kecocokan",
            )

        section("Tabel lengkap", "Perbandingan semua model",
                "Model bertanda ★ adalah model yang dipakai aplikasi.")
        rows = []
        for _, item in perf.iterrows():
            is_best = item["Model"] == MODEL_NAME
            badge = ' <span class="sb-badge" style="color:var(--sb-brand);background:var(--sb-teal-soft);">dipakai</span>' if is_best else ""
            label = ("★ " if is_best else "") + item["Model"] + badge
            rows.append(
                "<tr>"
                f"<td>{label}</td>"
                f"<td class='num'>{fmt(item['RMSE CV'], 1)}</td>"
                f"<td class='num'>{fmt(item['MAE uji'], 1)}</td>"
                f"<td class='num'>{fmt(item['RMSE uji'], 1)}</td>"
                f"<td class='num'>{item['R2 uji']:.3f}</td>"
                "</tr>"
            )
        st.html(
            '<div class="sb-table-wrap">'
            '<table class="sb-table"><thead><tr>'
            '<th>Model</th><th class="num">RMSE CV</th><th class="num">MAE uji</th>'
            '<th class="num">RMSE uji</th><th class="num">R² uji</th>'
            '</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
        )
        st.caption(
            "Decision Tree ditampilkan sebagai pembanding. Aplikasi memakai model linear "
            "terbaik sesuai fokus penelitian regresi linear."
        )

    c1, c2 = st.columns([1.05, 1.0], gap="medium")
    with c1:
        with st.container(border=True):
            st.html(
                '<div class="sb-chart-head"><div><h3>Fitur yang dipakai</h3>'
                '<p>14 fitur masukan, terdiri atas numerik dan kategorikal.</p></div></div>'
                '<div style="color:var(--sb-muted);font-size:.85rem;line-height:1.8;margin-top:6px;">'
                '<b style="color:var(--sb-text);">Waktu</b> — Hour, Month, DayOfWeek<br>'
                '<b style="color:var(--sb-text);">Cuaca</b> — Temperature, Humidity, Wind speed, '
                'Visibility, Dew point, Solar Radiation, Rainfall, Snowfall<br>'
                '<b style="color:var(--sb-text);">Kategorikal</b> — Seasons, Holiday, Functioning Day'
                '</div>'
            )
    with c2:
        with st.container(border=True):
            st.html(
                '<div class="sb-chart-head"><div><h3>Batasan model</h3>'
                '<p>Hal yang perlu disebut saat presentasi.</p></div></div>'
                '<div style="color:var(--sb-muted);font-size:.85rem;line-height:1.75;margin-top:6px;">'
                '• Model linear/polinomial, bukan model deret waktu.<br>'
                '• Prediksi di luar rentang data latih adalah ekstrapolasi.<br>'
                '• Data hanya satu kota dan satu periode (Des 2017–Nov 2018).<br>'
                '• Nilai negatif ditampilkan 0 karena jumlah sewa tidak mungkin negatif.<br>'
                '• Pembagian data memakai train_test_split acak (random_state=42).'
                '</div>'
            )
    with st.expander("Kenapa prediksi bisa terlihat tidak wajar?"):
        st.write(
            "Model polinomial derajat 2 memuat suku kuadrat dan interaksi antarfitu. "
            "Pada kombinasi input ekstrem yang jarang muncul di data latih, suku interaksi "
            "dapat menghasilkan prediksi yang jauh dari kewajaran. Aplikasi memberi peringatan "
            "bila input berada di luar rentang data latih, tetapi tetap menampilkan angka model "
            "apa adanya (kecuali nilai negatif yang ditampilkan 0)."
        )


# ---------------------------------------------------------------------------
# Router halaman
# ---------------------------------------------------------------------------
if page == "Prediksi":
    render_prediction()
elif page == "Analisis Data":
    render_analysis()
elif page == "Performa Model":
    render_model()
else:
    render_overview()

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.html(
    '<div class="sb-footer">'
    '<b>Seoul Bike Dashboard</b> · PjBL Machine Learning — Regresi Linear · '
    'Sumber data: Seoul Bike Sharing Demand, UCI Machine Learning Repository (CC BY 4.0). '
    'Aplikasi demo untuk pembelajaran, bukan alat operasional resmi.'
    '</div>'
)

# Sinkronkan tema Streamlit (native) dengan pilihan Terang/Gelap di navbar.
# Trik: klik menu tema bawaan lewat iframe tersembunyi agar seluruh widget ikut berubah.
want_theme = "Dark" if st.session_state["theme"] == "Gelap" else "Light"
theme_sync_html = f"""<!DOCTYPE html><html><body>
<script>
(function() {{
  try {{
    var doc = window.parent.document;
    var win = window.parent;
    var want = '{want_theme}';
    var raw = win.localStorage.getItem('stActiveTheme-/-v2');
    var current = raw ? JSON.parse(raw) : null;
    if (current === want) return;
    var btn = doc.querySelector('[data-testid="stMainMenuButton"]');
    if (!btn) return;
    btn.click();
    setTimeout(function() {{
      var item = doc.querySelector('[data-testid="stMainMenuItem-theme-' + want + '"]');
      if (item) item.click();
      setTimeout(function() {{
        doc.dispatchEvent(new KeyboardEvent('keydown', {{key: 'Escape', code: 'Escape', keyCode: 27, which: 27, bubbles: true}}));
      }}, 200);
    }}, 300);
  }} catch (e) {{}}
}})();
</script>
</body></html>"""
st.iframe(theme_sync_html, height=1, alt="theme-sync")
