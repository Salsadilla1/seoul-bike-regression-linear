# -*- coding: utf-8 -*-
"""
app.py
======
Aplikasi Streamlit PjBL Machine Learning:
"Prediksi Jumlah Sewa Sepeda per Jam Berdasarkan Cuaca dan Waktu
dengan Regresi Linear".

Penanggung jawab UI : Ripa
Model               : model_app.joblib (pipeline lengkap: preprocessing + model)
Data                : SeoulBikeData.csv (Seoul Bike Sharing Demand, UCI)

Cara menjalankan:
    python train_app_model.py      # sekali saja, membuat model_app.joblib
    streamlit run app.py

Input form (10 kolom, sesuai lembar tugas):
    jam, suhu, kelembapan, kecepatan angin, visibility, radiasi matahari,
    hujan, salju, musim, hari libur.
Output:
    prediksi jumlah sewa sepeda per jam (Rented Bike Count).

Tampilan memakai tema gradien (teal - indigo - pink), navbar pil di atas,
dan mode Terang/Gelap seperti versi dashboard sebelumnya.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from preprocessing import INPUT_BOUNDS

# ---------------------------------------------------------------------------
# Konfigurasi halaman
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Sewa Sepeda | PjBL ML",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_app.joblib"
DATA_PATH = BASE_DIR / "SeoulBikeData.csv"
PERF_PATH = BASE_DIR / "hasil_model_app.csv"

TARGET = "Rented Bike Count"
HOUR = "Hour"
TEMP = "Temperature(°C)"
HUMIDITY = "Humidity(%)"
WIND = "Wind speed (m/s)"
VISIBILITY = "Visibility (10m)"
SOLAR = "Solar Radiation (MJ/m2)"
RAIN = "Rainfall(mm)"
SNOW = "Snowfall (cm)"
SEASONS = "Seasons"
HOLIDAY = "Holiday"
FUNCTIONING = "Functioning Day"

SEASON_ORDER = ["Spring", "Summer", "Autumn", "Winter"]
SEASON_LABELS = {
    "Spring": "Semi (Spring)",
    "Summer": "Panas (Summer)",
    "Autumn": "Gugur (Autumn)",
    "Winter": "Dingin (Winter)",
}
HOLIDAY_LABELS = {"No Holiday": "Hari biasa (No Holiday)", "Holiday": "Hari libur (Holiday)"}

PAGES = ["Ringkasan", "Prediksi", "Performa Model", "Tentang"]

# ---------------------------------------------------------------------------
# Palet dan CSS (tema Terang/Gelap)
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
.sb-logo-badge {
  flex: 0 0 auto; display: inline-block;
  background-size: contain; background-repeat: no-repeat; background-position: center;
  box-shadow: 0 10px 24px -10px rgba(79, 70, 229, 0.72);
  vertical-align: middle;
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
.sb-hero-art {
  position: absolute; top: 50%; right: 44px; z-index: 0;
  width: 238px; height: 238px; transform: translateY(-50%);
  display: grid; place-items: center; pointer-events: none;
}
.sb-hero-art::before, .sb-hero-art::after {
  content: ""; position: absolute; border-radius: 50%;
  border: 1px solid rgba(255, 255, 255, 0.2);
}
.sb-hero-art::before { inset: 0; }
.sb-hero-art::after { inset: 30px; border-color: rgba(255, 255, 255, 0.12); }
.sb-hero-art .sb-logo-badge {
  position: relative; z-index: 1;
  box-shadow: 0 32px 66px -22px rgba(2, 6, 23, 0.72);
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
[data-testid="stVerticalBlockBorderWrapper"] > div > [data-testid="stVerticalBlock"] { padding: 0.35rem 0.5rem; }

.sb-card {
  background: var(--sb-surface); border: 1px solid var(--sb-border);
  border-radius: 18px; padding: 18px 20px; box-shadow: var(--sb-shadow);
}
.sb-card h3 { margin: 0 0 4px; font-size: 0.98rem; color: var(--sb-text); font-weight: 800; }
.sb-card .hint { color: var(--sb-muted); font-size: 0.8rem; margin: 0; line-height: 1.55; }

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

/* ---------- About panels ---------- */
.sb-about-grid { display: grid; grid-template-columns: 1.12fr 0.88fr; gap: 14px; margin: 2px 0 14px; }
.sb-panel {
  position: relative; overflow: hidden;
  background: var(--sb-surface); border: 1px solid var(--sb-border);
  border-radius: 18px; padding: 20px 22px; box-shadow: var(--sb-shadow);
}
.sb-panel::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
  background: linear-gradient(180deg, var(--sb-brand) 0%, var(--sb-indigo) 55%, var(--sb-rose) 100%);
  opacity: 0.85;
}
.sb-panel.full { grid-column: 1 / -1; }
.sb-panel-head { display: flex; align-items: center; gap: 11px; margin-bottom: 12px; }
.sb-panel-ic {
  width: 36px; height: 36px; border-radius: 11px; flex: 0 0 auto;
  display: grid; place-items: center;
  color: var(--sb-brand); background: var(--sb-teal-soft);
}
.sb-panel-ic.indigo { color: var(--sb-indigo); background: var(--sb-indigo-soft); }
.sb-panel-ic.amber { color: var(--sb-amber); background: var(--sb-amber-soft); }
.sb-panel-ic.rose { color: var(--sb-rose); background: var(--sb-rose-soft); }
.sb-panel h3 {
  margin: 0; font-family: 'Manrope', sans-serif; font-size: 0.98rem;
  font-weight: 800; letter-spacing: -0.02em; color: var(--sb-text);
}
.sb-panel .sub { color: var(--sb-muted); font-size: 0.76rem; margin-top: 1px; }
.sb-panel p { color: var(--sb-muted); font-size: 0.84rem; line-height: 1.62; margin: 0 0 10px; }
.sb-panel p:last-child { margin-bottom: 0; }
.sb-panel p b { color: var(--sb-text); }
.sb-panel .sb-row { padding: 8px 0; font-size: 0.82rem; }
.sb-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 2px; }
.sb-chip {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 4px 10px; border-radius: 999px; font-size: 0.73rem; font-weight: 600;
  color: var(--sb-text); background: var(--sb-surface2); border: 1px solid var(--sb-border);
}
.sb-chip.teal { color: var(--sb-brand); background: var(--sb-teal-soft); border-color: transparent; }
.sb-chip.indigo { color: var(--sb-indigo); background: var(--sb-indigo-soft); border-color: transparent; }
.sb-chip.amber { color: var(--sb-amber); background: var(--sb-amber-soft); border-color: transparent; }
.sb-chip.rose { color: var(--sb-rose); background: var(--sb-rose-soft); border-color: transparent; }
.sb-steps { display: grid; gap: 11px; }
.sb-step { display: flex; gap: 10px; align-items: flex-start; }
.sb-step .n {
  flex: 0 0 auto; width: 24px; height: 24px; border-radius: 50%;
  display: grid; place-items: center;
  font-size: 0.72rem; font-weight: 800; color: #ffffff;
  background: linear-gradient(135deg, var(--sb-brand) 0%, var(--sb-indigo) 100%);
  box-shadow: 0 6px 14px -8px rgba(79, 70, 229, 0.9);
}
.sb-step .t { font-size: 0.82rem; line-height: 1.5; color: var(--sb-muted); }
.sb-step .t b { color: var(--sb-text); }
.sb-person { display: flex; align-items: center; gap: 10px; padding: 9px 0; border-bottom: 1px dashed var(--sb-border); }
.sb-person:last-child { border-bottom: none; padding-bottom: 2px; }
.sb-avatar {
  flex: 0 0 auto; width: 32px; height: 32px; border-radius: 50%;
  display: grid; place-items: center; font-size: 0.7rem; font-weight: 800;
  color: #ffffff; background: linear-gradient(135deg, #0d9488, #4f46e5);
}
.sb-avatar.p2 { background: linear-gradient(135deg, #4f46e5, #db2777); }
.sb-avatar.p3 { background: linear-gradient(135deg, #d97706, #db2777); }
.sb-avatar.p4 { background: linear-gradient(135deg, #0e7490, #4f46e5); }
.sb-person .who { font-size: 0.82rem; font-weight: 700; color: var(--sb-text); line-height: 1.2; }
.sb-person .what { font-size: 0.74rem; color: var(--sb-muted); margin-top: 1px; }
.sb-quote {
  margin: 2px 0 0; padding: 10px 12px; border-radius: 12px;
  background: var(--sb-surface2); border: 1px dashed var(--sb-border);
  color: var(--sb-muted); font-size: 0.78rem; line-height: 1.55;
  overflow-wrap: anywhere;
}
.sb-quote b { color: var(--sb-text); }
.sb-limits { display: grid; grid-template-columns: 1fr 1fr; gap: 10px 18px; margin-top: 2px; }
.sb-limits .item { display: flex; gap: 8px; font-size: 0.81rem; line-height: 1.55; color: var(--sb-muted); }
.sb-limits .item span.ic { flex: 0 0 auto; margin-top: 2px; color: var(--sb-rose); display: inline-flex; }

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
.sb-empty h3 { color: var(--sb-text); margin: 0 0 6px; font-size: 1rem; }
.sb-empty p { margin: 0; font-size: 0.84rem; }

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

/* ---------- Detail rows ---------- */
.sb-row {
  display: flex; justify-content: space-between; gap: 14px;
  padding: 9px 0; border-bottom: 1px dashed var(--sb-border); font-size: 0.84rem;
}
.sb-row:last-child { border-bottom: none; }
.sb-row .k { color: var(--sb-muted); }
.sb-row .v { color: var(--sb-text); font-weight: 600; text-align: right; }
.sb-note { font-size: 0.78rem; color: var(--sb-muted); margin-top: 14px; line-height: 1.55; }

/* ---------- Form ---------- */
div[data-testid="stForm"] {
  background: var(--sb-surface); border: 1px solid var(--sb-border);
  border-radius: 20px; padding: 1.1rem 1.2rem 1.2rem; box-shadow: var(--sb-shadow);
}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  border-radius: 999px !important;
  font-weight: 600;
  padding: 0.42rem 1.15rem;
  transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease, border-color 0.16s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
  transform: translateY(-2px);
  box-shadow: 0 14px 28px -18px rgba(15, 23, 42, 0.55);
}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] {
  background: linear-gradient(135deg, #0d9488 0%, #4f46e5 55%, #db2777 100%);
  border: none;
  box-shadow: 0 12px 28px -14px rgba(79, 70, 229, 0.85);
}
.stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
  filter: brightness(1.07);
  box-shadow: 0 16px 32px -14px rgba(219, 39, 119, 0.55);
}
.stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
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
.sb-footer .sb-logo-badge { box-shadow: none; margin-right: 7px; vertical-align: -4px; }

/* ---------- Responsive ---------- */
@media (max-width: 1180px) {
  .sb-hero-art { display: none; }
}
@media (max-width: 980px) {
  .sb-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .sb-insight-grid { grid-template-columns: 1fr; }
  .sb-about-grid { grid-template-columns: 1fr; }
  .sb-limits { grid-template-columns: 1fr; }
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
# Logo sepeda (aset vektor di assets/logo.svg)
# ---------------------------------------------------------------------------
def _logoSvg() -> str:
    logo_path = BASE_DIR / "assets" / "logo.svg"
    try:
        return logo_path.read_text(encoding="utf-8")
    except OSError:  # fallback bila aset hilang
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
            '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
            '<stop offset="0" stop-color="#0f766e"/><stop offset=".5" stop-color="#4f46e5"/>'
            '<stop offset="1" stop-color="#db2777"/></linearGradient></defs>'
            '<rect width="64" height="64" rx="17" fill="url(#g)"/>'
            '<g transform="translate(8 7.5) scale(2)" fill="none" stroke="#fff" '
            'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
            '<circle cx="5.5" cy="17.5" r="3.5"/><circle cx="18.5" cy="17.5" r="3.5"/>'
            '<circle cx="15" cy="5" r="1" fill="#fff" stroke="none"/>'
            '<path d="M12 17.5V14l-3-3 4-3 2 3h3"/></g></svg>'
        )


LOGO_URI = "data:image/svg+xml;base64," + base64.b64encode(
    _logoSvg().encode("utf-8")
).decode("ascii")


def logo_badge(size: int = 42, radius: int = 14) -> str:
    """Logo sepeda sebagai badge gradien (background-image agar tidak dibuang st.html)."""
    return (
        '<span class="sb-logo-badge" role="img" aria-label="Logo Seoul Bike" '
        f'style="width:{size}px;height:{size}px;border-radius:{radius}px;'
        f"background-image:url('{LOGO_URI}');\"></span>"
    )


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
        "alert": '<path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
        "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12l2.5 2.5L16 9"/>',
        "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
        "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
        "layers": '<path d="M12 2l9 5-9 5-9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/>',
        "bookmark": '<path d="M6 3h12a1 1 0 0 1 1 1v17l-7-4-7 4V4a1 1 0 0 1 1-1z"/>',
        "download": '<path d="M12 3v12M7 10l5 5 5-5M4 21h16"/>',
        "refresh": '<path d="M20 11a8 8 0 1 0-2.3 6.7"/><path d="M20 4v7h-7"/>',
    }
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths.get(name, paths["spark"])}</svg>'
    )
    uri = "data:image/svg+xml;base64," + base64.b64encode(
        svg.replace("currentColor", "#000").encode("utf-8")
    ).decode("ascii")
    return (
        f'<span role="img" style="display:inline-block;width:{size}px;height:{size}px;'
        f'background-color:currentColor;-webkit-mask:url({uri}) center/contain no-repeat;'
        f'mask:url({uri}) center/contain no-repeat;vertical-align:middle;"></span>'
    )


# ---------------------------------------------------------------------------
# Pemuatan data & model
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="latin1")
    frame["_date"] = pd.to_datetime(frame["Date"], dayfirst=True)
    return frame


@st.cache_data(show_spinner=False)
def load_performance(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_model(path: str):
    return joblib.load(path)


def fmt(x: float, digits: int = 0) -> str:
    """Format angka gaya Indonesia: 1.234,5"""
    if digits == 0:
        return f"{x:,.0f}".replace(",", ".")
    return f"{x:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def prediction_row(
    jam: int,
    suhu: float,
    kelembapan: float,
    angin: float,
    visibility: float,
    radiasi: float,
    hujan: float,
    salju: float,
    musim: str,
    hari_libur: str,
) -> pd.DataFrame:
    """Susun satu baris fitur mentah persis seperti saat pelatihan."""
    return pd.DataFrame(
        [
            {
                HOUR: int(jam),
                TEMP: float(suhu),
                HUMIDITY: float(kelembapan),
                WIND: float(angin),
                VISIBILITY: float(visibility),
                SOLAR: float(radiasi),
                RAIN: float(hujan),
                SNOW: float(salju),
                SEASONS: musim,
                HOLIDAY: hari_libur,
                FUNCTIONING: "Yes",
            }
        ]
    )


def pretty_params(text: str) -> str:
    """Ubah JSON parameter terbaik menjadi teks ringkas, mis. 'alpha = 10'."""
    try:
        data = json.loads(text) if str(text).strip().startswith("{") else {}
    except ValueError:
        return str(text)
    if not data:
        return "tanpa hyperparameter"
    return ", ".join(f"{k.split('__')[-1]} = {v}" for k, v in data.items())


def demand_category(value: float, q: list[float]) -> tuple[str, str]:
    """Kategori permintaan berdasarkan kuartil target pada jam operasional."""
    if value < q[0]:
        return "Rendah", "#0e7490"
    if value < q[1]:
        return "Sedang", "#0f766e"
    if value < q[2]:
        return "Tinggi", "#b45309"
    return "Sangat tinggi", "#be123c"


# ---------------------------------------------------------------------------
# Muat aset
# ---------------------------------------------------------------------------
try:
    data = load_dataset(str(DATA_PATH))
except Exception as exc:  # pragma: no cover - hanya bila berkas hilang
    st.error(
        "Dataset `SeoulBikeData.csv` tidak ditemukan di folder yang sama dengan `app.py`.\n\n"
        f"Detail: {exc}"
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:  # pragma: no cover - hanya bila berkas hilang
    st.error(
        "Berkas `model_app.joblib` tidak ditemukan atau tidak dapat dibaca. "
        "Jalankan `python train_app_model.py` lebih dulu untuk membuatnya.\n\n"
        f"Detail: {exc}"
    )
    st.stop()

try:
    performance = load_performance(str(PERF_PATH))
except Exception:
    performance = None

if performance is not None and {"Model", "RMSE CV"} <= set(performance.columns):
    linear_rows = performance[~performance["Model"].str.contains("Baseline|Decision")]
    best_row = linear_rows.loc[linear_rows["RMSE CV"].idxmin()]
    best_test_row = linear_rows.loc[linear_rows["RMSE uji"].idxmin()]
    MODEL_NAME = str(best_row["Model"])
else:
    best_row = None
    best_test_row = None
    MODEL_NAME = "Regresi Linear"

df = data.copy()
df_aktif = df[df[FUNCTIONING] == "Yes"]
target_mean = float(df_aktif[TARGET].mean())
target_max = float(df[TARGET].max())
kuartil = [float(df_aktif[TARGET].quantile(q)) for q in (0.25, 0.5, 0.75)]
hourly_mean = df_aktif.groupby(HOUR)[TARGET].mean()
peak_hour = int(hourly_mean.idxmax())
peak_value = float(hourly_mean.max())
season_mean = df_aktif.groupby(SEASONS)[TARGET].mean().reindex(SEASON_ORDER)
monthly_mean = df_aktif.groupby(df_aktif["_date"].dt.to_period("M"))[TARGET].mean()
daily_mean = df_aktif.groupby("_date")[TARGET].sum().mean()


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


def alert_html(kind: str, title: str, text: str) -> str:
    icons = {"info": "info", "warn": "alert", "danger": "alert", "ok": "check"}
    return (
        f'<div class="sb-alert {kind}"><div class="aicon">{icon(icons.get(kind, "info"), 17)}</div>'
        f'<div><div class="atitle">{title}</div><div class="atext">{text}</div></div></div>'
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


# ---------------------------------------------------------------------------
# Grafik
# ---------------------------------------------------------------------------
def fig_hourly() -> go.Figure:
    colors = [P["amber"] if int(h) == peak_hour else P["brand"] for h in hourly_mean.index]
    fig = go.Figure(go.Bar(
        x=hourly_mean.index, y=hourly_mean.values,
        marker=dict(color=colors, line=dict(width=0)),
        hovertemplate="Jam %{x}:00<br>Rata-rata <b>%{y:,.0f}</b> sepeda<extra></extra>",
    ))
    style_fig(fig, height=340)
    fig.update_xaxes(dtick=2, title_text="jam")
    fig.update_yaxes(title_text="sepeda/jam")
    return fig


def fig_season() -> go.Figure:
    colors = [P["brand"], P["amber"], P["indigo"], "#0e7490"]
    fig = go.Figure(go.Bar(
        x=[SEASON_LABELS[s] for s in SEASON_ORDER], y=season_mean.values,
        marker=dict(color=colors, line=dict(width=0)),
        text=[fmt(v) for v in season_mean.values], textposition="outside",
        textfont=dict(size=11, color=P["text"]),
        hovertemplate="%{x}<br><b>%{y:,.0f}</b> sepeda/jam<extra></extra>",
    ))
    style_fig(fig, height=340)
    fig.update_yaxes(title_text="sepeda/jam")
    fig.update_layout(margin=dict(l=8, r=8, t=28, b=8))
    return fig


def fig_monthly() -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=[str(p) for p in monthly_mean.index], y=monthly_mean.values,
        mode="lines+markers",
        line=dict(color=P["brand"], width=3, shape="spline"),
        marker=dict(size=7, color=P["brand"], line=dict(color=P["surface"], width=1.5)),
        hovertemplate="%{x}<br><b>%{y:,.0f}</b> sepeda/jam<extra></extra>",
    ))
    style_fig(fig, height=320)
    fig.update_yaxes(title_text="sepeda/jam")
    return fig


def fig_model_rmse(frame: pd.DataFrame) -> go.Figure:
    ordered = frame.sort_values("RMSE uji")
    colors = [P["brand"] if m == MODEL_NAME else P["muted"] for m in ordered["Model"]]
    fig = go.Figure(go.Bar(
        x=ordered["RMSE uji"], y=ordered["Model"], orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        hovertemplate="%{y}<br>RMSE <b>%{x:,.1f}</b><extra></extra>",
    ))
    style_fig(fig, height=380)
    fig.update_xaxes(title_text="RMSE (sepeda)", showgrid=True, gridcolor=P["grid"])
    fig.update_yaxes(showgrid=False)
    fig.update_layout(margin=dict(l=8, r=16, t=10, b=8))
    return fig


# ---------------------------------------------------------------------------
# Navbar
# ---------------------------------------------------------------------------
if "goto_page" in st.session_state:
    st.session_state["nav"] = st.session_state.pop("goto_page")

st.session_state.setdefault("nav", "Ringkasan")

with st.container(key="navbar"):
    nav_brand, nav_pages, nav_theme = st.columns([1.95, 3.25, 0.55], vertical_alignment="center")
    with nav_brand:
        st.html(
            '<div class="sb-brand">'
            + logo_badge(42, 14) +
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

page = st.session_state.get("nav", "Prediksi")


def goto_page(target: str) -> None:
    st.session_state["goto_page"] = target
    st.rerun()


# ---------------------------------------------------------------------------
# Halaman: Prediksi
# ---------------------------------------------------------------------------
def render_prediction() -> None:
    st.html(
        '<div class="sb-hero">'
        '<div class="kicker">' + icon("spark", 14) + ' Seoul Bike Sharing Demand · PjBL ML</div>'
        '<h1>Prediksi jumlah sewa sepeda per jam.</h1>'
        '<p>Masukkan kondisi cuaca dan waktu, lalu lihat estimasi jumlah sepeda yang disewa '
        'dalam satu jam — bukan harga sewa atau keuntungan. Model dilatih pada dataset '
        'Seoul Bike Sharing Demand (UCI) tahun 2017–2018.</p>'
        '<div class="badges">'
        '<span class="sb-badge-hero">🚲 8.760 observasi</span>'
        '<span class="sb-badge-hero">📅 Des 2017 – Nov 2018</span>'
        '<span class="sb-badge-hero">🎛️ 10 fitur input</span>'
        '<span class="sb-badge-hero">✨ Regresi Linear + Ridge</span>'
        '</div>'
        '<div class="sb-hero-art" aria-hidden="true">' + logo_badge(140, 38) + '</div>'
        '</div>'
    )

    section("Simulator", "Atur kondisi, lihat estimasinya",
            "Semua kolom di bawah adalah fitur yang benar-benar dipakai model.")

    awal = {
        "jam": 8,
        "suhu": 25.0,
        "kelembapan": 60,
        "angin": 2.0,
        "visibility": 1000,
        "radiasi": 0.5,
        "hujan": 0.0,
        "salju": 0.0,
        "musim": "Summer",
        "hari_libur": "No Holiday",
    }
    for kunci, nilai in awal.items():
        st.session_state.setdefault(kunci, nilai)

    preset_cols = st.columns([1.05, 1.05, 1.05, 1.05, 1.1, 1.6])
    presets = {
        "Pagi sibuk": dict(jam=8, suhu=25.0, kelembapan=60, angin=2.0, visibility=1000, radiasi=0.5,
                           hujan=0.0, salju=0.0, musim="Summer", hari_libur="No Holiday"),
        "Sore sibuk": dict(jam=18, suhu=28.0, kelembapan=55, angin=2.0, visibility=1200, radiasi=0.2,
                           hujan=0.0, salju=0.0, musim="Summer", hari_libur="No Holiday"),
        "Malam sepi": dict(jam=23, suhu=8.0, kelembapan=70, angin=1.0, visibility=1500, radiasi=0.0,
                           hujan=0.0, salju=0.0, musim="Autumn", hari_libur="No Holiday"),
        "Hujan": dict(jam=12, suhu=15.0, kelembapan=85, angin=3.0, visibility=600, radiasi=0.3,
                      hujan=8.0, salju=0.0, musim="Autumn", hari_libur="No Holiday"),
    }
    preset_icons = {
        "Pagi sibuk": "🌤️", "Sore sibuk": "🌆", "Malam sepi": "🌙", "Hujan": "🌧️",
    }
    for col, (label, values) in zip(preset_cols, presets.items()):
        with col:
            if st.button(f"{preset_icons[label]} {label}", key=f"preset_{label}", width="stretch"):
                for key, value in values.items():
                    st.session_state[key] = value
                st.session_state.pop("hasil", None)
                st.rerun()
    with preset_cols[4]:
        if st.button("🔄 Reset", key="reset_form", width="stretch"):
            for key, value in awal.items():
                st.session_state[key] = value
            st.session_state.pop("hasil", None)
            st.rerun()

    left, right = st.columns([1.12, 1.0], gap="large")

    with left:
        with st.form("form_prediksi", border=True):
            st.markdown("#### Input kondisi")
            st.caption("Isi 10 fitur, lalu tekan tombol Prediksi di bagian bawah.")

            c1, c2 = st.columns(2)
            with c1:
                jam = st.selectbox(
                    "Jam", options=list(range(24)),
                    format_func=lambda h: f"{h:02d}.00",
                    key="jam",
                )
                suhu = st.slider("Suhu udara (°C)", *INPUT_BOUNDS[TEMP], step=0.1, key="suhu")
                kelembapan = st.slider("Kelembapan (%)", *INPUT_BOUNDS[HUMIDITY], step=1, key="kelembapan")
                angin = st.slider("Kecepatan angin (m/s)", *INPUT_BOUNDS[WIND], step=0.1, key="angin")
                visibility = st.slider(
                    "Jarak pandang (10 m)", *INPUT_BOUNDS[VISIBILITY], step=50, key="visibility",
                    help="1.000 berarti 10 km.",
                )
            with c2:
                radiasi = st.slider(
                    "Radiasi matahari (MJ/m²)", *INPUT_BOUNDS[SOLAR], step=0.02, key="radiasi",
                )
                hujan = st.slider("Curah hujan (mm)", *INPUT_BOUNDS[RAIN], step=0.5, key="hujan")
                salju = st.slider("Salju (cm)", *INPUT_BOUNDS[SNOW], step=0.1, key="salju")
                musim = st.selectbox(
                    "Musim", options=SEASON_ORDER,
                    format_func=lambda s: SEASON_LABELS[s], key="musim",
                )
                hari_libur = st.selectbox(
                    "Hari libur", options=["No Holiday", "Holiday"],
                    format_func=lambda h: HOLIDAY_LABELS[h], key="hari_libur",
                )

            submitted = st.form_submit_button("Prediksi", type="primary", width="stretch")

        st.caption(
            "Aplikasi mengasumsikan layanan beroperasi (Functioning Day = Yes). "
            "Model dilatih pada 8.760 jam data 2017–2018."
        )

    if submitted:
        row = prediction_row(jam, suhu, kelembapan, angin, visibility, radiasi, hujan, salju, musim, hari_libur)
        raw = float(np.ravel(model.predict(row))[0])
        st.session_state["hasil"] = {
            "raw": raw,
            "prediksi": max(0.0, raw),
            "jam": int(jam),
            "musim": musim,
            "hari_libur": hari_libur,
            "row": row,
        }

    with right:
        hasil = st.session_state.get("hasil")
        if hasil is None:
            st.html(
                '<div class="sb-empty" style="min-height:260px;display:flex;flex-direction:column;'
                'justify-content:center;align-items:center;text-align:center;">'
                '<div class="big">🚲</div><h3>Belum ada prediksi</h3>'
                '<p>Isi kondisi di sebelah kiri lalu tekan tombol <b>Prediksi</b> '
                'untuk melihat estimasi jumlah sewa sepeda.</p></div>'
            )
        else:
            pred = hasil["prediksi"]
            jam_hasil = hasil["jam"]
            kategori, warna = demand_category(pred, kuartil)
            rata_jam = float(hourly_mean.get(jam_hasil, 0.0))
            selisih = pred - rata_jam
            selisih_pct = (selisih / rata_jam * 100) if rata_jam else 0.0

            st.html(
                f'<div class="sb-result">'
                f'<div class="label">Hasil estimasi penyewaan</div>'
                f'<div class="value">{fmt(pred)}</div>'
                f'<div class="unit">sepeda</div>'
                f'<div class="pills">'
                f'<span class="sb-result-pill"><span class="dot" style="background:{warna};"></span>'
                f'Permintaan {kategori.lower()}</span>'
                f'<span class="sb-result-pill">{"+" if selisih >= 0 else "−"}'
                f'{fmt(abs(selisih_pct), 0)}% vs rata-rata jam {jam_hasil:02d}.00</span>'
                f'</div>'
                f'<div class="meta">Estimasi jumlah sepeda yang disewa dalam satu jam. '
                f'Gunakan sebagai perkiraan, bukan kepastian.</div></div>'
            )

            st.html(
                '<div class="sb-card" style="margin-top:14px;">'
                f'<div class="sb-row"><span class="k">Periode prediksi</span>'
                f'<span class="v">{jam_hasil:02d}.00 – {(jam_hasil + 1) % 24:02d}.00</span></div>'
                f'<div class="sb-row"><span class="k">Metode</span>'
                f'<span class="v">Regresi Linear</span></div>'
                f'<div class="sb-row"><span class="k">Model tersimpan</span>'
                f'<span class="v">{MODEL_NAME}</span></div>'
                f'<div class="sb-row"><span class="k">Musim</span>'
                f'<span class="v">{SEASON_LABELS.get(hasil["musim"], hasil["musim"])}</span></div>'
                f'<div class="sb-row"><span class="k">Hari</span>'
                f'<span class="v">{HOLIDAY_LABELS.get(hasil["hari_libur"], hasil["hari_libur"])}</span></div>'
                f'<div class="sb-row"><span class="k">Rata-rata data pada jam ini</span>'
                f'<span class="v">{fmt(rata_jam)} sepeda</span></div>'
                '</div>'
            )

            if hasil["raw"] < 0:
                st.html(alert_html(
                    "warn", "Prediksi mentah negatif",
                    f"Model menghasilkan nilai mentah {fmt(hasil['raw'], 1)}. "
                    "Nilai ditampilkan 0 karena jumlah sewa tidak mungkin negatif.",
                ))


# ---------------------------------------------------------------------------
# Halaman: Ringkasan Data
# ---------------------------------------------------------------------------
def render_summary() -> None:
    section("Data", "Ringkasan data",
            "KPI dan grafik dihitung dari 8.465 jam operasional (Functioning Day = Yes).")

    kpi_grid([
        kpi("database", "teal", "Total observasi", "8.760", "365 hari × 24 jam"),
        kpi("chart", "indigo", "Rata-rata sewa", f"{fmt(target_mean)} <small>sepeda/jam</small>",
            f"≈ {fmt(daily_mean)} sepeda per hari"),
        kpi("clock", "amber", "Jam tersibuk", f"{peak_hour:02d}.00", f"{fmt(peak_value)} sepeda/jam"),
        kpi("target", "rose", "Permintaan maksimum", f"{fmt(target_max)}", "sepeda dalam satu jam"),
    ])

    hour_col, season_col = st.columns([1.35, 1.0], gap="medium")
    with hour_col:
        chart_card("chart_hourly", "Rata-rata permintaan per jam",
                   "Puncak terjadi pada jam berangkat dan pulang kerja.",
                   fig_hourly(), tag="per jam")
    with season_col:
        chart_card("chart_season", "Rata-rata permintaan per musim",
                   "Musim panas paling ramai, musim dingin paling sepi.",
                   fig_season(), tag="4 musim")

    chart_card("chart_monthly", "Tren rata-rata permintaan per bulan",
               "Permintaan memuncak di pertengahan tahun.",
               fig_monthly(), tag="12 bulan")

    st.html(
        '<div class="sb-insight-grid">'
        '<div class="sb-insight"><div class="icon">' + icon("clock", 18) + '</div>'
        '<h4>Puncak permintaan</h4>'
        f'<p>Rata-rata tertinggi terjadi pukul <b>{peak_hour:02d}.00</b> '
        f'dengan {fmt(peak_value)} sepeda per jam.</p></div>'
        '<div class="sb-insight"><div class="icon">' + icon("calendar", 18) + '</div>'
        '<h4>Musim paling ramai</h4>'
        f'<p>Panas {fmt(season_mean["Summer"])} vs dingin {fmt(season_mean["Winter"])} '
        f'sepeda per jam, hampir {fmt(season_mean["Summer"] / season_mean["Winter"], 1)} kali lipat.</p></div>'
        '<div class="sb-insight"><div class="icon">' + icon("database", 18) + '</div>'
        '<h4>Catatan data</h4>'
        '<p>295 jam saat layanan tutup (Functioning Day = No) tidak dihitung '
        'karena permintaannya nol.</p></div>'
        '</div>'
    )


# ---------------------------------------------------------------------------
# Halaman: Performa Model
# ---------------------------------------------------------------------------
def render_performance() -> None:
    section("Evaluasi", "Performa model",
            "Metrik diambil dari hasil_model_app.csv yang dihasilkan train_app_model.py.")

    if performance is None or best_row is None:
        st.html(alert_html(
            "warn", "Tabel evaluasi belum ada",
            "Jalankan <code>python train_app_model.py</code> untuk membuat hasil_model_app.csv.",
        ))
        return

    kpi_grid([
        kpi("chart", "teal", "MAE uji", fmt(best_row["MAE uji"], 1), "sepeda"),
        kpi("chart", "indigo", "RMSE uji", fmt(best_row["RMSE uji"], 1), "sepeda"),
        kpi("target", "amber", "R² uji", f"{best_row['R2 uji']:.3f}".replace(".", ","),
            "0–1, makin tinggi makin baik"),
        kpi("check", "rose", "RMSE validasi silang", fmt(best_row["RMSE CV"], 1),
            "TimeSeriesSplit 5 lipatan"),
    ])

    st.caption(
        f"Metrik model yang dipakai aplikasi: **{MODEL_NAME}** "
        f"({pretty_params(best_row['Parameter terbaik'])}), dihitung pada 1.752 baris data uji "
        "(19 Sep – 30 Nov 2018)."
    )

    tabel = performance.copy()
    for kolom in ["RMSE CV", "MAE latih", "RMSE latih", "MAE uji", "RMSE uji"]:
        if kolom in tabel:
            tabel[kolom] = tabel[kolom].round(2)
    for kolom in ["R2 latih", "R2 uji"]:
        if kolom in tabel:
            tabel[kolom] = tabel[kolom].round(3)

    section("Tabel lengkap", "Perbandingan seluruh kandidat model",
            "Diurutkan berdasarkan RMSE data uji; model bertanda warna adalah yang dipakai aplikasi.")
    st.dataframe(
        tabel.sort_values("RMSE uji"),
        width="stretch",
        hide_index=True,
        column_config={"Parameter terbaik": st.column_config.TextColumn(width="medium")},
    )

    chart_card("chart_model_rmse", "RMSE data uji (lebih kecil lebih baik)",
               "Model yang dipakai aplikasi diberi warna teal.",
               fig_model_rmse(tabel), tag="perbandingan")

    if best_test_row is not None:
        st.html(alert_html(
            "info", "Cara memilih model",
            f"Model yang dipakai aplikasi dipilih dari RMSE validasi silang terendah di antara "
            f"model linear, bukan dari data uji, agar data uji tetap menjadi penilaian yang jujur. "
            f"Pada data uji, model dengan RMSE terendah adalah <b>{best_test_row['Model']}</b> "
            f"(RMSE {fmt(best_test_row['RMSE uji'], 1)}). Prediksi negatif dipotong menjadi 0.",
        ))

    st.html(
        '<div class="sb-card" style="margin-top:10px;">'
        '<div class="sb-chart-head"><div><h3>Mengapa tabel ini berbeda dari tabel di laporan?</h3>'
        '<p>Penjelasan singkat untuk presentasi.</p></div></div>'
        '<div style="color:var(--sb-muted);font-size:.84rem;line-height:1.7;margin-top:6px;">'
        'Model laporan di notebook memakai fitur turunan tanggal '
        '(<code>Month</code>, <code>DayOfWeek</code>) yang tidak ada pada form aplikasi. '
        'Model aplikasi dilatih ulang memakai <b style="color:var(--sb-text);">tepat 10 fitur form</b> '
        'dan jam di-<i>one-hot</i> (0–23) agar pola jam sibuk tertangkap lebih baik. '
        'Karena itu angkanya tidak sama dengan <code>hasil_model.csv</code> milik notebook, '
        'tetapi keduanya memakai pembagian data dan prosedur validasi yang sama.'
        '</div></div>'
    )


# ---------------------------------------------------------------------------
# Halaman: Tentang
# ---------------------------------------------------------------------------
def render_about() -> None:
    section("Dokumentasi", "Tentang proyek",
            "Tujuan, dataset, alur model, dan pembagian tugas tim.")

    kpi_grid([
        kpi("database", "teal", "Dataset", "8.760 <small>baris</small>",
            "14 kolom · 13 fitur + 1 target"),
        kpi("target", "indigo", "Target prediksi", "Rented Bike Count",
            "jumlah sepeda per jam"),
        kpi("layers", "amber", "Fitur input", "10 <small>fitur</small>",
            "cuaca, waktu, musim, hari libur"),
        kpi("bookmark", "rose", "Lisensi data", "CC BY 4.0",
            "UCI Machine Learning Repository"),
    ])

    st.html(
        '<div class="sb-about-grid">'

        '<div class="sb-panel">'
        '<div class="sb-panel-head"><div class="sb-panel-ic">' + icon("spark", 18) + '</div>'
        '<div><h3>Tentang proyek</h3>'
        '<div class="sub">PjBL Machine Learning · Regresi Linear</div></div></div>'
        '<p>Proyek ini memprediksi <b>jumlah sewa sepeda per jam</b> '
        '(<i>Rented Bike Count</i>) dari kondisi cuaca dan waktu memakai '
        '<b>regresi linear</b>, termasuk varian Ridge/Lasso/ElasticNet dan '
        'polinomial derajat 2.</p>'
        '<div class="sb-row"><span class="k">Input</span>'
        '<span class="v">10 fitur form</span></div>'
        '<div class="sb-row"><span class="k">Output</span>'
        '<span class="v">estimasi sepeda per jam</span></div>'
        '<div class="sb-row"><span class="k">Model aplikasi</span>'
        f'<span class="v">{MODEL_NAME}</span></div>'
        '</div>'

        '<div class="sb-panel">'
        '<div class="sb-panel-head"><div class="sb-panel-ic amber">' + icon("database", 18) + '</div>'
        '<div><h3>Dataset</h3>'
        '<div class="sub">Seoul Bike Sharing Demand · UCI (ID 560)</div></div></div>'
        '<p><b>8.760 baris × 14 kolom</b> berisi 13 fitur dan satu target. '
        'Data mencakup Desember 2017 – November 2018.</p>'
        '<div class="sb-chips">'
        '<span class="sb-chip teal">8.760 baris</span>'
        '<span class="sb-chip indigo">14 kolom</span>'
        '<span class="sb-chip amber">Lisensi CC BY 4.0</span>'
        '<span class="sb-chip rose">Target: Rented Bike Count</span>'
        '</div>'
        '<div class="sb-quote">Easwaramoorthy, S. (2020). '
        '<b>Seoul Bike Sharing Demand</b> [Dataset]. UCI Machine Learning Repository. '
        'https://doi.org/10.24432/C5F62R</div>'
        '</div>'

        '<div class="sb-panel">'
        '<div class="sb-panel-head"><div class="sb-panel-ic indigo">' + icon("layers", 18) + '</div>'
        '<div><h3>Alur kerja model</h3>'
        '<div class="sub">Dari data mentah ke prediksi</div></div></div>'
        '<div class="sb-steps">'
        '<div class="sb-step"><span class="n">1</span><span class="t">'
        '<b>Data.</b> 8.760 jam dibagi menjadi data latih dan uji mengikuti urutan waktu.</span></div>'
        '<div class="sb-step"><span class="n">2</span><span class="t">'
        '<b>Model.</b> 10 fitur form diolah (one-hot jam, dummy musim/hari, '
        'polinomial derajat 2) lalu dilatih dengan Ridge.</span></div>'
        '<div class="sb-step"><span class="n">3</span><span class="t">'
        '<b>Aplikasi.</b> Input pengguna masuk ke pipeline tersimpan dan keluar '
        'sebagai estimasi sepeda per jam.</span></div>'
        '</div></div>'

        '<div class="sb-panel">'
        '<div class="sb-panel-head"><div class="sb-panel-ic rose">' + icon("check", 18) + '</div>'
        '<div><h3>Pembagian tugas</h3>'
        '<div class="sub">Empat anggota, empat fokus</div></div></div>'
        '<div class="sb-person"><span class="sb-avatar">S</span>'
        '<div><div class="who">Sadil</div>'
        '<div class="what">EDA, Bab III &amp; VI, administrasi</div></div></div>'
        '<div class="sb-person"><span class="sb-avatar p2">T</span>'
        '<div><div class="who">Titin</div>'
        '<div class="what">Preprocessing, evaluasi &amp; analisis</div></div></div>'
        '<div class="sb-person"><span class="sb-avatar p3">A</span>'
        '<div><div class="who">Aisyah</div>'
        '<div class="what">Pemodelan, baseline, tuning</div></div></div>'
        '<div class="sb-person"><span class="sb-avatar p4">R</span>'
        '<div><div class="who">Ripa</div>'
        '<div class="what">UI Streamlit, teori, pustaka, dokumentasi</div></div></div>'
        '</div>'

        '<div class="sb-panel full">'
        '<div class="sb-panel-head"><div class="sb-panel-ic rose">' + icon("alert", 18) + '</div>'
        '<div><h3>Keterbatasan</h3>'
        '<div class="sub">Agar hasil dibaca dengan tepat</div></div></div>'
        '<div class="sb-limits">'
        '<div class="item"><span class="ic">' + icon("alert", 15) + '</span>'
        '<span>Hanya 10 fitur form; hari dalam pekan dan bulan tidak tersedia, '
        'sehingga pola akhir pekan tertangkap sebagian.</span></div>'
        '<div class="item"><span class="ic">' + icon("alert", 15) + '</span>'
        '<span>Prediksi memakai asumsi layanan beroperasi '
        '(<i>Functioning Day = Yes</i>).</span></div>'
        '<div class="item"><span class="ic">' + icon("alert", 15) + '</span>'
        '<span>Data hanya Desember 2017 – November 2018, belum tentu berlaku '
        'untuk tahun atau kota lain.</span></div>'
        '<div class="item"><span class="ic">' + icon("alert", 15) + '</span>'
        '<span>Input ekstrem di luar rentang data latih bisa menghasilkan '
        'prediksi kurang wajar; nilai negatif ditampilkan 0.</span></div>'
        '</div></div>'

        '</div>'
    )

    st.html(
        '<div class="sb-quote" style="margin-top:14px;">'
        '<b>Catatan akademik.</b> Lembar Pernyataan Penggunaan AI dan Lembar '
        'Kontribusi Individu dilampirkan pada laporan, bukan di aplikasi.'
        '</div>'
    )


# ---------------------------------------------------------------------------
# Router halaman
# ---------------------------------------------------------------------------
if page == "Ringkasan":
    render_summary()
elif page == "Performa Model":
    render_performance()
elif page == "Tentang":
    render_about()
else:
    render_prediction()

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.html(
    '<div class="sb-footer">'
    + logo_badge(18, 5) +
    '<b>Seoul Bike Dashboard</b> · PjBL Machine Learning — Regresi Linear · '
    'Sumber data: Seoul Bike Sharing Demand, UCI Machine Learning Repository (CC BY 4.0). '
    'Aplikasi demo untuk pembelajaran, bukan alat operasional resmi.'
    '</div>'
)

# Sinkronkan tema Streamlit (native) dengan pilihan Terang/Gelap di navbar.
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
