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
"""

from __future__ import annotations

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

PALETTE = {
    "brand": "#0f766e",
    "brand_soft": "#ccfbf1",
    "ink": "#0f172a",
    "muted": "#64748b",
    "line": "#e2e8f0",
    "amber": "#b45309",
    "rose": "#be123c",
    "indigo": "#4338ca",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: #f8fafc; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1180px; }

.sb-hero {
  background: linear-gradient(135deg, #0f766e 0%, #115e59 55%, #134e4a 100%);
  border-radius: 20px; padding: 30px 34px; color: #f8fafc;
  box-shadow: 0 18px 40px -22px rgba(15, 118, 110, .85);
  margin-bottom: 22px;
}
.sb-hero .eyebrow { font-size: 12px; letter-spacing: .16em; text-transform: uppercase; opacity: .8; font-weight: 600; }
.sb-hero h1 { font-size: 30px; line-height: 1.2; margin: 10px 0 8px; font-weight: 800; color: #fff; }
.sb-hero p { margin: 0; opacity: .88; font-size: 14.5px; max-width: 720px; }

.sb-card {
  background: #ffffff; border: 1px solid #e2e8f0; border-radius: 16px;
  padding: 20px 22px; box-shadow: 0 10px 24px -20px rgba(15, 23, 42, .45);
}
.sb-card h3 { margin: 0 0 4px; font-size: 15px; color: #0f172a; font-weight: 700; }
.sb-card .hint { color: #64748b; font-size: 12.5px; margin: 0 0 10px; }

.sb-result {
  background: #ffffff; border: 1px solid #e2e8f0; border-left: 6px solid #0f766e;
  border-radius: 16px; padding: 24px 26px;
  box-shadow: 0 16px 38px -26px rgba(15, 23, 42, .55);
}
.sb-result .label { font-size: 11.5px; letter-spacing: .14em; text-transform: uppercase; color: #0f766e; font-weight: 700; }
.sb-result .value { font-size: 58px; font-weight: 800; color: #0f172a; line-height: 1.05; margin: 8px 0 2px; }
.sb-result .unit { font-size: 15px; color: #475569; font-weight: 500; }
.sb-result .desc { font-size: 13.5px; color: #64748b; margin-top: 10px; }
.sb-chip {
  display: inline-block; background: #f1f5f9; color: #334155; border-radius: 999px;
  padding: 5px 11px; font-size: 12px; font-weight: 600; margin: 10px 6px 0 0;
}
.sb-badge { display:inline-block; border-radius:999px; padding:5px 12px; font-size:12.5px; font-weight:700; }
.sb-row { display:flex; justify-content:space-between; gap:14px; padding:9px 0; border-bottom:1px dashed #e2e8f0; font-size:13.5px; }
.sb-row:last-child { border-bottom:none; }
.sb-row .k { color:#64748b; }
.sb-row .v { color:#0f172a; font-weight:600; text-align:right; }
.sb-note { font-size:12.5px; color:#64748b; margin-top:14px; }

.sb-kpi { background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:16px 18px; }
.sb-kpi .k { font-size:11.5px; text-transform:uppercase; letter-spacing:.1em; color:#64748b; font-weight:600; }
.sb-kpi .v { font-size:26px; font-weight:800; color:#0f172a; margin-top:4px; }
.sb-kpi .s { font-size:12px; color:#64748b; margin-top:2px; }

div[data-testid="stForm"] { background:#fff; border:1px solid #e2e8f0; border-radius:16px; padding:18px 20px; }
.stButton button, .stFormSubmitButton button { border-radius: 10px; font-weight: 600; }
div[data-testid="stMetricValue"] { font-size: 24px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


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
except Exception:  # tabel evaluasi bersifat opsional untuk tab Prediksi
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

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="sb-hero">
      <div class="eyebrow">Project-Based Learning Machine Learning</div>
      <h1>Prediksi Jumlah Sewa Sepeda per Jam</h1>
      <p>Masukkan kondisi cuaca dan waktu, lalu lihat estimasi jumlah sepeda yang disewa
      dalam satu jam — bukan harga sewa atau keuntungan. Model: regresi linear pada dataset
      Seoul Bike Sharing Demand (UCI).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_prediksi, tab_ringkasan, tab_performa, tab_tentang = st.tabs(
    ["Prediksi", "Ringkasan Data", "Performa Model", "Tentang"]
)

# ---------------------------------------------------------------------------
# Tab 1: Prediksi
# ---------------------------------------------------------------------------
with tab_prediksi:
    # Nilai awal form (dipakai widget pada render pertama dan saat preset direset).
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

    # Preset skenario cepat (mengisi widget lalu memuat ulang halaman).
    preset_cols = st.columns([1.1, 1.1, 1.1, 1.1, 2.6])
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
    for col, (label, values) in zip(preset_cols, presets.items()):
        with col:
            if st.button(label, key=f"preset_{label}", width="stretch"):
                for key, value in values.items():
                    st.session_state[key] = value
                st.session_state.pop("hasil", None)
                st.rerun()

    left, right = st.columns([1.12, 1.0], gap="large")

    with left:
        with st.form("form_prediksi", border=False):
            st.markdown("#### Input kondisi")
            st.caption("Semua kolom di bawah ini adalah fitur yang dipakai model.")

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
            st.markdown(
                """
                <div class="sb-card" style="min-height:260px;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;">
                  <div style="font-size:34px;">🚲</div>
                  <h3 style="margin-top:12px;">Belum ada prediksi</h3>
                  <p class="hint" style="max-width:280px;">Isi kondisi di sebelah kiri lalu tekan
                  tombol <b>Prediksi</b> untuk melihat estimasi jumlah sewa sepeda.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            pred = hasil["prediksi"]
            jam_hasil = hasil["jam"]
            kategori, warna = demand_category(pred, kuartil)
            rata_jam = float(hourly_mean.get(jam_hasil, 0.0))
            selisih = pred - rata_jam
            selisih_pct = (selisih / rata_jam * 100) if rata_jam else 0.0

            st.markdown(
                f"""
                <div class="sb-result">
                  <div class="label">Hasil estimasi penyewaan</div>
                  <div class="value">{fmt(pred)}</div>
                  <div class="unit">sepeda</div>
                  <div class="desc">Estimasi jumlah sepeda yang disewa dalam satu jam.</div>
                  <div>
                    <span class="sb-badge" style="background:{warna}1a;color:{warna};">Permintaan {kategori.lower()}</span>
                    <span class="sb-badge" style="background:#f1f5f9;color:#334155;">
                      {'+' if selisih >= 0 else '−'}{fmt(abs(selisih_pct), 0)}% vs rata-rata jam {jam_hasil:02d}.00
                    </span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="sb-card" style="margin-top:14px;">
                  <div class="sb-row"><span class="k">Periode prediksi</span>
                    <span class="v">{jam_hasil:02d}.00 – {(jam_hasil + 1) % 24:02d}.00</span></div>
                  <div class="sb-row"><span class="k">Metode</span>
                    <span class="v">Regresi Linear</span></div>
                  <div class="sb-row"><span class="k">Model tersimpan</span>
                    <span class="v">{MODEL_NAME}</span></div>
                  <div class="sb-row"><span class="k">Musim</span>
                    <span class="v">{SEASON_LABELS.get(hasil['musim'], hasil['musim'])}</span></div>
                  <div class="sb-row"><span class="k">Hari</span>
                    <span class="v">{HOLIDAY_LABELS.get(hasil['hari_libur'], hasil['hari_libur'])}</span></div>
                  <div class="sb-row"><span class="k">Rata-rata data pada jam ini</span>
                    <span class="v">{fmt(rata_jam)} sepeda</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if hasil["raw"] < 0:
                st.info(
                    "Model menghasilkan nilai mentah negatif "
                    f"({fmt(hasil['raw'], 1)}). Nilai ditampilkan 0 karena jumlah sewa tidak mungkin negatif."
                )
            st.markdown(
                '<p class="sb-note">Angka di atas adalah keluaran model untuk kondisi yang Anda masukkan, '
                'bukan ilustrasi. Gunakan sebagai estimasi, bukan kepastian.</p>',
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# Tab 2: Ringkasan Data
# ---------------------------------------------------------------------------
with tab_ringkasan:
    k1, k2, k3, k4 = st.columns(4)
    cards = [
        ("Total observasi", "8.760", "365 hari × 24 jam"),
        ("Rata-rata sewa", f"{fmt(target_mean)}", "sepeda per jam"),
        ("Jam tersibuk", f"{peak_hour:02d}.00", f"{fmt(hourly_mean.max())} sepeda/jam"),
        ("Permintaan maksimum", f"{fmt(target_max)}", "sepeda dalam satu jam"),
    ]
    for col, (k, v, s) in zip((k1, k2, k3, k4), cards):
        with col:
            st.markdown(
                f'<div class="sb-kpi"><div class="k">{k}</div><div class="v">{v}</div>'
                f'<div class="s">{s}</div></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    c1, c2 = st.columns([1.35, 1.0], gap="large")

    with c1:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=hourly_mean.index,
                y=hourly_mean.values,
                marker_color=PALETTE["brand"],
                hovertemplate="Jam %{x}:00<br>Rata-rata %{y:.0f} sepeda<extra></extra>",
            )
        )
        fig.update_layout(
            title="Rata-rata permintaan per jam",
            height=340, margin=dict(l=10, r=10, t=48, b=10),
            xaxis=dict(dtick=2, title="Jam"), yaxis=dict(title="Sepeda per jam"),
            plot_bgcolor="white", paper_bgcolor="white",
        )
        st.plotly_chart(fig, width="stretch")

    with c2:
        musim_mean = df_aktif.groupby(SEASONS)[TARGET].mean().reindex(SEASON_ORDER)
        fig2 = go.Figure(
            go.Bar(
                x=[SEASON_LABELS[s] for s in musim_mean.index],
                y=musim_mean.values,
                marker_color=[PALETTE["brand"], PALETTE["amber"], PALETTE["indigo"], "#0e7490"],
                hovertemplate="%{x}<br>%{y:.0f} sepeda/jam<extra></extra>",
            )
        )
        fig2.update_layout(
            title="Rata-rata permintaan per musim",
            height=340, margin=dict(l=10, r=10, t=48, b=10),
            yaxis=dict(title="Sepeda per jam"), plot_bgcolor="white", paper_bgcolor="white",
        )
        st.plotly_chart(fig2, width="stretch")

    bulanan = df_aktif.groupby(df_aktif["_date"].dt.to_period("M"))[TARGET].mean()
    fig3 = go.Figure(
        go.Scatter(
            x=[str(p) for p in bulanan.index], y=bulanan.values, mode="lines+markers",
            line=dict(color=PALETTE["brand"], width=3), marker=dict(size=7),
            hovertemplate="%{x}<br>%{y:.0f} sepeda/jam<extra></extra>",
        )
    )
    fig3.update_layout(
        title="Tren rata-rata permintaan per bulan",
        height=320, margin=dict(l=10, r=10, t=48, b=10),
        yaxis=dict(title="Sepeda per jam"), plot_bgcolor="white", paper_bgcolor="white",
    )
    st.plotly_chart(fig3, width="stretch")

    st.caption(
        "KPI dan grafik dihitung dari 8.465 jam operasional (Functioning Day = Yes); "
        "295 jam saat layanan tutup tidak disertakan karena permintaannya nol. "
        "Sumber: Seoul Bike Sharing Demand, UCI Machine Learning Repository."
    )

# ---------------------------------------------------------------------------
# Tab 3: Performa Model
# ---------------------------------------------------------------------------
with tab_performa:
    if performance is None or best_row is None:
        st.warning(
            "Tabel evaluasi `hasil_model_app.csv` belum ada. Jalankan "
            "`python train_app_model.py` untuk membuatnya."
        )
    else:
        m1, m2, m3, m4 = st.columns(4)
        metrics = [
            ("MAE uji", fmt(best_row["MAE uji"], 1), "sepeda"),
            ("RMSE uji", fmt(best_row["RMSE uji"], 1), "sepeda"),
            ("R² uji", f"{best_row['R2 uji']:.3f}".replace(".", ","), "0–1, makin tinggi makin baik"),
            ("RMSE validasi silang", fmt(best_row["RMSE CV"], 1), "TimeSeriesSplit 5 lipatan"),
        ]
        for col, (k, v, s) in zip((m1, m2, m3, m4), metrics):
            with col:
                st.markdown(
                    f'<div class="sb-kpi"><div class="k">{k}</div><div class="v">{v}</div>'
                    f'<div class="s">{s}</div></div>',
                    unsafe_allow_html=True,
                )
        st.caption(
            f"Metrik model yang dipakai aplikasi: **{MODEL_NAME}** "
            f"({pretty_params(best_row['Parameter terbaik'])}), dihitung pada 1.752 baris data uji "
            "(19 Sep – 30 Nov 2018)."
        )
        st.write("")

        tabel = performance.copy()
        for kolom in ["RMSE CV", "MAE latih", "RMSE latih", "MAE uji", "RMSE uji"]:
            if kolom in tabel:
                tabel[kolom] = tabel[kolom].round(2)
        for kolom in ["R2 latih", "R2 uji"]:
            if kolom in tabel:
                tabel[kolom] = tabel[kolom].round(3)

        st.markdown("**Perbandingan seluruh kandidat model aplikasi** (diurutkan berdasarkan RMSE uji)")
        st.dataframe(
            tabel.sort_values("RMSE uji"),
            width="stretch",
            hide_index=True,
            column_config={
                "Parameter terbaik": st.column_config.TextColumn(width="medium"),
            },
        )

        fig4 = go.Figure(
            go.Bar(
                x=tabel.sort_values("RMSE uji")["RMSE uji"],
                y=tabel.sort_values("RMSE uji")["Model"],
                orientation="h",
                marker_color=[
                    PALETTE["brand"] if m == MODEL_NAME else "#94a3b8"
                    for m in tabel.sort_values("RMSE uji")["Model"]
                ],
                hovertemplate="%{y}<br>RMSE %{x:.1f}<extra></extra>",
            )
        )
        fig4.update_layout(
            title="RMSE data uji (lebih kecil lebih baik)",
            height=380, margin=dict(l=10, r=10, t=48, b=10),
            xaxis=dict(title="RMSE (sepeda)"), plot_bgcolor="white", paper_bgcolor="white",
        )
        st.plotly_chart(fig4, width="stretch")

        st.info(
            f"Model yang dipakai aplikasi: **{MODEL_NAME}**, dipilih dari RMSE validasi silang "
            "terendah di antara model linear (bukan dari data uji, agar data uji tetap menjadi "
            f"penilaian yang jujur). Pada data uji, model dengan RMSE terendah adalah **{best_test_row['Model']}** "
            f"(RMSE {fmt(best_test_row['RMSE uji'], 1)}). Prediksi negatif dipotong menjadi 0 saat ditampilkan."
        )
        st.markdown(
            f"""
<div class="sb-card" style="margin-top:6px;">
  <h3>Mengapa tabel ini berbeda dari tabel di laporan?</h3>
  <p class="hint" style="margin-top:8px;">
  Model laporan di notebook memakai fitur turunan tanggal (<code>Month</code>, <code>DayOfWeek</code>)
  yang tidak ada pada form aplikasi. Model aplikasi dilatih ulang memakai <b>tepat 10 fitur form</b>
  dan jam di-<i>one-hot</i> (0–23) agar pola jam sibuk tertangkap lebih baik. Karena itu angkanya
  tidak sama dengan <code>hasil_model.csv</code> milik notebook, tetapi keduanya memakai
  pembagian data dan prosedur validasi yang sama.
  </p>
</div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Tab 4: Tentang
# ---------------------------------------------------------------------------
with tab_tentang:
    c1, c2 = st.columns([1.25, 1.0], gap="large")

    with c1:
        st.markdown("### Tentang proyek")
        st.markdown(
            """
Proyek ini memprediksi **jumlah sewa sepeda per jam** (*Rented Bike Count*) dari kondisi
cuaca dan waktu menggunakan **regresi linear** (termasuk varian Ridge/Lasso/ElasticNet dan
polinomial derajat 2).

**Input aplikasi (10 kolom):** jam, suhu, kelembapan, kecepatan angin, visibility,
radiasi matahari, hujan, salju, musim, hari libur.

**Output:** estimasi jumlah sepeda yang disewa dalam satu jam.

**Metrik evaluasi:** MAE, RMSE, R², serta analisis residual (Durbin-Watson dan
Breusch-Pagan) pada notebook.

**Model aplikasi:** `model_app.joblib`, dilatih oleh `train_app_model.py` memakai tepat
10 fitur form (jam di-one-hot, musim/hari/libur dummy, polinomial derajat 2 pada fitur
numerik + Ridge). Model laporan di notebook memakai tambahan `Month` dan `DayOfWeek`,
sehingga angkanya sedikit berbeda; penjelasan ada di tab **Performa Model**.
            """
        )
        st.markdown("### Keterbatasan")
        st.markdown(
            """
- Model hanya memakai 10 input form; hari dalam pekan dan bulan tidak tersedia karena
  tidak diminta pada form, sehingga pola akhir pekan hanya tertangkap sebagian.
- Prediksi memakai asumsi layanan beroperasi (`Functioning Day = Yes`).
- Data hanya mencakup Desember 2017 – November 2018, sehingga belum tentu berlaku untuk
  tahun lain atau kota lain.
- Nilai input ekstrem di luar rentang data latih dapat menghasilkan prediksi yang kurang
  wajar; nilai negatif ditampilkan 0.
            """
        )

    with c2:
        st.markdown("### Dataset")
        st.markdown(
            """
**Seoul Bike Sharing Demand**  
UCI Machine Learning Repository (ID 560)

- 8.760 baris × 14 kolom, 13 fitur + 1 target
- Lisensi: CC BY 4.0
- Target: `Rented Bike Count`

**Sitasi (APA):**  
Easwaramoorthy, S. (2020). *Seoul Bike Sharing Demand* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5F62R
            """
        )
        st.markdown("### Pembagian tugas")
        st.markdown(
            """
| Anggota | Bagian |
|---|---|
| Sadil | EDA, Bab III & VI, administrasi |
| Titin | Preprocessing, evaluasi & analisis |
| Aisyah | Pemodelan, baseline, tuning |
| Ripa | UI Streamlit, teori, pustaka, dokumentasi |
            """
        )
        st.caption(
            "Lembar Pernyataan Penggunaan AI dan Lembar Kontribusi Individu dilampirkan "
            "pada laporan, bukan di aplikasi."
        )
