# -*- coding: utf-8 -*-
"""
preprocessing.py
================
Modul preprocessing data untuk proyek PjBL Machine Learning:
"Prediksi Jumlah Sewa Sepeda per Jam Berdasarkan Cuaca dan Waktu
dengan Regresi Linear".

Penanggung jawab : Titin (Preprocessing)
Dataset          : SeoulBikeData.csv (Seoul Bike Sharing Demand, UCI)
Target (Y)       : Rented Bike Count

Prinsip
-------
Satu sumber kebenaran untuk aplikasi. Pipeline di modul ini dipakai oleh
`train_app_model.py` (pelatihan) DAN `app.py` (prediksi), sehingga fitur
yang dilihat model saat latih sama persis dengan fitur yang diisi
pengguna pada form.

Notebook `Prediksi_Sewa_Sepeda_.ipynb` sengaja tidak mengimpor modul ini:
notebook memakai fungsi `buat_preprocessor()` sendiri karena masih memakai
fitur turunan tanggal (`Month`, `DayOfWeek`) untuk model laporan. Perbedaan
kedua model dijelaskan di README (bagian "Dua model dalam proyek ini").

Fitur input (sesuai form aplikasi)
----------------------------------
1.  Hour                        (jam 0-23)
2.  Temperature(°C)             (suhu)
3.  Humidity(%)                 (kelembapan)
4.  Wind speed (m/s)            (kecepatan angin)
5.  Visibility (10m)            (jarak pandang)
6.  Solar Radiation (MJ/m2)     (radiasi matahari)
7.  Rainfall(mm)                (hujan)
8.  Snowfall (cm)               (salju)
9.  Seasons                     (musim)
10. Holiday                     (hari libur)

Kolom Functioning Day tetap dipakai model (karena seluruh 295 baris
"No" bertarget 0), tetapi bukan input form: aplikasi mengisinya "Yes"
karena form memprediksi jam layanan beroperasi.

Kolom turunan: Hour_sin, Hour_cos (tersedia untuk mode siklik) dan
one-hot jam 0-23 (mode default, lebih tepat menangkap puncak jam 08.00
dan 18.00). Kolom Date hanya dipakai untuk pembagian data kronologis,
tidak masuk sebagai fitur. Dew point dibuang karena VIF 116,49.

Fungsi utama
------------
- build_preprocessor() : Pipeline preprocessing siap pakai (siap di-fit).
- build_model()        : bungkus preprocessor + opsional polynomial + model.
- split_data()         : bagi data berurutan waktu (80% latih, 20% uji).
- prepare_input()      : susun 1 baris input dari nilai form aplikasi.

Contoh
------
    from preprocessing import load_data, split_data, build_model
    from sklearn.linear_model import Ridge

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    model = build_model(Ridge(alpha=10), polynomial=True)
    model.fit(X_train, y_train)
    model.predict(X_test)          # menerima DataFrame mentah
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

# ---------------------------------------------------------------------------
# Konstanta kolom (nama persis dari dataset, termasuk simbol °).
# ---------------------------------------------------------------------------
TARGET = "Rented Bike Count"
DATE_COL = "Date"
HOUR = "Hour"
DEW_POINT = "Dew point temperature(°C)"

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

# Fitur numerik yang diisi pengguna (tanpa Hour; Hour di-encode terpisah).
NUMERIC_BASE = [TEMP, HUMIDITY, WIND, VISIBILITY, SOLAR, RAIN, SNOW]
CATEGORICAL_BASE = [SEASONS, HOLIDAY, FUNCTIONING]
DERIVED_NUMERIC = ["Hour_sin", "Hour_cos"]

#: Kolom yang harus ada pada input mentah aplikasi.
FORM_COLUMNS = [HOUR, *NUMERIC_BASE, SEASONS, HOLIDAY]

#: Semua kolom yang dibentuk FormFeatureBuilder (encode memilih subsetnya).
ALL_FEATURES = [*NUMERIC_BASE, *DERIVED_NUMERIC, HOUR, *CATEGORICAL_BASE]

#: Fitur numerik bila jam di-encode siklik (sin/cos).
NUMERIC_FEATURES = [*NUMERIC_BASE, *DERIVED_NUMERIC]
CATEGORICAL_FEATURES = list(CATEGORICAL_BASE)

#: Urutan kategori dikunci agar one-hot konsisten di latih dan saat predict.
CATEGORY_LEVELS = {
    SEASONS: ["Autumn", "Spring", "Summer", "Winter"],
    HOLIDAY: ["Holiday", "No Holiday"],
    FUNCTIONING: ["No", "Yes"],
}

SEASON_LABELS = {
    "Spring": "Semi",
    "Summer": "Panas",
    "Autumn": "Gugur",
    "Winter": "Dingin",
}

BASE_DIR = Path(__file__).resolve().parent

#: Batas wajar input (dipakai aplikasi untuk slider). Diambil dari rentang data.
INPUT_BOUNDS = {
    TEMP: (-17.8, 39.4),
    HUMIDITY: (0, 100),
    WIND: (0.0, 7.4),
    VISIBILITY: (0, 2000),
    SOLAR: (0.0, 3.52),
    RAIN: (0.0, 35.0),
    SNOW: (0.0, 8.8),
}


# ---------------------------------------------------------------------------
# Transformer kustom
# ---------------------------------------------------------------------------
class FormFeatureBuilder(BaseEstimator, TransformerMixin):
    """Ubah input mentah (form / dataset) menjadi fitur model.

    Langkah:
    1. Ambil hanya kolom yang dikenal (Date dan kolom lain dibuang).
    2. Pastikan kolom numerik bertipe angka (nilai aneh -> NaN, diimputasi).
    3. Hitung Hour_sin dan Hour_cos dari Hour.
    4. Isi Functioning Day = "Yes" bila tidak dikirim aplikasi.

    Transformer ini stateless: tidak ada informasi data uji yang tersimpan,
    jadi tidak mungkin menyebabkan data leakage.
    """

    def fit(self, X, y=None):  # noqa: D401 - mengikuti API sklearn
        return self

    def transform(self, X):
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        frame = pd.DataFrame(X).copy()

        # 1. Ambil kolom form; Functioning Day ikut bila tersedia di dataset.
        keep = [c for c in FORM_COLUMNS if c in frame.columns]
        if FUNCTIONING in frame.columns:
            keep.append(FUNCTIONING)
        frame = frame[keep].copy()

        # 2. Paksa numerik (string "25" tetap diterima, nilai aneh -> NaN).
        for col in [HOUR, *NUMERIC_BASE]:
            if col in frame.columns:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            else:
                frame[col] = np.nan

        # 3. Encoding siklik jam: jam 23 dan 00 menjadi berdekatan.
        sudut = 2.0 * np.pi * frame[HOUR] / 24.0
        frame["Hour_sin"] = np.sin(sudut)
        frame["Hour_cos"] = np.cos(sudut)

        # 4. Functioning Day bukan input form; default layanan beroperasi.
        if FUNCTIONING not in frame.columns:
            frame[FUNCTIONING] = "Yes"
        else:
            frame[FUNCTIONING] = frame[FUNCTIONING].fillna("Yes").replace("", "Yes")

        for col in CATEGORICAL_BASE:
            if col not in frame.columns:
                frame[col] = "Yes" if col == FUNCTIONING else np.nan

        return frame[ALL_FEATURES]


def _feature_spec(hour_encoding: str):
    """Tentukan daftar kolom numerik & kategorikal sesuai encoding jam."""
    if hour_encoding == "onehot":
        # Jam sebagai 23 dummy: mampu menangkap puncak tajam jam 08.00 & 18.00
        # (R2 uji 0,688 vs 0,552 pada encoding sin/cos).
        return list(NUMERIC_BASE), [*CATEGORICAL_BASE, HOUR]
    if hour_encoding == "cyclic":
        return [*NUMERIC_BASE, *DERIVED_NUMERIC], list(CATEGORICAL_BASE)
    raise ValueError("hour_encoding harus 'onehot' atau 'cyclic'.")


class PolynomialNumeric(BaseEstimator, TransformerMixin):
    """Ekspansi polinomial pada blok numerik saja.

    `build_preprocessor()` selalu menempatkan kolom numerik di awal (7 kolom),
    lalu dummy kategorikal dan jam. Kelas ini mengembangbiakkan kolom numerik
    menjadi suku polinomial derajat `degree` (7 → 35 suku untuk derajat 2),
    lalu menempelkan dummy apa adanya (35 + 28 = 63 fitur).
    """

    def __init__(self, n_numeric: int, degree: int = 2):
        self.n_numeric = n_numeric
        self.degree = degree

    def fit(self, X, y=None):
        self.expand_ = Pipeline(
            [
                ("expand", PolynomialFeatures(self.degree, include_bias=False)),
                ("scale", StandardScaler()),
            ]
        ).fit(self._numeric(X))
        return self

    def transform(self, X):
        matriks = np.asarray(X, dtype=float)
        suku = self.expand_.transform(matriks[:, : self.n_numeric])
        return np.hstack([suku, matriks[:, self.n_numeric :]])

    def _numeric(self, X):
        return np.asarray(X, dtype=float)[:, : self.n_numeric]


def build_preprocessor(
    scale_numeric: bool = False,
    numeric_imputer: str = "median",
    drop_dew_point: bool = True,
    hour_encoding: str = "onehot",
):
    """Buat Pipeline preprocessing yang kompatibel dengan scikit-learn.

    Parameter
    ---------
    scale_numeric : bool, default=False
        True  -> StandardScaler pada fitur numerik (perlu untuk Ridge/Lasso).
        False -> tanpa scaler (cocok untuk Decision Tree).
    numeric_imputer : {"median", "mean", "most_frequent", ...}, default="median"
        Strategi imputasi fitur numerik bila ada nilai kosong.
    drop_dew_point : bool, default=True
        Dipertahankan agar kompatibel dengan notebook lama. Dew point sudah
        tidak dipakai sebagai fitur karena VIF 116,49 (korelasi 0,913 dengan
        suhu). Parameter ini tidak lagi mengubah hasil.
    hour_encoding : {"onehot", "cyclic"}, default="onehot"
        "onehot" -> 23 dummy jam (profil permintaan per jam lebih tepat).
        "cyclic" -> Hour_sin + Hour_cos (ringkas, tetapi puncak jam melebur).

    Returns
    -------
    sklearn.pipeline.Pipeline
        Menerima DataFrame mentah (kolom form + Date opsional) dan
        menghasilkan matriks fitur siap dilatih.
    """
    numeric_features, categorical_features = _feature_spec(hour_encoding)

    numeric_steps = [("imputer", SimpleImputer(strategy=numeric_imputer))]
    numeric_steps.append(("scaler", StandardScaler()) if scale_numeric else ("scaler", "passthrough"))

    levels = {**CATEGORY_LEVELS}
    if hour_encoding == "onehot":
        levels[HOUR] = list(range(24))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                categories=[levels[c] for c in categorical_features],
                drop="first",
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ]

    encode = ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric_features),
            ("cat", Pipeline(categorical_steps), categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        [
            ("form_features", FormFeatureBuilder()),
            ("encode", encode),
        ]
    )


def build_model(
    estimator,
    polynomial: bool = False,
    degree: int = 2,
    hour_encoding: str = "onehot",
):
    """Rangkai preprocessor + (opsional) polynomial + estimator.

    Polynomial derajat 2 hanya diterapkan pada blok fitur numerik; kolom
    dummy kategorikal (termasuk jam) dilewatkan apa adanya. Seluruh tahap
    berada di dalam satu Pipeline sehingga aman dari data leakage dan bisa
    langsung dipakai pada data mentah (termasuk oleh aplikasi Streamlit).
    """
    steps = [("prep", build_preprocessor(scale_numeric=polynomial, hour_encoding=hour_encoding))]
    if polynomial:
        n_numeric = len(_feature_spec(hour_encoding)[0])
        steps.append(("poly", PolynomialNumeric(n_numeric, degree)))
    steps.append(("model", estimator))
    return Pipeline(steps)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Baca dataset. File ini ber-encoding latin-1 (karakter '°' = 0xB0).

    Tanpa argumen, path diambil dari folder modul ini, sehingga skrip bisa
    dijalankan dari direktori kerja mana pun.
    """
    if path is None:
        path = BASE_DIR / "SeoulBikeData.csv"
    return pd.read_csv(path, encoding="latin1")


def get_split_index(n_rows: int, test_size: float = 0.2) -> int:
    """Hitung batas baris pembagian waktu (tanpa mengacak data)."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size harus di antara 0 dan 1.")
    return int(np.floor(n_rows * (1.0 - test_size)))


def split_data(df: pd.DataFrame, target: str = TARGET, test_size: float = 0.2):
    """Bagi data 80% awal (latih) dan 20% akhir (uji), tanpa shuffle.

    Data berurutan waktu sehingga pengacakan akan membuat model melihat masa
    depan (data leakage). Target dipisahkan sebelum X dibentuk.
    """
    if target not in df.columns:
        raise ValueError(f"Kolom target '{target}' tidak ditemukan.")

    batas = get_split_index(len(df), test_size)
    y = df[target].copy()
    X = df.drop(columns=[target])

    X_train, X_test = X.iloc[:batas].copy(), X.iloc[batas:].copy()
    y_train, y_test = y.iloc[:batas].copy(), y.iloc[batas:].copy()

    if DATE_COL in X.columns:
        tanggal = pd.to_datetime(X[DATE_COL], format="%d/%m/%Y")
        if tanggal.iloc[:batas].max() > tanggal.iloc[batas:].min():
            raise ValueError("Urutan waktu rusak: data latih bukan sebelum data uji.")

    return X_train, X_test, y_train, y_test


def prepare_input(
    jam: int,
    suhu: float,
    kelembapan: float,
    kecepatan_angin: float,
    visibility: float,
    radiasi_matahari: float,
    hujan: float,
    salju: float,
    musim: str,
    hari_libur: str,
    fungsi_layanan: str = "Yes",
) -> pd.DataFrame:
    """Susun satu baris DataFrame dari nilai form aplikasi (siap di-predict)."""
    return pd.DataFrame(
        [
            {
                HOUR: int(jam),
                TEMP: float(suhu),
                HUMIDITY: float(kelembapan),
                WIND: float(kecepatan_angin),
                VISIBILITY: float(visibility),
                SOLAR: float(radiasi_matahari),
                RAIN: float(hujan),
                SNOW: float(salju),
                SEASONS: musim,
                HOLIDAY: hari_libur,
                FUNCTIONING: fungsi_layanan,
            }
        ]
    )


# ---------------------------------------------------------------------------
# Fungsi pendukung analisis (opsional, tidak dipakai aplikasi)
# ---------------------------------------------------------------------------
def compute_iqr_outliers(df: pd.DataFrame, columns, factor: float = 1.5) -> pd.DataFrame:
    """Hitung Q1, Q3, IQR, batas, dan jumlah outlier sesuai metode IQR."""
    baris = []
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        bawah, atas = q1 - factor * iqr, q3 + factor * iqr
        n = int(((df[col] < bawah) | (df[col] > atas)).sum())
        baris.append(
            {
                "Fitur": col,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "Batas bawah": bawah,
                "Batas atas": atas,
                "Jumlah outlier": n,
                "Persentase (%)": 100.0 * n / len(df),
            }
        )
    return pd.DataFrame(baris)


def compute_vif(df: pd.DataFrame, columns) -> pd.DataFrame:
    """Hitung Variance Inflation Factor untuk fitur numerik tertentu."""
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    X = sm.add_constant(df[list(columns)].astype(float))
    nilai = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return pd.DataFrame({"Fitur": X.columns, "VIF": nilai})


def check_functioning_day(df: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan hubungan Functioning Day dengan target."""
    return (
        df.groupby(FUNCTIONING)[TARGET]
        .agg(
            Jumlah="size",
            Rata_rata="mean",
            Jumlah_nol=lambda s: int((s == 0).sum()),
        )
        .reset_index()
    )


def get_feature_names(preprocessor) -> list:
    """Ambil nama fitur akhir dari Pipeline yang sudah di-fit."""
    return list(preprocessor.named_steps["encode"].get_feature_names_out())


# ---------------------------------------------------------------------------
# Demo singkat: python preprocessing.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    data = load_data()
    Xtr, Xte, ytr, yte = split_data(data)

    print("Bentuk data :", data.shape)
    print("Latih / uji :", Xtr.shape[0], "/", Xte.shape[0])

    pipe = build_preprocessor()
    Xtr_p = pipe.fit_transform(Xtr)
    Xte_p = pipe.transform(Xte)

    print("Fitur mentah :", len(FORM_COLUMNS), "kolom form")
    print("Fitur akhir  :", Xtr_p.shape[1])
    print("Nama fitur   :", get_feature_names(pipe))
