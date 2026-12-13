# -*- coding: utf-8 -*-
"""
preprocessing.py
================
Fungsi preprocessing data untuk proyek PjBL Machine Learning:
"Prediksi Jumlah Sewa Sepeda per Jam Berdasarkan Cuaca dan Waktu
dengan Regresi Linear".

Penanggung jawab : Titin (Preprocessing)
Dataset          : SeoulBikeData.csv (Seoul Bike Sharing Demand, UCI)
Target (Y)       : Rented Bike Count  --  TIDAK diubah.

Modul ini dirancang agar bisa dipanggil dari file Python lain
(misalnya notebook pemodelan milik Aisyah). Semua langkah yang
"belajar" dari data (imputasi dan standardisasi) dibungkus di dalam
Pipeline + ColumnTransformer, sehingga hanya di-fit pada data latih.

Fungsi utama
------------
- build_preprocessor() : membuat Pipeline preprocessing siap pakai.
- split_data()         : membagi data secara berurutan waktu (80% latih, 20% uji).

Fungsi pendukung
----------------
- load_data(), compute_iqr_outliers(), compute_vif(),
  check_functioning_day(), get_feature_names(), get_split_index().

Contoh penggunaan singkat
-------------------------
    from preprocessing import load_data, split_data, build_preprocessor

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    pipe = build_preprocessor()          # default: buang Dew point, Hour sin/cos
    X_train_proc = pipe.fit_transform(X_train)   # fit HANYA pada latih
    X_test_proc  = pipe.transform(X_test)        # uji hanya ditransformasi

    model = DecisionTreeRegressor(random_state=42)
    model.fit(X_train_proc, y_train)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Konstanta: nama kolom diambil persis dari dataset (termasuk simbol °).
# ---------------------------------------------------------------------------
TARGET = "Rented Bike Count"
DATE_COL = "Date"

DEW_POINT = "Dew point temperature(°C)"

# Fitur numerik yang sudah ada di dataset (tanpa target dan tanpa Date/Hour).
NUMERIC_BASE = [
    "Temperature(°C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Visibility (10m)",
    "Solar Radiation (MJ/m2)",
    "Rainfall(mm)",
    "Snowfall (cm)",
]

# Fitur kategorikal yang akan di-one-hot.
CATEGORICAL_BASE = ["Seasons", "Holiday", "Functioning Day"]

# Fitur turunan hasil ekstraksi tanggal / encoding siklik jam.
DERIVED_NUMERIC = ["Month", "DayOfWeek", "Hour_sin", "Hour_cos"]

# Urutan kategori dibuat tetap agar hasil one-hot konsisten di latih dan uji.
CATEGORY_LEVELS = {
    "Seasons": ["Autumn", "Spring", "Summer", "Winter"],
    "Holiday": ["Holiday", "No Holiday"],
    "Functioning Day": ["No", "Yes"],
}


# ---------------------------------------------------------------------------
# Transformer kustom (stateless): tidak perlu di-fit, aman dipakai berulang.
# ---------------------------------------------------------------------------
class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """Ubah Date (dd/mm/yyyy) menjadi Month dan DayOfWeek, lalu buang Date.

    Month     : 1..12
    DayOfWeek : 0 = Senin, ..., 6 = Minggu

    Transformer ini tidak menyimpan parameter apa pun dari data, jadi tidak
    bisa menyebabkan data leakage. Tetap dimasukkan ke dalam Pipeline agar
    perlakuan terhadap data baru selalu sama.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        tanggal = pd.to_datetime(X[DATE_COL], format="%d/%m/%Y", errors="coerce")
        X["Month"] = tanggal.dt.month
        X["DayOfWeek"] = tanggal.dt.day_of_week
        return X.drop(columns=[DATE_COL])


class CyclicalHourEncoder(BaseEstimator, TransformerMixin):
    """Ubah Hour (0..23) menjadi Hour_sin dan Hour_cos, lalu buang Hour.

    Rumus: sin(2*pi*jam/24) dan cos(2*pi*jam/24).
    Jam 23 dan 00 menjadi dekat, sesuai sifat waktu yang berulang tiap hari.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        sudut = 2.0 * np.pi * X["Hour"] / 24.0
        X["Hour_sin"] = np.sin(sudut)
        X["Hour_cos"] = np.cos(sudut)
        return X.drop(columns=["Hour"])


class DropColumns(BaseEstimator, TransformerMixin):
    """Buang kolom tertentu jika ada (dipakai untuk Dew point temperature)."""

    def __init__(self, columns=None):
        self.columns = columns or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.columns if c in X.columns])


# ---------------------------------------------------------------------------
# Fungsi utama
# ---------------------------------------------------------------------------
def build_preprocessor(
    drop_dew_point: bool = True,
    hour_encoding: str = "cyclic",
    scale_numeric: bool = False,
    numeric_imputer: str = "median",
):
    """Buat Pipeline preprocessing yang kompatibel dengan scikit-learn.

    Parameter
    ---------
    drop_dew_point : bool, default=True
        True  -> buang "Dew point temperature(°C)".
                 Dasar: korelasi 0,913 dengan Temperature dan VIF 116,49
                 (dihitung dengan Month + DayOfWeek ikut disertakan).
                 Setelah dibuang, VIF Temperature turun menjadi 1,67 dan
                 VIF Humidity menjadi 2,56 (semua < 10).
        False -> pertahankan fitur, cocok untuk percobaan Ridge Regression.
    hour_encoding : {"cyclic", "onehot"}, default="cyclic"
        "cyclic" -> Hour_sin + Hour_cos (2 fitur, menjaga siklus 24 jam).
        "onehot" -> 23 kolom dummy Hour (Hour=0 jadi kategori acuan).
    scale_numeric : bool, default=False
        False -> tidak pakai StandardScaler (cocok untuk Decision Tree).
        True  -> pakai StandardScaler (opsional untuk Ridge / model linear).
    numeric_imputer : str, default="median"
        Strategi imputasi untuk fitur numerik.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Input  : DataFrame mentah (masih ada Date, Hour, target tidak perlu ada).
        Output : NumPy array / DataFrame fitur siap untuk model.

    Catatan
    -------
    Pipeline ini TIDAK pernah melihat y dan TIDAK memasukkan target ke X.
    Panggil .fit() hanya pada X_train, lalu .transform() pada X_test.
    """

    if hour_encoding not in {"cyclic", "onehot"}:
        raise ValueError("hour_encoding harus 'cyclic' atau 'onehot'.")

    # Daftar kolom ditentukan di awal agar urutan fitur selalu konsisten.
    numeric_cols = list(NUMERIC_BASE)
    if not drop_dew_point:
        numeric_cols.append(DEW_POINT)
    numeric_cols += ["Month", "DayOfWeek"]

    categorical_cols = list(CATEGORICAL_BASE)

    if hour_encoding == "cyclic":
        numeric_cols += ["Hour_sin", "Hour_cos"]
    else:
        categorical_cols.append("Hour")

    # Cabang numerik: imputer -> scaler opsional.
    numeric_steps = [("imputer", SimpleImputer(strategy=numeric_imputer))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    else:
        numeric_steps.append(("scaler", "passthrough"))

    # Cabang kategorikal: imputer -> one-hot (drop='first' menghindari
    # dummy variable trap / kolom konstan yang saling duplikat).
    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                categories=[CATEGORY_LEVELS[c] for c in CATEGORICAL_BASE]
                + ([list(range(24))] if hour_encoding == "onehot" else []),
                drop="first",
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ]

    transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric_cols),
            ("cat", Pipeline(categorical_steps), categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    steps = [("date_features", DateFeatureExtractor())]

    if hour_encoding == "cyclic":
        steps.append(("hour_cyclic", CyclicalHourEncoder()))

    if drop_dew_point:
        steps.append(("drop_dew_point", DropColumns([DEW_POINT])))

    steps.append(("encode", transformer))

    return Pipeline(steps)


def load_data(path="SeoulBikeData.csv"):
    """Baca dataset. File ini ber-encoding latin-1 (karakter '°' = 0xB0)."""
    return pd.read_csv(path, encoding="latin1")


def get_split_index(n_rows: int, test_size: float = 0.2) -> int:
    """Hitung batas baris pembagian waktu (tanpa mengacak data)."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size harus di antara 0 dan 1.")
    return int(np.floor(n_rows * (1.0 - test_size)))


def split_data(df: pd.DataFrame, target: str = TARGET, test_size: float = 0.2):
    """Bagi data menjadi 80% awal (latih) dan 20% akhir (uji).

    Data sudah berurutan berdasarkan waktu, jadi TIDAK boleh di-shuffle.
    Target dipisahkan lebih awal supaya tidak pernah masuk ke dalam X.

    Returns
    -------
    X_train, X_test, y_train, y_test : pandas.DataFrame / pandas.Series
    """
    if target not in df.columns:
        raise ValueError(f"Kolom target '{target}' tidak ditemukan.")

    batas = get_split_index(len(df), test_size)

    # Pisahkan target SEBELUM membentuk X.
    y = df[target].copy()
    X = df.drop(columns=[target])

    X_train = X.iloc[:batas].copy()
    X_test = X.iloc[batas:].copy()
    y_train = y.iloc[:batas].copy()
    y_test = y.iloc[batas:].copy()

    # Pengaman: urutan waktu harus tetap terjaga.
    if DATE_COL in X.columns:
        if pd.to_datetime(X_train[DATE_COL], format="%d/%m/%Y").max() > pd.to_datetime(
            X_test[DATE_COL], format="%d/%m/%Y"
        ).min():
            raise ValueError("Urutan waktu rusak: data latih bukan sebelum data uji.")

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Fungsi pendukung analisis (dipakai notebook preprocessing)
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

    X = sm.add_constant(df[list(columns)])
    nilai = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return pd.DataFrame({"Fitur": X.columns, "VIF": nilai})


def check_functioning_day(df: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan hubungan Functioning Day dengan target."""
    return (
        df.groupby("Functioning Day")[TARGET]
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

    print("Fitur akhir :", len(get_feature_names(pipe)))
    print("Bentuk latih/uji setelah preprocessing :", Xtr_p.shape, Xte_p.shape)
    print("Nama fitur  :", get_feature_names(pipe))
