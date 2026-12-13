# -*- coding: utf-8 -*-
"""
train_app_model.py
==================
Melatih ulang model yang dipakai aplikasi Streamlit, lalu menyimpan artefaknya.

Mengapa ada skrip ini?
----------------------
Model laporan di notebook (`Prediksi_Sewa_Sepeda_.ipynb`) memakai fitur turunan
tanggal (Month, DayOfWeek). Fitur itu tidak tersedia pada form aplikasi yang
hanya berisi 10 input (jam, suhu, kelembapan, angin, visibility, radiasi,
hujan, salju, musim, hari libur). Bila model laporan dipakai langsung, aplikasi
tidak bisa menghitung prediksi (kolom Month/DayOfWeek tidak ada).

Karena itu model aplikasi dilatih ulang dengan **fitur yang sama persis**
dengan isi form, memakai modul `preprocessing.py` sebagai satu-satunya sumber
kebenaran. Seluruh preprocessing berada di dalam Pipeline, jadi model yang
tersimpan menerima DataFrame mentah dari form.

Luaran (ditimpa setiap kali dijalankan)
---------------------------------------
- model_app.joblib        : pipeline lengkap (preprocessing + model) siap predict.
- hasil_model_app.csv     : tabel evaluasi seluruh kandidat model aplikasi.

Model laporan tetap tersimpan pada `model.joblib` + `hasil_model.csv`
(dihasilkan notebook) dan tidak diubah oleh skrip ini.

Cara menjalankan
----------------
    python train_app_model.py

Semua langkah memakai random_state=42 agar dapat direproduksi.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.tree import DecisionTreeRegressor

from preprocessing import (
    FUNCTIONING,
    HOUR,
    TARGET,
    build_model,
    get_split_index,
    load_data,
    prepare_input,
    split_data,
)

from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

BASE_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42
ALPHAS = [0.001, 0.01, 0.1, 1, 10, 100]
CV = TimeSeriesSplit(n_splits=5)
SCORING = "neg_root_mean_squared_error"

MODEL_OUT = BASE_DIR / "model_app.joblib"
TABLE_OUT = BASE_DIR / "hasil_model_app.csv"


def metrik(model, X, y) -> dict:
    """Hitung MAE, RMSE, R2, dan jumlah prediksi negatif."""
    pred = np.asarray(model.predict(X), dtype=float).ravel()
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": mean_squared_error(y, pred) ** 0.5,
        "R2": r2_score(y, pred),
        "negatif": int((pred < 0).sum()),
    }


def evaluasi(nama, pipeline, param_grid, X_train, y_train, X_test, y_test) -> dict:
    """Latih (dengan tuning bila perlu), lalu kembalikan satu baris tabel."""
    if param_grid:
        search = GridSearchCV(
            pipeline,
            param_grid,
            cv=CV,
            scoring=SCORING,
            n_jobs=-1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
        rmse_cv = -search.best_score_
        params = {
            k: (v.item() if hasattr(v, "item") else v)
            for k, v in search.best_params_.items()
        }
    else:
        from sklearn.model_selection import cross_val_score

        skor = cross_val_score(pipeline, X_train, y_train, cv=CV, scoring=SCORING, n_jobs=-1)
        model = pipeline.fit(X_train, y_train)
        rmse_cv = -skor.mean()
        params = {}

    latih, uji = metrik(model, X_train, y_train), metrik(model, X_test, y_test)
    print(
        f"{nama:34s} RMSE CV {rmse_cv:8.3f} | RMSE uji {uji['RMSE']:8.3f} | "
        f"R2 uji {uji['R2']:6.3f} | negatif uji {uji['negatif']}"
    )

    return {
        "Model": nama,
        "RMSE CV": rmse_cv,
        "MAE latih": latih["MAE"],
        "RMSE latih": latih["RMSE"],
        "R2 latih": latih["R2"],
        "Prediksi negatif latih": latih["negatif"],
        "MAE uji": uji["MAE"],
        "RMSE uji": uji["RMSE"],
        "R2 uji": uji["R2"],
        "Prediksi negatif uji": uji["negatif"],
        "Parameter terbaik": json.dumps(params, ensure_ascii=False),
        "_model": model,
    }


def main() -> None:
    np.random.seed(RANDOM_STATE)

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df, target=TARGET, test_size=0.2)
    batas = get_split_index(len(df), 0.2)

    print("Bentuk data :", df.shape)
    print(f"Latih / uji : {X_train.shape[0]} / {X_test.shape[0]}")
    print(f"Periode uji : baris {batas + 1}-{len(df)} (September-November 2018)\n")

    kandidat = [
        ("Baseline (rata-rata)", build_model(DummyRegressor(strategy="mean")), {}),
        ("Linear Regression (OLS)", build_model(LinearRegression()), {}),
        ("Ridge", build_model(Ridge(random_state=RANDOM_STATE)), {"model__alpha": ALPHAS}),
        (
            "Lasso",
            build_model(Lasso(random_state=RANDOM_STATE, max_iter=50000)),
            {"model__alpha": ALPHAS},
        ),
        (
            "ElasticNet",
            build_model(ElasticNet(random_state=RANDOM_STATE, max_iter=50000)),
            {"model__alpha": ALPHAS, "model__l1_ratio": [0.2, 0.5, 0.8]},
        ),
        (
            "Polinomial derajat 2 + Ridge",
            build_model(Ridge(random_state=RANDOM_STATE), polynomial=True, degree=2),
            {"model__alpha": ALPHAS},
        ),
        (
            "Polinomial + Ridge (target log1p)",
            build_model(
                TransformedTargetRegressor(
                    regressor=Ridge(random_state=RANDOM_STATE),
                    func=np.log1p,
                    inverse_func=np.expm1,
                )
            ),
            {"model__regressor__alpha": ALPHAS},
        ),
        (
            "Decision Tree (pembanding)",
            build_model(DecisionTreeRegressor(random_state=RANDOM_STATE)),
            {
                "model__max_depth": [4, 6, 8, 10, 12],
                "model__min_samples_leaf": [1, 3, 5, 10],
            },
        ),
    ]

    hasil = [
        evaluasi(nama, pipeline, grid, X_train, y_train, X_test, y_test)
        for nama, pipeline, grid in kandidat
    ]

    tabel = pd.DataFrame(hasil)
    semua_model, tabel = tabel.pop("_model"), tabel

    # Model linear terbaik dipilih dari RMSE validasi silang, bukan dari data uji,
    # agar data uji tetap menjadi penilaian yang jujur.
    linear = tabel[~tabel["Model"].str.contains("Baseline|Decision")]
    idx_terbaik = int(linear["RMSE CV"].idxmin())
    model_terbaik = semua_model[idx_terbaik]
    nama_terbaik = tabel.loc[idx_terbaik, "Model"]

    joblib.dump(model_terbaik, MODEL_OUT, compress=3)
    tabel.round(3).to_csv(TABLE_OUT, index=False, encoding="utf-8-sig")

    hasil_uji = tabel.loc[idx_terbaik]
    print("\n" + "=" * 78)
    print("Model aplikasi yang disimpan :", nama_terbaik)
    print(
        f"  RMSE uji / MAE uji / R2 uji: "
        f"{hasil_uji['RMSE uji']:.3f} / {hasil_uji['MAE uji']:.3f} / {hasil_uji['R2 uji']:.3f}"
    )
    print("  Parameter terbaik          :", hasil_uji["Parameter terbaik"])

    # Verifikasi: model tersimpan harus bisa menerima input form mentah.
    dimuat = joblib.load(MODEL_OUT)
    contoh = prepare_input(
        jam=8,
        suhu=25,
        kelembapan=60,
        kecepatan_angin=2,
        visibility=1000,
        radiasi_matahari=0.5,
        hujan=0,
        salju=0,
        musim="Summer",
        hari_libur="No Holiday",
    )
    pred = float(np.ravel(dimuat.predict(contoh))[0])
    print(f"  Prediksi contoh form (jam 08.00, 25 C, 60%, 2 m/s, Summer, No Holiday): {pred:.1f} sepeda")
    print("  model_app.joblib menerima DataFrame form mentah: OK")
    print("=" * 78)
    print(f"\nBerkas tersimpan: {MODEL_OUT.name}, {TABLE_OUT.name}")

    # Ringkasan pembagian data (dicetak, tidak menimpa berkas notebook).
    tanggal = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    print("\nPembagian data kronologis:")
    print(f"  Latih : {X_train.shape[0]} baris, {tanggal.iloc[0].date()} s.d. {tanggal.iloc[batas - 1].date()}")
    print(f"  Uji   : {X_test.shape[0]} baris, {tanggal.iloc[batas].date()} s.d. {tanggal.iloc[-1].date()}")
    print(f"  Baris {FUNCTIONING} = No pada data uji: {int((X_test[FUNCTIONING] == 'No').sum())}")
    print(f"  Jam yang di-one-hot: {HOUR} 0-23 (drop kategori pertama)")


if __name__ == "__main__":
    main()
