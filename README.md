# Prediksi Jumlah Sewa Sepeda per Jam Berdasarkan Cuaca dan Waktu dengan Regresi Linear

## Deskripsi Proyek

Proyek PjBL Machine Learning ini memprediksi **jumlah sepeda yang disewa per jam**
(`Rented Bike Count`) dari kondisi cuaca dan waktu menggunakan **Regresi Linear**
(OLS, Ridge, Lasso, ElasticNet, dan polinomial derajat 2 + Ridge).
Dataset yang dipakai adalah **Seoul Bike Sharing Demand** dari UCI Machine Learning
Repository.

Repositori berisi tiga bagian yang saling melengkapi: notebook eksperimen
(`Prediksi_Sewa_Sepeda_.ipynb`), modul preprocessing yang dapat dipakai ulang
(`preprocessing.py`), dan aplikasi demo Streamlit (`app.py`).

## Tujuan Proyek

1. Memahami karakteristik dataset penyewaan sepeda.
2. Menganalisis hubungan antara kondisi cuaca, waktu, dan jumlah penyewaan sepeda.
3. Melakukan data cleaning dan preprocessing.
4. Membangun model prediksi menggunakan Regresi Linear beserta pembandingnya.
5. Mengevaluasi performa model dengan MAE, RMSE, R², dan analisis residual.
6. Menyediakan aplikasi yang dapat memprediksi jumlah sewa dari input pengguna.

## Informasi Dataset

- **Nama:** Seoul Bike Sharing Demand
- **Sumber:** UCI Machine Learning Repository (ID 560)
- **Jumlah data:** 8.760 baris × 14 kolom
- **Target:** `Rented Bike Count`
- **Periode:** 1 Desember 2017 – 30 November 2018 (365 hari × 24 jam)
- **Lisensi:** CC BY 4.0
- **Kualitas data:** 0 missing value, 0 duplikat

Link: <https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand>

Sitasi (APA):

> Easwaramoorthy, S. (2020). *Seoul Bike Sharing Demand* [Dataset]. UCI Machine Learning
> Repository. https://doi.org/10.24432/C5F62R

Penjelasan setiap kolom ada di [`data_dictionary.md`](data_dictionary.md).

## Dua Model dalam Proyek Ini

Ada dua model karena kebutuhan laporan dan kebutuhan aplikasi berbeda. Keduanya memakai
dataset, pembagian data, dan prosedur validasi yang sama (`TimeSeriesSplit`, 5 lipatan),
tetapi **desain fitur berbeda**:

| | Model laporan (notebook) | Model aplikasi (`app.py`) |
|---|---|---|
| Berkas model | `model.joblib` | `model_app.joblib` |
| Tabel evaluasi | `hasil_model.csv` | `hasil_model_app.csv` |
| Fitur | 16 fitur: cuaca, one-hot musim/hari/libur, **`Month`, `DayOfWeek`**, jam sin/cos | 10 input form: jam (one-hot 0–23), suhu, kelembapan, angin, visibility, radiasi, hujan, salju, musim, hari libur |
| Model terbaik (RMSE CV) | Polinomial derajat 2 + Ridge, `alpha = 100` | Polinomial derajat 2 + Ridge, `alpha = 10` |
| RMSE uji | 410,717 | 353,468 |
| MAE uji | 291,639 | 271,240 |
| R² uji | 0,552 | 0,668 |

Alasannya: form aplikasi hanya meminta 10 kondisi (sesuai lembar tugas), sehingga
`Month` dan `DayOfWeek` tidak tersedia saat prediksi. Model aplikasi dilatih ulang dengan
tepat fitur yang bisa diisi pengguna supaya tidak terjadi ketidakcocokan fitur
(*train/serve skew*). Jam di aplikasi memakai **one-hot 23 dummy**, bukan sin/cos, karena
puncak permintaan jam 08.00 dan 18.00 tertangkap jauh lebih baik (R² uji 0,688 vs 0,552
pada uji coba yang sama). Perubahan ini didokumentasikan pada tab **Performa Model** di
aplikasi.

Keduanya tetap **Regresi Linear**: satu model utama untuk laporan, satu model deployment
untuk aplikasi.

`model.joblib` bukan model siap pakai untuk data mentah: preprocessor notebook menambahkan
`Month`, `DayOfWeek`, `Hour_sin`, dan `Hour_cos` sebelum memanggil `predict()`. Memuatnya
lalu langsung memberi `SeoulBikeData.csv` akan memunculkan `ValueError: columns are missing`.
Itu normal — jalankan notebook untuk mereproduksi model laporan beserta fitur turunannya.
Untuk prediksi dari form, pakai `model_app.joblib` (tab **Prediksi**).

## Hasil Evaluasi

### Model laporan — `hasil_model.csv` (notebook)

| Model | RMSE CV | MAE uji | RMSE uji | R² uji |
|---|---:|---:|---:|---:|
| Baseline (rata-rata) | 687,179 | 500,999 | 616,819 | −0,011 |
| Linear Regression (OLS) | 507,133 | 320,168 | 411,408 | 0,550 |
| Ridge (`alpha = 0,001`) | 507,133 | 320,167 | 411,408 | 0,550 |
| Lasso (`alpha = 0,001`) | 507,134 | 320,149 | 411,399 | 0,550 |
| ElasticNet (`alpha = 0,001`, `l1_ratio = 0,8`) | 507,191 | 319,025 | 411,155 | 0,551 |
| **Polinomial derajat 2 + Ridge (`alpha = 100`)** | **425,337** | **291,639** | **410,717** | **0,552** |
| Polinomial + Ridge (target log1p) | 546,010 | 400,059 | 537,420 | 0,232 |
| Decision Tree (`max_depth = 8`, `leaf = 5`) — pembanding | 374,752 | 264,188 | 391,468 | 0,593 |

Model linear terbaik dipilih dari **RMSE validasi silang terendah** (425,337 untuk
polinomial + Ridge vs 507,133 untuk OLS), bukan dari data uji, agar data uji tetap
menjadi penilaian yang jujur. Decision Tree
mempunyai RMSE uji lebih rendah, tetapi hanya berperan sebagai pembanding karena fokus
penelitian adalah regresi linear.

### Model aplikasi — `hasil_model_app.csv` (`train_app_model.py`)

| Model | RMSE CV | MAE uji | RMSE uji | R² uji |
|---|---:|---:|---:|---:|
| Baseline (rata-rata) | 687,179 | 500,999 | 616,819 | −0,011 |
| Linear Regression (OLS) | 450,318 | 255,400 | 342,812 | 0,688 |
| Ridge (`alpha = 0,001`) | 450,318 | 255,400 | 342,812 | 0,688 |
| Lasso (`alpha = 0,1`) | 451,618 | 254,820 | 342,706 | 0,688 |
| ElasticNet | 450,695 | 255,103 | 342,867 | 0,687 |
| **Polinomial derajat 2 + Ridge (`alpha = 10`)** | **441,389** | **271,240** | **353,468** | **0,668** |
| Polinomial + Ridge (target log1p) | 534,995 | 244,101 | 362,878 | 0,650 |
| Decision Tree — pembanding | 457,132 | 342,447 | 508,077 | 0,314 |

Prediksi negatif (86 pada model aplikasi) dipotong menjadi 0 saat ditampilkan, karena
jumlah sewa tidak mungkin negatif.

### Analisis residual (model laporan, OLS)

- Durbin-Watson 0,502 → residual masih berkorelasi positif (pola waktu belum terserap penuh).
- Breusch-Pagan p < 0,001 → ada heteroskedastisitas.
- 33 prediksi negatif pada model polinomial di data uji.
- Galat terbesar terjadi pada jam sibuk dan saat cuaca ekstrem.

## Struktur Repositori

```text
seoul-bike-regression-linear/
├── app.py                          # Aplikasi Streamlit (tugas Ripa)
├── train_app_model.py              # Pelatihan ulang model aplikasi (reproducible)
├── preprocessing.py                # Modul preprocessing bersama (dipakai app + training)
├── model_app.joblib                # Model aplikasi: pipeline lengkap, siap predict
├── hasil_model_app.csv             # Tabel evaluasi kandidat model aplikasi
├── model.joblib                    # Model laporan dari notebook
├── hasil_model.csv                 # Tabel evaluasi model laporan (notebook)
├── hasil_pembagian_data.csv        # Ringkasan pembagian data latih/uji
├── Prediksi_Sewa_Sepeda_.ipynb     # Notebook eksperimen lengkap (211 sel)
├── Prediksi_Sewa_Sepeda_.html      # Ekspor HTML notebook
├── SeoulBikeData.csv               # Dataset mentah
├── Data_Preprocessing_Lengkap.xlsx # Hasil preprocessing
├── tabel_vif.csv                   # VIF dengan/tanpa Dew point
├── tabel_vif_training.csv          # VIF pada data latih
├── tabel_keputusan_preprocessing.csv # Rekap keputusan preprocessing
├── data_dictionary.md              # Kamus data
├── requirements.txt
└── README.md
```

## Menjalankan Proyek

### 1. Prasyarat

- Python **3.11–3.13** (scikit-learn 1.9.1 dan Streamlit 1.68.0 tidak mendukung 3.10)
- pip

### 2. Instal dependensi

Disarankan memakai virtual environment agar pustaka proyek tidak bercampur dengan
pustaka sistem.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> `model_app.joblib` dibuat dengan **scikit-learn 1.9.1**, versi yang juga dipakai
> notebook untuk membuat `model.joblib`. Versi itu dipatok pada `requirements.txt` agar
> kedua model dapat dimuat tanpa peringatan ketidakcocokan versi. Bila Anda memakai versi
> scikit-learn lain, jalankan ulang `python train_app_model.py` (dan notebook bila perlu).

### 3. Melatih ulang model aplikasi (opsional, ±2 menit)

Berkas `model_app.joblib` dan `hasil_model_app.csv` sudah disertakan. Langkah ini hanya
perlu dijalankan bila Anda ingin mereproduksi angkanya dari nol:

```bash
python train_app_model.py
```

Skrip akan mencetak perbandingan delapan kandidat model, memilih model linear dengan
RMSE validasi silang terendah, menyimpan model, lalu menguji bahwa model tersimpan bisa
menerima input form mentah.

Cek modul preprocessing secara terpisah:

```bash
python preprocessing.py
```

### 4. Jalankan aplikasi

```bash
streamlit run app.py
```

Browser terbuka otomatis pada `http://localhost:8501`. Hentikan dengan `Ctrl+C`.
Aplikasi membutuhkan tiga berkas di folder yang sama: `SeoulBikeData.csv`,
`model_app.joblib`, dan `hasil_model_app.csv`.

### 5. Jalankan notebook (untuk laporan)

```bash
jupyter notebook Prediksi_Sewa_Sepeda_.ipynb
```

Notebook memakai Google Colab atau Jupyter lokal. Catatan: menjalankan ulang notebook
akan menimpa `model.joblib` dan `hasil_model.csv` (model laporan). Berkas aplikasi
(`model_app.joblib`, `hasil_model_app.csv`) tidak tersentuh.

## Fitur Aplikasi

Aplikasi terdiri dari empat tab:

- **Prediksi** — form 10 input (jam, suhu, kelembapan, kecepatan angin, visibility,
  radiasi matahari, hujan, salju, musim, hari libur), empat tombol skenario cepat
  (pagi sibuk, sore sibuk, malam sepi, hujan), lalu kartu hasil berisi estimasi jumlah
  sepeda, kategori permintaan (kuartil target), perbandingan dengan rata-rata jam
  tersebut, periode prediksi, dan metode.
- **Ringkasan Data** — kartu KPI (observasi, rata-rata sewa, jam tersibuk, permintaan
  maksimum), grafik rata-rata per jam, rata-rata per musim, dan tren bulanan.
- **Performa Model** — KPI metrik model aplikasi, tabel seluruh kandidat model, grafik
  RMSE, dan penjelasan mengapa angkanya berbeda dari tabel laporan.
- **Tentang** — ringkasan proyek, keterbatasan, sumber dataset, sitasi, dan pembagian
  tugas.

Detail perilaku:

- Nilai awal form sama dengan contoh pada lembar tugas: jam 08.00, suhu 25 °C,
  kelembapan 60%, angin 2 m/s, radiasi 0,5 MJ/m², visibility 1.000, Summer,
  No Holiday.
- Kategori permintaan memakai kuartil target pada 8.465 jam operasional.
- Prediksi negatif ditampilkan sebagai 0 disertai keterangan nilai mentahnya.
- Aplikasi mengasumsikan `Functioning Day = Yes` (layanan beroperasi); asumsi ini
  tertulis di bawah form.
- Angka pada kartu hasil adalah keluaran model untuk input pengguna, bukan ilustrasi.

## Cara Kerja Singkat

1. `app.py` memuat `model_app.joblib`, `hasil_model_app.csv`, dan `SeoulBikeData.csv`.
2. Input form disusun menjadi satu baris DataFrame dengan nama kolom persis seperti
   dataset (`Temperature(°C)`, `Humidity(%)`, dan seterusnya).
3. Pipeline di dalam `model_app.joblib` menjalankan seluruh preprocessing: memilih
   kolom, menghitung fitur turunan, imputasi, one-hot encoding (musim, hari libur,
   `Functioning Day`, jam), lalu ekspansi polinomial derajat 2 pada fitur numerik dan
   standardisasi.
4. Estimator Ridge menghitung prediksi jumlah sewa.
5. Hasil ditampilkan beserta kategori permintaan dan konteks rata-rata jam tersebut.

Karena preprocessing berada **di dalam** pipeline, `app.py` cukup memanggil
`model.predict(df_form)` tanpa menyusun ulang nama fitur secara manual. Dengan begitu
fitur yang dipakai saat latih dan saat prediksi dijamin identik.

## Keterbatasan

- Model aplikasi hanya memakai 10 input form; `Month` dan `DayOfWeek` tidak tersedia,
  sehingga pola akhir pekan dan musiman hanya tertangkap sebagian.
- Aplikasi memprediksi jam operasional (`Functioning Day = Yes`). Bila layanan tutup,
  jumlah sewa sebenarnya 0.
- Model linear dapat menghasilkan nilai negatif pada kondisi ekstrem (misalnya hujan
  sangat lebat); nilai ditampilkan 0.
- Data hanya mencakup Desember 2017 – November 2018 di Seoul, belum tentu berlaku untuk
  tahun atau kota lain.
- R² 0,668 berarti sekitar 33% variasi permintaan belum dijelaskan model; prediksi
  sebaiknya dipakai sebagai estimasi, bukan kepastian.

## Tools dan Library

- Python 3.11–3.13
- Streamlit 1.68.0, Plotly (aplikasi)
- Pandas, NumPy (pengolahan data)
- Scikit-learn 1.9.1 (pemodelan)
- Joblib (penyimpanan model)
- Matplotlib, Seaborn, Statsmodels, SciPy (notebook: EDA, VIF, uji residual)
- Jupyter Notebook / Google Colab (eksperimen)

## Pembagian Tugas

| Anggota | Bagian |
|---|---|
| Sadil (Salsadilla) | EDA, Bab III & VI, administrasi |
| Titin (Christine) | Preprocessing, evaluasi & analisis |
| Aisyah | Pemodelan, baseline, tuning |
| Ripa (Nabiilah) | UI Streamlit, teori, pustaka, dokumentasi |

## Catatan Revisi

Revisi ini memperbaiki bagian aplikasi (tugas Ripa) dan konsistensi angka:

1. `app.py` ditulis ulang agar form berisi 10 input sesuai lembar tugas dan hasil
   prediksi ditampilkan seperti contoh pada lembar tugas.
2. `model_app.joblib` dilatih ulang dengan pipeline lengkap, sehingga aplikasi dapat
   memprediksi langsung dari input form (sebelumnya aplikasi memanggil model tanpa
   tahap preprocessing dan gagal karena kolom `Hour_sin`/`Hour_cos` tidak ada).
3. Seluruh angka pada README dan aplikasi kini berasal dari berkas hasil yang benar-benar
   dihasilkan kode (`hasil_model.csv` dan `hasil_model_app.csv`), bukan angka contoh.
4. Struktur repositori pada README disesuaikan dengan isi repositori sebenarnya.
5. `train_app_model.py` dan `preprocessing.py` kini memakai path relatif terhadap berkas
   skrip (`__file__`), sehingga tetap jalan bila dijalankan dari direktori lain.
6. `requirements.txt` mematok Streamlit 1.68.0 dan scikit-learn 1.9.1 (versi yang diuji),
   dan README memperbaiki prasyarat Python menjadi 3.11–3.13.
7. Slider aplikasi memakai batas rentang data (`INPUT_BOUNDS`) sebagai satu sumber
   kebenaran, sehingga tidak ada ekstrapolasi di luar data latih.
8. Dijelaskan bahwa `model.joblib` milik notebook membutuhkan fitur turunan tanggal dan
   tidak bisa dipanggil dengan data mentah; aplikasi memakai `model_app.joblib`.
