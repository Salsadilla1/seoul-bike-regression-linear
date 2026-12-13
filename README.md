# Prediksi Jumlah Sewa Sepeda per Jam Berdasarkan Cuaca dan Waktu dengan Regresi Linear

## Deskripsi Proyek

Proyek ini merupakan implementasi Machine Learning untuk memprediksi jumlah penyewaan sepeda per jam berdasarkan kondisi cuaca dan waktu menggunakan algoritma **Regresi Linear**.

Penelitian ini menggunakan dataset Seoul Bike Sharing Demand yang berisi informasi penyewaan sepeda berdasarkan waktu, kondisi cuaca, dan beberapa faktor lainnya.

## Tujuan Proyek

1. Memahami karakteristik dataset penyewaan sepeda.
2. Menganalisis hubungan antara kondisi cuaca, waktu, dan jumlah penyewaan sepeda.
3. Melakukan data cleaning dan preprocessing.
4. Membangun model prediksi menggunakan Regresi Linear.
5. Mengevaluasi performa model dalam memprediksi jumlah penyewaan sepeda.

## Informasi Dataset

- **Nama Dataset:** Seoul Bike Sharing Demand
- **Sumber:** UCI Machine Learning Repository
- **Jumlah Data:** 8.760 baris
- **Jumlah Kolom:** 14 kolom
- **Target Prediksi:** `Rented Bike Count`
- **Lisensi:** CC BY 4.0
- **Periode Data:** 1 Desember 2017 – 30 November 2018

Link dataset: https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand

## Metode yang Digunakan

Algoritma Machine Learning yang digunakan dalam proyek ini adalah **Linear Regression (Regresi Linear)**. Model linear terbaik berdasarkan RMSE validasi silang adalah **Polinomial derajat 2 + Ridge** (`alpha = 0,001`).

Ringkasan performa model pada data uji:

| Metrik | Nilai |
|---|---:|
| MAE | 278,326 |
| RMSE | 381,187 |
| R² | 0,651 |

Model pembanding Decision Tree memiliki RMSE data uji yang lebih rendah, tetapi aplikasi tetap memakai model linear sesuai fokus penelitian.

## Tahapan Proyek

1. Import Library
2. Memuat Dataset
3. Data Understanding
4. Exploratory Data Analysis (EDA)
5. Data Cleaning
6. Data Preprocessing
7. Pembagian Data Training dan Testing
8. Pembangunan Model Regresi Linear
9. Evaluasi Model
10. Kesimpulan

## Struktur Repositori

```text
seoul-bike-regression-linear-main/
├── app.py                          # Aplikasi demo Streamlit (dashboard)
├── model.joblib                    # Model terlatih (pipeline preprocessing + model)
├── hasil_model.csv                 # Tabel hasil evaluasi semua model
├── SeoulBikeData.csv               # Dataset mentah
├── Data_Preprocessing_Lengkap.xlsx # Hasil preprocessing
├── Prediksi_Sewa_Sepeda_.ipynb     # Notebook eksperimen
├── requirements.txt                # Dependensi aplikasi
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml                 # Tema Terang/Gelap dan palet grafik
└── reports/
    ├── Draf_Bab5_4.docx            # Draf siap tempel ke laporan Word
    ├── draf_bab5_4.md              # Draf laporan subbab 5.4 (Markdown)
    ├── gambar_5_7_tampilan_awal.png
    └── gambar_5_8_hasil_prediksi.png
```

## Menjalankan Aplikasi Streamlit

### 1. Prasyarat

- Python 3.10–3.13
- pip
- Windows, macOS, atau Linux

### 2. Instal dependensi

Disarankan memakai virtual environment agar pustaka proyek tidak bercampur dengan pustaka sistem.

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

> Penting: `model.joblib` dibuat dengan **scikit-learn 1.6.1**. Versi tersebut sudah
> dipatok pada `requirements.txt` agar model dapat dimuat tanpa peringatan
> ketidakcocokan versi.

### 3. Jalankan aplikasi

Dari folder utama proyek:

```bash
streamlit run app.py
```

Browser akan terbuka otomatis pada `http://localhost:8501`. Jika tidak terbuka,
buka alamat tersebut secara manual.

### 4. Menghentikan aplikasi

Tekan `Ctrl+C` pada terminal.

## Fitur Aplikasi

Aplikasi berupa dashboard dengan navbar dan empat halaman:

- **Ringkasan** — hero, kartu KPI, grafik permintaan per jam, tren bulanan, rata-rata
  per musim, dan sorotan insight dari dataset.
- **Prediksi** — simulasi langsung dengan slider/selectbox, tombol skenario cepat
  (pagi sibuk, sore sibuk, malam sepi, hujan, dingin, akhir pekan), kartu hasil,
  gauge posisi prediksi, radar profil kondisi, dan riwayat pengujian.
- **Analisis Data** — filter musim (pill) dan rentang jam, lalu grafik interaktif
  per jam per musim, sebaran suhu, kelembapan, dan curah hujan, distribusi target,
  tren bulanan, korelasi fitur terhadap target, matriks korelasi antarvariabel, serta
  rata-rata permintaan menurut hari operasional dan hari libur.
- **Performa Model** — KPI metrik, grafik perbandingan RMSE/R² semua model, dan tabel
  lengkap dari `hasil_model.csv`.

Fitur lain:

- Kategori permintaan (rendah, sedang, tinggi, sangat tinggi) berdasarkan kuartil target.
- Perbandingan prediksi dengan rata-rata dataset dan rata-rata pada jam yang dipilih.
- Peringatan otomatis untuk input di luar rentang data latih, prediksi negatif, dan
  prediksi yang melebihi nilai maksimum target.
- Aturan domain: `Functioning Day = No` selalu ditampilkan 0 karena layanan tidak beroperasi.
- Riwayat pengujian skenario yang dapat diunduh sebagai CSV (untuk mengisi Tabel 5.9).
- Mode **Terang/Gelap** lewat satu tombol ikon di navbar; pilihan tersimpan di browser.
- Grafik Plotly interaktif (hover, legenda, zoom) dan tabel HTML yang ikut berubah tema.

## Cara Kerja Singkat

1. `app.py` memuat `model.joblib`, `hasil_model.csv`, dan `SeoulBikeData.csv`.
2. Input form disusun menjadi satu baris DataFrame dengan nama kolom yang sama seperti
   saat pelatihan.
3. Pipeline preprocessing melakukan imputasi, standardisasi, dan one-hot encoding.
4. Model **Polinomial derajat 2 + Ridge** menghitung prediksi.
5. Hasil ditampilkan beserta kategori, peringatan kewajaran, dan grafik konteks.

Catatan teknis: `model.joblib` menyimpan pipeline dua tahap. Tahap kedua dilatih dengan
DataFrame bernama fitur hasil preprocessing. Karena itu, `app.py` menyusun ulang nama
fitur setelah tahap preprocessing sebelum memanggil model. Hal ini tidak mengubah hasil
prediksi; nilai MAE, RMSE, dan R² pada data uji tetap sama dengan `hasil_model.csv`.

## Apakah Perlu Google Colab?

**Tidak.** Bagian aplikasi (Streamlit) cukup dijalankan di laptop secara lokal dengan
Python. Google Colab hanya dipakai untuk menjalankan notebook pelatihan dan eksperimen
model. Colab bukan tempat yang cocok untuk menjalankan server Streamlit dalam waktu lama
karena sesi Colab dapat berhenti; untuk presentasi, jalankan aplikasi langsung di laptop
agar demo berjalan hidup.

Jika benar-benar harus memakai Colab, aplikasi dapat dijalankan dengan bantuan tunnel
seperti ngrok atau cloudflared, tetapi cara tersebut lebih rumit dan tidak disarankan
untuk demo di kelas.

## Tools dan Library

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Matplotlib
- Seaborn
- Scikit-learn 1.6.1
- Joblib
- Jupyter Notebook / Google Colab (untuk eksperimen)

## Repository

Repository ini digunakan untuk menyimpan notebook, dataset pendukung, aplikasi demo,
dan dokumentasi pengerjaan proyek Machine Learning prediksi jumlah penyewaan sepeda.
