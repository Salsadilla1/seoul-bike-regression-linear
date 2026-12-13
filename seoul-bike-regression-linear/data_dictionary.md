# Kamus Data — Seoul Bike Sharing Demand

Dataset: **Seoul Bike Sharing Demand** (UCI Machine Learning Repository, ID 560)
Berkas: `SeoulBikeData.csv` (encoding `latin1`, pemisah koma)
Ukuran: **8.760 baris × 14 kolom** · 0 missing value · 0 duplikat
Periode: **1 Desember 2017 – 30 November 2018**, satu baris = satu jam

## Daftar kolom

| No | Kolom | Tipe | Satuan / Nilai | Rentang data | Keterangan |
|---:|---|---|---|---|---|
| 1 | `Date` | teks (tanggal) | `DD/MM/YYYY` | 01/12/2017 – 30/11/2018 | Tanggal observasi. Dipakai untuk pembagian data kronologis dan (di notebook) untuk menurunkan `Month` dan `DayOfWeek`. Tidak masuk sebagai fitur model aplikasi. |
| 2 | `Rented Bike Count` | bilangan bulat | sepeda/jam | 0 – 3.556 | **Target (Y).** Jumlah sepeda yang disewa pada jam tersebut. Rata-rata 704,6 sepeda/jam pada seluruh data; 729,0 pada 8.465 jam operasional (`Functioning Day = Yes`, dipakai KPI aplikasi). |
| 3 | `Hour` | bilangan bulat | jam | 0 – 23 | Jam observasi. Di aplikasi diubah menjadi one-hot 23 dummy (acuan: jam 0). Di notebook diubah menjadi `Hour_sin` dan `Hour_cos`. |
| 4 | `Temperature(°C)` | desimal | °C | −17,8 – 39,4 | Suhu udara. Berkorelasi 0,913 dengan titik embun (VIF 87,73 bila keduanya dipakai). |
| 5 | `Humidity(%)` | bilangan bulat | % | 0 – 98 | Kelembapan relatif. |
| 6 | `Wind speed (m/s)` | desimal | m/s | 0 – 7,4 | Kecepatan angin. |
| 7 | `Visibility (10m)` | bilangan bulat | 10 m | 27 – 2.000 | Jarak pandang; nilai 1.000 berarti 10 km. |
| 8 | `Dew point temperature(°C)` | desimal | °C | −30,6 – 27,2 | Titik embun. **Dibuang** dari fitur karena multikolinearitas berat (VIF 116,49). Tersedia di dataset, tidak dipakai model. |
| 9 | `Solar Radiation (MJ/m2)` | desimal | MJ/m² | 0 – 3,52 | Radiasi matahari. Bernilai 0 pada malam hari. |
| 10 | `Rainfall(mm)` | desimal | mm | 0 – 35 | Curah hujan. Sebagian besar jam bernilai 0 (IQR = 0). |
| 11 | `Snowfall (cm)` | desimal | cm | 0 – 8,8 | Curah salju. Sebagian besar jam bernilai 0 (IQR = 0). |
| 12 | `Seasons` | kategori | `Spring`, `Summer`, `Autumn`, `Winter` | 4 kategori | Musim. One-hot dengan `drop_first` (acuan: Autumn). |
| 13 | `Holiday` | kategori | `Holiday`, `No Holiday` | 2 kategori | Hari libur nasional. 432 baris `Holiday`. One-hot (acuan: Holiday). |
| 14 | `Functioning Day` | kategori | `Yes`, `No` | 2 kategori | Apakah layanan beroperasi. 295 baris `No`, **seluruhnya bertarget 0**. One-hot (acuan: No). Aplikasi selalu memakai `Yes`. |

## Fitur yang dipakai model aplikasi (10 input)

| Input form | Kolom dataset | Transformasi |
|---|---|---|
| Jam | `Hour` | one-hot 23 dummy (jam 0 sebagai acuan) |
| Suhu | `Temperature(°C)` | imputasi median, ekspansi polinomial derajat 2, standardisasi |
| Kelembapan | `Humidity(%)` | idem |
| Kecepatan angin | `Wind speed (m/s)` | idem |
| Visibility | `Visibility (10m)` | idem |
| Radiasi matahari | `Solar Radiation (MJ/m2)` | idem |
| Hujan | `Rainfall(mm)` | idem |
| Salju | `Snowfall (cm)` | idem |
| Musim | `Seasons` | one-hot, acuan Autumn |
| Hari libur | `Holiday` | one-hot, acuan Holiday |
| *(asumsi)* | `Functioning Day = Yes` | one-hot, acuan No |

Jumlah fitur setelah preprocessing: 7 numerik + 23 dummy jam + 3 dummy musim
+ 1 dummy hari libur + 1 dummy `Functioning Day` = **35 fitur**. Model polinomial
kemudian mengekspansi 7 fitur numerik menjadi 35 suku (7 linier, 7 kuadrat, 21 interaksi),
sehingga total masuk ke estimator Ridge = 35 + 28 dummy = **63 fitur**.

## Catatan kualitas data

- **Tidak ada missing value dan duplikat.** Imputer tetap dipasang di pipeline agar
  input form yang kosong tidak membuat prediksi gagal.
- **Outlier cuaca dipertahankan** (hujan 528 baris, salju 443 baris, angin 161 baris
  menurut IQR). Kondisi ekstrem adalah sinyal nyata, bukan kesalahan input.
- **Target tidak ditransformasi.** `log1p` memperburuk kemiringan (skew 1,153 → −1,832)
  karena 295 nilai nol dari `Functioning Day = No`.
- **Pembagian data kronologis 80/20 tanpa shuffle:** 7.008 baris latih
  (1 Des 2017 – 18 Sep 2018) dan 1.752 baris uji (19 Sep – 30 Nov 2018).
  Data uji memuat 223 baris `Functioning Day = No`.

## Sumber dan lisensi

Easwaramoorthy, S. (2020). *Seoul Bike Sharing Demand* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5F62R

Lisensi data: **CC BY 4.0**.
