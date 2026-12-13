# Draf Bab V — Subbab 5.4 Implementasi UI / Demo

> Berkas ini adalah draf teks untuk bagian **5.4 Implementasi UI / Demo** pada laporan.
> Angka prediksi di Tabel 5.9 berasal dari `model.joblib` yang sama dengan yang dipakai
> aplikasi. Ganti nama berkas gambar bila nama screenshot di laporan berbeda.

## 5.4 Implementasi UI / Demo

Antarmuka aplikasi dibuat menggunakan **Streamlit** dan dijalankan secara lokal dengan
perintah `streamlit run app.py`. Aplikasi berbentuk dashboard dengan **navbar** di bagian
atas dan empat halaman, yaitu **Ringkasan**, **Prediksi**, **Analisis Data**, dan
**Performa Model**. Navbar memuat merek aplikasi, tombol navigasi antanhalaman, dan satu
tombol ikon untuk mengganti mode **Terang/Gelap**. Aplikasi memuat model tersimpan
`model.joblib`, tabel evaluasi `hasil_model.csv`, dan dataset `SeoulBikeData.csv`; seluruh
angka pada dashboard dihitung dari berkas yang sama dengan laporan.

Halaman **Prediksi** menyediakan form interaktif untuk jam, bulan, hari, musim, status
hari libur, status operasional layanan, serta kondisi cuaca (suhu, kelembapan, kecepatan
angin, jarak pandang, suhu titik embun, radiasi matahari, curah hujan, dan salju). Bulan
dan hari langsung dipakai untuk membentuk fitur `Month` dan `DayOfWeek`, sedangkan kolom
`Date` tidak dimasukkan ke model. Seluruh fitur disusun dengan nama kolom yang sama seperti
saat pelatihan agar pipeline preprocessing dapat menerima input pengguna. Hasil prediksi
diperbarui secara langsung setiap kali pengguna mengubah input, tanpa perlu menekan tombol
prediksi terpisah.

Alur kerja aplikasi terdiri atas tiga tahap. Pertama, pengguna mengatur kondisi melalui
slider dan selectbox, atau memilih salah satu **skenario cepat** (pagi sibuk, sore sibuk,
malam sepi, hujan, dingin, akhir pekan). Kedua, aplikasi menyusun satu baris data sesuai
urutan fitur model, menjalankan pipeline preprocessing, lalu memanggil model regresi linear
terbaik, yaitu **Polinomial derajat 2 + Ridge** dengan `alpha = 0,001`. Ketiga, aplikasi
menampilkan prediksi jumlah sepeda per jam, kategori permintaan, posisi prediksi pada gauge
berdasarkan kuartil data, persentil, perbandingan dengan rata-rata dataset dan rata-rata
pada jam tersebut, serta peringatan bila input berada di luar rentang data latih. Model
dimuat sekali menggunakan cache Streamlit agar aplikasi tidak membaca ulang berkas model
pada setiap interaksi.

Aplikasi juga menerapkan dua aturan tampilan yang berkaitan dengan kewajaran hasil.
Pertama, prediksi negatif ditampilkan sebagai 0 karena jumlah sewa tidak mungkin negatif.
Kedua, apabila status **Functioning Day = No**, prediksi ditampilkan 0 karena seluruh
baris dengan kondisi tersebut pada dataset memiliki target 0. Selain itu, aplikasi memberi
peringatan apabila nilai cuaca berada di luar rentang data latih, prediksi melebihi nilai
maksimum target, titik embun berada di atas suhu udara, atau musim tidak sesuai dengan
bulan yang dipilih. Peringatan ini penting karena model polinomial dapat menghasilkan
ekstrapolasi yang tidak wajar pada kombinasi input ekstrem.

Halaman **Ringkasan** menampilkan hero, tujuh kartu KPI, grafik permintaan per jam, tren
bulanan, rata-rata per musim, sorotan insight, dan ringkasan model. Halaman **Analisis
Data** menyediakan filter musim dan rentang jam, lalu menampilkan grafik interaktif
permintaan per jam menurut musim, sebaran suhu, kelembapan, dan curah hujan terhadap
permintaan, distribusi target, tren bulanan, korelasi fitur terhadap target, matriks
korelasi antarvariabel, serta rata-rata permintaan menurut hari operasional dan hari
libur. Grafik-grafik tersebut melengkapi visualisasi EDA pada notebook pelatihan sehingga
pembaca dapat memeriksa pola yang sama secara interaktif. Halaman **Performa Model**
menampilkan metrik RMSE/MAE/R², grafik perbandingan seluruh model, dan tabel lengkap dari
`hasil_model.csv`. Semua grafik dibuat dengan **Plotly** sehingga dapat di-hover, di-zoom,
dan legendanya diklik; warna grafik, kartu, dan tabel mengikuti tema Terang/Gelap.

Aplikasi juga menyediakan riwayat pengujian skenario dalam bentuk tabel dan grafik batang.
Riwayat dapat diunduh sebagai CSV sehingga dapat dipakai untuk mengisi Tabel 5.9.
Dengan demikian, demo tidak hanya menampilkan satu prediksi, tetapi juga memudahkan
penguji membandingkan beberapa kondisi cuaca dan waktu.

**Gambar 5.7 Tampilan Awal Aplikasi Streamlit**

`reports/gambar_5_7_tampilan_awal.png`

Tampilan awal menunjukkan navbar, hero, kartu ringkasan, dan grafik pola permintaan pada
halaman **Ringkasan**. Kartu KPI memperlihatkan 8.760 observasi, rata-rata 705 sepeda/jam,
jam tersibuk pukul 18.00, serta R² data uji 0,651 dengan MAE 278 sepeda/jam. Nilai tersebut
menunjukkan bahwa model masih memiliki galat yang cukup besar dibanding rata-rata target,
sehingga prediksi perlu diposisikan sebagai estimasi, bukan angka operasional yang pasti.

**Gambar 5.8 Tampilan Hasil Prediksi Aplikasi**

`reports/gambar_5_8_hasil_prediksi.png`

Gambar 5.8 menampilkan halaman **Prediksi** beserta kartu hasil. Contoh pada gambar memakai
bulan Juni, hari Jumat, pukul 18.00, suhu 25 °C, kelembapan 55%, kecepatan angin 1,5 m/s,
jarak pandang 2.000 (satuan 10 m), suhu titik embun 14 °C, radiasi matahari 1,2 MJ/m²,
tanpa hujan, musim Summer, bukan hari libur, dan layanan beroperasi. Model memprediksi
**1.735 sepeda/jam**, yaitu 1.030 sepeda/jam lebih tinggi daripada rata-rata dataset
(705 sepeda/jam). Prediksi ini masuk kategori **sangat tinggi** dan wajar secara arah
karena berada pada jam pulang kerja dengan cuaca cerah pada musim panas. Di bawah kartu
hasil, gambar menampilkan gauge posisi prediksi; tab konteks jam, profil kondisi, dan
riwayat pengujian tersedia pada bagian halaman berikutnya.

### Tabel 5.9 Skenario Uji Aplikasi

| No | Input (tanggal, jam, cuaca, musim, status) | Prediksi (sepeda/jam) | Kewajaran |
|---:|---|---:|---|
| 1 | 15 Jun 2018, 18.00; 25 °C; RH 55%; angin 1,5 m/s; visibility 2.000; dew point 14 °C; radiasi 1,2; hujan 0; salju 0; Summer; No Holiday; Yes | 1.735 | Wajar; jam pulang kerja, cuaca cerah, permintaan tinggi |
| 2 | 16 Apr 2018, 08.00; 15 °C; RH 55%; angin 1,5 m/s; visibility 2.000; dew point 8 °C; radiasi 0,8; hujan 0; salju 0; Spring; No Holiday; Yes | 870 | Wajar; jam berangkat kerja, suhu sejuk |
| 3 | 9 Okt 2018, 23.00; 12 °C; RH 72%; angin 1,2 m/s; visibility 1.500; dew point 7 °C; radiasi 0; hujan 0; salju 0; Autumn; No Holiday; Yes | 1.199 | Cukup wajar; malam masih ada aktivitas, tetapi lebih rendah dari puncak sore |
| 4 | 9 Jan 2018, 08.00; −5 °C; RH 40%; angin 2,5 m/s; visibility 2.000; dew point −14 °C; radiasi 0,2; hujan 0; salju 0; Winter; No Holiday; Yes | 247 | Wajar; musim dingin dan suhu sangat rendah menekan permintaan |
| 5 | 6 Jun 2018, 12.00; 28 °C; RH 45%; angin 1,8 m/s; visibility 2.000; dew point 15 °C; radiasi 2,2; hujan 0; salju 0; Summer; Holiday; Yes | 1.056 | Wajar; siang hari libur, cuaca panas dan cerah |
| 6 | 11 Jul 2018, 18.00; 22 °C; RH 85%; angin 2,5 m/s; visibility 1.200; dew point 19 °C; radiasi 0,3; hujan 2 mm; salju 0; Summer; No Holiday; Yes | 358 | Wajar; hujan dan kelembapan tinggi menurunkan permintaan dibanding kondisi kering |

Skenario tambahan dengan **Functioning Day = No** pada kondisi yang sama dengan
skenario 1 menghasilkan 0 sepeda/jam karena layanan tidak beroperasi. Nilai ini
ditampilkan berdasarkan aturan domain, bukan semata-mata keluaran model, sebab model
polinomial dapat memberi nilai positif pada kombinasi input tersebut.

### Pembahasan Hasil Uji Aplikasi

Hasil pada Tabel 5.9 menunjukkan bahwa aplikasi merespons perbedaan jam, musim, dan
cuaca dengan arah yang masuk akal. Jam pulang kerja dengan cuaca cerah menghasilkan
prediksi tertinggi, sedangkan pagi musim dingin menghasilkan prediksi terendah. Hujan
sebesar 2 mm pada skenario 6 juga menurunkan prediksi dibanding kondisi kering pada
jam yang sama. Meskipun demikian, selisih angka antarskenario tidak dapat ditafsirkan
sebagai hubungan kausal, karena model hanya menangkap pola asosiatif pada data historis.

Keterbatasan utama aplikasi adalah ketergantungan pada kualitas dan cakupan data latih.
Data hanya berasal dari satu kota dan satu periode (1 Desember 2017–30 November 2018),
sehingga prediksi untuk kondisi di luar periode tersebut belum tentu berlaku. Selain
itu, model polinomial derajat 2 dapat menghasilkan nilai ekstrem pada kombinasi input
yang jauh dari data latih. Aplikasi sudah memberi peringatan untuk kondisi tersebut,
tetapi angka tetap ditampilkan sesuai keluaran model (kecuali prediksi negatif dan
Functioning Day = No yang ditampilkan 0). Oleh karena itu, aplikasi ini sesuai untuk
demonstrasi dan pembanding awal, bukan untuk pengambilan keputusan operasional.

Aplikasi dijalankan secara **lokal** dan tidak memerlukan Google Colab. Google Colab
hanya digunakan untuk menjalankan notebook pelatihan dan eksperimen model. Untuk
presentasi, aplikasi dijalankan langsung di laptop dengan perintah
`streamlit run app.py` agar demo berjalan hidup, bukan berupa screenshot. Langkah
menjalankan aplikasi juga dicantumkan pada `README.md`.
