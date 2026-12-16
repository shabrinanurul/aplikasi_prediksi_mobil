# RentPredict — Sistem Prediksi Penyewaan Mobil Harian

Aplikasi web berbasis **Python Flask** yang mengintegrasikan model *Machine Learning* (**Random Forest Regressor**) untuk memprediksi jumlah penyewaan mobil harian berdasarkan pola waktu dan riwayat penyewaan sebelumnya.

---

## Deskripsi Proyek

Proyek ini merupakan implementasi tahap *deployment* dari pemodelan deret waktu (*time series*) penyewaan kendaraan harian pada rentang data **2021-01-03 hingga 2025-12-31** (1.824 hari dengan total 1.000 transaksi tercatat). Model yang telah dilatih dan disetel parameternya di Google Colab diekspor menggunakan `joblib` dan dihubungkan ke antarmuka web interaktif sehingga pengguna dapat melakukan simulasi prediksi dan memantau metrik evaluasi model secara langsung.

---

## Fitur Aplikasi

Aplikasi menyediakan tiga menu navigasi utama:

1. **Dashboard**
   * Menampilkan ringkasan statistik dataset historis (*Hari dalam data*, *Total penyewaan tercatat*, *Rata-rata penyewaan/hari*, dan *Rentang data*).
   * Menampilkan informasi algoritma model serta ringkasan hasil pengujian (*MAE* = 0,59 dan *RMSE* = 0,71).
2. **Prediksi Penyewaan Mobil**
   * Menyediakan formulir input interaktif untuk tujuh fitur masukan model:
     * `Tanggal (1–31)`
     * `Bulan (1–12)`
     * `Tahun`
     * `Hari dalam minggu`
     * `Jumlah penyewaan H-1` (*lag_1*)
     * `Jumlah penyewaan H-7` (*lag_7*)
     * `Rata-rata penyewaan 7 hari` (*rata_rata_7_hari*)
   * Menampilkan estimasi mentah dari model regresi beserta hasil pembulatannya ke bilangan terdekat (`penyewaan / hari`).
3. **Evaluasi Model**
   * Menyajikan metrik pengujian model pada data uji beserta panduan interpretasi tingkat akurasi.

---

## Struktur Direktori

```text
aplikasi_prediksi_mobil/
├── app.py                        # Skrip utama server web Flask dan routing
├── requirements.txt              # Daftar pustaka Python yang dibutuhkan
├── README.md                     # Dokumentasi proyek
├── dataset/
│   ├── bookings.csv              # Dataset transaksi penyewaan awal
│   └── daily_history.csv         # Rekapitulasi data penyewaan harian
└── model/
    ├── model_random_forest.pth   # Model Random Forest Regressor hasil tuning
    ├── model_random_forest.pkl   # Salinan model dalam format .pkl
    └── fitur_model.pkl           # Daftar urutan fitur masukan model
