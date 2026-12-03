# Project-KA
# 📊 Analisis Kecemasan Publik Isu BBM

Aplikasi berbasis **Sistem Hibrida** yang menggabungkan **Artificial Neural Network (`MinMaxScaler` + `MLPClassifier`)** dan **Knowledge Base (27 Aturan IF-THEN + Rule 18B)** untuk mendeteksi tingkat kecemasan serta ketidakpuasan publik terhadap isu Bahan Bakar Minyak (BBM) di media sosial.

## Fitur Utama Sistem

* **Anonimisasi Privasi (*PII Masking*):** Menyamarkan URL, `@username`, nomor kontak/NIK, nama orang, dan lokasi secara otomatis sebelum teks diproses.
* **Prapemrosesan Bahasa Indonesia:** Normalisasi kata tidak baku (*slang*), *stemming* morfologi menggunakan **Sastrawi**, koreksi salah ketik (*fuzzy matching*), serta penanganan konteks negasi (*negation window*).
* **Ekstraksi 5 Fitur Domain:** Menghitung frekuensi kemunculan kata kunci pada lima dimensi utama (`BBM`, `Penanda_kecemasan`, `Ekonomi`, `Pujian`, dan `Keluhan`).
* **Klasifikasi Hibrida & Jejak Aturan:** Mengklasifikasikan komentar ke dalam 4 kelas (`tidak relevan`, `ketidakpuasan rendah`, `ketidakpuasan sedang`, `ketidakpuasan tinggi`), mendeteksi sarkasme eksplisit, mengecek konsistensi antara prediksi ANN dan aturan *IF-THEN*, serta menampilkan jejak penelusuran aturan secara transparan.

## 📂 Struktur Repositori

```text
├── dataset/
│   ├── Data Mentah (Uji)/               # Berisi data mentah hasil scraping untuk menguji dan mengevaluasi performa model
│   └── Latih/                           # Berisi dataset latih yang sudah melalui proses pelabelan (3.000 data)
├── Latih_Model.ipynb                    # Notebook Google Colab untuk prapemrosesan, pelatihan, evaluasi, dan ekspor model (.pkl)
├── app.py                               # Aplikasi web interaktif berbasis Streamlit untuk analisis komentar manual
├── model_analisis_sentimen_BBM.pkl      # Model Pipeline terlatih (MinMaxScaler + MLPClassifier) yang siap digunakan oleh app.py
├── requirements.txt                     # Daftar pustaka Python yang diperlukan untuk menjalankan aplikasi lokal
└── LICENSE                              # Lisensi repositori
```

## 🚀 Cara Menggunakan

### Opsi 1: Menjalankan Aplikasi Web (`app.py`) Secara Langsung

Karena model terlatih (`model_analisis_sentimen_BBM.pkl`) sudah tersedia di dalam repositori ini, Anda dapat langsung menjalankan aplikasi secara lokal tanpa perlu melatih ulang model:

1. **Kloning repositori ini ke komputer lokal:**
   ```bash
   git clone <url-repositori-anda>
   cd <nama-folder-repositori>
   ```

2. **Instal seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```

4. **Uji Komentar:**
   Buka tautan lokal yang muncul di terminal (biasanya `http://localhost:8501`), masukkan komentar terkait BBM pada kolom teks, lalu klik tombol **Analisis Teks** untuk melihat hasil prediksi ANN, skor stres *Knowledge Base*, deteksi sarkasme, teks anonim, serta jejak aturan *IF-THEN*.

### Opsi 2: Melatih Ulang Model Menggunakan `Latih_Model.ipynb` *(Opsional)*

Gunakan langkah ini apabila Anda ingin memperbarui bobot model menggunakan data latih baru:

1. Buka file **`Latih_Model.ipynb`** menggunakan **Google Colab**.
2. Jalankan sel pertama untuk menginstal pustaka yang dibutuhkan (`Sastrawi`, `scikit-learn`, dll.).
3. Pada tahap unggah dataset latih, pilih file CSV dari folder **`dataset/Latih/`**.
4. Jalankan seluruh sel pelatihan model hingga tahap **Evaluasi dan Simpan Model** untuk mengunduh berkas **`model_analisis_sentimen_BBM.pkl`** terbaru, lalu timpa file `.pkl` yang ada di folder lokal Anda.
5. *(Opsional)* Lanjutkan ke sel terakhir jika ingin menguji model secara massal menggunakan file CSV dari folder **`dataset/Data Mentah (Uji)/`**.