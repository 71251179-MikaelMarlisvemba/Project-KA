# Analisis Ketidakpuasan Publik terhadap Kenaikan BBM

Aplikasi berbasis **Streamlit** yang membaca komentar media sosial tentang kenaikan harga BBM, lalu menentukan tingkat ketidakpuasannya: **tidak relevan, rendah, sedang, atau tinggi**. Sistem ini bersifat **neuro-symbolic**: model bahasa **IndoBERTweet** digabung dengan **basis pengetahuan berbasis aturan (IF-THEN)**, sehingga setiap keputusan bisa dilacak alurnya.

> [!WARNING]
> **Berkas model berukuran besar dan tidak ada di repositori ini.**
> Paket model (`paket_model_bbm_v3_2.zip`) diperkirakan **sekitar 400-450 MB** setelah diunduh dan lebih dari itu setelah diekstrak. Batas GitHub adalah 100 MB per berkas, jadi model tidak disimpan di sini. Siapkan **ruang disk minimal 2 GB** (model, PyTorch, dan cache), **RAM minimal 4 GB**, dan koneksi internet yang stabil. Aplikasi dapat berjalan di CPU, tetapi pemuatan awal dan prediksi akan lebih lambat dibanding GPU.

---

## Daftar isi

1. [Fitur utama](#fitur-utama)
2. [Struktur repositori](#struktur-repositori)
3. [Cara kerja sistem](#cara-kerja-sistem)
4. [Basis pengetahuan](#basis-pengetahuan)
5. [Metode inferensi](#metode-inferensi)
6. [Cara menggunakan aplikasi](#cara-menggunakan-aplikasi)
7. [Cara melatih model](#cara-melatih-model)
8. [Mengunduh dan memasang model](#mengunduh-dan-memasang-model)
9. [Hasil pengujian](#hasil-pengujian)
10. [Keterbatasan](#keterbatasan)

---

## Fitur utama

- **Uji Komentar**: analisis satu komentar, lengkap dengan fitur yang terdeteksi, prediksi IndoBERT, audit aturan KB, dan status konsistensi.
- **Uji Skenario**: uji massal memakai berkas CSV atau 9 contoh bawaan, dengan laporan jumlah tebakan benar per skenario.
- **Sensor data pribadi otomatis**: mention, URL, nama, lokasi, kontak, plat nomor, dan email disamarkan sebelum diproses.
- **Smart Triage**: komentar ditandai *Perlu Cek Manual* jika keyakinan AI rendah, selisih peluang antar kategori tipis, atau hasil AI berbeda dengan sistem aturan. Ambangnya dapat diatur di panel samping.
- **Keterlacakan aturan**: setiap hasil KB menyertakan urutan aturan yang aktif (`jejak aturan`).

## Struktur repositori

```
.
├── app.py                          # Aplikasi Streamlit
├── Latih_Model.ipynb               # Notebook pelatihan, evaluasi, dan ekspor model
├── requirements.txt                # Dependensi Python
├── README.md
├── LICENSE
└── dataset/
    ├── Latih/
    │   └── dataset_tweet_latih.csv         # Data latih
    └── Data Uji Skenario/
        └── data_uji_9_skenario.csv         # Data uji 9 skenario (405 baris)
```

Berkas model (`paket_model_bbm_v3_2.zip`) **tidak** disimpan di repositori. Lihat [Mengunduh dan memasang model](#mengunduh-dan-memasang-model).

## Cara kerja sistem

```
Komentar
   │
   ▼
Penyamaran data pribadi (PII)  →  normalisasi slang  →  stemming (Sastrawi)
   │
   ├─► Ekstraksi fitur domain (BBM, kecemasan, ekonomi, pujian, keluhan, ironi, kontras, negasi)
   │          │
   │          ▼
   │   Basis pengetahuan (IF-THEN, forward chaining)  →  skor KB + jejak aturan
   │          │
   ▼          ▼
IndoBERTweet (masked mean pooling, 768 dim)  +  cabang fitur domain & skor KB
                         │
                         ▼
              Klasifikasi 4 kelas + kalibrasi suhu
                         │
                         ▼
        Audit KB, skor stres hibrida, dan Smart Triage
```

- **Model bahasa**: `indolem/indobertweet-base-uncased`, di-*fine-tune* dengan cabang fitur domain (fusi) pada panjang maksimum 128 token.
- **Kelas keluaran**: `tidak relevan`, `ketidakpuasan rendah`, `ketidakpuasan sedang`, `ketidakpuasan tinggi`.

## Basis pengetahuan

Basis pengetahuan terdiri dari **fakta** (hasil ekstraksi fitur dari teks) dan **27 aturan IF-THEN** yang diterapkan berurutan.

### Fakta (fitur yang diekstrak)

| Fitur | Arti | Contoh kata/pola |
|---|---|---|
| `BBM` | Jumlah entitas BBM | bbm, bensin, pertalite, pertamax, solar, spbu |
| `Penanda_kecemasan` | Jumlah penanda kecemasan/stres | capek, pusing, takut, panik, resah, miris, puyeng |
| `Ekonomi` | Jumlah kata topik ekonomi | harga, gaji, ongkos, biaya, pajak |
| `Pujian` | Jumlah kata bernada positif | mantap, hebat, syukur, turun |
| `Keluhan` | Jumlah kata bernada keluhan | naik, antre, mahal |
| `ironi_eksplisit` | Frasa/hiperbola ironi | "naik saja terus", "sujud syukur", kata kapital positif |
| `kontras_berimbang` | Konjungsi pembanding | meskipun, walaupun |
| `negasi_pujian` | Pujian yang dinegasikan | "tidak bagus" |

Kamus lengkap ada di notebook (`FITUR_KEYWORDS`, `KAMUS_SLANG`, `FRASA_IRONI`, dan lainnya) dan ikut diekspor sebagai `kamus_domain.json`.

### Aturan

| No. aturan | Kondisi | Hasil |
|---|---|---|
| 1, 24 | `BBM < 1` | komentar = tidak relevan → hasil = **tidak relevan** |
| 2 | `BBM >= 1` | komentar = relevan |
| 3-4 | `Ekonomi >= 1` / `Ekonomi < 1` | topik ekonomi = ada / tidak ada |
| 5-7 | `Penanda_kecemasan >= 2` / `== 1` / `== 0` | penanda awal = kuat / ringan / tidak ada |
| 8A | Ada ironi eksplisit | sarkasme = ya |
| 8B | `Pujian >= 1` dan `Keluhan >= 1` tanpa konjungsi berimbang | sarkasme = ya |
| 9-10 | Selain itu | sarkasme = tidak |
| 11 | sarkasme = tidak | penanda = penanda awal |
| 12 | sarkasme = ya dan penanda awal = tidak ada | penanda = ringan |
| 13-14 | sarkasme = ya dan penanda awal ada | penanda = kuat |
| 15 | penanda kuat + ekonomi ada | skor = **0.75** |
| 16 | penanda kuat + ekonomi tidak ada | skor = **0.40** |
| 17 | penanda ringan + ekonomi ada | skor = **0.45** |
| 18 | penanda ringan + ekonomi tidak ada | skor = **0.20** |
| 18B | tanpa penanda + ekonomi ada + pujian murni | skor = **0.03** |
| 19A | tanpa penanda + ekonomi ada | skor = **0.15** |
| 19B | tanpa penanda + negasi pujian | skor = **0.15** |
| 20 | tanpa penanda + tanpa ekonomi | skor = **0.03** |
| 21, 25 | `skor < 0.06` | **ketidakpuasan rendah** |
| 22, 26 | `0.06 <= skor <= 0.30` | **ketidakpuasan sedang** |
| 23, 27 | `skor > 0.30` | **ketidakpuasan tinggi** |

## Metode inferensi

### 1. Forward chaining (bagian aturan)

Penalaran dimulai dari fakta yang sudah diekstrak, lalu menurunkan fakta baru secara berantai sampai kesimpulan:

```
fakta awal → relevansi → topik ekonomi → penanda awal → sarkasme → penanda akhir → skor → kategori
```

Urutan aturan bersifat tetap di dalam fungsi `evaluasi_knowledge_base` (rangkaian `if/elif`), sehingga setiap aturan aktif paling banyak satu kali dan tidak ada siklus ulang. Aturan yang aktif dicatat di `jejak aturan` untuk keperluan audit.

### 2. Inferensi hibrida (neuro-symbolic)

- IndoBERTweet menghasilkan prediksi utama, dengan **skor KB dan fitur domain** ikut sebagai masukan cabang fusi.
- Hasil KB dipakai sebagai **pembanding dan penjelas**. Jika hasil AI dan KB sama, statusnya *Konsisten Neuro-Symbolic*.
- **Skor stres hibrida** (0.00-0.75) diselaraskan dari kategori akhir.
- **Smart Triage** menandai komentar untuk dicek manual bila: keyakinan AI di bawah ambang (bawaan 70%), selisih peluang antara dua kategori teratas di bawah ambang (bawaan 20%), atau AI berbeda dengan KB.

## Cara menggunakan aplikasi

### Prasyarat

- Python 3.10 atau lebih baru
- Model sudah diunduh dan dipasang (lihat [bagian model](#mengunduh-dan-memasang-model))

### Instalasi dan menjalankan

```bash
git clone <URL-REPOSITORI-ANDA>
cd <NAMA-REPOSITORI>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

> [!NOTE]
> Instalasi PyTorch dan Transformers memakan ruang beberapa ratus MB hingga lebih dari 1 GB tergantung versi (CPU/GPU). Pemuatan model pertama kali bisa memakan waktu beberapa menit.

### Tab Uji Komentar

Tempel satu komentar lalu jalankan analisis. Hasilnya berisi teks yang sudah disamarkan, fitur domain, prediksi IndoBERT beserta keyakinannya, audit KB (skor dan jejak aturan), dan status hibrida.

### Tab Uji Skenario

Ada dua pilihan sumber data:

1. **Uji Cepat Contoh Bawaan**: 9 kalimat, satu per skenario.
2. **Unggah Dataset Uji Skenario (.csv)**: berkas dengan tiga kolom.

| Kolom | Isi |
|---|---|
| `skenario` | Nama skenario, misalnya `1.2.1 - Tidak Relevan BBM & Ekonomi` |
| `komentar` | Teks komentar |
| `target` | Label kunci jawaban |

Nilai `target` yang didukung: `tidak relevan`, `ketidakpuasan rendah`, `ketidakpuasan sedang`, `ketidakpuasan tinggi`, `sarkasme`, atau `privasi aman` (khusus uji privasi). Contoh berkas ada di `dataset/Data Uji Skenario/data_uji_9_skenario.csv`, atau gunakan tombol **Unduh Contoh Template CSV** di aplikasi.

Hasilnya menampilkan akurasi AI dan KB, jumlah prediksi AI yang salah, ringkasan per skenario, dan rekap per skenario.

## Cara melatih model

Pelatihan dilakukan di **Google Colab** dengan GPU agar cepat.

1. Buka `Latih_Model.ipynb` di Google Colab.
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Jalankan sel dari atas ke bawah:
   - **Instalasi pustaka** (`transformers`, `torch`, `Sastrawi`, `scikit-learn`, dan lainnya).
   - **Unggah dataset latih**: gunakan `dataset/Latih/dataset_tweet_latih.csv`. Berkas harus punya kolom `text_tweet` dan `label`.
   - **Text processing**: penyamaran PII, normalisasi slang, dan stemming.
   - **Knowledge base**: aturan IF-THEN dan skor stres hibrida.
   - **Pelatihan dan uji**: fine-tuning IndoBERTweet (8 epoch, `batch size` 16, `max_len` 128), memilih checkpoint terbaik berdasarkan F1 validasi, lalu kalibrasi suhu.
   - **Evaluasi**: laporan klasifikasi, perbandingan AI vs KB, dan pasangan kesalahan terbanyak.
   - **Evaluasi skenario** (opsional): unggah `data_uji_9_skenario.csv` untuk melihat akurasi per skenario seperti di aplikasi.
   - **Ekspor**: membuat folder `model_export_bbm_v3_2` dan berkas `paket_model_bbm_v3_2.zip`.
4. Unduh `paket_model_bbm_v3_2.zip` dari panel *Files* di Colab.

> [!NOTE]
> Sel ekspor punya **guardrail**: ekspor dibatalkan jika akurasi model baru turun lebih dari 1% dari versi di `metadata_model.json`. Hapus folder `model_export_bbm_v3_2` lama jika Anda memang ingin menimpa dengan model yang berbeda secara sengaja.

> [!WARNING]
> Jika label latih diselaraskan ke aturan KB, angka "Akurasi Knowledge Base" di notebook akan 100% dan tidak bermakna. Gunakan uji skenario 405 baris untuk menilai kinerja sebenarnya.

## Mengunduh dan memasang model

> [!WARNING]
> **Ukuran paket model besar (sekitar 400-450 MB, perkiraan).** Unduh memakai koneksi yang stabil dan pastikan ruang disk cukup sebelum mengekstrak.

### Opsi A: Unduh model yang sudah jadi

```
TAUTAN MODEL: <ISI DENGAN TAUTAN GITHUB RELEASES / GOOGLE DRIVE / HUGGING FACE>
```

Karena batas 100 MB per berkas di GitHub, simpan model di salah satu tempat berikut lalu tempel tautannya di atas:

| Tempat | Batas | Catatan |
|---|---|---|
| GitHub Releases | 2 GB per berkas | Paling mudah, tautan unduhan langsung |
| Hugging Face Hub | Besar | Cocok untuk model ML |
| Google Drive | Sesuai kuota akun | Atur akses ke "Siapa saja yang memiliki tautan" |
| Git LFS | Kuota gratis sekitar 1 GB | Kuota bandwidth cepat habis jika sering diunduh |

### Opsi B: Latih sendiri

Ikuti [Cara melatih model](#cara-melatih-model), lalu gunakan zip yang dihasilkan.

### Pemasangan

1. Ekstrak `paket_model_bbm_v3_2.zip`. Isinya kurang lebih:

   ```
   model_export_bbm_v3_2/
   ├── model_indobert_hybrid.pt     # bobot model (berkas terbesar)
   ├── bert_config/                 # konfigurasi BERT (agar bisa dimuat offline)
   ├── tokenizer_indobert/          # tokenizer
   ├── scaler_fitur.pkl             # penskala fitur domain
   ├── kamus_domain.json            # kamus slang, kata kunci, frasa ironi
   ├── metadata_model.json          # versi, akurasi, ambang kalibrasi
   └── predictor.py                 # modul prediksi mandiri
   ```

2. Letakkan folder hasil ekstraksi di lokasi yang dibaca `app.py`. Cek konstanta jalur model di bagian atas `app.py` dan sesuaikan nama folder jika berbeda.
3. Jalankan `streamlit run app.py`. Panel samping akan menampilkan versi, akurasi AI, akurasi KB, dan perangkat yang aktif.

## Hasil pengujian

Uji skenario 405 baris (45 komentar per skenario) pada model versi 3.3:

| Skenario | Akurasi AI |
|---|---|
| 1.2.1 Tidak relevan | 97,8% |
| 1.2.2 BBM tanpa kecemasan & ekonomi | 46,7% |
| 1.2.3 BBM tanpa kecemasan + ekonomi | 62,2% |
| 1.2.4 Kecemasan kuat (>= 2 penanda) | 100% |
| 1.2.5 Sarkasme (pujian + keluhan) | 100% |
| 1.2.6 Sarkasme tanpa keluhan eksplisit | 88,9% |
| 1.2.7 Pujian tulus | 75,6% |
| 1.2.8 Kata tidak baku & singkatan | 57,8% |
| 1.2.9 Filter privasi (PII) | 64,4% |
| **Total** | **77,0% (312/405)** |

Akurasi sistem aturan (KB) pada data yang sama adalah 77,5% (314/405). Pada uji cepat 9 kalimat bawaan, AI benar 8 dari 9.

## Keterbatasan

- Label uji 405 baris mengikuti keluaran aturan KB, sehingga akurasi AI praktis dibatasi oleh kualitas KB itu sendiri.
- KB hanya melihat kata kunci. Ekspresi yang belum ada di kamus (slang baru, istilah daerah, ironi yang halus) bisa terlewat.
- Pengujian per skenario memakai data yang tidak seimbang gayanya, jadi akurasi bukan jaminan untuk data nyata di luar domain BBM.
- Penyamaran data pribadi bersifat berbasis pola. Nama atau lokasi yang tidak lazim bisa lolos, jadi periksa kembali sebelum membagikan data.
- Aplikasi ini dibuat untuk keperluan akademik dan analisis, bukan untuk pengambilan keputusan otomatis tanpa pengawasan manusia.

## Lisensi

Lihat berkas [LICENSE](LICENSE).