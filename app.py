import importlib.util
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ==============================================================================
# 1. KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Analisis Ketidakpuasan Publik BBM",
    page_icon="⛽",
    layout="wide",
)

# ==============================================================================
# 2. MUAT MODEL LANGSUNG DARI FOLDER LOKAL (TANPA UPLOAD)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent


def cari_folder_model(root: Path) -> Path | None:
    prioritas = root / "model_export_bbm_v3_2"
    if (prioritas / "predictor.py").exists() and (prioritas / "metadata_model.json").exists():
        return prioritas
    if (root / "predictor.py").exists() and (root / "metadata_model.json").exists():
        return root
    for p in root.rglob("predictor.py"):
        if (p.parent / "metadata_model.json").exists():
            return p.parent
    return None


MODEL_DIR = cari_folder_model(BASE_DIR)
if MODEL_DIR is None:
    st.error("Folder model tidak ditemukan. Pastikan folder hasil ekspor model sejajar dengan aplikasi ini.")
    st.stop()


@st.cache_resource(show_spinner="Memuat model AI & sistem aturan...")
def muat_predictor(model_path: str):
    pred_file = Path(model_path) / "predictor.py"
    spec = importlib.util.spec_from_file_location("predictor_bbm_v3_2", str(pred_file))
    modul = importlib.util.module_from_spec(spec)
    sys.modules["predictor_bbm_v3_2"] = modul
    spec.loader.exec_module(modul)
    return modul.BBMHybridPredictor(model_path)


try:
    predictor = muat_predictor(str(MODEL_DIR))
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

meta = predictor.meta

# ==============================================================================
# 3. KONSTANTA PRIVASI, 5 FITUR UTAMA, & SKENARIO UJI
# ==============================================================================
WARNA_LABEL = {
    "tidak relevan": "gray",
    "ketidakpuasan rendah": "green",
    "ketidakpuasan sedang": "orange",
    "ketidakpuasan tinggi": "red",
}

ALIAS_LABEL = {
    "0": "tidak relevan",
    "tidak relevan": "tidak relevan",
    "non bbm": "tidak relevan",
    "irrelevant": "tidak relevan",
    "1": "ketidakpuasan rendah",
    "rendah": "ketidakpuasan rendah",
    "ketidakpuasan rendah": "ketidakpuasan rendah",
    "2": "ketidakpuasan sedang",
    "sedang": "ketidakpuasan sedang",
    "ketidakpuasan sedang": "ketidakpuasan sedang",
    "3": "ketidakpuasan tinggi",
    "tinggi": "ketidakpuasan tinggi",
    "ketidakpuasan tinggi": "ketidakpuasan tinggi",
}

FITUR_UTAMA = [
    ("BBM", "Topik BBM"),
    ("Penanda_kecemasan", "Penanda Kecemasan"),
    ("Ekonomi", "Topik Ekonomi"),
    ("Pujian", "Pujian"),
    ("Keluhan", "Keluhan"),
]

ATURAN_PII = [
    ("Tautan (URL)", re.compile(r"http\S+|www\S+|https\S+")),
    ("Email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("Akun (@username)", re.compile(r"@\w+")),
    ("Nomor HP", re.compile(r"\b(?:\+62|62|08)\d{8,13}\b")),
    ("Nomor Identitas", re.compile(r"\b\d{12,16}\b")),
    ("Pelat Nomor", re.compile(r"\b[A-Z]{1,2}\s?\d{1,4}\s?[A-Z]{1,3}\b")),
]
RE_LOKASI = re.compile(r"\b(?:di|dari|ke)\s+([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)")
RE_NAMA = re.compile(r"\b(?:Pak|Bu|Bapak|Ibu|Mas|Mbak|Bang|Kak)\s+([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)")

# Format: (kode, nama_skenario, teks_contoh, target_uji)
SKENARIO_UJI = [
    ("S1", "Tidak terkait BBM", "Cuaca hari ini mendung dan hujan deras sejak pagi", "tidak relevan"),
    ("S2", "Ketidakpuasan rendah", "Pertalite naik 2 ribu", "ketidakpuasan rendah"),
    ("S3", "Ketidakpuasan sedang", "Harga pertalite naik, gaji tetap", "ketidakpuasan sedang"),
    ("S4", "Ketidakpuasan tinggi", "Pertamax naik lagi, capek, pusing mikirin harga", "ketidakpuasan tinggi"),
    ("S5", "Sarkasme eksplisit", "Gpp BBM naek, dicekik pajak, yg penting klean cepat kaya raya", "ketidakpuasan tinggi"),
    ("S6", "Sarkasme implisit", "wah harga bensinnya MURAH pasti menterinya jago negosiasi", "ketidakpuasan sedang"),
    ("S7", "Pujian murni", "Syukurlah BBM turun, hebat", "ketidakpuasan rendah"),
    ("S8", "Bahasa gaul / singkatan", "bensin naek, gila2an", "ketidakpuasan sedang"),
    ("S9", "Uji sensor privasi", "@budi_santoso Pak Budi di Jakarta (081234567890, B 1234 ABC, budi@mail.com) mengeluh harga BBM naik cek https://t.co/xyz123", "privasi aman"),
]


def render_kartu(judul: str, nilai: str, subteks: str = "", warna: str = "blue"):
    with st.container(border=True):
        st.caption(judul)
        st.markdown(f"#### :{warna}[{nilai}]")
        if subteks:
            st.caption(subteks)


def format_label(teks: str) -> str:
    return str(teks).strip().title()


def normalisasi_target(teks: str) -> str:
    t = re.sub(r"\s+", " ", str(teks).strip().lower())
    return ALIAS_LABEL.get(t, t)


def kunci_urut_skenario(nama: str) -> tuple:
    bagian = re.split(r"(\d+)", str(nama).strip().lower())
    return tuple(int(p) if p.isdigit() else p for p in bagian)


def audit_privasi(teks_asli: str, teks_dibaca_ai: str) -> dict:
    asli = "" if pd.isna(teks_asli) else str(teks_asli)
    bersih = "" if pd.isna(teks_dibaca_ai) else str(teks_dibaca_ai)
    dilindungi = getattr(predictor, "kata_dilindungi_pii", set())

    terdeteksi, lolos, rincian = 0, 0, {}
    for nama, pat in ATURAN_PII:
        n_awal = len(pat.findall(asli))
        n_sisa = len(pat.findall(bersih))
        if n_awal:
            terdeteksi += n_awal
            lolos += n_sisa
            rincian[nama] = rincian.get(nama, 0) + max(0, n_awal - n_sisa)

    for nama, pat in (("Lokasi", RE_LOKASI), ("Nama Orang", RE_NAMA)):
        awal = [m for m in pat.findall(asli) if not (set(m.lower().split()) & dilindungi)]
        sisa = [m for m in pat.findall(bersih) if not (set(m.lower().split()) & dilindungi)]
        if awal:
            terdeteksi += len(awal)
            lolos += len(sisa)
            rincian[nama] = rincian.get(nama, 0) + max(0, len(awal) - len(sisa))

    disensor = max(0, terdeteksi - lolos)
    return {
        "terdeteksi": terdeteksi,
        "disensor": disensor,
        "lolos": lolos,
        "aman": lolos == 0,
        "status": "Aman (100%)" if lolos == 0 else f"Periksa ({lolos} lolos)",
        "rincian": rincian,
    }


def deteksi_sarkasme(fitur: dict) -> str:
    if int(fitur.get("BBM", 0)) < 1:
        return "Tidak"
    if int(fitur.get("ironi_eksplisit", 0)) >= 1:
        return "Ya"
    if int(fitur.get("Pujian", 0)) >= 1 and int(fitur.get("Keluhan", 0)) >= 1 and int(fitur.get("kontras_berimbang", 0)) == 0:
        return "Ya"
    return "Tidak"


def ambil_jejak_aturan_kb(res: dict) -> list[str]:
    """Mengambil jejak aturan langsung dari predictor jika tersedia, atau menyusunnya dari fitur & hasil KB."""
    for kunci in (
        "jejak_aturan",
        "jejak_aturan_kb",
        "jejak_kb",
        "aturan_terpicu",
        "trace_kb",
        "rule_trace",
        "rules_triggered",
        "penjelasan_kb",
    ):
        nilai = res.get(kunci)
        if not nilai:
            continue
        if isinstance(nilai, (list, tuple)):
            hasil = [str(x).strip() for x in nilai if str(x).strip()]
            if hasil:
                return hasil
        elif isinstance(nilai, dict):
            hasil = [f"{k}: {v}" for k, v in nilai.items()]
            if hasil:
                return hasil
        elif isinstance(nilai, str) and nilai.strip():
            pecah = [p.strip() for p in re.split(r"\n|\s*\|\s*|\s*;\s*", nilai) if p.strip()]
            if pecah:
                return pecah

    # Fallback otomatis dari fitur domain, skor KB, dan label KB
    fitur = res.get("fitur_domain", {}) or {}
    jejak = []

    bbm = int(fitur.get("BBM", 0))
    cemas = int(fitur.get("Penanda_kecemasan", 0))
    ekonomi = int(fitur.get("Ekonomi", 0))
    pujian = int(fitur.get("Pujian", 0))
    keluhan = int(fitur.get("Keluhan", 0))
    ironi = int(fitur.get("ironi_eksplisit", 0))
    kontras = int(fitur.get("kontras_berimbang", 0))

    if bbm < 1:
        jejak.append("Filter Relevansi: Kata kunci topik BBM tidak ditemukan (BBM = 0) → Tidak Relevan.")
        return jejak

    jejak.append(f"Filter Relevansi: Topik BBM terdeteksi ({bbm} kata) → lanjut evaluasi ketidakpuasan.")

    if cemas > 0:
        jejak.append(f"Aturan Kecemasan: Terdeteksi {cemas} kata penanda kecemasan.")
    if ekonomi > 0:
        jejak.append(f"Aturan Ekonomi: Terdeteksi {ekonomi} kata dampak ekonomi.")
    if keluhan > 0:
        jejak.append(f"Aturan Keluhan: Terdeteksi {keluhan} kata keluhan.")
    if pujian > 0:
        jejak.append(f"Aturan Pujian: Terdeteksi {pujian} kata pujian.")

    if ironi >= 1:
        jejak.append(f"Aturan Sarkasme Eksplisit: Pola ironi eksplisit aktif ({ironi}) → menaikkan indikasi ketidakpuasan.")
    elif pujian >= 1 and keluhan >= 1 and kontras == 0:
        jejak.append("Aturan Sarkasme Implisit: Pujian muncul bersama keluhan tanpa kontras berimbang → dihitung sebagai sarkasme.")
    elif kontras >= 1:
        jejak.append(f"Aturan Kontras Berimbang: Terdeteksi penanda kontras ({kontras}) → tidak dianggap sarkasme.")

    kunci_sudah = {"BBM", "Penanda_kecemasan", "Ekonomi", "Pujian", "Keluhan", "ironi_eksplisit", "kontras_berimbang"}
    fitur_lain = [f"{k}={v}" for k, v in fitur.items() if k not in kunci_sudah and v]
    if fitur_lain:
        jejak.append("Fitur Tambahan Aktif: " + ", ".join(fitur_lain) + ".")

    jejak.append(f"Keputusan Akhir KB: Total skor {res.get('skor_kb', 0)} → {format_label(res.get('prediksi_kb', '-'))}.")
    return jejak


def alasan_triage(res: dict, amb_conf: float, amb_margin: float) -> str:
    alasan = []
    if res["confidence"] < amb_conf:
        alasan.append("keyakinan AI di bawah batas")
    if res["margin"] < amb_margin:
        alasan.append("selisih peluang tipis")
    if (res["label_prediksi"] != res["prediksi_kb"]) and (res["confidence"] < 0.85):
        alasan.append("hasil AI berbeda dengan aturan")
    return ", ".join(alasan).capitalize() if alasan else "Keyakinan tinggi & konsisten"


def evaluasi_target(target_mentah: str, res: dict, pii: dict, sarkasme: str) -> tuple[bool, bool, str]:
    """Membandingkan hasil AI & KB terhadap target uji (label, sarkasme, atau sensor privasi)."""
    target = normalisasi_target(target_mentah)

    if target in ("privasi aman", "privasi", "aman", "sensor", "sensor privasi", "pii aman"):
        lulus = bool(pii["aman"])
        return lulus, lulus, "Privasi Aman (100%)"

    if target in ("sarkasme", "sarkas", "ya"):
        lulus_sarkas = sarkasme == "Ya"
        lulus_ai = lulus_sarkas or (normalisasi_target(res["label_prediksi"]) in ("ketidakpuasan sedang", "ketidakpuasan tinggi"))
        return lulus_ai, lulus_sarkas, "Sarkasme"

    pred_ai = normalisasi_target(res["label_prediksi"])
    pred_kb = normalisasi_target(res["prediksi_kb"])
    return (pred_ai == target), (pred_kb == target), format_label(target)


def buat_ringkasan_skenario(df_detail: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Menyusun rekap keberhasilan per skenario dan ringkasan teks sesuai format laporan."""
    daftar_skenario = sorted(df_detail["Skenario"].dropna().astype(str).unique(), key=kunci_urut_skenario)
    rekap_rows = []
    baris_teks = []

    for sk in daftar_skenario:
        sub = df_detail[df_detail["Skenario"].astype(str) == sk]
        total_sk = len(sub)
        berhasil_ai = int(sub["AI Berhasil"].sum())
        berhasil_kb = int(sub["KB Berhasil"].sum())
        persen_ai = (berhasil_ai / total_sk * 100) if total_sk else 0.0
        persen_kb = (berhasil_kb / total_sk * 100) if total_sk else 0.0
        label_sk = f"Skenario {sk}" if sk.isdigit() else sk

        rekap_rows.append({
            "Skenario": label_sk,
            "AI Berhasil": berhasil_ai,
            "Total Data": total_sk,
            "Ringkasan AI": f"{berhasil_ai}/{total_sk}",
            "Akurasi AI (%)": round(persen_ai, 1),
            "KB Berhasil": berhasil_kb,
            "Ringkasan KB": f"{berhasil_kb}/{total_sk}",
            "Akurasi KB (%)": round(persen_kb, 1),
        })
        baris_teks.append(f"{label_sk} berhasil {berhasil_ai}/{total_sk} ({persen_ai:.1f}%)")

    df_rekap = pd.DataFrame(rekap_rows)
    jml_skenario = len(df_rekap)
    total_data = int(df_rekap["Total Data"].sum()) if jml_skenario else 0
    total_berhasil = int(df_rekap["AI Berhasil"].sum()) if jml_skenario else 0
    persen_total = (total_berhasil / total_data * 100) if total_data else 0.0

    ukuran_unik = sorted(df_rekap["Total Data"].unique().tolist()) if jml_skenario else []
    if len(ukuran_unik) == 1:
        info_per_kategori = f"{ukuran_unik[0]} data"
    elif ukuran_unik:
        info_per_kategori = f"{ukuran_unik[0]}–{ukuran_unik[-1]} data"
    else:
        info_per_kategori = "0 data"

    baris_teks.append("")
    baris_teks.append(
        f"Dari total {jml_skenario} skenario dengan masing-masing perkategori {info_per_kategori}, "
        f"Model berhasil menebak total {total_berhasil} dari {total_data} data uji ({persen_total:.2f}%)."
    )
    return df_rekap, "\n".join(baris_teks)


def proses_komentar(teks: str, amb_conf: float, amb_margin: float) -> tuple[dict, dict, dict, list[str]]:
    res = predictor.predict(teks, ambang_conf=amb_conf, ambang_margin=amb_margin)
    pii = audit_privasi(teks, res["teks_untuk_bert"])
    fitur = res["fitur_domain"]
    sarkasme = deteksi_sarkasme(fitur)
    jejak_kb = ambil_jejak_aturan_kb(res)
    sepakat = res["label_prediksi"] == res["prediksi_kb"]
    perlu_cek = res["status_triage"] == "REVIEW_HITL"

    baris = {
        "Komentar (Disensor)": res["teks_anonim"],
        "Hasil AI": format_label(res["label_prediksi"]),
        "Keyakinan (%)": round(res["confidence"] * 100, 1),
        "Selisih Peluang (%)": round(res["margin"] * 100, 1),
        "Hasil Aturan (KB)": format_label(res["prediksi_kb"]),
        "Skor Aturan": res["skor_kb"],
        "Sarkasme": sarkasme,
        "Jejak Aturan KB": " | ".join(jejak_kb),
        **{label_ui: int(fitur.get(key, 0)) for key, label_ui in FITUR_UTAMA},
        "Data Pribadi Terdeteksi": pii["terdeteksi"],
        "Berhasil Disensor": pii["disensor"],
        "Data Pribadi Lolos": pii["lolos"],
        "Status Privasi": pii["status"],
        "AI & Aturan Sepakat": "Ya" if sepakat else "Tidak",
        "Status Triage": "Perlu Cek Manual" if perlu_cek else "Otomatis Valid",
        "Catatan Triage": alasan_triage(res, amb_conf, amb_margin),
    }
    return res, pii, baris, jejak_kb


def tampilkan_hasil_skenario(df_detail: pd.DataFrame, df_rekap: pd.DataFrame, teks_laporan: str, prefix_key: str):
    """Menampilkan ringkasan metrik, laporan teks, rekap per skenario, detail hasil, dan tombol unduh."""
    total_data = len(df_detail)
    total_ai_ok = int(df_detail["AI Berhasil"].sum())
    total_kb_ok = int(df_detail["KB Berhasil"].sum())
    akurasi_ai = (total_ai_ok / total_data * 100) if total_data else 0.0
    akurasi_kb = (total_kb_ok / total_data * 100) if total_data else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kartu("Total Data Uji", f"{total_data:,}", f"Jumlah skenario: **{len(df_rekap)}**")
    with k2:
        render_kartu(
            "Akurasi AI",
            f"{akurasi_ai:.1f}%",
            f"Berhasil: **{total_ai_ok:,} / {total_data:,}**",
            "green" if akurasi_ai >= 80 else "orange",
        )
    with k3:
        render_kartu(
            "Akurasi Aturan (KB)",
            f"{akurasi_kb:.1f}%",
            f"Berhasil: **{total_kb_ok:,} / {total_data:,}**",
            "green" if akurasi_kb >= 80 else "orange",
        )
    with k4:
        selisih_salah = total_data - total_ai_ok
        render_kartu(
            "Prediksi AI Salah",
            f"{selisih_salah:,}",
            "Perlu evaluasi lebih lanjut" if selisih_salah > 0 else "Semua target terpenuhi",
            "red" if selisih_salah > 0 else "green",
        )

    st.markdown("#### Ringkasan Laporan Pengujian")
    st.code(teks_laporan, language=None)

    st.markdown("#### Rekap Keberhasilan per Skenario")
    st.dataframe(
        df_rekap[["Skenario", "Ringkasan AI", "Akurasi AI (%)", "Ringkasan KB", "Akurasi KB (%)"]],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Detail Hasil Uji")
    hanya_salah = st.checkbox("Tampilkan hanya prediksi AI yang salah", key=f"filter_salah_{prefix_key}")
    df_tampil = df_detail[~df_detail["AI Berhasil"]] if hanya_salah else df_detail

    kolom_tampil = [
        "Skenario",
        "Komentar (Setelah Disensor)",
        "Target Uji",
        "Hasil AI",
        "Keyakinan (%)",
        "Status AI",
        "Hasil Aturan (KB)",
        "Skor Aturan",
        "Status KB",
        "Sarkasme",
        "Sensor Privasi",
        "Jejak Aturan KB",
    ]
    st.dataframe(df_tampil[kolom_tampil], use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇️ Unduh Rekap per Skenario (.csv)",
        df_rekap.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
        f"rekap_{prefix_key}.csv",
        "text/csv",
        use_container_width=True,
        key=f"dl_rekap_{prefix_key}",
    )
    d2.download_button(
        "⬇️ Unduh Detail Hasil Uji (.csv)",
        df_detail.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
        f"detail_{prefix_key}.csv",
        "text/csv",
        use_container_width=True,
        key=f"dl_detail_{prefix_key}",
    )


# ==============================================================================
# 4. SIDEBAR: INFO PENTING & SMART TRIAGE
# ==============================================================================
with st.sidebar:
    st.subheader("📊 Informasi Model Aktif")
    st.markdown(
        f"- **Versi:** `v{meta.get('versi', '3.2')}`\n"
        f"- **Akurasi AI:** `{meta.get('akurasi_hybrid', 0.0) * 100:.2f}%`\n"
        f"- **Akurasi Aturan (KB):** `{meta.get('akurasi_kb', 0.0) * 100:.2f}%`\n"
        f"- **Perangkat:** `{str(predictor.device).upper()}`"
    )

    st.divider()
    st.subheader("🎯 Smart Triage (Cek Manual)")
    st.info(
        "**Apa itu Smart Triage?**  \n"
        "Penyaring otomatis yang menandai komentar meragukan agar dicek ulang oleh manusia. "
        "Komentar ditandai **Perlu Cek Manual** jika keyakinan AI di bawah batas, selisih peluang antar kategori tipis, "
        "atau hasil AI berbeda dengan Sistem Aturan."
    )
    ambang_conf = st.slider(
        "Batas Minimal Keyakinan AI (%)",
        min_value=40,
        max_value=95,
        value=70,
        step=5,
        help="Jika keyakinan AI di bawah persentase ini, komentar masuk daftar cek manual.",
    ) / 100.0
    ambang_margin = st.slider(
        "Batas Minimal Selisih Peluang (%)",
        min_value=5,
        max_value=50,
        value=20,
        step=5,
        help="Jika jarak peluang pilihan ke-1 dan ke-2 di bawah nilai ini, komentar dianggap masih ragu.",
    ) / 100.0

# ==============================================================================
# 5. HEADER & 2 TAB UTAMA: UJI KOMENTAR & UJI SKENARIO
# ==============================================================================
st.title("⛽ Analisis Ketidakpuasan Publik terhadap Kenaikan BBM")
st.caption(
    "Menggabungkan model AI, Sistem Aturan (Knowledge Base), 5 fitur utama, "
    "sensor data pribadi otomatis, dan Smart Triage."
)

tab_komentar, tab_skenario = st.tabs([
    "✍️ Uji Komentar",
    "🧪 Uji Skenario",
])

# ==============================================================================
# TAB 1: UJI KOMENTAR
# ==============================================================================
with tab_komentar:
    presets = {"Tulis komentar sendiri": "Antre panjang banget di Pertamina gara-gara Pertalite langka, gaji gak naik tapi bensin mencekik!"}
    presets.update({f"{k} — {n}": t for k, n, t, _ in SKENARIO_UJI})

    pilihan = st.selectbox("Pilih contoh cepat atau tulis sendiri:", list(presets))
    teks_input = st.text_area("Komentar yang ingin dianalisis:", value=presets[pilihan], height=95)

    if st.button("🔍 Analisis Sekarang", type="primary"):
        if not teks_input.strip():
            st.warning("Silakan tulis komentar terlebih dahulu.")
        else:
            res, pii, baris, jejak_kb = proses_komentar(teks_input, ambang_conf, ambang_margin)
            perlu_cek = res["status_triage"] == "REVIEW_HITL"

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_kartu(
                    "Prediksi AI",
                    baris["Hasil AI"],
                    f"Keyakinan: **{baris['Keyakinan (%)']}%** · Selisih: {baris['Selisih Peluang (%)']}%",
                    WARNA_LABEL.get(res["label_prediksi"], "blue"),
                )
            with c2:
                render_kartu(
                    "Hasil Aturan (Knowledge Base)",
                    baris["Hasil Aturan (KB)"],
                    f"Skor Aturan: **{res['skor_kb']}** · Sarkasme: **{baris['Sarkasme']}**",
                    WARNA_LABEL.get(res["prediksi_kb"], "blue"),
                )
            with c3:
                render_kartu(
                    "Sensor Data Pribadi",
                    f"{pii['disensor']} / {pii['terdeteksi']} Disensor",
                    f"Status: **{pii['status']}**",
                    "green" if pii["aman"] else "red",
                )
            with c4:
                render_kartu(
                    "Status Smart Triage",
                    baris["Status Triage"],
                    baris["Catatan Triage"],
                    "orange" if perlu_cek else "green",
                )

            kiri, kanan = st.columns([1.05, 1.0])

            with kiri:
                st.markdown("#### 5 Fitur Utama Terdeteksi")
                df_5 = pd.DataFrame([
                    {"Fitur Utama": label_ui, "Jumlah Kata": int(res["fitur_domain"].get(key, 0))}
                    for key, label_ui in FITUR_UTAMA
                ])
                st.dataframe(df_5, use_container_width=True, hide_index=True)

                st.markdown("#### Jejak Aturan (Knowledge Base)")
                with st.container(border=True):
                    for idx, langkah in enumerate(jejak_kb, start=1):
                        st.markdown(f"{idx}. {langkah}")

                st.markdown("#### Hasil Sensor Privasi")
                st.info(res["teks_anonim"])
                with st.expander("Lihat detail teks yang dibaca AI & rincian data pribadi"):
                    st.markdown("**Teks bersih masuk ke model AI:**")
                    st.code(res["teks_untuk_bert"], language=None)
                    if pii["rincian"]:
                        st.write("**Data pribadi yang disensor:**", pii["rincian"])
                    else:
                        st.caption("Tidak ditemukan data pribadi pada komentar ini.")

            with kanan:
                st.markdown("#### Peluang Setiap Kategori (%)")
                df_prob = pd.DataFrame([
                    {"Kategori": format_label(k), "Peluang (%)": round(v * 100, 1)}
                    for k, v in res["probabilitas_kelas"].items()
                ]).set_index("Kategori")
                st.bar_chart(df_prob, height=230)

                if res["label_prediksi"] == res["prediksi_kb"]:
                    st.success("Sepakat: Prediksi AI selaras dengan Sistem Aturan.")
                else:
                    st.warning("Berbeda: AI menangkap konteks kalimat yang berbeda dari Sistem Aturan kata kunci.")

# ==============================================================================
# TAB 2: UJI SKENARIO (DATASET UJI MASSAL & CONTOH BAWAAN)
# ==============================================================================
with tab_skenario:
    st.caption(
        "Uji performa model per skenario dengan laporan jumlah tebakan benar perkategori "
        "(contoh: Skenario 1 berhasil 25/35, Skenario 2 berhasil 32/35, dst.)."
    )

    mode_uji = st.radio(
        "Pilih sumber data uji:",
        ["📂 Unggah Dataset Uji Skenario (.csv)", "⚡ Uji Cepat Contoh Bawaan"],
        horizontal=True,
    )

    if mode_uji == "📂 Unggah Dataset Uji Skenario (.csv)":
        df_template = pd.DataFrame([
            {
                "skenario": f"Skenario {i + 1}",
                "komentar": teks,
                "target": target,
            }
            for i, (_, _, teks, target) in enumerate(SKENARIO_UJI)
        ])

        c_up, c_tpl = st.columns([2.2, 1], vertical_alignment="bottom")
        with c_up:
            file_uji = st.file_uploader(
                "Unggah file CSV data uji (berisi kolom skenario, komentar, dan target/label kunci jawaban):",
                type=["csv"],
                key="csv_uji_skenario",
            )
        with c_tpl:
            st.download_button(
                "📄 Unduh Contoh Template CSV",
                df_template.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                "template_uji_skenario.csv",
                "text/csv",
                use_container_width=True,
            )

        if file_uji is not None:
            try:
                df_uji_in = pd.read_csv(file_uji)
            except Exception as e:
                st.error(f"File uji tidak dapat dibaca: {e}")
                df_uji_in = None

            if df_uji_in is not None and not df_uji_in.empty:
                kolom_list = list(df_uji_in.columns)
                def_sk = next((c for c in kolom_list if c.lower() in ("skenario", "scenario", "kategori_skenario", "kode_skenario", "kode")), kolom_list[0])
                def_teks = next((c for c in kolom_list if c.lower() in ("komentar", "text_tweet", "text", "teks", "kalimat")), kolom_list[min(1, len(kolom_list) - 1)])
                def_target = next((c for c in kolom_list if c.lower() in ("target", "label", "label_asli", "label_sebenarnya", "expected", "expected_label", "kunci_jawaban", "ground_truth")), kolom_list[-1])

                u1, u2, u3 = st.columns(3)
                with u1:
                    kol_skenario = st.selectbox("Kolom Skenario:", kolom_list, index=kolom_list.index(def_sk))
                with u2:
                    kol_komentar = st.selectbox("Kolom Komentar:", kolom_list, index=kolom_list.index(def_teks))
                with u3:
                    kol_target = st.selectbox("Kolom Target / Label Kunci:", kolom_list, index=kolom_list.index(def_target))

                st.caption(
                    "Nilai target yang didukung: `tidak relevan` (0), `ketidakpuasan rendah` (1), "
                    "`ketidakpuasan sedang` (2), `ketidakpuasan tinggi` (3), `sarkasme`, atau `privasi aman` (khusus uji S9)."
                )

                if st.button("▶️ Jalankan Uji Skenario", type="primary", use_container_width=True):
                    progres = st.progress(0, text="Menjalankan pengujian model...")
                    rows_uji = []
                    total_uji = len(df_uji_in)

                    for _, row in df_uji_in.iterrows():
                        sk_val = str(row[kol_skenario]).strip()
                        sk_label = f"Skenario {sk_val}" if sk_val.isdigit() else sk_val
                        teks_val = "" if pd.isna(row[kol_komentar]) else str(row[kol_komentar])
                        target_val = "" if pd.isna(row[kol_target]) else str(row[kol_target])

                        res, pii, baris, jejak_kb = proses_komentar(teks_val, ambang_conf, ambang_margin)
                        ai_ok, kb_ok, target_label = evaluasi_target(target_val, res, pii, baris["Sarkasme"])

                        rows_uji.append({
                            "Skenario": sk_label,
                            "Komentar (Setelah Disensor)": res["teks_anonim"],
                            "Target Uji": target_label,
                            "Hasil AI": baris["Hasil AI"],
                            "Keyakinan (%)": baris["Keyakinan (%)"],
                            "AI Berhasil": ai_ok,
                            "Status AI": "✅ Benar" if ai_ok else "❌ Salah",
                            "Hasil Aturan (KB)": baris["Hasil Aturan (KB)"],
                            "Skor Aturan": res["skor_kb"],
                            "KB Berhasil": kb_ok,
                            "Status KB": "✅ Benar" if kb_ok else "❌ Salah",
                            "Jejak Aturan KB": " | ".join(jejak_kb),
                            "Sarkasme": baris["Sarkasme"],
                            "Sensor Privasi": f"{pii['disensor']}/{pii['terdeteksi']} ({pii['status']})",
                        })

                        idx_n = len(rows_uji)
                        if idx_n % max(1, total_uji // 50) == 0 or idx_n == total_uji:
                            progres.progress(idx_n / total_uji, text=f"Menguji {idx_n:,} dari {total_uji:,} data...")

                    progres.empty()
                    df_detail_uji = pd.DataFrame(rows_uji)
                    df_rekap_uji, teks_laporan = buat_ringkasan_skenario(df_detail_uji)
                    st.session_state["uji_csv_detail"] = df_detail_uji
                    st.session_state["uji_csv_rekap"] = df_rekap_uji
                    st.session_state["uji_csv_laporan"] = teks_laporan

        if "uji_csv_detail" in st.session_state:
            st.divider()
            tampilkan_hasil_skenario(
                st.session_state["uji_csv_detail"],
                st.session_state["uji_csv_rekap"],
                st.session_state["uji_csv_laporan"],
                prefix_key="uji_csv",
            )

    else:
        if st.button("⚡ Jalankan Uji Cepat Contoh Bawaan", type="primary"):
            rows_cepat = []
            for kode, nama, teks_contoh, target_contoh in SKENARIO_UJI:
                res, pii, baris, jejak_kb = proses_komentar(teks_contoh, ambang_conf, ambang_margin)
                ai_ok, kb_ok, target_label = evaluasi_target(target_contoh, res, pii, baris["Sarkasme"])

                rows_cepat.append({
                    "Skenario": f"{kode} — {nama}",
                    "Komentar (Setelah Disensor)": res["teks_anonim"],
                    "Target Uji": target_label,
                    "Hasil AI": baris["Hasil AI"],
                    "Keyakinan (%)": baris["Keyakinan (%)"],
                    "AI Berhasil": ai_ok,
                    "Status AI": "✅ Benar" if ai_ok else "❌ Salah",
                    "Hasil Aturan (KB)": baris["Hasil Aturan (KB)"],
                    "Skor Aturan": res["skor_kb"],
                    "KB Berhasil": kb_ok,
                    "Status KB": "✅ Benar" if kb_ok else "❌ Salah",
                    "Jejak Aturan KB": " | ".join(jejak_kb),
                    "Sarkasme": baris["Sarkasme"],
                    "Sensor Privasi": f"{pii['disensor']}/{pii['terdeteksi']} ({pii['status']})",
                })

            df_detail_cepat = pd.DataFrame(rows_cepat)
            df_rekap_cepat, teks_laporan_cepat = buat_ringkasan_skenario(df_detail_cepat)
            st.session_state["uji_cepat_detail"] = df_detail_cepat
            st.session_state["uji_cepat_rekap"] = df_rekap_cepat
            st.session_state["uji_cepat_laporan"] = teks_laporan_cepat

        if "uji_cepat_detail" in st.session_state:
            st.divider()
            tampilkan_hasil_skenario(
                st.session_state["uji_cepat_detail"],
                st.session_state["uji_cepat_rekap"],
                st.session_state["uji_cepat_laporan"],
                prefix_key="uji_cepat",
            )