import os
import re
from difflib import get_close_matches

import joblib
import numpy as np
import pandas as pd
import streamlit as st

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    STEMMER_ID = StemmerFactory().create_stemmer()
except ImportError:
    STEMMER_ID = None

# ==============================================================================
# KONFIGURASI HALAMAN & PEMUATAN MODEL PIPELINE (.PKL)
# ==============================================================================
st.set_page_config(
    page_title="Analisis Kecemasan BBM",
    page_icon="⛽",
    layout="centered"
)

MODEL_PATH = "model_analisis_sentimen_BBM.pkl"
KOLOM_FITUR = ["BBM", "Penanda_kecemasan", "Ekonomi", "Pujian", "Keluhan"]
_STEM_CACHE = {}


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


# ==============================================================================
# KAMUS DOMAIN, ANONIMISASI PII, NEGATION WINDOW, & EKSTRAKSI 5 FITUR
# ==============================================================================
KAMUS_SLANG = {
    # Negasi, konjungsi, & partikel percakapan
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "ngga": "tidak", "nggak": "tidak",
    "kagak": "tidak", "tdk": "tidak", "tak": "tidak", "g": "tidak", "enggak": "tidak",
    "gpp": "tidak apa", "gapapa": "tidak apa", "bkn": "bukan", "blm": "belum",
    "sdh": "sudah", "udh": "sudah", "dah": "sudah", "lg": "lagi", "msh": "masih",
    "yg": "yang", "dg": "dengan", "dgn": "dengan", "sm": "sama", "utk": "untuk",
    "pd": "pada", "dr": "dari", "dlm": "dalam", "krn": "karena", "karna": "karena",
    "tp": "tapi", "jd": "jadi", "klo": "kalau", "kl": "kalau", "kalo": "kalau",
    "trs": "terus", "mulu": "terus", "aj": "saja", "aja": "saja", "doang": "saja",
    "bgt": "banget", "bener": "benar", "beneran": "benar", "emg": "memang", "emang": "memang",
    "skrg": "sekarang", "skg": "sekarang", "kemaren": "kemarin", "bsk": "besok",
    "dpt": "dapat", "dapet": "dapat", "bbrp": "beberapa", "org": "orang", "orang2": "orang",
    "hrs": "harus", "mesti": "harus", "jgn": "jangan", "jg": "juga", "tsb": "tersebut",
    "spt": "seperti", "kyk": "seperti", "kayak": "seperti", "gimana": "bagaimana",
    "gmn": "bagaimana", "knp": "kenapa", "knapa": "kenapa", "apaan": "apa",
    "tau": "tahu", "liat": "lihat", "pake": "pakai", "makai": "pakai",
    "sampe": "sampai", "nyampe": "sampai", "biar": "agar", "mending": "lebih baik",
    # Kata ganti & penegas
    "gue": "saya", "gw": "saya", "sy": "saya", "aku": "saya",
    "lu": "kamu", "lo": "kamu", "loe": "kamu", "u": "kamu", "klean": "kalian",
    "donk": "dong", "deh": "saja", "sih": "saja", "tuh": "itu", "nih": "ini",
    # Slang & bentuk tidak baku terkait BBM, ekonomi, kecemasan, & keluhan
    "naek": "naik", "naikin": "naik", "naikinnya": "naik", "dinaikin": "naik",
    "hrg": "harga", "harganya": "harga", "hargabbm": "harga bbm", "bbmnaik": "bbm naik",
    "pertamaxnaik": "pertamax naik", "hargapertamax": "harga pertamax",
    "bensinnya": "bensin", "pertalitenya": "pertalite", "solarny": "solar",
    "indomart": "indomaret", "duit": "uang", "duid": "uang", "cuan": "untung",
    "bokek": "miskin", "kere": "miskin", "tekor": "rugi", "boncos": "rugi", "nombok": "rugi",
    "mekik": "cekik", "nyekik": "cekik", "dicekikin": "cekik",
    "mikirin": "pikir", "kepikiran": "khawatir", "galau": "bingung",
    "puyeng": "pusing", "mumet": "pusing", "pening": "pusing",
    "ribet": "susah", "rempong": "susah",
    "ngeluh": "keluh", "ngeluhin": "keluh", "ngantri": "antri", "ngantre": "antre",
    "ngatur": "atur", "ngaruh": "pengaruh", "dibikin": "buat", "bikin": "buat",
    "gila2an": "gila", "gila2": "gila", "parah2": "parah", "dratis": "drastis",
    "keliatan": "lihat", "telat": "terlambat", "rame": "ramai",
    "ancur": "hancur", "hancur2an": "hancur", "ambyar": "hancur", "modar": "mati"
}

FITUR_KEYWORDS = {
    "BBM": {
        "bbm", "bensin", "pertalite", "pertamax", "solar", "biosolar",
        "spbu", "subsidi", "nonsubsidi", "bbmsubsidi", "bbmnonsubsidi",
        "dexlite", "dex", "pertamina", "mypertamina", "premium",
        "migas", "minyak", "kilang", "oktan", "ron", "ron92", "ron95",
        "shell", "bp", "tangki", "barel", "mops", "icp", "lpg", "elpiji"
    },
    "Penanda_kecemasan": {
        "capek", "pusing", "survive", "anjlok", "gila", "cekik",
        "takut", "khawatir", "stres", "panik", "bingung", "tekan",
        "terpukul", "guncang", "dzolimi", "menderita", "sengsara",
        "resah", "cemas", "krisis", "darurat", "ancam",
        "gejolak", "himpit", "jebol", "bangkrut", "hancur",
        "tragis", "miris", "nelangsa", "nestapa", "waswas", "genting",
        "rentan", "rawan", "frustrasi", "depresi"
    },
    "Ekonomi": {
        "harga", "gaji", "upah", "umr", "gapok", "pendapatan", "penghasilan",
        "pajak", "fiskal", "apbn", "anggaran", "utang", "hutang", "defisit",
        "ihsg", "saham", "investor", "investasi", "kurs", "dolar", "dollar", "usd",
        "anggur", "pengangguran", "phk", "biaya", "pengeluaran", "modal",
        "mahal", "murah", "ekonomi", "negara", "inflasi", "ongkos",
        "sembako", "pangan", "beras", "rupiah", "daya", "beli",
        "logistik", "tarif", "komoditas", "ekspor", "impor", "dagang",
        "pasar", "konsumen", "konsumsi", "bisnis", "usaha", "umkm",
        "industri", "perusahaan", "profit", "margin", "keuntungan",
        "miskin", "kemiskinan", "sejahtera", "tabungan", "kredit", "cicilan",
        "bunga", "bank", "dompet", "uang", "keuangan", "ekonom", "makro"
    },
    "Pujian": {
        "hebat", "mantap", "alhamdulillah", "syukur", "bahagia",
        "jago", "kaya", "bagus", "sukses", "luar", "keren",
        "girang", "simpati", "stabil", "aman", "lancar", "mulus",
        "tertib", "teratur", "rapi", "efisien", "efektif",
        "optimal", "kendali", "terjaga", "jangkau", "makmur",
        "peduli", "bijak", "tepat", "baik", "positif", "unggul",
        "bantu", "manfaat", "kompensasi", "insentif", "gratis"
    },
    "Keluhan": {
        "hadeh", "sialan", "antri", "antre", "tutup", "kabur",
        "turun", "susah", "berat", "parah", "benci", "naik",
        "tinggi", "keluh", "kecewa", "timpang", "terbatas",
        "lonjak", "gencet", "kerusuhan", "ricuh", "demo", "protes",
        "tolak", "sulit", "beban", "rugi", "boros",
        "langka", "kosong", "habis", "macet", "ular", "panjang",
        "korupsi", "koruptor", "curang", "manipulasi", "bohong", "hoaks",
        "gagal", "buruk", "jelek", "lemah", "merosot", "lambung",
        "roket", "rangkak", "bengkak", "gerus", "pangkas",
        "kacau", "semrawut", "cekik", "menyusahkan", "merugikan"
    }
}

SPECIAL_STEM = {
    # Kata dasar 'naik' & 'tinggi'
    "kenaikan": "naik", "menaikkan": "naik", "naiknya": "naik", "dinaikkan": "naik",
    "naikin": "naik", "naikinnya": "naik",
    "tingginya": "tinggi", "tertinggi": "tinggi", "meninggi": "tinggi",
    # Kata dasar 'cekik'
    "dicekik": "cekik", "mencekik": "cekik", "tercekik": "cekik", "cekikan": "cekik",
    # Kata dasar 'antri' / 'antre'
    "antrian": "antri", "mengantri": "antri", "antreannya": "antre", "mengantre": "antre",
    # Kata dasar 'turun'
    "menurun": "turun", "penurunan": "turun", "diturunkan": "turun", "turunkan": "turun",
    # Kata dasar 'syukur' & 'bahagia'
    "bersyukur": "syukur", "mensyukuri": "syukur", "syukuri": "syukur",
    "kebahagiaan": "bahagia", "membahagiakan": "bahagia",
    # Kata dasar 'khawatir', 'takut', 'panik', 'bingung', 'cemas', 'resah'
    "kekhawatiran": "khawatir", "mengkhawatirkan": "khawatir", "dikhawatirkan": "khawatir",
    "ketakutan": "takut", "menakutkan": "takut", "takuti": "takut",
    "kepanikan": "panik", "memanikkan": "panik",
    "kebingungan": "bingung", "membingungkan": "bingung",
    "kecemasan": "cemas", "mencemaskan": "cemas",
    "keresahan": "resah", "meresahkan": "resah",
    # Kata dasar 'susah', 'berat', 'sulit', 'beban', 'rugi'
    "kesusahan": "susah", "menyusahkan": "susah", "susahnya": "susah",
    "keberatan": "berat", "memberatkan": "berat", "beratnya": "berat",
    "kesulitan": "sulit", "menyulitkan": "sulit", "sulitnya": "sulit",
    "membebani": "beban", "terbebani": "beban", "bebannya": "beban",
    "kerugian": "rugi", "merugikan": "rugi", "dirugikan": "rugi",
    # Kata dasar 'ekonomi', 'subsidi', 'mahal', 'harga'
    "perekonomian": "ekonomi", "keekonomian": "ekonomi", "ekonomis": "ekonomi",
    "bersubsidi": "subsidi", "disubsidi": "subsidi", "mensubsidi": "subsidi",
    "kemahalan": "mahal", "mahalnya": "mahal",
    "harganya": "harga", "menghargai": "harga",
    # Kata dasar 'tutup', 'keluh', 'kecewa', 'tolak', 'protes', 'demo'
    "penutupan": "tutup", "ditutup": "tutup", "menutup": "tutup", "tertutup": "tutup",
    "mengeluh": "keluh", "keluhan": "keluh", "mengeluhkan": "keluh", "keluhanwarga": "keluh",
    "kekecewaan": "kecewa", "mengecewakan": "kecewa", "dikecewakan": "kecewa",
    "penolakan": "tolak", "menolak": "tolak", "ditolak": "tolak",
    "memprotes": "protes", "diprotes": "protes",
    "demonstrasi": "demo", "berdemo": "demo", "pendemo": "demo",
    # Kata dasar 'lonjak', 'lambung', 'roket', 'rangkak', 'bengkak'
    "lonjakan": "lonjak", "melonjak": "lonjak",
    "melambung": "lambung", "melambungnya": "lambung",
    "meroket": "roket", "meroketnya": "roket",
    "merangkak": "rangkak",
    "membengkak": "bengkak", "pembengkakan": "bengkak",
    # Kata dasar 'guncang', 'tekan', 'himpit', 'gerus', 'pangkas', 'ancam', 'gencet'
    "menggocangkan": "guncang", "mengguncang": "guncang", "guncangan": "guncang",
    "tertekan": "tekan", "menekan": "tekan", "tekanan": "tekan",
    "terhimpit": "himpit", "menghimpit": "himpit", "himpitan": "himpit",
    "tergerus": "gerus", "menggerus": "gerus",
    "memangkas": "pangkas", "dipangkas": "pangkas", "pemangkasan": "pangkas",
    "ancaman": "ancam", "mengancam": "ancam", "terancam": "ancam",
    "digencet": "gencet", "menggencet": "gencet",
    # Kata dasar 'sengsara', 'menderita', 'bangkrut', 'hancur', 'langka'
    "kesengsaraan": "sengsara", "menyengsarakan": "sengsara",
    "penderitaan": "menderita", "derita": "menderita",
    "kebangkrutan": "bangkrut", "membangkrukkan": "bangkrut",
    "kehancuran": "hancur", "menghancurkan": "hancur", "dihancurkan": "hancur",
    "kelangkaan": "langka", "langkanya": "langka",
    # Kata dasar 'simpati', 'bantu', 'sejahtera', 'efisien', 'kendali', 'jangkau', 'lemah'
    "bersimpati": "simpati",
    "bantuan": "bantu", "membantu": "bantu", "dibantu": "bantu",
    "kesejahteraan": "sejahtera", "menyejahterakan": "sejahtera",
    "efisiensi": "efisien",
    "terkendali": "kendali", "mengendalikan": "kendali",
    "keterjangkauan": "jangkau", "terjangkau": "jangkau",
    "pelemahan": "lemah", "melemah": "lemah", "melemahnya": "lemah",
    "pengurangan": "kurang", "berkurang": "kurang", "mengurangi": "kurang", "dikurangi": "kurang",
    "mengular": "ular", "pengisian": "isi"
}

ALL_VALID_KEYWORDS = set().union(*FITUR_KEYWORDS.values())
KATA_NEGASI = {"tidak", "bukan", "jangan", "belum", "tanpa"}
KATA_PEMBATAS = {"tapi", "tetapi", "namun", "melainkan", "sedangkan", "karena"}


def samarkan_pii(teks_asli: str) -> str:
    """Menyamarkan PII (URL, mention, kontak/NIK, nama, lokasi) sebelum case folding."""
    t = re.sub(r'http\S+|www\S+|https\S+', '[URL]', str(teks_asli))
    t = re.sub(r'@\w+', '[USER]', t)
    t = re.sub(r'\b(?:\+62|62|08)\d{8,13}\b', '[KONTAK]', t)
    t = re.sub(r'\b\d{12,16}\b', '[ID_PRIBADI]', t)
    t = re.sub(r'\b(di|dari|ke)\s+([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)', r'\1 [LOKASI]', t)
    t = re.sub(r'^([A-Z][a-z]{2,})(?=\s+(?:di|dari|mengeluh|ngeluh|bilang|curhat)\b)', '[NAMA]', t)
    return t


def stem_dan_fuzzy(kata: str) -> str:
    """Stemming kamus + Sastrawi (jika terpasang) + fuzzy matching untuk koreksi typo."""
    if kata in SPECIAL_STEM:
        return SPECIAL_STEM[kata]
    if kata in ALL_VALID_KEYWORDS or kata in KATA_NEGASI:
        return kata
    if kata not in _STEM_CACHE:
        dasar = STEMMER_ID.stem(kata) if STEMMER_ID is not None else kata
        if dasar not in ALL_VALID_KEYWORDS and dasar not in KATA_NEGASI and len(dasar) >= 5:
            kandidat = get_close_matches(dasar, ALL_VALID_KEYWORDS, n=1, cutoff=0.82)
            if kandidat:
                dasar = kandidat[0]
        _STEM_CACHE[kata] = dasar
    return _STEM_CACHE[kata]


def terapkan_negasi(tokens_dasar: list, window: int = 3) -> list:
    """Membalik polaritas 1-3 kata setelah kata negasi (tidak, jangan, bukan, dll)."""
    hasil = []
    sisa_window = 0
    for kata in tokens_dasar:
        if kata in KATA_NEGASI:
            sisa_window = window
            hasil.append(kata)
        elif kata in KATA_PEMBATAS:
            sisa_window = 0
            hasil.append(kata)
        elif sisa_window > 0:
            hasil.append(f"NEG_{kata}")
            sisa_window -= 1
        else:
            hasil.append(kata)
    return hasil


def ekstrak_fitur_tugas3(teks: str) -> tuple[dict, str]:
    # 1.1.1 Anonimisasi PII & Pembersihan data (URL, mention, tanda baca) + 1.1.2 Case folding
    teks_anonim = samarkan_pii(teks)
    t = re.sub(r'\[[A-Z_]+\]', ' ', teks_anonim).lower()
    t = re.sub(r'[^a-z0-9\s]', ' ', t)

    # 1.1.3 Tokenization & 1.1.4 Normalisasi slang
    tokens_baku = []
    for tok in t.split():
        tokens_baku.extend(KAMUS_SLANG.get(tok, tok).split())

    # 1.1.5 Stemming ke kata dasar (Sastrawi + Fuzzy) & Negation Window
    tokens_dasar = [stem_dan_fuzzy(w) for w in tokens_baku]
    tokens_final = terapkan_negasi(tokens_dasar, window=3)

    # 1.1.6 Pemilahan & 1.1.7 Penghitungan frekuensi 5 fitur akhir
    fitur = {"BBM": 0, "Penanda_kecemasan": 0, "Ekonomi": 0, "Pujian": 0, "Keluhan": 0}
    for kata in tokens_final:
        for k, kw in FITUR_KEYWORDS.items():
            if kata in kw:
                fitur[k] += 1
    return fitur, teks_anonim


# ==============================================================================
# KNOWLEDGE BASE: 27 ATURAN IF-THEN + RULE 18B
# ==============================================================================
def evaluasi_knowledge_base(fitur: dict) -> dict:
    bbm = fitur["BBM"]
    ekonomi = fitur["Ekonomi"]
    cemas = fitur["Penanda_kecemasan"]
    pujian = fitur["Pujian"]
    keluhan = fitur["Keluhan"]
    jejak_aturan = []

    # Aturan 1 - 2: Cek relevansi tema BBM
    if bbm < 1:
        jejak_aturan.append("Rule 1: BBM < 1 -> komentar = tidak relevan")
        jejak_aturan.append("Rule 24: komentar = tidak relevan -> hasil = tidak relevan")
        return {
            "hasil": "tidak relevan",
            "skor": 0.0,
            "sarkasme": "tidak",
            "jejak": jejak_aturan
        }
    jejak_aturan.append(f"Rule 2: BBM ({bbm}) >= 1 -> komentar = relevan")

    # Aturan 3 - 4: Cek topik ekonomi
    if ekonomi >= 1:
        topik_ekonomi = "ada"
        jejak_aturan.append(f"Rule 3: Ekonomi ({ekonomi}) >= 1 -> topik_ekonomi = ada")
    else:
        topik_ekonomi = "tidak ada"
        jejak_aturan.append("Rule 4: Ekonomi < 1 -> topik_ekonomi = tidak ada")

    # Aturan 5 - 7: Cek penanda awal kecemasan
    if cemas >= 2:
        penanda_awal = "kuat"
        jejak_aturan.append(f"Rule 5: Penanda_kecemasan ({cemas}) >= 2 -> penanda_awal = kuat")
    elif cemas == 1:
        penanda_awal = "ringan"
        jejak_aturan.append("Rule 6: Penanda_kecemasan == 1 -> penanda_awal = ringan")
    else:
        penanda_awal = "tidak ada"
        jejak_aturan.append("Rule 7: Penanda_kecemasan == 0 -> penanda_awal = tidak ada")

    # Aturan 8 - 10: Cek indikasi sarkasme (eksplisit sesuai Tugas 3)
    if pujian >= 1 and keluhan >= 1:
        sarkasme = "ya"
        jejak_aturan.append(f"Rule 8: Pujian ({pujian}) >= 1 AND Keluhan ({keluhan}) >= 1 -> sarkasme = ya")
    else:
        sarkasme = "tidak"
        jejak_aturan.append("Rule 9/10: Tidak memenuhi kombinasi Pujian & Keluhan -> sarkasme = tidak")

    # Aturan 11 - 14: Penentuan penanda akhir
    if sarkasme == "tidak":
        penanda = penanda_awal
        jejak_aturan.append(f"Rule 11: sarkasme = tidak -> penanda = {penanda}")
    elif penanda_awal == "tidak ada":
        penanda = "ringan"
        jejak_aturan.append("Rule 12: sarkasme = ya & penanda_awal = tidak ada -> penanda dinaikkan ke ringan")
    else:
        penanda = "kuat"
        jejak_aturan.append("Rule 13/14: sarkasme = ya & penanda_awal ada -> penanda dinaikkan/tetap kuat")

    # Aturan 15 - 20 (+ Rule 18B untuk polaritas positif bermuatan ekonomi)
    if penanda == "kuat" and topik_ekonomi == "ada":
        skor = 0.75
        jejak_aturan.append("Rule 15: penanda = kuat & topik_ekonomi = ada -> skor = 0.75")
    elif penanda == "kuat" and topik_ekonomi == "tidak ada":
        skor = 0.40
        jejak_aturan.append("Rule 16: penanda = kuat & topik_ekonomi = tidak ada -> skor = 0.40")
    elif penanda == "ringan" and topik_ekonomi == "ada":
        skor = 0.45
        jejak_aturan.append("Rule 17: penanda = ringan & topik_ekonomi = ada -> skor = 0.45")
    elif penanda == "ringan" and topik_ekonomi == "tidak ada":
        skor = 0.20
        jejak_aturan.append("Rule 18: penanda = ringan & topik_ekonomi = tidak ada -> skor = 0.20")
    elif (
        penanda == "tidak ada"
        and topik_ekonomi == "ada"
        and pujian >= 1
        and keluhan == 0
        and sarkasme == "tidak"
    ):
        skor = 0.03
        jejak_aturan.append("Rule 18B (Revisi): penanda = tidak ada, topik_ekonomi = ada, polaritas positif murni -> skor = 0.03")
    elif penanda == "tidak ada" and topik_ekonomi == "ada":
        skor = 0.15
        jejak_aturan.append("Rule 19: penanda = tidak ada & topik_ekonomi = ada -> skor = 0.15")
    else:
        skor = 0.03
        jejak_aturan.append("Rule 20: penanda = tidak ada & topik_ekonomi = tidak ada -> skor = 0.03")

    # Aturan 21 - 27: Penentuan kategori dan hasil akhir
    if skor < 0.06:
        kategori = "rendah"
        jejak_aturan.append("Rule 21 & 25: skor < 0.06 -> ketidakpuasan rendah")
    elif skor <= 0.30:
        kategori = "sedang"
        jejak_aturan.append("Rule 22 & 26: 0.06 <= skor <= 0.30 -> ketidakpuasan sedang")
    else:
        kategori = "tinggi"
        jejak_aturan.append("Rule 23 & 27: skor > 0.30 -> ketidakpuasan tinggi")

    return {
        "hasil": f"ketidakpuasan {kategori}",
        "skor": skor,
        "sarkasme": sarkasme,
        "jejak": jejak_aturan
    }


# ==============================================================================
# ANTARMUKA STREAMLIT (INPUT KOMENTAR MANUAL)
# ==============================================================================
st.title("⛽ Analisis Kecemasan Publik Isu BBM")
st.caption("Kelompok Pejuang Semester 3 — Sistem Hibrida Pipeline ANN & 27 Aturan IF-THEN")

if not os.path.exists(MODEL_PATH):
    st.error(
        f"File model **`{MODEL_PATH}`** tidak ditemukan. "
        "Letakkan file `.pkl` hasil pelatihan Colab di folder yang sama dengan `app.py`."
    )
    st.stop()

model_ann = load_model(MODEL_PATH)

teks = st.text_area(
    "Masukkan komentar media sosial:",
    height=130,
    placeholder="Contoh: Pusing harga pertalite naek terus, sembako ikut mahal..."
)

if st.button("🔍 Analisis Teks", type="primary", use_container_width=True):
    if not teks.strip():
        st.warning("Silakan masukkan komentar terlebih dahulu.")
    else:
        fitur, teks_anonim = ekstrak_fitur_tugas3(teks)
        hasil_kb = evaluasi_knowledge_base(fitur)

        # Pipeline model sudah memuat MinMaxScaler sehingga input menggunakan fitur asli (tanpa np.clip)
        df_fitur = pd.DataFrame([fitur])[KOLOM_FITUR]
        pred_ann = str(model_ann.predict(df_fitur)[0]).lower().strip()
        prob_ann = float(np.max(model_ann.predict_proba(df_fitur)[0])) * 100
        hasil_kb_teks = hasil_kb["hasil"].lower().strip()

        st.success(f"Hasil Prediksi ANN: **{pred_ann.upper()}** (Keyakinan: **{prob_ann:.1f}%**)")

        # Sinkronisasi & Deteksi Konflik Hibrida (ANN vs. KB)
        if pred_ann == hasil_kb_teks:
            st.info(f"✅ **Konsisten:** Model ANN dan 27 Aturan IF-THEN sepakat pada kategori **{hasil_kb_teks.upper()}**.")
        else:
            st.warning(
                f"⚠️ **Perbedaan Prediksi Hibrida:** Model ANN memprediksi **{pred_ann.upper()}** "
                f"({prob_ann:.1f}%), sedangkan aturan IF-THEN menghasilkan **{hasil_kb_teks.upper()}** "
                f"(skor {hasil_kb['skor']:.2f}). Periksa jejak penelusuran aturan di bawah."
            )

        c1, c2, c3 = st.columns(3)
        c1.metric("Keyakinan ANN", f"{prob_ann:.1f}%")
        c2.metric("Skor Stres (KB)", f"{hasil_kb['skor']:.2f} / 0.75")
        c3.metric("Sarkasme", hasil_kb["sarkasme"].upper())

        st.markdown("**Teks Setelah Anonimisasi PII:**")
        st.code(teks_anonim, language="text")

        st.markdown("**Skor 5 Fitur (Intensitas Utuh):**")
        st.dataframe(df_fitur, use_container_width=True, hide_index=True)

        with st.expander("🔎 Jejak Penelusuran 27 Aturan IF-THEN", expanded=True):
            for langkah in hasil_kb["jejak"]:
                st.write(f"- **{langkah}**")