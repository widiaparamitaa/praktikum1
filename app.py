import pandas as pd
import streamlit as st

st.set_page_config(page_title="Naive Bayes · Ketepatan Waktu", page_icon="🎓", layout="wide")

# ====================== STYLE ======================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input { font-family: 'Poppins', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1200px; }

.hero{background:linear-gradient(135deg,#6366f1 0%,#8b5cf6 45%,#ec4899 100%);
  padding:28px 34px;border-radius:24px;color:#fff;display:flex;gap:22px;align-items:center;
  box-shadow:0 14px 34px rgba(99,102,241,.35);margin-bottom:22px;}
.hero-emoji{font-size:3.4rem;line-height:1;}
.hero h1{margin:0;padding:0;font-size:1.9rem;font-weight:700;color:#fff !important;}
.hero p{margin:6px 0 0;opacity:.93;font-size:.95rem;}

.kpi{border-radius:20px;padding:18px 22px;color:#fff;box-shadow:0 8px 20px rgba(0,0,0,.12);}
.kpi .lbl{font-size:.82rem;opacity:.9;font-weight:500;}
.kpi .val{font-size:2.1rem;font-weight:700;line-height:1.2;}
.k1{background:linear-gradient(135deg,#6366f1,#818cf8);}
.k2{background:linear-gradient(135deg,#10b981,#34d399);}
.k3{background:linear-gradient(135deg,#f43f5e,#fb7185);}

.card{border-radius:20px;padding:18px 22px;background:rgba(127,127,127,.07);
  border:1px solid rgba(127,127,127,.2);margin-bottom:14px;}
.sec{font-weight:700;font-size:1.15rem;margin:6px 0 10px;}

.chip{display:inline-block;padding:5px 12px;border-radius:999px;margin:3px 2px;font-size:.82rem;
  background:rgba(99,102,241,.14);border:1px solid rgba(99,102,241,.35);}
.chip.prior{background:rgba(236,72,153,.14);border-color:rgba(236,72,153,.4);}
.op{opacity:.6;font-weight:600;margin:0 2px;}
.res{display:inline-block;margin-left:6px;padding:5px 14px;border-radius:12px;font-weight:700;
  background:rgba(16,185,129,.16);border:1px solid rgba(16,185,129,.4);}

.pbar{margin:12px 0;}
.plabel{display:flex;justify-content:space-between;font-size:.92rem;margin-bottom:5px;}
.ptrack{height:16px;border-radius:999px;background:rgba(127,127,127,.2);overflow:hidden;}
.pfill{height:100%;border-radius:999px;}

.result{border-radius:24px;padding:26px 28px;color:#fff;text-align:center;
  box-shadow:0 14px 32px rgba(0,0,0,.18);}
.result .em{font-size:3.2rem;}
.result .ttl{font-size:.9rem;opacity:.92;}
.result .big{font-size:2rem;font-weight:700;}
.result .pct{font-size:1rem;opacity:.95;}

button[data-baseweb="tab"]{font-weight:600;border-radius:12px 12px 0 0;padding:10px 16px;}
section[data-testid="stSidebar"]{border-right:1px solid rgba(127,127,127,.2);}
div[data-testid="stSelectbox"] label{font-weight:600;}
</style>
""", unsafe_allow_html=True)

# ====================== DATA ======================
data = {
    'Cuaca': ['Cerah', 'Hujan', 'Cerah', 'Hujan', 'Hujan', 'Cerah',
              'Hujan', 'Cerah', 'Hujan', 'Cerah', 'Cerah', 'Hujan'],
    'Jarak': ['Dekat', 'Dekat', 'Jauh', 'Jauh', 'Dekat', 'Dekat',
              'Jauh', 'Jauh', 'Dekat', 'Dekat', 'Jauh', 'Jauh'],
    'Bangun': ['Pagi', 'Pagi', 'Pagi', 'Siang', 'Siang', 'Pagi',
               'Pagi', 'Siang', 'Pagi', 'Siang', 'Pagi', 'Siang'],
    'Transport': ['Jalan Kaki', 'Motor', 'Motor', 'Angkot', 'Motor', 'Motor',
                  'Angkot', 'Motor', 'Angkot', 'Jalan Kaki', 'Angkot', 'Jalan Kaki'],
    'Status': ['Tepat Waktu', 'Tepat Waktu', 'Tepat Waktu', 'Telat', 'Telat', 'Tepat Waktu',
               'Tepat Waktu', 'Telat', 'Tepat Waktu', 'Tepat Waktu', 'Telat', 'Telat']
}
df = pd.DataFrame(data)
fitur_cols = ['Cuaca', 'Jarak', 'Bangun', 'Transport']
target_col = 'Status'
kelas = sorted(df[target_col].unique())

WARNA = {"Tepat Waktu": ("#10b981", "#34d399", "✅"), "Telat": ("#f43f5e", "#fb7185", "⏰")}
def grad(c):
    a, b, _ = WARNA.get(c, ("#6366f1", "#818cf8", "🎯"))
    return f"linear-gradient(135deg,{a},{b})"
def emo(c):
    return WARNA.get(c, ("", "", "🎯"))[2]

# ====================== SIDEBAR ======================
st.sidebar.markdown("## ⚙️ Pengaturan")
alpha = st.sidebar.slider(
    "Laplace smoothing (α)", 0.0, 3.0, 0.0, 0.5,
    help="α = 0: perhitungan manual standar. α = 1: Laplace smoothing.")
st.sidebar.info("Kalau ada kategori yang tidak pernah muncul di suatu kelas, "
                "probabilitasnya jadi 0. Naikkan α untuk mengatasinya.")
st.sidebar.markdown("---")
st.sidebar.caption("🎓 Praktikum Naive Bayes · Analisis Ketepatan Waktu Mahasiswa")

# ====================== FUNGSI NB ======================
def hitung_prior():
    return df[target_col].value_counts(normalize=True).reindex(kelas).fillna(0)

def tabel_likelihood(fitur):
    kategori = sorted(df[fitur].unique())
    frek = pd.crosstab(df[fitur], df[target_col]).reindex(
        index=kategori, columns=kelas, fill_value=0)
    total_kelas = frek.sum(axis=0)
    k = len(kategori)
    lik = ((frek + alpha) / (total_kelas + alpha * k)).fillna(0)
    return frek, lik

def prediksi(kasus):
    prior = hitung_prior()
    skor, langkah = {}, {}
    for c in kelas:
        s = prior[c]
        parts = [("prior", f"P({c}) = {prior[c]:.4f}")]
        for f in fitur_cols:
            _, lik = tabel_likelihood(f)
            p = lik.loc[kasus[f], c]
            s *= p
            parts.append(("lik", f"P({kasus[f]}|{c}) = {p:.4f}"))
        skor[c] = s
        langkah[c] = parts
    total = sum(skor.values())
    posterior = {c: (skor[c] / total if total > 0 else 0) for c in kelas}
    return skor, posterior, langkah

# ====================== HERO ======================
st.markdown("""
<div class="hero">
  <div class="hero-emoji">🎓</div>
  <div>
    <h1>Prediksi Ketepatan Waktu Mahasiswa</h1>
    <p>Klasifikasi dengan <b>Naive Bayes Kategorikal</b> berdasarkan cuaca, jarak, waktu bangun, dan transportasi.</p>
  </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📄 Dataset", "📊 Frekuensi", "🎲 Prior & Likelihood", "🔮 Prediksi", "✅ Evaluasi"])

# ---------- Tab 1 ----------
with tab1:
    n_tepat = int((df[target_col] == "Tepat Waktu").sum())
    n_telat = int((df[target_col] == "Telat").sum())
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="kpi k1"><div class="lbl">👥 Total Mahasiswa</div><div class="val">{len(df)}</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="kpi k2"><div class="lbl">✅ Tepat Waktu</div><div class="val">{n_tepat}</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="kpi k3"><div class="lbl">⏰ Telat</div><div class="val">{n_telat}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="sec" style="margin-top:20px">Data Mahasiswa</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Unduh CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="dataset_mahasiswa.csv", mime="text/csv")

# ---------- Tab 2 ----------
with tab2:
    st.markdown('<div class="sec">Ringkasan Frekuensi Semua Fitur</div>', unsafe_allow_html=True)
    ringkasan = []
    for fitur in fitur_cols:
        t = pd.crosstab(df[fitur], df[target_col]).reset_index()
        t.insert(0, 'Fitur', fitur)
        t = t.rename(columns={fitur: 'Kategori'})
        ringkasan.append(t)
    hasil_frekuensi = pd.concat(ringkasan, ignore_index=True)
    st.dataframe(hasil_frekuensi, use_container_width=True, hide_index=True)

    st.markdown('<div class="sec" style="margin-top:18px">Grafik per Fitur</div>', unsafe_allow_html=True)
    fitur_grafik = st.radio("Pilih fitur", fitur_cols, horizontal=True, label_visibility="collapsed")
    ct = pd.crosstab(df[fitur_grafik], df[target_col])
    st.bar_chart(ct, color=[WARNA[c][0] for c in ct.columns])

# ---------- Tab 3 ----------
with tab3:
    st.markdown('<div class="sec">🎯 Probabilitas Prior &nbsp;P(Status)</div>', unsafe_allow_html=True)
    prior = hitung_prior()
    jumlah = df[target_col].value_counts().reindex(kelas)
    cols = st.columns(len(kelas))
    for col, c in zip(cols, kelas):
        col.markdown(
            f'<div class="kpi" style="background:{grad(c)}"><div class="lbl">{emo(c)} P({c})</div>'
            f'<div class="val">{prior[c]:.4f}</div><div class="lbl">{jumlah[c]} / {len(df)}</div></div>',
            unsafe_allow_html=True)

    st.markdown(f'<div class="sec" style="margin-top:22px">📐 Probabilitas Likelihood &nbsp;P(Fitur | Status) &nbsp;<span style="font-weight:400;font-size:.85rem;opacity:.7">α = {alpha}</span></div>', unsafe_allow_html=True)
    cfg = {c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.4f") for c in kelas}
    cols = st.columns(2)
    for i, f in enumerate(fitur_cols):
        frek, lik = tabel_likelihood(f)
        with cols[i % 2]:
            st.markdown(f'<div class="card"><b>{f}</b></div>', unsafe_allow_html=True)
            st.dataframe(lik.round(4), use_container_width=True, column_config=cfg)
            with st.expander("Lihat frekuensi"):
                st.dataframe(frek, use_container_width=True)

# ---------- Tab 4 ----------
with tab4:
    st.markdown('<div class="sec">🧑‍🎓 Kondisi Mahasiswa Baru</div>', unsafe_allow_html=True)
    kolom = st.columns(4)
    ikon = {"Cuaca": "🌦️", "Jarak": "📍", "Bangun": "⏰", "Transport": "🚌"}
    kasus = {}
    for i, f in enumerate(fitur_cols):
        kasus[f] = kolom[i].selectbox(f"{ikon[f]} {f}", sorted(df[f].unique()), key=f"in_{f}")

    skor, posterior, langkah = prediksi(kasus)
    total = sum(skor.values())

    st.markdown("<br>", unsafe_allow_html=True)
    kiri, kanan = st.columns([1, 1.3])

    with kiri:
        if total == 0:
            st.error("Semua skor = 0 (ada kategori yang tidak pernah muncul). Naikkan α di sidebar, misalnya α = 1.")
        else:
            pred = max(posterior, key=posterior.get)
            st.markdown(
                f'<div class="result" style="background:{grad(pred)}">'
                f'<div class="em">{emo(pred)}</div><div class="ttl">Hasil Prediksi</div>'
                f'<div class="big">{pred}</div><div class="pct">Keyakinan {posterior[pred]*100:.2f}%</div></div>',
                unsafe_allow_html=True)

    with kanan:
        st.markdown('<div class="sec">📊 Probabilitas Posterior</div>', unsafe_allow_html=True)
        for c in kelas:
            pct = posterior[c] * 100
            st.markdown(
                f'<div class="pbar"><div class="plabel"><span>{emo(c)} {c}</span><b>{pct:.2f}%</b></div>'
                f'<div class="ptrack"><div class="pfill" style="width:{pct}%;background:{grad(c)}"></div></div></div>',
                unsafe_allow_html=True)

    st.markdown('<div class="sec" style="margin-top:22px">🧮 Langkah Perhitungan</div>', unsafe_allow_html=True)
    for c in kelas:
        chips = '<span class="op">×</span>'.join(
            f'<span class="chip {"prior" if t == "prior" else ""}">{txt}</span>' for t, txt in langkah[c])
        st.markdown(
            f'<div class="card"><b>{emo(c)} {c}</b><br>{chips}'
            f'<span class="op">=</span><span class="res">{skor[c]:.6f}</span></div>',
            unsafe_allow_html=True)
    st.caption("Posterior = skor kelas ÷ jumlah skor semua kelas (normalisasi).")

# ---------- Tab 5 ----------
with tab5:
    prediksi_semua = []
    for _, baris in df.iterrows():
        _, post, _ = prediksi({f: baris[f] for f in fitur_cols})
        prediksi_semua.append(max(post, key=post.get))
    ev = df.copy()
    ev["Prediksi"] = prediksi_semua
    ev["Hasil"] = ["✅ Benar" if a == b else "❌ Salah" for a, b in zip(ev[target_col], ev["Prediksi"])]
    benar = int((ev["Hasil"] == "✅ Benar").sum())
    akurasi = benar / len(ev) * 100

    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="kpi k1"><div class="lbl">🎯 Akurasi</div><div class="val">{akurasi:.1f}%</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="kpi k2"><div class="lbl">✅ Prediksi Benar</div><div class="val">{benar}</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="kpi k3"><div class="lbl">❌ Prediksi Salah</div><div class="val">{len(ev)-benar}</div></div>', unsafe_allow_html=True)
    st.caption("Model diuji pada data latih yang sama, jadi akurasi ini bersifat optimistis.")

    st.markdown('<div class="sec">Confusion Matrix <span style="font-weight:400;font-size:.85rem;opacity:.7">(baris = aktual, kolom = prediksi)</span></div>', unsafe_allow_html=True)
    cm = pd.crosstab(ev[target_col], ev["Prediksi"]).reindex(index=kelas, columns=kelas, fill_value=0)
    st.dataframe(cm, use_container_width=True)

    st.markdown('<div class="sec" style="margin-top:14px">Detail Prediksi per Data</div>', unsafe_allow_html=True)
    st.dataframe(ev, use_container_width=True, hide_index=True)
