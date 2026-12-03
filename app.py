import itertools
import math
import random

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Naive Bayes · Ketepatan Waktu", page_icon="🎓", layout="wide")

# ====================== STYLE ======================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input { font-family: 'Poppins', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1250px; }

.hero{background:linear-gradient(135deg,#6366f1 0%,#8b5cf6 45%,#ec4899 100%);
  padding:28px 34px;border-radius:24px;color:#fff;display:flex;gap:22px;align-items:center;
  box-shadow:0 14px 34px rgba(99,102,241,.35);margin-bottom:22px;}
.hero-emoji{font-size:3.4rem;line-height:1;}
.hero h1{margin:0;padding:0;font-size:1.9rem;font-weight:700;color:#fff !important;}
.hero p{margin:6px 0 0;opacity:.93;font-size:.95rem;}

.kpi{border-radius:20px;padding:18px 22px;color:#fff;box-shadow:0 8px 20px rgba(0,0,0,.12);
  transition:transform .2s ease, box-shadow .2s ease;}
.kpi:hover{transform:translateY(-4px);box-shadow:0 14px 26px rgba(0,0,0,.2);}
.kpi .lbl{font-size:.82rem;opacity:.92;font-weight:500;}
.kpi .val{font-size:2.1rem;font-weight:700;line-height:1.2;}
.k1{background:linear-gradient(135deg,#6366f1,#818cf8);}
.k2{background:linear-gradient(135deg,#10b981,#34d399);}
.k3{background:linear-gradient(135deg,#f43f5e,#fb7185);}

.card{border-radius:20px;padding:16px 22px;background:rgba(127,127,127,.07);
  border:1px solid rgba(127,127,127,.2);margin-bottom:14px;transition:transform .2s ease;}
.card:hover{transform:translateY(-2px);}
.sec{font-weight:700;font-size:1.15rem;margin:6px 0 10px;}

.chip{display:inline-block;padding:5px 12px;border-radius:999px;margin:3px 2px;font-size:.82rem;
  background:rgba(99,102,241,.14);border:1px solid rgba(99,102,241,.35);}
.chip.prior{background:rgba(236,72,153,.14);border-color:rgba(236,72,153,.4);}
.chip.big{font-size:1rem;padding:8px 16px;}
.op{opacity:.6;font-weight:600;margin:0 2px;}
.res{display:inline-block;margin-left:6px;padding:5px 14px;border-radius:12px;font-weight:700;
  background:rgba(16,185,129,.16);border:1px solid rgba(16,185,129,.4);}

.pbar{margin:12px 0;}
.plabel{display:flex;justify-content:space-between;font-size:.92rem;margin-bottom:5px;}
.ptrack{height:16px;border-radius:999px;background:rgba(127,127,127,.2);overflow:hidden;}
.pfill{height:100%;border-radius:999px;transition:width .6s ease;}

.drow{display:flex;align-items:center;gap:10px;margin:9px 0;font-size:.85rem;}
.dlab{width:175px;font-weight:500;}
.dtrack{display:flex;flex:1;height:14px;background:rgba(127,127,127,.15);border-radius:999px;overflow:hidden;}
.dhalf{width:50%;display:flex;height:100%;}
.dhalf.l{justify-content:flex-end;border-right:2px solid rgba(127,127,127,.55);}
.dhalf div{height:100%;}
.dval{width:52px;text-align:right;font-weight:600;}
.legend{display:flex;justify-content:space-between;font-size:.8rem;opacity:.75;margin:2px 0 6px;}

.result{border-radius:24px;padding:26px 28px;color:#fff;text-align:center;
  box-shadow:0 14px 32px rgba(0,0,0,.18);}
.result .em{font-size:3.2rem;}
.result .ttl{font-size:.9rem;opacity:.92;}
.result .big{font-size:2rem;font-weight:700;}
.result .pct{font-size:1rem;opacity:.95;}

button[data-baseweb="tab"]{font-weight:600;border-radius:12px 12px 0 0;padding:10px 14px;}
section[data-testid="stSidebar"]{border-right:1px solid rgba(127,127,127,.2);}
div[data-testid="stSelectbox"] label{font-weight:600;}
.stButton > button{border-radius:14px;font-weight:600;transition:transform .15s ease;}
.stButton > button:hover{transform:scale(1.03);}
</style>
""", unsafe_allow_html=True)

# ====================== DATA AWAL ======================
DATA = {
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
DEFAULT = pd.DataFrame(DATA)

# ====================== SESSION STATE ======================
ss = st.session_state
if "data" not in ss:
    ss.data = DEFAULT.copy()
    ss.target = "Status"
    ss.ver = 0
    ss.upver = 0
    ss.up_name = None
    ss.riwayat = []
    ss.benar = 0
    ss.total = 0
    ss.skenario = None
    ss.minta_baru = False
    ss.tebakan = None
    ss.dinilai = False
    ss.toast_msg = None


def reset_data():
    ss.data = DEFAULT.copy()
    ss.target = "Status"
    ss.ver += 1
    ss.upver += 1
    ss.up_name = None
    ss.skenario = None
    ss.tebakan = None
    ss.dinilai = False


def simpan_riwayat(kasus, label, conf):
    ss.riwayat.append({**kasus, "Prediksi": label, "Keyakinan (%)": round(conf, 2)})
    ss.toast_msg = "Prediksi disimpan ke riwayat 💾"


def hapus_riwayat():
    ss.riwayat = []


def minta_baru():
    ss.minta_baru = True
    ss.tebakan = None
    ss.dinilai = False


def tebak(c):
    ss.tebakan = c


def reset_skor():
    ss.benar = 0
    ss.total = 0


# ====================== SIDEBAR ======================
st.sidebar.markdown("## ⚙️ Pengaturan")
alpha = st.sidebar.slider(
    "Laplace smoothing (α)", 0.0, 3.0, 0.0, 0.5,
    help="α = 0: perhitungan manual standar. α = 1: Laplace smoothing.")
animasi = st.sidebar.toggle("🎉 Animasi & efek", value=True)
st.sidebar.info("Kalau ada kategori yang tidak pernah muncul di suatu kelas, "
                "probabilitasnya jadi 0. Naikkan α untuk mengatasinya.")

st.sidebar.markdown("### 📂 Data")
up = st.sidebar.file_uploader("Upload CSV sendiri", type="csv", key=f"up_{ss.upver}",
                              help="Kolom 'Status' (atau kolom terakhir) dipakai sebagai target.")
if up is not None and ss.up_name != up.name:
    try:
        baru = pd.read_csv(up).dropna()
        if baru.shape[1] < 2 or len(baru) < 2:
            raise ValueError("minimal 2 kolom dan 2 baris")
        baru = baru.astype(str).reset_index(drop=True)
        ss.data = baru
        ss.target = "Status" if "Status" in baru.columns else baru.columns[-1]
        ss.up_name = up.name
        ss.ver += 1
        ss.skenario = None
        ss.tebakan = None
        ss.dinilai = False
    except Exception as e:
        st.sidebar.error(f"CSV tidak valid: {e}")
st.sidebar.button("♻️ Reset ke data awal", on_click=reset_data, use_container_width=True)
st.sidebar.markdown("---")
st.sidebar.caption("🎓 Praktikum Naive Bayes · Analisis Ketepatan Waktu Mahasiswa")

target_col = ss.target
fitur_cols = [c for c in ss.data.columns if c != target_col]
opsi = {c: sorted(ss.data[c].astype(str).unique()) for c in ss.data.columns}

# ====================== HELPER TAMPILAN ======================
WARNA = {"Tepat Waktu": ("#10b981", "#34d399", "✅"), "Telat": ("#f43f5e", "#fb7185", "⏰")}
IKON = {"Cuaca": "🌦️", "Jarak": "📍", "Bangun": "⏰", "Transport": "🚌"}


def grad(c):
    a, b, _ = WARNA.get(c, ("#6366f1", "#818cf8", "🎯"))
    return "linear-gradient(135deg," + a + "," + b + ")"


def warna(c):
    return WARNA.get(c, ("#6366f1", "#818cf8", "🎯"))[0]


def emo(c):
    return WARNA.get(c, ("", "", "🎯"))[2]


def ik(f):
    return IKON.get(f, "🔹")


def sec(teks, mt=0):
    st.markdown(f'<div class="sec" style="margin-top:{mt}px">{teks}</div>', unsafe_allow_html=True)


def kpi(cls_or_grad, label, nilai, sub=""):
    if cls_or_grad.startswith("linear"):
        gaya, kelas_css = f'style="background:{cls_or_grad}"', "kpi"
    else:
        gaya, kelas_css = "", "kpi " + cls_or_grad
    sub_html = f'<div class="lbl">{sub}</div>' if sub else ""
    return (f'<div class="{kelas_css}" {gaya}><div class="lbl">{label}</div>'
            f'<div class="val">{nilai}</div>{sub_html}</div>')


# ====================== MODEL NAIVE BAYES ======================
def latih(d, kls, kat, a):
    prior = d[target_col].value_counts(normalize=True).reindex(kls).fillna(0)
    cnt = d[target_col].value_counts().reindex(kls).fillna(0).astype(int)
    liks, freks = {}, {}
    for f in fitur_cols:
        fr = pd.crosstab(d[f], d[target_col]).reindex(index=kat[f], columns=kls, fill_value=0)
        tot = fr.sum(axis=0)
        k = len(kat[f])
        liks[f] = ((fr + a) / (tot + a * k)).fillna(0)
        freks[f] = fr
    return {"prior": prior, "cnt": cnt, "lik": liks, "frek": freks}


def prediksi(m, kasus, kls):
    skor, langkah = {}, {}
    for c in kls:
        s = m["prior"][c]
        parts = [("prior", f"P({c}) = {s:.4f}")]
        for f in fitur_cols:
            p = m["lik"][f].loc[kasus[f], c]
            s *= p
            parts.append(("lik", f"P({kasus[f]}|{c}) = {p:.4f}"))
        skor[c] = s
        langkah[c] = parts
    total = sum(skor.values())
    post = {c: (skor[c] / total if total > 0 else 0) for c in kls}
    return skor, post, langkah


def label_prediksi(m, kasus, kls):
    skor, post, _ = prediksi(m, kasus, kls)
    return max(post, key=post.get), sum(skor.values()) > 0


# ====================== HERO ======================
st.markdown("""
<div class="hero">
  <div class="hero-emoji">🎓</div>
  <div>
    <h1>Prediksi Ketepatan Waktu Mahasiswa</h1>
    <p>Klasifikasi dengan <b>Naive Bayes Kategorikal</b>. Edit data, ubah α, coba prediksi, dan tebak sendiri hasilnya!</p>
  </div>
</div>
""", unsafe_allow_html=True)

if ss.toast_msg:
    st.toast(ss.toast_msg)
    ss.toast_msg = None

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "✏️ Dataset", "📊 Frekuensi", "🎲 Prior & Likelihood",
    "🔮 Prediksi", "🧪 Simulator", "🎮 Tebak Dulu", "✅ Evaluasi"])

# ====================== TAB 1: DATASET (EDITABLE) ======================
with tab1:
    sec("✏️ Edit data langsung <span style='font-weight:400;font-size:.85rem;opacity:.7'>"
        "— ubah sel, tambah baris (+), atau hapus baris; model ikut berubah otomatis</span>")
    cfg = {c: st.column_config.SelectboxColumn(c, options=opsi[c], required=True)
           for c in ss.data.columns}
    edited = st.data_editor(ss.data, column_config=cfg, num_rows="dynamic",
                            use_container_width=True, hide_index=True, key=f"editor_{ss.ver}")
    df = edited.dropna().reset_index(drop=True)
    kelas = sorted(df[target_col].unique())

    kolom_kpi = st.columns(1 + min(len(kelas), 3))
    kolom_kpi[0].markdown(kpi("k1", "👥 Total Data", len(df)), unsafe_allow_html=True)
    for col, c in zip(kolom_kpi[1:], kelas[:3]):
        col.markdown(kpi(grad(c), f"{emo(c)} {c}", int((df[target_col] == c).sum())),
                     unsafe_allow_html=True)
    st.download_button("⬇️ Unduh data (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="dataset_mahasiswa.csv", mime="text/csv")

    if len(df) < 2 or len(kelas) < 2:
        st.warning("Data minimal harus punya 2 baris dan 2 kelas berbeda. "
                   "Tambahkan data atau klik Reset di sidebar.")
        st.stop()

kat = {f: sorted(df[f].unique()) for f in fitur_cols}
model = latih(df, kelas, kat, alpha)

# ====================== TAB 2: FREKUENSI ======================
with tab2:
    sec("Ringkasan Frekuensi Semua Fitur")
    ringkasan = []
    for fitur in fitur_cols:
        t = pd.crosstab(df[fitur], df[target_col]).reset_index()
        t.insert(0, "Fitur", fitur)
        t = t.rename(columns={fitur: "Kategori"})
        ringkasan.append(t)
    hasil_frekuensi = pd.concat(ringkasan, ignore_index=True)
    st.dataframe(hasil_frekuensi, use_container_width=True, hide_index=True)

    sec("Grafik per Fitur", 18)
    g1, g2 = st.columns([3, 1])
    fitur_grafik = g1.radio("Fitur", fitur_cols, horizontal=True, label_visibility="collapsed")
    mode_grafik = g2.radio("Tampilan", ["Jumlah", "Persen"], horizontal=True, label_visibility="collapsed")
    ct = pd.crosstab(df[fitur_grafik], df[target_col])
    if mode_grafik == "Persen":
        ct = ct.div(ct.sum(axis=1), axis=0) * 100
    st.bar_chart(ct, color=[warna(c) for c in ct.columns])

# ====================== TAB 3: PRIOR & LIKELIHOOD ======================
with tab3:
    sec("🎯 Probabilitas Prior &nbsp;P(Status)")
    kol = st.columns(len(kelas))
    for col, c in zip(kol, kelas):
        col.markdown(kpi(grad(c), f"{emo(c)} P({c})", f"{model['prior'][c]:.4f}",
                         f"{model['cnt'][c]} / {len(df)}"), unsafe_allow_html=True)

    sec(f"📐 Probabilitas Likelihood &nbsp;P(Fitur | Status) &nbsp;"
        f"<span style='font-weight:400;font-size:.85rem;opacity:.7'>α = {alpha}</span>", 22)
    pcfg = {c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.4f")
            for c in kelas}
    kol = st.columns(2)
    for i, f in enumerate(fitur_cols):
        with kol[i % 2]:
            st.markdown(f'<div class="card"><b>{ik(f)} {f}</b></div>', unsafe_allow_html=True)
            st.dataframe(model["lik"][f].round(4), use_container_width=True, column_config=pcfg)
            with st.expander("Lihat frekuensi"):
                st.dataframe(model["frek"][f], use_container_width=True)

# ====================== TAB 4: PREDIKSI ======================
with tab4:
    sec("🧑‍🎓 Kondisi Mahasiswa Baru")
    kol = st.columns(len(fitur_cols))
    kasus = {}
    for i, f in enumerate(fitur_cols):
        kasus[f] = kol[i].selectbox(f"{ik(f)} {f}", kat[f], key=f"in_{f}")

    skor, posterior, langkah = prediksi(model, kasus, kelas)
    total_skor = sum(skor.values())
    pred = max(posterior, key=posterior.get)

    st.markdown("<br>", unsafe_allow_html=True)
    kiri, kanan = st.columns([1, 1.3])
    with kiri:
        if total_skor == 0:
            st.error("Semua skor = 0 (ada kategori yang tidak pernah muncul di suatu kelas). "
                     "Naikkan α di sidebar, misalnya α = 1.")
        else:
            st.markdown(
                f'<div class="result" style="background:{grad(pred)}">'
                f'<div class="em">{emo(pred)}</div><div class="ttl">Hasil Prediksi</div>'
                f'<div class="big">{pred}</div>'
                f'<div class="pct">Keyakinan {posterior[pred]*100:.2f}%</div></div>',
                unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            st.button("💾 Simpan ke riwayat", on_click=simpan_riwayat,
                      args=(dict(kasus), f"{emo(pred)} {pred}", posterior[pred] * 100),
                      use_container_width=True)
    with kanan:
        sec("📊 Probabilitas Posterior")
        for c in kelas:
            pct = posterior[c] * 100
            st.markdown(
                f'<div class="pbar"><div class="plabel"><span>{emo(c)} {c}</span><b>{pct:.2f}%</b></div>'
                f'<div class="ptrack"><div class="pfill" style="width:{pct}%;background:{grad(c)}"></div></div></div>',
                unsafe_allow_html=True)

    # --- kontribusi fitur (khusus 2 kelas) ---
    if len(kelas) == 2 and total_skor > 0:
        a, b = kelas

        def baris(label, v):
            v = max(min(v, 3), -3)
            w = abs(v) / 3 * 100
            kiri_bar = f'<div style="width:{w}%;background:{grad(a)}"></div>' if v > 0 else ""
            kanan_bar = f'<div style="width:{w}%;background:{grad(b)}"></div>' if v < 0 else ""
            return (f'<div class="drow"><div class="dlab">{label}</div><div class="dtrack">'
                    f'<div class="dhalf l">{kiri_bar}</div><div class="dhalf">{kanan_bar}</div></div>'
                    f'<div class="dval">{v:+.2f}</div></div>')

        def lr(pa, pb):
            return math.log(max(pa, 1e-9) / max(pb, 1e-9))

        sec("⚖️ Faktor mana yang paling berpengaruh?", 22)
        isi = baris("🎯 Prior", lr(model["prior"][a], model["prior"][b]))
        for f in fitur_cols:
            isi += baris(f"{ik(f)} {f} = {kasus[f]}",
                         lr(model["lik"][f].loc[kasus[f], a], model["lik"][f].loc[kasus[f], b]))
        st.markdown(
            f'<div class="card"><div class="legend"><span>← mendorong ke {emo(a)} {a}</span>'
            f'<span>mendorong ke {emo(b)} {b} →</span></div>{isi}</div>', unsafe_allow_html=True)
        st.caption("Nilai = log(likelihood kelas kiri ÷ likelihood kelas kanan). Makin panjang batang, makin kuat pengaruhnya.")

    sec("🧮 Langkah Perhitungan", 18)
    for c in kelas:
        chips = '<span class="op">×</span>'.join(
            '<span class="chip ' + ("prior" if t == "prior" else "") + f'">{txt}</span>'
            for t, txt in langkah[c])
        st.markdown(
            f'<div class="card"><b>{emo(c)} {c}</b><br>{chips}'
            f'<span class="op">=</span><span class="res">{skor[c]:.6f}</span></div>',
            unsafe_allow_html=True)
    st.caption("Posterior = skor kelas ÷ jumlah skor semua kelas (normalisasi).")

    if ss.riwayat:
        sec("🕘 Riwayat Prediksi", 18)
        st.dataframe(pd.DataFrame(ss.riwayat), use_container_width=True, hide_index=True)
        st.button("🗑️ Hapus riwayat", on_click=hapus_riwayat)

# ====================== TAB 5: SIMULATOR ======================
with tab5:
    sec("🧪 Simulator Semua Kombinasi")
    st.caption("Filter kategori di bawah untuk melihat prediksi Naive Bayes pada semua kemungkinan skenario.")
    kol = st.columns(len(fitur_cols))
    filt = {f: kol[i].multiselect(f"{ik(f)} {f}", kat[f], default=kat[f], key=f"sim_{f}")
            for i, f in enumerate(fitur_cols)}

    baris_sim = []
    for kombinasi in itertools.product(*[kat[f] for f in fitur_cols]):
        k_ = dict(zip(fitur_cols, kombinasi))
        if any(k_[f] not in filt[f] for f in fitur_cols):
            continue
        skor_k, post_k, _ = prediksi(model, k_, kelas)
        if sum(skor_k.values()) == 0:
            baris_sim.append({**k_, "Prediksi": "❓ Skor 0", "Keyakinan (%)": 0.0})
        else:
            p_ = max(post_k, key=post_k.get)
            baris_sim.append({**k_, "Prediksi": f"{emo(p_)} {p_}", "Keyakinan (%)": post_k[p_] * 100})

    if not baris_sim:
        st.warning("Tidak ada kombinasi yang cocok dengan filter.")
    else:
        sim = pd.DataFrame(baris_sim)
        hitung = sim["Prediksi"].value_counts()
        kol = st.columns(1 + len(kelas))
        kol[0].markdown(kpi("k1", "🔢 Jumlah Skenario", len(sim)), unsafe_allow_html=True)
        for col, c in zip(kol[1:], kelas):
            col.markdown(kpi(grad(c), f"{emo(c)} Diprediksi {c}", int(hitung.get(f"{emo(c)} {c}", 0))),
                         unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(
            sim, use_container_width=True, hide_index=True,
            column_config={"Keyakinan (%)": st.column_config.ProgressColumn(
                "Keyakinan (%)", min_value=0, max_value=100, format="%.1f")})

# ====================== TAB 6: TEBAK DULU ======================
with tab6:
    sec("🎮 Tebak Dulu: Kamu vs Naive Bayes")
    st.caption("Lihat kondisi seorang mahasiswa dari data, tebak statusnya, lalu bandingkan dengan data asli dan prediksi model.")

    if ss.minta_baru or ss.skenario is None or any(f not in ss.skenario for f in fitur_cols):
        ss.skenario = df.sample(1).iloc[0].to_dict()
        ss.minta_baru = False
        ss.tebakan = None
        ss.dinilai = False
    sk = ss.skenario

    chips = "".join(f'<span class="chip big">{ik(f)} {f}: <b>{sk[f]}</b></span>' for f in fitur_cols)
    st.markdown(f'<div class="card"><b>🧑‍🎓 Mahasiswa misterius</b><br>{chips}</div>', unsafe_allow_html=True)

    st.markdown("**Menurutmu, dia...**")
    kol = st.columns(len(kelas))
    for col, c in zip(kol, kelas):
        col.button(f"{emo(c)} {c}", key=f"tb_{c}", on_click=tebak, args=(c,),
                   disabled=ss.tebakan is not None, use_container_width=True)

    if ss.tebakan is not None:
        asli = sk[target_col]
        pm, _ = label_prediksi(model, {f: sk[f] for f in fitur_cols}, kelas)
        if not ss.dinilai:
            ss.total += 1
            ss.benar += int(ss.tebakan == asli)
            ss.dinilai = True
            if ss.tebakan == asli:
                if animasi:
                    st.balloons()
                st.toast("Tebakanmu benar! 🎉")
            else:
                st.toast("Belum tepat, coba lagi! 💪")

        kol = st.columns(3)
        kol[0].markdown(kpi(grad(ss.tebakan), "🙋 Tebakanmu", ss.tebakan,
                            "✅ Benar" if ss.tebakan == asli else "❌ Salah"), unsafe_allow_html=True)
        kol[1].markdown(kpi(grad(asli), "📋 Data Asli", asli), unsafe_allow_html=True)
        kol[2].markdown(kpi(grad(pm), "🤖 Naive Bayes", pm,
                            "✅ Cocok dengan data" if pm == asli else "❌ Beda dari data"),
                        unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

    b1, b2 = st.columns(2)
    b1.button("➡️ Skenario berikutnya" if ss.tebakan is not None else "🎲 Ganti skenario",
              on_click=minta_baru, use_container_width=True)
    b2.button("🔄 Reset skor", on_click=reset_skor, use_container_width=True)

    persen_benar = ss.benar / ss.total * 100 if ss.total else 0
    st.markdown(f"**Skor kamu: {ss.benar} / {ss.total}** ({persen_benar:.0f}%)")
    st.progress(min(persen_benar / 100, 1.0))

# ====================== TAB 7: EVALUASI ======================
with tab7:
    baris_kasus = [{f: r[f] for f in fitur_cols} for _, r in df.iterrows()]
    pred_latih = [label_prediksi(model, k_, kelas)[0] for k_ in baris_kasus]
    pred_loo = []
    for i in range(len(df)):
        m_i = latih(df.drop(index=i), kelas, kat, alpha)
        pred_loo.append(label_prediksi(m_i, baris_kasus[i], kelas)[0])

    akurasi_latih = sum(a == b for a, b in zip(df[target_col], pred_latih)) / len(df) * 100
    akurasi_loo = sum(a == b for a, b in zip(df[target_col], pred_loo)) / len(df) * 100

    kol = st.columns(3)
    kol[0].markdown(kpi("k1", "🎯 Akurasi Data Latih", f"{akurasi_latih:.1f}%"), unsafe_allow_html=True)
    kol[1].markdown(kpi("k2", "🧪 Akurasi Leave-One-Out", f"{akurasi_loo:.1f}%"), unsafe_allow_html=True)
    kol[2].markdown(kpi("k3", "📦 Jumlah Data", len(df)), unsafe_allow_html=True)
    st.caption("Data latih bersifat optimistis (model menguji data yang sudah dilihat). "
               "Leave-One-Out menguji tiap data dengan model yang dilatih tanpa data itu, jadi lebih jujur.")

    metode = st.radio("Tampilkan detail untuk", ["Data latih", "Leave-One-Out"], horizontal=True)
    pilih = pred_latih if metode == "Data latih" else pred_loo
    ev = df.copy()
    ev["Prediksi"] = pilih
    ev["Hasil"] = ["✅ Benar" if a == b else "❌ Salah" for a, b in zip(ev[target_col], ev["Prediksi"])]

    sec(f"Confusion Matrix <span style='font-weight:400;font-size:.85rem;opacity:.7'>"
        f"(baris = aktual, kolom = prediksi · {metode})</span>", 10)
    cm = pd.crosstab(ev[target_col], ev["Prediksi"]).reindex(index=kelas, columns=kelas, fill_value=0)
    st.dataframe(cm, use_container_width=True)

    sec("Detail Prediksi per Data", 14)
    st.dataframe(ev, use_container_width=True, hide_index=True)
