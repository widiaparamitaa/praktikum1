import pandas as pd
import streamlit as st

st.set_page_config(page_title="Naive Bayes - Ketepatan Waktu Mahasiswa", page_icon="📊", layout="wide")

st.title("📊 Naive Bayes: Prediksi Ketepatan Waktu Mahasiswa")
st.caption("Studi kasus praktikum (12 mahasiswa) - klasifikasi Status dengan Naive Bayes Kategorikal")

# 1. DataFrame sesuai studi kasus praktikum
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

# ---------------- Sidebar ----------------
st.sidebar.header("⚙️ Pengaturan")
alpha = st.sidebar.slider(
    "Laplace smoothing (α)", 0.0, 3.0, 0.0, 0.5,
    help="α = 0 berarti tanpa smoothing (perhitungan manual standar). "
         "α = 1 adalah Laplace smoothing."
)
st.sidebar.caption("Kalau ada kategori yang tidak pernah muncul di suatu kelas, "
                   "probabilitasnya jadi 0. Naikkan α untuk mengatasinya.")

# ---------------- Fungsi Naive Bayes ----------------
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
        teks = [f"P({c}) = {prior[c]:.4f}"]
        for f in fitur_cols:
            _, lik = tabel_likelihood(f)
            p = lik.loc[kasus[f], c]
            s *= p
            teks.append(f"P({kasus[f]}|{c}) = {p:.4f}")
        skor[c] = s
        langkah[c] = teks
    total = sum(skor.values())
    posterior = {c: (skor[c] / total if total > 0 else 0) for c in kelas}
    return skor, posterior, langkah

# ---------------- Tab ----------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📄 Dataset", "📈 Tabel Frekuensi", "🎲 Prior & Likelihood",
    "🔮 Prediksi", "✅ Evaluasi"
])

# ---- Tab 1: Dataset ----
with tab1:
    st.subheader("Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah data", len(df))
    c2.metric("Tepat Waktu", int((df[target_col] == "Tepat Waktu").sum()))
    c3.metric("Telat", int((df[target_col] == "Telat").sum()))
    st.dataframe(df, use_container_width=True)
    st.download_button("⬇️ Unduh data (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="dataset_mahasiswa.csv", mime="text/csv")

# ---- Tab 2: Tabel frekuensi ----
with tab2:
    st.subheader("Ringkasan Frekuensi Semua Fitur")
    ringkasan = []
    for fitur in fitur_cols:
        tabel = pd.crosstab(df[fitur], df[target_col]).reset_index()
        tabel.insert(0, 'Fitur', fitur)
        tabel = tabel.rename(columns={fitur: 'Kategori'})
        ringkasan.append(tabel)
    hasil_frekuensi = pd.concat(ringkasan, ignore_index=True)
    st.dataframe(hasil_frekuensi, use_container_width=True, hide_index=True)

    st.markdown("**Grafik per fitur**")
    fitur_grafik = st.selectbox("Pilih fitur", fitur_cols, key="grafik")
    st.bar_chart(pd.crosstab(df[fitur_grafik], df[target_col]))

# ---- Tab 3: Prior & Likelihood ----
with tab3:
    st.subheader("Probabilitas Prior  P(Status)")
    prior = hitung_prior()
    jumlah = df[target_col].value_counts().reindex(kelas)
    tabel_prior = pd.DataFrame({
        "Jumlah": jumlah,
        "Prior": prior.round(4),
        "Perhitungan": [f"{jumlah[c]}/{len(df)}" for c in kelas],
    })
    st.dataframe(tabel_prior, use_container_width=True)

    st.subheader("Probabilitas Likelihood  P(Fitur | Status)")
    st.caption(f"α saat ini = {alpha}. Setiap kolom dijumlahkan = 1.")
    cols = st.columns(2)
    for i, f in enumerate(fitur_cols):
        frek, lik = tabel_likelihood(f)
        with cols[i % 2]:
            st.markdown(f"**{f}**")
            gabung = pd.concat(
                {"Frekuensi": frek, "Likelihood": lik.round(4)}, axis=1)
            st.dataframe(gabung, use_container_width=True)

# ---- Tab 4: Prediksi ----
with tab4:
    st.subheader("Prediksi Data Baru")
    st.caption("Pilih kondisi mahasiswa, lalu lihat hasil Naive Bayes langkah demi langkah.")

    kolom = st.columns(4)
    kasus = {}
    for i, f in enumerate(fitur_cols):
        kasus[f] = kolom[i].selectbox(f, sorted(df[f].unique()), key=f"input_{f}")

    skor, posterior, langkah = prediksi(kasus)

    st.markdown("**Langkah perhitungan**")
    for c in kelas:
        st.code(" × ".join(langkah[c]) + f"\n= {skor[c]:.6f}", language="text")

    total = sum(skor.values())
    st.markdown("**Posterior (dinormalisasi)**")
    hasil = pd.DataFrame({
        "Skor (belum normalisasi)": pd.Series(skor).round(6),
        "Posterior": pd.Series(posterior).round(4),
        "Posterior (%)": (pd.Series(posterior) * 100).round(2),
    })
    st.dataframe(hasil, use_container_width=True)
    st.bar_chart(pd.Series(posterior, name="Posterior"))

    if total == 0:
        st.error("Semua skor = 0 (ada kategori yang tidak pernah muncul). "
                 "Naikkan α di sidebar, misalnya α = 1.")
    else:
        pred = max(posterior, key=posterior.get)
        st.success(f"Prediksi: **{pred}** ({posterior[pred]*100:.2f}%)")

# ---- Tab 5: Evaluasi ----
with tab5:
    st.subheader("Evaluasi pada Data Latih")
    st.caption("Model diuji pada 12 data yang sama dengan data latih, "
               "jadi akurasi ini bersifat optimistis.")
    prediksi_semua = []
    for _, baris in df.iterrows():
        _, post, _ = prediksi({f: baris[f] for f in fitur_cols})
        prediksi_semua.append(max(post, key=post.get))

    evaluasi = df.copy()
    evaluasi["Prediksi"] = prediksi_semua
    evaluasi["Benar?"] = evaluasi[target_col] == evaluasi["Prediksi"]

    akurasi = evaluasi["Benar?"].mean()
    st.metric("Akurasi", f"{akurasi*100:.2f}%",
              f"{int(evaluasi['Benar?'].sum())} dari {len(evaluasi)} benar")

    st.markdown("**Confusion matrix** (baris = aktual, kolom = prediksi)")
    cm = pd.crosstab(evaluasi[target_col], evaluasi["Prediksi"]).reindex(
        index=kelas, columns=kelas, fill_value=0)
    st.dataframe(cm, use_container_width=True)

    st.markdown("**Detail prediksi per data**")
    st.dataframe(evaluasi, use_container_width=True)
