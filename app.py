import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import penyaring

ROOT = Path(__file__).resolve().parent
UKURAN = 160   # harus sama dengan latih.py

# nama, ikon, warna langit (atas, bawah), saran
CUACA = {
    "cloudy":    ("Berawan", "☁️", "#4a5a70", "#6f829b", "Cuaca teduh. Bawa payung untuk berjaga-jaga."),
    "lightning": ("Petir", "⚡", "#1d1b4b", "#5b3f8c", "Berlindung di dalam ruangan, jauhi pohon dan tanah lapang."),
    "rain":      ("Hujan", "🌧️", "#123a5c", "#2b6f93", "Bawa payung atau jas hujan, hati-hati jalan licin."),
    "snow":      ("Salju", "❄️", "#3d6684", "#5f8fad", "Pakai pakaian hangat dan perhatikan jalan licin."),
    "sunrise":   ("Matahari Terbit", "🌅", "#8a2f4f", "#c25a24", "Waktu yang pas untuk memulai aktivitas luar ruangan."),
}

st.set_page_config(page_title="CuacaKita", page_icon="⛅", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;800&display=swap');
h1, h2, h3, .langit, .bar { font-family: 'Outfit', sans-serif; }
.block-container { max-width: 1050px; padding-top: 3rem; }
.langit { border-radius: 24px; padding: 28px 32px; color: #fff; margin-bottom: 20px; }
.langit .ikon { font-size: 72px; line-height: 1.1; }
.langit .nama { font-size: 42px; font-weight: 800; }
.langit p { margin: 4px 0 0; font-size: 17px; }
.bar { display: grid; grid-template-columns: 150px 1fr 60px; gap: 12px; align-items: center; margin: 10px 0; }
.jalur { background: rgba(128,128,128,.22); border-radius: 99px; height: 10px; overflow: hidden; }
.isi { height: 100%; border-radius: 99px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def muat():
    model = tf.keras.models.load_model(ROOT / "model" / "model_terbaik.keras")
    kelas = json.loads((ROOT / "model" / "kelas.json").read_text())
    return model, kelas

@st.cache_resource
def muat_penyaring():
    data = np.load(penyaring.BERKAS)
    return penyaring.ekstraktor(), data["acuan"].astype("float32"), float(data["ambang"])

with st.sidebar:
    st.header("Pilih foto")
    sumber = st.radio("Sumber foto", ["Unggah file", "Kamera"], horizontal=True)
    if sumber == "Unggah file":
        berkas = st.file_uploader("Foto cuaca", type=["jpg", "jpeg", "png", "webp"])
    else:
        berkas = st.camera_input("Ambil foto")
    st.caption("Paling cocok untuk foto luar ruangan dengan langit atau cuaca yang terlihat jelas.")

st.title("⛅ CuacaKita")
st.write("Kenali kondisi cuaca dari sebuah foto.")
tab_kenali, tab_model = st.tabs(["Kenali cuaca", "Tentang model"])

with tab_kenali:
    if not berkas:
        st.info("Unggah atau ambil foto lewat panel di samping untuk melihat hasilnya.")
        for kolom, (nama, ikon, atas, bawah, _) in zip(st.columns(5), CUACA.values()):
            kolom.markdown(
                f'<div class="langit" style="background:linear-gradient({atas},{bawah});text-align:center;padding:18px 6px">'
                f'<div style="font-size:40px">{ikon}</div><p>{nama}</p></div>', unsafe_allow_html=True)
    else:
        gambar = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
        x = tf.image.resize(np.array(gambar), (UKURAN, UKURAN))
        ekstraktor, acuan, ambang = muat_penyaring()
        v = penyaring.ciri(ekstraktor, x[tf.newaxis])
        if penyaring.skor(v, acuan)[0] < ambang:
            st.image(gambar, width=420)
            st.error("Bukan foto cuaca. Unggah foto berawan, petir, hujan, salju, atau matahari terbit.")
        else:
            model, kelas = muat()
            with st.spinner("Membaca langit..."):
                peluang = model.predict(x[tf.newaxis], verbose=0)[0]
            i = int(peluang.argmax())
            nama, ikon, atas, bawah, saran = CUACA[kelas[i]]

            kiri, kanan = st.columns(2, gap="large")
            kiri.image(gambar, use_container_width=True)
            with kanan:
                st.markdown(
                    f'<div class="langit" style="background:linear-gradient({atas},{bawah})">'
                    f'<div class="ikon">{ikon}</div><div class="nama">{nama}</div>'
                    f'<p>Keyakinan {peluang[i]:.1%}</p><p>{saran}</p></div>', unsafe_allow_html=True)
                if peluang[i] < 0.6:
                    st.warning("Model kurang yakin. Coba foto lain yang lebih jelas.")
                for j in np.argsort(peluang)[::-1]:
                    n, ik, a, b, _ = CUACA[kelas[j]]
                    st.markdown(
                        f'<div class="bar"><span>{ik} {n}</span><div class="jalur">'
                        f'<div class="isi" style="width:{peluang[j]*100:.1f}%;background:{b}"></div></div>'
                        f'<span>{peluang[j]:.1%}</span></div>', unsafe_allow_html=True)

with tab_model:
    st.write("Empat model dilatih dan diuji pada data uji yang sama: ANN, CNN, "
             "CNN dengan perbaikan, dan MobileNetV2 (transfer learning).")
    csv = ROOT / "hasil" / "perbandingan.csv"
    if csv.exists():
        st.dataframe(pd.read_csv(csv), hide_index=True, use_container_width=True)
    for gbr in sorted((ROOT / "hasil").glob("*.png")):
        with st.expander(gbr.stem.replace("_", " ")):
            st.image(str(gbr))
