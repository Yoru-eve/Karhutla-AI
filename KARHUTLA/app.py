from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

import karhutla_ai as ai

st.set_page_config(page_title="Karhutla AI", page_icon="🔥", layout="wide")
st.title("Karhutla AI — Fire & Smoke Early Detection System")
st.caption("Alat percobaan. Model cuaca dilatih dengan data sintetis; hasil bisa salah.")


@st.cache_resource
def muat_model():
    berkas_model = Path(__file__).with_name("best.pt")
    if not berkas_model.exists():
        st.error(f"best.pt tidak ada. Unggah ke folder {berkas_model.parent.name} di GitHub.")
        st.stop()
    return YOLO(str(berkas_model))


@st.cache_resource(show_spinner="Melatih model cuaca (sekali saja)...")
def muat_model_cuaca():
    return ai.train(ai.generate_synthetic_data(), verbose=False)


tab_foto, tab_cuaca = st.tabs(["Camera & Image Detection (YOLO)", "Weather Fire-Risk Prediction"])

with tab_foto:
    ambang = {
        "fire": st.slider("Ambang api", 0.05, 0.90, 0.15, 0.05),
        "smoke": st.slider("Ambang asap", 0.05, 0.90, 0.30, 0.05),
    }
    sumber = st.radio("Sumber gambar", ["Unggah foto", "Kamera"], horizontal=True)
    if sumber == "Kamera":
        berkas = st.camera_input("Ambil foto")
    else:
        berkas = st.file_uploader("Unggah foto", type=["jpg", "jpeg", "png", "webp"])

    if berkas:
        try:
            foto = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
        except (UnidentifiedImageError, OSError):
            st.error("Gambar tidak bisa dibaca. Simpan ulang sebagai JPG atau PNG.")
            foto = None

    if berkas and foto:
        model = muat_model()
        img = cv2.cvtColor(np.array(foto), cv2.COLOR_RGB2BGR)
        r = model.predict(img, conf=min(ambang.values()), imgsz=640, verbose=False)[0]
        jumlah = {"fire": 0, "smoke": 0}
        tebal = max(2, img.shape[1] // 400)
        for b in r.boxes:
            nama, conf = model.names[int(b.cls)], float(b.conf)
            if conf < ambang[nama]:
                continue
            jumlah[nama] += 1
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            warna = (0, 0, 255) if nama == "fire" else (255, 255, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), warna, tebal)
            cv2.putText(img, f"{nama} {conf:.2f}", (x1 + 3, max(20, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3 * tebal, warna, max(1, tebal // 2))

        kiri, kanan = st.columns(2)
        kiri.metric("Kotak api", jumlah["fire"])
        kanan.metric("Kotak asap", jumlah["smoke"])
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if not any(jumlah.values()):
            st.info("Tidak ada deteksi di atas ambang. Ini belum tentu berarti aman.")

with tab_cuaca:
    st.subheader("Weather-Based Fire Risk Assessment")
    st.write("Enter current weather sensor readings:")
    # nama: (bawaan, min, maks, langkah)
    isian = {
        "suhu": (31.0, 10.0, 50.0, 0.5),
        "kelembapan": (70.0, 0.0, 100.0, 1.0),
        "angin": (10.0, 0.0, 100.0, 0.5),
        "hujan_24j": (0.0, 0.0, 500.0, 1.0),
        "hari_tanpa_hujan": (5, 0, 60, 1),
        "kelembapan_tanah": (0.40, 0.0, 1.0, 0.01),
        "ndvi": (0.60, 0.0, 1.0, 0.01),
        "gambut": (0, 0, 1, 1),
        "hotspot": (0, 0, 50, 1),
    }
    bantuan = {"kelembapan_tanah": "Skala 0-1. Contoh: 14% ditulis 0.14",
               "gambut": "1 = lahan gambut, 0 = bukan"}
    kolom = st.columns(2)
    data = {}
    for i, (nama, (awal, lo, hi, step)) in enumerate(isian.items()):
        data[nama] = kolom[i % 2].number_input(nama, lo, hi, awal, step, help=bantuan.get(nama))

    if st.button("Predict Fire Risk"):
        b = muat_model_cuaca()
        hasil = ai.KarhutlaAgent(b["model"], b["threshold"]).putuskan("web", data)
        tampil = {"AMAN": st.success, "WASPADA": st.info, "SIAGA": st.warning, "AWAS": st.error}
        tampil[hasil.level](f"Level: {hasil.level} | Skor risiko: {hasil.probabilitas:.2%}")
        st.write("Faktor utama:", ", ".join(hasil.alasan))
        st.write("Saran aksi:")
        for aksi in hasil.aksi:
            st.write("-", aksi)
