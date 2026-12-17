import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

st.set_page_config(page_title="Deteksi Karhutla", page_icon="🔥")
st.title("🔥 Deteksi Api & Asap Karhutla")
st.caption("Alat bantu percobaan. Hasilnya bisa salah atau melewatkan kebakaran.")


@st.cache_resource
def muat_model():
    return YOLO("best.pt")


ambang = {
    "fire": st.sidebar.slider("Ambang api", 0.05, 0.90, 0.15, 0.05),
    "smoke": st.sidebar.slider("Ambang asap", 0.05, 0.90, 0.30, 0.05),
}
berkas = st.file_uploader("Unggah foto", type=["jpg", "jpeg", "png", "webp"])

if berkas:
    try:
        foto = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("Gambar tidak bisa dibaca. Simpan ulang sebagai JPG atau PNG.")
        st.stop()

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
