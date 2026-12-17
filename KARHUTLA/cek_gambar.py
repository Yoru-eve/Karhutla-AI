#!/usr/bin/env python3
"""Tes model pada FOTO.  Pakai: python cek_gambar.py best.pt foto1.jpg foto2.jpg"""
import sys
from pathlib import Path
import cv2
from ultralytics import YOLO

AMBANG = {"fire": 0.15, "smoke": 0.30}   # sama dengan karhutla_camera.py
WARNA = {"fire": (0, 0, 255), "smoke": (255, 255, 0)}

if len(sys.argv) < 3:
    raise SystemExit(__doc__)
model = YOLO(sys.argv[1])
for path in sys.argv[2:]:
    r = model.predict(path, conf=min(AMBANG.values()), imgsz=640, verbose=False)[0]
    img, jumlah = r.orig_img.copy(), {"fire": 0, "smoke": 0}
    for b in r.boxes:
        nama, conf = model.names[int(b.cls)], float(b.conf)
        if conf < AMBANG[nama]:
            continue
        jumlah[nama] += 1
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        cv2.rectangle(img, (x1, y1), (x2, y2), WARNA[nama], 2)
        cv2.putText(img, f"{nama} {conf:.2f}", (x1 + 2, max(15, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, WARNA[nama], 2)
    hasil = f"hasil_{Path(path).stem}.jpg"
    cv2.imwrite(hasil, img)
    print(f"{path}: api={jumlah['fire']} asap={jumlah['smoke']} -> {hasil}")
