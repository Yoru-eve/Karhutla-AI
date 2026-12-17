#!/usr/bin/env python3
"""
Sensor KAMERA (YOLO) untuk agen karhutla.

Alur:  kamera -> YOLO (api/asap) -> konfirmasi temporal -> agen hibrida (karhutla_ai.py)
                                                       -> level peringatan + aksi

Persiapan:
    pip install ultralytics opencv-python numpy pandas scikit-learn joblib
    python karhutla_ai.py                 # sekali saja, menghasilkan karhutla_model.joblib
    python train_yolo.py --data D-Fire    # menghasilkan best.pt (model YOLO Anda)

Contoh:
    python karhutla_camera.py --model best.pt --source 0 --show              # webcam
    python karhutla_camera.py --model best.pt --source rtsp://user:pw@ip/stream --show
    python karhutla_camera.py --model best.pt --source video_uji.mp4 --show  # video uji

Data cuaca/tanah dibaca dari sensor.json (perbarui dari IoT/API BMKG Anda). Contoh isi:
    {"suhu": 33, "kelembapan": 48, "angin": 18, "hujan_24j": 0, "hari_tanpa_hujan": 9,
     "kelembapan_tanah": 0.15, "ndvi": 0.5, "gambut": 1, "hotspot": 0}
Jika file tidak ada, dipakai nilai bawaan cuaca aman/basah (agar kamera tetap bisa diuji).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

# ----------------------------------------------------------------------------
# 1. Konfirmasi temporal (murni Python -> mudah diuji tanpa kamera/YOLO)
# ----------------------------------------------------------------------------
@dataclass
class KonfirmasiVisual:
    """Api/asap dianggap NYATA hanya jika terdeteksi pada >= min_hits dari `window` frame
    terakhir. Ini menekan false positive satu-frame (kilatan lampu, pantulan, dsb)."""
    window: int = 10
    min_hits_api: int = 4
    min_hits_asap: int = 5
    conf_api: float = 0.15
    conf_asap: float = 0.30
    min_area_ratio: float = 0.0005     # abaikan kotak lebih kecil dari 0.05% frame (noise)
    _api: deque = field(default_factory=deque)
    _asap: deque = field(default_factory=deque)

    def __post_init__(self):
        self._api = deque(maxlen=self.window)
        self._asap = deque(maxlen=self.window)

    def perbarui(self, deteksi: list[tuple[str, float, tuple[int, int, int, int]]],
                 frame_wh: tuple[int, int]) -> dict:
        """deteksi: [(kelas 'api'|'asap', conf, (x1,y1,x2,y2)), ...] untuk SATU frame."""
        area_frame = frame_wh[0] * frame_wh[1]
        best = {"api": 0.0, "asap": 0.0}
        for kelas, conf, (x1, y1, x2, y2) in deteksi:
            if (x2 - x1) * (y2 - y1) < self.min_area_ratio * area_frame:
                continue
            ambang = self.conf_api if kelas == "api" else self.conf_asap
            if conf >= ambang:
                best[kelas] = max(best[kelas], conf)
        self._api.append(best["api"])
        self._asap.append(best["asap"])
        return self.status()

    def status(self) -> dict:
        hits_api = sum(c > 0 for c in self._api)
        hits_asap = sum(c > 0 for c in self._asap)
        return {
            "api": hits_api >= self.min_hits_api,
            "asap": hits_asap >= self.min_hits_asap,
            "api_conf": max(self._api, default=0.0),
            "asap_conf": max(self._asap, default=0.0),
        }


# ----------------------------------------------------------------------------
# 2. Detektor YOLO
# ----------------------------------------------------------------------------
def _petakan_kelas(nama: str) -> str | None:
    n = nama.lower()
    if "fire" in n or "api" in n or "flame" in n:
        return "api"
    if "smoke" in n or "asap" in n:
        return "asap"
    return None


class DetektorYOLO:
    def __init__(self, model_path: str, imgsz: int = 640, device: str | None = None,
                 konfirmasi: KonfirmasiVisual | None = None):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.imgsz, self.device = imgsz, device
        self.konfirmasi = konfirmasi or KonfirmasiVisual()
        # pemetaan indeks kelas dibaca dari model -> tidak bergantung urutan kelas
        self.peta = {i: _petakan_kelas(n) for i, n in self.model.names.items()}
        if "api" not in self.peta.values() or "asap" not in self.peta.values():
            raise SystemExit(f"Model harus punya kelas fire & smoke. Ditemukan: {self.model.names}")

    def proses(self, frame):
        """Mengembalikan (status_visual, daftar_deteksi_untuk_digambar)."""
        h, w = frame.shape[:2]
        batas = min(self.konfirmasi.conf_api, self.konfirmasi.conf_asap)
        hasil = self.model.predict(frame, imgsz=self.imgsz, conf=batas,
                                   device=self.device, verbose=False)[0]
        dets = []
        for b in hasil.boxes:
            kelas = self.peta.get(int(b.cls[0]))
            if kelas is None:
                continue
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            dets.append((kelas, float(b.conf[0]), (x1, y1, x2, y2)))
        return self.konfirmasi.perbarui(dets, (w, h)), dets


# ----------------------------------------------------------------------------
# 3. Sensor cuaca/tanah (ganti dengan IoT / API sesungguhnya)
# ----------------------------------------------------------------------------
# Bawaan = kondisi cuaca AMAN (basah), supaya saat sensor.json belum ada,
# keputusan hanya dipengaruhi oleh kamera. Jangan dipakai untuk operasi nyata.
BAWAAN = {"suhu": 27.0, "kelembapan": 88.0, "angin": 5.0, "hujan_24j": 8.0,
          "hari_tanpa_hujan": 0.0, "kelembapan_tanah": 0.7, "ndvi": 0.75,
          "gambut": 0, "hotspot": 0}


def baca_sensor(path: str = "sensor.json") -> dict:
    p = Path(path)
    if p.exists():
        try:
            return {**BAWAAN, **json.loads(p.read_text())}
        except (json.JSONDecodeError, OSError):
            pass
    return dict(BAWAAN)


# ----------------------------------------------------------------------------
# 4. Loop utama
# ----------------------------------------------------------------------------
WARNA_LEVEL = {"AMAN": (0, 170, 0), "WASPADA": (0, 220, 220),
               "SIAGA": (0, 140, 255), "AWAS": (0, 0, 255)}
WARNA_KELAS = {"api": (0, 0, 255), "asap": (180, 180, 180)}


def gambar(frame, dets, alert):
    import cv2
    for kelas, conf, (x1, y1, x2, y2) in dets:
        cv2.rectangle(frame, (x1, y1), (x2, y2), WARNA_KELAS[kelas], 2)
        cv2.putText(frame, f"{kelas} {conf:.2f}", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, WARNA_KELAS[kelas], 2)
    if alert:
        warna = WARNA_LEVEL[alert.level]
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), warna, -1)
        cv2.putText(frame, f"{alert.level}  P={alert.probabilitas:.2f}  | {alert.alasan[0][:70]}",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame


def main():
    ap = argparse.ArgumentParser(description="Deteksi karhutla via kamera + YOLO + agen hibrida")
    ap.add_argument("--model", required=True, help="bobot YOLO hasil training (best.pt)")
    ap.add_argument("--source", default="0", help="0=webcam, URL RTSP, atau file video")
    ap.add_argument("--lokasi", default="Kamera-1")
    ap.add_argument("--sensor", default="sensor.json")
    ap.add_argument("--device", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--skip", type=int, default=3, help="proses tiap N frame (hemat komputasi)")
    ap.add_argument("--interval", type=float, default=2.0, help="detik antar keputusan agen")
    ap.add_argument("--alert-dir", default="alerts", help="folder simpan bukti saat AWAS")
    ap.add_argument("--show", action="store_true", help="tampilkan jendela video (tekan q keluar)")
    a = ap.parse_args()

    import cv2
    from karhutla_ai import KarhutlaAgent, MODEL_PATH

    if not Path(MODEL_PATH).exists():
        raise SystemExit("karhutla_model.joblib belum ada. Jalankan dulu:  python karhutla_ai.py")
    agen = KarhutlaAgent.load()
    detektor = DetektorYOLO(a.model, a.imgsz, a.device)

    sumber = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(sumber)
    if not cap.isOpened():
        raise SystemExit(f"Tidak bisa membuka sumber video: {a.source}")

    Path(a.alert_dir).mkdir(exist_ok=True)
    n, gagal, terakhir, alert, dets, level_lama = 0, 0, 0.0, None, [], "AMAN"
    print("Berjalan... tekan Ctrl+C (atau 'q' pada jendela) untuk berhenti.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                gagal += 1
                if isinstance(sumber, str) and not Path(sumber).is_file() and gagal <= 10:
                    print("Stream putus, mencoba sambung ulang...")
                    time.sleep(2)
                    cap.release()
                    cap = cv2.VideoCapture(sumber)
                    continue
                print("Video selesai / sumber tidak tersedia.")
                break
            gagal, n = 0, n + 1

            if n % a.skip == 0:
                visual, dets = detektor.proses(frame)
                if time.time() - terakhir >= a.interval:
                    terakhir = time.time()
                    alert = agen.putuskan(a.lokasi, baca_sensor(a.sensor), visual)
                    if alert.level != level_lama:
                        print(f"[{time.strftime('%H:%M:%S')}] {a.lokasi}: {level_lama} -> {alert.level} "
                              f"(P={alert.probabilitas:.2f}) | {alert.alasan[0]}")
                        if alert.level == "AWAS":
                            cv2.imwrite(str(Path(a.alert_dir) / f"awas_{int(time.time())}.jpg"),
                                        gambar(frame.copy(), dets, alert))
                            for aksi in alert.aksi:
                                print("   AKSI:", aksi)
                        level_lama = alert.level

            if a.show:
                cv2.imshow("Karhutla AI", gambar(frame, dets, alert))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if a.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
