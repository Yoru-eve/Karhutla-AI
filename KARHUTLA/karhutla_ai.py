#!/usr/bin/env python3
"""
Sistem AI Deteksi & Peringatan Dini Karhutla (Kebakaran Hutan dan Lahan)
=======================================================================
Pendekatan : Agen cerdas berbasis PEAS dengan otak HIBRIDA
             (Machine Learning + Sistem Pakar/Aturan + Konfirmasi Hotspot)

PEAS
----
Performance : recall tinggi (jangan sampai kebakaran terlewat), false alarm rendah,
              waktu peringatan dini, ROC-AUC / PR-AUC / F2-score
Environment : hutan & lahan gambut, cuaca dinamis, sebagian teramati (partially
              observable), stokastik, berubah terhadap waktu (dynamic)
Actuators   : notifikasi level peringatan, pengiriman tim patroli,
              aktivasi pembasahan gambut/water bombing, laporan ke BPBD/Manggala Agni
Sensors     : suhu, kelembapan, kecepatan angin, curah hujan, hari tanpa hujan,
              kelembapan tanah, NDVI (satelit), tipe lahan gambut, jumlah hotspot (FIRMS/LAPAN)

Cara pakai
----------
    pip install numpy pandas scikit-learn joblib
    python karhutla_ai.py                       # latih + evaluasi + demo agen
    python karhutla_ai.py predict --csv data.csv  # prediksi data nyata (kolom = FEATURES)
    python karhutla_ai.py train --csv data.csv    # latih ulang pakai data nyata
                                                  # (wajib ada kolom 'kebakaran' 0/1)

CATATAN: tanpa --csv, data yang dipakai adalah data SINTETIS untuk demo/pembelajaran.
Untuk hasil nyata, ganti dengan data historis (BMKG, NASA FIRMS, SiPongi KLHK, dsb).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, fbeta_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
MODEL_PATH = Path("karhutla_model.joblib")

FEATURES = [
    "suhu",             # °C
    "kelembapan",       # % RH
    "angin",            # km/jam
    "hujan_24j",        # mm
    "hari_tanpa_hujan", # hari
    "kelembapan_tanah", # 0..1
    "ndvi",             # 0..1 (rendah = vegetasi kering/stres)
    "gambut",           # 1 = lahan gambut
    "hotspot",          # jumlah titik panas satelit radius 5 km
]
TARGET = "kebakaran"

# ----------------------------------------------------------------------------
# 1. DATA (sintetis, untuk demo) -------------------------------------------------
# ----------------------------------------------------------------------------

def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate_synthetic_data(n: int = 8000, seed: int = SEED) -> pd.DataFrame:
    """Data sintetis dengan hubungan fisik yang masuk akal + noise sensor."""
    rng = np.random.default_rng(seed)
    suhu = rng.normal(31, 3.5, n)
    kelembapan = np.clip(100 - 2.3 * (suhu - 24) + rng.normal(0, 9, n), 25, 100)
    angin = rng.gamma(2.2, 4.0, n)
    hari_tanpa_hujan = np.clip(rng.exponential(7, n), 0, 60).round()
    hujan_24j = np.where(hari_tanpa_hujan < 1, rng.exponential(8, n), 0.0)
    kelembapan_tanah = np.clip(0.75 * np.exp(-hari_tanpa_hujan / 14) + rng.normal(0, 0.06, n), 0.02, 1)
    ndvi = np.clip(0.75 - 0.004 * hari_tanpa_hujan + rng.normal(0, 0.08, n), 0.15, 0.95)
    gambut = rng.binomial(1, 0.3, n)

    z = (0.20 * (suhu - 31) - 0.06 * (kelembapan - 70) + 0.07 * angin
         + 0.09 * hari_tanpa_hujan - 4.0 * kelembapan_tanah - 0.25 * hujan_24j
         - 1.5 * (ndvi - 0.6) + 0.9 * gambut + 1.0 + rng.normal(0, 0.6, n))
    kebakaran = rng.binomial(1, _sigmoid(z - 3.2))

    # Sensor satelit tidak sempurna: 70% terdeteksi bila ada api, 3% false positive
    deteksi = np.where(kebakaran == 1, rng.binomial(1, 0.70, n), rng.binomial(1, 0.03, n))
    hotspot = deteksi * (1 + rng.poisson(1.2, n))

    return pd.DataFrame({
        "suhu": suhu, "kelembapan": kelembapan, "angin": angin, "hujan_24j": hujan_24j,
        "hari_tanpa_hujan": hari_tanpa_hujan, "kelembapan_tanah": kelembapan_tanah,
        "ndvi": ndvi, "gambut": gambut, "hotspot": hotspot, TARGET: kebakaran,
    })


# ----------------------------------------------------------------------------
# 2. SISTEM PAKAR (aturan berbobot, bisa dijelaskan) ----------------------------
# ----------------------------------------------------------------------------
RULE_WEIGHTS = {
    "suhu tinggi": 0.15, "udara kering": 0.20, "angin kencang": 0.10,
    "lama tanpa hujan": 0.20, "tanah kering": 0.15, "tidak ada hujan": 0.10,
    "vegetasi kering": 0.05, "lahan gambut": 0.05,
}


def rule_components(df: pd.DataFrame) -> pd.DataFrame:
    clip = lambda s: np.clip(s, 0, 1)
    return pd.DataFrame({
        "suhu tinggi": clip((df.suhu - 26) / 12),
        "udara kering": clip((90 - df.kelembapan) / 50),
        "angin kencang": clip(df.angin / 30),
        "lama tanpa hujan": clip(df.hari_tanpa_hujan / 20),
        "tanah kering": 1 - clip(df.kelembapan_tanah),
        "tidak ada hujan": 1 - clip(df.hujan_24j / 10),
        "vegetasi kering": clip((0.8 - df.ndvi) / 0.5),
        "lahan gambut": df.gambut.astype(float),
    })


def rule_score(df: pd.DataFrame) -> np.ndarray:
    comp = rule_components(df)
    w = pd.Series(RULE_WEIGHTS)
    return (comp * w).sum(axis=1).to_numpy()


# ----------------------------------------------------------------------------
# 3. MODEL ML + HIBRIDA ----------------------------------------------------------
# ----------------------------------------------------------------------------
def build_model():
    """Deep neural network (3 hidden layer) untuk data cuaca & tanah."""
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32, 16), activation="relu", alpha=1e-2,
                      learning_rate_init=1e-3, batch_size=128, max_iter=500,
                      early_stopping=True, n_iter_no_change=20, random_state=SEED))


def stretch_rule(s: np.ndarray) -> np.ndarray:
    """Skala skor aturan ke rentang ~0..1 agar sebanding dengan probabilitas."""
    return np.clip((s - 0.25) / 0.5, 0, 1)


def hybrid_prob(p_ml: np.ndarray, rule: np.ndarray, hotspot: np.ndarray,
                w_ml: float = 0.8) -> np.ndarray:
    """Gabungan ML + aturan pakar, lalu dinaikkan bila satelit mengonfirmasi hotspot."""
    p = w_ml * p_ml + (1 - w_ml) * stretch_rule(rule)
    boost = np.where(hotspot >= 1, 0.15, 0.0)
    return np.clip(p + boost, 0, 1)


def best_threshold(y, p, beta: float = 2.0) -> float:
    """Pilih ambang yang memaksimalkan F-beta (beta=2 -> recall lebih penting)."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [fbeta_score(y, p >= t, beta=beta, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def report(name, y, p, thr):
    pred = p >= thr
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "Model": name, "ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred), "F2": fbeta_score(y, pred, beta=2),
        "Terlewat(FN)": fn, "FalseAlarm(FP)": fp, "thr": thr,
    }


def train(df: pd.DataFrame, verbose: bool = True) -> dict:
    X, y = df[FEATURES], df[TARGET].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # Out-of-fold supaya ambang dipilih tanpa "mengintip" data uji
    ml = build_model()
    p_oof = cross_val_predict(ml, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    h_oof = hybrid_prob(p_oof, rule_score(X_tr), X_tr.hotspot.to_numpy())
    thr_ml, thr_h = best_threshold(y_tr, p_oof), best_threshold(y_tr, h_oof)

    ml.fit(X_tr, y_tr)
    p_ml = ml.predict_proba(X_te)[:, 1]
    p_h = hybrid_prob(p_ml, rule_score(X_te), X_te.hotspot.to_numpy())

    # Pembanding (baseline)
    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    p_b_oof = cross_val_predict(base, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    thr_b = best_threshold(y_tr, p_b_oof)
    base.fit(X_tr, y_tr)
    p_b = base.predict_proba(X_te)[:, 1]
    r = rule_score(X_te)
    thr_r = best_threshold(y_tr, rule_score(X_tr))

    results = pd.DataFrame([
        report("Aturan pakar saja", y_te, r, thr_r),
        report("Logistic Regression", y_te, p_b, thr_b),
        report("Deep Neural Network", y_te, p_ml, thr_ml),
        report("HIBRIDA (DNN+Aturan+Hotspot)", y_te, p_h, thr_h),
    ]).set_index("Model")

    imp = permutation_importance(ml, X_te, y_te, scoring="average_precision",
                                 n_repeats=10, random_state=SEED)
    importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)

    if verbose:
        print("\n=== EVALUASI PADA DATA UJI (belum pernah dilihat model) ===")
        print(results.round(3).to_string())
        print("\n=== FITUR PALING BERPENGARUH (permutation importance) ===")
        print(importance.round(4).to_string())

    bundle = {"model": ml, "threshold": thr_h}
    joblib.dump(bundle, MODEL_PATH)
    if verbose:
        print(f"\nModel disimpan ke {MODEL_PATH.resolve()} (ambang hibrida = {thr_h:.2f})")
    return bundle


# ----------------------------------------------------------------------------
# 4. AGEN CERDAS (persepsi -> penalaran -> aksi) -------------------------------
# ----------------------------------------------------------------------------
ACTIONS = {
    "AMAN":     ["Pemantauan rutin"],
    "WASPADA":  ["Tingkatkan frekuensi pemantauan sensor",
                 "Kirim informasi cuaca kering ke desa rawan"],
    "SIAGA":    ["Kirim notifikasi ke BPBD & Manggala Agni",
                 "Siagakan tim patroli & embung/sekat kanal",
                 "Larang pembakaran lahan di wilayah ini"],
    "AWAS":     ["ALARM: kirim tim pemadam & patroli ke lokasi",
                 "Aktifkan pembasahan gambut / water bombing",
                 "Evakuasi dini & peringatan masyarakat sekitar",
                 "Lapor ke posko nasional (SiPongi)"],
}


@dataclass
class Alert:
    lokasi: str
    level: str
    probabilitas: float
    alasan: list[str]
    aksi: list[str]


@dataclass
class KarhutlaAgent:
    model: object
    threshold: float
    alpha: float = 0.6                       # penghalusan temporal (EMA)
    _memori: dict = field(default_factory=dict)  # state internal per lokasi

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "KarhutlaAgent":
        b = joblib.load(path)
        return cls(b["model"], b["threshold"])

    def _persepsi(self, reading: dict) -> pd.DataFrame:
        return pd.DataFrame([{f: reading[f] for f in FEATURES}])

    def _alasan(self, x: pd.DataFrame, k: int = 3) -> list[str]:
        comp = rule_components(x).iloc[0] * pd.Series(RULE_WEIGHTS)
        return [f"{n} (kontribusi {v:.2f})" for n, v in comp.nlargest(k).items()]

    def putuskan(self, lokasi: str, reading: dict, visual: dict | None = None) -> Alert:
        """visual (opsional, dari kamera YOLO): {"api": bool, "asap": bool,
        "api_conf": float, "asap_conf": float} -> hasil konfirmasi temporal."""
        x = self._persepsi(reading)
        p_now = float(hybrid_prob(self.model.predict_proba(x)[:, 1], rule_score(x),
                                  x.hotspot.to_numpy())[0])
        # Memori: kurangi alarm palsu akibat lonjakan sesaat, tapi jangan menunda hotspot
        prev = self._memori.get(lokasi, p_now)
        p = max(self.alpha * p_now + (1 - self.alpha) * prev, p_now if reading["hotspot"] >= 2 else 0)
        self._memori[lokasi] = p

        thr, hs = self.threshold, reading["hotspot"]
        if (hs >= 1 and p >= thr) or p >= min(0.9, thr * 2):
            level = "AWAS"
        elif p >= thr:
            level = "SIAGA"
        elif p >= 0.5 * thr:
            level = "WASPADA"
        else:
            level = "AMAN"
        alasan = self._alasan(x)
        if hs >= 1:
            alasan.insert(0, f"satelit mendeteksi {hs} hotspot di sekitar lokasi")

        # Fusi kamera: api terkonfirmasi = bukti langsung -> AWAS.
        # Asap terkonfirmasi = bukti pendukung -> naik minimal ke WASPADA/SIAGA.
        if visual:
            urutan = ["AMAN", "WASPADA", "SIAGA", "AWAS"]
            if visual.get("api"):
                level, p = "AWAS", max(p, 0.95)
                alasan.insert(0, f"kamera mengonfirmasi API (conf {visual.get('api_conf', 0):.2f})")
            elif visual.get("asap"):
                p = min(1.0, p + 0.15)
                minimal = "SIAGA" if p >= 0.5 * thr else "WASPADA"
                if urutan.index(level) < urutan.index(minimal):
                    level = minimal
                alasan.insert(0, f"kamera mengonfirmasi ASAP (conf {visual.get('asap_conf', 0):.2f})")
        return Alert(lokasi, level, p, alasan, ACTIONS[level])


# ----------------------------------------------------------------------------
# 5. DEMO SKENARIO 10 HARI -----------------------------------------------------
# ----------------------------------------------------------------------------
def demo(agent: KarhutlaAgent):
    print("\n=== DEMO AGEN: lahan gambut, 10 hari kemarau, api muncul hari ke-8 ===")
    rng = np.random.default_rng(7)
    for d in range(1, 11):
        reading = {
            "suhu": 29 + 0.7 * d + rng.normal(0, .4), "kelembapan": 80 - 4.5 * d + rng.normal(0, 2),
            "angin": 8 + 1.2 * d + rng.normal(0, 1), "hujan_24j": 0.0,
            "hari_tanpa_hujan": d, "kelembapan_tanah": max(0.05, 0.6 * np.exp(-d / 6)),
            "ndvi": 0.72 - 0.03 * d, "gambut": 1, "hotspot": 0 if d < 8 else 1 + (d - 8),
        }
        a = agent.putuskan("Pelalawan-Riau", reading)
        print(f"Hari {d:>2} | {a.level:<8} | P={a.probabilitas:.2f} | {a.alasan[0]}")
    print("\nAksi untuk status terakhir:")
    for s in a.aksi:
        print("  -", s)


def predict_csv(path: str):
    agent = KarhutlaAgent.load()
    df = pd.read_csv(path)
    out = []
    for i, row in df.iterrows():
        a = agent.putuskan(str(row.get("lokasi", f"baris-{i}")), row.to_dict())
        out.append({"lokasi": a.lokasi, "level": a.level, "probabilitas": round(a.probabilitas, 3),
                    "alasan_utama": a.alasan[0]})
    res = pd.DataFrame(out)
    res.to_csv("hasil_prediksi.csv", index=False)
    print(res.to_string(index=False))
    print("\nTersimpan: hasil_prediksi.csv")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="AI deteksi dini karhutla")
    ap.add_argument("mode", nargs="?", default="all", choices=["all", "train", "demo", "predict"])
    ap.add_argument("--csv", help="data nyata (train: butuh kolom 'kebakaran'; predict: kolom FEATURES)")
    a = ap.parse_args()

    if a.mode == "predict":
        return predict_csv(a.csv)
    if a.mode in ("all", "train"):
        df = pd.read_csv(a.csv) if a.csv else generate_synthetic_data()
        print(f"Data: {len(df)} baris | proporsi kebakaran: {df[TARGET].mean():.1%}"
              + ("" if a.csv else "  (SINTETIS)"))
        train(df)
    if a.mode in ("all", "demo"):
        demo(KarhutlaAgent.load())


if __name__ == "__main__":
    main()
