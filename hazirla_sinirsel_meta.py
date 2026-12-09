# -*- coding: utf-8 -*-
"""Sinirsel meta-öğrenme çok merkezli tekrar çalışması: kaynak ve hedef merkezleri ortak şemaya dönüştürür.

ÖN KAYITTAN (python -m benchmark.sinirsel_meta_onkayit lock) SONRA çalıştırılır. Betik yalnızca önceden yazılmış
eşlemeleri uygular. Hedef sütununa bakarak hiçbir karar vermez, analize girecek merkezleri 'check' adımı belirler.

Aileler:
  A. Kalp hastalığı (ortak 11 öznitelik)
     Kaynaklar: UCI Heart Disease'in dört merkezi (Cleveland, Macaristan, İsviçre, Long Beach VA), Bölüm 4.16 ile aynı dosya.
     Hedef A1: Hindistan kohortu (Doppala & Bhattacharyya, 2021), tam şema.
     Hedef A2: Z-Alizadeh Sani (İran, UCI 412), kısmi şema (7 öznitelik, önceden yazılmış eşleme).
  B. Yoğun bakım (WiDS 2020 / GOSSIS): her hastane bir merkezdir, önceden sabitlenen 36 öznitelik.

Dosyalar (proje klasöründe):
  heart_statlog_cleveland_hungary_final.csv    (Bölüm 4.16'daki birleşik UCI dosyası)
  Cardiovascular_Disease_Dataset.csv            (Mendeley Data, doi:10.17632/dzz48mvjht.1)
  buyuk_ham/training_v2.csv                     (PhysioNet WiDS Datathon 2020, büyük veri çalışmasında indirildi)
  Z-Alizadeh Sani                               (UCI API ile otomatik indirilir; olmazsa sinirsel_ham/z_alizadeh_sani.csv)

Kullanım:
  python hazirla_sinirsel_meta.py --uci heart_statlog_cleveland_hungary_final.csv \
      --hindistan Cardiovascular_Disease_Dataset.csv --wids buyuk_ham/training_v2.csv
"""
import argparse
import io
import json
import os
import re
import ssl
import urllib.request

import numpy as np
import pandas as pd

OUT = "sinirsel_ham"
SPEC = "sinirsel_meta_spec.json"
FEATURES = ["age", "sex", "chest pain type", "resting bp s", "cholesterol", "fasting blood sugar",
            "resting ecg", "max heart rate", "exercise angina", "oldpeak", "ST slope"]
ZERO_IS_MISSING = ["cholesterol", "resting bp s"]
UCI_BLOCKS = {"Macaristan": (0, 294), "İsviçre": (294, 417), "VA": (417, 617), "Cleveland": (887, 1190)}
WIDS_FEATURES = [
    "age", "bmi", "gender", "elective_surgery", "apache_post_operative", "ventilated_apache", "intubated_apache",
    "arf_apache", "gcs_eyes_apache", "gcs_motor_apache", "gcs_verbal_apache", "heart_rate_apache", "map_apache",
    "resprate_apache", "temp_apache", "bun_apache", "creatinine_apache", "glucose_apache", "sodium_apache",
    "wbc_apache", "hematocrit_apache", "d1_spo2_min", "d1_sysbp_min", "d1_heartrate_max", "d1_lactate_max",
    "d1_platelets_min", "d1_potassium_max", "d1_hco3_min", "aids", "cirrhosis", "diabetes_mellitus",
    "hepatic_failure", "immunosuppression", "leukemia", "lymphoma", "solid_tumor_with_metastasis"]


def _context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "eautomllite-sinirsel/1.0"})
    with urllib.request.urlopen(req, context=_context(), timeout=300) as r:
        return r.read()


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _col(frame, *names):
    """Sütunu büyük/küçük harf, boşluk ve tireden bağımsız bulur. Yoksa None."""
    table = {_norm(c): c for c in frame.columns}
    for n in names:
        if _norm(n) in table:
            return table[_norm(n)]
    return None


def _yes(series):
    s = series.astype(str).str.strip().str.lower()
    return s.isin(["y", "yes", "1", "true", "evet"]).astype(float).where(series.notna())


def zero_missing(frame):
    for c in ZERO_IS_MISSING:
        if c in frame:
            frame.loc[frame[c] == 0, c] = np.nan
    return frame


# ----------------------------------------------------------------------------- A. kalp hastalığı
def uci_sources(path):
    """Bölüm 4.16 ile aynı bloklar. Statlog (Cleveland'ın alt kümesi) alınmaz."""
    frame = pd.read_csv(path)
    out = {}
    for name, (a, b) in UCI_BLOCKS.items():
        part = frame.iloc[a:b][FEATURES + ["target"]].copy()
        out[name] = zero_missing(part)
    return out


def india(path):
    """Doppala & Bhattacharyya (2021). Sütun adları UCI şemasına eşlenir. Kategorik kodlar destek kümesiyle
    standartlaştırıldığı için sabit kaydırma (0–3 ve 1–4) sonucu değiştirmez, yalnızca anlamsal sıra önemlidir."""
    f = pd.read_csv(path)
    mapping = {"age": "age", "gender": "sex", "chestpain": "chest pain type", "restingBP": "resting bp s",
               "serumcholestrol": "cholesterol", "fastingbloodsugar": "fasting blood sugar",
               "restingrelectro": "resting ecg", "maxheartrate": "max heart rate", "exerciseangia": "exercise angina",
               "oldpeak": "oldpeak", "slope": "ST slope", "target": "target"}
    cols = {_col(f, k): v for k, v in mapping.items()}
    missing = [v for k, v in cols.items() if k is None]
    if missing:
        raise RuntimeError(f"Hindistan dosyasında beklenen sütunlar yok: {missing}")
    out = f[list(cols)].rename(columns=cols)
    return zero_missing(out), FEATURES, []


def zalizadeh(local=None):
    """Z-Alizadeh Sani (UCI 412). Önceden yazılmış eşleme (7 öznitelik). Kolesterol, en yüksek kalp hızı, oldpeak
    ve ST eğimi bu veride yoktur. Eşlenemeyen öznitelik alt şemadan çıkarılır ve raporlanır."""
    if local and os.path.exists(local):
        f = pd.read_csv(local)
    else:
        meta = json.loads(_get("https://archive.ics.uci.edu/api/dataset?id=412").decode("utf-8"))
        url = meta.get("data", meta).get("data_url")
        if not url:
            raise RuntimeError("UCI API veri adresi vermedi. Dosyayı sinirsel_ham/z_alizadeh_sani.csv olarak koyun.")
        raw = _get(url)
        f = pd.read_excel(io.BytesIO(raw)) if raw[:2] == b"PK" else pd.read_csv(io.BytesIO(raw))
    out, notes = pd.DataFrame(index=f.index), []
    c = _col(f, "Age")
    out["age"] = pd.to_numeric(f[c], errors="coerce") if c else np.nan
    c = _col(f, "Sex")
    out["sex"] = f[c].astype(str).str.strip().str.lower().str.startswith("m").astype(float) if c else np.nan
    typ, aty, non = _col(f, "Typical Chest Pain"), _col(f, "Atypical"), _col(f, "Nonanginal", "Nonanginal CP")
    if typ and aty and non:
        t = pd.to_numeric(f[typ], errors="coerce").fillna(_yes(f[typ]))
        out["chest pain type"] = np.select([t == 1, _yes(f[aty]) == 1, _yes(f[non]) == 1], [1, 2, 3], default=4)
    else:
        notes.append("göğüs ağrısı türü eşlenemedi")
    c = _col(f, "BP")
    out["resting bp s"] = pd.to_numeric(f[c], errors="coerce") if c else np.nan
    c = _col(f, "FBS")
    out["fasting blood sugar"] = (pd.to_numeric(f[c], errors="coerce") > 120).astype(float) if c else np.nan
    lvh, ste, std, tin = _col(f, "LVH"), _col(f, "St Elevation"), _col(f, "St Depression"), _col(f, "Tinversion", "T inversion")
    if lvh and ste and std and tin:
        stt = (_yes(f[ste]) == 1) | (_yes(f[std]) == 1) | (_yes(f[tin]) == 1)
        out["resting ecg"] = np.select([_yes(f[lvh]) == 1, stt], [2, 1], default=0)
    else:
        notes.append("istirahat EKG'si eşlenemedi")
    c = _col(f, "Exertional CP")
    out["exercise angina"] = _yes(f[c]) if c else np.nan
    c = _col(f, "Cath")
    if c is None:
        raise RuntimeError("Z-Alizadeh Sani hedef sütunu (Cath) bulunamadı")
    out["target"] = f[c].astype(str).str.strip().str.lower().str.startswith("cad").astype(int)
    feats = [x for x in ["age", "sex", "chest pain type", "resting bp s", "fasting blood sugar", "resting ecg",
                         "exercise angina"] if x in out and out[x].notna().any()]
    notes += [f"{x} eşlenemedi" for x in ["age", "sex", "resting bp s", "fasting blood sugar", "exercise angina"]
              if x not in feats and f"{x} eşlenemedi" not in notes]
    return zero_missing(out[feats + ["target"]]), feats, notes


# ----------------------------------------------------------------------------- B. WiDS 2020 hastaneleri
def wids(path):
    f = pd.read_csv(path, low_memory=False)
    present = [c for c in WIDS_FEATURES if c in f.columns]
    missing = [c for c in WIDS_FEATURES if c not in f.columns]
    out = f[present + ["hospital_id", "hospital_death"]].copy()
    if "gender" in out:
        out["gender"] = out["gender"].map({"M": 1.0, "F": 0.0})
    for c in present:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["hospital_death", "hospital_id"])
    out = out.rename(columns={"hospital_death": "target"})
    out["target"] = out["target"].astype(int)
    out["hospital_id"] = out["hospital_id"].astype(int)
    return out, present, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uci", default="heart_statlog_cleveland_hungary_final.csv")
    ap.add_argument("--hindistan", default="Cardiovascular_Disease_Dataset.csv")
    ap.add_argument("--zalizadeh", default=os.path.join(OUT, "z_alizadeh_sani.csv"))
    ap.add_argument("--wids", default=os.path.join("buyuk_ham", "training_v2.csv"))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    spec, report = {"kalp_kaynaklar": {}, "kalp_hedefler": {}, "wids": {}}, []
    for name, part in uci_sources(a.uci).items():
        path = os.path.join(OUT, f"kaynak_{_norm(name)}.csv")
        part.to_csv(path, index=False)
        spec["kalp_kaynaklar"][name] = {"file": path, "features": FEATURES}
        report.append(f"kaynak {name:12s} {len(part)} satır")
    for key, fn, args in [("hindistan", india, (a.hindistan,)), ("zalizadeh", zalizadeh, (a.zalizadeh,))]:
        try:
            frame, feats, notes = fn(*args)
        except Exception as exc:  # noqa: BLE001 - indirilemeyen/eşlenemeyen aday raporlanır
            report.append(f"hedef  {key:12s} HATA: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        path = os.path.join(OUT, f"hedef_{key}.csv")
        frame.to_csv(path, index=False)
        spec["kalp_hedefler"][key] = {"file": path, "features": feats, "notes": notes}
        report.append(f"hedef  {key:12s} {len(frame)} satır, {len(feats)} öznitelik" + (f" ({'; '.join(notes)})" if notes else ""))
    try:
        frame, present, missing = wids(a.wids)
        path = os.path.join(OUT, "wids_hastaneler.csv")
        frame.to_csv(path, index=False)
        spec["wids"] = {"file": path, "features": present, "missing_features": missing}
        report.append(f"wids   {frame['hospital_id'].nunique()} hastane, {len(frame)} satır, {len(present)} öznitelik"
                      + (f", eksik: {missing}" if missing else ""))
    except Exception as exc:  # noqa: BLE001
        report.append(f"wids   HATA: {type(exc).__name__}: {str(exc)[:200]}")
    with open(SPEC, "w", encoding="utf-8") as s:
        json.dump(spec, s, ensure_ascii=False, indent=2)
    print("\n".join(report))
    print(f"\n{SPEC} yazıldı. Sonraki adım: python -m benchmark.sinirsel_meta_onkayit check")


if __name__ == "__main__":
    main()
