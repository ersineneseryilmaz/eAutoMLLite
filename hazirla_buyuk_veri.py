# -*- coding: utf-8 -*-
"""Büyük ölçekli doğrulama çalışması: aday veri kümelerini indirir / okur ve tek tip kurallarla hazırlar.

ÖN KAYITTAN (python -m benchmark.buyuk_veri lock) SONRA çalıştırılır. Betik veriye bakıp seçim yapmaz.
Her adaya önceden yazılmış dönüşüm uygulanır, analize hangilerinin gireceğine `buyuk_veri check` karar verir.

Kaynaklar:
  * UCI (otomatik indirme, certifi ile): diabetes130 (296), cdc_diabetes (891), support2 (880),
    yedekler thyroid_ann (102), sepsis_survival (827)
  * PhysioNet açık erişim (otomatik indirme): physionet2012 (set-a/b/c ve Outcomes dosyaları)
  * Elle indirilenler (buyuk_ham\\ klasörüne konur):
      covid_mexico   Kaggle "meirnizri/covid19-dataset"  -> Covid Data.csv
      einstein_covid Kaggle "einsteindata4u/covid19"       -> dataset.xlsx
      wids2020       PhysioNet WiDS Datathon 2020 (kayıt ve veri kullanım sözleşmesi gerekir) -> training_v2.csv

Kullanım (proje klasöründe):
  python -m pip install -U certifi openpyxl
  python hazirla_buyuk_veri.py
  python -m benchmark.buyuk_veri intake
  python -m benchmark.buyuk_veri check
"""
import glob
import io
import json
import os
import ssl
import tarfile
import urllib.request

import numpy as np
import pandas as pd

RAW = "buyuk_ham"
SPEC = "buyuk_veri_spec.json"
UCI_API = "https://archive.ics.uci.edu/api/dataset?id={}"
PHYSIONET = "https://physionet.org/files/challenge-2012/1.0.0/"


def _context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _get(url, timeout=300):
    request = urllib.request.Request(url, headers={"User-Agent": "eautomllite-buyuk-veri/1.0"})
    with urllib.request.urlopen(request, context=_context(), timeout=timeout) as response:
        return response.read()


def uci(uci_id):
    meta = json.loads(_get(UCI_API.format(uci_id)).decode("utf-8"))
    data = meta.get("data", meta)
    url = data.get("data_url")
    if not url:
        raise RuntimeError("UCI API veri dosyası adresi vermedi (data_url yok)")
    return pd.read_csv(io.BytesIO(_get(url)), low_memory=False)


def local(pattern):
    files = sorted(glob.glob(os.path.join(RAW, pattern)))
    if not files:
        raise FileNotFoundError(f"{RAW}\\{pattern} bulunamadı (elle indirilip bu klasöre konmalı)")
    path = files[0]
    return pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path, low_memory=False)


# ----------------------------------------------------------------------------- veri kümesine özel dönüşümler
def prep_diabetes130():
    """Hedef: 30 gün içinde yeniden yatış (readmitted == '<30'). Hastanın ilk yatışı tutulur, ölüm/hospis
    taburculukları çıkarılır (Strack vd., 2014). Kimlik sütunları çıkarılır."""
    f = uci(296)
    if "encounter_id" in f:
        f = f.sort_values("encounter_id")
    if "patient_nbr" in f:
        f = f.drop_duplicates("patient_nbr", keep="first")
    if "discharge_disposition_id" in f:
        f = f[~f["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
    f["readmit_30"] = (f["readmitted"].astype(str) == "<30").astype(int)
    f = f.replace("?", np.nan)
    return f, "readmit_30", ["readmitted", "encounter_id", "patient_nbr"], "Diyabetli hastalarda 30 gün içinde yeniden yatış"


def prep_cdc_diabetes():
    f = uci(891)
    return f, "Diabetes_binary", [c for c in ("ID", "Id", "id") if c in f.columns], "BRFSS 2014 anketiyle diyabet/prediyabet"


def prep_support2():
    """Hedef: hastane içi ölüm (hospdead). Sonuç ve izlem bilgisi taşıyan sütunlar ile SUPPORT modelinin ve
    hekimlerin sağkalım tahminleri çıkarılır."""
    f = uci(880)
    leak = ["death", "d.time", "slos", "sfdm2", "charges", "totcst", "totmcst", "surv2m", "surv6m", "prg2m",
            "prg6m", "dnr", "dnrday", "id"]
    return f, "hospdead", leak, "Ciddi hastalıkla yatan erişkinlerde hastane içi ölüm"


def prep_physionet2012():
    """Hedef: hastane içi ölüm. İlk 48 saatin zaman serilerinden değişken başına ilk, son, en küçük, en büyük,
    ortalama ve ölçüm sayısı çıkarılır. Outcomes dosyasındaki SAPS-I, SOFA, yatış süresi ve sağkalım çıkarılır."""
    os.makedirs(os.path.join(RAW, "physionet2012"), exist_ok=True)
    rows, outcomes = [], []
    for s in ("a", "b", "c"):
        try:
            tar_bytes = _get(PHYSIONET + f"set-{s}.tar.gz")
            out = pd.read_csv(io.BytesIO(_get(PHYSIONET + f"Outcomes-{s}.txt")))
        except Exception as exc:  # noqa: BLE001 - erişilemeyen set kaydedilir
            print(f"  physionet2012 set-{s}: indirilemedi ({type(exc).__name__}), atlandı")
            continue
        outcomes.append(out)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
            for member in tar.getmembers():
                if not member.name.endswith(".txt"):
                    continue
                ts = pd.read_csv(tar.extractfile(member))
                static = ts[ts["Time"] == "00:00"].drop_duplicates("Parameter", keep="last").set_index("Parameter")["Value"]
                rec = {k: static.get(k, np.nan) for k in ("RecordID", "Age", "Gender", "Height", "ICUType")}
                rec["Weight_admit"] = static.get("Weight", np.nan)
                dyn = ts[~ts["Parameter"].isin(["RecordID", "Age", "Gender", "Height", "ICUType"])].copy()
                dyn["Value"] = pd.to_numeric(dyn["Value"], errors="coerce")
                dyn.loc[dyn["Value"] < 0, "Value"] = np.nan  # -1 eksik değer kodu
                for p, g in dyn.dropna(subset=["Value"]).groupby("Parameter"):
                    v = g["Value"].to_numpy()
                    rec.update({f"{p}_first": v[0], f"{p}_last": v[-1], f"{p}_min": v.min(), f"{p}_max": v.max(),
                                f"{p}_mean": v.mean(), f"{p}_n": len(v)})
                rows.append(rec)
    if not rows:
        raise RuntimeError("PhysioNet 2012 setlerinin hiçbiri indirilemedi")
    f = pd.DataFrame(rows).merge(pd.concat(outcomes), on="RecordID", how="inner")
    for c in ("Gender", "Height", "Weight_admit", "Age"):
        f.loc[f[c] < 0, c] = np.nan
    leak = ["RecordID", "SAPS-I", "SOFA", "Length_of_stay", "Survival"]
    return f, "In-hospital_death", leak, "Yoğun bakım hastalarında hastane içi ölüm (ilk 48 saat)"


def prep_covid_mexico():
    """Hedef: ölüm (DATE_DIED 9999-99-99 değilse). Yatış sırasında oluşan entübasyon ve yoğun bakım bilgisi
    çıkarılır. 97/98/99 kodları eksik değerdir."""
    f = local("Covid*Data*.csv")
    f["death"] = (f["DATE_DIED"].astype(str) != "9999-99-99").astype(int)
    for c in f.columns:
        if c not in ("AGE", "DATE_DIED", "death"):
            f.loc[f[c].isin([97, 98, 99]), c] = np.nan
    return f, "death", ["DATE_DIED", "INTUBED", "ICU"], "Meksika COVID-19 kayıtlarında ölüm"


def prep_einstein_covid():
    """Hedef: SARS-CoV-2 test sonucu. Test sonrası oluşan servis/yoğun bakım yatış bilgileri ve kimlik çıkarılır."""
    f = local("dataset*.xlsx")
    target = "SARS-Cov-2 exam result"
    f[target] = (f[target].astype(str).str.lower() == "positive").astype(int)
    leak = [c for c in f.columns if c.startswith("Patient addmited")] + ["Patient ID"]
    return f, target, leak, "Acil serviste SARS-CoV-2 pozitifliği (Einstein)"


def prep_wids2020():
    """Hedef: hastane içi ölüm. Kimlikler ve APACHE IVa ölüm olasılıkları (hazır tahminler) çıkarılır."""
    f = local("training_v2*.csv")
    leak = ["encounter_id", "patient_id", "hospital_id", "icu_id", "apache_4a_hospital_death_prob",
            "apache_4a_icu_death_prob"]
    return f, "hospital_death", leak, "Yoğun bakım hastalarında hastane içi ölüm (GOSSIS)"


def prep_thyroid_ann():
    f = uci(102)
    target = next(c for c in f.columns if c.lower() in ("class", "diagnosis", "target"))
    return f, target, [], "Tiroit işlev bozukluğu (Garavan, ann sürümü)"


def prep_sepsis_survival():
    f = uci(827)
    return f, "hospital_outcome_1alive_0dead", [], "Sepsis yatışlarında hastane çıkışı sağkalım"


CANDIDATES = {  # ad: (hazırlama, rol, kaynak, aile)
    "diabetes130": (prep_diabetes130, "birincil", "UCI 296", "diabetes130_us"),
    "cdc_diabetes": (prep_cdc_diabetes, "birincil", "UCI 891", "brfss_2014"),
    "support2": (prep_support2, "birincil", "UCI 880", "support"),
    "physionet2012": (prep_physionet2012, "birincil", "PhysioNet challenge-2012 1.0.0", "mimic2_physionet2012"),
    "covid_mexico": (prep_covid_mexico, "birincil", "Kaggle meirnizri/covid19-dataset", "mexico_covid"),
    "einstein_covid": (prep_einstein_covid, "birincil", "Kaggle einsteindata4u/covid19", "einstein_covid"),
    "wids2020": (prep_wids2020, "birincil", "PhysioNet widsdatathon2020 1.0.0", "gossis_wids2020"),
    "thyroid_ann": (prep_thyroid_ann, "yedek-1", "UCI 102", "garavan_thyroid"),
    "sepsis_survival": (prep_sepsis_survival, "yedek-2", "UCI 827", "norway_sepsis"),
}


def main():
    os.makedirs(RAW, exist_ok=True)
    spec, report = {}, []
    for name, (fn, role, source, family) in CANDIDATES.items():
        try:
            frame, target, drop, note = fn()
        except Exception as exc:  # noqa: BLE001
            report.append(f"{name:16s} [{role}] HATA: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        path = os.path.join(RAW, f"{name}.csv")
        frame.to_csv(path, index=False)
        drop = sorted({c for c in drop if c in frame.columns and c != target})
        spec[name] = {"file": path, "target": target, "family": family, "role": role, "drop_columns": drop,
                      "source": source, "notes": f"{note}. Çıkarılan sütunlar: {', '.join(drop) or 'yok'}"}
        counts = frame[target].value_counts()
        report.append(f"{name:16s} [{role}] tamam: {len(frame)} satır, {frame.shape[1]} sütun, hedef '{target}' "
                      f"({len(counts)} sınıf, en küçük {counts.min()}), çıkarılan {len(drop)} sütun")
    with open(SPEC, "w", encoding="utf-8") as stream:
        json.dump(spec, stream, ensure_ascii=False, indent=2)
    print("\n".join(report))
    print(f"\n{len(spec)} aday {SPEC} dosyasına yazıldı.")


if __name__ == "__main__":
    main()
