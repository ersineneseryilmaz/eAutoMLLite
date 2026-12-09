"""Tez deneyi veri kümesi kaydı ve hazırlama.

Her veri kümesi için: dosya, okuma ayarları, hedef, çıkarılan sütunlar, aile (meta-öğrenmede
birbirine sızabilecek veri kümelerini aynı aileye koyar), grup sütunu (aynı kişiden birden
çok kayıt) ve kopya satır politikası tanımlıdır. Yapılan HER düzeltme `notes` alanına ve
hazırlık raporuna yazılır; tezde yöntem bölümüne aynen aktarılabilir.

Kullanım:
    python -m benchmark.datasets --raw-dir VERI_KLASORU --out-dir benchmark_data
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ILPD_COLUMNS = ["age", "gender", "total_bilirubin", "direct_bilirubin", "alkphos", "sgpt", "sgot",
                "total_proteins", "albumin", "ag_ratio", "selector"]


def _strip_strings(frame):
    frame = frame.copy()
    for column in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = frame[column].astype("string").str.strip().astype(object).where(frame[column].notna())
    return frame


# ----------------------------- veri kümesine özel düzeltmeler -----------------------------
def fix_diabetes(frame, log):
    columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    zeros = int((frame[columns] == 0).sum().sum())
    frame[columns] = frame[columns].replace(0, np.nan)
    log.append(f"Fizyolojik olarak imkânsız 0 değerleri ({zeros} hücre; {', '.join(columns)}) eksik değer yapıldı.")
    return frame


def fix_sleep(frame, log):
    pressure = frame["Blood Pressure"].astype(str).str.split("/", expand=True)
    frame["Systolic BP"] = pd.to_numeric(pressure[0], errors="coerce")
    frame["Diastolic BP"] = pd.to_numeric(pressure[1], errors="coerce")
    frame = frame.drop(columns=["Blood Pressure"])
    frame["BMI Category"] = frame["BMI Category"].replace({"Normal Weight": "Normal"})
    log.append("'None' hedef değeri eksik değil, 'bozukluk yok' sınıfı olarak okundu (pandas varsayılanı "
               "bunu NaN yapıp 219 satırı silerdi). Kan basıncı sistolik/diyastolik olarak ayrıldı; "
               "'Normal Weight' → 'Normal'.")
    return frame


def fix_student(frame, log):
    frame["Your current year of Study"] = frame["Your current year of Study"].str.casefold()
    log.append("Zaman damgası çıkarıldı; 'Year 1'/'year 1' gibi yazım farkları birleştirildi.")
    return frame


def parkinsons_groups(frame):
    return frame["name"].str.rsplit("_", n=1).str[0]


# ------------------------------------- kayıt --------------------------------------------
DATASETS = [
    {"name": "breast_cancer", "file": "breast.csv", "target": "diagnosis", "family": "breast_cancer",
     "notes": "Temiz WDBC sürümü (569 satır) kullanıldı; önceki breast-cancer.csv dosyası bozuktu."},
    {"name": "cardiovascular", "file": "Cardiovascular_Disease_Dataset.csv", "target": "target",
     "family": "cardiovascular_india"},
    {"name": "fetal_iugr", "file": "Fetal_Heart_Rate_Features_of_Healthy_and_Late_IUGR_Fetuses.xlsx",
     "target": "Clinical Diagnosis", "family": "fetal_iugr"},
    {"name": "ilpd", "file": "Indian_Liver_Patient_Dataset__ILPD_.csv",
     "read": {"header": None, "skiprows": 1, "names": ILPD_COLUMNS}, "target": "selector", "family": "ilpd",
     "notes": "Başlık satırı veriyle kaymıştı (10 ad, 11 sütun; 'Alkphos' adı aslında sınıf etiketini "
              "taşıyordu). Standart ILPD sütun adlarıyla yeniden okundu; hedef 'selector' (1=hasta, 2=değil)."},
    {"name": "student_depression", "file": "Student_Mental_health.csv", "target": "Do you have Depression?",
     "drop": ["Timestamp"], "fix": fix_student, "family": "student_mental",
     "notes": "Küçük örneklem (101); düşük Scout oranlarında iç CV mümkün olmayabilir."},
    {"name": "thyroid_recurrence", "file": "Thyroid_Diff.csv", "target": "Recurred", "drop": ["Response"],
     "family": "thyroid_diff",
     "notes": "'Response' tedavi sonrası yanıttır ve nüksle neredeyse belirleyici ilişkili "
              "(Excellent: 207/208 nüks yok; Structural Incomplete: 89/91 nüks). Tavana vuran ve tahmin anında "
              "bulunmayan bilgi olduğu için çıkarıldı (--keep-leaky ile korunabilir)."},
    {"name": "diabetes", "file": "diabetes.csv", "target": "Outcome", "fix": fix_diabetes, "family": "pima"},
    {"name": "heart_cleveland", "file": "heart.csv", "target": "target", "family": "uci_heart",
     "notes": "heart_statlog_combined ile aynı aile (Cleveland kayıtlarını içerir); meta-öğrenmede birbirinin "
              "kaynağı olamaz."},
    {"name": "heart_failure", "file": "heart_failure_clinical_records_dataset.csv", "target": "DEATH_EVENT",
     "drop": ["time"], "family": "heart_failure",
     "notes": "'time' takip süresidir; ölüm takibi sonlandırdığı için sonuçla yapısal ilişkili ve tahmin "
              "anında bilinmez. Çıkarıldı (--keep-leaky ile korunabilir)."},
    {"name": "heart_statlog_combined", "file": "heart_statlog_cleveland_hungary_final.csv", "target": "target",
     "family": "uci_heart", "dedup": True,
     "notes": "Birleştirilmiş kaynaklardan gelen bilinen 272 kopya satır çıkarıldı (dış teste sızmasın)."},
    {"name": "hepatitis", "file": "hepatitis.data", "target": "class", "family": "hepatitis"},
    {"name": "kidney", "file": "kidney_disease.csv", "target": "classification", "family": "ckd",
     "notes": "Metin hücrelerindeki baş/son boşluklar temizlendi (ör. ' yes')."},
    {"name": "lung_result", "file": "lung_cancer_dataset_class.csv", "target": "Result", "drop": ["Level"],
     "family": "lung_synthetic", "dedup": True,
     "notes": "Aynı kayıtların farklı hedefle sürümü (lung_level ile aynı aile). 1000 satırın 513'ü kopya; "
              "kopyalar çıkarıldı. 'Level' bu görevde öznitelik olarak kullanılmadı."},
    {"name": "lung_level", "file": "lung_cancer_dataset_level.csv", "target": "Level", "family": "lung_synthetic",
     "dedup": True,
     "notes": "1000 satırın 667'si birebir kopya; kopyalar çıkarılmadan rapor edilen ~%100 başarılar sızıntıdır."},
    {"name": "mammographic", "file": "mammographic_masses.data", "target": "Severity", "family": "mammographic",
     "notes": "Kopya satırlar (272) az sayıda kesikli öznitelikten doğal olarak oluşur; korundu."},
    {"name": "parkinsons", "file": "parkinsons.data", "target": "status", "family": "parkinsons",
     "group": parkinsons_groups, "drop": ["name"],
     "notes": "32 kişiden ~6'şar kayıt. Bölmeler kişi düzeyinde (grup) yapılır; aksi halde aynı kişi hem "
              "eğitimde hem testte olur."},
    {"name": "sleep_disorder", "file": "Sleep_health_and_lifestyle_dataset.csv",
     "read": {"keep_default_na": False, "na_values": [""]}, "target": "Sleep Disorder", "fix": fix_sleep,
     "family": "sleep_health"},
    {"name": "dermatology", "file": "dermatology.data", "target": "class", "family": "dermatology"},
    {"name": "fetal_health", "file": "fetal_health.csv", "target": "fetal_health", "family": "ctg"},
]

EXCLUDED = {
    "mental-illnesses-prevalence.csv": "Ülke-yıl düzeyinde yaygınlık oranları (sürekli değerler); sınıflandırma "
                                       "hedefi yok, bu deneye uygun değil.",
}

LEAKY_DROPS = {"thyroid_recurrence": "Response", "heart_failure": "time"}


def load_raw(spec, raw_dir):
    path = os.path.join(raw_dir, spec["file"])
    if spec["file"].endswith(".xlsx"):
        return pd.read_excel(path)
    return pd.read_csv(path, **spec.get("read", {}))


def prepare(spec, raw_dir, dedup_policy="registry", keep_leaky=False):
    from eautomllite.data import prepare_frame

    log = [spec["notes"]] if spec.get("notes") else []
    frame = load_raw(spec, raw_dir)
    raw_rows = len(frame)
    groups = spec["group"](frame) if spec.get("group") else None
    if "fix" in spec:
        frame = spec["fix"](frame, log)
    drops = [c for c in spec.get("drop", []) if not (keep_leaky and LEAKY_DROPS.get(spec["name"]) == c)]
    frame = _strip_strings(frame.drop(columns=drops, errors="ignore"))
    if groups is not None:
        frame["__group__"] = groups.loc[frame.index].to_numpy()
    group = frame.pop("__group__").reset_index(drop=True) if groups is not None else None
    frame = frame.reset_index(drop=True)
    cleaned, report = prepare_frame(frame, spec["target"])
    if group is not None and len(group) != len(cleaned):
        raise ValueError(f"{spec['name']}: grup sütunu satırlarla hizalanamadı.")
    # Kopyalar ID sütunları çıkarıldıktan sonra sayılır (ID'ler kopyaları gizleyebilir).
    dedup = {"registry": spec.get("dedup", False), "all": True, "none": False}[dedup_policy]
    duplicated = cleaned.duplicated()
    duplicates = int(duplicated.sum())
    if dedup and duplicates:
        keep = ~duplicated.to_numpy()
        cleaned = cleaned.loc[keep].reset_index(drop=True)
        group = group.loc[keep].reset_index(drop=True) if group is not None else None
        log.append(f"{duplicates} kopya satır çıkarıldı.")
    counts = cleaned[spec["target"]].astype(str).value_counts()
    summary = {
        "dataset": spec["name"], "file": spec["file"], "target": spec["target"], "family": spec["family"],
        "raw_rows": raw_rows, "rows": len(cleaned), "features": cleaned.shape[1] - 1,
        "classes": len(counts), "min_class": int(counts.min()), "imbalance": round(counts.max() / counts.min(), 2),
        "duplicates_in_file": duplicates, "deduplicated": bool(dedup and duplicates),
        "grouped": group is not None, "removed_id_columns": list(report["removed_ids"]),
        "dropped_columns": drops, "notes": " ".join(log),
    }
    if group is not None:
        cleaned["__group__"] = group.to_numpy()
    return cleaned, summary


def prepare_all(raw_dir, out_dir, dedup_policy="registry", keep_leaky=False):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for spec in DATASETS:
        if not os.path.exists(os.path.join(raw_dir, spec["file"])):
            print(f"⚠️  {spec['file']} bulunamadı, atlandı.")
            continue
        frame, summary = prepare(spec, raw_dir, dedup_policy, keep_leaky)
        frame.to_csv(os.path.join(out_dir, spec["name"] + ".csv"), index=False)
        rows.append(summary)
        print(f"✅ {spec['name']}: {summary['rows']} satır, {summary['features']} öznitelik, "
              f"{summary['classes']} sınıf")
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "dataset_summary.csv"), index=False)
    meta = {s["name"]: {"target": s["target"], "family": s["family"], "grouped": "group" in s} for s in DATASETS
            if os.path.exists(os.path.join(raw_dir, s["file"]))}
    with open(os.path.join(out_dir, "registry.json"), "w", encoding="utf-8") as stream:
        json.dump({"datasets": meta, "excluded": EXCLUDED, "dedup_policy": dedup_policy,
                   "keep_leaky": keep_leaky}, stream, ensure_ascii=False, indent=2)
    for name, reason in EXCLUDED.items():
        print(f"⛔ {name}: {reason}")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tez deneyi veri kümelerini hazırlar.")
    parser.add_argument("--raw-dir", required=True, help="Ham veri dosyalarının klasörü")
    parser.add_argument("--out-dir", default="benchmark_data")
    parser.add_argument("--dedup", choices=["registry", "all", "none"], default="registry")
    parser.add_argument("--keep-leaky", action="store_true", help="Response/time sütunlarını çıkarma")
    args = parser.parse_args()
    prepare_all(args.raw_dir, args.out_dir, args.dedup, args.keep_leaky)
