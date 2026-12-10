"""Meta-öğrenme deneyim tabanı için OpenML-CC18 kaynak görevlerini indirir ve hazırlar.

Bu görevler YALNIZCA KAYNAK olarak kullanılır; 19 klinik veri kümesi hedef olarak kalır.
Sızıntıyı önlemek için klinik hedeflerle aynı veya akraba olabilecek görevler (adında diabetes,
ilpd, wdbc, breast, cardiotocography vb. geçenler) otomatik olarak dışlanır ve raporlanır.

Maliyeti sınırlamak için:
- en fazla --max-rows satır (tabakalı alt örneklem),
- en fazla --max-features öznitelik (aşan görev atlanır),
- 10'dan az örneği olan sınıflar çıkarılır.

Kullanım:
    pip install openml
    python -m benchmark.openml_sources --out-dir benchmark_data_openml
"""
import argparse
import json
import os
import re
import time

import pandas as pd
from sklearn.model_selection import train_test_split

CC18_SUITE = 99
# Klinik hedeflerle aynı/akraba olabilecek görevler (küçük harf, alt dize eşleşmesi).
CLINICAL_KEYWORDS = ["diabet", "pima", "ilpd", "liver", "wdbc", "breast", "cancer", "tumor", "heart", "cardio",
                     "ctg", "hepatit", "kidney", "ckd", "parkinson", "thyroid", "dermatolog", "fetal", "mammo",
                     "sleep", "lung", "cleveland", "statlog-heart", "hungarian"]


def is_clinical_overlap(name):
    lowered = name.lower()
    return next((k for k in CLINICAL_KEYWORDS if k in lowered), None)


def safe_name(name):
    return re.sub(r"[^0-9A-Za-z_]+", "_", name).strip("_").lower()


def prepare_task(task, max_rows, max_features, min_class=10, seed=0):
    dataset = task.get_dataset()
    X, y, _, _ = dataset.get_data(target=task.target_name, dataset_format="dataframe")
    if X.shape[1] > max_features:
        return None, f"öznitelik sayısı {X.shape[1]} > {max_features}"
    frame = X.copy()
    frame.columns = [str(c) for c in frame.columns]
    target = "target" if "target" not in frame.columns else "__target__"
    frame[target] = y.astype(str).to_numpy()
    counts = frame[target].value_counts()
    frame = frame[frame[target].isin(counts[counts >= min_class].index)]
    if frame[target].nunique() < 2:
        return None, "en az iki yeterli sınıf yok"
    if len(frame) > max_rows:
        frame, _ = train_test_split(frame, train_size=max_rows, stratify=frame[target], random_state=seed)
        counts = frame[target].value_counts()
        frame = frame[frame[target].isin(counts[counts >= min_class].index)]
    for column in frame.columns:  # kategorik tipler CSV'de metin olarak saklanır
        if isinstance(frame[column].dtype, pd.CategoricalDtype):
            frame[column] = frame[column].astype(object)
    return (frame.reset_index(drop=True), target, dataset.name, int(dataset.dataset_id)), None


def main():
    parser = argparse.ArgumentParser(description="OpenML-CC18 kaynak görevlerini hazırlar.")
    parser.add_argument("--out-dir", default="benchmark_data_openml")
    parser.add_argument("--suite", type=int, default=CC18_SUITE)
    parser.add_argument("--max-rows", type=int, default=3000)
    parser.add_argument("--max-features", type=int, default=100)
    parser.add_argument("--limit", type=int, help="Deneme için yalnızca ilk N görev")
    args = parser.parse_args()

    import openml  # isteğe bağlı bağımlılık

    os.makedirs(args.out_dir, exist_ok=True)
    suite = openml.study.get_suite(args.suite)
    task_ids = list(suite.tasks)[: args.limit] if args.limit else list(suite.tasks)
    print(f"Paket {args.suite}: {len(task_ids)} görev")
    registry, report = {}, []
    for index, task_id in enumerate(task_ids, start=1):
        started = time.perf_counter()
        try:
            task = openml.tasks.get_task(task_id, download_splits=False)
            name = task.get_dataset(download_data=False).name
            overlap = is_clinical_overlap(name)
            if overlap:
                report.append({"task_id": task_id, "name": name, "status": "dışlandı",
                               "reason": f"klinik hedeflerle olası örtüşme ('{overlap}')"})
                print(f"[{index}/{len(task_ids)}] {name}: ⛔ dışlandı ({overlap})")
                continue
            prepared, reason = prepare_task(task, args.max_rows, args.max_features)
            if prepared is None:
                report.append({"task_id": task_id, "name": name, "status": "atlandı", "reason": reason})
                print(f"[{index}/{len(task_ids)}] {name}: ⏭️ atlandı ({reason})")
                continue
            frame, target, name, dataset_id = prepared
            key = f"openml_{dataset_id}_{safe_name(name)}"
            frame.to_csv(os.path.join(args.out_dir, key + ".csv"), index=False)
            registry[key] = {"target": target, "family": f"openml_{dataset_id}", "grouped": False,
                             "openml_task_id": task_id, "openml_dataset_id": dataset_id, "name": name}
            report.append({"task_id": task_id, "name": name, "status": "hazır", "rows": len(frame),
                           "features": frame.shape[1] - 1, "classes": int(frame[target].nunique()),
                           "seconds": round(time.perf_counter() - started, 1)})
            print(f"[{index}/{len(task_ids)}] {name}: ✅ {len(frame)} satır, {frame.shape[1] - 1} öznitelik, "
                  f"{frame[target].nunique()} sınıf")
        except Exception as exc:  # noqa: BLE001 - ağ/biçim hataları raporlanır, koşu sürer
            report.append({"task_id": task_id, "name": "?", "status": "hata", "reason": f"{type(exc).__name__}: {exc}"})
            print(f"[{index}/{len(task_ids)}] görev {task_id}: ❌ {exc}")
    with open(os.path.join(args.out_dir, "registry.json"), "w", encoding="utf-8") as stream:
        json.dump({"datasets": registry, "source": f"OpenML suite {args.suite}", "role": "source_only",
                   "max_rows": args.max_rows, "max_features": args.max_features}, stream, ensure_ascii=False, indent=2)
    pd.DataFrame(report).to_csv(os.path.join(args.out_dir, "openml_rapor.csv"), index=False)
    ready = sum(r["status"] == "hazır" for r in report)
    print(f"\nHazır kaynak görev: {ready}; rapor: {os.path.join(args.out_dir, 'openml_rapor.csv')}")


if __name__ == "__main__":
    main()
