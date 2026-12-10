"""Scout oranı deneyi: her veri kümesi × tohum için

1. Dış bölme (stratified; gruplu verilerde kişi düzeyinde).
2. Tam veri referansı: dış eğitimin tamamında tekrarlı stratified CV (tüm modeller).
3. Her Scout oranı (%15/20/25/30 ...): dış eğitimden tabakalı alt örneklem + aynı CV protokolü.
4. Her model dış eğitime bir kez fit edilip dış testte bir kez değerlendirilir. Scout ve tam veri
   seçimlerinin test skoru bu tablodan okunur (final eğitim iki koşulda da aynı veriyle yapılır).
5. Meta-öğrenme analizi için dış eğitim profili kaydedilir.

Dış test hiçbir seçim adımında kullanılmaz. Sonuçlar (veri kümesi, tohum) başına JSON olarak
yazılır; yarıda kalan deney aynı komutla kaldığı yerden devam eder.

Kullanım:
    python -m benchmark.run --data-dir benchmark_data --out-dir benchmark_results
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from eautomllite import config
from eautomllite.data import dataset_profile
from eautomllite.evaluation import (cv_splits, evaluate_models_cv, fit_and_test, make_task, outer_split,
                                    select_shortlist)
from eautomllite.models import default_models

warnings.filterwarnings("ignore")
BASE_SEED = 1000


# ------------------------------- bölmeler (gruplu destekli) -------------------------------
def grouped_outer_split(y, groups, test_size, seed):
    k = max(2, int(round(1 / float(test_size))))
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    train, test = next(splitter.split(np.zeros(len(y)), y, groups))
    return np.sort(train), np.sort(test)


def grouped_cv_splits(y, groups, n_splits, n_repeats, seed):
    labels = pd.Series(y).groupby(np.asarray(groups)).first()
    k = int(min(n_splits, labels.value_counts().min()))
    if labels.nunique() < 2 or k < 2:
        raise ValueError("Gruplu CV için sınıf başına en az iki grup gerekir.")
    splits = []
    for repeat in range(int(n_repeats)):
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed + repeat)
        splits.extend(splitter.split(np.zeros(len(y)), y, groups))
    return splits


def subsample(train_idx, y, groups, n_rows, seed):
    if n_rows >= len(train_idx):
        return train_idx
    if groups is None:
        chosen, _ = train_test_split(train_idx, train_size=n_rows, random_state=seed, stratify=y[train_idx])
        return np.sort(chosen)
    train_groups = pd.Series(groups[train_idx], index=train_idx)
    labels = pd.Series(y[train_idx], index=train_idx).groupby(train_groups).first()
    n_groups = max(2, int(round(len(labels) * n_rows / len(train_idx))))
    if n_groups >= len(labels):
        return train_idx
    picked, _ = train_test_split(labels.index.to_numpy(), train_size=n_groups, random_state=seed,
                                 stratify=labels.to_numpy())
    return np.sort(train_groups.index[train_groups.isin(picked)].to_numpy())


def make_splits(y, groups, n_splits, n_repeats, seed):
    if groups is None:
        return cv_splits(y, n_splits, n_repeats, seed)
    return grouped_cv_splits(y, groups, n_splits, n_repeats, seed)


def _records(table):
    keep = ["Model", "Selection_Score", "CV_F1_Weighted", "CV_F1_Weighted_SD", "CV_F1_Macro",
            "CV_Balanced_Accuracy", "Successful_Folds", "Total_Folds", "Fit_Time_Sum(s)", "CPU(s)", "Wall(s)",
            "Incremental_Peak_MB", "Error"]
    return table[keep].replace({np.nan: None}).to_dict("records")


# ------------------------------------ bir koşu ------------------------------------
def run_one(name, frame, registry, models, seed, fractions, args):
    groups = frame.pop("__group__").to_numpy() if "__group__" in frame.columns else None
    task = make_task(frame, name, registry["target"])
    if groups is not None and len(groups) != len(task.y):
        raise ValueError("Grup sütunu hizalanamadı.")
    random_state = BASE_SEED + seed
    if groups is None:
        train_idx, test_idx = outer_split(task, args.test_size, random_state)
    else:
        train_idx, test_idx = grouped_outer_split(task.y, groups, args.test_size, random_state)
    X_train, y_train = task.X.iloc[train_idx], task.y[train_idx]
    X_test, y_test = task.X.iloc[test_idx], task.y[test_idx]
    train_groups = groups[train_idx] if groups is not None else None

    result = {"dataset": name, "seed": seed, "random_state": random_state, "family": registry["family"],
              "rows": len(task.y), "train_rows": len(train_idx), "test_rows": len(test_idx),
              "classes": task.classes, "grouped": groups is not None, "metric": args.metric,
              "cv_splits": args.cv_splits, "cv_repeats": args.cv_repeats, "models": models,
              "environment": config.environment_info()}
    profile = dataset_profile(task.frame.iloc[train_idx], task.target, name, task.key)
    profile["family"] = registry["family"]
    result["profile"] = profile

    started = time.perf_counter()
    splits = make_splits(y_train, train_groups, args.cv_splits, args.cv_repeats, random_state)
    full_table, _ = evaluate_models_cv(X_train, y_train, models, splits=splits, metric=args.metric,
                                       seed=random_state)
    result["full"] = {"cv": _records(full_table), "shortlist": select_shortlist(full_table, 2),
                      "folds": len(splits), "seconds": time.perf_counter() - started}

    test_rows = {}
    for model in ([] if args.no_test else models):
        try:
            _, scores, _ = fit_and_test(model, X_train, y_train, X_test, y_test, seed=random_state)
            test_rows[model] = {k: v for k, v in scores.items() if k != "Model"}
        except Exception as exc:  # noqa: BLE001
            test_rows[model] = {"error": f"{type(exc).__name__}: {exc}"}
    result["test"] = test_rows

    result["fractions"] = {}
    for percent in fractions:
        n_rows = int(min(max(2, round(len(task.y) * percent / 100)), len(train_idx)))
        entry = {"percent": percent, "requested_rows": n_rows}
        try:
            subset_pos = subsample(np.arange(len(train_idx)), y_train,
                                   train_groups, n_rows, random_state + percent)
            sub_y = y_train[subset_pos]
            sub_groups = train_groups[subset_pos] if train_groups is not None else None
            sub_splits = make_splits(sub_y, sub_groups, args.cv_splits, args.cv_repeats, random_state)
            started = time.perf_counter()
            table, _ = evaluate_models_cv(X_train.iloc[subset_pos], sub_y, models, splits=sub_splits,
                                          metric=args.metric, seed=random_state)
            entry.update(rows=len(subset_pos), feasible=True, cv=_records(table),
                         shortlist=select_shortlist(table, 2), folds=len(sub_splits),
                         seconds=time.perf_counter() - started)
        except Exception as exc:  # noqa: BLE001 - uygulanamayan oran kaydedilir
            entry.update(feasible=False, error=f"{type(exc).__name__}: {exc}")
        result["fractions"][str(percent)] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description="Scout oranı + tam veri karşılaştırma deneyi")
    parser.add_argument("--data-dir", default="benchmark_data")
    parser.add_argument("--out-dir", default="benchmark_results")
    parser.add_argument("--datasets", nargs="*", help="Yalnızca bu veri kümeleri (varsayılan: hepsi)")
    parser.add_argument("--models", nargs="*", help="Varsayılan: arayüzdeki varsayılan model listesi")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--fractions", nargs="*", type=int, default=[15, 20, 25, 30])
    parser.add_argument("--metric", choices=list(config.SELECTION_METRICS.values()), default="f1_weighted")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv-splits", type=int, default=config.CV_SPLITS)
    parser.add_argument("--cv-repeats", type=int, default=config.CV_REPEATS)
    parser.add_argument("--no-test", action="store_true",
                        help="Dış test değerlendirmesini atla (yalnızca meta deneyim kaynağı olarak kullanılacak görevler)")
    args = parser.parse_args()

    with open(os.path.join(args.data_dir, "registry.json"), encoding="utf-8") as stream:
        registry = json.load(stream)["datasets"]
    names = args.datasets or list(registry)
    models = args.models or default_models()
    raw_dir = os.path.join(args.out_dir, f"raw_{args.metric}")
    os.makedirs(raw_dir, exist_ok=True)
    print(f"Modeller ({len(models)}): {', '.join(models)}")
    total, done = len(names) * len(args.seeds), 0
    for name in names:
        for seed in args.seeds:
            done += 1
            path = os.path.join(raw_dir, f"{name}__seed{seed}.json")
            if os.path.exists(path):
                print(f"[{done}/{total}] {name} tohum {seed}: zaten var, atlandı")
                continue
            started = time.perf_counter()
            frame = pd.read_csv(os.path.join(args.data_dir, name + ".csv"))
            try:
                result = run_one(name, frame, registry[name], models, seed, args.fractions, args)
            except Exception as exc:  # noqa: BLE001
                print(f"[{done}/{total}] {name} tohum {seed}: ❌ {exc}")
                continue
            temporary = path + ".tmp"
            with open(temporary, "w", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, default=str)
            os.replace(temporary, path)
            infeasible = [p for p, e in result["fractions"].items() if not e["feasible"]]
            print(f"[{done}/{total}] {name} tohum {seed}: ✅ {time.perf_counter() - started:.1f} s"
                  + (f" (uygulanamayan oran: {', '.join(infeasible)}%)" if infeasible else ""))


if __name__ == "__main__":
    main()
