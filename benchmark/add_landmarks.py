"""Mevcut ham deney sonuçlarının profillerine landmarker meta-özniteliklerini ekler.

Her (veri kümesi, tohum) için deneydeki dış bölme aynen yeniden kurulur ve landmarker'lar yalnızca dış
eğitim bölümünde hesaplanır. Deney yeniden çalıştırılmaz; JSON dosyalarındaki `profile` alanına
`landmarks` eklenir (dosyanın yedeği .bak olarak saklanır).

Kullanım:
    python -m benchmark.add_landmarks --data-dir benchmark_data --raw-dir benchmark_results/raw_f1_weighted
    python -m benchmark.add_landmarks --data-dir benchmark_data_openml --raw-dir openml_results/raw_f1_weighted
"""
import argparse
import glob
import json
import os
import shutil
import time

import pandas as pd

from eautomllite.evaluation import make_task, outer_split
from eautomllite.landmarks import compute_landmarks

from .run import BASE_SEED, grouped_outer_split


def landmarks_for(run, data_dir, registry):
    frame = pd.read_csv(os.path.join(data_dir, run["dataset"] + ".csv"))
    groups = frame.pop("__group__").to_numpy() if "__group__" in frame.columns else None
    task = make_task(frame, run["dataset"], registry[run["dataset"]]["target"])
    random_state = run.get("random_state", BASE_SEED + run["seed"])
    test_size = run.get("test_rows", 0) / max(run.get("rows", 1), 1) or 0.2
    test_size = round(test_size * 20) / 20 or 0.2  # deneyde kullanılan oran (0.2)
    if groups is None:
        train_idx, _ = outer_split(task, test_size, random_state)
    else:
        train_idx, _ = grouped_outer_split(task.y, groups, test_size, random_state)
    if len(train_idx) != run["train_rows"]:
        raise ValueError(f"Dış bölme yeniden kurulamadı ({len(train_idx)} ≠ {run['train_rows']}).")
    return compute_landmarks(task.X.iloc[train_idx], task.y[train_idx], seed=random_state)


def main():
    parser = argparse.ArgumentParser(description="Profil dosyalarına landmarker ekler.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--force", action="store_true", help="Var olan landmarker'ları yeniden hesapla")
    args = parser.parse_args()
    with open(os.path.join(args.data_dir, "registry.json"), encoding="utf-8") as stream:
        registry = json.load(stream)["datasets"]
    paths = sorted(glob.glob(os.path.join(args.raw_dir, "*.json")))
    for index, path in enumerate(paths, start=1):
        with open(path, encoding="utf-8") as stream:
            run = json.load(stream)
        if run["profile"].get("landmarks") and not args.force:
            continue
        started = time.perf_counter()
        try:
            run["profile"]["landmarks"] = landmarks_for(run, args.data_dir, registry)
        except Exception as exc:  # noqa: BLE001
            print(f"[{index}/{len(paths)}] {os.path.basename(path)}: ❌ {exc}")
            continue
        if not os.path.exists(path + ".bak"):
            shutil.copyfile(path, path + ".bak")
        with open(path + ".tmp", "w", encoding="utf-8") as stream:
            json.dump(run, stream, ensure_ascii=False, default=str)
        os.replace(path + ".tmp", path)
        values = ", ".join(f"{k[3:]}={v:.2f}" for k, v in run["profile"]["landmarks"].items())
        print(f"[{index}/{len(paths)}] {os.path.basename(path)}: ✅ {values} ({time.perf_counter() - started:.1f} s)")


if __name__ == "__main__":
    main()
