"""Ölçek deneyi: Scout'un zaman kazancı veri boyutuyla nasıl değişiyor?

Tek bir büyük veri kümesinden (Cardiovascular Disease, ~70 bin satır) iç içe olmayan tabakalı alt
örneklemler alınır (1 bin, 2 bin, 5 bin, 10 bin, 20 bin satır ve tamamı). Her boyutta ana deneyle aynı
protokol uygulanır: dış bölme, tam veri taraması (12 model), Scout oranları ve tek seferlik dış test.
Alan, öznitelikler ve hedef sabit kaldığı için değişen tek etken veri boyutudur.

Önceden belirlenen hipotezler (benchmark/README.md, Bölüm 7):
  H8  Veri boyutu arttıkça Scout %25'in CPU hızlanması artar (Spearman ρ > 0, tek yönlü).
  H9  En büyük boyutta Scout %25, tam taramaya δ = 0.01 sınırında eşdeğerdir (tohum düzeyinde;
      tek yönlü %95 bootstrap üst sınırı ≤ δ ve tek yönlü Wilcoxon p < 0.05). Tek veri kümesine
      dayandığı için vaka çalışması olarak yorumlanır.

Kullanım:
  python -m benchmark.scaling prepare --raw cardio_train.csv --out-dir benchmark_scaling
  python -m benchmark.scaling run --out-dir benchmark_scaling
  python -m benchmark.scaling analyze --out-dir benchmark_scaling
"""
import argparse
import glob
import json
import os
import time
import types
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from eautomllite import config
from eautomllite.models import default_models

warnings.filterwarnings("ignore")
NAME = "cardio70k"
TARGET = "cardio"
DEFAULT_SIZES = [1000, 2000, 5000, 10000, 20000, 0]  # 0 = tamamı
DELTA = 0.01


# ---------------------------------------------------------------------------- hazırlama
def prepare(args):
    """Önceden belirlenen temizlik kuralları; olanaksız değerler silinmez, eksik değer yapılır."""
    raw = pd.read_csv(args.raw, sep=None, engine="python")
    log, frame = {"raw_rows": len(raw)}, raw.drop(columns=["id"], errors="ignore").copy()
    frame["age"] = frame["age"] / 365.25  # gün → yıl (yuvarlanmaz; yuvarlama sahte kopya üretir)
    rules = {"ap_hi": (60, 250), "ap_lo": (30, 200), "height": (120, 220), "weight": (30, 250)}
    for column, (low, high) in rules.items():
        bad = (frame[column] < low) | (frame[column] > high)
        log[f"{column}_aralik_disi"] = int(bad.sum())
        frame.loc[bad, column] = np.nan
    inverted = frame["ap_lo"] > frame["ap_hi"]
    log["ap_lo_gt_ap_hi"] = int(inverted.sum())
    frame.loc[inverted, ["ap_hi", "ap_lo"]] = np.nan
    duplicates = frame.duplicated()
    log["kopya_satir"] = int(duplicates.sum())
    frame = frame.loc[~duplicates].reset_index(drop=True)
    log["rows"] = len(frame)
    log["class_counts"] = frame[TARGET].value_counts().to_dict()
    log["rules"] = {"age": "gün/365.25", **{k: f"[{a}, {b}] dışı → eksik" for k, (a, b) in rules.items()},
                    "ap_lo > ap_hi": "iki değer de eksik", "kopyalar": "çıkarıldı"}
    os.makedirs(args.out_dir, exist_ok=True)
    frame.to_csv(os.path.join(args.out_dir, NAME + ".csv"), index=False)
    with open(os.path.join(args.out_dir, "hazirlik_raporu.json"), "w", encoding="utf-8") as stream:
        json.dump(log, stream, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(log, ensure_ascii=False, indent=2, default=str))


# ---------------------------------------------------------------------------- koşu
def run(args):
    from .run import run_one

    full = pd.read_csv(os.path.join(args.out_dir, NAME + ".csv"))
    raw_dir = os.path.join(args.out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    models = args.models or default_models()
    run_args = types.SimpleNamespace(test_size=0.2, cv_splits=config.CV_SPLITS, cv_repeats=args.cv_repeats,
                                     metric="f1_weighted", no_test=False)
    registry = {"target": TARGET, "family": NAME}
    print(f"Modeller ({len(models)}): {', '.join(models)}; iç CV: {config.CV_SPLITS}×{args.cv_repeats}; "
          f"iş parçacığı: {config.MODEL_THREADS} (zaman karşılaştırması için 1 olmalı)")
    for size in args.sizes:
        n = len(full) if size in (0, None) or size >= len(full) else int(size)
        seeds = args.seeds_full if n == len(full) and args.seeds_full else args.seeds
        for seed in seeds:
            path = os.path.join(raw_dir, f"{NAME}_n{n}__seed{seed}.json")
            if os.path.exists(path):
                print(f"n={n} tohum {seed}: zaten var, atlandı")
                continue
            if n < len(full):
                frame, _ = train_test_split(full, train_size=n, stratify=full[TARGET], random_state=10_000 + seed)
                frame = frame.reset_index(drop=True)
            else:
                frame = full.copy()
            started = time.perf_counter()
            result = run_one(f"{NAME}_n{n}", frame, registry, models, seed, args.fractions, run_args)
            result["size"] = n
            result["wall_total_sec"] = time.perf_counter() - started
            with open(path + ".tmp", "w", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, default=str)
            os.replace(path + ".tmp", path)
            print(f"n={n} tohum {seed}: ✅ {result['wall_total_sec'] / 60:.1f} dk")


# ---------------------------------------------------------------------------- analiz
def model_times(runs):
    rows = []
    for run in runs:
        for entry in run["full"]["cv"]:
            rows.append({"size": run["size"], "seed": run["seed"], "model": entry["Model"],
                         "fit_sec": entry["Fit_Time_Sum(s)"], "cpu_sec": entry["CPU(s)"],
                         "peak_mb": entry["Incremental_Peak_MB"]})
    return pd.DataFrame(rows)


def analyze(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .analyze import fraction_rows

    runs = []
    for path in sorted(glob.glob(os.path.join(args.out_dir, "raw", "*.json"))):
        with open(path, encoding="utf-8") as stream:
            run = json.load(stream)
        run["dataset"] = NAME  # tüm boyutlar aynı veri kümesi
        runs.append(run)
    if not runs:
        raise SystemExit("Sonuç yok; önce 'run' komutunu çalıştırın.")
    size_of = {(r["seed"], r["rows"]): r["size"] for r in runs}
    rows = fraction_rows(runs, "f1_weighted")
    rows["size"] = [size_of[(s, n)] for s, n in zip(rows["seed"], rows["rows"])]
    cpu = {}
    for run in runs:
        full = pd.DataFrame(run["full"]["cv"])
        cpu[(run["size"], run["seed"], 100)] = (full["CPU(s)"].sum(), full["Wall(s)"].sum(),
                                                full["Incremental_Peak_MB"].max())
        for percent, entry in run["fractions"].items():
            if entry["feasible"]:
                part = pd.DataFrame(entry["cv"])
                cpu[(run["size"], run["seed"], int(percent))] = (part["CPU(s)"].sum(), part["Wall(s)"].sum(),
                                                                  part["Incremental_Peak_MB"].max())
    rows["cpu_s"] = [cpu.get((z, s, p), (np.nan,) * 3)[0] for z, s, p in zip(rows["size"], rows["seed"], rows["percent"])]
    rows["wall_s"] = [cpu.get((z, s, p), (np.nan,) * 3)[1] for z, s, p in zip(rows["size"], rows["seed"], rows["percent"])]
    rows["peak_mb"] = [cpu.get((z, s, p), (np.nan,) * 3)[2] for z, s, p in zip(rows["size"], rows["seed"], rows["percent"])]
    full_cpu = {(z, s): cpu[(z, s, 100)][0] for (z, s, p) in cpu if p == 100}
    rows["cpu_speedup"] = [full_cpu.get((z, s), np.nan) / c if c else np.nan
                           for z, s, c in zip(rows["size"], rows["seed"], rows["cpu_s"])]
    rows.to_csv(os.path.join(args.out_dir, "olcek_kosu_bazinda.csv"), index=False)

    summary = (rows[rows["feasible"]].groupby(["size", "percent"])
               .agg(seeds=("seed", "nunique"), loss=("regret", "mean"), loss_sd=("regret", "std"),
                    hit_at_2=("hit_at_2", "mean"), f1=("scout_test", "mean"), cpu_s=("cpu_s", "mean"),
                    wall_s=("wall_s", "mean"), peak_mb=("peak_mb", "mean"),
                    cpu_speedup=("cpu_speedup", "mean"), pipeline_speedup=("pipeline_speedup", "mean"))
               .reset_index())
    summary.round(4).to_csv(os.path.join(args.out_dir, "olcek_ozet.csv"), index=False)
    times = model_times(runs)
    per_model = times.groupby(["model", "size"])[["fit_sec", "cpu_sec", "peak_mb"]].mean().reset_index()
    per_model.round(3).to_csv(os.path.join(args.out_dir, "model_sureleri.csv"), index=False)

    # H8: boyut ile Scout %25 CPU hızlanması (tohum düzeyinde noktalar)
    s25 = rows[(rows["percent"] == 25) & rows["feasible"]]
    rho, p_two = stats.spearmanr(s25["size"], s25["cpu_speedup"])
    p_h8 = p_two / 2 if rho > 0 else 1 - p_two / 2
    # H9: en büyük boyutta Scout %25 kaybı
    largest = s25[s25["size"] == s25["size"].max()]["regret"].dropna().to_numpy()
    rng = np.random.default_rng(2026)
    upper = float(np.percentile(largest[rng.integers(0, len(largest), (10000, len(largest)))].mean(axis=1), 95)) \
        if len(largest) > 1 else np.nan
    p_h9 = stats.wilcoxon(largest - DELTA, alternative="less", zero_method="zsplit").pvalue \
        if len(largest) >= 5 and np.any(largest - DELTA) else np.nan

    lines = ["# Ölçek deneyi sonuçları (Cardiovascular Disease, ~70 bin satır)", "",
             f"Boyutlar: {sorted(rows['size'].unique().tolist())}; tohum sayısı boyut başına: "
             f"{rows.groupby('size')['seed'].nunique().to_dict()}.", "",
             "| Boyut | Oran | Tohum | Kayıp (ort.) | Hit@2 | Scout F1 | CPU (s) | Duvar (s) | Bellek (MB) | CPU hızlanması |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        lines.append(f"| {int(r['size'])} | %{int(r['percent'])} | {int(r['seeds'])} | {r['loss']:.4f} | "
                     f"{r['hit_at_2']:.2f} | {r['f1']:.4f} | {r['cpu_s']:.1f} | {r['wall_s']:.1f} | "
                     f"{r['peak_mb']:.1f} | {r['cpu_speedup']:.2f}× |")
    lines += ["", "## Hipotezler", "",
              f"- **H8** (boyut ↑ → Scout %25 CPU hızlanması ↑): Spearman ρ = {rho:.3f}, tek yönlü p = {p_h8:.4f} "
              f"→ {'desteklendi' if rho > 0 and p_h8 < 0.05 else 'desteklenmedi'}.",
              f"- **H9** (en büyük boyutta Scout %25 eşdeğer, δ = {DELTA}): n = {len(largest)} tohum, ortalama kayıp "
              f"{np.mean(largest):.4f}, tek yönlü %95 üst sınır {upper:.4f}, Wilcoxon p = "
              f"{'hesaplanamadı (≥5 tohum gerekir)' if np.isnan(p_h9) else f'{p_h9:.4f}'} → "
              f"{'test edilemedi' if np.isnan(p_h9) else ('desteklendi' if (upper <= DELTA and p_h9 < 0.05) else 'desteklenmedi')}. Vaka çalışmasıdır.",
              "", "Model bazında eğitim süreleri: model_sureleri.csv; şekiller: 14_olcek_hizlanma.png, "
              "15_olcek_model_sureleri.png, 16_olcek_kayip.png."]
    with open(os.path.join(args.out_dir, "olcek_rapor.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for percent, group in summary[summary["percent"] != 100].groupby("percent"):
        axes[0].plot(group["size"], group["cpu_speedup"], "o-", label=f"Scout %{percent}")
    axes[0].set_xscale("log"); axes[0].set_xlabel("Veri boyutu (satır)"); axes[0].set_ylabel("CPU hızlanması (tam tarama / Scout)")
    axes[0].axhline(1, color="grey", lw=0.8); axes[0].legend(); axes[0].set_title("Scout hızlanması")
    full_rows = summary[summary["percent"] == 25]
    axes[1].plot(full_rows["size"], full_rows["cpu_s"], "o-", label="Scout %25")
    full_ref = rows[rows["percent"] == 100].groupby("size")["cpu_s"].mean()
    axes[1].plot(full_ref.index, full_ref.values, "s-", label="Tam tarama")
    axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlabel("Veri boyutu (satır)")
    axes[1].set_ylabel("Seçim aşaması CPU (s)"); axes[1].legend(); axes[1].set_title("Mutlak maliyet")
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "14_olcek_hizlanma.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model, group in per_model.groupby("model"):
        ax.plot(group["size"], group["fit_sec"], "o-", label=model)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Veri boyutu (satır)")
    ax.set_ylabel("Tam taramada CV eğitim süresi toplamı (s)"); ax.legend(fontsize=7, ncol=2)
    ax.set_title("Model bazında eğitim süresinin ölçeklenmesi")
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "15_olcek_model_sureleri.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for percent, group in summary[summary["percent"] != 100].groupby("percent"):
        ax.errorbar(group["size"], group["loss"], yerr=group["loss_sd"].fillna(0), fmt="o-", capsize=3,
                    label=f"Scout %{percent}")
    ax.axhline(DELTA, color="crimson", ls="--", label=f"δ = {DELTA}"); ax.axhline(0, color="grey", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("Veri boyutu (satır)"); ax.set_ylabel("F1 kaybı (tam − Scout), ±SS")
    ax.legend(fontsize=8); ax.set_title("Scout kaybının veri boyutuyla değişimi")
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "16_olcek_kayip.png"), dpi=200); plt.close(fig)
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Scout ölçek deneyi")
    parser.add_argument("command", choices=["prepare", "run", "analyze"])
    parser.add_argument("--raw", help="cardio_train.csv yolu (prepare)")
    parser.add_argument("--out-dir", default="benchmark_scaling")
    parser.add_argument("--sizes", nargs="*", type=int, default=DEFAULT_SIZES, help="0 = tamamı")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds-full", nargs="*", type=int, help="Tam boyut için ayrı tohum listesi (isteğe bağlı)")
    parser.add_argument("--fractions", nargs="*", type=int, default=[15, 20, 25, 30])
    parser.add_argument("--cv-repeats", type=int, default=1, help="Tüm boyutlarda aynı: 5 kat × bu kadar tekrar")
    parser.add_argument("--models", nargs="*")
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
