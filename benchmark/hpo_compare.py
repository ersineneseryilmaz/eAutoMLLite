"""HPO'lu karşılaştırma: ana bulgular, her aday model ayarlandığında da korunuyor mu?

Ana deneyde modeller varsayılan hiperparametrelerle karşılaştırıldı. Bu deneyde her aday model, tarama
verisi üzerinde Optuna (TPE) ile ayarlanır ve seçim ayarlanmış iç CV skorlarına göre yapılır.

Protokol (her veri kümesi × tohum için; dış bölme ve Scout alt örneklemi ana deneyle birebir aynıdır):
  1. Tarama verisi: dış eğitimin tamamı (%100) veya Scout alt örneklemi (%25).
  2. Her model için 15 denemelik TPE araması, 5 kat × 1 tekrarlı tabakalı CV ile (aynı katlar).
  3. Her modelin en iyi ayarı dış eğitimin tamamıyla eğitilir ve dış testte bir kez değerlendirilir.
  4. Aday kümeleri (12 modelin tamamı; el ile portföy LR, RF, ET, GB) analizde bu sonuçlardan kurulur:
     en iyi ayarlanmış CV skoruna sahip model seçilir (0.005 içindeki eşitlikte en ucuz deneme).

Önceden belirlenen hipotezler (benchmark/README.md, Bölüm 8; birincil testler H10 ve H11, Holm):
  H10  HPO'lu %25 Scout (12 aday), HPO'lu tam taramaya δ = 0.01 sınırında eşdeğerdir.
  H11  HPO'lu el ile portföy (4 aday, %100), HPO'lu tam taramaya δ = 0.01 sınırında eşdeğerdir.
  H12  HPO'lu tam tarama, varsayılan hiperparametreli tam taramadan farklı dış test F1'i sağlar
       (çift yönlü Wilcoxon; fark ve maliyet raporlanır).

Kullanım:
  python -m benchmark.hpo_compare run --data-dir benchmark_data --out-dir hpo_compare --workers 1
  python -m benchmark.hpo_compare analyze --out-dir hpo_compare --default-dir benchmark_results/raw_f1_weighted
"""
import argparse
import glob
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import stats

from eautomllite import config
from eautomllite.evaluation import fit_and_test, make_task, measure, outer_split
from eautomllite.hpo import cv_score
from eautomllite.models import default_models, get_spec, sample_optuna

from .run import BASE_SEED, grouped_outer_split, make_splits, subsample

warnings.filterwarnings("ignore")
HAND = ["LogisticRegression", "RandomForest", "ExtraTrees", "GradientBoosting"]
# Yalnız hız için; tahminleri değiştirmez (SVM olasılık kalibrasyonu F1 için gereksizdir).
FIXED_PARAMS = {"SVM": {"probability": False, "max_iter": 1_000_000, "cache_size": 500}}
DELTA, EPSILON = 0.01, 0.005


# --------------------------------------------------------------------------- koşu
def tune(model, X, y, splits, metric, trials, seed):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space, fixed, history = get_spec(model).hpo_space, FIXED_PARAMS.get(model, {}), []

    def objective(trial):
        params = sample_optuna(space, trial)
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            score = cv_score(model, {**params, **fixed}, X, y, splits=splits, metric=metric, seed=seed)
        except Exception as exc:  # noqa: BLE001
            history.append({"params": params, "score": None, "error": str(exc)[:200],
                            "cpu": time.process_time() - cpu, "wall": time.perf_counter() - wall})
            raise optuna.TrialPruned() from exc
        history.append({"params": params, "score": score, "cpu": time.process_time() - cpu,
                        "wall": time.perf_counter() - wall})
        return score

    with measure() as m:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=trials, show_progress_bar=False)
    valid = [h for h in history if h["score"] is not None]
    best = max(valid, key=lambda h: h["score"]) if valid else None
    return {"best_params": best["params"] if best else None, "best_score": best["score"] if best else None,
            "best_trial_cpu": best["cpu"] if best else None, "errors": len(history) - len(valid),
            "cpu": m["cpu_sec"], "wall": m["wall_sec"], "peak_mb": m["incremental_peak_mb"], "history": history}


def run_job(job):
    name, info, seed, args = job
    path = os.path.join(args["out_dir"], "raw", f"{name}__seed{seed}.json")
    result = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    if result.get("complete"):
        return f"{name} tohum {seed}: zaten var"
    config.MODEL_THREADS = 1
    frame = pd.read_csv(os.path.join(args["data_dir"], name + ".csv"))
    groups = frame.pop("__group__").to_numpy() if "__group__" in frame.columns else None
    task = make_task(frame, name, info["target"])
    random_state = BASE_SEED + seed
    if groups is None:
        train_idx, test_idx = outer_split(task, 0.2, random_state)
    else:
        train_idx, test_idx = grouped_outer_split(task.y, groups, 0.2, random_state)
    X_train, y_train = task.X.iloc[train_idx], task.y[train_idx]
    X_test, y_test = task.X.iloc[test_idx], task.y[test_idx]
    train_groups = groups[train_idx] if groups is not None else None
    result.update({"dataset": name, "seed": seed, "random_state": random_state, "family": info["family"],
                   "rows": len(task.y), "trials": args["trials"], "cv": f"{config.CV_SPLITS}x1",
                   "models": args["models"], "environment": config.environment_info()})
    result.setdefault("conditions", {})
    started = time.perf_counter()
    for percent in args["fractions"]:
        key = str(percent)
        if result["conditions"].get(key, {}).get("complete"):
            continue
        entry = {"percent": percent, "models": {}}
        try:
            if percent >= 100:
                positions = np.arange(len(train_idx))
            else:
                n_rows = int(min(max(2, round(len(task.y) * percent / 100)), len(train_idx)))
                positions = subsample(np.arange(len(train_idx)), y_train, train_groups, n_rows, random_state + percent)
            sub_y = y_train[positions]
            sub_groups = train_groups[positions] if train_groups is not None else None
            splits = make_splits(sub_y, sub_groups, config.CV_SPLITS, 1, random_state)
            entry["rows"] = len(positions)
        except Exception as exc:  # noqa: BLE001
            entry.update(feasible=False, error=f"{type(exc).__name__}: {exc}", complete=True)
            result["conditions"][key] = entry
            continue
        for model in args["models"]:
            tuned = tune(model, X_train.iloc[positions], sub_y, splits, args["metric"], args["trials"], random_state)
            if tuned["best_params"] is not None:
                try:
                    with measure() as fit_cost:
                        _, scores, _ = fit_and_test(model, X_train, y_train, X_test, y_test,
                                                    params={**tuned["best_params"], **FIXED_PARAMS.get(model, {})},
                                                    seed=random_state)
                    tuned.update(test_f1=scores[f"Test_{args['metric']}"], fit_cpu=fit_cost["cpu_sec"],
                                 fit_wall=fit_cost["wall_sec"], fit_peak_mb=fit_cost["incremental_peak_mb"])
                except Exception as exc:  # noqa: BLE001
                    tuned["test_error"] = f"{type(exc).__name__}: {exc}"
            entry["models"][model] = tuned
        entry.update(feasible=True, complete=True)
        result["conditions"][key] = entry
        save(path, result)
    result["complete"] = True
    save(path, result)
    return f"{name} tohum {seed}: ✅ {(time.perf_counter() - started) / 60:.1f} dk"


def save(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, default=str)
    os.replace(path + ".tmp", path)


def run(args):
    with open(os.path.join(args.data_dir, "registry.json"), encoding="utf-8") as stream:
        registry = json.load(stream)["datasets"]
    names = args.datasets or list(registry)
    shared = {"out_dir": args.out_dir, "data_dir": args.data_dir, "trials": args.trials, "metric": "f1_weighted",
              "fractions": args.fractions, "models": args.models or default_models()}
    jobs = [(n, registry[n], s, shared) for n in names for s in args.seeds]
    print(f"{len(jobs)} iş; {len(shared['models'])} model × {args.trials} deneme; oranlar {args.fractions}; "
          f"işçi sayısı {args.workers}")
    if args.workers <= 1:
        for job in jobs:
            print(run_job(job), flush=True)
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run_job, job) for job in jobs]):
            print(future.result(), flush=True)


# --------------------------------------------------------------------------- analiz
def select(models, candidates):
    pool = [(m, models[m]) for m in candidates if m in models and models[m].get("best_score") is not None
            and models[m].get("test_f1") is not None]
    if not pool:
        return None
    best = max(v["best_score"] for _, v in pool)
    near = [(m, v) for m, v in pool if v["best_score"] >= best - EPSILON]
    return min(near, key=lambda mv: (mv[1]["best_trial_cpu"] or 0.0, -mv[1]["best_score"]))


def strategy_rows(runs):
    strategies = {"Tam tarama (12, %100)": ("100", None), "Scout %25 (12)": ("25", None),
                  "El ile portföy (4, %100)": ("100", HAND), "El ile portföy (4, %25)": ("25", HAND)}
    rows = []
    for run in runs:
        for label, (key, subset) in strategies.items():
            cond = run["conditions"].get(key)
            if not cond or not cond.get("feasible"):
                continue
            candidates = subset or list(cond["models"])
            chosen = select(cond["models"], candidates)
            if chosen is None:
                continue
            name, info = chosen
            tuned = [cond["models"][m] for m in candidates if m in cond["models"]]
            rows.append({"dataset": run["dataset"], "seed": run["seed"], "strategy": label, "model": name,
                         "f1": info["test_f1"],
                         "cpu": sum(t["cpu"] for t in tuned) + (info.get("fit_cpu") or 0.0),
                         "wall": sum(t["wall"] for t in tuned) + (info.get("fit_wall") or 0.0),
                         "peak_mb": max([t["peak_mb"] or 0.0 for t in tuned] + [info.get("fit_peak_mb") or 0.0])})
    return pd.DataFrame(rows)


def default_rows(default_dir, keys):
    from .analyze import load_runs
    from .tables import _stage
    rows = []
    for run in load_runs(default_dir):
        if (run["dataset"], run["seed"]) not in keys:
            continue
        stage = _stage(pd.DataFrame(run["full"]["cv"]), list(run["test"]), run["test"], "f1_weighted")
        if stage:
            rows.append({"dataset": run["dataset"], "seed": run["seed"], "strategy": "Varsayılan tam tarama (12, %100)",
                         "model": stage["top2"][0] if stage.get("top2") else "", "f1": stage["f1"], "cpu": stage["cpu"],
                         "wall": stage["wall"], "peak_mb": stage["memory"]})
    return pd.DataFrame(rows)


def noninferiority(loss, rng):
    loss = np.asarray(loss, float)
    means = loss[rng.integers(0, len(loss), (10000, len(loss)))].mean(axis=1)
    p = stats.wilcoxon(loss - DELTA, alternative="less", zero_method="zsplit").pvalue if np.any(loss - DELTA) else np.nan
    return loss.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), np.percentile(means, 95), p


def analyze(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(args.out_dir, "raw", "*.json")))]
    runs = [r for r in runs if r.get("complete")]
    if not runs:
        raise SystemExit("Tamamlanmış koşu yok.")
    rows = strategy_rows(runs)
    if args.default_dir:
        rows = pd.concat([rows, default_rows(args.default_dir, {(r["dataset"], r["seed"]) for r in runs})])
    rows.to_csv(os.path.join(args.out_dir, "hpo_karsilastirma_kosu.csv"), index=False)
    per = rows.groupby(["strategy", "dataset"]).agg(f1=("f1", "mean"), f1_sd=("f1", "std"), cpu=("cpu", "mean"),
                                                   wall=("wall", "mean"), peak_mb=("peak_mb", "mean"),
                                                   seeds=("seed", "nunique")).reset_index()
    per.round(4).to_csv(os.path.join(args.out_dir, "hpo_karsilastirma_veri_kumesi.csv"), index=False)
    reference = per[per["strategy"] == "Tam tarama (12, %100)"].set_index("dataset")
    rng = np.random.default_rng(2026)
    out = []
    for strategy, group in per.groupby("strategy"):
        if strategy == "Tam tarama (12, %100)":
            continue
        g = group.set_index("dataset")
        common = g.index.intersection(reference.index)
        loss = (reference.loc[common, "f1"] - g.loc[common, "f1"]).to_numpy()
        mean, lo, hi, upper, p = noninferiority(loss, rng)
        out.append({"Strateji": strategy, "Veri kümesi": len(common), "Ort. kayıp": mean, "GA alt": lo, "GA üst": hi,
                    "Tek yönlü üst sınır": upper, "p": p,
                    "CPU hızlanması": reference.loc[common, "cpu"].sum() / g.loc[common, "cpu"].sum(),
                    "Duvar hızlanması": reference.loc[common, "wall"].sum() / g.loc[common, "wall"].sum()})
    summary = pd.DataFrame(out)
    primary = summary["Strateji"].isin(["Scout %25 (12)", "El ile portföy (4, %100)"])
    summary["p (Holm, birincil)"] = np.nan
    if primary.any():
        p = summary.loc[primary, "p"].to_numpy()
        order, adjusted, running = np.argsort(p), np.empty_like(p), 0.0
        for i, idx in enumerate(order):
            running = max(running, min(1.0, (len(p) - i) * p[idx]))
            adjusted[idx] = running
        summary.loc[primary, "p (Holm, birincil)"] = adjusted
    summary["Eşdeğer"] = (summary["Tek yönlü üst sınır"] <= DELTA) & (summary["p (Holm, birincil)"].fillna(summary["p"]) < 0.05)
    summary.round(4).to_csv(os.path.join(args.out_dir, "hpo_karsilastirma_ozet.csv"), index=False)

    lines = ["# HPO'lu karşılaştırma sonuçları", "",
             f"Tamamlanan koşu: {len(runs)} ({per['dataset'].nunique()} veri kümesi); her model {runs[0]['trials']} "
             f"deneme, iç CV {runs[0]['cv']}. Kayıp = HPO'lu tam taramanın seçtiği modelin dış test F1'i − stratejinin.", "",
             "| Strateji | n | Ort. kayıp | Tek yönlü üst sınır | p (Holm) | Eşdeğer | CPU hızlanması |", "|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        p_show = r["p (Holm, birincil)"] if not np.isnan(r["p (Holm, birincil)"]) else r["p"]
        lines.append(f"| {r['Strateji']} | {r['Veri kümesi']} | {r['Ort. kayıp']:.4f} | {r['Tek yönlü üst sınır']:.4f} | "
                     f"{p_show:.4f} | {'Evet' if r['Eşdeğer'] else 'Hayır'} | {r['CPU hızlanması']:.2f}× |")
    if "Varsayılan tam tarama (12, %100)" in set(per["strategy"]):
        d = per[per["strategy"] == "Varsayılan tam tarama (12, %100)"].set_index("dataset")
        common = d.index.intersection(reference.index)
        gain = (reference.loc[common, "f1"] - d.loc[common, "f1"]).to_numpy()
        p12 = stats.wilcoxon(gain, zero_method="zsplit").pvalue if np.any(gain) else np.nan
        lines += ["", f"**H12** — HPO'lu tam tarama − varsayılan tam tarama (dış test F1): ortalama {gain.mean():+.4f}, "
                      f"çift yönlü Wilcoxon p = {p12:.4f} (n = {len(common)}). Maliyet oranı (HPO'lu / varsayılan CPU): "
                      f"{reference.loc[common, 'cpu'].sum() / d.loc[common, 'cpu'].sum():.1f}×. Not: varsayılan koşu 5×5 CV, "
                      "HPO'lu koşu 5×1 CV × deneme sayısı kullanır."]
    lines += ["", "Birincil testler: H10 = Scout %25 (12), H11 = El ile portföy (4, %100); diğer satırlar betimseldir."]
    with open(os.path.join(args.out_dir, "hpo_karsilastirma_rapor.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")

    order = ["Tam tarama (12, %100)", "Scout %25 (12)", "El ile portföy (4, %100)", "El ile portföy (4, %25)",
             "Varsayılan tam tarama (12, %100)"]
    agg = per.groupby("strategy")[["f1", "cpu", "wall", "peak_mb"]].mean().reindex([o for o in order if o in set(per["strategy"])])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    s = summary.set_index("Strateji").reindex([o for o in order[1:] if o in set(summary["Strateji"])])
    axes[0].errorbar(range(len(s)), s["Ort. kayıp"], yerr=[s["Ort. kayıp"] - s["GA alt"], s["GA üst"] - s["Ort. kayıp"]],
                     fmt="o", capsize=4)
    axes[0].axhline(DELTA, color="crimson", ls="--", label="δ = 0.01"); axes[0].axhline(0, color="grey", lw=0.8)
    axes[0].set_xticks(range(len(s)), [t.replace(" (", "\n(") for t in s.index], fontsize=8)
    axes[0].set_ylabel("Kayıp (HPO'lu tam tarama − strateji)"); axes[0].legend(); axes[0].set_title("Doğruluk")
    axes[1].bar(range(len(agg)), agg["cpu"]); axes[1].set_yscale("log")
    axes[1].set_xticks(range(len(agg)), [t.replace(" (", "\n(") for t in agg.index], fontsize=8)
    axes[1].set_ylabel("Ortalama CPU (s, log)"); axes[1].set_title("Maliyet")
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "17_hpo_karsilastirma.png"), dpi=200); plt.close(fig)
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="HPO'lu karşılaştırma deneyi")
    parser.add_argument("command", choices=["run", "analyze"])
    parser.add_argument("--data-dir", default="benchmark_data")
    parser.add_argument("--out-dir", default="hpo_compare")
    parser.add_argument("--default-dir", default="benchmark_results/raw_f1_weighted",
                        help="Varsayılan hiperparametreli ana deney sonuçları (H12 için)")
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--fractions", nargs="*", type=int, default=[100, 25])
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--workers", type=int, default=1,
                        help="Paralel süreç sayısı; CPU süresi geçerli kalır, duvar süresi çakışmadan etkilenir")
    args = parser.parse_args()
    {"run": run, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
