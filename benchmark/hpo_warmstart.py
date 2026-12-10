"""Meta-öğrenmeyle hiperparametre optimizasyonunu sıcak başlatma (Feurer vd., 2015b).

Üç koşul aynı hedef, model, dış bölme, CV katları ve deneme bütçesiyle karşılaştırılır:
  soğuk          : Optuna TPE, önceki bilgi yok
  sıcak-komşu    : profil uzaklığına göre en yakın m kaynak veri kümesinin en iyi ayarları ilk denemeler
  sıcak-rastgele : rastgele m kaynak veri kümesinin en iyi ayarları ilk denemeler (kontrol)

Kaynak ayarları, her veri kümesinin kendi soğuk koşusundan (tohum 0) gelir; hedef ve aynı ailedekiler
her zaman dışlanır (LODO). Seçim yalnızca iç CV ile yapılır; dış test yalnızca belirli bütçelerde,
o ana kadarki en iyi ayar için bir kez hesaplanır.

Önceden belirlenen hipotezler (birincil bütçe b = 10):
  H4  Sıcak-komşunun iç CV pişmanlığı soğuktan düşüktür (tek yönlü Wilcoxon).
  H5  Sıcak-komşunun iç CV pişmanlığı sıcak-rastgeleden düşüktür (komşu bilgisinin katkısı).
  H6  Sıcak-komşunun dış test skoru soğuktan δ = 0.01'den fazla kötü değildir (non-inferiority).

Kullanım:
  python -m benchmark.hpo_warmstart cold --data-dirs benchmark_data benchmark_data_openml --out-dir hpo_results
  python -m benchmark.hpo_warmstart warm --data-dirs benchmark_data benchmark_data_openml \
      --targets-dir benchmark_data --out-dir hpo_results
  python -m benchmark.hpo_warmstart analyze --out-dir hpo_results
"""
import argparse
import glob
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from eautomllite import config, meta
from eautomllite.data import dataset_profile
from eautomllite.evaluation import fit_and_test, make_task, outer_split
from eautomllite.hpo import cv_score
from eautomllite.landmarks import compute_landmarks
from eautomllite.models import get_spec, sample_optuna

from .run import BASE_SEED, grouped_outer_split, make_splits

warnings.filterwarnings("ignore")
DEFAULT_MODELS = ["LightGBM", "RandomForest", "SVM"]
BUDGETS = [5, 10, 20, 30, 50]
# Aranmayan, yalnızca hız için sabitlenen parametreler. SVM'de olasılık kalibrasyonu F1 için gereksizdir
# (tahminler değişmez) ve eğitimi ~5 kat yavaşlatır; max_iter yakınsamayan poly çekirdeklere karşı korumadır.
FIXED_PARAMS = {"SVM": {"probability": False, "max_iter": 1_000_000, "cache_size": 500}}


def load_registries(data_dirs):
    datasets = {}
    for data_dir in data_dirs:
        with open(os.path.join(data_dir, "registry.json"), encoding="utf-8") as stream:
            for name, info in json.load(stream)["datasets"].items():
                datasets[name] = {**info, "data_dir": data_dir}
    return datasets


def prepare(name, info, seed, test_size=0.2, max_rows=None):
    frame = pd.read_csv(os.path.join(info["data_dir"], name + ".csv"))
    groups = frame.pop("__group__").to_numpy() if "__group__" in frame.columns else None
    task = make_task(frame, name, info["target"])
    random_state = BASE_SEED + seed
    if groups is None:
        train_idx, test_idx = outer_split(task, test_size, random_state)
    else:
        train_idx, test_idx = grouped_outer_split(task.y, groups, test_size, random_state)
    if max_rows and groups is None and len(train_idx) > max_rows:
        from sklearn.model_selection import train_test_split
        train_idx, _ = train_test_split(train_idx, train_size=max_rows, stratify=task.y[train_idx],
                                        random_state=random_state)
        train_idx = np.sort(train_idx)
    X_train, y_train = task.X.iloc[train_idx], task.y[train_idx]
    splits = make_splits(y_train, groups[train_idx] if groups is not None else None, config.CV_SPLITS, 1,
                         random_state)
    profile = dataset_profile(task.frame.iloc[train_idx], task.target, name, task.key)
    profile["family"] = info["family"]
    profile["landmarks"] = compute_landmarks(X_train, y_train, seed=random_state)
    return task, train_idx, test_idx, splits, profile, random_state


def optimize(model, task, train_idx, test_idx, splits, metric, trials, random_state, enqueued=()):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space = get_spec(model).hpo_space
    X_train, y_train = task.X.iloc[train_idx], task.y[train_idx]
    history = []

    def objective(trial):
        params = sample_optuna(space, trial)
        started = time.perf_counter()
        try:
            score = cv_score(model, {**params, **FIXED_PARAMS.get(model, {})}, X_train, y_train, splits=splits,
                             metric=metric, seed=random_state)
        except Exception as exc:  # noqa: BLE001
            history.append({"trial": trial.number + 1, "params": params, "score": None, "error": str(exc)[:200],
                            "seconds": time.perf_counter() - started})
            raise optuna.TrialPruned() from exc
        history.append({"trial": trial.number + 1, "params": params, "score": score,
                        "seconds": time.perf_counter() - started})
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    for params in enqueued:
        study.enqueue_trial(params, skip_if_exists=True)
    study.optimize(objective, n_trials=int(trials), show_progress_bar=False)

    tests, best = {}, (-np.inf, None)
    for budget in sorted(set(BUDGETS + [int(trials)])):
        if budget > len(history):
            continue
        for entry in history[:budget]:
            if entry["score"] is not None and entry["score"] > best[0]:
                best = (entry["score"], entry["params"])
        if best[1] is None:
            continue
        key = json.dumps(best[1], sort_keys=True, default=str)
        if key not in tests.setdefault("_cache", {}):
            _, result, _ = fit_and_test(model, X_train, y_train, task.X.iloc[test_idx], task.y[test_idx],
                                        params={**best[1], **FIXED_PARAMS.get(model, {})}, seed=random_state)
            tests["_cache"][key] = result[f"Test_{metric}"]
        tests[str(budget)] = {"inner": best[0], "test": tests["_cache"][key], "params": best[1]}
    tests.pop("_cache", None)
    return history, tests


def save(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, default=str)
    os.replace(path + ".tmp", path)


def run_cold(args):
    datasets = load_registries(args.data_dirs)
    names = args.datasets or list(datasets)
    for name in names:
        is_target = os.path.normpath(datasets[name]["data_dir"]) in args.target_dirs
        seeds = args.seeds if is_target else [0]
        trials = args.trials if is_target else args.source_trials
        for seed in seeds:
            prepared = None
            for model in args.models:
                path = os.path.join(args.out_dir, "cold", f"{name}__{model}__seed{seed}.json")
                if os.path.exists(path):
                    continue
                started = time.perf_counter()
                try:
                    prepared = prepared or prepare(name, datasets[name], seed,
                                                   max_rows=None if is_target else args.source_max_rows)
                    task, train_idx, test_idx, splits, profile, random_state = prepared
                    if not is_target and len(task.classes) > args.source_max_classes:
                        print(f"{name}: ⏭️ kaynak olarak atlandı ({len(task.classes)} sınıf > {args.source_max_classes})")
                        break
                    history, tests = optimize(model, task, train_idx, test_idx, splits, args.metric, trials,
                                              random_state)
                except Exception as exc:  # noqa: BLE001
                    print(f"{name} {model} tohum {seed}: ❌ {exc}")
                    continue
                save(path, {"dataset": name, "model": model, "seed": seed, "condition": "soğuk",
                            "family": datasets[name]["family"], "profile": profile, "history": history,
                            "tests": tests, "metric": args.metric, "trials": trials,
                            "role": "target" if is_target else "source"})
                print(f"{name} {model} tohum {seed}: ✅ soğuk {time.perf_counter() - started:.1f} s")


def source_configs(out_dir):
    sources = {}
    for path in glob.glob(os.path.join(out_dir, "cold", "*__seed0.json")):
        with open(path, encoding="utf-8") as stream:
            run = json.load(stream)
        valid = [h for h in run["history"] if h["score"] is not None]
        if valid:
            best = max(valid, key=lambda h: h["score"])
            sources.setdefault(run["model"], []).append({
                "name": run["dataset"], "family": run["family"], "profile": run["profile"],
                "params": best["params"], "score": best["score"]})
    return sources


def neighbors(profile, candidates, family, m, mode, rng=None):
    eligible = [c for c in candidates if c["family"] != family and c["name"] != profile["dataset"]]
    if rng is not None:
        return [eligible[i] for i in rng.permutation(len(eligible))[:m]]
    target = meta.profile_vector(profile, mode)
    scored = []
    for c in eligible:
        vector = meta.profile_vector(c["profile"], mode)
        if vector is None or target is None or vector.shape != target.shape:
            continue
        scored.append((float(np.mean(np.abs(vector - target))) + 0.10 * (c["profile"]["n_classes"] != profile["n_classes"]), c))
    return [c for _, c in sorted(scored, key=lambda x: x[0])[:m]]


def run_warm(args):
    datasets = load_registries(args.data_dirs)
    sources = source_configs(args.out_dir)
    targets = [n for n, i in datasets.items() if os.path.normpath(i["data_dir"]) in args.target_dirs]
    targets = [n for n in targets if not args.datasets or n in args.datasets]
    for name in targets:
        for seed in args.seeds:
            prepared = None
            for model in args.models:
                for condition in ("sıcak-komşu", "sıcak-rastgele"):
                    tag = "komsu" if condition == "sıcak-komşu" else "rastgele"
                    path = os.path.join(args.out_dir, "warm", f"{name}__{model}__{tag}__seed{seed}.json")
                    if os.path.exists(path):
                        continue
                    started = time.perf_counter()
                    try:
                        prepared = prepared or prepare(name, datasets[name], seed)
                        task, train_idx, test_idx, splits, profile, random_state = prepared
                        rng = np.random.default_rng(random_state + 7) if tag == "rastgele" else None
                        chosen = neighbors(profile, sources.get(model, []), datasets[name]["family"], args.m,
                                           args.profile_mode, rng)
                        history, tests = optimize(model, task, train_idx, test_idx, splits, args.metric,
                                                  args.trials, random_state, [c["params"] for c in chosen])
                    except Exception as exc:  # noqa: BLE001
                        print(f"{name} {model} {condition} tohum {seed}: ❌ {exc}")
                        continue
                    save(path, {"dataset": name, "model": model, "seed": seed, "condition": condition,
                                "family": datasets[name]["family"], "sources": [c["name"] for c in chosen],
                                "profile_mode": args.profile_mode, "m": args.m, "history": history, "tests": tests,
                                "metric": args.metric, "trials": args.trials})
                    print(f"{name} {model} {condition} tohum {seed}: ✅ {time.perf_counter() - started:.1f} s "
                          f"(kaynak: {', '.join(c['name'] for c in chosen)})")


# --------------------------------------------------------------------------- analiz
def _curve(history, trials):
    best, out = -np.inf, []
    for i in range(trials):
        if i < len(history) and history[i]["score"] is not None:
            best = max(best, history[i]["score"])
        out.append(best if np.isfinite(best) else np.nan)
    return out


def analyze(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target_names = {n for n, i in load_registries(args.data_dirs).items()
                    if os.path.normpath(i["data_dir"]) in args.target_dirs} if args.data_dirs else None
    runs = []
    for folder in ("cold", "warm"):
        for path in glob.glob(os.path.join(args.out_dir, folder, "*.json")):
            with open(path, encoding="utf-8") as stream:
                run = json.load(stream)
            if (target_names is None or run["dataset"] in target_names) and run["model"] in args.models:
                runs.append(run)
    frame = pd.DataFrame([{"dataset": r["dataset"], "model": r["model"], "seed": r["seed"], "condition": r["condition"],
                           "curve": _curve(r["history"], r["trials"]), "tests": r["tests"]} for r in runs])
    keys = ["dataset", "model", "seed"]
    complete = frame.groupby(keys)["condition"].nunique()
    complete = complete[complete == 3].index
    frame = frame.set_index(keys).loc[complete].reset_index()
    if frame.empty:
        raise SystemExit("Üç koşulu da tamamlanmış hedef koşu yok.")
    trials = min(len(c) for c in frame["curve"])
    suffix = "_" + "_".join(sorted(frame["model"].unique()))
    rows = []
    for key, group in frame.groupby(keys):
        reference = max(np.nanmax(c[:trials]) for c in group["curve"])
        for _, r in group.iterrows():
            for b in range(1, trials + 1):
                rows.append({**dict(zip(keys, key)), "condition": r["condition"], "budget": b,
                             "regret": reference - r["curve"][b - 1], "kind": "inner"})
            for b, t in r["tests"].items():
                rows.append({**dict(zip(keys, key)), "condition": r["condition"], "budget": int(b), "test": t["test"],
                             "kind": "test"})
    long = pd.DataFrame(rows)
    inner, test = long[long["kind"] == "inner"], long[long["kind"] == "test"]
    os.makedirs(args.out_dir, exist_ok=True)
    per_inner = inner.groupby(["condition", "budget", "dataset"])["regret"].mean().reset_index()
    per_test = test.groupby(["condition", "budget", "dataset"])["test"].mean().reset_index()

    lines = ["# HPO sıcak başlatma sonuçları", "",
             f"Hedef veri kümesi: {frame['dataset'].nunique()}; modeller: {', '.join(sorted(frame['model'].unique()))}; "
             f"tohum: {sorted(int(x) for x in frame['seed'].unique())}; bütçe: {trials} deneme.", ""]
    summary = []
    for budget in [b for b in BUDGETS if b <= trials]:
        wide = per_inner[per_inner["budget"] == budget].pivot(index="dataset", columns="condition", values="regret")
        wt = per_test[per_test["budget"] == budget].pivot(index="dataset", columns="condition", values="test")
        row = {"Bütçe": budget, **{f"Pişmanlık ({c})": wide[c].mean() for c in wide.columns}}
        for other, label in (("soğuk", "H4 p (komşu < soğuk)"), ("sıcak-rastgele", "H5 p (komşu < rastgele)")):
            diff = wide["sıcak-komşu"] - wide[other]
            row[label] = stats.wilcoxon(diff, alternative="less", zero_method="zsplit").pvalue if np.any(diff) else np.nan
        if not wt.empty and {"sıcak-komşu", "soğuk"} <= set(wt.columns):
            loss = (wt["soğuk"] - wt["sıcak-komşu"]).dropna()
            row["Test farkı (komşu − soğuk)"] = -loss.mean()
            row["H6 p (kayıp < 0.01)"] = stats.wilcoxon(loss - 0.01, alternative="less", zero_method="zsplit").pvalue \
                if len(loss) > 4 and np.any(loss - 0.01) else np.nan
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.round(4).to_csv(os.path.join(args.out_dir, f"hpo_ozet{suffix}.csv"), index=False)
    lines.append("| " + " | ".join(summary.columns) + " |")
    lines.append("|" + "---|" * len(summary.columns))
    for _, r in summary.iterrows():
        lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    lines += ["", "İç CV pişmanlığı: aynı (veri kümesi, model, tohum) için üç koşulun ulaştığı en iyi skordan fark.",
              "Birincil bütçe b = 10; diğer bütçeler betimseldir."]
    with open(os.path.join(args.out_dir, f"hpo_rapor{suffix}.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")

    curve = per_inner.groupby(["condition", "budget"])["regret"].agg(["mean", "std", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for condition, group in curve.groupby("condition"):
        se = group["std"] / np.sqrt(group["count"])
        ax.plot(group["budget"], group["mean"], label=condition)
        ax.fill_between(group["budget"], group["mean"] - 1.96 * se, group["mean"] + 1.96 * se, alpha=0.15)
    ax.axvline(10, color="grey", ls=":", lw=1)
    ax.set_xlabel("Deneme sayısı"); ax.set_ylabel("İç CV pişmanlığı (en iyiye uzaklık)")
    ax.set_title("HPO sıcak başlatma: denemeye göre en iyi skorun gelişimi"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, f"13_hpo_sicak_baslatma{suffix}.png"), dpi=200); plt.close(fig)
    print(summary.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="HPO sıcak başlatma deneyi")
    parser.add_argument("command", choices=["cold", "warm", "analyze"])
    parser.add_argument("--data-dirs", nargs="*", default=["benchmark_data"])
    parser.add_argument("--targets-dir", nargs="*", default=["benchmark_data"],
                        help="Hedef (klinik) veri kümelerinin klasörü; diğer klasörler yalnızca kaynak")
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--source-trials", type=int, default=15, help="Kaynak (OpenML) görevlerde deneme sayısı")
    parser.add_argument("--source-max-rows", type=int, default=1000, help="Kaynak görevlerde en fazla dış eğitim satırı")
    parser.add_argument("--source-max-classes", type=int, default=10, help="Bundan çok sınıflı kaynaklar atlanır")
    parser.add_argument("--threads", type=int, default=-1,
                        help="LightGBM/XGBoost iş parçacığı (-1 = tüm çekirdekler; süre bu deneyin sonucu değildir)")
    parser.add_argument("--m", type=int, default=5, help="Sıcak başlatmada aktarılan kaynak ayar sayısı")
    parser.add_argument("--profile-mode", choices=list(meta.PROFILE_MODES), default="base")
    parser.add_argument("--metric", default="f1_weighted")
    parser.add_argument("--out-dir", default="hpo_results")
    args = parser.parse_args()
    args.target_dirs = {os.path.normpath(d) for d in args.targets_dir}
    config.MODEL_THREADS = args.threads
    {"cold": run_cold, "warm": run_warm, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
