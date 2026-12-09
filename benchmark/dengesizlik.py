# -*- coding: utf-8 -*-
"""Sınıf dengesizliğine duyarlı model seçimi: keşifsel çalışma (Aralık 2026).

Soru. Dengesiz büyük klinik veride (a) tüm modellere sınıf ağırlığı vermek ve (b) karar eşiğini iç doğrulamada macro
F1'e göre seçmek, dar aday kümelerinin (el ile portföy, Meta-B) macro F1 kaybını giderir mi ve seçilen modelin azınlık
sınıfı başarımını artırır mı?

Dört dengeleme biçimi (2 × 2):
  Mevcut           Kayıttaki ayarlar (LR, SVM, DT, RF, ET sınıf ağırlıklı; diğerleri değil), karar 0.5 / predict.
  Ağırlık          Tüm modeller sınıf dengeli eğitilir (eautomllite.imbalance), karar 0.5 / predict.
  Eşik             Mevcut modeller, eşik iç doğrulamada macro F1'e göre seçilir.
  Ağırlık + eşik   İkisi birlikte.
Her biçimde aynı koşullar kurulur: Tam tarama (12), Scout %25 (12), El ile %25 ve %100 (4), Meta-B %25 (4).
Seçim macro F1 ile yapılır (ana deneyle aynı kural: en iyiye 0.005 yakın adaylardan en hızlısı).

Bölmeler benchmark.run ile birebir aynıdır (aynı tohumlar, %80/%20 dış bölme, %25 alt örneklem, 5 × 1 CV), bu yüzden
Mevcut biçimi Bölüm 4.17 ve 4.20 koşularını yeniden üretir (analyze bunu ayrıca denetler).

Veriler Bölüm 4.17 ve 4.20'de görüldüğü için çalışma keşifseldir. Bulgular, yeni verilerle yapılacak ön kayıtlı
sınamanın hipotezlerini belirlemek için kullanılır.

Kullanım (proje kök klasöründe):
  python -m benchmark.dengesizlik smoke                 # 2-3 dakikalık deneme (küçük örneklem, tek tohum)
  python -m benchmark.dengesizlik run --datasets sepsis_a nhanes_diyabet ...
  python -m benchmark.dengesizlik run                   # varsayılan: iki klasörün analysis_set'i, tohum 0 1 2
  python -m benchmark.dengesizlik analyze
"""
import argparse
import json
import os
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

from eautomllite import config
from eautomllite.clinical import clinical_metrics, positive_probability
from eautomllite.data import dataset_profile
from eautomllite.evaluation import METRIC_KEYS, classification_metrics, make_task, measure, outer_split
from eautomllite.imbalance import NATIVE, apply_threshold, balancing_method, best_threshold, build_pipeline_for, \
    crossfit_thresholds
from eautomllite.models import default_models

from .run import BASE_SEED, grouped_outer_split, make_splits, subsample

warnings.filterwarnings("ignore")
DATA_DIRS = {"benchmark_data_meta": "4.20", "benchmark_data_buyuk": "4.17"}
RESULTS, ANALYSIS, SMOKE = "dengesizlik_results", "dengesizlik_analysis", "dengesizlik_smoke"
PERCENT, DELTA, B_BOOT, BOOT_SEED, METRIC = 25, 0.01, 10000, 2026, "f1_macro"
HAND = ["LogisticRegression", "RandomForest", "ExtraTrees", "GradientBoosting"]
FITSETS = {"mevcut": False, "agirlikli": True}
VARIANTS = {"Mevcut": ("mevcut", "default"), "Ağırlık": ("agirlikli", "default"),
            "Eşik": ("mevcut", "tuned"), "Ağırlık + eşik": ("agirlikli", "tuned")}
FULL, SCOUT, HAND25, HAND100, META_B = "Tam tarama (12)", "Scout %25 (12)", "El ile %25 (4)", "El ile %100 (4)", \
    "Meta-B %25 (4)"
CLINICAL = ["Sensitivity", "Specificity", "PPV", "NPV", "PR_AUC", "Brier", "Calibration_Slope",
            "Calibration_In_The_Large"]


# ============================================================================= koşu
def _record(name, scores, n_folds, fit_times, usage, error, extra=None):
    complete = len(scores["f1_weighted"]) == n_folds

    def mean(key):
        return float(np.mean(scores[key])) if complete else None

    row = {"Model": name, "CV_F1_Weighted": mean("f1_weighted"),
           "CV_F1_Weighted_SD": float(np.std(scores["f1_weighted"], ddof=1)) if complete and n_folds > 1 else None,
           "CV_F1_Macro": mean("f1_macro"), "CV_Balanced_Accuracy": mean("balanced_accuracy"),
           "Successful_Folds": len(scores["f1_weighted"]), "Total_Folds": n_folds,
           "Fit_Time_Sum(s)": float(np.sum(fit_times)), "CPU(s)": usage.get("cpu_sec"), "Wall(s)": usage.get("wall_sec"),
           "Incremental_Peak_MB": usage.get("incremental_peak_mb"), "Error": error}
    row.update(extra or {})
    return row


def cv_model(name, balanced, X, y, splits, n_repeats, positive, negative, random_state):
    """Bir modelin CV'si: varsayılan karar (predict) ve çapraz uydurmalı eşik; tek uydurma kümesi."""
    n = len(y)
    per_repeat = max(1, len(splits) // max(1, n_repeats))
    oof = np.full((n_repeats, n), np.nan)
    fold_of = np.full((n_repeats, n), -1)
    default = {k: [] for k in METRIC_KEYS}
    fit_times, error = [], ""
    with measure() as usage:
        for i, (tr, va) in enumerate(splits):
            try:
                pipe = build_pipeline_for(name, balanced, random_state)
                started = time.perf_counter()
                pipe.fit(X.iloc[tr], y[tr])
                fit_times.append(time.perf_counter() - started)
                for k, v in classification_metrics(y[va], pipe.predict(X.iloc[va])).items():
                    default[k].append(v)
                prob = positive_probability(pipe, X.iloc[va], positive)
                if prob is None:
                    raise RuntimeError("Model pozitif sınıf olasılığı vermiyor.")
                repeat = min(i // per_repeat, n_repeats - 1)
                oof[repeat, va] = prob
                fold_of[repeat, va] = i
            except Exception as exc:  # noqa: BLE001 - hata satıra yazılır
                error = f"{type(exc).__name__}: {exc}"
                break
    usage = dict(usage)
    tuned = {k: [] for k in METRIC_KEYS}
    fold_thresholds, final = [], None
    truth = (np.asarray(y) == positive).astype(int)
    if not error:
        for r in range(n_repeats):
            mask = fold_of[r] >= 0
            per_fold = crossfit_thresholds(truth[mask], oof[r, mask], fold_of[r, mask])
            for fold, threshold in per_fold.items():
                idx = np.flatnonzero(fold_of[r] == fold)
                pred = apply_threshold(oof[r, idx], threshold, positive, negative)
                for k, v in classification_metrics(y[idx], pred).items():
                    tuned[k].append(v)
                fold_thresholds.append(threshold)
        finals = [best_threshold(truth[fold_of[r] >= 0], oof[r, fold_of[r] >= 0])[0] for r in range(n_repeats)]
        final = float(np.mean(finals))
    rec_default = _record(name, default, len(splits), fit_times, usage, error)
    rec_tuned = _record(name, tuned, len(splits), fit_times, usage, error,
                        {"Threshold": final,
                         "Threshold_Fold_SD": float(np.std(fold_thresholds, ddof=1)) if len(fold_thresholds) > 1 else None})
    return rec_default, rec_tuned


def test_model(name, balanced, X_train, y_train, X_test, y_test, positive, negative, thresholds, random_state):
    """Dış eğitime bir kez fit, dış testte varsayılan karar ve her eşik kaynağıyla değerlendirme."""
    with measure() as usage:
        pipe = build_pipeline_for(name, balanced, random_state)
        started = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_time = time.perf_counter() - started
        pred = pipe.predict(X_test)
        prob = positive_probability(pipe, X_test, positive)
    out = {"CPU(s)": usage["cpu_sec"], "Fit_Time(s)": fit_time, "Incremental_Peak_MB": usage["incremental_peak_mb"]}

    def block(decision, threshold=None):
        res = {"Test_" + k: v for k, v in classification_metrics(y_test, decision).items()}
        res.update(clinical_metrics(y_test, decision, positive, prob))
        res["Threshold"] = threshold
        return res

    out["default"] = block(pred)
    for key, threshold in thresholds.items():
        if threshold is not None and prob is not None:
            out[key] = block(apply_threshold(prob, threshold, positive, negative), threshold)
    return out


def run_one(name, frame, info, models, seed, args):
    groups = frame.pop("__group__").to_numpy() if "__group__" in frame.columns else None
    task = make_task(frame, name, info["target"])
    if len(task.classes) != 2:
        raise ValueError(f"İkili hedef gerekir ({len(task.classes)} sınıf).")
    random_state = BASE_SEED + seed
    if groups is None:
        train_idx, test_idx = outer_split(task, args.test_size, random_state)
    else:
        train_idx, test_idx = grouped_outer_split(task.y, groups, args.test_size, random_state)
    X_train, y_train, X_test, y_test = task.X.iloc[train_idx], task.y[train_idx], task.X.iloc[test_idx], task.y[test_idx]
    train_groups = groups[train_idx] if groups is not None else None
    counts = np.bincount(task.y)
    positive = int(np.argmin(counts))  # pozitif sınıf = azınlık sınıfı (Bölüm 4.20 klinik adımıyla aynı)
    negative = 1 - positive

    profile = dataset_profile(task.frame.iloc[train_idx], task.target, name, task.key)
    profile["family"] = info["family"]
    n_rows = int(min(max(2, round(len(task.y) * PERCENT / 100)), len(train_idx)))
    sub = subsample(np.arange(len(train_idx)), y_train, train_groups, n_rows, random_state + PERCENT)
    stages = {
        "100": (X_train, y_train, make_splits(y_train, train_groups, args.cv_splits, args.cv_repeats, random_state)),
        str(PERCENT): (X_train.iloc[sub], y_train[sub],
                       make_splits(y_train[sub], train_groups[sub] if train_groups is not None else None,
                                   args.cv_splits, args.cv_repeats, random_state)),
    }
    result = {"dataset": name, "seed": seed, "random_state": random_state, "family": info["family"],
              "source": info.get("_source", ""), "rows": len(task.y), "train_rows": len(train_idx),
              "test_rows": len(test_idx), "subsample_rows": len(sub), "classes": task.classes,
              "positive": {"index": positive, "label": task.classes[positive],
                           "share": float(counts[positive] / counts.sum())},
              "models": models, "cv_splits": args.cv_splits, "cv_repeats": args.cv_repeats, "profile": profile,
              "environment": config.environment_info(), "fitsets": {}}
    for fitset, balanced in FITSETS.items():
        entry = {"balancing": {}, "cv": {s: {"default": [], "tuned": []} for s in stages}, "test": {}}
        for model in models:
            method = balancing_method(model) if balanced else "kayıttaki"
            entry["balancing"][model] = method
            if balanced and method == NATIVE:  # yerleşik dengeli modeller iki kümede aynıdır: yeniden koşulmaz
                base = result["fitsets"]["mevcut"]
                for s in stages:
                    for mode in ("default", "tuned"):
                        entry["cv"][s][mode].append(next(r for r in base["cv"][s][mode] if r["Model"] == model))
                entry["test"][model] = base["test"][model]
                continue
            thresholds = {}
            for s, (X_s, y_s, splits) in stages.items():
                rec_d, rec_t = cv_model(model, balanced, X_s, y_s, splits, args.cv_repeats, positive, negative,
                                        random_state)
                entry["cv"][s]["default"].append(rec_d)
                entry["cv"][s]["tuned"].append(rec_t)
                thresholds["tuned" + s] = rec_t.get("Threshold")
            try:
                entry["test"][model] = test_model(model, balanced, X_train, y_train, X_test, y_test, positive, negative,
                                                  thresholds, random_state)
            except Exception as exc:  # noqa: BLE001
                entry["test"][model] = {"error": f"{type(exc).__name__}: {exc}"}
            if args.verbose:
                print(f"    {fitset:9s} {model:18s} tamam")
        result["fitsets"][fitset] = entry
    return result


def load_registries(data_dirs, datasets=None, all_datasets=False):
    out = {}
    for d in data_dirs:
        path = os.path.join(d, "registry.json")
        if not os.path.exists(path):
            print(f"⚠️  {path} bulunamadı, atlandı.")
            continue
        reg = json.load(open(path, encoding="utf-8"))
        keep = list(reg["datasets"]) if all_datasets else reg.get("analysis_set", list(reg["datasets"]))
        for name, info in reg["datasets"].items():
            if (datasets and name in datasets) or (not datasets and name in keep):
                out[name] = dict(info, _dir=d, _source=DATA_DIRS.get(os.path.basename(os.path.normpath(d)), d))
    missing = sorted(set(datasets or []) - set(out))
    if missing:
        print(f"⚠️  Bulunamayan veri kümeleri: {', '.join(missing)}")
    return out


def reference_models(args):
    """Önceki koşularla aynı model listesi (varsa onlardan okunur)."""
    if args.models:
        return args.models
    for d in args.reference_dirs:
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(".json"):
                    return json.load(open(os.path.join(d, f), encoding="utf-8"))["models"]
    return default_models()


def run(args):
    registry = load_registries(args.data_dirs, args.datasets, args.all_datasets)
    if not registry:
        raise SystemExit("Koşulacak veri kümesi yok. --data-dirs ve --datasets değerlerini denetleyin.")
    models = reference_models(args)
    raw_dir = os.path.join(args.out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    print(f"Modeller ({len(models)}): {', '.join(models)}")
    print(f"Veri kümeleri ({len(registry)}): {', '.join(registry)}; tohumlar: {args.seeds}")
    total, done = len(registry) * len(args.seeds), 0
    for name, info in registry.items():
        for seed in args.seeds:
            done += 1
            path = os.path.join(raw_dir, f"{name}__seed{seed}.json")
            if os.path.exists(path):
                print(f"[{done}/{total}] {name} tohum {seed}: zaten var, atlandı")
                continue
            started = time.perf_counter()
            frame = pd.read_csv(os.path.join(info["_dir"], name + ".csv"), low_memory=False)
            if args.max_rows and len(frame) > args.max_rows:
                frame = frame.groupby(info["target"], group_keys=False).sample(
                    frac=args.max_rows / len(frame), random_state=2026).reset_index(drop=True)
            try:
                result = run_one(name, frame, info, models, seed, args)
            except Exception as exc:  # noqa: BLE001
                print(f"[{done}/{total}] {name} tohum {seed}: ❌ {type(exc).__name__}: {exc}")
                continue
            temporary = path + ".tmp"
            with open(temporary, "w", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, default=str)
            os.replace(temporary, path)
            print(f"[{done}/{total}] {name} tohum {seed}: ✅ {(time.perf_counter() - started) / 60:.1f} dk")


# ============================================================================= analiz
def _test_view(test, key):
    """Seçim kuralının okuyacağı test tablosu: {model: {Test_*, klinik ölçütler, CPU(s), Fit_Time(s), ...}}."""
    out = {}
    for model, entry in test.items():
        if "error" in entry or key not in entry:
            continue
        out[model] = dict(entry[key], **{k: entry.get(k) for k in ("CPU(s)", "Fit_Time(s)", "Incremental_Peak_MB")})
    return out


def _v0_run(run):
    """Meta önerisinin hedef profili için benchmark.run biçiminde Mevcut koşusu."""
    fs = run["fitsets"]["mevcut"]
    return {"dataset": run["dataset"], "seed": run["seed"], "family": run["family"], "profile": run["profile"],
            "full": {"cv": fs["cv"]["100"]["default"]}, "test": _test_view(fs["test"], "default")}


def _meta_plans(runs, args):
    """Meta-B adayları (OpenML + Bölüm 4.17 büyük klinik deneyim; hedef ve aynı aile çıkarılır)."""
    try:
        from .analyze import experiences
        from .meta_dengesiz import _histories
        from .meta_eval import _candidates
    except Exception as exc:  # noqa: BLE001
        print(f"⚠️  Meta-B hesaplanamadı ({exc}).")
        return {}
    if not (os.path.isdir(args.sources) and os.path.isdir(args.big_sources)):
        print(f"⚠️  Meta-B atlandı: deneyim tabanı yok ({args.sources}, {args.big_sources}).")
        return {}
    history = _histories(SimpleNamespace(sources=args.sources, big_sources=args.big_sources), METRIC)["B"]
    v0 = [_v0_run(r) for r in runs]
    plans = {}
    for seed in sorted({r["seed"] for r in v0}):
        exp = experiences(v0, seed, METRIC)
        for name, target in exp.items():
            _, plan = _candidates(target, history, list(target["scores"]))
            plans[(name, seed)] = (plan["chosen"], plan["seconds"])
    return plans


def build_rows(runs, plans):
    from .tables import _stage
    rows = []
    for run in runs:
        models = run["models"]
        hand = [m for m in HAND if m in models]
        conditions = {FULL: ("100", models, 0.0), SCOUT: (str(PERCENT), models, 0.0), HAND25: (str(PERCENT), hand, 0.0),
                      HAND100: ("100", hand, 0.0)}
        if (run["dataset"], run["seed"]) in plans:
            chosen, seconds = plans[(run["dataset"], run["seed"])]
            conditions[META_B] = (str(PERCENT), chosen, seconds)
        for variant, (fitset, mode) in VARIANTS.items():
            fs = run["fitsets"][fitset]
            for condition, (stage, candidates, extra) in conditions.items():
                key = "default" if mode == "default" else "tuned" + stage
                test = _test_view(fs["test"], key)
                res = _stage(pd.DataFrame(fs["cv"][stage][mode]), candidates, test, METRIC, extra)
                if not res or res["top2"][0] not in test:
                    continue
                top = test[res["top2"][0]]
                rows.append({"source": run.get("source", ""), "dataset": run["dataset"], "seed": run["seed"],
                             "variant": variant, "condition": condition, "top1": res["top2"][0],
                             "balancing": fs["balancing"].get(res["top2"][0]), "threshold": top.get("Threshold"),
                             "f1_macro": top.get("Test_f1_macro"), "f1_weighted": top.get("Test_f1_weighted"),
                             "balanced_accuracy": top.get("Test_balanced_accuracy"),
                             **{k: top.get(k) for k in CLINICAL}, "cpu": res["cpu"], "candidates": "|".join(candidates),
                             "minority_share": run["positive"]["share"]})
    return pd.DataFrame(rows)


def _boot(values, q):
    values = np.asarray(values, float)
    if len(values) < 2:
        return np.nan
    rng = np.random.default_rng(BOOT_SEED)
    return float(np.percentile(values[rng.integers(0, len(values), (B_BOOT, len(values)))].mean(axis=1), q))


def _wilcoxon(values, alternative):
    values = np.asarray(values, float)
    if len(values) < 2 or not np.any(np.abs(values) > 1e-12):
        return np.nan
    return float(stats.wilcoxon(values, alternative=alternative, zero_method="zsplit").pvalue)


def summarize(per):
    """Her biçim × koşul: aynı biçimin tam taramasına göre kayıp ve Mevcut tam taramaya göre kazanç."""
    def wide(col):
        return per.pivot_table(index="dataset", columns=["variant", "condition"], values=col)

    macro, weighted, cpu = wide("f1_macro"), wide("f1_weighted"), wide("cpu")
    base_macro, base_weighted = macro[("Mevcut", FULL)], weighted[("Mevcut", FULL)]
    rows = []
    for variant in VARIANTS:
        for condition in [FULL, SCOUT, HAND25, HAND100, META_B]:
            if (variant, condition) not in macro.columns:
                continue
            score = macro[(variant, condition)]
            loss = (macro[(variant, FULL)] - score).dropna().to_numpy()
            gain = (score - base_macro).dropna().to_numpy()
            wgain = (weighted[(variant, condition)] - base_weighted).dropna().to_numpy()
            speed = np.exp(np.log(cpu[(variant, FULL)] / cpu[(variant, condition)]).dropna().median())
            rows.append({"variant": variant, "condition": condition, "n": int(score.notna().sum()),
                         "macro_f1": float(score.mean()),
                         "loss": float(loss.mean()) if condition != FULL else 0.0,
                         "loss_upper": _boot(loss, 95) if condition != FULL else np.nan,
                         "loss_over_delta": int((loss > DELTA).sum()) if condition != FULL else 0,
                         "loss_p": _wilcoxon(loss - DELTA, "less") if condition != FULL else np.nan,
                         "gain_vs_current_full": float(gain.mean()), "gain_low": _boot(gain, 2.5),
                         "gain_high": _boot(gain, 97.5), "gain_p": _wilcoxon(gain, "two-sided"),
                         "weighted_change": float(wgain.mean()), "weighted_low": _boot(wgain, 2.5),
                         "cpu_speedup": float(speed)})
    return pd.DataFrame(rows)


def reproduction_check(runs, reference_dirs):
    """Mevcut biçiminin test skorları önceki koşularla aynı mı? (model başına en büyük mutlak fark)"""
    ref = {}
    for d in reference_dirs:
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith(".json"):
                    r = json.load(open(os.path.join(d, f), encoding="utf-8"))
                    ref[(r["dataset"], r["seed"])] = r.get("test", {})
    rows = []
    for run in runs:
        old = ref.get((run["dataset"], run["seed"]))
        if not old:
            continue
        new = _test_view(run["fitsets"]["mevcut"]["test"], "default")
        diffs = [abs(new[m]["Test_f1_macro"] - old[m]["Test_f1_macro"]) for m in new
                 if m in old and old[m].get("Test_f1_macro") is not None]
        if diffs:
            rows.append({"dataset": run["dataset"], "seed": run["seed"], "max_abs_diff": max(diffs)})
    return pd.DataFrame(rows)


def _fmt(v, d=4, signed=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:+.{d}f}" if signed else f"{v:.{d}f}"


def analyze(args):
    from .analyze import load_runs
    runs = load_runs(os.path.join(args.out_dir, "raw"))
    plans = _meta_plans(runs, args)
    data = build_rows(runs, plans)
    os.makedirs(args.analysis_dir, exist_ok=True)
    data.to_csv(os.path.join(args.analysis_dir, "kosu.csv"), index=False)
    numeric = ["f1_macro", "f1_weighted", "balanced_accuracy", *CLINICAL, "cpu", "threshold", "minority_share"]
    per = data.groupby(["source", "dataset", "variant", "condition"])[numeric].mean().reset_index()
    per.round(4).to_csv(os.path.join(args.analysis_dir, "veri_kumesi.csv"), index=False)
    table = summarize(per)
    table.round(4).to_csv(os.path.join(args.analysis_dir, "ozet.csv"), index=False)
    order = {"variant": list(VARIANTS), "condition": [FULL, SCOUT, HAND25, HAND100, META_B]}
    clinical = per.groupby(["variant", "condition"])[CLINICAL + ["threshold"]].mean().reset_index()
    clinical["_v"] = clinical.variant.map(order["variant"].index)
    clinical["_c"] = clinical.condition.map(order["condition"].index)
    clinical = clinical.sort_values(["_v", "_c"]).drop(columns=["_v", "_c"])
    clinical.round(4).to_csv(os.path.join(args.analysis_dir, "klinik_ozet.csv"), index=False)
    by_dataset = per[per.condition.isin([FULL, HAND25])].pivot_table(
        index=["source", "dataset"], columns=["variant", "condition"], values="f1_macro")
    chosen = data[data.condition == FULL].groupby(["variant", "top1"]).size().unstack(fill_value=0)
    chosen = chosen.reindex([v for v in VARIANTS if v in chosen.index])
    chosen.to_csv(os.path.join(args.analysis_dir, "secilen_modeller.csv"))
    repro = reproduction_check(runs, args.reference_dirs)
    if not repro.empty:
        repro.to_csv(os.path.join(args.analysis_dir, "yeniden_uretim.csv"), index=False)

    n_ds, n_runs = per.dataset.nunique(), len(runs)
    lines = ["# Sınıf dengesizliğine duyarlı model seçimi: keşifsel sonuçlar", "",
             f"Veri kümesi: {n_ds} ({', '.join(sorted(per.dataset.unique()))}); koşu: {n_runs}. Seçim ve birincil "
             "ölçüt macro F1. Veriler önceden görüldüğü için sonuçlar keşifseldir; p değerleri düzeltilmemiştir.", "",
             "## Nasıl okunur", "",
             "- **Kayıp:** aynı dengeleme biçimindeki tam taramanın test macro F1'i − koşulun test macro F1'i. Pozitifse koşul "
             f"tam taramadan kötü. Üst sınır tek yönlü %95 bootstrap; δ = {DELTA}.",
             "- **Kazanç:** koşulun test macro F1'i − bugünkü sistemin (Mevcut) tam taramasının test macro F1'i. Pozitifse "
             "bugünkünden iyi.",
             "- **Weighted değişim:** aynı karşılaştırma weighted F1 ile (azınlık sınıfa odaklanmanın genel doğruluğa "
             "maliyeti).", "",
             "## Ana tablo", "",
             "| Biçim | Koşul | Macro F1 | Kayıp | Üst sınır | Kayıp > δ | Kazanç [%95 GA] | Weighted değişim | CPU hızlanması |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {r.variant} | {r.condition} | {_fmt(r.macro_f1)} | {_fmt(r.loss, signed=True)} | "
                     f"{_fmt(r.loss_upper)} | {r.loss_over_delta}/{r.n} | {_fmt(r.gain_vs_current_full, signed=True)} "
                     f"[{_fmt(r.gain_low, signed=True)}, {_fmt(r.gain_high, signed=True)}] | "
                     f"{_fmt(r.weighted_change, signed=True)} | {r.cpu_speedup:.2f}× |")
    lines += ["", "## Klinik ölçütler (seçilen model, dış test, veri kümeleri ortalaması)", "",
              "| Biçim | Koşul | Duyarlılık | Özgüllük | PPV | PR-AUC | Brier | Kalibrasyon farkı | Eşik |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in clinical[clinical.condition.isin([FULL, SCOUT, HAND25, META_B])].itertuples():
        lines.append(f"| {r.variant} | {r.condition} | {_fmt(r.Sensitivity, 3)} | {_fmt(r.Specificity, 3)} | "
                     f"{_fmt(r.PPV, 3)} | {_fmt(r.PR_AUC, 3)} | {_fmt(r.Brier, 3)} | "
                     f"{_fmt(r.Calibration_In_The_Large, 3, True)} | {_fmt(r.threshold, 2)} |")
    lines += ["", "Kalibrasyon farkı: ortalama tahmin edilen risk − gözlenen oran. Sınıf ağırlığı olasılıkları yukarı "
              "çeker; eşik seçimi olasılıkları değiştirmez, yalnızca kararı değiştirir.", "",
              "## Veri kümesi bazında macro F1 (tam tarama / el ile %25, tohum ortalaması)", "",
              "| Kaynak | Veri kümesi | " + " | ".join(f"{v}: tam / el ile" for v in VARIANTS) + " |",
              "|---|---|" + "---|" * len(VARIANTS)]
    for (source, dataset), row in by_dataset.iterrows():
        cells = [f"{_fmt(row.get((v, FULL)), 3)} / {_fmt(row.get((v, HAND25)), 3)}" for v in VARIANTS]
        lines.append(f"| {source} | {dataset} | " + " | ".join(cells) + " |")
    lines += ["", "## Tam taramanın seçtiği modeller (koşu sayısı)", ""]
    if len(chosen):
        lines += ["| Biçim | " + " | ".join(chosen.columns) + " |", "|---" * (len(chosen.columns) + 1) + "|"]
        lines += [f"| {v} | " + " | ".join(str(int(x)) for x in row) + " |" for v, row in chosen.iterrows()]
    if not repro.empty:
        lines += ["", "## Önceki koşuların yeniden üretimi (Mevcut biçimi)", "",
                  f"Model test macro F1'lerinde en büyük mutlak fark: {repro.max_abs_diff.max():.6f} "
                  f"({len(repro)} koşu). Sıfıra yakın değer bölmelerin ve modellerin aynı olduğunu gösterir; kütüphane "
                  "sürümü farklıysa küçük farklar beklenir."]
    if not plans:
        lines += ["", "Not: Meta-B deneyim tabanı bulunamadığı için Meta-B koşulu hesaplanmadı."]
    with open(os.path.join(args.analysis_dir, "dengesizlik_rapor.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n📁 {args.analysis_dir}: dengesizlik_rapor.md, ozet.csv, klinik_ozet.csv, veri_kumesi.csv, kosu.csv")


def smoke(args):
    """Kurulumu denemek için: ilk veri kümesi, tek tohum, en fazla 1.500 satır."""
    registry = load_registries(args.data_dirs, args.datasets, args.all_datasets)
    if not registry:
        raise SystemExit("Deneme için veri kümesi bulunamadı.")
    first = next(iter(registry))
    args.datasets, args.seeds, args.max_rows = [first], [0], args.max_rows or 1500
    args.out_dir, args.analysis_dir = SMOKE, SMOKE + "_analiz"
    args.verbose, args.reference_dirs = True, []  # küçültülmüş veri önceki koşularla karşılaştırılamaz
    print(f"Deneme: {first}, tohum 0, en fazla {args.max_rows} satır → {SMOKE}")
    run(args)
    analyze(args)
    print("\n✅ Deneme tamamlandı. Asıl koşu için 'run' komutunu kullanın (deneme klasörleri silinebilir).")


def main():
    ap = argparse.ArgumentParser(description="Sınıf dengesizliğine duyarlı model seçimi (keşifsel)")
    ap.add_argument("command", choices=["run", "analyze", "smoke"])
    ap.add_argument("--data-dirs", nargs="*", default=list(DATA_DIRS))
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--all-datasets", action="store_true", help="analysis_set yerine registry'deki tüm veri kümeleri")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--max-rows", type=int, default=0, help="Yalnız deneme için: veriyi tabakalı küçült")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--cv-splits", type=int, default=config.CV_SPLITS)
    ap.add_argument("--cv-repeats", type=int, default=1)
    ap.add_argument("--out-dir", default=RESULTS)
    ap.add_argument("--analysis-dir", default=ANALYSIS)
    ap.add_argument("--sources", default="openml_results/raw_f1_weighted")
    ap.add_argument("--big-sources", default="buyuk_results/raw_f1_weighted")
    ap.add_argument("--reference-dirs", nargs="*",
                    default=["meta_dengesiz_results/raw_f1_weighted", "buyuk_results/raw_f1_weighted"])
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    {"run": run, "analyze": analyze, "smoke": smoke}[args.command](args)


if __name__ == "__main__":
    main()
