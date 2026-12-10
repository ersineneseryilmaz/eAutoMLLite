# -*- coding: utf-8 -*-
"""Açıklanabilirlik (XAI) değerlendirmesi: SHAP tabanlı öznitelik seçiminin başarım ve maliyete etkisi.

Ana deneyle aynı 19 veri kümesi ve aynı 5 dış bölme (random_state = 1000 + tohum; parkinsons'ta kişi
gruplu bölme) kullanılır. Her bölmede iki açıklanabilir model (RandomForest: TreeSHAP,
LogisticRegression: KernelSHAP) için:

  1. Tüm özniteliklerle eğitim → dış test weighted / macro F1, eğitim süresi.
  2. Önem sıralaması YALNIZCA dış eğitim verisiyle çıkarılır:
       SHAP (eautomllite.xai.original_importance), permutation importance (F1 weighted, 5 tekrar),
       LIME (10 eğitim örneğinin |ağırlık| ortalaması).
  3. Top-K (K = 3, 5 ve özniteliklerin %50'si) ile yeniden eğitim:
       SHAP Top-K, permutation Top-K ve rastgele K (3 çekilişin ortalaması, taban çizgisi).
  4. Açıklama kalitesi: SHAP ile permutation sıralamaları arasında Spearman r_s, SHAP–LIME Top-5 örtüşmesi,
     tohumlar arasında SHAP Top-5 kararlılığı (Jaccard).

Kullanım:
  python -m benchmark.xai_eval --data-dir benchmark_data --out xai_results [--jobs 4]
  python -m benchmark.xai_eval --analyze xai_results
"""
import argparse
import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

MODELS = ["RandomForest", "LogisticRegression"]
SEEDS = [0, 1, 2, 3, 4]
DELTA = 0.01


def k_values(p):
    ks = sorted({3, 5, max(1, math.ceil(p / 2))})
    return [k for k in ks if k < p]


def lime_global(pipe, X, class_names, seed, n_instances=10, top=None):
    from eautomllite.xai import lime_local
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_instances, len(X)), replace=False)
    weights = {}
    for i in idx:
        table, _ = lime_local(pipe, X, int(i), top or X.shape[1] * 3, class_names, seed)
        for f, w in table.groupby("feature")["abs_weight"].sum().items():
            weights[f] = weights.get(f, 0.0) + w
    return pd.Series(weights).reindex(X.columns).fillna(0.0).sort_values(ascending=False)


def one(args):
    name, data_dir, seed = args
    from sklearn.inspection import permutation_importance
    from scipy.stats import spearmanr
    from benchmark.run import BASE_SEED, grouped_outer_split
    from eautomllite.evaluation import fit_and_test, make_task, outer_split
    from eautomllite.xai import original_importance

    registry = json.load(open(os.path.join(data_dir, "registry.json"), encoding="utf-8"))["datasets"]
    frame = pd.read_csv(os.path.join(data_dir, name + ".csv"))
    groups = frame.pop("__group__").to_numpy() if "__group__" in frame.columns else None
    task = make_task(frame, name, registry[name]["target"])
    rs = BASE_SEED + seed
    tr, te = (outer_split(task, 0.2, rs) if groups is None else grouped_outer_split(task.y, groups, 0.2, rs))
    Xtr, ytr, Xte, yte = task.X.iloc[tr], task.y[tr], task.X.iloc[te], task.y[te]
    p = Xtr.shape[1]
    rows, ranks = [], []

    def fit(model, cols, label, k):
        _, res, _ = fit_and_test(model, Xtr[cols], ytr, Xte[cols], yte, seed=rs)
        return {"dataset": name, "seed": seed, "model": model, "secim": label, "K": k, "n_features": len(cols),
                "p": p, "test_f1_weighted": res["Test_f1_weighted"], "test_f1_macro": res["Test_f1_macro"],
                "fit_s": res["Fit_Time(s)"], "cpu_s": res["CPU(s)"], "inc_peak_mb": res["Incremental_Peak_MB"]}

    for model in MODELS:
        pipe, full, _ = fit_and_test(model, Xtr, ytr, Xte, yte, seed=rs)
        rows.append(fit(model, list(Xtr.columns), "Tümü", p))
        t0 = time.perf_counter()
        shap_tab = original_importance(pipe, Xtr, ytr, rs)
        shap_s = time.perf_counter() - t0
        shap_rank = list(shap_tab["feature"])
        shap_rank += [c for c in Xtr.columns if c not in shap_rank]
        t0 = time.perf_counter()
        n = min(300, len(Xtr))
        pos = np.random.default_rng(rs).choice(len(Xtr), size=n, replace=False)
        perm = permutation_importance(pipe, Xtr.iloc[pos], ytr[pos], n_repeats=5, random_state=rs,
                                      scoring="f1_weighted")
        perm_s = time.perf_counter() - t0
        perm_series = pd.Series(perm.importances_mean, index=Xtr.columns).sort_values(ascending=False)
        t0 = time.perf_counter()
        try:
            lime_series = lime_global(pipe, Xtr, task.classes, rs)
            lime_top5 = set(lime_series.index[:5])
        except Exception:  # noqa: BLE001
            lime_series, lime_top5 = None, set()
        lime_s = time.perf_counter() - t0
        shap_vals = shap_tab.set_index("feature")["importance"].reindex(Xtr.columns).fillna(0.0)
        rho = spearmanr(shap_vals.values, perm_series.reindex(Xtr.columns).values).correlation
        ranks.append({"dataset": name, "seed": seed, "model": model, "p": p,
                      "shap_kaynak": shap_tab["source"].iloc[0], "shap_s": shap_s, "perm_s": perm_s, "lime_s": lime_s,
                      "spearman_shap_perm": rho,
                      "shap_lime_top5_ortusme": len(set(shap_rank[:5]) & lime_top5) / 5 if lime_top5 else np.nan,
                      "shap_top5": "|".join(map(str, shap_rank[:5])), "shap_top3": "|".join(map(str, shap_rank[:3]))})
        for k in k_values(p):
            rows.append(fit(model, shap_rank[:k], "SHAP Top-K", k))
            rows.append(fit(model, list(perm_series.index[:k]), "Permutation Top-K", k))
            rnd = [fit(model, list(np.random.default_rng(rs + 17 * r + k).choice(Xtr.columns, k, replace=False)),
                       "Rastgele K", k) for r in range(3)]
            avg = rnd[0].copy()
            for key in ("test_f1_weighted", "test_f1_macro", "fit_s", "cpu_s", "inc_peak_mb"):
                avg[key] = float(np.mean([r[key] for r in rnd]))
            rows.append(avg)
    return rows, ranks


def run(data_dir, out, jobs):
    registry = json.load(open(os.path.join(data_dir, "registry.json"), encoding="utf-8"))["datasets"]
    work = [(name, data_dir, s) for name in registry for s in SEEDS]
    rows, ranks = [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (r, k) in enumerate(pool.map(one, work), 1):
            rows += r
            ranks += k
            print(f"[{i}/{len(work)}] {r[0]['dataset']} tohum {r[0]['seed']}", flush=True)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "xai_kosu.csv"), index=False)
    pd.DataFrame(ranks).to_csv(os.path.join(out, "xai_aciklama.csv"), index=False)


# ------------------------------------------------------------------ analiz
def ni(losses, delta=DELTA, n_boot=10000, seed=0):
    from scipy.stats import wilcoxon
    L = np.asarray(losses, float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(L, size=(n_boot, len(L)), replace=True).mean(axis=1)
    upper = float(np.quantile(boots, 0.95))
    p = float(wilcoxon(L - delta, alternative="less", zero_method="zsplit").pvalue)
    return float(L.mean()), upper, p


def holm(ps):
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def analyze(out):
    runs = pd.read_csv(os.path.join(out, "xai_kosu.csv"))
    expl = pd.read_csv(os.path.join(out, "xai_aciklama.csv"))
    full = runs[runs.secim == "Tümü"].set_index(["dataset", "seed", "model"])
    table = []
    for model in MODELS:
        for label in ("SHAP Top-K", "Permutation Top-K", "Rastgele K"):
            for kname, pick in (("K=5", lambda d: d[d.K == 5]), ("K=%50", lambda d: d[d.K == np.ceil(d.p / 2)])):
                sub = pick(runs[(runs.model == model) & (runs.secim == label)]).set_index(["dataset", "seed", "model"])
                if sub.empty:
                    continue
                f = full.loc[sub.index]
                per_ds = pd.DataFrame({
                    "loss_w": f.test_f1_weighted.values - sub.test_f1_weighted.values,
                    "loss_m": f.test_f1_macro.values - sub.test_f1_macro.values,
                    "fit_ratio": f.fit_s.values / sub.fit_s.values,
                    "feat_ratio": sub.n_features.values / sub.p.values}, index=sub.index).groupby(level="dataset").mean()
                mw, uw, pw = ni(per_ds.loss_w)
                mm, um, pm = ni(per_ds.loss_m)
                table.append({"model": model, "secim": label, "K": kname, "n_veri": len(per_ds),
                              "oznitelik_orani": per_ds.feat_ratio.mean(), "weighted_kayip": mw, "weighted_ust": uw,
                              "weighted_p": pw, "macro_kayip": mm, "macro_ust": um, "macro_p": pm,
                              "egitim_hizlanma_medyan": per_ds.fit_ratio.median()})
    t = pd.DataFrame(table)
    for model in MODELS:  # Holm: her model için SHAP ve permutation Top-K satırları bir aile
        m = (t.model == model) & (t.secim != "Rastgele K")
        t.loc[m, "weighted_holm"] = holm(t.loc[m, "weighted_p"].values)
        t.loc[m, "macro_holm"] = holm(t.loc[m, "macro_p"].values)
    t["weighted_esdeger"] = (t.weighted_ust < DELTA) & (t.weighted_holm < 0.05)
    t["macro_esdeger"] = (t.macro_ust < DELTA) & (t.macro_holm < 0.05)
    t.round(4).to_csv(os.path.join(out, "xai_esdegerlik.csv"), index=False)

    def jacc(series):
        sets = [set(s.split("|")) for s in series]
        pairs = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]]
        return np.mean(pairs) if pairs else np.nan
    stab = expl.groupby(["model", "dataset"]).shap_top5.apply(jacc).groupby("model").agg(["mean", "median"])
    qual = expl.groupby("model").agg(spearman_ort=("spearman_shap_perm", "mean"),
                                     spearman_medyan=("spearman_shap_perm", "median"),
                                     lime_ortusme=("shap_lime_top5_ortusme", "mean"),
                                     shap_s=("shap_s", "median"), perm_s=("perm_s", "median"),
                                     lime_s=("lime_s", "median"))
    qual = qual.join(stab.rename(columns={"mean": "kararlilik_jaccard_ort", "median": "kararlilik_jaccard_medyan"}))
    qual.round(4).to_csv(os.path.join(out, "xai_aciklama_ozet.csv"))
    # SHAP Top-K'nın rastgele K'ya üstünlüğü (macro F1, veri kümesi ortalaması, tek yönlü Wilcoxon)
    from scipy.stats import wilcoxon
    sup = []
    for model in MODELS:
        for kname in ("K=5", "K=%50"):
            d = runs[runs.model == model]
            d = d[d.K == 5] if kname == "K=5" else d[d.K == np.ceil(d.p / 2)]
            piv = d.groupby(["dataset", "secim"]).test_f1_macro.mean().unstack()
            diff = (piv["SHAP Top-K"] - piv["Rastgele K"]).dropna()
            sup.append({"model": model, "K": kname, "n_veri": len(diff), "ort_fark_macro": diff.mean(),
                        "kazanma": (diff > 0).mean(), "p": wilcoxon(diff, alternative="greater", zero_method="zsplit").pvalue})
    pd.DataFrame(sup).round(4).to_csv(os.path.join(out, "xai_rastgeleye_ustunluk.csv"), index=False)
    pd.set_option("display.width", 250)
    print(t.round(4).to_string(index=False))
    print(qual.round(3).to_string())
    print(pd.DataFrame(sup).round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="benchmark_data")
    ap.add_argument("--out", default="xai_results")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--analyze", metavar="KLASOR")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.analyze)
    else:
        run(a.data_dir, a.out, a.jobs)
        analyze(a.out)
