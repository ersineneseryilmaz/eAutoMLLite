"""Deney sonuçlarının analizi: Scout oranı (non-inferiority, Friedman/Nemenyi) ve meta-öğrenme
(LODO, öğrenme eğrisi, ablation). Tablolar CSV, şekiller PNG, özet rapor Markdown olarak yazılır.

İstatistik birimi VERİ KÜMESİDİR: tohumlar önce veri kümesi içinde ortalanır (sahte tekrar yok).

Kullanım:
    python -m benchmark.analyze --results-dir benchmark_results --metric f1_weighted --delta 0.01
"""
import argparse
import glob
import itertools
import json
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from eautomllite import meta
from eautomllite.evaluation import paired_statistics, select_shortlist

from . import tables as thesis_tables

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Nemenyi kritik değerleri (α = 0.05), Demšar (2006)
NEMENYI_Q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
RNG = np.random.default_rng(2026)
CV_COLUMN = {"f1_weighted": "CV_F1_Weighted", "f1_macro": "CV_F1_Macro", "balanced_accuracy": "CV_Balanced_Accuracy"}
METRIC_LABEL = {"f1_weighted": "F1 (weighted)", "f1_macro": "F1 (macro)", "balanced_accuracy": "Balanced accuracy"}


def load_runs(raw_dir):
    runs = []
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.json"))):
        with open(path, encoding="utf-8") as stream:
            runs.append(json.load(stream))
    if not runs:
        raise SystemExit(f"Sonuç bulunamadı: {raw_dir}")
    return runs


def bootstrap_ci(values, n=10000, upper_only=False):
    values = np.asarray(values, float)
    if len(values) < 2:
        return (np.nan, np.nan)
    means = values[RNG.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    return (np.nan, float(np.percentile(means, 95))) if upper_only else \
        tuple(float(v) for v in np.percentile(means, [2.5, 97.5]))


def _cv_table(records, metric):
    """Seçim skoru analiz metriğinden yeniden kurulur: aynı koşudan weighted ve macro analizleri yapılabilir."""
    table = pd.DataFrame(records)
    table["Selection_Score"] = pd.to_numeric(table[CV_COLUMN[metric]], errors="coerce")
    for column in ("Wall(s)", "CPU(s)", "Fit_Time_Sum(s)", "Incremental_Peak_MB"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    return table


def _usage(table):
    return {"wall": float(table["Wall(s)"].sum()), "cpu": float(table["CPU(s)"].sum()),
            "peak_mb": float(table["Incremental_Peak_MB"].max()) if table["Incremental_Peak_MB"].notna().any()
            else np.nan}


def _scores(table):
    valid = table.dropna(subset=["Selection_Score"])
    return dict(zip(valid["Model"], valid["Selection_Score"]))


def _geomean(values):
    values = np.asarray([v for v in values if v and np.isfinite(v) and v > 0], float)
    return float(np.exp(np.log(values).mean())) if len(values) else np.nan


# ---------------------------------------------------------------------------
# 1) Scout oranı
# ---------------------------------------------------------------------------
def fraction_rows(runs, metric):
    rows = []
    for run in runs:
        full = _cv_table(run["full"]["cv"], metric)
        full_scores = _scores(full)
        full_top2 = select_shortlist(full, 2)
        if not full_top2:
            continue
        full_best = full_top2[0]
        test = {m: v.get(f"Test_{metric}") for m, v in run["test"].items()}
        fit = {m: v.get("Fit_Time(s)") or 0.0 for m, v in run["test"].items()}
        oracle = max(v for v in test.values() if v is not None)
        full_use = _usage(full)
        full_cost = full_use["wall"]
        base = {"dataset": run["dataset"], "seed": run["seed"], "classes": len(run["classes"]),
                "rows": run["rows"], "full_best": full_best, "full_top2": "|".join(full_top2),
                "full_best_test": test.get(full_best), "oracle_test": oracle,
                "full_wall_s": full_use["wall"], "full_cpu_s": full_use["cpu"], "full_peak_mb": full_use["peak_mb"]}
        rows.append({**base, "percent": 100, "feasible": True, "scout_rows": run["train_rows"],
                     "scout_top2": "|".join(full_top2), "scout_selected": full_best, "hit_at_2": 1.0,
                     "top1_agree": 1.0, "top2_overlap": 2, "spearman": 1.0, "kendall": 1.0, "regret": 0.0,
                     "scout_test": test.get(full_best), "cv_speedup": 1.0, "pipeline_speedup": 1.0,
                     "scout_wall_s": full_use["wall"], "scout_cpu_s": full_use["cpu"],
                     "scout_peak_mb": full_use["peak_mb"], "cpu_ratio": 1.0})
        for percent, entry in run["fractions"].items():
            row = {**base, "percent": int(percent), "feasible": entry["feasible"],
                   "scout_rows": entry.get("rows")}
            scout = _cv_table(entry["cv"], metric) if entry["feasible"] else None
            top2 = select_shortlist(scout, 2) if scout is not None else []
            if top2:
                scout_scores = _scores(scout)
                scout_use = _usage(scout)
                selected = top2[0]
                common = [m for m in full_scores if m in scout_scores]
                rho = stats.spearmanr([full_scores[m] for m in common], [scout_scores[m] for m in common])[0] \
                    if len(common) > 2 else np.nan
                tau = stats.kendalltau([full_scores[m] for m in common], [scout_scores[m] for m in common])[0] \
                    if len(common) > 2 else np.nan
                scout_cost = scout_use["wall"]
                regret = (test[full_best] - test[selected]) \
                    if test.get(full_best) is not None and test.get(selected) is not None else np.nan
                row.update(scout_top2="|".join(top2), scout_selected=selected,
                           hit_at_2=float(full_best in top2), top1_agree=float(selected == full_best),
                           top2_overlap=len(set(top2) & set(full_top2)), spearman=rho, kendall=tau,
                           regret=regret, scout_test=test.get(selected),
                           cv_speedup=full_cost / scout_cost if scout_cost else np.nan,
                           pipeline_speedup=(full_cost + fit.get(full_best, 0)) /
                           (scout_cost + sum(fit.get(m, 0) for m in top2)),
                           scout_wall_s=scout_use["wall"], scout_cpu_s=scout_use["cpu"],
                           scout_peak_mb=scout_use["peak_mb"],
                           cpu_ratio=full_use["cpu"] / scout_use["cpu"] if scout_use["cpu"] else np.nan)
            else:
                row.update(feasible=False, error=entry.get("error") or "Scout CV'de geçerli model yok")
            rows.append(row)
    return pd.DataFrame(rows)


def dataset_level(rows):
    feasible = rows[rows["feasible"]]
    level = (feasible.groupby(["dataset", "percent"])
             .agg(classes=("classes", "first"), seeds=("seed", "nunique"), regret=("regret", "mean"),
                  hit_at_2=("hit_at_2", "mean"), top1_agree=("top1_agree", "mean"),
                  top2_overlap=("top2_overlap", "mean"), spearman=("spearman", "mean"),
                  cv_speedup=("cv_speedup", _geomean), pipeline_speedup=("pipeline_speedup", _geomean),
                  full_best_test=("full_best_test", "mean"), scout_test=("scout_test", "mean"),
                  scout_wall_s=("scout_wall_s", "mean"), scout_cpu_s=("scout_cpu_s", "mean"),
                  scout_peak_mb=("scout_peak_mb", "mean"), full_wall_s=("full_wall_s", "mean"),
                  full_cpu_s=("full_cpu_s", "mean"), full_peak_mb=("full_peak_mb", "mean"),
                  cpu_ratio=("cpu_ratio", _geomean))
             .reset_index())
    infeasible = (rows[~rows["feasible"]].groupby(["dataset", "percent"]).size()
                  .rename("infeasible_seeds").reset_index())
    return level.merge(infeasible, on=["dataset", "percent"], how="outer").fillna({"infeasible_seeds": 0})


def fraction_summary(level, delta):
    rows = []
    for percent, group in level.groupby("percent"):
        regrets = group["regret"].dropna().to_numpy()
        low, high = bootstrap_ci(regrets)
        _, upper = bootstrap_ci(regrets, upper_only=True)
        p_value = np.nan
        if percent != 100 and len(regrets) >= 5 and np.any(regrets - delta != 0):
            p_value = float(stats.wilcoxon(regrets - delta, alternative="less", zero_method="zsplit").pvalue)
        rows.append({"percent": percent, "datasets": len(regrets), "mean_regret": regrets.mean(),
                     "median_regret": np.median(regrets), "ci_low": low, "ci_high": high,
                     "upper_95_one_sided": upper, "p_noninferiority": p_value,
                     "non_inferior": bool(percent == 100 or (upper <= delta and p_value < 0.05)),
                     "hit_at_2": group["hit_at_2"].mean(), "top1_agree": group["top1_agree"].mean(),
                     "top2_overlap": group["top2_overlap"].mean(), "spearman": group["spearman"].mean(),
                     "cv_speedup_geomean": _geomean(group["cv_speedup"]),
                     "pipeline_speedup_geomean": _geomean(group["pipeline_speedup"]),
                     "cpu_ratio_geomean": _geomean(group["cpu_ratio"]),
                     "mean_wall_s": group["scout_wall_s"].mean(), "mean_cpu_s": group["scout_cpu_s"].mean(),
                     "mean_peak_mb": group["scout_peak_mb"].mean(),
                     "median_peak_mb": group["scout_peak_mb"].median(),
                     "datasets_with_infeasible_seed": int((group["infeasible_seeds"] > 0).sum())})
    return pd.DataFrame(rows)


def friedman_nemenyi(level, percents):
    wide = level[level["percent"].isin(percents)].pivot(index="dataset", columns="percent", values="regret").dropna()
    if wide.shape[0] < 3 or wide.shape[1] < 3:
        return None
    statistic, p_value = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    ranks = wide.rank(axis=1, method="average").mean()  # düşük pişmanlık = iyi sıra
    k, n = wide.shape[1], wide.shape[0]
    cd = NEMENYI_Q.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * n))
    return {"n_datasets": n, "chi2": float(statistic), "p_value": float(p_value), "avg_ranks": ranks.to_dict(),
            "critical_difference": float(cd)}


# ---------------------------------------------------------------------------
# 2) Meta-öğrenme
# ---------------------------------------------------------------------------
def experiences(runs, seed, metric):
    out = {}
    for run in runs:
        if run["seed"] != seed:
            continue
        full = _cv_table(run["full"]["cv"], metric)
        out[run["dataset"]] = {"key": run["profile"]["dataset_key"], "name": run["dataset"],
                               "family": run["family"], "profile": run["profile"], "scores": _scores(full),
                               "full": full, "test": run["test"], "shortlist": select_shortlist(full, 2)}
    return out


def curve_sizes(max_size):
    """Öğrenme eğrisi için seyrek geçmiş boyutları (her boyutta tüm alt kümeleri denemek pahalıdır)."""
    sizes = {0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20, max_size}
    return sorted(k for k in sizes if k <= max_size)


def meta_analysis(runs, metric, top_k=3, curve_samples=5, seeds=None):
    lodo, ablation, curve = [], [], []
    for seed in sorted(seeds if seeds is not None else {r["seed"] for r in runs}):
        pool_by_target = experiences(runs, seed, metric)
        history = list(pool_by_target.values())
        for name, target in pool_by_target.items():
            scores = target["scores"]
            if len(scores) < 2:
                continue
            pool = list(scores)
            others = [h for h in history if h["name"] != name]
            exclude = dict(exclude_keys={target["key"]}, exclude_families={target["family"]})
            ranking = meta.rank_models(target["profile"], others, pool, **exclude)
            best = max(scores, key=scores.get)
            top1, default = ranking["ordered"][0], ranking["default_order"][0]
            lodo.append({"dataset": name, "seed": seed, "classes": target["profile"]["n_classes"],
                         "sources": len(ranking["sources"]), "true_best": best, "meta_top1": top1,
                         "hit_at_1": float(top1 == best), "hit_at_3": float(best in ranking["ordered"][:3]),
                         "rank_of_best": ranking["ordered"].index(best) + 1,
                         "meta_regret": scores[best] - scores[top1], "default_regret": scores[best] - scores[default],
                         "random_regret": float(np.mean([scores[best] - v for v in scores.values()]))})
            plan = meta.recommend(target["profile"], others, pool, top_k, **exclude)
            full = target["full"]
            meta_selected = (select_shortlist(full[full["Model"].isin(plan["chosen"])], 1) or [None])[0]
            no_meta_selected = target["shortlist"][0]
            fit_cost = pd.to_numeric(full.set_index("Model")["Fit_Time_Sum(s)"], errors="coerce")
            test = {m: v.get(f"Test_{metric}") for m, v in target["test"].items()}
            ablation.append({"dataset": name, "seed": seed, "sources": plan["n_sources"],
                             "candidates": "|".join(plan["chosen"]), "no_meta_model": no_meta_selected,
                             "meta_model": meta_selected, "no_meta_test": test.get(no_meta_selected),
                             "meta_test": test.get(meta_selected),
                             "cv_cost_ratio": float(fit_cost[fit_cost.index.isin(plan["chosen"])].sum()
                                                    / max(fit_cost.sum(), 1e-12))})
            eligible = [h for h in others if h["family"] != target["family"]
                        and h["profile"]["n_classes"] == target["profile"]["n_classes"]]
            for k in curve_sizes(len(eligible)):
                combos = list(itertools.combinations(range(len(eligible)), k))
                picks = [combos[i] for i in RNG.permutation(len(combos))[:curve_samples]]
                for pick in picks:
                    subset = [eligible[i] for i in pick]
                    ordered = meta.rank_models(target["profile"], subset, pool, **exclude)["ordered"]
                    curve.append({"dataset": name, "seed": seed, "classes": target["profile"]["n_classes"],
                                  "history_size": k, "regret": scores[best] - scores[ordered[0]]})
    return pd.DataFrame(lodo), pd.DataFrame(ablation), pd.DataFrame(curve)


# ---------------------------------------------------------------------------
# 3) Şekiller
# ---------------------------------------------------------------------------
def figures(summary, level, friedman, lodo, ablation, curve, out, delta, metric_label):
    os.makedirs(out, exist_ok=True)
    s = summary.sort_values("percent")
    labels = [f"%{p}" for p in s["percent"]]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.errorbar(labels, s["mean_regret"], yerr=[s["mean_regret"] - s["ci_low"], s["ci_high"] - s["mean_regret"]],
                fmt="o-", capsize=4)
    ax.axhline(delta, color="crimson", ls="--", label=f"δ = {delta}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel(f"Pişmanlık (tam veri seçimi − Scout seçimi)\n{metric_label}, dış test")
    ax.set_xlabel("Scout veri oranı")
    ax.set_title("Scout seçiminin tam veriye göre kaybı (%95 GA)")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "1_pismanlik_oran.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    width = 0.27
    x = np.arange(len(s))
    ax.bar(x - width, s["hit_at_2"], width, label="Hit@2 (tam veri en iyisi Scout ilk-2'de)")
    ax.bar(x, s["top1_agree"], width, label="Top-1 aynı")
    ax.bar(x + width, s["top2_overlap"] / 2, width, label="İlk-2 örtüşmesi / 2")
    ax.set_xticks(x, labels); ax.set_ylim(0, 1.05); ax.set_ylabel("Oran")
    ax.set_title("Scout ve tam veri sıralamalarının uyumu"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "2_uyum_oran.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    scout = s[s["percent"] != 100]
    ax.scatter(scout["pipeline_speedup_geomean"], scout["mean_regret"], s=60)
    for _, row in scout.iterrows():
        ax.annotate(f"%{row['percent']}", (row["pipeline_speedup_geomean"], row["mean_regret"]),
                    textcoords="offset points", xytext=(6, 4))
    ax.axhline(delta, color="crimson", ls="--", label=f"δ = {delta}")
    ax.set_xlabel("Hızlanma (tam CV+fit / Scout CV+fit, geometrik ortalama)")
    ax.set_ylabel("Ortalama pişmanlık"); ax.set_title("Maliyet–başarı dengesi"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "3_hiz_pismanlik.png"), dpi=200); plt.close(fig)

    heat = level[level["percent"] != 100].pivot(index="dataset", columns="percent", values="regret")
    fig, ax = plt.subplots(figsize=(6.5, max(4, 0.32 * len(heat) + 1.5)))
    limit = max(np.nanmax(np.abs(heat.to_numpy())), delta) if heat.size else delta
    image = ax.imshow(heat.to_numpy(), cmap="RdYlGn_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(heat.shape[1]), [f"%{c}" for c in heat.columns])
    ax.set_yticks(range(heat.shape[0]), heat.index)
    for (i, j), value in np.ndenumerate(heat.to_numpy()):
        if np.isfinite(value):
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, label="Pişmanlık"); ax.set_title("Veri kümesi bazında pişmanlık (tohum ortalaması)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "4_isi_haritasi.png"), dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, column, title in zip(axes, ["mean_wall_s", "mean_cpu_s", "mean_peak_mb"],
                                 ["Duvar süresi (s)", "CPU süresi (s)", "Tepe bellek artışı (MB)"]):
        ax.bar(labels, s[column], color=["tab:blue"] * (len(s) - 1) + ["tab:grey"])
        ax.set_title(title); ax.grid(axis="y", ls="--", alpha=0.4)
    fig.suptitle("Model seçim aşamasının kaynak kullanımı (veri kümesi ortalaması; %100 = tam veri CV)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "8_zaman_bellek.png"), dpi=200); plt.close(fig)

    if friedman:
        ranks = pd.Series(friedman["avg_ranks"]).sort_values()
        fig, ax = plt.subplots(figsize=(7, 2.4))
        low, high = 1, len(ranks)
        ax.set_xlim(low - 0.3, high + 0.3); ax.set_ylim(0, 1); ax.axis("off")
        ax.hlines(0.75, low, high, color="black")
        for value in range(low, high + 1):
            ax.vlines(value, 0.72, 0.78, color="black"); ax.text(value, 0.82, str(value), ha="center", fontsize=8)
        for i, (name, rank) in enumerate(ranks.items()):
            y = 0.55 - 0.12 * i
            ax.plot([rank, rank], [0.75, y], color="tab:blue"); ax.text(rank + 0.05, y, f"%{name} ({rank:.2f})",
                                                                         va="center", fontsize=8)
        cd = friedman["critical_difference"]
        ax.hlines(0.95, low, low + cd, color="crimson", lw=2)
        ax.text(low + cd / 2, 0.98, f"CD = {cd:.2f}", ha="center", fontsize=8, color="crimson")
        ax.set_title(f"Ortalama sıralar (Friedman p = {friedman['p_value']:.3f}, n = {friedman['n_datasets']})",
                     fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(out, "5_kritik_fark.png"), dpi=200); plt.close(fig)

    if not curve.empty:
        group_classes = curve.groupby("classes")["dataset"].nunique().idxmax()
        sub = curve[curve["classes"] == group_classes]
        per_dataset = sub.groupby(["dataset", "history_size"])["regret"].mean().reset_index()
        agg = per_dataset.groupby("history_size")["regret"].agg(["mean", "std", "count"]).reset_index()
        se = agg["std"] / np.sqrt(agg["count"])
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(agg["history_size"], agg["mean"], "o-", label="Meta öneri (Top-1)")
        ax.fill_between(agg["history_size"], agg["mean"] - 1.96 * se, agg["mean"] + 1.96 * se, alpha=0.2)
        lodo_group = lodo[lodo["classes"] == group_classes]
        ax.axhline(lodo_group.groupby("dataset")["default_regret"].mean().mean(), color="grey", ls="--",
                   label="Sabit varsayılan portföy")
        ax.axhline(lodo_group.groupby("dataset")["random_regret"].mean().mean(), color="black", ls=":",
                   label="Rastgele model")
        ax.set_xlabel("Geçmişteki farklı veri kümesi sayısı"); ax.set_ylabel("İç CV pişmanlığı")
        ax.set_title(f"Öğrenmeyi öğrenme eğrisi ({group_classes} sınıflı görevler)")
        ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(out, "6_ogrenme_egrisi.png"), dpi=200)
        plt.close(fig)

    if not ablation.empty:
        per = ablation.groupby("dataset")[["no_meta_test", "meta_test", "cv_cost_ratio"]].mean().reset_index()
        fig, ax = plt.subplots(figsize=(6.5, max(4, 0.3 * len(per) + 1.5)))
        y = np.arange(len(per))
        ax.barh(y - 0.2, per["no_meta_test"], 0.4, label="No-meta (tüm modeller)")
        ax.barh(y + 0.2, per["meta_test"], 0.4, label="Meta (önerilen adaylar)")
        ax.set_yticks(y, per["dataset"]); ax.set_xlabel(f"Dış test {metric_label}")
        low = np.nanmin(per[["no_meta_test", "meta_test"]].to_numpy())
        ax.set_xlim(max(0, low - 0.05), 1.0); ax.legend(fontsize=8)
        ax.set_title(f"Meta vs No-Meta (ortalama CV maliyeti: %{100 * per['cv_cost_ratio'].mean():.0f})")
        fig.tight_layout(); fig.savefig(os.path.join(out, "7_meta_ablation.png"), dpi=200); plt.close(fig)


# ---------------------------------------------------------------------------
# 4) Rapor
# ---------------------------------------------------------------------------
def md_table(frame, digits=4):
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            return "—" if not np.isfinite(value) else f"{value:.{digits}f}"
        return str(value)
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule] + body)


def write_report(path, summary, friedman, lodo, ablation, delta, metric, runs, curve):
    n_datasets = len({r["dataset"] for r in runs})
    seeds = sorted({r["seed"] for r in runs})
    passing = summary[(summary["percent"] != 100) & summary["non_inferior"]].sort_values("percent")
    lines = [f"# eAutoMLLite deney raporu ({metric})", "",
             f"Veri kümesi: {n_datasets}; tohumlar: {seeds}; modeller: {', '.join(runs[0]['models'])}; "
             f"iç CV: {runs[0]['cv_splits']} kat × {runs[0]['cv_repeats']} tekrar; δ = {delta}.", "",
             "## 1. Scout oranı", "",
             md_table(summary[["percent", "datasets", "mean_regret", "ci_low", "ci_high", "upper_95_one_sided",
                               "p_noninferiority", "non_inferior", "hit_at_2", "top1_agree", "spearman",
                               "pipeline_speedup_geomean", "datasets_with_infeasible_seed"]]), ""]
    if len(passing):
        best = passing.iloc[0]
        lines.append(
            f"**Sonuç:** Önceden belirlenen δ = {delta} sınırıyla non-inferiority sağlayan en küçük oran "
            f"**%{int(best['percent'])}**. Bu oranda Scout seçiminin dış test {metric} kaybı ortalama "
            f"{best['mean_regret']:.4f} (%95 GA {best['ci_low']:.4f} – {best['ci_high']:.4f}; tek yönlü üst sınır "
            f"{best['upper_95_one_sided']:.4f}; Wilcoxon p = {best['p_noninferiority']:.4f}), tam veri en iyi "
            f"modeli Scout ilk-2 listesinde %{100 * best['hit_at_2']:.0f} oranında yer aldı ve süreç "
            f"{best['pipeline_speedup_geomean']:.1f} kat hızlandı.")
    else:
        lines.append(f"**Sonuç:** Hiçbir Scout oranı δ = {delta} için non-inferiority ölçütünü sağlamadı.")
    resources = summary.sort_values("percent")[["percent", "mean_wall_s", "mean_cpu_s", "mean_peak_mb",
                                                 "median_peak_mb", "pipeline_speedup_geomean", "cpu_ratio_geomean"]]
    lines += ["", "### Zaman ve bellek", "", md_table(resources, 3), "",
              "Bellek, ölçüm aralığında ana sürecin RSS artışıdır (nesneye özel değildir); küçük veri kümelerinde "
              "artış birkaç MB düzeyinde kalır ve oranlar gürültülüdür, bu yüzden mutlak değerler raporlanır."]
    if friedman:
        lines += ["", f"Friedman testi (n = {friedman['n_datasets']}): χ² = {friedman['chi2']:.3f}, "
                      f"p = {friedman['p_value']:.4f}; Nemenyi CD = {friedman['critical_difference']:.3f}; "
                      "ortalama sıralar: " + ", ".join(f"%{k}: {v:.2f}" for k, v in friedman["avg_ranks"].items())]
    if not lodo.empty:
        per = lodo.groupby("dataset")[["hit_at_1", "hit_at_3", "rank_of_best", "meta_regret", "default_regret",
                                        "random_regret", "sources"]].mean()
        w = paired_statistics(per["default_regret"], per["meta_regret"])
        lines += ["", "## 2. Meta-öğrenme (LODO)", "",
                  f"Hit@1 = {per['hit_at_1'].mean():.3f}, Hit@3 = {per['hit_at_3'].mean():.3f}, gerçek en iyinin "
                  f"ortalama sırası = {per['rank_of_best'].mean():.2f}. İç CV pişmanlığı: meta "
                  f"{per['meta_regret'].mean():.4f}, varsayılan portföy {per['default_regret'].mean():.4f}, "
                  f"rastgele {per['random_regret'].mean():.4f}. Meta − varsayılan farkı {w['mean_diff']:.4f} "
                  f"(%95 GA {w['ci_low']:.4f} – {w['ci_high']:.4f}; Wilcoxon p = "
                  f"{w['wilcoxon_p'] if w['wilcoxon_p'] is not None else float('nan'):.4f}; negatif = meta daha iyi)."]
    if not ablation.empty:
        per = ablation.groupby("dataset")[["no_meta_test", "meta_test", "cv_cost_ratio"]].mean().dropna()
        a = paired_statistics(per["no_meta_test"], per["meta_test"])
        lines += ["", "## 3. Meta vs No-Meta (dış test)", "",
                  f"Ortalama fark (meta − no-meta) = {a['mean_diff']:.4f} (%95 GA {a['ci_low']:.4f} – "
                  f"{a['ci_high']:.4f}; Wilcoxon p = "
                  f"{a['wilcoxon_p'] if a['wilcoxon_p'] is not None else float('nan'):.4f}); kazanma/kaybetme/eşitlik "
                  f"{a['wins']}/{a['losses']}/{a['ties']}; meta koşulu tam taramanın CV maliyetinin ortalama "
                  f"%{100 * per['cv_cost_ratio'].mean():.0f}'ini kullandı."]
    if not curve.empty:
        lines += ["", "Öğrenme eğrisi: `figures/6_ogrenme_egrisi.png` (geçmiş büyüdükçe pişmanlığın seyri)."]
    lines += ["", "## Yöntem notları", "",
              "- Seçim yalnızca iç CV ile yapıldı; dış test her model için bir kez, yalnızca raporlama amacıyla kullanıldı.",
              "- Pişmanlık = (tam veri iç CV'sinin seçtiği modelin dış test skoru) − (Scout'un seçtiği modelin dış "
              "test skoru); pozitif değer Scout'un kaybıdır.",
              "- İstatistik birimi veri kümesidir; tohumlar veri kümesi içinde ortalandı.",
              "- Meta-öğrenmede hedef veri kümesi ve aynı ailedeki veri kümeleri geçmişten dışlandı; profiller "
              "yalnızca dış eğitimden hesaplandı.",
              "- Veri hazırlığında yapılan düzeltmeler için `dataset_summary.csv` dosyasının notes sütununa bakın."]
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Deney sonuçlarını analiz eder.")
    parser.add_argument("--results-dir", default="benchmark_results")
    parser.add_argument("--metric", choices=list(CV_COLUMN), default="f1_weighted",
                        help="Analiz/seçim metriği (aynı ham sonuçlardan yeniden hesaplanır)")
    parser.add_argument("--raw-name", default="raw_f1_weighted", help="Ham sonuç klasörü adı")
    parser.add_argument("--delta", type=float, default=0.01, help="Non-inferiority sınırı (deneyden ÖNCE belirleyin)")
    parser.add_argument("--meta-top-k", type=int, default=3)
    parser.add_argument("--curve-samples", type=int, default=5)
    parser.add_argument("--skip-meta", action="store_true")
    parser.add_argument("--meta-seeds", nargs="*", type=int, help="Meta analizinde kullanılacak tohumlar (varsayılan: hepsi)")
    args = parser.parse_args()

    runs = load_runs(os.path.join(args.results_dir, args.raw_name))
    out = os.path.join(args.results_dir, f"analysis_{args.metric}_delta{args.delta:g}")
    os.makedirs(out, exist_ok=True)
    rows = fraction_rows(runs, args.metric)
    level = dataset_level(rows)
    summary = fraction_summary(level, args.delta)
    percents = sorted(p for p in level["percent"].unique() if p != 100)
    friedman = friedman_nemenyi(level, percents)
    rows.to_csv(os.path.join(out, "oran_kosu_bazinda.csv"), index=False)
    level.to_csv(os.path.join(out, "oran_veri_kumesi_bazinda.csv"), index=False)
    summary.to_csv(os.path.join(out, "oran_ozet.csv"), index=False)
    if friedman:
        with open(os.path.join(out, "friedman_nemenyi.json"), "w", encoding="utf-8") as stream:
            json.dump(friedman, stream, indent=2, default=str)

    lodo = ablation = curve = pd.DataFrame()
    if not args.skip_meta:
        lodo, ablation, curve = meta_analysis(runs, args.metric, args.meta_top_k, args.curve_samples,
                                              args.meta_seeds)
        lodo.to_csv(os.path.join(out, "meta_lodo.csv"), index=False)
        ablation.to_csv(os.path.join(out, "meta_ablation.csv"), index=False)
        curve.to_csv(os.path.join(out, "meta_ogrenme_egrisi.csv"), index=False)

    table_rows = thesis_tables.run_rows(runs, args.metric, args.meta_top_k)
    table_rows.to_csv(os.path.join(out, "tablo_kosu_bazinda.csv"), index=False)
    datasets = thesis_tables.dataset_tables(table_rows)
    overall = thesis_tables.summary_tables(table_rows)
    comparison = thesis_tables.comparison_table(table_rows)
    thesis_tables.write_excel(os.path.join(out, f"tez_tablolari_{args.metric}.xlsx"), overall, datasets, comparison,
                              thesis_tables.TABLE_NOTES)

    label = METRIC_LABEL[args.metric]
    figures(summary, level, friedman, lodo, ablation, curve, os.path.join(out, "figures"), args.delta, label)
    write_report(os.path.join(out, "rapor.md"), summary, friedman, lodo, ablation, args.delta, args.metric, runs,
                 curve)
    with open(os.path.join(out, "rapor.md"), "a", encoding="utf-8") as stream:
        stream.write("\n## 4. Tez tablosu (veri kümeleri ortalaması)\n\n")
        stream.write(md_table(overall, 4) + "\n\n")
        stream.write(md_table(comparison, 4) + "\n\n")
        stream.write("Veri kümesi bazındaki tablolar: `tez_tablolari_" + args.metric + ".xlsx`.\n")
    print(summary.to_string(index=False))
    print(f"\n📁 Çıktılar: {out}")


if __name__ == "__main__":
    main()
