"""Genişletilmiş deneyim tabanıyla meta-öğrenme değerlendirmesi.

Kaynaklar: OpenML görevleri (benchmark.run --no-test ile koşulmuş) ve isteğe bağlı olarak diğer klinik
veri kümeleri. Hedefler: 19 klinik veri kümesi (tam deney sonuçları). Hedef ve aynı ailedekiler her zaman
kaynaklardan çıkarılır. Tasarım (k = 4, top-k = 3 + keşif, δ = 0.01, Holm) önceden sabittir; hedef
sonuçlarına bakılarak değiştirilmez.

Önceden belirlenen hipotezler:
  H1  Öğrenilmiş portföy (OpenML + klinik) %25 ve %100'de tam taramaya δ = 0.01 ile eşdeğerdir.
  H2  Öğrenilmiş portföyün kaybı el ile portföyden farklı değildir / daha düşüktür (çift yönlü Wilcoxon).
  H3  Kaynak sayısı arttıkça öğrenilmiş portföyün ve meta önerisinin kaybı azalır (Spearman ρ < 0).

Kullanım:
    python -m benchmark.meta_eval --targets benchmark_results/raw_f1_weighted \
        --sources openml_results/raw_f1_weighted --out-dir meta_openml_analysis
"""
import argparse
import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from eautomllite import meta

from .analyze import experiences, load_runs, md_table
from .portfolio import learn_portfolio
from .tables import _stage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
HAND = ["LogisticRegression", "RandomForest", "ExtraTrees", "GradientBoosting"]
CURVE_SIZES = [0, 5, 10, 20, 40, 80]


def _holm(p_values):
    p = np.asarray(p_values, float)
    order, adjusted, running = np.argsort(p), np.empty_like(p), 0.0
    for i, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[index]))
        adjusted[index] = running
    return adjusted


def _eligible(history, target):
    return [h for h in history if h["name"] != target["name"] and h["family"] != target["family"]]


PROFILE_MODE = "base"


def _candidates(target, history, models, k=4, top_k=3):
    sources = _eligible(history, target)
    portfolio, _ = learn_portfolio(sources, models, k)
    plan = meta.recommend(target["profile"], sources, models, top_k, exclude_keys={target["key"]},
                          exclude_families={target["family"]}, profile_mode=PROFILE_MODE)
    return portfolio, plan


def evaluate(targets, sources, metric, rng, random_draws=10):
    rows = []
    source_history = list(experiences(sources, 0, metric).values())
    for seed in sorted({r["seed"] for r in targets}):
        clinical = experiences(targets, seed, metric)
        clinical_history = list(clinical.values())
        for run in (r for r in targets if r["seed"] == seed):
            target = clinical[run["dataset"]]
            models = list(target["scores"])
            port_a, plan_a = _candidates(target, source_history, models)
            port_b, plan_b = _candidates(target, source_history + clinical_history, models)
            port_c, _ = learn_portfolio(_eligible(clinical_history, target), models, 4)
            conditions = {
                "Meta olmadan (12)": (models, 0.0),
                "El ile portföy": ([m for m in HAND if m in models], 0.0),
                "Öğrenilmiş portföy (yalnız klinik)": (port_c, 0.0),
                "Öğrenilmiş portföy (OpenML)": (port_a, 0.0),
                "Öğrenilmiş portföy (OpenML + klinik)": (port_b, 0.0),
                "Meta ile (OpenML)": (plan_a["chosen"], plan_a["seconds"]),
                "Meta ile (OpenML + klinik)": (plan_b["chosen"], plan_b["seconds"]),
            }
            stages = {100: pd.DataFrame(run["full"]["cv"])}
            stages.update({int(p): pd.DataFrame(e["cv"]) for p, e in run["fractions"].items() if e["feasible"]})
            reference = _stage(stages[100], models, run["test"], metric)
            for percent, cv in stages.items():
                for name, (candidates, extra) in conditions.items():
                    result = _stage(cv, candidates, run["test"], metric, extra)
                    if result:
                        rows.append({"dataset": run["dataset"], "seed": seed, "condition": name, "percent": percent,
                                     "loss": reference["f1"] - result["f1"], "cpu": result["cpu"],
                                     "reference_cpu": reference["cpu"], "candidates": "|".join(candidates)})
                draws = [_stage(cv, list(rng.choice(models, size=4, replace=False)), run["test"], metric)
                         for _ in range(random_draws)]
                draws = [d for d in draws if d]
                rows.append({"dataset": run["dataset"], "seed": seed, "condition": "Rastgele (4)", "percent": percent,
                             "loss": float(np.mean([reference["f1"] - d["f1"] for d in draws])),
                             "cpu": float(np.mean([d["cpu"] for d in draws])), "reference_cpu": reference["cpu"],
                             "candidates": ""})
    return pd.DataFrame(rows)


def summarize(rows, delta, rng):
    per = (rows.groupby(["condition", "percent", "dataset"])
           .agg(loss=("loss", "mean"), cpu=("cpu", "sum"), reference=("reference_cpu", "sum")).reset_index())
    out = []
    for (condition, percent), group in per.groupby(["condition", "percent"]):
        x = group["loss"].to_numpy()
        means = x[rng.integers(0, len(x), (10000, len(x)))].mean(axis=1)
        p = stats.wilcoxon(x - delta, alternative="less", zero_method="zsplit").pvalue if np.any(x - delta) else np.nan
        out.append({"Koşul": condition, "Oran": percent, "Veri kümesi": len(x), "Ort. kayıp": x.mean(),
                    "GA alt": np.percentile(means, 2.5), "GA üst": np.percentile(means, 97.5),
                    "Tek yönlü üst sınır": np.percentile(means, 95), "p": p,
                    "CPU hızlanması": group["reference"].sum() / group["cpu"].sum()})
    summary = pd.DataFrame(out)
    summary["p (Holm)"] = np.nan
    for _, group in summary.groupby("Koşul"):
        valid = group["p"].notna()
        summary.loc[group.index[valid], "p (Holm)"] = _holm(group.loc[valid, "p"])
    summary["Eşdeğer"] = (summary["Tek yönlü üst sınır"] <= delta) & (summary["p (Holm)"] < 0.05)
    wide = per.pivot_table(index=["percent", "dataset"], columns="condition", values="loss")
    versus = []
    for percent in sorted(per["percent"].unique()):
        block = wide.loc[percent]
        for condition in [c for c in block.columns if c.startswith(("Öğrenilmiş", "Meta ile"))]:
            pair = block[[condition, "El ile portföy"]].dropna()
            diff = pair[condition] - pair["El ile portföy"]
            p = stats.wilcoxon(diff, zero_method="zsplit").pvalue if np.any(diff) else np.nan
            versus.append({"Oran": percent, "Koşul": condition, "Fark (koşul − el ile)": diff.mean(),
                           "p (çift yönlü)": p, "Veri kümesi": len(pair)})
    return summary, pd.DataFrame(versus)


def learning_curve(targets, sources, metric, rng, samples, percents=(25, 100), seeds=None):
    source_history = list(experiences(sources, 0, metric).values())
    rows = []
    for seed in sorted(seeds if seeds is not None else {r["seed"] for r in targets}):
        clinical = experiences(targets, seed, metric)
        for run in (r for r in targets if r["seed"] == seed):
            target = clinical[run["dataset"]]
            models = list(target["scores"])
            eligible = _eligible(source_history, target)
            stages = {100: pd.DataFrame(run["full"]["cv"])}
            stages.update({int(p): pd.DataFrame(e["cv"]) for p, e in run["fractions"].items() if e["feasible"]})
            reference = _stage(stages[100], models, run["test"], metric)
            for size in sorted({s for s in CURVE_SIZES if s <= len(eligible)} | {len(eligible)}):
                for draw in range(1 if size in (0, len(eligible)) else samples):
                    subset = [eligible[i] for i in rng.permutation(len(eligible))[:size]]
                    portfolio = learn_portfolio(subset, models, 4)[0] if subset else \
                        [m for m in meta.DEFAULT_PORTFOLIO if m in models][:4]
                    plan = meta.recommend(target["profile"], subset, models, 3, exclude_keys={target["key"]},
                                          exclude_families={target["family"]}, profile_mode=PROFILE_MODE)
                    for percent in percents:
                        if percent not in stages:
                            continue
                        for name, candidates in (("Öğrenilmiş portföy", portfolio), ("Meta ile", plan["chosen"])):
                            result = _stage(stages[percent], candidates, run["test"], metric)
                            if result:
                                rows.append({"dataset": run["dataset"], "seed": seed, "percent": percent,
                                             "sources": size, "condition": name,
                                             "loss": reference["f1"] - result["f1"]})
    return pd.DataFrame(rows).drop_duplicates()


def figures(summary, curve, rows, out, delta):
    os.makedirs(out, exist_ok=True)
    order = ["Meta olmadan (12)", "El ile portföy", "Öğrenilmiş portföy (yalnız klinik)",
             "Öğrenilmiş portföy (OpenML)", "Öğrenilmiş portföy (OpenML + klinik)", "Meta ile (OpenML)",
             "Meta ile (OpenML + klinik)", "Rastgele (4)"]
    percents = sorted(summary["Oran"].unique())
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    width = 0.8 / len(order)
    for i, condition in enumerate(order):
        part = summary[summary["Koşul"] == condition].set_index("Oran").reindex(percents)
        x = np.arange(len(percents)) + (i - len(order) / 2 + 0.5) * width
        ax.errorbar(x, part["Ort. kayıp"], yerr=[part["Ort. kayıp"] - part["GA alt"], part["GA üst"] - part["Ort. kayıp"]],
                    fmt="o", capsize=2, ms=4, label=condition)
    ax.axhline(delta, color="crimson", ls="--", label=f"δ = {delta}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(percents)), [f"%{p}" for p in percents])
    ax.set_ylabel("F1 kaybı, dış test (tam tarama − koşul; %95 GA)")
    ax.set_title("Genişletilmiş deneyim tabanıyla aday seçimi")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "11_openml_karsilastirma.png"), dpi=200); plt.close(fig)

    if curve is not None and not curve.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        per_rows = rows.groupby(["condition", "percent", "dataset"])["loss"].mean().reset_index()
        for ax, percent in zip(axes, (25, 100)):
            part = curve[curve["percent"] == percent]
            for condition, group in part.groupby("condition"):
                agg = (group.groupby(["sources", "dataset"])["loss"].mean().reset_index()
                       .groupby("sources")["loss"].agg(["mean", "std", "count"]))
                se = agg["std"].fillna(0) / np.sqrt(agg["count"])
                ax.plot(agg.index, agg["mean"], "o-", label=condition)
                ax.fill_between(agg.index, agg["mean"] - 1.96 * se, agg["mean"] + 1.96 * se, alpha=0.15)
            for condition, style in (("El ile portföy", "--"), ("Rastgele (4)", ":")):
                level = per_rows[(per_rows["condition"] == condition) & (per_rows["percent"] == percent)]["loss"].mean()
                ax.axhline(level, color="black", ls=style, lw=1, label=condition)
            ax.axhline(delta, color="crimson", ls="--", lw=0.8)
            ax.set_title(f"Scout %{percent}"); ax.set_xlabel("Kaynak görev sayısı (OpenML)")
        axes[0].set_ylabel("F1 kaybı, dış test"); axes[1].legend(fontsize=7)
        fig.suptitle("Öğrenmeyi öğrenme eğrisi: deneyim büyüdükçe kayıp")
        fig.tight_layout(); fig.savefig(os.path.join(out, "12_openml_ogrenme_egrisi.png"), dpi=200); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="OpenML deneyim tabanıyla meta-öğrenme değerlendirmesi")
    parser.add_argument("--targets", default="benchmark_results/raw_f1_weighted")
    parser.add_argument("--sources", default="openml_results/raw_f1_weighted")
    parser.add_argument("--out-dir", default="meta_openml_analysis")
    parser.add_argument("--metric", default="f1_weighted")
    parser.add_argument("--delta", type=float, default=0.01)
    parser.add_argument("--curve-samples", type=int, default=3)
    parser.add_argument("--curve-seeds", nargs="*", type=int, help="Öğrenme eğrisi için tohumlar (varsayılan: hepsi)")
    parser.add_argument("--skip-curve", action="store_true")
    parser.add_argument("--profile-mode", choices=list(meta.PROFILE_MODES), default="base",
                        help="Meta önerisinde profil: temel, landmarker veya ikisi (landmarker için add_landmarks)")
    args = parser.parse_args()
    global PROFILE_MODE
    PROFILE_MODE = args.profile_mode

    rng = np.random.default_rng(2026)
    targets, sources = load_runs(args.targets), load_runs(args.sources)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Hedef koşu: {len(targets)}; kaynak görev: {len(sources)}")
    rows = evaluate(targets, sources, args.metric, rng)
    rows.to_csv(os.path.join(args.out_dir, "kosu_bazinda.csv"), index=False)
    summary, versus = summarize(rows, args.delta, rng)
    summary.round(4).to_csv(os.path.join(args.out_dir, "ozet.csv"), index=False)
    versus.round(4).to_csv(os.path.join(args.out_dir, "el_ile_portfoye_karsi.csv"), index=False)
    curve = None
    if not args.skip_curve:
        curve = learning_curve(targets, sources, args.metric, rng, args.curve_samples, seeds=args.curve_seeds)
        curve.to_csv(os.path.join(args.out_dir, "ogrenme_egrisi.csv"), index=False)
    figures(summary, curve, rows, os.path.join(args.out_dir, "figures"), args.delta)

    lines = ["# Meta-öğrenme: OpenML deneyim tabanı", "",
             f"Hedef koşu: {len(targets)}; kaynak görev: {len(sources)}; δ = {args.delta}; k = 4 (önceden sabit).", "",
             "## Eşdeğerlik (tam taramaya göre)", "",
             md_table(summary[["Koşul", "Oran", "Ort. kayıp", "Tek yönlü üst sınır", "p (Holm)", "Eşdeğer",
                               "CPU hızlanması"]], 4), "",
             "## El ile portföye karşı (H2)", "", md_table(versus, 4)]
    if curve is not None and not curve.empty:
        lines += ["", "## Öğrenme eğrisi (H3)", ""]
        for (condition, percent), group in curve.groupby(["condition", "percent"]):
            per = group.groupby(["dataset", "sources"])["loss"].mean().reset_index()
            rho, p = stats.spearmanr(per["sources"], per["loss"])
            lines.append(f"- {condition}, %{percent}: Spearman ρ(kaynak sayısı, kayıp) = {rho:.3f} (p = {p:.4f})")
    with open(os.path.join(args.out_dir, "rapor.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print(summary.round(4).to_string(index=False))
    print(f"\n📁 {args.out_dir}")


if __name__ == "__main__":
    main()
