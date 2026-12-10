"""Tez tabloları: veri kümesi oranına göre seçilen ilk 2 algoritma, F1, CPU, duvar süresi, bellek.

İki koşul aynı ham sonuçlardan hesaplanır:
- Meta olmadan: Scout (veya %100'de tam veri) iç CV'si TÜM aday modelleri tarar.
- Meta ile: aktif meta-öğrenme, hedef veri kümesi ve aynı ailedekiler dışarıda bırakılarak diğer veri
  kümelerinin deneyimlerinden aday listesi önerir (LODO); iç CV yalnızca bu adayları tarar.
  Her modelin CV'si aynı katlarda bağımsız yürütüldüğünden meta koşulunun skorları ve maliyetleri,
  aynı tablonun önerilen adaylara ait satırlarıdır; öneri süresi maliyete eklenir.

Maliyet tanımı (her iki koşulda aynı): model seçim aşamasının iç CV'si + seçilen ilk 2 modelin
dış eğitimin tamamıyla final eğitimi ve dış test tahmini. Bellek, bu adımlardaki en yüksek süreç
RSS artışıdır. F1 skoru, ilk 2'nin birincisinin (seçilen modelin) dış test skorudur.
"""
import collections

import numpy as np
import pandas as pd

from eautomllite import meta
from eautomllite.evaluation import select_shortlist

HEADERS = ["Veri Seti Oranı", "Seçilen İlk 2 Algoritma", "F1 Skoru", "CPU Süresi (s)", "Duvar Saati Süresi (s)",
           "Bellek Tüketimi (MB)"]


def _stage(cv, candidates, test, metric, extra_seconds=0.0):
    from .analyze import CV_COLUMN
    table = cv[cv["Model"].isin(candidates)].copy()
    table["Selection_Score"] = pd.to_numeric(table[CV_COLUMN[metric]], errors="coerce")
    top2 = select_shortlist(table, 2)
    if not top2:
        return None
    final = [test.get(m, {}) for m in top2]
    peaks = list(pd.to_numeric(table["Incremental_Peak_MB"], errors="coerce").dropna())
    peaks += [f.get("Incremental_Peak_MB") for f in final if f.get("Incremental_Peak_MB") is not None]
    return {"top2": top2, "f1": test.get(top2[0], {}).get(f"Test_{metric}"),
            "f1_second": test.get(top2[1], {}).get(f"Test_{metric}") if len(top2) > 1 else None,
            "cpu": float(pd.to_numeric(table["CPU(s)"], errors="coerce").sum()
                         + sum(f.get("CPU(s)") or 0 for f in final) + extra_seconds),
            "wall": float(pd.to_numeric(table["Wall(s)"], errors="coerce").sum()
                          + sum(f.get("Fit_Time(s)") or 0 for f in final) + extra_seconds),
            "memory": float(max(peaks)) if peaks else np.nan, "candidates": len(table)}


def run_rows(runs, metric, top_k=3):
    from .analyze import experiences
    rows = []
    for seed in sorted({r["seed"] for r in runs}):
        pool = experiences(runs, seed, metric)
        history = list(pool.values())
        for run in (r for r in runs if r["seed"] == seed):
            name = run["dataset"]
            target = pool[name]
            models = list(target["scores"]) or run["models"]
            others = [h for h in history if h["name"] != name]
            plan = meta.recommend(target["profile"], others, models, top_k,
                                  exclude_keys={target["key"]}, exclude_families={target["family"]})
            stages = {100: pd.DataFrame(run["full"]["cv"])}
            for percent, entry in run["fractions"].items():
                if entry["feasible"]:
                    stages[int(percent)] = pd.DataFrame(entry["cv"])
            for condition, candidates, extra in (("Meta olmadan", models, 0.0),
                                                 ("Meta ile", plan["chosen"], plan["seconds"])):
                for percent in sorted(set(int(p) for p in run["fractions"]) | {100}):
                    base = {"dataset": name, "seed": seed, "condition": condition, "percent": percent,
                            "meta_sources": plan["n_sources"] if condition == "Meta ile" else None}
                    result = _stage(stages[percent], candidates, run["test"], metric, extra) \
                        if percent in stages else None
                    rows.append({**base, "feasible": result is not None, **(result or {})})
    return pd.DataFrame(rows)


def _pair(values):
    counts = collections.Counter(", ".join(v) for v in values if isinstance(v, list))
    if not counts:
        return "—"
    pair, count = counts.most_common(1)[0]
    return f"{pair} ({count}/{len(values)})" if len(values) > 1 else pair


def _mean_sd(values, digits):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if values.empty:
        return "—"
    return f"{values.mean():.{digits}f}" + (f" ± {values.std():.{digits}f}" if len(values) > 1 else "")


def dataset_tables(rows):
    out = []
    for (name, condition, percent), group in rows.groupby(["dataset", "condition", "percent"], sort=False):
        feasible = group[group["feasible"]]
        out.append({"Veri Kümesi": name, "Koşul": condition, "Veri Seti Oranı": f"%{percent}", "_percent": percent,
                    "Seçilen İlk 2 Algoritma": _pair(list(feasible["top2"])) if len(feasible) else
                    "Uygulanamadı (sınıf/grup başına örnek yetersiz)",
                    "F1 Skoru": _mean_sd(feasible["f1"], 4), "CPU Süresi (s)": _mean_sd(feasible["cpu"], 2),
                    "Duvar Saati Süresi (s)": _mean_sd(feasible["wall"], 2),
                    "Bellek Tüketimi (MB)": _mean_sd(feasible["memory"], 2),
                    "Uygulanabilen Tohum": f"{len(feasible)}/{len(group)}"})
    table = pd.DataFrame(out).sort_values(["Veri Kümesi", "Koşul", "_percent"], ascending=[True, False, True])
    return table.drop(columns="_percent")


def summary_tables(rows):
    """Veri kümeleri ortalaması (önce veri kümesi içinde tohum ortalaması alınır)."""
    feasible = rows[rows["feasible"]].copy()
    per_dataset = (feasible.groupby(["condition", "percent", "dataset"])[["f1", "cpu", "wall", "memory"]]
                   .mean().reset_index())
    out = []
    for (condition, percent), group in per_dataset.groupby(["condition", "percent"]):
        picks = collections.Counter(m for top2 in feasible[(feasible["condition"] == condition)
                                                         & (feasible["percent"] == percent)]["top2"] for m in top2)
        common = ", ".join(f"{m} ({c})" for m, c in picks.most_common(2))
        out.append({"Koşul": condition, "Veri Seti Oranı": f"%{percent}", "_percent": percent,
                    "Seçilen İlk 2 Algoritma": f"En sık: {common}",
                    "F1 Skoru": _mean_sd(group["f1"], 4), "CPU Süresi (s)": _mean_sd(group["cpu"], 2),
                    "Duvar Saati Süresi (s)": _mean_sd(group["wall"], 2),
                    "Bellek Tüketimi (MB)": _mean_sd(group["memory"], 2), "Veri Kümesi Sayısı": len(group)})
    table = pd.DataFrame(out).sort_values(["Koşul", "_percent"], ascending=[False, True])
    return table.drop(columns="_percent")


def comparison_table(rows):
    feasible = rows[rows["feasible"]]
    per = (feasible.groupby(["condition", "percent", "dataset"])[["f1", "cpu", "wall", "memory"]].mean()
           .unstack("condition"))
    per.columns = [f"{metric}|{condition}" for metric, condition in per.columns]
    per = per.dropna().reset_index()
    out = []
    for percent, group in per.groupby("percent"):
        out.append({"Veri Seti Oranı": f"%{percent}", "Veri Kümesi": len(group),
                    "F1 (meta olmadan)": group["f1|Meta olmadan"].mean(), "F1 (meta ile)": group["f1|Meta ile"].mean(),
                    "F1 farkı (meta − olmadan)": (group["f1|Meta ile"] - group["f1|Meta olmadan"]).mean(),
                    "CPU (meta olmadan, s)": group["cpu|Meta olmadan"].mean(),
                    "CPU (meta ile, s)": group["cpu|Meta ile"].mean(),
                    "Duvar (meta olmadan, s)": group["wall|Meta olmadan"].mean(),
                    "Duvar (meta ile, s)": group["wall|Meta ile"].mean(),
                    "Duvar tasarrufu (%)": 100 * (1 - group["wall|Meta ile"].sum() / group["wall|Meta olmadan"].sum())})
    return pd.DataFrame(out)


def write_excel(path, summary, datasets, comparison, notes):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Özet", index=False)
        comparison.round(4).to_excel(writer, sheet_name="Meta karşılaştırma", index=False)
        for condition in ("Meta olmadan", "Meta ile"):
            datasets[datasets["Koşul"] == condition].drop(columns="Koşul").to_excel(
                writer, sheet_name=condition, index=False)
        pd.DataFrame({"Açıklama": notes}).to_excel(writer, sheet_name="Notlar", index=False)
        for sheet in writer.book.worksheets:
            for row in sheet.iter_rows():
                for cell in row:
                    cell.font = Font(name="Arial", size=10, bold=cell.row == 1)
                    cell.alignment = Alignment(vertical="center", wrap_text=cell.row == 1)
            for cell in sheet[1]:
                cell.fill = PatternFill("solid", fgColor="DDEBF7")
            for index, column in enumerate(sheet.columns, start=1):
                width = max(len(str(c.value or "")) for c in column)
                sheet.column_dimensions[get_column_letter(index)].width = min(max(12, width + 2), 70)
            sheet.freeze_panes = "A2"


TABLE_NOTES = [
    "F1 Skoru: seçilen ilk 2 algoritmanın birincisinin dış test skoru (seçim yalnızca iç CV ile; tohumlar arası ort. ± ss).",
    "Seçilen İlk 2 Algoritma: tohumlar arasında en sık seçilen ikili ve görülme sıklığı (ör. 3/5).",
    "CPU / Duvar süresi: model seçim aşamasının iç CV'si + ilk 2 modelin final eğitimi ve dış test tahmini.",
    "Bellek: bu adımlarda ana sürecin en yüksek RSS artışı (MB); nesneye özel değildir, küçük veride gürültülüdür.",
    "%100: dış eğitimin tamamında aynı iç CV protokolü (Scout olmadan tam tarama).",
    "Meta ile: öneri hedef veri kümesi ve aynı ailedekiler dışarıda bırakılarak diğer veri kümelerinin iç CV "
    "deneyimlerinden üretildi (LODO); öneri süresi CPU ve duvar süresine eklendi.",
]
