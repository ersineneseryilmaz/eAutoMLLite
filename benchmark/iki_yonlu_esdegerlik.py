# -*- coding: utf-8 -*-
"""İki yönlü eşdeğerlik (TOST) için keşifsel analiz.

Ön kayıtlı hipotezler tek yönlü aşağı kalmama (non-inferiority) hipotezleridir. Bu betik, aşağı kalmamanın
gösterildiği karşılaştırmalara iki tek yönlü test (TOST) uygular:

  * İki yönlü %90 bootstrap güven aralığı (veri kümesi düzeyindeki farkların ortalaması, B = 10.000)
    [-delta, delta] içinde olmalı.
  * İki tek yönlü Wilcoxon testi (L - delta < 0 ve L + delta > 0, zsplit) büyük olan p değeri < 0.05 olmalı.

Fark tanımı: tam tarama - koşul (AutoML satırlarında diğer sistem - eAutoMLLite). Holm düzeltmesi uygulanmaz.

Girdiler:
  --tablolar  eAutoMLLite_TIK4_Ek_Tablolar.xlsx (1_Scout, 3_Aday_Stratejileri, 7_HPO_Karsilastirma,
              9_AutoML_Karsilastirma, 10_Bagimsiz_Dogrulama sayfaları)
  --buyuk     buyuk_analysis/buyuk_kosu.csv (büyük ölçekli doğrulamanın koşu düzeyindeki skorları)

Kullanım:
  python -m benchmark.iki_yonlu_esdegerlik --tablolar eAutoMLLite_TIK4_Ek_Tablolar.xlsx --buyuk buyuk_analysis/buyuk_kosu.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

DELTA = 0.01


def bootstrap_90(values, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return np.percentile(means, [5, 95])


def tost(values):
    v = np.asarray(values, float)
    low, high = bootstrap_90(v)
    p_upper = stats.wilcoxon(v - DELTA, alternative="less", zero_method="zsplit").pvalue
    p_lower = stats.wilcoxon(v + DELTA, alternative="greater", zero_method="zsplit").pvalue
    return {"n": len(v), "ortalama_fark": v.mean(), "ga90_alt": low, "ga90_ust": high, "p_ust": p_upper, "p_alt": p_lower,
            "p_tost": max(p_upper, p_lower), "esdeger": bool(low >= -DELTA and high <= DELTA and max(p_upper, p_lower) < 0.05)}


def _block(frame, key):
    """Ek tablo sayfasında ilk boş satıra kadar olan veri bloğu."""
    return frame.iloc[:frame[key].isna().values.argmax()] if frame[key].isna().any() else frame


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tablolar", default="eAutoMLLite_TIK4_Ek_Tablolar.xlsx")
    parser.add_argument("--buyuk", default="buyuk_analysis/buyuk_kosu.csv")
    parser.add_argument("--cikti", default="iki_yonlu_esdegerlik.csv")
    args = parser.parse_args()
    rows = []

    def add(study, hypothesis, condition, values):
        rows.append({"calisma": study, "hipotez": hypothesis, "kosul": condition, **tost(values)})

    scout = pd.read_excel(args.tablolar, sheet_name="1_Scout")
    full = scout[scout["Oran (%)"] == 100].set_index("Veri kümesi")["F1 (ort.)"]
    s25 = scout[scout["Oran (%)"] == 25].set_index("Veri kümesi")["F1 (ort.)"].dropna()
    add("Ana deney (19)", "AS1", "Scout %25 (12)", full[s25.index] - s25)
    cand = pd.read_excel(args.tablolar, sheet_name="3_Aday_Stratejileri")
    for cond, pct, hyp in [("El ile portföy (LR, RF, ET, GB)", 25, "-"), ("El ile portföy (LR, RF, ET, GB)", 100, "-"),
                           ("Öğrenilmiş portföy (OpenML + klinik)", 100, "H1")]:
        q = cand[(cand["Koşul"] == cond) & (cand["Oran (%)"] == pct)].set_index("Veri kümesi")["F1 (ort.)"].dropna()
        add("Ana deney (19)", hyp, f"{cond.split(' (')[0]} %{pct}", full[q.index] - q)

    hpo = _block(pd.read_excel(args.tablolar, sheet_name="7_HPO_Karsilastirma", header=3), "Strateji")
    tuned_full = hpo[hpo["Strateji"] == "Tam tarama (12, %100)"].set_index("Veri kümesi")["F1 (ort.)"].astype(float)
    q = hpo[hpo["Strateji"] == "El ile portföy (4, %100)"].set_index("Veri kümesi")["F1 (ort.)"].astype(float)
    add("HPO (19)", "H11", "Ayarlanmış el ile portföy %100", tuned_full[q.index] - q)

    automl = _block(pd.read_excel(args.tablolar, sheet_name="9_AutoML_Karsilastirma", header=3), "Ayar")
    automl = automl[automl["Ayar"].astype(str).str.startswith("Kontrollü")]
    own = automl[automl["Sistem"] == "eAutoMLLite (önerilen)"].set_index("Veri kümesi")["F1"].astype(float)
    for system in ["TPOT", "H2O", "FLAML", "AutoGluon", "AutoGluon (torbalama)*"]:
        q = automl[automl["Sistem"] == system].set_index("Veri kümesi")["F1"].astype(float)
        add("AutoML (19)", "H16", system, q[own.index] - own)

    val = _block(pd.read_excel(args.tablolar, sheet_name="10_Bagimsiz_Dogrulama", header=3), "Koşul")
    for cond in ["El ile portföy %100", "Meta (OpenML) %100"]:
        add("Bağımsız (15)", "-", cond, val[val["Koşul"] == cond]["Kayıp (tam − koşul)"].astype(float))

    runs = pd.read_csv(args.buyuk)
    full_runs = runs[runs["condition"] == "Tam tarama (12)"][["dataset", "seed", "metric", "score"]]
    merged = runs.merge(full_runs, on=["dataset", "seed", "metric"], suffixes=("", "_tam"))
    merged["kayip"] = merged["score_tam"] - merged["score"]
    per = merged.groupby(["metric", "condition", "dataset"])["kayip"].mean()
    for metric, cond, hyp in [("f1_weighted", "Scout %25 (12)", "H19"), ("f1_weighted", "El ile %25 (4)", "H21"),
                              ("f1_macro", "Scout %25 (12)", "H22")]:
        add("Büyük veri (6)", hyp, f"{cond}, {metric}", per.loc[(metric, cond)].to_numpy())

    out = pd.DataFrame(rows)
    out.round(4).to_csv(args.cikti, index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
