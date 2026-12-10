# -*- coding: utf-8 -*-
"""AutoML karşılaştırmasında (Bölüm 4.12) her sistemin hangi modeli seçtiğini özetler.

compare_automl.py her koşunun sonucunu <out-dir>/raw/*.json dosyasına yazar ve seçilen modeli
"selected" alanında saklar (FLAML: best_estimator, AutoGluon: model_best, H2O: leader.model_id,
TPOT: fitted_pipeline_, eAutoMLLite: Scout'un ilk modeli). Bu betik yeni koşu yapmaz, yalnızca bu
dosyaları okur ve model adlarını ortak ailelere çevirir.

Kullanım (AutoML karşılaştırmasının çıktı klasörüyle):
    python -m benchmark.secilen_modeller --out-dir automl_results
Çıktılar (aynı klasöre):
    secilen_model_kosu.csv     her koşu için ham ad ve model ailesi
    secilen_model_ozet.csv     ayar × sistem × model ailesi için koşu sayısı ve oranı
"""
import argparse
import glob
import json
import os
import re

import pandas as pd

# Sıra önemlidir: topluluk ve özel adlar genel adlardan önce denetlenir.
RULES = [
    ("Topluluk", r"ensemble|stack|voting|weightedensemble"),
    ("LightGBM", r"lightgbm|lgbm"),
    ("XGBoost", r"xgboost|xgb"),
    ("CatBoost", r"catboost"),
    ("Ekstra ağaçlar", r"extratree|extra_tree|^xt|xrt_|xt_|extratrees"),
    ("Rastgele orman", r"randomforest|^rf|drf_|rf_"),
    ("Gradyan artırma", r"gradientboosting|^gbm|gbm_|^gbc"),
    ("AdaBoost", r"adaboost|^ada"),
    ("Lojistik regresyon", r"logisticregression|lrl1|lrl2|^lr$|^lr_|glm_|linearmodel|^lr\b"),
    ("SVM", r"svc|svm"),
    ("KNN", r"kneighbor|knn"),
    ("Sinir ağı", r"mlp|neuralnet|deeplearning|fastai|torch"),
    ("Naive Bayes", r"naivebayes|gaussiannb|bernoullinb|multinomialnb|^nb"),
    ("Karar ağacı", r"decisiontree|^dt"),
]


def family(name):
    """Ham model adını model ailesine çevirir. TPOT boru hattında son sınıflandırıcıyı esas alır."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return "Bilinmiyor"
    text = str(name)
    if text.startswith("Pipeline(") or "Classifier(" in text or "Regression(" in text:
        found = re.findall(r"([A-Za-z]+(?:Classifier|Regression|NB|SVC))\(", text)
        if found:
            text = found[-1]
    key = text.strip().lower().replace(" ", "")
    for label, pattern in RULES:
        if re.search(pattern, key):
            return label
    return "Diğer (" + text[:40] + ")"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="automl_results", help="compare_automl.py çıktı klasörü (içinde raw/ bulunur)")
    a = ap.parse_args()
    files = glob.glob(os.path.join(a.out_dir, "raw", "*.json"))
    if not files:
        raise SystemExit(f"{os.path.join(a.out_dir, 'raw')} içinde JSON bulunamadı. --out-dir ile karşılaştırmanın "
                         "çıktı klasörünü verin.")
    rows = []
    for f in files:
        r = json.load(open(f, encoding="utf-8"))
        if r.get("status") != "tamam":
            continue
        rows.append({"ayar": r.get("setting"), "sistem": r.get("framework"), "veri_kumesi": r.get("dataset"),
                     "tohum": r.get("seed"), "secilen_ham": r.get("selected"), "model_ailesi": family(r.get("selected")),
                     "f1": r.get("f1")})
    runs = pd.DataFrame(rows).sort_values(["ayar", "sistem", "veri_kumesi", "tohum"])
    runs.to_csv(os.path.join(a.out_dir, "secilen_model_kosu.csv"), index=False)
    ozet = (runs.groupby(["ayar", "sistem", "model_ailesi"]).size().rename("kosu_sayisi").reset_index())
    ozet["oran"] = ozet.kosu_sayisi / ozet.groupby(["ayar", "sistem"]).kosu_sayisi.transform("sum")
    ozet = ozet.sort_values(["ayar", "sistem", "kosu_sayisi"], ascending=[True, True, False])
    ozet.round(3).to_csv(os.path.join(a.out_dir, "secilen_model_ozet.csv"), index=False)
    for (ayar, sistem), g in ozet.groupby(["ayar", "sistem"]):
        print(f"{ayar:10s} {sistem:12s} " + ", ".join(f"{m} {n}" for m, n in zip(g.model_ailesi, g.kosu_sayisi)))
    unknown = runs[runs.model_ailesi.str.startswith(("Diğer", "Bilinmiyor"))]
    if len(unknown):
        print("\nAilesi tanınmayan adlar (kontrol edin):")
        print(unknown.secilen_ham.astype(str).str[:80].value_counts().head(20).to_string())


if __name__ == "__main__":
    main()
