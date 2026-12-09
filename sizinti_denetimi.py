# -*- coding: utf-8 -*-
"""Doğrulama veri kümeleri için sızıntı denetimi (model koşusundan ÖNCE çalıştırılır).

Her veri kümesinde, intake sonrası kalan her sütunun TEK BAŞINA hedefi ne kadar iyi ayırdığını
derinlik-1 karar ağacıyla (3 katlı CV, dengeli doğruluk) ölçer. Bu bir model seçimi değildir:
amaç, hedefi neredeyse tek başına belirleyen (ör. tanı testi sonucu, tedavi sonrası ölçüm)
sütunları işaretlemektir. İşaretlenen sütunlar yalnızca anlamlarına göre değerlendirilir.

Kural (önceden sabit): dengeli doğruluk ≥ 0.95 olan sütunlar "İNCELE" olarak işaretlenir.

Kullanım:  python sizinti_denetimi.py   (benchmark_data_validation klasörünü okur)
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
DATA_DIR, THRESHOLD = "benchmark_data_validation", 0.95


def encode(series):
    numeric = pd.to_numeric(series.replace(["?", ""], np.nan), errors="coerce")
    if numeric.notna().mean() >= 0.8:
        return numeric.fillna(numeric.median()).to_numpy().reshape(-1, 1)
    codes = series.astype(str).astype("category").cat.codes
    return codes.to_numpy().reshape(-1, 1)


def main():
    registry = json.load(open(os.path.join(DATA_DIR, "registry.json"), encoding="utf-8"))["datasets"]
    rows = []
    for name, info in registry.items():
        frame = pd.read_csv(os.path.join(DATA_DIR, name + ".csv"))
        y = frame[info["target"]].astype(str)
        cv = StratifiedKFold(3, shuffle=True, random_state=0)
        scores = []
        for column in frame.columns:
            if column == info["target"]:
                continue
            try:
                s = cross_val_score(DecisionTreeClassifier(max_depth=1, random_state=0), encode(frame[column]), y,
                                    scoring="balanced_accuracy", cv=cv).mean()
            except Exception:  # noqa: BLE001
                s = np.nan
            scores.append((column, s))
        scores.sort(key=lambda t: -np.nan_to_num(t[1]))
        flagged = [c for c, s in scores if s >= THRESHOLD]
        rows.append({"dataset": name, "columns": len(scores),
                     "top3": "; ".join(f"{c} ({s:.2f})" for c, s in scores[:3]),
                     "durum": "İNCELE: " + ", ".join(flagged) if flagged else "Temiz"})
    out = pd.DataFrame(rows)
    out.to_csv("sizinti_denetimi.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
