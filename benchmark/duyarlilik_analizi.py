# -*- coding: utf-8 -*-
"""Bölüm 4.7 keşifsel duyarlılık analizi: metrik × veri kümesi grubu × aday sayısı.

Ana deneyin ham JSON sonuçlarından (benchmark_results/raw_f1_weighted) yeniden hesaplanır; yeni koşu gerekmez.
Koşullar: 12 adaylı %25 Scout, dört adaylı el ile portföy (%25 ve tam veri). Seçim ve değerlendirme aynı metrikle.
Seçim kuralı ana deneyle aynıdır (en iyi − 0.005 içindekiler, sonra eğitim süresi, bellek, skor, ad).

Kullanım:  python -m benchmark.duyarlilik_analizi --raw-dir benchmark_results/raw_f1_weighted --out duyarlilik_tablosu.csv
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

CV = {'w': 'CV_F1_Weighted', 'm': 'CV_F1_Macro', 'b': 'CV_Balanced_Accuracy'}
TEST = {'w': 'Test_f1_weighted', 'm': 'Test_f1_macro', 'b': 'Test_balanced_accuracy'}
HAND = ['LogisticRegression', 'RandomForest', 'ExtraTrees', 'GradientBoosting']
PROBLEM = ('sleep_disorder', 'lung_result', 'lung_level')


def select(cv, metric, pool=None, eps=0.005):
    df = pd.DataFrame(cv)
    if pool:
        df = df[df.Model.isin(pool)]
    df = df[df[CV[metric]].notna()]
    if df.empty:
        return None
    near = df[df[CV[metric]] >= df[CV[metric]].max() - eps].copy()
    near['_m'] = pd.to_numeric(near['Incremental_Peak_MB'], errors='coerce').fillna(0)
    near = near.sort_values(['Fit_Time_Sum(s)', '_m', CV[metric], 'Model'], ascending=[True, True, False, True], kind='mergesort')
    return near.Model.iloc[0]


def losses(records, cond, metric, exclude=()):
    rows = []
    for r in records:
        if r['dataset'] in exclude:
            continue
        ref = select(r['full']['cv'], metric)
        if cond[0] == 'full':
            cv = r['full']['cv']
        else:
            fr = r['fractions'].get(str(cond[0]))
            if not fr or not fr.get('feasible') or not fr.get('cv'):
                continue
            cv = fr['cv']
        m = select(cv, metric, cond[1])
        if m is None or ref is None:
            continue
        rows.append((r['dataset'], r['test'][ref][TEST[metric]] - r['test'][m][TEST[metric]]))
    return pd.DataFrame(rows, columns=['ds', 'L']).groupby('ds').L.mean()


def ni(L, delta=0.01):
    rng = np.random.default_rng(0)
    x = L.to_numpy()
    upper = np.percentile(x[rng.integers(0, len(x), (10000, len(x)))].mean(1), 95)
    p = stats.wilcoxon(x - delta, alternative='less', zero_method='zsplit').pvalue
    return len(x), x.mean(), upper, p


def holm(ps):
    ps = np.asarray(ps)
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', default='benchmark_results/raw_f1_weighted')
    ap.add_argument('--out', default='duyarlilik_tablosu.csv')
    a = ap.parse_args()
    records = [json.load(open(f, encoding='utf-8')) for f in glob.glob(os.path.join(a.raw_dir, '*.json'))]
    conds = [('Scout %25 (12 aday)', (25, None)), ('El ile %25 (4 aday)', (25, HAND)), ('El ile %100 (4 aday)', ('full', HAND))]
    out = []
    for metric, label in [('w', 'Weighted F1'), ('m', 'Macro F1'), ('b', 'Dengeli doğruluk')]:
        for exclude, group in [((), '19'), (PROBLEM, '16')]:
            res = [ni(losses(records, c, metric, exclude)) for _, c in conds]
            for (name, _), r, h in zip(conds, res, holm([r[3] for r in res])):
                out.append(dict(metrik=label, veri=group, kosul=name, n=r[0], kayip=r[1], ust=r[2], p=r[3], holm=h,
                                esdeger=bool(r[2] < 0.01 and h < 0.05)))
    df = pd.DataFrame(out)
    df.to_csv(a.out, index=False)
    print(df.round(4).to_string())


if __name__ == '__main__':
    main()
