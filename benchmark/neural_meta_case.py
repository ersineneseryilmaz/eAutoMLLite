# -*- coding: utf-8 -*-
"""Sinirsel meta-öğrenme vaka çalışması: çok merkezli kalp hastalığı verisinde az örnekli uyarlama.

Soru: Ortak öznitelik şemasını paylaşan klinik merkezler varken, diğer merkezlerden öğrenilen
meta başlangıç (Reptile, FOMAML, MAML) yeni bir merkezde az sayıda etiketli hastayla daha iyi bir
model kurmayı sağlıyor mu?

Veri: UCI Heart Disease birleşik dosyası (heart_statlog_cleveland_hungary_final.csv, 1190 satır).
Dosyadaki bloklar: Macaristan (0–293), İsviçre (294–416), Long Beach VA (417–616),
Statlog (617–886), Cleveland (887–1189). Statlog, Cleveland kayıtlarının yeniden işlenmiş bir
alt kümesi olduğu için çalışmaya alınmaz (merkezler arası sızıntı).
Hedef merkezler: Cleveland, Macaristan, VA. İsviçre yalnızca kaynak olarak kullanılır
(8 negatif örnek, sınıf başına K ≥ 10 için yetersiz).

Protokol (hiperparametreler önceden sabit, modülün varsayılanları):
  * Leave-one-center-out: hedef merkez meta-eğitimde hiç görülmez.
  * Meta-eğitim: 300 dış iterasyon, her iterasyonda 2 kaynak görev, destek 16 / sorgu 8 örnek (sınıf başına),
    iç adım 5, iç öğrenme oranı 0.02, dış öğrenme oranı 0.05, gizli birim 16 (tanh).
  * Hedefte: sınıf başına K ∈ {5, 10, 20} etiketli destek örneği; geri kalan hastalar test kümesidir.
    Eksik değer doldurma ve ölçekleme yalnızca destek örnekleriyle yapılır (kolesterol ve kan basıncında 0 = eksik).
  * Uyarlama: 15 SGD adımı (modül varsayılanı). Rastgele başlangıç için ayrıca 200 adım denenir.
  * Karşılaştırma: aynı mimari rastgele başlangıç (15 ve 200 adım), havuzlanmış kaynaklarla ön eğitim + 15 adım
    ince ayar, yalnız destek verisiyle lojistik regresyon ve rastgele orman.
  * 20 tekrar (destek/test bölmesi ve meta-eğitim tohumu birlikte değişir).

Kullanım:  python -m benchmark.neural_meta_case --data heart_statlog_cleveland_hungary_final.csv --out neural_meta_case
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from eautomllite.neural_meta import adapt, episode_gradient, forward, init_params

FEATURES = ["age", "sex", "chest pain type", "resting bp s", "cholesterol", "fasting blood sugar",
            "resting ecg", "max heart rate", "exercise angina", "oldpeak", "ST slope"]
ZERO_IS_MISSING = ["cholesterol", "resting bp s"]
BLOCKS = {"Macaristan": (0, 294), "İsviçre": (294, 417), "VA": (417, 617), "Cleveland": (887, 1190)}
TARGETS = ["Cleveland", "Macaristan", "VA"]
SHOTS = [5, 10, 20]
HP = dict(iterations=300, inner_steps=5, inner_lr=0.02, outer_lr=0.05, hidden=16, support=16, query=8,
          adapt_steps=15, batch=32)


def load_sites(path):
    frame = pd.read_csv(path)
    sites = {}
    for name, (a, b) in BLOCKS.items():
        part = frame.iloc[a:b].copy()
        for c in ZERO_IS_MISSING:
            part.loc[part[c] == 0, c] = np.nan
        sites[name] = (part[FEATURES].to_numpy(float), part["target"].to_numpy(int))
    return sites


class SupportScaler:
    """Yalnızca destek kümesiyle: medyanla doldurma + standartlaştırma (tamamı eksik sütun → 0)."""

    def fit(self, X):
        self.median = np.array([np.nanmedian(c) if np.isfinite(c).any() else 0.0 for c in X.T])
        filled = self._fill(X)
        self.mean, self.std = filled.mean(axis=0), filled.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        return self

    def _fill(self, X):
        X = X.copy()
        rows, cols = np.where(np.isnan(X))
        X[rows, cols] = self.median[cols]
        return X

    def transform(self, X):
        return (self._fill(X) - self.mean) / self.std


def stratified(y, per_class, rng, exclude=None):
    chosen = []
    for label in (0, 1):
        idx = np.flatnonzero(y == label)
        if exclude is not None:
            idx = np.setdiff1d(idx, exclude)
        chosen.extend(rng.choice(idx, size=min(per_class, len(idx) - 1), replace=False))
    return np.array(chosen)


def make_episode(site, rng):
    X, y = site
    s = stratified(y, HP["support"], rng)
    q = stratified(y, HP["query"], rng, exclude=s)
    scaler = SupportScaler().fit(X[s])
    return scaler.transform(X[s]), y[s], scaler.transform(X[q]), y[q]


def meta_train(sources, method, seed):
    rng = np.random.default_rng(seed)
    params = init_params(len(FEATURES), HP["hidden"], 2, seed)
    started = time.process_time()
    for it in range(HP["iterations"]):
        batch = rng.choice(len(sources), size=2, replace=False)
        grads = []
        for j, b in enumerate(batch):
            _, g = episode_gradient(params, make_episode(sources[int(b)], rng), method, HP["inner_lr"],
                                    HP["inner_steps"], seed + it * 1009 + j, HP["batch"])
            grads.append(g)
        params = [p - HP["outer_lr"] * np.mean([g[k] for g in grads], axis=0) for k, p in enumerate(params)]
    return params, time.process_time() - started


def pooled_pretrain(sources, seed):
    """Aynı sayıda gradyan adımıyla havuzlanmış kaynaklarda sıradan ön eğitim (aktarım taban çizgisi)."""
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for X, y in sources:
        sc = SupportScaler().fit(X)
        Xs.append(sc.transform(X))
        ys.append(y)
    X, y = np.vstack(Xs), np.concatenate(ys)
    params = init_params(len(FEATURES), HP["hidden"], 2, seed)
    steps = HP["iterations"] * 2 * HP["inner_steps"]
    params, _ = adapt(params, X, y, HP["inner_lr"] * 2.5, steps, rng, HP["batch"])
    return params


def predict(params, X):
    return np.argmax(forward(params, X)[1], axis=1)


def scores(y, p):
    return f1_score(y, p, average="weighted"), f1_score(y, p, average="macro")


def run(path, reps, out):
    sites = load_sites(path)
    rows = []
    for target in TARGETS:
        sources = [sites[s] for s in sites if s != target]
        Xt, yt = sites[target]
        for rep in range(reps):
            seed = 1000 * TARGETS.index(target) + rep
            inits, meta_cpu = {}, {}
            for method in ("Reptile", "FOMAML", "MAML"):
                inits[method], meta_cpu[method] = meta_train(sources, method, seed)
            inits["Havuzlanmış ön eğitim"] = pooled_pretrain(sources, seed)
            for k in SHOTS:
                rng = np.random.default_rng(seed * 7 + k)
                s = stratified(yt, k, rng)
                test = np.setdiff1d(np.arange(len(yt)), s)
                sc = SupportScaler().fit(Xt[s])
                Xs, Xte = sc.transform(Xt[s]), sc.transform(Xt[test])
                ys, yte = yt[s], yt[test]
                results = {}
                for name, init in inits.items():
                    w, _ = adapt(init, Xs, ys, HP["inner_lr"], HP["adapt_steps"], np.random.default_rng(seed), HP["batch"])
                    results[name] = predict(w, Xte)
                rand = init_params(len(FEATURES), HP["hidden"], 2, seed)
                for steps in (HP["adapt_steps"], 200):
                    w, _ = adapt(rand, Xs, ys, HP["inner_lr"], steps, np.random.default_rng(seed), HP["batch"])
                    results[f"Rastgele başlangıç ({steps} adım)"] = predict(w, Xte)
                results["Lojistik regresyon (yalnız destek)"] = LogisticRegression(max_iter=1000).fit(Xs, ys).predict(Xte)
                results["Rastgele orman (yalnız destek)"] = RandomForestClassifier(
                    n_estimators=200, random_state=seed).fit(Xs, ys).predict(Xte)
                for name, pred in results.items():
                    wf1, mf1 = scores(yte, pred)
                    rows.append({"hedef": target, "K": k, "tekrar": rep, "yontem": name, "weighted_f1": wf1,
                                 "macro_f1": mf1, "meta_cpu_s": meta_cpu.get(name, np.nan), "n_test": len(test)})
        print(f"{target} tamam", flush=True)
    frame = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    frame.to_csv(os.path.join(out, "neural_meta_kosu.csv"), index=False)
    summary = frame.groupby(["K", "yontem"])[["weighted_f1", "macro_f1", "meta_cpu_s"]].mean().round(4)
    summary.to_csv(os.path.join(out, "neural_meta_ozet.csv"))
    by_target = frame.groupby(["hedef", "K", "yontem"])["macro_f1"].mean().unstack("yontem").round(4)
    by_target.to_csv(os.path.join(out, "neural_meta_merkez.csv"))
    # Eşleştirilmiş karşılaştırma: her meta yöntemi vs. lojistik regresyon ve vs. havuzlanmış ön eğitim
    tests = []
    piv = frame.pivot_table(index=["hedef", "K", "tekrar"], columns="yontem", values="macro_f1")
    for k in SHOTS:
        sub = piv.xs(k, level="K")
        for method in ("Reptile", "FOMAML", "MAML"):
            for ref in ("Lojistik regresyon (yalnız destek)", "Havuzlanmış ön eğitim", "Rastgele başlangıç (200 adım)"):
                d = sub[method] - sub[ref]
                p = wilcoxon(d, zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
                tests.append({"K": k, "yontem": method, "referans": ref, "ort_fark_macro_f1": round(d.mean(), 4),
                              "kazanma_orani": round((d > 0).mean(), 3), "wilcoxon_p": p})
    pd.DataFrame(tests).to_csv(os.path.join(out, "neural_meta_testler.csv"), index=False)
    with open(os.path.join(out, "ayarlar.json"), "w", encoding="utf-8") as f:
        json.dump({"hiperparametreler": HP, "tekrar": reps, "hedefler": TARGETS, "K": SHOTS}, f, ensure_ascii=False, indent=2)
    print(summary.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="heart_statlog_cleveland_hungary_final.csv")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", default="neural_meta_case")
    a = ap.parse_args()
    run(a.data, a.reps, a.out)
