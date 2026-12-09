# -*- coding: utf-8 -*-
"""Hafiflik ön kaydı, duyarlılık analizi (sonuçlar görüldükten sonra eklendi): TabPFN'in doğruluğu.

Gerekçe: Kayıtlı protokolde tahmin süresi ölçümü (1 + 3 ısınma + 50 tek satırlık çağrı ve 3 toplu tahmin) TabPFN'in
1800 s'lik süre sınırının içindeydi. CPU'da tek satırlık tahmin 5–30 s sürdüğü için 17 koşu, F1 hesaplanıp
kaydedilmeden zaman aşımına uğradı (tamamlanan koşularda eğitim + tahmin yalnızca 11–43 s sürdü). Kayıtlı plana göre bu
koşularda çoğunluk sınıfı skoru kullanıldı. Bu betik, zaman aşımına uğrayan TabPFN koşularını tahmin süresi ölçümü
olmadan, aynı imaj, bölme, bellek (4 GB), çekirdek ve süre sınırıyla yeniden koşar ve H39 ile H42'nin TabPFN
karşılaştırmasını duyarlılık analizi olarak yeniden hesaplar. Kilitli dosyalar değiştirilmez.

  python -m benchmark.hafiflik_duzeltme run
  python -m benchmark.hafiflik_duzeltme analyze
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from . import hafiflik as H

OUT = "hafiflik_sonuclar_duzeltme"


def _timeouts(out_dir):
    rows = [json.load(open(p, encoding="utf-8")) for p in glob.glob(os.path.join(out_dir, "raw", "butce__tabpfn__*.json"))]
    return [(r["dataset"], r["seed"]) for r in rows if r.get("status") == "zaman aşımı"]


def run(args):
    jobs = _timeouts(args.main_out)
    print(f"Zaman aşımına uğramış TabPFN koşusu: {len(jobs)}")
    run_args = argparse.Namespace(**{**vars(args), "out_dir": args.out_dir})
    for i, (ds, seed) in enumerate(sorted(jobs), 1):
        nm = f"duzeltme__tabpfn__{ds}__s{seed}.json"
        if os.path.exists(os.path.join(args.out_dir, "raw", nm)):
            continue
        rec = H.launch(run_args, "tabpfn", ds, seed, H.MAIN_BUDGET, H.MAIN_MEMORY, nm, latency=False)
        H._say(i, len(jobs), rec)


def analyze(args):
    from scipy import stats
    names = H.datasets_of(args.data_dir)
    maj = H.majority_scores(args.data_dir, names)
    main = H._load_raw(args.main_out)
    fix = pd.DataFrame([json.load(open(p, encoding="utf-8")) for p in glob.glob(os.path.join(args.out_dir, "raw", "*.json"))])
    A = main[main["mode"].eq("fit") & main["memory"].eq(H.MAIN_MEMORY)].copy()
    rep = {(r.dataset, r.seed): r for r in fix.itertuples()} if len(fix) else {}
    rows, lines = [], ["# Duyarlılık analizi: TabPFN doğruluğu (tahmin süresi ölçümü olmadan yeniden koşu)", ""]
    for metric, k in (("f1_weighted", 0), ("f1_macro", 1)):
        vals, src = [], []
        for _, r in A.iterrows():
            key = (r["dataset"], r["seed"])
            if r["framework"] == "tabpfn" and r["status"] == "zaman aşımı" and key in rep and rep[key].status == "tamam":
                vals.append(getattr(rep[key], metric)); src.append("düzeltme")
            elif r["status"] == "tamam":
                vals.append(r[metric]); src.append("ana")
            else:
                vals.append(maj[key][k]); src.append("çoğunluk sınıfı")
        A[metric + "_imp"], A["kaynak"] = vals, src
        e = A[A.framework.eq("eautomllite")].groupby("dataset")[metric + "_imp"].mean()
        t = A[A.framework.eq("tabpfn")].groupby("dataset")[metric + "_imp"].mean()
        m = pd.concat([e, t], axis=1, keys=["e", "t"]).dropna()
        loss = (m.t - m.e).to_numpy()
        p = stats.wilcoxon(loss - H.DELTA, alternative="less", zero_method="zsplit").pvalue
        rows.append({"hipotez": "H39" if metric == "f1_weighted" else "H42", "metrik": metric, "n": len(m),
                     "ortalama_fark": float(loss.mean()), "ust_sinir": H._boot_upper(loss), "p": p})
    tab = A[A.framework.eq("tabpfn")]
    lines += ["Kaynaklara göre TabPFN koşuları: " + ", ".join(f"{k}: {v}" for k, v in tab.kaynak.value_counts().items()), "",
              "| Hipotez | Metrik | n | Ortalama fark (TabPFN − eAutoMLLite) | Üst sınır | p (düzeltmesiz) |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['hipotez']} | {r['metrik']} | {r['n']} | {r['ortalama_fark']:+.4f} | {r['ust_sinir']:+.4f} | {r['p']:.4f} |" for r in rows]
    lines += ["", "Bellek aşımıyla biten TabPFN koşuları (4 GB) kayıtlı plana göre çoğunluk sınıfı skoruyla kalır.",
              "Bu analiz sonuçlar görüldükten sonra eklenmiştir; ön kayıtlı karar değişmez, duyarlılık analizi olarak raporlanır."]
    os.makedirs(os.path.join(args.out_dir, "analiz"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "analiz", "tabpfn_duyarlilik.csv"), index=False)
    if len(fix):
        fix.drop(columns=[c for c in ("log",) if c in fix]).to_csv(os.path.join(args.out_dir, "analiz", "duzeltme_kosulari.csv"),
                                                                   index=False)
    with open(os.path.join(args.out_dir, "analiz", "tabpfn_duyarlilik.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "analyze"])
    ap.add_argument("--main-out", default=H.OUT_DIR)
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--data-dir", default=H.DATA_DIR)
    ap.add_argument("--tabpfn-cache", default="tabpfn_agirliklar")
    ap.add_argument("--engine", choices=["docker", "local"], default="docker")
    args = ap.parse_args()
    {"run": run, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
