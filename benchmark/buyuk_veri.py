# -*- coding: utf-8 -*-
"""Büyük ölçekli ön kayıtlı doğrulama: dar aday portföyü ve alt örneklemli taramanın 5.000+ satırlı gerçek
klinik veri kümelerinde sınanması (H19–H23).

Adımlar (sırası önemlidir; aday veri kümeleri 'lock' adımından önce indirilmez ve modellenmez):
  1. lock     Hipotezler, analiz planı, aday listesi ve kod parmak izleri (preregistration_buyuk/).
  2. (hazırla) python hazirla_buyuk_veri.py           -> buyuk_ham/ ve buyuk_veri_spec.json
  3. intake   Tek tip kurallar: sızıntı/kimlik sütunları, kopyalar, satır sınırı (benchmark_data_buyuk/).
  4. audit    Tek sütunla hedefi ayırma denetimi (sızıntı şüphesi; model seçimi değildir).
  5. check    Uygunluk: ≥ 5.000 satır, en küçük sınıf ≥ 50, önceki çalışmalarla aile ve satır örtüşmesi.
  6. (koşu)   python -m benchmark.run --data-dir benchmark_data_buyuk --out-dir buyuk_results --seeds 0 1 2 --cv-repeats 1
  7. analyze  Kilidi doğrular, yalnızca kayıtlı testleri hesaplar, sapmaları raporlar.

Kullanım:
  python -m benchmark.buyuk_veri lock
  python -m benchmark.buyuk_veri intake
  python -m benchmark.buyuk_veri audit
  python -m benchmark.buyuk_veri check
  python -m benchmark.buyuk_veri analyze
"""
import argparse
import datetime as dt
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .confirm import code_hashes as _main_code_hashes, load_registry, project_root, row_signatures, sha256_file

warnings.filterwarnings("ignore")
PREREG_DIR = "preregistration_buyuk"
DATA_DIR = "benchmark_data_buyuk"
DELTA, ALPHA, SPEEDUP = 0.01, 0.05, 2.0
MIN_ROWS, MIN_CLASS, MIN_DATASETS, MAX_ROWS, CAP_SEED = 5000, 50, 6, 30000, 2026
HAND = ["LogisticRegression", "RandomForest", "ExtraTrees", "GradientBoosting"]
FRACTIONS = [15, 20, 25, 30]
EXTRA_CODE = ["benchmark/buyuk_veri.py", "hazirla_buyuk_veri.py"]

CANDIDATES = [
    ("diabetes130", "birincil", "UCI 296", "Diyabetli hastalarda 30 gün içinde yeniden yatış (hastanın ilk yatışı)"),
    ("cdc_diabetes", "birincil", "UCI 891", "BRFSS 2014 anketinde diyabet/prediyabet"),
    ("support2", "birincil", "UCI 880", "Ciddi hastalıkla yatan erişkinlerde hastane içi ölüm"),
    ("physionet2012", "birincil", "PhysioNet challenge-2012", "Yoğun bakımda hastane içi ölüm (ilk 48 saatin özetleri)"),
    ("covid_mexico", "birincil", "Kaggle meirnizri/covid19-dataset (Meksika Sağlık Bakanlığı açık verisi)", "COVID-19 hastalarında ölüm"),
    ("einstein_covid", "birincil", "Kaggle einsteindata4u/covid19 (Hospital Israelita Albert Einstein)", "Acil serviste SARS-CoV-2 pozitifliği"),
    ("wids2020", "birincil", "PhysioNet widsdatathon2020 (veri kullanım sözleşmesi)", "Yoğun bakımda hastane içi ölüm (GOSSIS)"),
    ("thyroid_ann", "yedek-1", "UCI 102", "Tiroit işlev bozukluğu"),
    ("sepsis_survival", "yedek-2", "UCI 827", "Sepsis yatışlarında sağkalım"),
]

HYPOTHESES = {
    "H19": ("birincil", f"%25 Scout (12 model) ile yapılan seçim, 12 modelli tam veri taramasına weighted F1'de δ = {DELTA} "
                        "sınırında eşdeğerdir (tek yönlü %95 bootstrap üst sınırı ≤ δ ve tek yönlü Wilcoxon, kayıp − δ < 0)."),
    "H20": ("birincil", f"%25 Scout'un seçim aşaması CPU süresi tam taramadan en az {SPEEDUP:.0f} kat düşüktür "
                        f"(tek yönlü Wilcoxon, log(CPU_tam / CPU_scout) − log {SPEEDUP:.0f} > 0)."),
    "H21": ("birincil", f"Dört adaylı el ile portföyün (LR, RF, ET, GB) %25 alt örneklemde seçimi, tam taramaya weighted F1'de "
                        f"δ = {DELTA} sınırında eşdeğerdir."),
    "H22": ("ikincil", f"Seçim ve değerlendirme macro F1 ile yapıldığında %25 Scout (12 model) tam taramaya δ = {DELTA} "
                       "sınırında eşdeğerdir."),
    "H23": ("ikincil", f"Seçim ve değerlendirme macro F1 ile yapıldığında el ile portföy %25 tam taramaya δ = {DELTA} "
                       "sınırında eşdeğerdir."),
}
PLAN = {
    "veri kümeleri": f"Ön kayıtta listelenen 7 birincil aday; kopyalar çıkarıldıktan sonra ≥ {MIN_ROWS} satır, en küçük sınıf "
                     f"≥ {MIN_CLASS}, ana 19 / bağımsız 15 / OpenML kaynaklarıyla aynı aileden olmayan ve satır örtüşmesi ≤ %20. "
                     f"Uygun birincil aday {MIN_DATASETS}'dan azsa yedekler sırasıyla eklenir.",
    "hazırlık": "hazirla_buyuk_veri.py içindeki önceden yazılmış dönüşümler. Hedef eksikleri ve kopya satırlar çıkarılır. "
                f"{MAX_ROWS} satırdan büyük veri kümelerinden hedefe göre tabakalı {MAX_ROWS} satırlık sabit bir örneklem "
                f"(tohum {CAP_SEED}) alınır.",
    "protokol": "benchmark.run: 3 tohum (0, 1, 2), %80/%20 dış bölme, 5 × 1 tabakalı CV, 12 model, Scout %15–%30. "
                "Seçim kuralı ana deneyle aynıdır.",
    "koşullar": "Tam tarama (12, %100), Scout %15/%20/%25/%30 (12), el ile portföy %25 ve %100 (4).",
    "metrikler": "Birincil: weighted F1 (seçim ve değerlendirme). İkincil: macro F1. Betimsel: dengeli doğruluk.",
    "kayıp": "Tam taramanın seçtiği modelin dış test skoru − koşulun seçtiğininki.",
    "maliyet": "Seçim aşaması CPU (iç CV + ilk 2 modelin final eğitimi), duvar süresi ve bellek tepesi.",
    "istatistik": f"Birim veri kümesidir (tohumlar önce ortalanır). δ = {DELTA}. Bootstrap 10.000 tekrar (tohum 2026). "
                  "Birincil aile (H19–H21) ve ikincil aile (H22–H23) ayrı ayrı Holm ile düzeltilir.",
    "betimsel": "Diğer Scout oranları, el ile portföy %100, dengeli doğruluk, CPU/duvar hızlanması, bellek, Hit@2, veri kümesi bazında tablolar.",
    "raporlama": "Sonuçlar desteklensin ya da desteklenmesin bu plana göre raporlanır. Her sapma gerekçesiyle belirtilir.",
}


def code_hashes():
    hashes = _main_code_hashes()
    root = project_root()
    for p in EXTRA_CODE:
        if os.path.exists(os.path.join(root, p)):
            hashes[p] = sha256_file(os.path.join(root, p))
    return hashes


# ----------------------------------------------------------------------------- 1. lock
def lock(args):
    os.makedirs(args.prereg_dir, exist_ok=True)
    path = os.path.join(args.prereg_dir, "kilit.json")
    if os.path.exists(path) and not args.force:
        raise SystemExit(f"{path} zaten var. Ön kayıt bir kez yapılır; değiştirmek bir sapmadır (--force).")
    if os.path.isdir("buyuk_ham") and os.listdir("buyuk_ham"):
        print("⚠️  buyuk_ham klasöründe dosya var. Ön kayıt verilere bakılmadan yapılmalıdır.")
    payload = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "hypotheses": HYPOTHESES, "analysis_plan": PLAN,
               "candidates": [dict(zip(("ad", "rol", "kaynak", "gorev"), c)) for c in CANDIDATES],
               "constants": {"delta": DELTA, "alpha": ALPHA, "speedup": SPEEDUP, "min_rows": MIN_ROWS,
                             "min_class": MIN_CLASS, "min_datasets": MIN_DATASETS, "max_rows": MAX_ROWS, "cap_seed": CAP_SEED},
               "code_sha256": code_hashes(), "python": sys.version.split()[0]}
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    lock_hash = sha256_file(path)
    lines = ["# Ön kayıt: eAutoMLLite büyük ölçekli doğrulama çalışması", "",
             f"Tarih (UTC): {payload['created_utc']}  ", f"Kilit dosyası SHA-256: `{lock_hash}`", "",
             "## Amaç",
             "Küçük klinik veri kümelerinde (medyan 383 satır) sınırlı kalan alt örneklemli taramanın ve dört adaylı dar "
             "portföyün, 5.000 satırın üzerindeki gerçek klinik kayıtlarda tam taramaya eşdeğer doğruluğu daha düşük "
             "maliyetle sağlayıp sağlamadığının sınanması. Çalışma, TİK4 komitesinin önerisi ve 15 veri kümeli bağımsız "
             "doğrulamanın (Eryılmaz, 2026a) sonuçları üzerine tasarlanmıştır.", "",
             "## Hipotezler"]
    lines += [f"- **{k}** ({kind}): {text}" for k, (kind, text) in HYPOTHESES.items()]
    lines += ["", "## Analiz planı"] + [f"- **{k}:** {v}" for k, v in PLAN.items()]
    lines += ["", "## Aday veri kümeleri (sabit liste)", "", "| Ad | Rol | Kaynak | Görev |", "|---|---|---|---|"]
    lines += [f"| {a} | {r} | {k} | {g} |" for a, r, k, g in CANDIDATES]
    lines += ["", "Adaylar yalnızca açıklama sayfalarındaki bilgilere (boyut, erişim, gerçek hasta kaydı olması, önceki "
              "çalışmalarla örtüşmeme) göre belirlenmiştir. Hiçbiri bu kayıttan önce indirilmemiş ve modellenmemiştir.", "",
              "## Dondurulan bileşenler", f"- Kod dosyaları: {len(payload['code_sha256'])} (parmak izleri kilit.json içinde)", "",
              "## Taahhüt", "Veri kümeleri bu kayıttan sonra indirilecek ve hazırlanacaktır. Sonuçlar, hipotezler desteklensin "
              "ya da desteklenmesin, bu plana göre raporlanacaktır."]
    with open(os.path.join(args.prereg_dir, "on_kayit.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n🔒 {path} ve on_kayit.md oluşturuldu. on_kayit.md ve kilit.json'u OSF'ye yükleyin.")


def verify(args):
    path = os.path.join(args.prereg_dir, "kilit.json")
    if not os.path.exists(path):
        raise SystemExit("Ön kayıt yok: önce 'lock' çalıştırın.")
    locked = json.load(open(path, encoding="utf-8"))
    current = code_hashes()
    deviations = [f"Kod değişti: {f}" for f, d in locked["code_sha256"].items() if current.get(f) != d]
    return locked, sha256_file(path), deviations


# ----------------------------------------------------------------------------- 3. intake
def intake(args):
    spec = json.load(open(args.spec, encoding="utf-8"))
    os.makedirs(args.data_dir, exist_ok=True)
    registry, report = {}, []
    for name, info in spec.items():
        frame = pd.read_csv(info["file"], low_memory=False)
        raw = len(frame)
        frame = frame.drop(columns=[c for c in info.get("drop_columns", []) if c in frame.columns])
        frame = frame[frame[info["target"]].notna()]
        dup = int(frame.duplicated().sum())
        frame = frame.drop_duplicates().reset_index(drop=True)
        unique_rows = len(frame)
        capped = False
        if len(frame) > MAX_ROWS:
            from sklearn.model_selection import train_test_split
            frame, _ = train_test_split(frame, train_size=MAX_ROWS, random_state=CAP_SEED,
                                        stratify=frame[info["target"]].astype(str))
            frame, capped = frame.reset_index(drop=True), True
        frame.to_csv(os.path.join(args.data_dir, name + ".csv"), index=False)
        registry[name] = {"target": info["target"], "family": info.get("family", name), "grouped": False,
                          "role": info.get("role", ""), "source": info.get("source", ""), "unique_rows": unique_rows}
        report.append({"dataset": name, "role": info.get("role", ""), "raw_rows": raw, "unique_rows": unique_rows,
                       "duplicates_removed": dup, "rows_used": len(frame), "capped": capped,
                       "columns": frame.shape[1] - 1, "dropped_columns": ", ".join(info.get("drop_columns", [])),
                       "notes": info.get("notes", "")})
    with open(os.path.join(args.data_dir, "registry.json"), "w", encoding="utf-8") as stream:
        json.dump({"datasets": registry, "role": "large_validation_targets"}, stream, ensure_ascii=False, indent=2)
    out = pd.DataFrame(report)
    out.to_csv(os.path.join(args.data_dir, "hazirlik_raporu.csv"), index=False)
    print(out.drop(columns=["notes", "dropped_columns"]).to_string(index=False))


# ----------------------------------------------------------------------------- 4. audit (sızıntı denetimi)
def _encode(series):
    numeric = pd.to_numeric(series.replace(["?", ""], np.nan), errors="coerce")
    if numeric.notna().mean() >= 0.8:
        return numeric.fillna(numeric.median()).to_numpy().reshape(-1, 1)
    return series.astype(str).astype("category").cat.codes.to_numpy().reshape(-1, 1)


def audit(args):
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.tree import DecisionTreeClassifier
    registry = load_registry(args.data_dir)
    rows = []
    for name, info in registry.items():
        frame = pd.read_csv(os.path.join(args.data_dir, name + ".csv"), low_memory=False)
        y = frame[info["target"]].astype(str)
        cv = StratifiedKFold(3, shuffle=True, random_state=0)
        scores = []
        for column in frame.columns.drop(info["target"]):
            try:
                s = cross_val_score(DecisionTreeClassifier(max_depth=1, random_state=0), _encode(frame[column]), y,
                                    scoring="balanced_accuracy", cv=cv).mean()
            except Exception:  # noqa: BLE001
                s = np.nan
            scores.append((column, s))
        scores.sort(key=lambda t: -np.nan_to_num(t[1]))
        flagged = [c for c, s in scores if s >= 0.95]
        rows.append({"dataset": name, "columns": len(scores), "top3": ", ".join(f"{c} ({s:.2f})" for c, s in scores[:3]),
                     "durum": "İNCELE: " + ", ".join(flagged) if flagged else "Temiz"})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.data_dir, "sizinti_denetimi.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(out.to_string(index=False))
    print("\nİşaretlenen sütunlar yalnızca anlamlarına göre değerlendirilir; karar seçim kaydına tarihli ek olarak yazılır.")


# ----------------------------------------------------------------------------- 5. check
def check(args):
    registry = load_registry(args.data_dir)
    pools, fams = [], set()
    for d in (args.main_data, args.validation_data, args.openml_data):
        if os.path.exists(os.path.join(d, "registry.json")):
            for n, i in load_registry(d).items():
                fams.add(i["family"])
                p = os.path.join(d, n + ".csv")
                if os.path.exists(p):
                    pools.append((n, i["target"], p))
        else:
            print(f"⚠️  {d} bulunamadı, bu kaynakla örtüşme denetlenmedi.")
    signatures = {n: row_signatures(pd.read_csv(p, low_memory=False), t) for n, t, p in pools}
    rows = []
    for name, info in registry.items():
        frame = pd.read_csv(os.path.join(args.data_dir, name + ".csv"), low_memory=False)
        counts = frame[info["target"]].value_counts()
        problems = []
        if info.get("unique_rows", len(frame)) < MIN_ROWS:
            problems.append(f"tekil satır {info.get('unique_rows', len(frame))} < {MIN_ROWS}")
        if len(counts) < 2 or counts.min() < MIN_CLASS:
            problems.append(f"en küçük sınıf {counts.min() if len(counts) else 0}")
        if info["family"] in fams:
            problems.append(f"önceki çalışmalarla aynı aile ({info['family']})")
        own = row_signatures(frame, info["target"])
        worst = ("", 0.0)
        for other, sig in signatures.items():
            if own and sig:
                share = len(own & sig) / len(own)
                if share > worst[1]:
                    worst = (other, share)
        if worst[1] > 0.2:
            problems.append(f"satır örtüşmesi %{100 * worst[1]:.0f} ({worst[0]})")
        rows.append({"dataset": name, "role": info.get("role", ""), "rows_used": len(frame),
                     "unique_rows": info.get("unique_rows"), "classes": len(counts),
                     "min_class": int(counts.min()) if len(counts) else 0,
                     "max_overlap": f"{100 * worst[1]:.0f}% {worst[0]}".strip(),
                     "uygun": "Evet" if not problems else "Hayır", "sorunlar": ", ".join(problems)})
    out = pd.DataFrame(rows)
    primary_ok = int(((out.role == "birincil") & (out.uygun == "Evet")).sum())
    # Yedek kuralı: uygun birincil aday sayısı alt sınırın altındaysa yedekler sırasıyla eklenir
    out["analize_girer"] = "Hayır"
    out.loc[(out.role == "birincil") & (out.uygun == "Evet"), "analize_girer"] = "Evet"
    need = max(0, MIN_DATASETS - primary_ok)
    for _, r in out[out.role.str.startswith("yedek")].sort_values("role").iterrows():
        if need and r.uygun == "Evet":
            out.loc[out.dataset == r.dataset, "analize_girer"] = "Evet"
            need -= 1
    out.to_csv(os.path.join(args.data_dir, "uygunluk_denetimi.csv"), index=False)
    print(out.to_string(index=False))
    n = int((out.analize_girer == "Evet").sum())
    print(f"\nAnalize girecek veri kümesi: {n} (uygun birincil {primary_ok}; gereken en az {MIN_DATASETS}).")
    keep = out.loc[out.analize_girer == "Evet", "dataset"].tolist()
    reg = json.load(open(os.path.join(args.data_dir, "registry.json"), encoding="utf-8"))
    reg["analysis_set"] = keep
    json.dump(reg, open(os.path.join(args.data_dir, "registry.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("Koşu yalnızca bu veri kümeleriyle yapılır:\n  python -m benchmark.run --data-dir "
          f"{args.data_dir} --out-dir buyuk_results --seeds 0 1 2 --cv-repeats 1 --datasets {' '.join(keep)}")


# ----------------------------------------------------------------------------- 7. analyze
def analyze(args):
    from .analyze import load_runs
    from .tables import _stage

    locked, lock_hash, deviations = verify(args)
    reg = json.load(open(os.path.join(args.data_dir, "registry.json"), encoding="utf-8"))
    keep = set(reg.get("analysis_set", reg["datasets"]))
    runs = [r for r in load_runs(args.targets) if r["dataset"] in keep]
    rows = []
    for run in runs:
        stages = {100: pd.DataFrame(run["full"]["cv"])}
        for p in FRACTIONS:
            e = run["fractions"].get(str(p))
            if e and e.get("feasible"):
                stages[p] = pd.DataFrame(e["cv"])
        models = list(stages[100]["Model"])
        hand = [m for m in HAND if m in models]
        conds = {"Tam tarama (12)": (100, models)}
        conds.update({f"Scout %{p} (12)": (p, models) for p in FRACTIONS})
        conds.update({"El ile %25 (4)": (25, hand), "El ile %100 (4)": (100, hand)})
        ref_top = {}
        for metric in ("f1_weighted", "f1_macro", "balanced_accuracy"):
            for name, (p, cand) in conds.items():
                if p not in stages:
                    continue
                res = _stage(stages[p], cand, run["test"], metric)
                if not res:
                    continue
                if name == "Tam tarama (12)":
                    ref_top[metric] = res["top2"]
                rows.append({"dataset": run["dataset"], "seed": run["seed"], "metric": metric, "condition": name,
                             "score": res["f1"], "cpu": res["cpu"], "wall": res["wall"], "memory": res["memory"],
                             "top1": res["top2"][0],
                             "hit2": float(ref_top.get(metric, [None])[0] in res["top2"]) if metric in ref_top else np.nan})
    data = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    data.to_csv(os.path.join(args.out_dir, "buyuk_kosu.csv"), index=False)
    per = data.groupby(["metric", "condition", "dataset"])[["score", "cpu", "wall", "memory", "hit2"]].mean().reset_index()
    per.round(4).to_csv(os.path.join(args.out_dir, "buyuk_veri_kumesi.csv"), index=False)
    rng = np.random.default_rng(2026)

    def wide(metric, col):
        return per[per.metric == metric].pivot(index="dataset", columns="condition", values=col)

    def noninf(metric, cond):
        w = wide(metric, "score")
        loss = (w["Tam tarama (12)"] - w[cond]).dropna().to_numpy()
        means = loss[rng.integers(0, len(loss), (10000, len(loss)))].mean(axis=1)
        p = stats.wilcoxon(loss - DELTA, alternative="less", zero_method="zsplit").pvalue if np.any(loss - DELTA) else np.nan
        return {"n": len(loss), "loss": float(loss.mean()), "upper": float(np.percentile(means, 95)), "p": float(p),
                "over": int((loss > DELTA).sum())}

    def holm(ps):
        ps = np.asarray(ps, float)
        order, adj, run_ = np.argsort(ps), np.empty(len(ps)), 0.0
        for k, i in enumerate(order):
            run_ = max(run_, min(1.0, (len(ps) - k) * ps[i]))
            adj[i] = run_
        return adj

    cpu = wide("f1_weighted", "cpu")
    lr = np.log(cpu["Tam tarama (12)"] / cpu["Scout %25 (12)"]).dropna()
    h20 = {"n": len(lr), "median_speedup": float(np.exp(lr.median())),
           "p": float(stats.wilcoxon(lr - np.log(SPEEDUP), alternative="greater", zero_method="zsplit").pvalue)}
    h19, h21 = noninf("f1_weighted", "Scout %25 (12)"), noninf("f1_weighted", "El ile %25 (4)")
    h22, h23 = noninf("f1_macro", "Scout %25 (12)"), noninf("f1_macro", "El ile %25 (4)")
    hp = holm([h19["p"], h20["p"], h21["p"]])
    hs = holm([h22["p"], h23["p"]])
    verdict = {"H19": h19["upper"] <= DELTA and hp[0] < ALPHA, "H20": hp[1] < ALPHA,
               "H21": h21["upper"] <= DELTA and hp[2] < ALPHA, "H22": h22["upper"] <= DELTA and hs[0] < ALPHA,
               "H23": h23["upper"] <= DELTA and hs[1] < ALPHA}
    n_ds = per.dataset.nunique()
    if n_ds < MIN_DATASETS:
        deviations.append(f"Analize giren veri kümesi sayısı {n_ds} < {MIN_DATASETS}")
    yes = lambda k: "desteklendi" if verdict[k] else "desteklenmedi"
    lines = ["# Büyük ölçekli doğrulama sonuçları (ön kayıtlı)", "",
             f"Kilit dosyası SHA-256: `{lock_hash}` (ön kayıt: {locked['created_utc']}).",
             f"Veri kümesi: {n_ds}; koşu: {len(runs)}; δ = {DELTA}.", "", "## Birincil hipotezler (Holm)",
             f"- **H19** Scout %25 eşdeğerliği (weighted F1): kayıp {h19['loss']:.4f}, üst sınır {h19['upper']:.4f}, "
             f"p = {h19['p']:.4f}, Holm p = {hp[0]:.4f}, kayıp > δ olan veri kümesi {h19['over']} → **{yes('H19')}**.",
             f"- **H20** Scout %25 CPU hızlanması ≥ {SPEEDUP:.0f}×: medyan {h20['median_speedup']:.2f}×, p = {h20['p']:.4f}, "
             f"Holm p = {hp[1]:.4f} → **{yes('H20')}**.",
             f"- **H21** El ile %25 eşdeğerliği (weighted F1): kayıp {h21['loss']:.4f}, üst sınır {h21['upper']:.4f}, "
             f"p = {h21['p']:.4f}, Holm p = {hp[2]:.4f} → **{yes('H21')}**.", "", "## İkincil hipotezler (Holm)",
             f"- **H22** Scout %25 eşdeğerliği (macro F1): kayıp {h22['loss']:.4f}, üst sınır {h22['upper']:.4f}, "
             f"Holm p = {hs[0]:.4f} → **{yes('H22')}**.",
             f"- **H23** El ile %25 eşdeğerliği (macro F1): kayıp {h23['loss']:.4f}, üst sınır {h23['upper']:.4f}, "
             f"Holm p = {hs[1]:.4f} → **{yes('H23')}**.", "", "## Betimsel özet (weighted F1; veri kümeleri ortalaması)", "",
             "| Koşul | F1 | Kayıp | Üst sınır | CPU (s) | CPU hızlanması | Bellek (MB) | Hit@2 |", "|---|---|---|---|---|---|---|---|"]
    w_s, w_c, w_m, w_h = (wide("f1_weighted", c) for c in ("score", "cpu", "memory", "hit2"))
    for cond in w_s.columns:
        ni = noninf("f1_weighted", cond) if cond != "Tam tarama (12)" else {"loss": 0.0, "upper": np.nan}
        lines.append(f"| {cond} | {w_s[cond].mean():.4f} | {ni['loss']:.4f} | {ni['upper']:.4f} | {w_c[cond].mean():.1f} | "
                     f"{np.exp(np.log(w_c['Tam tarama (12)'] / w_c[cond]).median()):.2f}× | {w_m[cond].mean():.1f} | "
                     f"{w_h[cond].mean():.2f} |")
    lines += ["", "## Betimsel: dengeli doğruluk", "", "| Koşul | Kayıp | Üst sınır |", "|---|---|---|"]
    for cond in [c for c in wide("balanced_accuracy", "score").columns if c != "Tam tarama (12)"]:
        ni = noninf("balanced_accuracy", cond)
        lines.append(f"| {cond} | {ni['loss']:.4f} | {ni['upper']:.4f} |")
    lines += ["", "## Ön kayıttan sapmalar"] + ([f"- {d}" for d in deviations] or ["- Yok."])
    open(os.path.join(args.out_dir, "buyuk_rapor.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["lock", "intake", "audit", "check", "analyze"])
    ap.add_argument("--prereg-dir", default=PREREG_DIR)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--spec", default="buyuk_veri_spec.json")
    ap.add_argument("--main-data", default="benchmark_data")
    ap.add_argument("--validation-data", default="benchmark_data_validation")
    ap.add_argument("--openml-data", default="benchmark_data_openml")
    ap.add_argument("--targets", default="buyuk_results/raw_f1_weighted")
    ap.add_argument("--out-dir", default="buyuk_analysis")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"lock": lock, "intake": intake, "audit": audit, "check": check, "analyze": analyze}[a.command](a)


if __name__ == "__main__":
    main()
