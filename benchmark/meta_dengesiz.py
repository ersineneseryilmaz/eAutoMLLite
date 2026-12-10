# -*- coding: utf-8 -*-
"""Meta önerisinin büyük ve dengesiz klinik veride ön kayıtlı sınanması (H31–H35).

Bölüm 4.17'de sabit dört adaylı el ile portföy (LR, RF, ET, GB), azınlık sınıfı küçük iki veri kümesinde macro F1'de
kayıp vermiştir, çünkü tam tarama macro F1'e göre portföyde olmayan modelleri (karar ağacı, MLP, SVM) seçmiştir. Bu
çalışma, veri profiline göre aday öneren meta-öğrenmenin bu durumda dar portföyün kaybını giderip gideremediğini,
Bölüm 4.17'de kullanılmamış yeni büyük ve dengesiz veri kümelerinde sınar.

Koşullar (benchmark.run çıktısından, ana deneyle aynı seçim kuralıyla yeniden kurulur):
  Tam tarama (12), Scout %25 (12), El ile %25 ve %100 (4),
  Meta-A %25: yalnız OpenML deneyimi (52 görev),
  Meta-B %25 ve %100: OpenML + Bölüm 4.17'deki büyük klinik deneyim (6 veri kümesi × 3 tohum).
Seçim ve değerlendirme her metrikte o metrikle yapılır (deneyim tabanı da aynı metrikten kurulur).

Adımlar:
  1. lock      Hipotezler, plan, aday listesi, kod ve deneyim tabanlarının parmak izleri (preregistration_meta_dengesiz/).
  2. (hazırla) python hazirla_meta_dengesiz.py -> meta_ham/ ve meta_dengesiz_spec.json
  3. intake    Tek tip kurallar (benchmark.buyuk_veri ile aynı): sütun çıkarma, kopyalar, 30.000 satır sınırı.
  4. audit     Tek sütunla hedefi ayırma denetimi (sızıntı şüphesi).
  5. check     Uygunluk: ≥ 5.000 tekil satır, azınlık sınıf ≥ 100 ve oranı ≤ %20, önceki çalışmalarla aile/satır örtüşmesi.
  6. (koşu)    python -m benchmark.run --data-dir benchmark_data_meta --out-dir meta_dengesiz_results --seeds 0 1 2 --cv-repeats 1
  7. analyze   Kilidi doğrular, kayıtlı testleri hesaplar.
  8. klinik    Seçilen modelleri dış bölmede yeniden eğitip duyarlılık, özgüllük, PR-AUC ve kalibrasyonu hesaplar (betimsel).
  9. kesif417  Bölüm 4.17'nin koşularında aynı koşulları keşifsel olarak yeniden hesaplar (sonuçlar önceden görüldü).

Kullanım:
  python -m benchmark.meta_dengesiz lock
  python hazirla_meta_dengesiz.py
  python -m benchmark.meta_dengesiz intake
  python -m benchmark.meta_dengesiz audit
  python -m benchmark.meta_dengesiz check
  python -m benchmark.run --data-dir benchmark_data_meta --out-dir meta_dengesiz_results --seeds 0 1 2 --cv-repeats 1 --datasets ...
  python -m benchmark.meta_dengesiz analyze
  python -m benchmark.meta_dengesiz klinik
  python -m benchmark.meta_dengesiz kesif417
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

from .confirm import code_hashes as _main_code_hashes, load_registry, project_root, row_signatures, sha256_dir, sha256_file

warnings.filterwarnings("ignore")
PREREG_DIR, DATA_DIR = "preregistration_meta_dengesiz", "benchmark_data_meta"
DELTA, ALPHA, SPEEDUP, B_BOOT, BOOT_SEED = 0.01, 0.05, 2.0, 10000, 2026
MIN_ROWS, MIN_MINORITY, MAX_MINORITY_SHARE, MIN_DATASETS, MAX_ROWS, CAP_SEED = 5000, 100, 0.20, 6, 30000, 2026
PERCENT = 25
HAND = ["LogisticRegression", "RandomForest", "ExtraTrees", "GradientBoosting"]
METRICS = ["f1_macro", "f1_weighted", "balanced_accuracy"]
EXTRA_CODE = ["benchmark/meta_dengesiz.py", "hazirla_meta_dengesiz.py", "benchmark/buyuk_veri.py", "benchmark/meta_eval.py",
              "benchmark/portfolio.py"]
FULL, SCOUT, HAND25, HAND100 = "Tam tarama (12)", "Scout %25 (12)", "El ile %25 (4)", "El ile %100 (4)"
META_A, META_B, META_B100 = "Meta-A %25 (OpenML)", "Meta-B %25 (OpenML + büyük klinik)", "Meta-B %100 (OpenML + büyük klinik)"

CANDIDATES = [
    ("sepsis_a", "birincil", "PhysioNet/CinC Challenge 2019, eğitim seti A (Reyna vd., 2020)", "Yoğun bakımda sepsis gelişimi (ilk 6 saat)"),
    ("sepsis_b", "birincil", "PhysioNet/CinC Challenge 2019, eğitim seti B (ayrı hastane sistemi)", "Yoğun bakımda sepsis gelişimi (ilk 6 saat)"),
    ("nhanes_diyabet", "birincil", "NHANES 2017–Mart 2020 pandemi öncesi (CDC/NCHS)", "Erişkinlerde diyabet (tanı ya da HbA1c ≥ %6.5)"),
    ("cin_diyabet", "birincil", "Dryad doi:10.5061/dryad.ft8750v (Chen vd., 2018)", "Sağlık taraması kohortunda izlemde diyabet"),
    ("hcpa_postop", "birincil", "Zenodo 19091303 (Hospital de Clínicas de Porto Alegre)", "Cerrahide hastane içi 30 günlük ölüm"),
    ("sparcs_ny", "birincil", "New York SPARCS de-identified inpatient discharges 2019", "Yatışta hastanede ölüm"),
    ("sivep_srag", "birincil", "Brezilya OpenDataSUS SIVEP-Gripe 2023", "Hastaneye yatırılan SRAG olgularında ölüm"),
    ("cerner_sepsis", "yedek-1", "Zenodo 5001844 (Amland & Sutariya, 2019)", "Sepsis gözetimi kohortunda ölüm"),
]
EXCLUDED = [
    ("Bölüm 4.17'nin veri kümeleri ve yedekleri", "Sonuçları görüldü. Yalnızca Meta-B deneyim tabanında ve keşifsel analizde kullanılır."),
    ("NAGALA (Okamura vd., 2019, Dryad doi:10.5061/dryad.8q0p192)", "Veri seti 15 Kasım 2026'da yazarların isteğiyle geri çekilmiş."),
    ("MIMIC-IV ve eICU türevi CHF verisi (Dryad doi:10.5061/dryad.tx95x6b18)", "eICU, WiDS 2020 (GOSSIS) ile aynı kaynak ailesinden."),
    ("MIMIC-III kalp yetmezliği (Dryad doi:10.5061/dryad.0p2ngf1zd)", "1.177 hasta, boyut ölçütünün altında."),
    ("BRFSS 2015 Heart Disease Health Indicators", "Bölüm 4.17'deki BRFSS 2014 ile aynı anket ailesi."),
    ("Kaggle Stroke Prediction ve Diabetes Prediction", "Kaynağı doğrulanamadı, sentetik olabilir."),
]
HYPOTHESES = {
    "H31": ("birincil", f"Meta-B önerisi (OpenML + büyük klinik deneyim, 4 aday) %{PERCENT} alt örneklemle seçim ve değerlendirme "
                        f"macro F1 ile yapıldığında, 12 modelli tam taramadan δ = {DELTA} sınırında aşağı kalmaz (tek yönlü %95 "
                        "bootstrap üst sınırı ≤ δ ve tek yönlü Wilcoxon, kayıp − δ < 0)."),
    "H32": ("birincil", f"Macro F1'de Meta-B %{PERCENT}, el ile portföy %{PERCENT}'ten (LR, RF, ET, GB) yüksek skorlu model seçer "
                        "(fark = Meta-B − el ile, tek yönlü Wilcoxon ve ortalama farkın tek yönlü %95 bootstrap alt sınırı > 0)."),
    "H33": ("birincil", f"Meta-B %{PERCENT}'in seçim aşaması CPU süresi tam taramadan en az {SPEEDUP:.0f} kat düşüktür (tek yönlü "
                        f"Wilcoxon, log(CPU_tam / CPU_meta) − log {SPEEDUP:.0f} > 0)."),
    "H34": ("ikincil", f"Meta-A önerisi (yalnız OpenML deneyimi) %{PERCENT} macro F1'de tam taramadan δ = {DELTA} sınırında aşağı kalmaz."),
    "H35": ("ikincil", f"Meta-B %{PERCENT} weighted F1'de tam taramadan δ = {DELTA} sınırında aşağı kalmaz."),
}
FAMILIES = {"birincil": ["H31", "H32", "H33"], "ikincil": ["H34", "H35"]}
PLAN = {
    "soru": "Veri profiline göre aday öneren meta-öğrenme, büyük ve dengesiz klinik veride sabit dar portföyün macro F1 kaybını "
            "giderip tam taramaya yakın doğruluğu daha düşük maliyetle sağlar mı?",
    "veri kümeleri": f"Ön kayıtta listelenen 7 birincil aday. Kopyalar çıkarıldıktan sonra ≥ {MIN_ROWS} tekil satır, azınlık sınıf "
                     f"≥ {MIN_MINORITY} kayıt ve oranı ≤ %{MAX_MINORITY_SHARE * 100:.0f}, ana 19 / bağımsız 15 / OpenML / Bölüm 4.17 "
                     f"kaynaklarıyla aynı aileden olmayan ve satır örtüşmesi ≤ %20. Uygun birincil aday {MIN_DATASETS}'dan azsa "
                     "yedek eklenir.",
    "hazırlık": "hazirla_meta_dengesiz.py içindeki önceden yazılmış dönüşümler. intake adımı benchmark.buyuk_veri ile aynıdır: "
                f"hedef eksikleri ve kopyalar çıkarılır, {MAX_ROWS} satırdan büyük veride hedefe göre tabakalı sabit örneklem "
                f"(tohum {CAP_SEED}) alınır.",
    "protokol": "benchmark.run: 3 tohum (0, 1, 2), %80/%20 dış bölme, 5 × 1 tabakalı CV, 12 model, Scout %15–%30. Bölüm 4.17 ile "
                "aynıdır.",
    "meta önerisi": "eautomllite.meta.recommend, temel profil, ilk 3 + keşif adayı (4 aday), hedef veri kümesi ve aynı ailedekiler "
                    "deneyimden çıkarılır. Meta-A deneyimi: OpenML 52 görev. Meta-B deneyimi: OpenML + Bölüm 4.17'nin 6 veri "
                    "kümesi (tohum 0). Deneyim tabanları kilitte parmak iziyle dondurulur. Öneri süresi CPU'ya eklenir.",
    "metrikler": "Birincil: macro F1 (seçim, deneyim ve değerlendirme). İkincil: weighted F1. Betimsel: dengeli doğruluk.",
    "karar kuralı": f"Aşağı kalmama: üst sınır ≤ δ ve Holm düzeltmeli Wilcoxon p < {ALPHA}. Üstünlük (H32): Holm düzeltmeli "
                    f"Wilcoxon p < {ALPHA} ve bootstrap alt sınırı > 0. Birim veri kümesidir (tohumlar önce ortalanır). "
                    f"B = {B_BOOT}, tohum {BOOT_SEED}.",
    "aileler": "Birincil H31–H33 ve ikincil H34–H35 ayrı Holm ile düzeltilir.",
    "betimsel": "Meta önerilerinde portföy dışı model oranı (DT, MLP, SVM, KNN, NB, AdaBoost, XGBoost, LightGBM), Hit@2, "
                "veri kümesi bazında tablolar ve klinik ölçütler (klinik adımı): pozitif sınıf duyarlılığı, özgüllük, PR-AUC, Brier "
                "skoru, kalibrasyon eğimi ve büyük ölçekte kalibrasyon farkı. Pozitif sınıf azınlık sınıfıdır.",
    "keşifsel": "Bölüm 4.17'nin koşularında aynı koşullar (Meta-B'de hedef veri kümesi deneyimden çıkarılarak) hesaplanır. "
                "Sonuçlar önceden görüldüğü için bu analiz doğrulayıcı değildir.",
    "raporlama": "Sonuçlar desteklensin ya da desteklenmesin bu plana göre raporlanır. Her sapma gerekçesiyle belirtilir.",
}


def code_hashes():
    hashes = _main_code_hashes()
    root = project_root()
    for p in EXTRA_CODE:
        if os.path.exists(os.path.join(root, p)):
            hashes[p] = sha256_file(os.path.join(root, p))
    return hashes


def experience_hashes(args):
    out = {}
    for key, path in (("openml", args.sources), ("buyuk_klinik", args.big_sources)):
        if os.path.isdir(path):
            digest, n = sha256_dir(path)
            out[key] = {"path": path, "sha256": digest, "files": n}
        else:
            out[key] = {"path": path, "sha256": None, "files": 0}
    return out


# ----------------------------------------------------------------------------- 1. lock
def lock(args):
    os.makedirs(args.prereg_dir, exist_ok=True)
    path = os.path.join(args.prereg_dir, "kilit.json")
    if os.path.exists(path) and not args.force:
        raise SystemExit(f"{path} zaten var. Ön kayıt bir kez yapılır; değiştirmek bir sapmadır (--force).")
    if os.path.isdir("meta_ham") and os.listdir("meta_ham"):
        print("⚠️  meta_ham klasöründe dosya var. Ön kayıt verilere bakılmadan yapılmalıdır.")
    exp = experience_hashes(args)
    for k, v in exp.items():
        if not v["files"]:
            print(f"⚠️  Deneyim tabanı bulunamadı: {k} ({v['path']}). Kilitten önce yolu --sources / --big-sources ile verin.")
    payload = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "hypotheses": HYPOTHESES,
               "families": FAMILIES, "analysis_plan": PLAN,
               "candidates": [dict(zip(("ad", "rol", "kaynak", "gorev"), c)) for c in CANDIDATES],
               "excluded": [dict(zip(("veri", "neden"), e)) for e in EXCLUDED], "experience": exp,
               "constants": {"delta": DELTA, "alpha": ALPHA, "speedup": SPEEDUP, "percent": PERCENT, "min_rows": MIN_ROWS,
                             "min_minority": MIN_MINORITY, "max_minority_share": MAX_MINORITY_SHARE,
                             "min_datasets": MIN_DATASETS, "max_rows": MAX_ROWS, "cap_seed": CAP_SEED},
               "code_sha256": code_hashes(), "python": sys.version.split()[0]}
    with open(path, "w", encoding="utf-8") as s:
        json.dump(payload, s, ensure_ascii=False, indent=2)
    lock_hash = sha256_file(path)
    lines = ["# Ön kayıt: eAutoMLLite meta önerisinin büyük ve dengesiz klinik veride sınanması", "",
             f"Tarih (UTC): {payload['created_utc']}  ", f"Kilit dosyası SHA-256: `{lock_hash}`", "", "## Amaç",
             "Bölüm 4.17'de sabit dört adaylı portföy, azınlık sınıfı küçük iki veri kümesinde macro F1'de kayıp vermiştir. "
             "Bu çalışma, veri profiline göre aday öneren meta-öğrenmenin bu kaybı giderip gideremediğini yeni büyük ve dengesiz "
             "klinik veri kümelerinde sınar.", "", "## Hipotezler"]
    lines += [f"- **{k}** ({kind}): {text}" for k, (kind, text) in HYPOTHESES.items()]
    lines += ["", "## Analiz planı"] + [f"- **{k}:** {v}" for k, v in PLAN.items()]
    lines += ["", "## Aday veri kümeleri (sabit liste)", "", "| Ad | Rol | Kaynak | Görev |", "|---|---|---|---|"]
    lines += [f"| {a} | {r} | {k} | {g} |" for a, r, k, g in CANDIDATES]
    lines += ["", "## Değerlendirilip alınmayanlar", "", "| Veri | Neden |", "|---|---|"]
    lines += [f"| {v} | {n} |" for v, n in EXCLUDED]
    lines += ["", "## Dondurulan bileşenler", f"- Kod dosyaları: {len(payload['code_sha256'])}"]
    lines += [f"- Deneyim tabanı {k}: {v['files']} dosya, SHA-256 `{v['sha256']}`" for k, v in exp.items()]
    lines += ["", "## Taahhüt", "Veri kümeleri bu kayıttan sonra indirilecek ve hazırlanacaktır. Sonuçlar, hipotezler desteklensin "
              "ya da desteklenmesin, bu plana göre raporlanacaktır."]
    with open(os.path.join(args.prereg_dir, "on_kayit.md"), "w", encoding="utf-8") as s:
        s.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n🔒 {path} ve on_kayit.md oluşturuldu. İkisini ve seçim kaydını OSF'ye yükleyin.")


def verify(args):
    path = os.path.join(args.prereg_dir, "kilit.json")
    if not os.path.exists(path):
        raise SystemExit("Ön kayıt yok: önce 'lock' çalıştırın.")
    locked = json.load(open(path, encoding="utf-8"))
    current = code_hashes()
    deviations = [f"Kod değişti: {f}" for f, d in locked["code_sha256"].items() if current.get(f) != d]
    for k, v in experience_hashes(args).items():
        if locked["experience"].get(k, {}).get("sha256") != v["sha256"]:
            deviations.append(f"Deneyim tabanı kilitten farklı: {k}")
    return locked, sha256_file(path), deviations


# ----------------------------------------------------------------------------- 3–4. intake, audit (buyuk_veri ile aynı)
def intake(args):
    from .buyuk_veri import intake as _intake
    _intake(args)


def audit(args):
    from .buyuk_veri import audit as _audit
    _audit(args)


# ----------------------------------------------------------------------------- 5. check
def check(args):
    registry = load_registry(args.data_dir)
    pools, fams = [], set()
    for d in (args.main_data, args.validation_data, args.openml_data, args.big_data):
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
        share = float(counts.min() / counts.sum()) if len(counts) else 0.0
        problems = []
        if info.get("unique_rows", len(frame)) < MIN_ROWS:
            problems.append(f"tekil satır {info.get('unique_rows', len(frame))} < {MIN_ROWS}")
        if len(counts) != 2:
            problems.append(f"sınıf sayısı {len(counts)} (ikili hedef gerekir)")
        elif counts.min() < MIN_MINORITY:
            problems.append(f"azınlık sınıf {counts.min()} < {MIN_MINORITY}")
        if share > MAX_MINORITY_SHARE:
            problems.append(f"azınlık oranı %{100 * share:.1f} > %{100 * MAX_MINORITY_SHARE:.0f} (dengesiz değil)")
        if info["family"] in fams:
            problems.append(f"önceki çalışmalarla aynı aile ({info['family']})")
        own = row_signatures(frame, info["target"])
        worst = ("", 0.0)
        for other, sig in signatures.items():
            if own and sig:
                sh = len(own & sig) / len(own)
                if sh > worst[1]:
                    worst = (other, sh)
        if worst[1] > 0.2:
            problems.append(f"satır örtüşmesi %{100 * worst[1]:.0f} ({worst[0]})")
        rows.append({"dataset": name, "role": info.get("role", ""), "rows_used": len(frame), "unique_rows": info.get("unique_rows"),
                     "minority": int(counts.min()) if len(counts) else 0, "minority_share": round(share, 4),
                     "max_overlap": f"{100 * worst[1]:.0f}% {worst[0]}".strip(), "uygun": "Evet" if not problems else "Hayır",
                     "sorunlar": ", ".join(problems)})
    out = pd.DataFrame(rows)
    primary_ok = int(((out.role == "birincil") & (out.uygun == "Evet")).sum())
    out["analize_girer"] = "Hayır"
    out.loc[(out.role == "birincil") & (out.uygun == "Evet"), "analize_girer"] = "Evet"
    need = max(0, MIN_DATASETS - primary_ok)
    for _, r in out[out.role.str.startswith("yedek")].sort_values("role").iterrows():
        if need and r.uygun == "Evet":
            out.loc[out.dataset == r.dataset, "analize_girer"] = "Evet"
            need -= 1
    out.to_csv(os.path.join(args.data_dir, "uygunluk_denetimi.csv"), index=False)
    print(out.drop(columns=["minority_share"]).to_string(index=False))
    keep = out.loc[out.analize_girer == "Evet", "dataset"].tolist()
    reg = json.load(open(os.path.join(args.data_dir, "registry.json"), encoding="utf-8"))
    reg["analysis_set"] = keep
    json.dump(reg, open(os.path.join(args.data_dir, "registry.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nAnalize girecek veri kümesi: {len(keep)} (gereken en az {MIN_DATASETS}). Koşu:\n  python -m benchmark.run "
          f"--data-dir {args.data_dir} --out-dir meta_dengesiz_results --seeds 0 1 2 --cv-repeats 1 --datasets {' '.join(keep)}")


# ----------------------------------------------------------------------------- koşulların kurulması
OUTSIDE = {"DecisionTree", "MLP", "SVM", "KNN", "GaussianNB", "NaiveBayes", "AdaBoost", "XGBoost", "LightGBM"}


def build_rows(targets, histories, metric):
    """targets: benchmark.run koşuları. histories: {'A': [...], 'B': [...]} deneyim listeleri (bu metrikle)."""
    from .analyze import experiences
    from .meta_eval import _candidates
    from .tables import _stage
    rows = []
    for seed in sorted({r["seed"] for r in targets}):
        exp = experiences(targets, seed, metric)
        for run in (r for r in targets if r["seed"] == seed):
            target = exp[run["dataset"]]
            models = list(target["scores"])
            hand = [m for m in HAND if m in models]
            _, plan_a = _candidates(target, histories["A"], models)
            _, plan_b = _candidates(target, histories["B"], models)
            stages = {100: pd.DataFrame(run["full"]["cv"])}
            entry = run["fractions"].get(str(PERCENT))
            if entry and entry.get("feasible"):
                stages[PERCENT] = pd.DataFrame(entry["cv"])
            conds = {FULL: (100, models, 0.0), SCOUT: (PERCENT, models, 0.0), HAND25: (PERCENT, hand, 0.0),
                     HAND100: (100, hand, 0.0), META_A: (PERCENT, plan_a["chosen"], plan_a["seconds"]),
                     META_B: (PERCENT, plan_b["chosen"], plan_b["seconds"]), META_B100: (100, plan_b["chosen"], plan_b["seconds"])}
            ref_top = None
            for name, (p, cand, extra) in conds.items():
                if p not in stages:
                    continue
                res = _stage(stages[p], cand, run["test"], metric, extra)
                if not res:
                    continue
                if name == FULL:
                    ref_top = res["top2"][0]
                rows.append({"dataset": run["dataset"], "seed": seed, "metric": metric, "condition": name, "score": res["f1"],
                             "cpu": res["cpu"], "wall": res["wall"], "memory": res["memory"], "top1": res["top2"][0],
                             "candidates": "|".join(cand), "outside": int(any(c in OUTSIDE for c in cand)),
                             "hit2": float(ref_top in res["top2"]) if ref_top else np.nan, "random_state": run["random_state"]})
    return rows


def _histories(args, metric, extra_big=None):
    from .analyze import experiences, load_runs
    openml = list(experiences(load_runs(args.sources), 0, metric).values())
    big_runs = load_runs(args.big_sources) if os.path.isdir(args.big_sources) else []
    big = list(experiences(big_runs, 0, metric).values()) if big_runs else []
    return {"A": openml, "B": openml + big}


def _boot(d, q):
    rng = np.random.default_rng(BOOT_SEED)
    return float(np.percentile(d[rng.integers(0, len(d), (B_BOOT, len(d)))].mean(axis=1), q))


def _holm(ps):
    ps = np.asarray(ps, float)
    order, adj, run_ = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run_ = max(run_, min(1.0, (len(ps) - k) * ps[i])); adj[i] = run_
    return adj


def _summaries(per):
    def wide(metric, col):
        return per[per.metric == metric].pivot(index="dataset", columns="condition", values=col)

    def noninf(metric, cond):
        w = wide(metric, "score")
        loss = (w[FULL] - w[cond]).dropna().to_numpy()
        p = stats.wilcoxon(loss - DELTA, alternative="less", zero_method="zsplit").pvalue if len(loss) >= 2 else np.nan
        return {"n": len(loss), "stat": float(loss.mean()), "bound": _boot(loss, 95), "p": float(p),
                "over": int((loss > DELTA).sum())}

    def superior(metric, a, b):
        w = wide(metric, "score")
        d = (w[a] - w[b]).dropna().to_numpy()
        p = stats.wilcoxon(d, alternative="greater", zero_method="zsplit").pvalue if np.any(d) else 1.0
        return {"n": len(d), "stat": float(d.mean()), "bound": _boot(d, 5), "p": float(p), "over": int((d > 0).sum())}

    def speed(metric, cond):
        c = wide(metric, "cpu")
        lr = np.log(c[FULL] / c[cond]).dropna()
        p = stats.wilcoxon(lr - np.log(SPEEDUP), alternative="greater", zero_method="zsplit").pvalue
        return {"n": len(lr), "stat": float(np.exp(lr.median())), "bound": np.nan, "p": float(p), "over": int((lr > np.log(SPEEDUP)).sum())}
    return wide, noninf, superior, speed


def analyze(args):
    from .analyze import load_runs
    locked, lock_hash, deviations = verify(args)
    reg = json.load(open(os.path.join(args.data_dir, "registry.json"), encoding="utf-8"))
    keep = set(reg.get("analysis_set", reg["datasets"]))
    targets = [r for r in load_runs(args.targets) if r["dataset"] in keep]
    rows = []
    for metric in METRICS:
        rows += build_rows(targets, _histories(args, metric), metric)
    data = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    data.to_csv(os.path.join(args.out_dir, "meta_kosu.csv"), index=False)
    per = data.groupby(["metric", "condition", "dataset"])[["score", "cpu", "wall", "memory", "hit2", "outside"]].mean().reset_index()
    per.round(4).to_csv(os.path.join(args.out_dir, "meta_veri_kumesi.csv"), index=False)
    wide, noninf, superior, speed = _summaries(per)
    res = {"H31": noninf("f1_macro", META_B), "H32": superior("f1_macro", META_B, HAND25), "H33": speed("f1_macro", META_B),
           "H34": noninf("f1_macro", META_A), "H35": noninf("f1_weighted", META_B)}
    verdict = {}
    for fam, hs in FAMILIES.items():
        adj = _holm([res[h]["p"] for h in hs])
        for h, a in zip(hs, adj):
            res[h]["p_holm"] = float(a)
            if h in ("H31", "H34", "H35"):
                verdict[h] = res[h]["bound"] <= DELTA and a < ALPHA
            elif h == "H32":
                verdict[h] = res[h]["bound"] > 0 and a < ALPHA
            else:
                verdict[h] = a < ALPHA
    n_ds = per.dataset.nunique()
    if n_ds < MIN_DATASETS:
        deviations.append(f"Analize giren veri kümesi sayısı {n_ds} < {MIN_DATASETS}")
    table = pd.DataFrame([{"hipotez": h, "aile": HYPOTHESES[h][0], **res[h], "karar": "Desteklendi" if verdict[h] else "Desteklenmedi"}
                          for h in HYPOTHESES])
    table.round(4).to_csv(os.path.join(args.out_dir, "hipotezler.csv"), index=False)
    lines = ["# Meta önerisinin büyük ve dengesiz veride sınanması: sonuçlar (ön kayıtlı)", "",
             f"Kilit dosyası SHA-256: `{lock_hash}` (ön kayıt: {locked['created_utc']}). Veri kümesi: {n_ds}; koşu: {len(targets)}.", "",
             "## Önceden kayıtlı hipotezler", "",
             "| Hipotez | Aile | n | Değer | Sınır | p | Holm p | Karar |", "|---|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {r.hipotez} | {r.aile} | {r.n} | {r.stat:.4f} | {r.bound:.4f} | {r.p:.4f} | {r.p_holm:.4f} | {r.karar} |")
    lines += ["", "Değer: H31, H34, H35 ortalama kayıp (tam − koşul), sınır üst sınır. H32 ortalama fark (Meta-B − el ile), sınır "
              "alt sınır. H33 medyan CPU hızlanması.", "", "## Betimsel özet (veri kümeleri ortalaması)", ""]
    for metric in METRICS:
        w_s, w_c = wide(metric, "score"), wide(metric, "cpu")
        lines += [f"### {metric}", "", "| Koşul | Skor | Kayıp | Üst sınır | CPU hızlanması | Portföy dışı aday | Hit@2 |",
                  "|---|---|---|---|---|---|---|"]
        w_o, w_h = wide(metric, "outside"), wide(metric, "hit2")
        for cond in w_s.columns:
            ni = noninf(metric, cond) if cond != FULL else {"stat": 0.0, "bound": np.nan}
            sp = np.exp(np.log(w_c[FULL] / w_c[cond]).median())
            lines.append(f"| {cond} | {w_s[cond].mean():.4f} | {ni['stat']:.4f} | {ni['bound']:.4f} | {sp:.2f}× | "
                         f"{w_o[cond].mean():.2f} | {w_h[cond].mean():.2f} |")
        lines.append("")
    lines += ["## Ön kayıttan sapmalar"] + ([f"- {d}" for d in deviations] or ["- Yok."])
    open(os.path.join(args.out_dir, "meta_rapor.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ----------------------------------------------------------------------------- 8. klinik ölçütler (betimsel)
def klinik(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, recall_score
    from eautomllite.evaluation import make_task, outer_split
    from eautomllite.models import build_pipeline
    data = pd.read_csv(os.path.join(args.out_dir, "meta_kosu.csv"))
    data = data[data.metric == "f1_macro"]
    reg = load_registry(args.data_dir)
    rows, cache = [], {}
    for (ds, seed), grp in data.groupby(["dataset", "seed"]):
        info = reg[ds]
        frame = pd.read_csv(os.path.join(args.data_dir, ds + ".csv"), low_memory=False)
        task = make_task(frame, ds, info["target"])
        rs = int(grp["random_state"].iloc[0])
        tr, te = outer_split(task, 0.2, rs)
        counts = np.bincount(task.y)
        pos = int(np.argmin(counts))  # pozitif sınıf = azınlık sınıfı
        y_te = (task.y[te] == pos).astype(int)
        for r in grp.itertuples():
            key = (ds, seed, r.top1)
            if key not in cache:
                try:
                    pipe = build_pipeline(r.top1, None, None, False, rs).fit(task.X.iloc[tr], task.y[tr])
                    prob = pipe.predict_proba(task.X.iloc[te])[:, list(pipe.classes_).index(pos)]
                except Exception as exc:  # noqa: BLE001
                    print(f"{ds}/{seed}/{r.top1}: {type(exc).__name__}")
                    prob = None
                cache[key] = prob
            prob = cache[key]
            if prob is None:
                continue
            pred = (prob >= 0.5).astype(int)
            p = np.clip(prob, 1e-6, 1 - 1e-6)
            logit = np.log(p / (1 - p)).reshape(-1, 1)
            slope = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y_te).coef_[0, 0]
            rows.append({"dataset": ds, "seed": seed, "condition": r.condition, "model": r.top1,
                         "duyarlilik": recall_score(y_te, pred, zero_division=0),
                         "ozgulluk": recall_score(y_te, pred, pos_label=0, zero_division=0),
                         "pr_auc": average_precision_score(y_te, prob), "brier": float(np.mean((prob - y_te) ** 2)),
                         "kalibrasyon_egimi": float(slope), "kalibrasyon_farki": float(prob.mean() - y_te.mean())})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.out_dir, "klinik_kosu.csv"), index=False)
    summary = out.groupby(["condition", "dataset"]).mean(numeric_only=True).drop(columns="seed").groupby("condition").mean()
    summary.round(4).to_csv(os.path.join(args.out_dir, "klinik_ozet.csv"))
    print(summary.round(3).to_string())


# ----------------------------------------------------------------------------- 9. Bölüm 4.17 keşifsel yeniden analiz
def kesif417(args):
    from .analyze import load_runs
    targets = load_runs(args.big_sources)
    rows = []
    for metric in METRICS:
        rows += build_rows(targets, _histories(args, metric), metric)  # Meta-B: hedef veri kümesi deneyimden çıkarılır
    data = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    data.to_csv(os.path.join(args.out_dir, "kesif_417_kosu.csv"), index=False)
    per = data.groupby(["metric", "condition", "dataset"])[["score", "cpu", "outside"]].mean().reset_index()
    per.round(4).to_csv(os.path.join(args.out_dir, "kesif_417_veri_kumesi.csv"), index=False)
    wide, noninf, superior, _ = _summaries(per)
    lines = ["# Keşifsel: Bölüm 4.17 koşularında meta önerisi (sonuçlar önceden görüldü)", "",
             "| Metrik | Koşul | Kayıp | Üst sınır | Kayıp > δ olan | Portföy dışı aday |", "|---|---|---|---|---|---|"]
    for metric in METRICS:
        w_o = wide(metric, "outside")
        for cond in [c for c in wide(metric, "score").columns if c != FULL]:
            ni = noninf(metric, cond)
            lines.append(f"| {metric} | {cond} | {ni['stat']:.4f} | {ni['bound']:.4f} | {ni['over']} | {w_o[cond].mean():.2f} |")
    sup = superior("f1_macro", META_B, HAND25)
    lines += ["", f"Macro F1'de Meta-B − el ile (%25): ortalama {sup['stat']:+.4f}, alt sınır {sup['bound']:+.4f}, p = {sup['p']:.4f} "
              "(keşifsel, düzeltmesiz)."]
    open(os.path.join(args.out_dir, "kesif_417_rapor.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Meta önerisinin büyük ve dengesiz veride ön kayıtlı sınanması")
    ap.add_argument("command", choices=["lock", "verify", "intake", "audit", "check", "analyze", "klinik", "kesif417"])
    ap.add_argument("--prereg-dir", default=PREREG_DIR)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--spec", default="meta_dengesiz_spec.json")
    ap.add_argument("--main-data", default="benchmark_data")
    ap.add_argument("--validation-data", default="benchmark_data_validation")
    ap.add_argument("--openml-data", default="benchmark_data_openml")
    ap.add_argument("--big-data", default="benchmark_data_buyuk")
    ap.add_argument("--sources", default="openml_results/raw_f1_weighted")
    ap.add_argument("--big-sources", default="buyuk_results/raw_f1_weighted")
    ap.add_argument("--targets", default="meta_dengesiz_results/raw_f1_weighted")
    ap.add_argument("--out-dir", default="meta_dengesiz_analysis")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.command == "verify":
        locked, h, dev = verify(a)
        print(f"Kilit {h}; sapmalar: {dev or 'yok'}")
        return
    {"lock": lock, "intake": intake, "audit": audit, "check": check, "analyze": analyze, "klinik": klinik,
     "kesif417": kesif417}[a.command](a)


if __name__ == "__main__":
    main()
