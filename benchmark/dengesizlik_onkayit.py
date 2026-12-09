# -*- coding: utf-8 -*-
"""Sınıf dengesizliğine duyarlı seçimin ön kayıtlı sınanması (H43–H48).

Keşifsel çalışma (benchmark.dengesizlik; Bölüm 4.17 ve 4.20'nin 12 veri kümesi, 3 tohum) karar eşiğini iç doğrulamada
macro F1'e göre seçmenin tam taramanın ve dört adaylı el ile portföyün macro F1'ini tutarlı biçimde artırdığını
göstermiştir. Bu çalışma bulguyu daha önce kullanılmamış büyük ve dengesiz veri kümelerinde, hipotezler önceden
kilitlenerek sınar.

Koşullar benchmark.dengesizlik ile aynıdır (Mevcut, Ağırlık, Eşik, Ağırlık + eşik × tam tarama, Scout %25, el ile %25 ve
%100, Meta-B %25). Seçim macro F1 ile yapılır.

Adımlar:
  1. lock      Hipotezler, plan, aday listesi, kod ve deneyim tabanlarının parmak izleri (preregistration_dengesizlik/).
  2. (hazırla) python hazirla_dengesizlik.py -> dengesizlik_ham/ ve dengesizlik_spec.json
  3. intake    Tek tip kurallar (benchmark.buyuk_veri ile aynı): sütun çıkarma, kopyalar, 30.000 satır sınırı.
  4. audit     Tek sütunla hedefi ayırma denetimi (sızıntı şüphesi).
  5. check     Uygunluk: ≥ 5.000 tekil satır, ikili hedef, azınlık ≥ 100 ve oranı ≤ %20, önceki çalışmalarla aile ve
               satır örtüşmesi yok.
  6. (koşu)    python -m benchmark.dengesizlik run --data-dirs benchmark_data_dengesizlik --out-dir dengesizlik_onkayit_results
  7. analyze   Kilidi doğrular, kayıtlı testleri hesaplar.

Kullanım:
  python -m benchmark.dengesizlik_onkayit lock
  python hazirla_dengesizlik.py
  python -m benchmark.dengesizlik_onkayit intake
  python -m benchmark.dengesizlik_onkayit audit
  python -m benchmark.dengesizlik_onkayit check
  python -m benchmark.dengesizlik run --data-dirs benchmark_data_dengesizlik --out-dir dengesizlik_onkayit_results
  python -m benchmark.dengesizlik_onkayit analyze
"""
import argparse
import datetime as dt
import json
import os
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

from .confirm import code_hashes as _main_code_hashes, load_registry, project_root, row_signatures, sha256_dir, sha256_file

warnings.filterwarnings("ignore")
PREREG_DIR, DATA_DIR = "preregistration_dengesizlik", "benchmark_data_dengesizlik"
RESULTS, ANALYSIS = "dengesizlik_onkayit_results", "dengesizlik_onkayit_analysis"
DELTA, DELTA_BRIER, ALPHA, B_BOOT, BOOT_SEED = 0.01, 0.01, 0.05, 10000, 2026
MIN_ROWS, MIN_MINORITY, MAX_MINORITY_SHARE, MIN_DATASETS, MAX_ROWS, CAP_SEED = 5000, 100, 0.20, 6, 30000, 2026
EXTRA_CODE = ["benchmark/dengesizlik_onkayit.py", "hazirla_dengesizlik.py", "benchmark/dengesizlik.py",
              "eautomllite/imbalance.py", "eautomllite/clinical.py", "benchmark/buyuk_veri.py", "benchmark/meta_eval.py",
              "benchmark/meta_dengesiz.py", "benchmark/portfolio.py"]
FULL, SCOUT, HAND25, HAND100 = "Tam tarama (12)", "Scout %25 (12)", "El ile %25 (4)", "El ile %100 (4)"
CURRENT, TUNED = "Mevcut", "Eşik"

CANDIDATES = [
    ("nhamcs_acil", "birincil", "NHAMCS 2022 acil servis kamu kullanım dosyası (CDC/NCHS)", "Acil servisten hastaneye yatış"),
    ("dogum_erken", "birincil", "ABD doğum kayıtları 2023, NVSS Natality (CDC/NCHS)", "Erken doğum (< 37 hafta), doğum öncesi bilgilerle"),
    ("nhis_kah", "birincil", "NHIS 2023 Sample Adult (CDC/NCHS)", "Koroner arter hastalığı tanısı"),
    ("nsduh_depresyon", "birincil", "NSDUH 2023 kamu kullanım dosyası (SAMHSA)", "Erişkinlerde son bir yılda majör depresif dönem"),
    ("meps_yatis", "birincil", "MEPS 2022 Full Year Consolidated, HC-243 (AHRQ)", "Yıl içinde hastane yatışı"),
    ("vitaldb_yb", "birincil", "VitalDB (Seoul National University Hospital, CC BY 4.0)", "Ameliyat sonrası yoğun bakıma yatış"),
    ("mimic_acil", "yedek-1", "MIMIC-IV-ED 2.2 + MIMIC-IV (PhysioNet, credentialed erişim)", "Acil başvurusu sonrası hastanede ölüm"),
]
EXCLUDED = [
    ("Bölüm 4.14, 4.17 ve 4.20'nin veri kümeleri ve aynı kaynakların başka yılları (NHANES, BRFSS, SPARCS, SIVEP, Meksika "
     "COVID-19, WiDS/eICU, PhysioNet 2012 ve 2019 vb.)", "Sonuçları görüldü ya da aynı aileden."),
    ("VitalDB hastane içi ölüm", "57 olgu (%0.9); en az 100 azınlık ölçütünü karşılamaz. VitalDB'de hedef yoğun bakımdır."),
    ("INSPIRE (PhysioNet)", "Credentialed erişim gerekir ve VitalDB ile aynı hastaneden (Seul Ulusal Üniversitesi Hastanesi)."),
    ("NVSS doğum kayıtlarında yenidoğan yoğun bakımı (NICU)", "Erken doğumla aynı veri ailesi; tek hedef seçildi."),
    ("Hero DMC Heart Institute yatışları (Kaggle)", "Yayında veri 'istek üzerine' denmiş; Kaggle kopyasının kaynağı doğrulanamadı."),
    ("Şili DEIS hastane taburculukları", "Değişken adları ve indirme adresi belgelerden doğrulanamadı."),
    ("Arjantin COVID-19 vaka verisi", "Öznitelikler yaş, cinsiyet ve il ile sınırlı; Meksika COVID-19 göreviyle benzer."),
]
EXPLORATORY = ("Keşifsel çalışmada (12 veri kümesi × 3 tohum, Bölüm 4.17 ve 4.20 verileri) eşikli tam tarama bugünkü tam "
               "taramadan macro F1'de ortalama +0.036 (%95 GA +0.026, +0.047) yüksek ve 12/12 veri kümesinde öndeydi; "
               "eşikli el ile %25 +0.032 (+0.023, +0.041), 12/12; weighted F1 değişimi +0.021 (alt sınır +0.0095). Eşikli "
               "el ile %25'in eşikli tam taramaya göre kaybı 0.0040 (üst sınır 0.0084), el ile %100'ün 0.0004 (0.0015). "
               "Seçilen modelin Brier skoru 0.108'den 0.084'e indi. Sınıf ağırlığı eşiğe ek kazanç sağlamadı (+0.001) ve "
               "kalibrasyonu bozdu.")
HYPOTHESES = {
    "H43": ("birincil", "Eşik seçimi tam taramanın macro F1'ini artırır: eşikli tam tarama (12) − bugünkü tam tarama (12) > 0 "
                        "(tek yönlü Wilcoxon ve ortalama farkın tek yönlü %95 bootstrap alt sınırı > 0)."),
    "H44": ("birincil", "Eşikli el ile portföy %25 (LR, RF, ET, GB), bugünkü tam taramadan (12, %100) yüksek macro F1 verir "
                        "(aynı üstünlük ölçütü)."),
    "H45": ("birincil", f"Eşik seçimi weighted F1'i düşürmez: eşikli tam tarama, bugünkü tam taramadan weighted F1'de "
                        f"δ = {DELTA} sınırında aşağı kalmaz (tek yönlü %95 bootstrap üst sınırı ≤ δ ve tek yönlü Wilcoxon, "
                        "kayıp − δ < 0)."),
    "H46": ("ikincil", f"Eşikli el ile portföy %25, eşikli tam taramadan macro F1'de δ = {DELTA} sınırında aşağı kalmaz."),
    "H47": ("ikincil", f"Eşikli el ile portföy %100, eşikli tam taramadan macro F1'de δ = {DELTA} sınırında aşağı kalmaz."),
    "H48": ("ikincil", f"Eşikli tam taramanın seçtiği modelin dış test Brier skoru, bugünkü tam taramanınkinden "
                       f"δ = {DELTA_BRIER} sınırında kötü değildir (Brier artışı için aşağı kalmama)."),
}
FAMILIES = {"birincil": ["H43", "H44", "H45"], "ikincil": ["H46", "H47", "H48"]}
PLAN = {
    "soru": "Karar eşiğini iç doğrulamada macro F1'e göre seçmek, büyük ve dengesiz klinik veride seçilen modelin macro "
            "F1'ini artırır ve dört adaylı ucuz seçimi bugünkü tam taramadan iyi yapar mı?",
    "keşifsel dayanak": EXPLORATORY,
    "veri kümeleri": f"Ön kayıtta listelenen 6 birincil aday. Kopyalar çıkarıldıktan sonra ≥ {MIN_ROWS} tekil satır, ikili "
                     f"hedef, azınlık sınıf ≥ {MIN_MINORITY} kayıt ve oranı ≤ %{MAX_MINORITY_SHARE * 100:.0f}, önceki "
                     "çalışmaların (ana 19, bağımsız 15, OpenML 52, Bölüm 4.17 ve 4.20) kaynaklarıyla aynı aileden olmayan "
                     f"ve satır örtüşmesi ≤ %20. Uygun birincil aday {MIN_DATASETS}'dan azsa yedek eklenir. Ortak kurum "
                     "(CDC/NCHS) farklı veri sistemleri aynı aile sayılmaz; aynı kişileri içermezler.",
    "hazırlık": "hazirla_dengesizlik.py içindeki önceden yazılmış beyaz listeli dönüşümler. intake adımı benchmark.buyuk_veri "
                f"ile aynıdır: hedef eksikleri ve kopyalar çıkarılır, {MAX_ROWS} satırdan büyük veride hedefe göre tabakalı "
                f"sabit örneklem (tohum {CAP_SEED}) alınır.",
    "protokol": "benchmark.dengesizlik run: 3 tohum (0, 1, 2), %80/%20 dış bölme, %25 alt örneklem, 5 × 1 tabakalı CV, "
                "12 model. Keşifsel çalışmayla aynıdır.",
    "dengeleme biçimleri": "Mevcut: kayıttaki ayarlar, karar predict ile. Eşik: aynı modeller, ikili sınıfta karar eşiği "
                           "0.01–0.99 ızgarasında kat dışı olasılıklarla macro F1'i en yüksek yapan değer; iç doğrulama skoru "
                           "çapraz uydurmayla (her katın eşiği diğer katlardan), final eşik tüm kat dışı olasılıklardan; "
                           "%25 koşulunda eşik alt örneklemden. Ağırlık ve Ağırlık + eşik: tüm modeller sınıf dengeli "
                           "(eautomllite.imbalance). Pozitif sınıf azınlık sınıfıdır.",
    "seçim kuralı": "Ana deneyle aynı: macro F1'de en iyiye 0.005 yakın adaylardan fit süresi en kısa olan. Seçilen model "
                    "dış eğitimin tamamıyla eğitilip dış testte bir kez değerlendirilir.",
    "metrikler": "Birincil: dış test macro F1. İkincil: weighted F1 ve Brier skoru. Bilgi amaçlı: duyarlılık, özgüllük, PPV, "
                 "NPV, PR-AUC, kalibrasyon eğimi ve büyük ölçekte kalibrasyon farkı.",
    "karar kuralı": f"Üstünlük (H43, H44): Holm düzeltmeli tek yönlü Wilcoxon p < {ALPHA} ve bootstrap alt sınırı > 0. Aşağı "
                    f"kalmama (H45–H48): üst sınır ≤ δ ve Holm düzeltmeli Wilcoxon p < {ALPHA}. Birim veri kümesidir "
                    f"(tohumlar önce ortalanır). B = {B_BOOT}, tohum {BOOT_SEED}.",
    "aileler": "Birincil H43–H45 ve ikincil H46–H48 ayrı Holm ile düzeltilir.",
    "bilgi amaçlı": "Ağırlık ve Ağırlık + eşik biçimleri, Scout %25, Meta-B %25 (OpenML + Bölüm 4.17 deneyimi), seçilen "
                    "modeller, eşik değerleri, veri kümesi bazında tablolar ve klinik ölçütler.",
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
    if os.path.isdir("dengesizlik_ham") and os.listdir("dengesizlik_ham"):
        print("⚠️  dengesizlik_ham klasöründe dosya var. Ön kayıt verilere bakılmadan yapılmalıdır.")
    exp = experience_hashes(args)
    for k, v in exp.items():
        if not v["files"]:
            print(f"⚠️  Deneyim tabanı bulunamadı: {k} ({v['path']}). Meta-B (bilgi amaçlı) hesaplanamaz.")
    payload = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "hypotheses": HYPOTHESES,
               "families": FAMILIES, "analysis_plan": PLAN,
               "candidates": [dict(zip(("ad", "rol", "kaynak", "gorev"), c)) for c in CANDIDATES],
               "excluded": [dict(zip(("veri", "neden"), e)) for e in EXCLUDED], "experience": exp,
               "constants": {"delta": DELTA, "delta_brier": DELTA_BRIER, "alpha": ALPHA, "min_rows": MIN_ROWS,
                             "min_minority": MIN_MINORITY, "max_minority_share": MAX_MINORITY_SHARE,
                             "min_datasets": MIN_DATASETS, "max_rows": MAX_ROWS, "cap_seed": CAP_SEED},
               "code_sha256": code_hashes(), "python": sys.version.split()[0]}
    with open(path, "w", encoding="utf-8") as s:
        json.dump(payload, s, ensure_ascii=False, indent=2)
    lock_hash = sha256_file(path)
    lines = ["# Ön kayıt: eAutoMLLite'ta sınıf dengesizliğine duyarlı model seçiminin sınanması", "",
             f"Tarih (UTC): {payload['created_utc']}  ", f"Kilit dosyası SHA-256: `{lock_hash}`", "", "## Amaç",
             "Bölüm 4.20'de dört adaylı seçim büyük ve dengesiz veride macro F1 kaybı vermiştir. Keşifsel çalışma kaybın "
             "0.5 karar eşiğinden kaynaklandığını ve eşiği iç doğrulamada seçmenin hem tam taramayı hem dört adaylı seçimi "
             "iyileştirdiğini göstermiştir. Bu çalışma bulguyu yeni veri kümelerinde sınar.", "",
             "## Keşifsel dayanak", EXPLORATORY, "", "## Hipotezler"]
    lines += [f"- **{k}** ({kind}): {text}" for k, (kind, text) in HYPOTHESES.items()]
    lines += ["", "## Analiz planı"] + [f"- **{k}:** {v}" for k, v in PLAN.items() if k != "keşifsel dayanak"]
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
    for d in (args.main_data, args.validation_data, args.openml_data, args.big_data, args.meta_data):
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
    out["analize_girer"] = "Hayır"
    out.loc[(out.role == "birincil") & (out.uygun == "Evet"), "analize_girer"] = "Evet"
    need = max(0, MIN_DATASETS - int((out.analize_girer == "Evet").sum()))
    for _, r in out[out.role.str.startswith("yedek")].sort_values("role").iterrows():
        if need and r.uygun == "Evet":
            out.loc[out.dataset == r.dataset, "analize_girer"] = "Evet"
            need -= 1
    out.to_csv(os.path.join(args.data_dir, "uygunluk_denetimi.csv"), index=False)
    print(out.to_string(index=False))
    keep = out.loc[out.analize_girer == "Evet", "dataset"].tolist()
    reg = json.load(open(os.path.join(args.data_dir, "registry.json"), encoding="utf-8"))
    reg["analysis_set"] = keep
    json.dump(reg, open(os.path.join(args.data_dir, "registry.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nAnalize girecek veri kümesi: {len(keep)} (gereken en az {MIN_DATASETS}). Koşu:\n  python -m benchmark.dengesizlik "
          f"run --data-dirs {args.data_dir} --out-dir {RESULTS} --seeds 0 1 2")


# ----------------------------------------------------------------------------- 7. analyze
def _boot(d, q):
    d = np.asarray(d, float)
    if len(d) < 2:
        return np.nan
    rng = np.random.default_rng(BOOT_SEED)
    return float(np.percentile(d[rng.integers(0, len(d), (B_BOOT, len(d)))].mean(axis=1), q))


def _holm(ps):
    ps = np.asarray(ps, float)
    order, adj, run_ = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run_ = max(run_, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run_
    return adj


def _superior(d):
    d = np.asarray(d, float)
    p = stats.wilcoxon(d, alternative="greater", zero_method="zsplit").pvalue if np.any(np.abs(d) > 1e-12) else 1.0
    return {"kind": "üstünlük", "n": len(d), "stat": float(d.mean()), "bound": _boot(d, 5), "p": float(p),
            "count": int((d > 0).sum())}


def _noninferior(loss, delta):
    loss = np.asarray(loss, float)
    p = stats.wilcoxon(loss - delta, alternative="less", zero_method="zsplit").pvalue if len(loss) >= 2 else np.nan
    return {"kind": "aşağı kalmama", "n": len(loss), "stat": float(loss.mean()), "bound": _boot(loss, 95), "p": float(p),
            "count": int((loss > delta).sum())}


def hypotheses(per):
    def w(col, variant, condition):
        return per[(per.variant == variant) & (per.condition == condition)].set_index("dataset")[col]

    def pair(a, b):
        return pd.concat([a, b], axis=1).dropna()

    m_cf, m_tf = w("f1_macro", CURRENT, FULL), w("f1_macro", TUNED, FULL)
    m_t25, m_t100 = w("f1_macro", TUNED, HAND25), w("f1_macro", TUNED, HAND100)
    w_cf, w_tf = w("f1_weighted", CURRENT, FULL), w("f1_weighted", TUNED, FULL)
    b_cf, b_tf = w("Brier", CURRENT, FULL), w("Brier", TUNED, FULL)
    x = pair(m_tf, m_cf)
    res = {"H43": _superior(x.iloc[:, 0] - x.iloc[:, 1])}
    x = pair(m_t25, m_cf)
    res["H44"] = _superior(x.iloc[:, 0] - x.iloc[:, 1])
    x = pair(w_cf, w_tf)
    res["H45"] = _noninferior(x.iloc[:, 0] - x.iloc[:, 1], DELTA)
    x = pair(m_tf, m_t25)
    res["H46"] = _noninferior(x.iloc[:, 0] - x.iloc[:, 1], DELTA)
    x = pair(m_tf, m_t100)
    res["H47"] = _noninferior(x.iloc[:, 0] - x.iloc[:, 1], DELTA)
    x = pair(b_tf, b_cf)
    res["H48"] = _noninferior(x.iloc[:, 0] - x.iloc[:, 1], DELTA_BRIER)
    for fam, hs in FAMILIES.items():
        adj = _holm([res[h]["p"] for h in hs])
        for h, a in zip(hs, adj):
            r = res[h]
            r["p_holm"] = float(a)
            if r["kind"] == "üstünlük":
                r["karar"] = "Desteklendi" if r["bound"] > 0 and a < ALPHA else "Desteklenmedi"
            else:
                limit = DELTA_BRIER if h == "H48" else DELTA
                r["karar"] = "Desteklendi" if r["bound"] <= limit and a < ALPHA else "Desteklenmedi"
    return res


def analyze(args):
    from . import dengesizlik as d
    from .analyze import load_runs
    locked, lock_hash, deviations = verify(args)
    reg = json.load(open(os.path.join(args.data_dir, "registry.json"), encoding="utf-8"))
    keep = set(reg.get("analysis_set", reg["datasets"]))
    runs = [r for r in load_runs(os.path.join(args.targets, "raw")) if r["dataset"] in keep]
    plans = d._meta_plans(runs, SimpleNamespace(sources=args.sources, big_sources=args.big_sources))
    data = d.build_rows(runs, plans)
    os.makedirs(args.out_dir, exist_ok=True)
    data.to_csv(os.path.join(args.out_dir, "kosu.csv"), index=False)
    numeric = ["f1_macro", "f1_weighted", "balanced_accuracy", *d.CLINICAL, "cpu", "threshold", "minority_share"]
    per = data.groupby(["source", "dataset", "variant", "condition"])[numeric].mean().reset_index()
    per.round(4).to_csv(os.path.join(args.out_dir, "veri_kumesi.csv"), index=False)
    n_ds = per.dataset.nunique()
    if n_ds < MIN_DATASETS:
        deviations.append(f"Analize giren veri kümesi sayısı {n_ds} < {MIN_DATASETS}")
    res = hypotheses(per)
    table = pd.DataFrame([{"hipotez": h, "aile": HYPOTHESES[h][0], **res[h]} for h in HYPOTHESES])
    table.round(4).to_csv(os.path.join(args.out_dir, "hipotezler.csv"), index=False)
    summary = d.summarize(per)
    summary.round(4).to_csv(os.path.join(args.out_dir, "ozet.csv"), index=False)
    clinical = per.groupby(["variant", "condition"])[d.CLINICAL + ["threshold"]].mean().reset_index()
    clinical.round(4).to_csv(os.path.join(args.out_dir, "klinik_ozet.csv"), index=False)
    lines = ["# Sınıf dengesizliğine duyarlı seçim: ön kayıtlı sonuçlar", "",
             f"Kilit dosyası SHA-256: `{lock_hash}` (ön kayıt: {locked['created_utc']}). Veri kümesi: {n_ds} "
             f"({', '.join(sorted(per.dataset.unique()))}); koşu: {len(runs)}.", "",
             "## Önceden kayıtlı hipotezler", "",
             "| Hipotez | Aile | Tür | n | Değer | Sınır | Lehte / aşan veri | p | Holm p | Karar |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {r.hipotez} | {r.aile} | {r.kind} | {r.n} | {r.stat:+.4f} | {r.bound:+.4f} | {r.count} | "
                     f"{r.p:.4f} | {r.p_holm:.4f} | {r.karar} |")
    lines += ["", "Değer: üstünlükte ortalama fark (alt sınır), aşağı kalmamada ortalama kayıp (üst sınır). Üstünlükte "
              "'lehte' farkın pozitif olduğu, aşağı kalmamada 'aşan' kaybın δ'yı aştığı veri kümesi sayısıdır.", "",
              "## Bilgi amaçlı özet (veri kümeleri ortalaması)", "",
              "| Biçim | Koşul | Macro F1 | Kayıp | Üst sınır | Kazanç | Weighted değişim | CPU hızlanması |",
              "|---|---|---|---|---|---|---|---|"]
    for r in summary.itertuples():
        lines.append(f"| {r.variant} | {r.condition} | {r.macro_f1:.4f} | {r.loss:+.4f} | {d._fmt(r.loss_upper)} | "
                     f"{r.gain_vs_current_full:+.4f} | {r.weighted_change:+.4f} | {r.cpu_speedup:.2f}× |")
    lines += ["", "## Ön kayıttan sapmalar"] + ([f"- {x}" for x in deviations] or ["- Yok."])
    open(os.path.join(args.out_dir, "onkayit_rapor.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Sınıf dengesizliğine duyarlı seçimin ön kayıtlı sınanması")
    ap.add_argument("command", choices=["lock", "verify", "intake", "audit", "check", "analyze"])
    ap.add_argument("--prereg-dir", default=PREREG_DIR)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--spec", default="dengesizlik_spec.json")
    ap.add_argument("--main-data", default="benchmark_data")
    ap.add_argument("--validation-data", default="benchmark_data_validation")
    ap.add_argument("--openml-data", default="benchmark_data_openml")
    ap.add_argument("--big-data", default="benchmark_data_buyuk")
    ap.add_argument("--meta-data", default="benchmark_data_meta")
    ap.add_argument("--sources", default="openml_results/raw_f1_weighted")
    ap.add_argument("--big-sources", default="buyuk_results/raw_f1_weighted")
    ap.add_argument("--targets", default=RESULTS)
    ap.add_argument("--out-dir", default=ANALYSIS)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.command == "verify":
        locked, h, dev = verify(a)
        print(f"Kilit {h}; sapmalar: {dev or 'yok'}")
        return
    {"lock": lock, "intake": intake, "audit": audit, "check": check, "analyze": analyze}[a.command](a)


if __name__ == "__main__":
    main()
