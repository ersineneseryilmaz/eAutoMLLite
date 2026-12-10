# -*- coding: utf-8 -*-
"""Sinirsel meta-öğrenmenin ön kayıtlı çok merkezli tekrarı (H24–H30).

Bölüm 4.16'daki vaka çalışmasında, ortak şemalı dört kalp hastalığı merkezinde yeni bir merkez sınıf başına yalnızca
5 etiketli hastayla katıldığında FOMAML ve MAML başlangıçları en yüksek macro F1 değerini vermiştir. Bu çalışma
bulguyu, aynı hiperparametrelerle ve önceden kilitlenen hipotezlerle iki ailede sınar:

  A. Kalp hastalığı: kaynaklar UCI'ın dört merkezi, hedefler yeni ülke kohortları (Hindistan tam şema,
     İran kısmi şema). Çıkarım birimi tekrardır (kohort içi bölmeler).
  B. Yoğun bakım (WiDS 2020 / GOSSIS): her uygun hastane sırayla hedef, diğer hastaneler kaynaktır.
     Çıkarım birimi hastanedir.

Adımlar (sırası önemlidir):
  1. lock     Hipotezler, analiz planı, aday listesi, hiperparametreler ve kod parmak izleri (preregistration_sinirsel/).
  2. (hazırla) python hazirla_sinirsel_meta.py   -> sinirsel_ham/ ve sinirsel_meta_spec.json
  3. check    Uygunluk: satır ve sınıf sayısı, UCI kaynaklarıyla satır örtüşmesi, WiDS hastane ölçütleri.
  4. run      Koşu (kaldığı yerden devam eder): sinirsel_sonuclar/
  5. analyze  Kilidi doğrular, yalnızca kayıtlı testleri hesaplar ve sapmaları raporlar.

Kullanım:
  python -m benchmark.sinirsel_meta_onkayit lock
  python hazirla_sinirsel_meta.py
  python -m benchmark.sinirsel_meta_onkayit check
  python -m benchmark.sinirsel_meta_onkayit run
  python -m benchmark.sinirsel_meta_onkayit analyze
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, recall_score

from eautomllite.neural_meta import adapt, episode_gradient, forward, init_params
from .neural_meta_case import HP, SupportScaler, stratified

warnings.filterwarnings("ignore")
PREREG_DIR, SPEC, RESULTS, ANALYSIS = "preregistration_sinirsel", "sinirsel_meta_spec.json", "sinirsel_sonuclar", "sinirsel_analiz"
ALPHA, B_BOOT, BOOT_SEED = 0.05, 10000, 2026
SHOTS = [2, 5, 10, 20, 30]
SOURCE_COUNTS = {"kalp": [2, 3], "wids": [3, 10, 30]}  # FOMAML, rastgele kaynak alt kümesi
REPS_HEART, REPS_WIDS = 50, 10
MIN_HEART_ROWS, MIN_HEART_CLASS, MAX_OVERLAP = 100, 30, 0.20
WIDS_TARGET_ROWS, WIDS_TARGET_POS, WIDS_SOURCE_POS, WIDS_MIN_TARGETS = 300, 40, 30, 10
MIN_PARTIAL_FEATURES = 6
PRIMARY_METHOD = "FOMAML"
METHODS = ["Reptile", "FOMAML", "MAML", "Havuzlanmış ön eğitim", "Rastgele başlangıç (15 adım)",
           "Rastgele başlangıç (200 adım)", "Lojistik regresyon (yalnız destek)", "Rastgele orman (yalnız destek)"]
LR, POOL = "Lojistik regresyon (yalnız destek)", "Havuzlanmış ön eğitim"
CODE = ["benchmark/sinirsel_meta_onkayit.py", "hazirla_sinirsel_meta.py", "benchmark/neural_meta_case.py",
        "eautomllite/neural_meta.py"]

CANDIDATES = [
    ("uci_dort_merkez", "kalp kaynağı", "UCI Heart Disease (Janosi vd., 1989): Cleveland, Macaristan, İsviçre, Long Beach VA",
     "Bölüm 4.16 ile aynı dört merkez. Statlog, Cleveland'ın alt kümesi olduğu için alınmaz."),
    ("hindistan", "kalp hedefi (birincil)", "Mendeley Data, Doppala & Bhattacharyya (2021), doi:10.17632/dzz48mvjht.1",
     "Hindistan'da çok uzmanlıklı bir hastane, 1.000 hasta, UCI ile aynı 11 öznitelik (+ damar sayısı, kullanılmaz)."),
    ("zalizadeh", "kalp hedefi (ikincil, kısmi şema)", "UCI 412, Alizadehsani vd. (2013), doi:10.24432/C5Q31T",
     "İran, 303 hasta, koroner arter hastalığı (anjiyografi). Önceden yazılmış eşlemeyle 7 ortak öznitelik."),
    ("wids2020", "yoğun bakım (hastane düzeyi)", "PhysioNet WiDS Datathon 2020 (Lee vd., 2020), GOSSIS",
     "Hastane kimliği taşıyan çok merkezli yoğun bakım kayıtları, hastane içi ölüm, önceden sabitlenen 36 öznitelik."),
]
EXCLUDED = [
    ("Statlog Heart (UCI 145)", "Cleveland kayıtlarının yeniden işlenmiş alt kümesi."),
    ("IEEE DataPort birleşik kalp veri kümesi (Siddhartha, 2020), Kaggle Heart Failure Prediction (918) ve Mendeley "
     "doi:10.17632/nt4y898vyh.1 (918 hasta)", "Aynı beş UCI kaynağının birleştirilmiş kopyaları."),
    ("FLamby Fed-Heart-Disease", "Aynı dört UCI merkezi."),
    ("Mendeley doi:10.17632/65gxgy2nmg.1 (Irak Kürdistanı, 1.319 hasta)", "Farklı şema (troponin, CK-MB) ve farklı hedef (kalp krizi)."),
    ("Mendeley doi:10.17632/xjhrfdzymx.3 (Özbekistan, 1.294 hasta)", "12 sınıflı tanı hedefi, ortak şema yok."),
    ("eICU-CRD Demo", "Hastane başına kayıt sayısı hedef ölçütünü karşılamaz."),
    ("PhysioNet 2019 sepsis", "Yalnızca iki açık hastane, hedef merkez sayısı yetersiz."),
]
HYPOTHESES = {
    "H24": ("birincil", "Hindistan kohortunda, sınıf başına K = 5 etiketli hastayla, FOMAML başlangıcının macro F1 değeri yalnızca "
                        "destek verisiyle eğitilen lojistik regresyonunkinden yüksektir (birim: tekrar)."),
    "H25": ("birincil", "WiDS 2020 hastanelerinde, K = 5'te FOMAML başlangıcının macro F1 değeri yalnızca destek verisiyle "
                        "eğitilen lojistik regresyonunkinden yüksektir (birim: hastane)."),
    "H26": ("birincil", "WiDS 2020 hastanelerinde, K = 5'te FOMAML başlangıcının macro F1 değeri, aynı kaynaklarla havuzlanmış "
                        "ön eğitim ve aynı ince ayarla elde edilenden yüksektir (birim: hastane)."),
    "H27": ("ikincil", "Hindistan kohortunda, K = 5'te FOMAML, havuzlanmış ön eğitimden yüksek macro F1 verir (birim: tekrar)."),
    "H28": ("ikincil", "WiDS 2020 hastanelerinde FOMAML'ın lojistik regresyona üstünlüğü K arttıkça azalır: "
                       "(FOMAML − LR)_K=5 − (FOMAML − LR)_K=20 > 0 (birim: hastane)."),
    "H29": ("ikincil", "İran kohortunda (kısmi şema), K = 5'te FOMAML, yalnızca destek verisiyle eğitilen lojistik regresyondan "
                       "yüksek macro F1 verir (birim: tekrar)."),
    "H30": ("ikincil", "WiDS 2020 hastanelerinde, K = 5'te tüm kaynak hastanelerle meta-eğitilen FOMAML, rastgele seçilen 3 kaynak "
                       "hastaneyle meta-eğitilen FOMAML'dan yüksek macro F1 verir (kaynak merkez sayısının etkisi, birim: hastane)."),
}
FAMILIES = {"birincil": ["H24", "H25", "H26"], "ikincil": ["H27", "H28", "H29", "H30"]}
PLAN = {
    "soru": "Ortak şemalı merkezlerden öğrenilen meta başlangıç, yeni bir merkezde çok az etiketli hastayla yalnızca o merkezin "
            "verisiyle kurulan modelden ve sıradan aktarımdan (havuzlanmış ön eğitim) daha iyi sonuç verir mi?",
    "hiperparametreler": "Bölüm 4.16 ile aynıdır ve değiştirilmez (kilit.json içinde). Ayar yapılmaz.",
    "protokol": f"Birini-dışarıda-bırak: hedef merkez meta-eğitimde görülmez. Hedefte sınıf başına K ∈ {SHOTS} destek örneği, "
                "kalan hastalar test kümesidir. Eksik değer doldurma ve ölçekleme yalnızca destek örnekleriyle yapılır. "
                f"Tekrar: kalp hedeflerinde {REPS_HEART}, WiDS hastanelerinde {REPS_WIDS}.",
    "yöntemler": ", ".join(METHODS) + f". Birincil yöntem {PRIMARY_METHOD}'dır (Bölüm 4.16'da MAML ile aynı başarım, daha düşük maliyet).",
    "havuzlanmış ön eğitim": "Meta-eğitimle aynı toplam gradyan adımı (iterasyon × 2 görev × iç adım), sınıf dengeli mini "
                             "yığınlarla (her sınıftan batch/2 örnek). Ardından hedefte meta başlangıçlarla aynı ince ayar.",
    "kalp ailesi": "Kaynaklar UCI'ın dört merkezidir. Hindistan kohortu tam şemayla (11 öznitelik), İran kohortu önceden yazılmış "
                   "eşlemeyle kısmi şemayla değerlendirilir. Kısmi şemada kaynaklar da aynı alt şemaya indirilir ve meta-eğitim "
                   "bu alt şemayla yapılır.",
    "wids ailesi": f"Her hastane bir merkezdir. Hedef: ≥ {WIDS_TARGET_ROWS} kayıt ve ≥ {WIDS_TARGET_POS} ölüm. Kaynak: hedef dışındaki "
                   f"≥ {WIDS_SOURCE_POS} ölümlü hastaneler. Uygun hedef hastane sayısı {WIDS_MIN_TARGETS}'dan azsa H25, H26 ve H28 "
                   "sınanamadı olarak raporlanır.",
    "uygunluk": f"Kalp hedefi: ≥ {MIN_HEART_ROWS} satır, her sınıfta ≥ {MIN_HEART_CLASS} hasta, UCI kaynaklarıyla satır örtüşmesi "
                f"≤ %{MAX_OVERLAP * 100:.0f}. Kısmi şemada en az {MIN_PARTIAL_FEATURES} öznitelik eşlenmelidir.",
    "birincil ölçüt": "Pozitif sınıfı hastalık veya ölüm olan ikili hedefte dış test macro F1.",
    "karar kuralı": "Fark d = FOMAML − referans (H28'de K = 5 ve K = 20 farklarının farkı). Bir hipotez, birim düzeyindeki d "
                    "değerlerinin tek yönlü Wilcoxon testi (alternatif: büyüktür, zsplit) aile içinde Holm düzeltmesinden sonra "
                    f"p < {ALPHA} verdiğinde ve ortalama d'nin tek yönlü %95 bootstrap alt sınırı > 0 olduğunda desteklenir "
                    f"(B = {B_BOOT}, tohum {BOOT_SEED}).",
    "aileler": "Birincil: H24, H25, H26. İkincil: H27, H28, H29, H30. Holm düzeltmesi aile içinde ayrı uygulanır.",
    "K eğrisi": f"K ∈ {SHOTS}. Yarar sınırı K* (betimsel): FOMAML − LR farkının birim düzeyindeki ortalamasının tek yönlü %95 "
                "bootstrap alt sınırının K = 5'ten bu K'ya kadar bütün değerlerde 0'ın üzerinde kaldığı en büyük K (K = 2 ayrıca raporlanır). Aynı tanım havuzlanmış ön eğitim için de raporlanır.",
    "kaynak merkez sayısı": f"Her tekrarda FOMAML ayrıca rastgele seçilen m kaynak merkezle meta-eğitilir: kalpte m ∈ "
                            f"{SOURCE_COUNTS['kalp']} (tümü 4), WiDS'te m ∈ {SOURCE_COUNTS['wids']} (tümü uygun kaynak hastaneler). "
                            "Alt küme her tekrarda tekrar tohumuyla çekilir. Betimsel olarak m ile macro F1 arasındaki Spearman "
                            "korelasyonu ve K × m tablosu raporlanır.",
    "betimsel": "Diğer yöntemler ve K değerleri, weighted F1, pozitif sınıf duyarlılığı, özgüllük, PR-AUC, Brier skoru, kalibrasyon "
                "eğimi ve büyük ölçekte kalibrasyon farkı (ortalama olasılık − gözlenen oran), meta-eğitim CPU süresi, hastane "
                "bazında sonuçlar.",
    "sınırlılık": "Kalp ailesinde birim tekrardır, bu nedenle çıkarım o kohortun bölmeleri için geçerlidir. Kohortlar arası "
                  "genelleme WiDS ailesinde hastane birimiyle sınanır.",
    "önceki kullanım": "Hindistan kohortu ana deneyde (19 veri kümesi), WiDS 2020 büyük ölçekli doğrulamada model seçimi için "
                       "kullanılmıştır. UCI'ın dört merkezi Bölüm 4.16'da kullanılmıştır. Bu çalışmanın sorusu (meta başlangıcın az "
                       "etiketli uyarlamadaki etkisi) Hindistan, İran ve WiDS verilerinde hiç sınanmamıştır.",
    "raporlama": "Sonuçlar desteklensin ya da desteklenmesin bu plana göre raporlanır. Her sapma gerekçesiyle belirtilir.",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as s:
        for chunk in iter(lambda: s.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def code_hashes():
    root = project_root()
    return {p: sha256_file(os.path.join(root, p)) for p in CODE if os.path.exists(os.path.join(root, p))}


CONSTANTS = {"alpha": ALPHA, "bootstrap": B_BOOT, "bootstrap_seed": BOOT_SEED, "shots": SHOTS, "source_counts": SOURCE_COUNTS, "reps_heart": REPS_HEART,
             "reps_wids": REPS_WIDS, "min_heart_rows": MIN_HEART_ROWS, "min_heart_class": MIN_HEART_CLASS,
             "max_overlap": MAX_OVERLAP, "wids_target_rows": WIDS_TARGET_ROWS, "wids_target_pos": WIDS_TARGET_POS,
             "wids_source_pos": WIDS_SOURCE_POS, "wids_min_targets": WIDS_MIN_TARGETS,
             "min_partial_features": MIN_PARTIAL_FEATURES, "primary_method": PRIMARY_METHOD, "hp": HP}


# ----------------------------------------------------------------------------- 1. lock
def lock(args):
    os.makedirs(PREREG_DIR, exist_ok=True)
    path = os.path.join(PREREG_DIR, "kilit.json")
    if os.path.exists(path) and not args.force:
        raise SystemExit(f"{path} zaten var. Ön kayıt bir kez yapılır; değiştirmek bir sapmadır (--force).")
    if os.path.isdir("sinirsel_ham") and os.listdir("sinirsel_ham"):
        print("⚠️  sinirsel_ham klasöründe dosya var. Ön kayıt, hazırlık betiği çalıştırılmadan yapılmalıdır.")
    payload = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "hypotheses": HYPOTHESES,
               "families": FAMILIES, "analysis_plan": PLAN,
               "candidates": [dict(zip(("ad", "rol", "kaynak", "not"), c)) for c in CANDIDATES],
               "excluded": [dict(zip(("veri", "neden"), e)) for e in EXCLUDED], "constants": CONSTANTS,
               "code_sha256": code_hashes(), "python": sys.version.split()[0]}
    with open(path, "w", encoding="utf-8") as s:
        json.dump(payload, s, ensure_ascii=False, indent=2)
    lock_hash = sha256_file(path)
    lines = ["# Ön kayıt: eAutoMLLite sinirsel meta-öğrenmenin çok merkezli tekrarı", "",
             f"Tarih (UTC): {payload['created_utc']}  ", f"Kilit dosyası SHA-256: `{lock_hash}`", "",
             "## Amaç",
             "TİK4 raporunun Bölüm 4.16'sındaki bulgunun (yeni bir merkezde sınıf başına 5 etiketli hastayla FOMAML ve MAML "
             "başlangıçlarının en yüksek macro F1'i vermesi) farklı ülkelerden ortak şemalı kalp hastalığı kohortlarında ve "
             "hastane düzeyinde çok merkezli yoğun bakım verisinde, aynı hiperparametrelerle ve önceden kilitlenen hipotezlerle "
             "sınanması.", "", "## Hipotezler"]
    lines += [f"- **{k}** ({kind}): {text}" for k, (kind, text) in HYPOTHESES.items()]
    lines += ["", "## Analiz planı"] + [f"- **{k}:** {v}" for k, v in PLAN.items()]
    lines += ["", "## Sabit hiperparametreler (Bölüm 4.16)", "", "```", json.dumps(HP, ensure_ascii=False), "```",
              "", "## Aday veriler (sabit liste)", "", "| Ad | Rol | Kaynak | Not |", "|---|---|---|---|"]
    lines += [f"| {a} | {r} | {k} | {n} |" for a, r, k, n in CANDIDATES]
    lines += ["", "## Değerlendirilip alınmayanlar", "", "| Veri | Neden |", "|---|---|"]
    lines += [f"| {v} | {n} |" for v, n in EXCLUDED]
    lines += ["", "## Dondurulan bileşenler", f"- Kod dosyaları: {len(payload['code_sha256'])} (parmak izleri kilit.json içinde)", "",
              "## Taahhüt", "Hazırlık betiği bu kayıttan sonra çalıştırılacaktır. Sonuçlar, hipotezler desteklensin ya da "
              "desteklenmesin, bu plana göre raporlanacaktır."]
    with open(os.path.join(PREREG_DIR, "on_kayit.md"), "w", encoding="utf-8") as s:
        s.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n🔒 {path} ve on_kayit.md oluşturuldu (SHA-256 {lock_hash}). İkisini ve seçim kaydını OSF'ye yükleyin.")


def verify():
    path = os.path.join(PREREG_DIR, "kilit.json")
    if not os.path.exists(path):
        raise SystemExit("Ön kayıt yok: önce 'lock' çalıştırın.")
    locked = json.load(open(path, encoding="utf-8"))
    deviations = []
    for p, h in code_hashes().items():
        if locked["code_sha256"].get(p) != h:
            deviations.append(f"Kod dosyası kilitten sonra değişmiş: {p}")
    if locked["constants"]["hp"] != HP:
        deviations.append("Hiperparametreler kilitteki değerlerden farklı.")
    return locked, deviations


# ----------------------------------------------------------------------------- veri
def load_spec():
    if not os.path.exists(SPEC):
        raise SystemExit(f"{SPEC} yok: önce 'python hazirla_sinirsel_meta.py' çalıştırın.")
    return json.load(open(SPEC, encoding="utf-8"))


def _xy(frame, feats):
    return frame[feats].to_numpy(float), frame["target"].to_numpy(int)


def _sig(X):
    return {tuple(np.round(r, 3)) for r in X}


def check(args):
    spec = load_spec()
    rows, decision = [], {"kalp": [], "wids_hedef": [], "wids_kaynak": []}
    src = {n: pd.read_csv(i["file"]) for n, i in spec["kalp_kaynaklar"].items()}
    for key, info in spec["kalp_hedefler"].items():
        f, feats = pd.read_csv(info["file"]), info["features"]
        counts = f["target"].value_counts()
        X, _ = _xy(f, feats)
        pool = set().union(*[_sig(_xy(s, feats)[0]) for s in src.values()])
        overlap = float(np.mean([tuple(np.round(r, 3)) in pool for r in X]))
        ok = (len(f) >= MIN_HEART_ROWS and counts.min() >= MIN_HEART_CLASS and len(counts) == 2 and overlap <= MAX_OVERLAP
              and (key == "hindistan" or len(feats) >= MIN_PARTIAL_FEATURES))
        rows.append({"aile": "kalp", "ad": key, "satir": len(f), "en_kucuk_sinif": int(counts.min()), "oznitelik": len(feats),
                     "ortusme": round(overlap, 3), "analize_girer": "Evet" if ok else "Hayır"})
        if ok:
            decision["kalp"].append(key)
    if spec.get("wids"):
        w = pd.read_csv(spec["wids"]["file"])
        g = w.groupby("hospital_id")["target"].agg(["size", "sum"])
        for hid, r in g.iterrows():
            tgt = r["size"] >= WIDS_TARGET_ROWS and r["sum"] >= WIDS_TARGET_POS
            srcok = r["sum"] >= WIDS_SOURCE_POS and (r["size"] - r["sum"]) >= WIDS_SOURCE_POS
            rows.append({"aile": "wids", "ad": int(hid), "satir": int(r["size"]), "en_kucuk_sinif": int(min(r["sum"], r["size"] - r["sum"])),
                         "oznitelik": len(spec["wids"]["features"]), "ortusme": np.nan,
                         "analize_girer": "Hedef ve kaynak" if tgt else ("Kaynak" if srcok else "Hayır")})
            if tgt:
                decision["wids_hedef"].append(int(hid))
            if srcok:
                decision["wids_kaynak"].append(int(hid))
    os.makedirs(RESULTS, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "uygunluk.csv"), index=False)
    json.dump(decision, open(os.path.join(RESULTS, "uygun_merkezler.json"), "w", encoding="utf-8"), indent=1)
    print(pd.DataFrame([r for r in rows if r["aile"] == "kalp"]).to_string(index=False))
    print(f"\nWiDS: {len(decision['wids_hedef'])} hedef hastane, {len(decision['wids_kaynak'])} kaynak hastane "
          f"(alt sınır {WIDS_MIN_TARGETS} hedef).")
    print("Sonraki adım: python -m benchmark.sinirsel_meta_onkayit run")


# ----------------------------------------------------------------------------- koşu
def make_episode(site, rng):
    X, y = site
    s = stratified(y, HP["support"], rng)
    q = stratified(y, HP["query"], rng, exclude=s)
    sc = SupportScaler().fit(X[s])
    return sc.transform(X[s]), y[s], sc.transform(X[q]), y[q]


def meta_train(sources, method, n_features, seed):
    rng = np.random.default_rng(seed)
    params = init_params(n_features, HP["hidden"], 2, seed)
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


def pooled_pretrain(sources, n_features, seed):
    """Havuzlanmış ön eğitim: meta-eğitimle aynı toplam gradyan adımı. Mini yığınlar sınıf dengelidir (her sınıftan
    batch/2 örnek, iadeli), böylece kaynak sınıf oranı meta epizotlarındaki dengeyle aynıdır. Dengesiz kaynaklarda
    (ör. yoğun bakım ölümü) havuzlanmış modelin yalnızca çoğunluk sınıfını öğrenmesi önlenir."""
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for X, y in sources:
        Xs.append(SupportScaler().fit(X).transform(X)); ys.append(y)
    X, y = np.vstack(Xs), np.concatenate(ys)
    by_class = [np.flatnonzero(y == c) for c in (0, 1)]
    weights = init_params(n_features, HP["hidden"], 2, seed)
    half = HP["batch"] // 2
    for _ in range(HP["iterations"] * 2 * HP["inner_steps"]):
        idx = np.concatenate([rng.choice(ix, size=half, replace=True) for ix in by_class])
        weights, _ = adapt(weights, X[idx], y[idx], HP["inner_lr"] * 2.5, 1, rng, HP["batch"])
    return weights


def clinical(y, prob):
    """Pozitif sınıf (1 = hastalık/ölüm) için ikincil ölçütler."""
    pred = (prob >= 0.5).astype(int)
    out = {"weighted_f1": f1_score(y, pred, average="weighted"), "macro_f1": f1_score(y, pred, average="macro"),
           "duyarlilik": recall_score(y, pred, pos_label=1, zero_division=0),
           "ozgulluk": recall_score(y, pred, pos_label=0, zero_division=0),
           "pr_auc": average_precision_score(y, prob), "brier": float(np.mean((prob - y) ** 2)),
           "kalibrasyon_farki": float(prob.mean() - y.mean())}
    p = np.clip(prob, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    try:
        out["kalibrasyon_egimi"] = float(LogisticRegression(C=1e6, max_iter=1000).fit(logit, y).coef_[0, 0])
    except ValueError:
        out["kalibrasyon_egimi"] = np.nan
    return out


def evaluate_target(sources, target, n_features, seed, family, name, reps):
    Xt, yt = target
    rows = []
    for rep in range(reps):
        s_seed = seed + rep
        inits, cpu = {}, {}
        for method in ("Reptile", "FOMAML", "MAML"):
            inits[method], cpu[method] = meta_train(sources, method, n_features, s_seed)
        inits[POOL] = pooled_pretrain(sources, n_features, s_seed)
        sub_rng = np.random.default_rng(s_seed + 77)
        for m_src in SOURCE_COUNTS[family]:
            if m_src < len(sources):
                pick = sub_rng.choice(len(sources), size=m_src, replace=False)
                name_m = f"FOMAML ({m_src} kaynak)"
                inits[name_m], cpu[name_m] = meta_train([sources[int(i)] for i in pick], "FOMAML", n_features, s_seed)
        for k in SHOTS:
            rng = np.random.default_rng(s_seed * 7 + k)
            s = stratified(yt, k, rng)
            test = np.setdiff1d(np.arange(len(yt)), s)
            sc = SupportScaler().fit(Xt[s])
            Xs, Xte, ys, yte = sc.transform(Xt[s]), sc.transform(Xt[test]), yt[s], yt[test]
            probs = {}
            for m, init in inits.items():
                w, _ = adapt(init, Xs, ys, HP["inner_lr"], HP["adapt_steps"], np.random.default_rng(s_seed), HP["batch"])
                probs[m] = forward(w, Xte)[1][:, 1]
            rand = init_params(n_features, HP["hidden"], 2, s_seed)
            for steps in (HP["adapt_steps"], 200):
                w, _ = adapt(rand, Xs, ys, HP["inner_lr"], steps, np.random.default_rng(s_seed), HP["batch"])
                probs[f"Rastgele başlangıç ({steps} adım)"] = forward(w, Xte)[1][:, 1]
            probs[LR] = LogisticRegression(max_iter=1000).fit(Xs, ys).predict_proba(Xte)[:, 1]
            probs["Rastgele orman (yalnız destek)"] = RandomForestClassifier(n_estimators=200, random_state=s_seed) \
                .fit(Xs, ys).predict_proba(Xte)[:, 1]
            for m in METHODS + [x for x in probs if x not in METHODS]:
                rows.append({"aile": family, "hedef": name, "K": k, "tekrar": rep, "yontem": m, "n_test": len(test),
                             "meta_cpu_s": cpu.get(m, np.nan), **clinical(yte, probs[m])})
    return rows


def run(args):
    locked, deviations = verify()
    for d in deviations:
        print("⚠️ ", d)
    spec = load_spec()
    dec_path = os.path.join(RESULTS, "uygun_merkezler.json")
    if not os.path.exists(dec_path):
        raise SystemExit("Önce 'check' çalıştırın.")
    decision = json.load(open(dec_path, encoding="utf-8"))
    out_dir = os.path.join(RESULTS, "kosu")
    os.makedirs(out_dir, exist_ok=True)
    src_frames = {n: pd.read_csv(i["file"]) for n, i in spec["kalp_kaynaklar"].items()}
    for idx, key in enumerate(decision["kalp"]):
        path = os.path.join(out_dir, f"kalp_{key}.csv")
        if os.path.exists(path):
            print(f"{key}: önceden tamamlanmış, atlandı"); continue
        info = spec["kalp_hedefler"][key]
        feats = info["features"]
        sources = [_xy(f, feats) for f in src_frames.values()]
        target = _xy(pd.read_csv(info["file"]), feats)
        t0 = time.time()
        pd.DataFrame(evaluate_target(sources, target, len(feats), 100000 * (idx + 1), "kalp", key, REPS_HEART)).to_csv(path, index=False)
        print(f"{key}: tamam ({time.time() - t0:.0f} s)", flush=True)
    if decision["wids_hedef"]:
        w = pd.read_csv(spec["wids"]["file"])
        feats = spec["wids"]["features"]
        sites = {int(h): _xy(g, feats) for h, g in w.groupby("hospital_id")}
        for idx, hid in enumerate(sorted(decision["wids_hedef"])):
            path = os.path.join(out_dir, f"wids_{hid}.csv")
            if os.path.exists(path):
                continue
            sources = [sites[h] for h in sorted(decision["wids_kaynak"]) if h != hid]
            t0 = time.time()
            pd.DataFrame(evaluate_target(sources, sites[hid], len(feats), 500000 + 1000 * idx, "wids", hid, REPS_WIDS)) \
                .to_csv(path, index=False)
            print(f"WiDS hastane {hid} ({idx + 1}/{len(decision['wids_hedef'])}): tamam ({time.time() - t0:.0f} s)", flush=True)
    print("Koşu tamamlandı. Sonraki adım: python -m benchmark.sinirsel_meta_onkayit analyze")


# ----------------------------------------------------------------------------- analiz
def lower_bound(d):
    rng = np.random.default_rng(BOOT_SEED)
    return float(np.percentile(d[rng.integers(0, len(d), (B_BOOT, len(d)))].mean(axis=1), 5))


def holm(pvals):
    order, out, run_max = np.argsort(pvals), np.empty(len(pvals)), 0.0
    for i, idx in enumerate(order):
        run_max = max(run_max, min(1.0, (len(pvals) - i) * pvals[idx])); out[idx] = run_max
    return out


def unit_diffs(frame, family, target, ref, k=5, metric="macro_f1", method=PRIMARY_METHOD):
    sub = frame[(frame["aile"] == family) & (frame["K"] == k)]
    if target is not None:
        sub = sub[sub["hedef"].astype(str) == str(target)]
    unit = ["hedef", "tekrar"] if family == "kalp" else ["hedef"]
    piv = sub.groupby(unit + ["yontem"])[metric].mean().unstack("yontem")
    if not len(piv) or method not in piv or ref not in piv:
        return np.array([])
    return (piv[method] - piv[ref]).dropna().to_numpy()


def analyze(args):
    locked, deviations = verify()
    files = [os.path.join(RESULTS, "kosu", f) for f in sorted(os.listdir(os.path.join(RESULTS, "kosu")))]
    frame = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    decision = json.load(open(os.path.join(RESULTS, "uygun_merkezler.json"), encoding="utf-8"))
    n_wids = frame.loc[frame["aile"] == "wids", "hedef"].nunique()
    diffs = {"H24": unit_diffs(frame, "kalp", "hindistan", LR), "H25": unit_diffs(frame, "wids", None, LR),
             "H26": unit_diffs(frame, "wids", None, POOL), "H27": unit_diffs(frame, "kalp", "hindistan", POOL),
             "H29": unit_diffs(frame, "kalp", "zalizadeh", LR)}
    d5, d20 = unit_diffs(frame, "wids", None, LR, 5), unit_diffs(frame, "wids", None, LR, 20)
    diffs["H28"] = d5 - d20 if len(d5) == len(d20) else np.array([])
    diffs["H30"] = unit_diffs(frame, "wids", None, "FOMAML (3 kaynak)")
    untestable = set()
    if n_wids < WIDS_MIN_TARGETS:
        untestable |= {"H25", "H26", "H28", "H30"}
    for h, key in (("H24", "hindistan"), ("H27", "hindistan"), ("H29", "zalizadeh")):
        if key not in decision["kalp"]:
            untestable.add(h)
    rows = []
    for fam, hs in FAMILIES.items():
        testable = [h for h in hs if h not in untestable and len(diffs[h]) >= 5]
        p = [float(stats.wilcoxon(diffs[h], alternative="greater", zero_method="zsplit").pvalue) for h in testable]
        adj = dict(zip(testable, holm(np.array(p)) if p else []))
        raw = dict(zip(testable, p))
        for h in hs:
            d = diffs[h]
            if h not in testable:
                rows.append({"hipotez": h, "aile": fam, "n_birim": len(d), "ort_fark": np.nan, "alt_sinir": np.nan,
                             "p": np.nan, "p_holm": np.nan, "karar": "Sınanamadı"}); continue
            lb = lower_bound(d)
            ok = adj[h] < ALPHA and lb > 0
            rows.append({"hipotez": h, "aile": fam, "n_birim": len(d), "ort_fark": d.mean(), "alt_sinir": lb, "p": raw[h],
                         "p_holm": adj[h], "karar": "Desteklendi" if ok else "Desteklenmedi"})
    res = pd.DataFrame(rows)
    os.makedirs(ANALYSIS, exist_ok=True)
    res.round(4).to_csv(os.path.join(ANALYSIS, "hipotezler.csv"), index=False)
    curve = []  # K eğrisi ve yarar sınırı K* (betimsel)
    for fam, tgt in (("kalp", "hindistan"), ("kalp", "zalizadeh"), ("wids", None)):
        for ref in (LR, POOL):
            kstar, cont = None, True
            for k in SHOTS:
                d = unit_diffs(frame, fam, tgt, ref, k)
                if len(d) < 5:
                    continue
                lb = lower_bound(d)
                curve.append({"aile": fam, "hedef": tgt or "tüm hastaneler", "referans": ref, "K": k, "n_birim": len(d),
                              "ort_fark": d.mean(), "alt_sinir": lb})
                if k < 5:
                    continue  # K* birincil K'dan (5) başlayarak tanımlanır, K = 2 ayrıca raporlanır
                if lb > 0 and cont:
                    kstar = k
                else:
                    cont = False
            curve.append({"aile": fam, "hedef": tgt or "tüm hastaneler", "referans": ref, "K": "K*", "n_birim": np.nan,
                          "ort_fark": np.nan, "alt_sinir": np.nan, "K_yildiz": kstar if kstar is not None else "yok"})
    pd.DataFrame(curve).round(4).to_csv(os.path.join(ANALYSIS, "k_egrisi.csv"), index=False)
    src = []  # kaynak merkez sayısı (betimsel)
    for fam in ("kalp", "wids"):
        sub = frame[(frame["aile"] == fam) & (frame["yontem"].str.startswith("FOMAML"))].copy()
        if sub.empty:
            continue
        sub["m"] = sub["yontem"].str.extract(r"\((\d+) kaynak\)")[0].astype(float)
        sub.loc[sub["yontem"] == "FOMAML", "m"] = 4 if fam == "kalp" else len(decision["wids_kaynak"]) - 1
        tab = sub.groupby(["K", "m"])["macro_f1"].mean().unstack("m")
        tab.round(4).to_csv(os.path.join(ANALYSIS, f"kaynak_sayisi_{fam}.csv"))
        per = sub.groupby(["hedef", "K", "m"])["macro_f1"].mean().reset_index()
        rho = per.groupby("K").apply(lambda g: stats.spearmanr(g["m"], g["macro_f1"])[0])
        src.append(f"{fam}: Spearman ρ (m, macro F1) K'ya göre " + ", ".join(f"K={k}: {v:+.3f}" for k, v in rho.items()))
    frame.to_csv(os.path.join(ANALYSIS, "sinirsel_kosu.csv"), index=False)
    metrics = ["macro_f1", "weighted_f1", "duyarlilik", "ozgulluk", "pr_auc", "brier", "kalibrasyon_egimi",
               "kalibrasyon_farki", "meta_cpu_s"]
    unit_mean = frame.groupby(["aile", "hedef", "K", "yontem"])[metrics].mean().reset_index()
    unit_mean.round(4).to_csv(os.path.join(ANALYSIS, "merkez_bazinda.csv"), index=False)
    summary = unit_mean.groupby(["aile", "K", "yontem"])[metrics].mean()
    summary.round(4).to_csv(os.path.join(ANALYSIS, "ozet.csv"))
    lines = ["# Sinirsel meta-öğrenme çok merkezli tekrar: sonuçlar", "",
             f"Kilit: {locked['created_utc']}. Kalp hedefleri: {', '.join(decision['kalp']) or 'yok'}. "
             f"WiDS hedef hastane sayısı: {n_wids}.", "", "## Önceden kayıtlı hipotezler", "",
             "| Hipotez | Aile | Birim | Ortalama fark (macro F1) | %95 alt sınır | p | Holm p | Karar |", "|---|---|---|---|---|---|---|---|"]
    for r in res.itertuples():
        lines.append(f"| {r.hipotez} | {r.aile} | {r.n_birim} | {r.ort_fark:+.4f} | {r.alt_sinir:+.4f} | {r.p:.4f} | "
                     f"{r.p_holm:.4f} | {r.karar} |")
    try:
        table = summary.round(3).to_markdown()
    except ImportError:
        table = "```\n" + summary.round(3).to_string() + "\n```"
    lines += ["", "## Betimsel özet (merkez ortalamalarının ortalaması)", "", table,
              "", "## Kaynak merkez sayısı (betimsel)", ""] + [f"- {x}" for x in src] + [
              "", "K eğrisi ve yarar sınırı K*: k_egrisi.csv. K × m tabloları: kaynak_sayisi_*.csv.",
              "", "## Sapmalar"] + ([f"- {d}" for d in deviations] or ["- Yok."])
    with open(os.path.join(ANALYSIS, "sinirsel_rapor.md"), "w", encoding="utf-8") as s:
        s.write("\n".join(lines) + "\n")
    print("\n".join(lines[:12 + len(res)]))
    print(f"\nÇıktılar: {ANALYSIS}/")


def main():
    ap = argparse.ArgumentParser(description="Sinirsel meta-öğrenme ön kayıtlı çok merkezli tekrar")
    ap.add_argument("command", choices=["lock", "check", "run", "analyze"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"lock": lock, "check": check, "run": run, "analyze": analyze}[a.command](a)


if __name__ == "__main__":
    main()
