# -*- coding: utf-8 -*-
"""Hafiflik ön kaydı (H36–H42): eAutoMLLite'ın hafifliğinin model seçim aşamasının ötesinde sınanması.

Her sistem kendi Docker imajında, 1 çekirdek ve 1 iş parçacığıyla çalışır. Ölçülenler:
  A. Sabit bütçe     10, 30, 60, 180 s bütçede dış test weighted ve macro F1, CPU, duvar süresi, bellek tepesi,
                     hasta başına tahmin süresi ve model boyutu (bellek sınırı 4 GB).
  B. Bellek sınırı   512 MB, 1 GB, 2 GB sınırında (60 s bütçe, tohum 0) tamamlanma, bellek aşımı ve hata.
  C. Soğuk başlangıç Yeni bir kapsayıcıda paketin içe aktarılması, modelin yüklenmesi, ilk tahmin ve test kümesinin
                     tahmini; süreler ve bellek tepesi (60 s bütçeyle eğitilen model, tohum 0).
  D. Kurulum         Her sistemin yalnızca kendi paketleriyle kurulu imajının boyutu (temel imaj hariç) ve paket sayısı.

Adımlar:
  python -m benchmark.hafiflik lock          # hipotezler, plan, kod ve Dockerfile parmak izleri (veri koşusundan önce)
  python -m benchmark.hafiflik build         # imajları kurar, kurulum ayak izini ölçer
  python -m benchmark.hafiflik check         # Docker, imajlar, veri, TabPFN ağırlıkları, bölme özdeşliği, deneme koşusu
  python -m benchmark.hafiflik butce         # A
  python -m benchmark.hafiflik bellek        # B
  python -m benchmark.hafiflik soguk         # C
  python -m benchmark.hafiflik analyze       # kilidi doğrular, kayıtlı testleri hesaplar
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import uuid
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PREREG_DIR = "preregistration_hafiflik"
OUT_DIR = "hafiflik_sonuclar"
DATA_DIR = "benchmark_data_validation"
DOCKER_DIR = os.path.join("docker", "hafiflik")
SYSTEMS = ["eautomllite", "flaml", "autogluon", "h2o", "tpot", "tabpfn"]
OTHERS = [s for s in SYSTEMS if s != "eautomllite"]
BUDGETLESS = {"eautomllite", "tabpfn"}
BUDGETS = [10, 30, 60, 180]
MAIN_BUDGET, ACC_BUDGET = 60, 180
MEMORY_CAPS = ["512m", "1g", "2g"]
MAIN_MEMORY = "4g"
SEEDS = [0, 1, 2]
DELTA, ALPHA, B_BOOT, BOOT_SEED = 0.01, 0.05, 10000, 2026
LATENCY_CALLS, LATENCY_WARMUP = 50, 3
BUDGETLESS_TIMEOUT = 1800
BASE_IMAGE = "python:3.11-slim-bookworm"
VERSIONS = {"eautomllite": "eautomllite paketi + numpy 2.4.4, pandas 3.0.2, scikit-learn 1.8.0, scipy 1.17.1, joblib 1.5.3, "
                           "psutil 7.2.2 (arayüz ve isteğe bağlı xgboost/lightgbm hariç; önerilen akış bunları kullanmaz)",
            "flaml": "flaml[automl] 2.8.0", "autogluon": "autogluon.tabular[all] 1.6.3 (CPU torch)",
            "h2o": "h2o 3.46.0.12 + OpenJDK 17 JRE", "tpot": "tpot 1.1.0", "tabpfn": "tabpfn 10.2.0 (CPU torch, varsayılan ağırlıklar)"}
LABELS = {"eautomllite": "eAutoMLLite (önerilen)", "flaml": "FLAML", "autogluon": "AutoGluon", "h2o": "H2O", "tpot": "TPOT",
          "tabpfn": "TabPFN"}
EXTRA_CODE = ["benchmark/hafiflik.py"] + [os.path.join(DOCKER_DIR, f"{s}.Dockerfile").replace(os.sep, "/") for s in SYSTEMS]

HYPOTHESES = {
    "H36": ("birincil", "512 MB bellek ve 1 çekirdekle (60 s bütçe) eAutoMLLite'ın tamamlandığı veri kümesi sayısı, her sistemin "
                        "tamamlandığı sayıdan yüksektir (eşleştirilmiş tam McNemar testi, tek yönlü)."),
    "H37": ("birincil", "Hasta başına tahmin süresi eAutoMLLite'ta her sistemden kısadır (60 s bütçeyle eğitilen model; log oran, "
                        "tek yönlü Wilcoxon)."),
    "H38": ("birincil", "Yeni bir süreçte modeli yükleyip test kümesini tahmin ederken bellek tepesi eAutoMLLite'ta her sistemden "
                        "düşüktür (log oran, tek yönlü Wilcoxon)."),
    "H39": ("birincil", f"eAutoMLLite'ın önerilen akışla (bütçe sınırı olmadan) elde ettiği dış test weighted F1, her sistemin "
                        f"{ACC_BUDGET} s bütçedeki weighted F1'inden δ = {DELTA} sınırında aşağı kalmaz (tek yönlü %95 bootstrap "
                        "üst sınırı ≤ δ ve tek yönlü Wilcoxon, fark − δ < 0)."),
    "H40": ("ikincil", "Kaydedilen modelin boyutu eAutoMLLite'ta her sistemden küçüktür (60 s bütçe; log oran, tek yönlü Wilcoxon)."),
    "H41": ("ikincil", "Soğuk başlangıç süresi (içe aktarma, model yükleme ve ilk tahmin) eAutoMLLite'ta her sistemden kısadır "
                       "(log oran, tek yönlü Wilcoxon)."),
    "H42": ("ikincil", f"H39 macro F1 ile: eAutoMLLite'ın macro F1'i her sistemin {ACC_BUDGET} s bütçedeki macro F1'inden δ = {DELTA} "
                       "sınırında aşağı kalmaz."),
}
FAMILIES = {"birincil": ["H36", "H37", "H38", "H39"], "ikincil": ["H40", "H41", "H42"]}
PLAN = {
    "soru": "eAutoMLLite, model seçim aşamasının ötesinde (kurulum, çalıştırma belleği, tahmin, model boyutu, soğuk başlangıç) "
            "yerleşik AutoML sistemlerinden ve önceden eğitilmiş tablo modeli TabPFN'den daha hafif midir ve bu hafiflik "
            "doğruluktan ödün vermeden sağlanır mı?",
    "veri kümeleri": "Bağımsız doğrulamanın 15 UCI klinik veri kümesi (Bölüm 4.14, benchmark_data_validation). Diğer AutoML "
                     "sistemleri ve TabPFN bu verilerde hiç çalıştırılmamıştır. Kopya çıkarma ve hazırlık değişmez.",
    "bölmeler": "Ana deneyle aynı %80/%20 tabakalı (gerekirse gruplu) dış bölmeler, tohum 0, 1, 2 (benchmark.run, BASE_SEED + tohum). "
                "Her imajda test indekslerinin özetleri karşılaştırılır.",
    "sistemler": "eAutoMLLite önerilen akışı (LR, RF, ET, GB; %25 alt örneklemde 5 × 5 tabakalı CV; varsayılan hiperparametreler; "
                 "seçilen modelin tüm eğitim verisinde eğitimi). FLAML, AutoGluon (medium_quality), H2O AutoML ve TPOT kutudan "
                 "çıktığı ayarlarla (tüm modeller ve kendi topluluk yöntemleri), yalnızca zaman bütçesi verilerek. TabPFN CPU'da "
                 "varsayılan ayarlarla, eAutoMLLite'ın önişlemesinden sonra. eAutoMLLite ve TabPFN bütçe almaz.",
    "ortam": f"Her sistem kendi Docker imajında ({BASE_IMAGE} tabanı, sürümler sabit): --cpus 1, OMP/MKL/OpenBLAS iş parçacığı 1, "
             "takas kapalı (--memory-swap = --memory). A ve C'de bellek sınırı 4 GB. Aynı bilgisayarda sırayla, eşzamanlı koşu yok.",
    "bütçe": f"A: {BUDGETS} s. Bir koşu 3 × bütçe (en az bütçe + 120 s) sonra durdurulur. eAutoMLLite ve TabPFN için sınır "
             f"{BUDGETLESS_TIMEOUT} s.",
    "ölçümler": "Kapsayıcı içinde iş süreci ve alt süreçleri 0.2 s aralıkla izlenir (CPU, duvar süresi, toplam RSS tepesi). Tahmin "
                f"süresi: test kümesinden tek satırlık {LATENCY_CALLS} çağrının medyanı ({LATENCY_WARMUP} ısınma çağrısı hariç), giriş "
                "pandas tablosudur ve dönüşümler dahildir. Model boyutu: tahmin için gereken kayıtlı dosyaların toplamı (TabPFN'de "
                "kontrol noktası ağırlıkları ve eğitim verisi, çünkü TabPFN tahminde eğitim verisini bağlam olarak kullanır). "
                "Soğuk başlangıç: yeni kapsayıcıda iş sürecinin başlangıcından (Python yorumlayıcısı ve içe aktarmalar dahil) model "
                "yüklenip ilk tek satırlık tahminin üretilmesine kadar geçen süre, ardından tüm test kümesinin tahmini ve sürecin bellek tepesi.",
    "durumlar": "tamam, bellek aşımı (kapsayıcı OOM ya da çocuk süreç SIGKILL), zaman aşımı, hata. Başarısız koşuda doğruluk "
                "analizlerinde (H39, H42) çoğunluk sınıfı tahmininin skoru kullanılır. Süre, bellek ve boyut analizlerinde "
                "(H37, H38, H40, H41) başarısız koşu eşleştirilmiş analizden çıkarılır ve sayısı raporlanır. Altıdan az eşleşen veri "
                "kümesi kalırsa karşılaştırma sınanamadı sayılır.",
    "istatistik": f"Birim veri kümesidir (tohumlar önce ortalanır). δ = {DELTA}. Bootstrap {B_BOOT} tekrar (tohum {BOOT_SEED}). "
                  "Her hipotez beş karşılaştırma içerir (FLAML, AutoGluon, H2O, TPOT, TabPFN). Holm düzeltmesi aile içindeki tüm "
                  "hipotez × sistem karşılaştırmalarına uygulanır (birincil 20, ikincil 15). Karar: beş karşılaştırmanın tümü "
                  "anlamlıysa Desteklendi, 1–4'ü anlamlıysa Kısmen, hiçbiri değilse Desteklenmedi. H36: tek yönlü tam binom testi "
                  "(uyumsuz çiftlerde eAutoMLLite'ın lehine olanların oranı > 0.5).",
    "betimsel": "Kurulum ayak izi (imaj boyutu temel imaj hariç, paket sayısı, TabPFN ağırlıkları); bütçeye göre F1 eğrileri; bütçe "
                "uyumu (duvar süresi > 1.1 × bütçe olan koşuların oranı); her sistemin tüm veri kümelerinde tamamlandığı en düşük "
                "bellek; CPU ve duvar süresi; toplu tahminde satır başına süre; eAutoMLLite'ın F1'ine (− δ) ulaşılan en küçük bütçe.",
    "kapsam dışı": "Enerji tüketimi Windows/WSL2 ortamında doğrudan ölçülemediği için ölçülmez. GPU kullanılmaz.",
    "raporlama": "Sonuçlar desteklensin ya da desteklenmesin bu plana göre raporlanır. Her sapma gerekçesiyle belirtilir.",
}


# ============================================================================ yardımcılar
def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes():
    from .confirm import LOCKED_CODE
    root = project_root()
    files = list(LOCKED_CODE) + EXTRA_CODE + ["benchmark/compare_automl.py"]
    return {p: sha256_file(os.path.join(root, p)) for p in files if os.path.exists(os.path.join(root, p))}


def data_hashes(data_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(data_dir, "*.csv")) + [os.path.join(data_dir, "registry.json")]):
        if os.path.exists(p):
            out[os.path.basename(p)] = sha256_file(p)
    return out


def datasets_of(data_dir):
    with open(os.path.join(data_dir, "registry.json"), encoding="utf-8") as stream:
        reg = json.load(stream)
    return list(reg.get("analysis_set", reg["datasets"]))


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[idx]))
        out[idx] = running
    return out


def monitored(cmd, timeout, env=None):
    """Komutu çalıştırır; süreç ağacının CPU süresini ve toplam RSS tepesini izler."""
    import psutil
    started = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    root, peak, cpu = psutil.Process(proc.pid), 0, {}
    status = None
    while proc.poll() is None:
        try:
            rss = 0
            for p in [root] + root.children(recursive=True):
                try:
                    rss += p.memory_info().rss
                    t = p.cpu_times()
                    cpu[p.pid] = t.user + t.system
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            peak = max(peak, rss)
        except psutil.NoSuchProcess:
            break
        if time.perf_counter() - started > timeout:
            for p in [root] + root.children(recursive=True):
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            status = "zaman aşımı"
            break
        time.sleep(0.2)
    proc.wait()
    log = proc.stdout.read().decode(errors="ignore")
    rc = proc.returncode
    if status is None:
        status = "tamam" if rc == 0 else ("bellek aşımı" if rc in (-9, 137) else "hata")
    return {"status": status, "returncode": rc, "wall_s": time.perf_counter() - started, "cpu_s": sum(cpu.values()),
            "peak_mb": peak / 2**20, "processes": len(cpu)}, log[-3000:]


def dir_size(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def _threads(n):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = str(n)


# ============================================================================ uyarlayıcılar (kapsayıcı içinde)
class Fitted:
    """Eğitilmiş model: tahmin işlevi, kaydetme ve yükleme."""

    def __init__(self, predict, save, selected="", extra=None):
        self.predict, self.save, self.selected, self.extra = predict, save, selected, extra or {}


def _pickle_save(obj):
    def save(folder):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "model.pkl"), "wb") as stream:
            pickle.dump(obj, stream)
        return dir_size(folder)
    return save


def fit_eautomllite(Xtr, ytr, budget, seed, threads, work):
    from eautomllite import config
    from eautomllite.evaluation import evaluate_models_cv, select_shortlist
    from eautomllite.models import build_pipeline
    from .compare_automl import _as_object
    from .run import make_splits, subsample
    config.MODEL_THREADS = threads
    Xtr = _as_object(Xtr)
    models = ["LogisticRegression", "RandomForest", "ExtraTrees", "GradientBoosting"]
    n = int(min(max(2, round(len(ytr) / 0.8 * 0.25)), len(ytr)))
    pos = subsample(np.arange(len(ytr)), ytr, None, n, seed + 25)
    splits = make_splits(ytr[pos], None, config.CV_SPLITS, config.CV_REPEATS, seed)
    table, _ = evaluate_models_cv(Xtr.iloc[pos], ytr[pos], models, splits=splits, seed=seed)
    best = select_shortlist(table, 2)[0]
    pipe = build_pipeline(best, None, None, False, seed).fit(Xtr, ytr)
    return Fitted(lambda X: pipe.predict(_as_object(X)), _pickle_save(pipe), best)


def fit_flaml(Xtr, ytr, budget, seed, threads, work):
    from flaml import AutoML
    automl = AutoML()
    automl.fit(Xtr, ytr, task="classification", metric="f1" if len(np.unique(ytr)) == 2 else "micro_f1",
               time_budget=budget, n_jobs=threads, seed=seed, verbose=0, eval_method="cv", n_splits=5)
    return Fitted(automl.predict, _pickle_save(automl), str(automl.best_estimator))


def fit_autogluon(Xtr, ytr, budget, seed, threads, work):
    from autogluon.tabular import TabularPredictor
    data = Xtr.copy()
    data["__label__"] = ytr
    path = os.path.join(work, "ag")
    predictor = TabularPredictor(label="__label__", eval_metric="f1_weighted", path=path, verbosity=0)
    predictor.fit(data, time_limit=budget, presets="medium_quality", ag_args_fit={"num_cpus": threads, "num_gpus": 0})

    def save(folder):
        import shutil
        if os.path.exists(folder):
            shutil.rmtree(folder)
        shutil.copytree(path, folder)
        return dir_size(folder)
    return Fitted(lambda X: predictor.predict(X).to_numpy(), save, str(predictor.model_best),
                  {"n_models": len(predictor.model_names())})


def _h2o_init(threads):
    import random
    import h2o
    h2o.init(nthreads=threads, port=random.randint(40000, 60000), strict_version_check=False, verbose=False)
    h2o.no_progress()
    return h2o


def _h2o_predict(h2o, model, types):
    def predict(X):
        frame = h2o.H2OFrame(X, column_types=types, header=1)
        return model.predict(frame)["predict"].as_data_frame()["predict"].astype(int).to_numpy()
    return predict


def fit_h2o(Xtr, ytr, budget, seed, threads, work):
    from h2o.automl import H2OAutoML
    h2o = _h2o_init(threads)
    train = Xtr.copy()
    train["__label__"] = ytr.astype(str)
    htrain = h2o.H2OFrame(train, header=1)
    htrain["__label__"] = htrain["__label__"].asfactor()
    types = {k: v for k, v in htrain.types.items() if k != "__label__"}
    aml = H2OAutoML(max_runtime_secs=budget, seed=seed, nfolds=5, verbosity=None)
    aml.train(y="__label__", training_frame=htrain)

    def save(folder):
        os.makedirs(folder, exist_ok=True)
        h2o.save_model(aml.leader, path=folder, force=True, filename="model")
        with open(os.path.join(folder, "types.json"), "w", encoding="utf-8") as stream:
            json.dump(types, stream)
        return dir_size(folder)
    return Fitted(_h2o_predict(h2o, aml.leader, types), save, aml.leader.model_id,
                  {"n_models": int(aml.leaderboard.nrows), "_cleanup": lambda: h2o.cluster().shutdown()})


def fit_tpot(Xtr, ytr, budget, seed, threads, work):
    from sklearn.pipeline import Pipeline
    from tpot import TPOTClassifier
    from eautomllite.preprocessing import TabularPreprocessor
    from .compare_automl import _as_object, _tpot_final
    prep = TabularPreprocessor()
    A = prep.fit_transform(_as_object(Xtr))
    est = TPOTClassifier(max_time_mins=budget / 60, n_jobs=threads, cv=5, random_state=seed, verbose=0,
                         scorers=["f1_weighted"], scorers_weights=[1])
    est.fit(A, ytr)
    pipe = Pipeline([("prep", prep), ("tpot", est.fitted_pipeline_)])
    return Fitted(lambda X: pipe.predict(_as_object(X)), _pickle_save(pipe), _tpot_final(est.fitted_pipeline_))


def _tabpfn_model(seed, threads):
    import torch
    from tabpfn import TabPFNClassifier
    torch.set_num_threads(threads)
    return TabPFNClassifier(device="cpu", random_state=seed)


def tabpfn_weights_bytes():
    folder = os.environ.get("TABPFN_MODEL_CACHE_DIR", "")
    return dir_size(folder) if folder and os.path.isdir(folder) else 0


def fit_tabpfn(Xtr, ytr, budget, seed, threads, work):
    from eautomllite.preprocessing import TabularPreprocessor
    from .compare_automl import _as_object
    prep = TabularPreprocessor()
    A = prep.fit_transform(_as_object(Xtr))
    clf = _tabpfn_model(seed, threads).fit(A, ytr)

    def save(folder):  # TabPFN tahminde eğitim verisini bağlam olarak kullanır: model = ağırlıklar + önişleyici + eğitim verisi
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "baglam.pkl"), "wb") as stream:
            pickle.dump({"prep": prep, "A": A, "y": ytr, "seed": seed}, stream)
        return dir_size(folder) + tabpfn_weights_bytes()
    return Fitted(lambda X: clf.predict(prep.transform(_as_object(X))), save, "TabPFNClassifier",
                  {"weights_bytes": tabpfn_weights_bytes()})


FITTERS = {s: globals()[f"fit_{s}"] for s in SYSTEMS}
IMPORTS = {"eautomllite": "eautomllite.evaluation", "flaml": "flaml", "autogluon": "autogluon.tabular", "h2o": "h2o",
           "tpot": "tpot", "tabpfn": "tabpfn"}


def load_saved(fw, folder, threads):
    """Soğuk başlangıç: kaydedilmiş modeli yükler ve tahmin işlevini döndürür."""
    if fw in ("eautomllite", "flaml", "tpot"):
        with open(os.path.join(folder, "model.pkl"), "rb") as stream:
            obj = pickle.load(stream)
        if fw == "flaml":
            return obj.predict
        from .compare_automl import _as_object
        return lambda X: obj.predict(_as_object(X))
    if fw == "autogluon":
        from autogluon.tabular import TabularPredictor
        predictor = TabularPredictor.load(folder, verbosity=0)
        return lambda X: predictor.predict(X).to_numpy()
    if fw == "h2o":
        h2o = _h2o_init(threads)
        model = h2o.load_model(os.path.join(folder, "model"))
        types = json.load(open(os.path.join(folder, "types.json"), encoding="utf-8"))
        return _h2o_predict(h2o, model, types)
    if fw == "tabpfn":
        from .compare_automl import _as_object
        ctx = pickle.load(open(os.path.join(folder, "baglam.pkl"), "rb"))
        clf = _tabpfn_model(ctx["seed"], threads).fit(ctx["A"], ctx["y"])
        return lambda X: clf.predict(ctx["prep"].transform(_as_object(X)))
    raise ValueError(fw)


def _version(fw):
    from importlib import metadata
    name = {"eautomllite": "scikit-learn", "autogluon": "autogluon.tabular"}.get(fw, fw)
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "?"


def _latency(predict, Xte):
    n = len(Xte)
    for i in range(LATENCY_WARMUP):
        predict(Xte.iloc[[i % n]])
    times = []
    for i in range(LATENCY_CALLS):
        started = time.perf_counter()
        predict(Xte.iloc[[i % n]])
        times.append(time.perf_counter() - started)
    batch = []
    for _ in range(3):
        started = time.perf_counter()
        predict(Xte)
        batch.append(time.perf_counter() - started)
    return float(np.median(times) * 1000), float(np.median(batch) * 1000 / n)


def test_hash(yte, Xte):
    return hashlib.sha256(np.asarray(yte).tobytes() + str(Xte.shape).encode()).hexdigest()[:16]


def job(args):
    """Kapsayıcı içindeki iş süreci (monitored altında çalışır)."""
    from sklearn.metrics import f1_score
    from .compare_automl import load_split
    _threads(args.threads)
    t0 = time.perf_counter()
    __import__(IMPORTS[args.framework])
    import_s = time.perf_counter() - t0
    Xtr, ytr, Xte, yte, rs = load_split(args.data_dir, args.dataset, args.seed)
    result = {"version": _version(args.framework), "python": sys.version.split()[0], "import_s": import_s,
              "n_train": int(len(ytr)), "n_test": int(len(yte)), "test_hash": test_hash(yte, Xte)}
    if args.mode == "fit":
        with tempfile.TemporaryDirectory() as work:
            t1 = time.perf_counter()
            fitted = FITTERS[args.framework](Xtr, ytr, args.budget, rs, args.threads, work)
            pred = np.asarray(fitted.predict(Xte)).astype(int)
            result["fit_predict_s"] = time.perf_counter() - t1
            result["f1_weighted"] = float(f1_score(yte, pred, average="weighted"))
            result["f1_macro"] = float(f1_score(yte, pred, average="macro"))
            result["selected"] = fitted.selected
            result.update({k: v for k, v in fitted.extra.items() if not k.startswith("_")})
            if args.latency:
                result["latency_ms"], result["batch_ms_per_row"] = _latency(fitted.predict, Xte)
            folder = args.save_model or os.path.join(work, "kayit")
            result["model_bytes"] = int(fitted.save(folder))
            if "_cleanup" in fitted.extra:
                try:
                    fitted.extra["_cleanup"]()
                except Exception:  # noqa: BLE001
                    pass
    else:  # soğuk başlangıç
        t1 = time.perf_counter()
        predict = load_saved(args.framework, args.save_model, args.threads)
        result["load_s"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        predict(Xte.iloc[[0]])
        result["first_pred_s"] = time.perf_counter() - t2
        import psutil
        result["cold_start_s"] = time.time() - psutil.Process().create_time()  # süreç başlangıcından ilk tahmine
        t3 = time.perf_counter()
        pred = np.asarray(predict(Xte)).astype(int)
        result["batch_s"] = time.perf_counter() - t3
        result["f1_weighted"] = float(f1_score(yte, pred, average="weighted"))
        if args.framework == "h2o":
            import h2o
            h2o.cluster().shutdown()
    with open(args.result, "w", encoding="utf-8") as stream:
        json.dump(result, stream, default=str)


def inner(args):
    """Kapsayıcının ana süreci: iş sürecini izler ve sonucu yazar."""
    part = args.result + ".job"
    cmd = [sys.executable, "-m", "benchmark.hafiflik", "job", "--mode", args.mode, "--framework", args.framework,
           "--dataset", args.dataset, "--seed", str(args.seed), "--budget", str(args.budget), "--threads", str(args.threads),
           "--data-dir", args.data_dir, "--result", part]
    if args.save_model:
        cmd += ["--save-model", args.save_model]
    if args.latency:
        cmd += ["--latency"]
    usage, log = monitored(cmd, args.timeout)
    record = dict(usage)
    if usage["status"] == "tamam" and os.path.exists(part):
        record.update(json.load(open(part, encoding="utf-8")))
        os.remove(part)
    else:
        record["log"] = log
    with open(args.result, "w", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, default=str)


# ============================================================================ ana bilgisayar: Docker ile koşu
def image(fw, kind="run"):
    return f"hafiflik-{kind}-{fw}"


def docker(*a, capture=True, check=False):
    return subprocess.run(["docker", *a], capture_output=capture, text=True, check=check)


def timeout_for(fw, budget):
    return BUDGETLESS_TIMEOUT if fw in BUDGETLESS else max(3 * budget, budget + 120)


def launch(args, fw, dataset, seed, budget, memory, result_name, mode="fit", save_model=None, latency=False):
    """Bir koşuyu kapsayıcıda (ya da --engine local ile bu bilgisayarda) çalıştırır ve kaydı döndürür."""
    out_dir = os.path.abspath(args.out_dir)
    raw_host = os.path.join(out_dir, "raw", result_name)
    os.makedirs(os.path.dirname(raw_host), exist_ok=True)
    timeout = timeout_for(fw, budget)
    if args.engine == "local":
        model_dir = os.path.join(out_dir, save_model) if save_model else None
        ns = argparse.Namespace(mode=mode, framework=fw, dataset=dataset, seed=seed, budget=budget, threads=1,
                                data_dir=args.data_dir, result=raw_host, save_model=model_dir, latency=latency, timeout=timeout)
        inner(ns)
        record = json.load(open(raw_host, encoding="utf-8"))
        record["oom_killed"] = False
    else:
        name = f"hafif_{uuid.uuid4().hex[:10]}"
        cmd = ["run", "--name", name, "--cpus", "1", "--memory", memory, "--memory-swap", memory,
               "--mount", f"type=bind,source={os.path.abspath(args.data_dir)},target=/data,readonly",
               "--mount", f"type=bind,source={out_dir},target=/out"]
        if fw == "tabpfn":
            cmd += ["--mount", f"type=bind,source={os.path.abspath(args.tabpfn_cache)},target=/models",
                    "-e", "TABPFN_MODEL_CACHE_DIR=/models", "-e", "TABPFN_NO_BROWSER=1",
                    "-e", "TABPFN_ALLOW_CPU_LARGE_DATASET=true"]
            if os.environ.get("TABPFN_TOKEN"):
                cmd += ["-e", "TABPFN_TOKEN"]
        cmd += [image(fw), "python", "-m", "benchmark.hafiflik", "inner", "--mode", mode, "--framework", fw,
                "--dataset", dataset, "--seed", str(seed), "--budget", str(budget), "--threads", "1", "--data-dir", "/data",
                "--result", f"/out/raw/{result_name}", "--timeout", str(timeout)]
        if save_model:
            cmd += ["--save-model", f"/out/{save_model}"]
        if latency:
            cmd += ["--latency"]
        started = time.perf_counter()
        try:
            subprocess.run(["docker", *cmd], capture_output=True, text=True, timeout=timeout + 300)
        except subprocess.TimeoutExpired:
            docker("kill", name)
        container_wall = time.perf_counter() - started
        state = docker("inspect", "--format", "{{.State.OOMKilled}} {{.State.ExitCode}}", name).stdout.split()
        logs = docker("logs", "--tail", "40", name).stdout
        docker("rm", "-f", name)
        oom = bool(state) and state[0] == "true"
        exit_code = int(state[1]) if len(state) > 1 else None
        if os.path.exists(raw_host):
            record = json.load(open(raw_host, encoding="utf-8"))
        else:
            record = {"status": "bellek aşımı" if (oom or exit_code == 137) else "hata", "log": logs[-3000:]}
        if oom and record.get("status") != "tamam":
            record["status"] = "bellek aşımı"
        record.update({"oom_killed": oom, "exit_code": exit_code, "container_wall_s": container_wall})
    record.update({"framework": fw, "dataset": dataset, "seed": seed, "budget": budget, "memory": memory, "mode": mode})
    with open(raw_host, "w", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, default=str)
    return record


def _done(path, retry):
    if not os.path.exists(path):
        return False
    if not retry:
        return True
    return json.load(open(path, encoding="utf-8")).get("status") == "tamam"


def _say(i, n, rec):
    msg = rec.get("status")
    if "f1_weighted" in rec:
        msg = f"F1 {rec['f1_weighted']:.3f}, duvar {rec.get('wall_s', 0):.0f} s, bellek {rec.get('peak_mb', 0):.0f} MB"
    print(f"[{i}/{n}] {rec['framework']} {rec['dataset']} tohum {rec['seed']} bütçe {rec['budget']} bellek {rec['memory']}: {msg}",
          flush=True)


def _jobs_filter(args, items):
    if args.frameworks:
        items = [j for j in items if j[0] in args.frameworks]
    if args.datasets:
        items = [j for j in items if j[1] in args.datasets]
    return items


def butce(args):
    verify(args, strict=False)
    names = datasets_of(args.data_dir)
    jobs = []
    for seed in SEEDS:
        for ds in names:
            for fw in SYSTEMS:
                for b in ([MAIN_BUDGET] if fw in BUDGETLESS else BUDGETS):
                    jobs.append((fw, ds, seed, b))
    jobs = _jobs_filter(args, jobs)
    os.makedirs(os.path.join(args.out_dir, "raw"), exist_ok=True)
    print(f"A. Sabit bütçe: {len(jobs)} koşu")
    for i, (fw, ds, seed, b) in enumerate(jobs, 1):
        nm = f"butce__{fw}__{ds}__s{seed}__b{b}.json"
        if _done(os.path.join(args.out_dir, "raw", nm), args.retry_failed):
            continue
        save = f"modeller/{fw}__{ds}__s{seed}" if b == MAIN_BUDGET else None
        _say(i, len(jobs), launch(args, fw, ds, seed, b, MAIN_MEMORY, nm, save_model=save, latency=(b == MAIN_BUDGET)))


def bellek(args):
    verify(args, strict=False)
    names = datasets_of(args.data_dir)
    jobs = _jobs_filter(args, [(fw, ds, cap) for cap in MEMORY_CAPS for ds in names for fw in SYSTEMS])
    os.makedirs(os.path.join(args.out_dir, "raw"), exist_ok=True)
    print(f"B. Bellek sınırı: {len(jobs)} koşu")
    for i, (fw, ds, cap) in enumerate(jobs, 1):
        nm = f"bellek__{fw}__{ds}__s0__{cap}.json"
        if _done(os.path.join(args.out_dir, "raw", nm), args.retry_failed):
            continue
        _say(i, len(jobs), launch(args, fw, ds, 0, MAIN_BUDGET, cap, nm))


def soguk(args):
    verify(args, strict=False)
    names = datasets_of(args.data_dir)
    jobs = _jobs_filter(args, [(fw, ds) for ds in names for fw in SYSTEMS])
    print(f"C. Soğuk başlangıç: {len(jobs)} koşu")
    for i, (fw, ds) in enumerate(jobs, 1):
        nm = f"soguk__{fw}__{ds}__s0.json"
        folder = f"modeller/{fw}__{ds}__s0"
        if not os.path.isdir(os.path.join(args.out_dir, folder)):
            print(f"{fw} {ds}: kayıtlı model yok (A koşusu başarısız ya da yapılmadı), atlandı")
            continue
        if _done(os.path.join(args.out_dir, "raw", nm), args.retry_failed):
            continue
        _say(i, len(jobs), launch(args, fw, ds, 0, MAIN_BUDGET, MAIN_MEMORY, nm, mode="cold", save_model=folder))


# ============================================================================ kurulum ve denetim
def build(args):
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    docker("pull", BASE_IMAGE, capture=False)
    base = docker("image", "inspect", "--format", "{{.Size}} {{.Id}}", BASE_IMAGE).stdout.split()
    base_pkgs = json.loads(docker("run", "--rm", BASE_IMAGE, "pip", "list", "--format=json").stdout or "[]")
    for fw in (args.frameworks or SYSTEMS):
        dockerfile = os.path.join(DOCKER_DIR, f"{fw}.Dockerfile")
        for kind in ("fp", "run"):
            print(f"İmaj kuruluyor: {image(fw, kind)}", flush=True)
            r = subprocess.run(["docker", "build", "-f", dockerfile, "--target", kind, "-t", image(fw, kind), "."])
            if r.returncode:
                raise SystemExit(f"{image(fw, kind)} kurulamadı.")
        size, img_id = docker("image", "inspect", "--format", "{{.Size}} {{.Id}}", image(fw, "fp")).stdout.split()
        pkgs = json.loads(docker("run", "--rm", image(fw, "fp"), "pip", "list", "--format=json").stdout or "[]")
        freeze = docker("run", "--rm", image(fw, "run"), "pip", "freeze").stdout
        with open(os.path.join(args.out_dir, f"pip_freeze_{fw}.txt"), "w", encoding="utf-8") as stream:
            stream.write(freeze)
        rows.append({"framework": fw, "image_mb": (int(size) - int(base[0])) / 2**20,
                     "packages": len(pkgs) - len(base_pkgs), "image_id": img_id, "base_id": base[1]})
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    path = os.path.join(args.out_dir, "kurulum_ayak_izi.csv")
    if os.path.exists(path) and args.frameworks:
        old = pd.read_csv(path)
        out = pd.concat([old[~old.framework.isin(out.framework)], out])
    out.to_csv(path, index=False)
    print(out.to_string(index=False))


def check(args):
    verify(args, strict=False)
    problems = []
    names = datasets_of(args.data_dir)
    print(f"Veri: {args.data_dir}, {len(names)} veri kümesi")
    if args.engine == "docker":
        if docker("info").returncode:
            raise SystemExit("Docker çalışmıyor. Docker Desktop'ı başlatın.")
        mem = docker("info", "--format", "{{.MemTotal}}").stdout.strip()
        if mem.isdigit() and int(mem) < 6 * 2**30:
            problems.append(f"Docker'ın kullanabildiği bellek {int(mem) / 2**30:.1f} GB; en az 6 GB önerilir (.wslconfig).")
        for fw in SYSTEMS:
            if docker("image", "inspect", image(fw)).returncode:
                problems.append(f"{image(fw)} yok: önce 'build' çalıştırın.")
        if not os.path.isdir(args.tabpfn_cache):
            os.makedirs(args.tabpfn_cache, exist_ok=True)
        if not os.environ.get("TABPFN_TOKEN") and not os.listdir(args.tabpfn_cache):
            problems.append("TABPFN_TOKEN tanımlı değil ve TabPFN ağırlıkları indirilmemiş (bkz. HAFIFLIK_ADIMLAR.md).")
    if problems:
        print("Sorunlar:\n- " + "\n- ".join(problems))
        if args.engine == "docker" and any("yok:" in p or "Docker" in p for p in problems):
            raise SystemExit(1)
    smallest = min(names, key=lambda n: os.path.getsize(os.path.join(args.data_dir, n + ".csv")))
    print(f"Deneme koşuları (sonuçlara katılmaz): {smallest}, 10 s bütçe")
    trial = argparse.Namespace(**{**vars(args), "out_dir": os.path.join(args.out_dir, "deneme")})
    os.makedirs(os.path.join(trial.out_dir, "raw"), exist_ok=True)
    hashes = {}
    for fw in (args.frameworks or SYSTEMS):
        rec = launch(trial, fw, smallest, 0, 10, MAIN_MEMORY, f"deneme__{fw}.json",
                     save_model=f"modeller/{fw}", latency=True)
        print(f"  {fw}: {rec.get('status')}, F1 {rec.get('f1_weighted', float('nan')):.3f}, sürüm {rec.get('version')}, "
              f"test özeti {rec.get('test_hash')}")
        if rec.get("status") != "tamam":
            print("    " + str(rec.get("log", ""))[-800:].replace("\n", "\n    "))
        else:
            cold = launch(trial, fw, smallest, 0, 10, MAIN_MEMORY, f"deneme_soguk__{fw}.json", mode="cold",
                          save_model=f"modeller/{fw}")
            print(f"    soğuk başlangıç: {cold.get('status')}, {cold.get('cold_start_s', float('nan')):.1f} s")
        hashes[fw] = rec.get("test_hash")
    distinct = {h for h in hashes.values() if h}
    print("Bölme özdeşliği: " + ("tamam" if len(distinct) == 1 else f"FARKLI {hashes}"))


# ============================================================================ ön kayıt
def lock(args):
    os.makedirs(args.prereg_dir, exist_ok=True)
    path = os.path.join(args.prereg_dir, "kilit.json")
    if os.path.exists(path) and not args.force:
        raise SystemExit(f"{path} zaten var. Ön kayıt bir kez yapılır; değiştirmek bir sapmadır (--force).")
    if os.path.isdir(os.path.join(args.out_dir, "raw")) and glob.glob(os.path.join(args.out_dir, "raw", "*.json")):
        print("⚠️  hafiflik_sonuclar/raw içinde koşu sonucu var. Ön kayıt koşulardan önce yapılmalıdır.")
    payload = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "hypotheses": HYPOTHESES,
               "families": FAMILIES, "analysis_plan": PLAN, "systems": VERSIONS,
               "constants": {"budgets": BUDGETS, "main_budget": MAIN_BUDGET, "accuracy_budget": ACC_BUDGET,
                             "memory_caps": MEMORY_CAPS, "main_memory": MAIN_MEMORY, "seeds": SEEDS, "delta": DELTA,
                             "alpha": ALPHA, "bootstrap": B_BOOT, "boot_seed": BOOT_SEED, "latency_calls": LATENCY_CALLS,
                             "base_image": BASE_IMAGE},
               "data_dir": args.data_dir, "data_sha256": data_hashes(args.data_dir),
               "code_sha256": code_hashes(), "python": sys.version.split()[0]}
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    lock_hash = sha256_file(path)
    lines = ["# Ön kayıt: eAutoMLLite'ın hafifliğinin model seçimi ötesinde sınanması", "",
             f"Tarih (UTC): {payload['created_utc']}  ", f"Kilit dosyası SHA-256: `{lock_hash}`", "", "## Amaç",
             "Önceki çalışmalarda eAutoMLLite'ın hafifliği yalnızca model seçim aşamasının CPU süresi ve bellek tepesiyle "
             "ölçülmüştür (TİK4 raporu Bölüm 4.12). Bu çalışma hafifliği kurulum, sınırlı bellekte çalışabilme, tahmin süresi, "
             "model boyutu ve soğuk başlangıç açısından, yerleşik AutoML sistemleri ve önceden eğitilmiş tablo modeli TabPFN ile "
             "aynı Docker koşullarında sınar ve bu hafifliğin doğruluktan ödün vermeden sağlanıp sağlanmadığını, diğer "
             "sistemlere daha uzun bütçe verilerek değerlendirir.", "", "## Hipotezler"]
    lines += [f"- **{k}** ({kind}): {text}" for k, (kind, text) in HYPOTHESES.items()]
    lines += ["", "## Analiz planı"] + [f"- **{k}:** {v}" for k, v in PLAN.items()]
    lines += ["", "## Sistemler ve sürümler", "", "| Sistem | Kurulum |", "|---|---|"]
    lines += [f"| {LABELS[k]} | {v} |" for k, v in VERSIONS.items()]
    lines += ["", "## Dondurulan bileşenler", f"- Kod ve Dockerfile dosyaları: {len(payload['code_sha256'])}",
              f"- Veri dosyaları ({args.data_dir}): {len(payload['data_sha256'])}", "",
              "## Önceki bilgi", "Aynı 15 veri kümesinde eAutoMLLite'ın alt örneklemli seçim sonuçları Bölüm 4.14'te görülmüştür. "
              "Diğer AutoML sistemleri ve TabPFN bu verilerde çalıştırılmamıştır. Ana 19 veri kümesindeki eşit bütçeli "
              "karşılaştırmanın sonuçları (H16–H18) bilinmektedir.", "",
              "## Taahhüt", "Koşular bu kayıttan sonra yapılacaktır. Sonuçlar, hipotezler desteklensin ya da desteklenmesin, bu "
              "plana göre raporlanacaktır."]
    with open(os.path.join(args.prereg_dir, "on_kayit.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n🔒 {path} ve on_kayit.md oluşturuldu. İkisini OSF'ye yükleyin.")


def verify(args, strict=True):
    path = os.path.join(args.prereg_dir, "kilit.json")
    if not os.path.exists(path):
        if strict:
            raise SystemExit("Ön kayıt yok: önce 'lock' çalıştırın.")
        print("⚠️  Ön kayıt yok: koşulardan önce 'lock' çalıştırın.")
        return None, None, []
    locked = json.load(open(path, encoding="utf-8"))
    current = code_hashes()
    dev = [f"Kod değişti: {f}" for f, d in locked["code_sha256"].items() if current.get(f) != d]
    cur_data = data_hashes(locked["data_dir"]) if os.path.isdir(locked["data_dir"]) else {}
    dev += [f"Veri değişti: {f}" for f, d in locked["data_sha256"].items() if cur_data.get(f) != d]
    if dev and not strict:
        print("⚠️  Kilitten sapma: " + "; ".join(dev))
    return locked, sha256_file(path), dev


# ============================================================================ analiz
def _load_raw(out_dir):
    rows = [json.load(open(p, encoding="utf-8")) for p in glob.glob(os.path.join(out_dir, "raw", "*.json"))]
    return pd.DataFrame(rows)


def majority_scores(data_dir, names):
    from sklearn.metrics import f1_score
    from .compare_automl import load_split
    out = {}
    for ds in names:
        for seed in SEEDS:
            _, ytr, _, yte, _ = load_split(data_dir, ds, seed)
            pred = np.full(len(yte), np.bincount(ytr).argmax())
            out[(ds, seed)] = (f1_score(yte, pred, average="weighted"), f1_score(yte, pred, average="macro"))
    return out


def _boot_upper(x):
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(x), (B_BOOT, len(x)))
    return float(np.percentile(x[idx].mean(axis=1), 95))


def analyze(args):
    from scipy import stats
    locked, lock_hash, dev = verify(args, strict=True)
    data = _load_raw(args.out_dir)
    if data.empty:
        raise SystemExit("Sonuç yok.")
    names = datasets_of(args.data_dir)
    maj = majority_scores(args.data_dir, names)
    ok = data["status"] == "tamam"
    out = os.path.join(args.out_dir, "analiz")
    os.makedirs(out, exist_ok=True)
    data.drop(columns=[c for c in ("log",) if c in data.columns]).to_csv(os.path.join(out, "koşular.csv"), index=False)

    A = data[data["mode"].eq("fit") & data["memory"].eq(MAIN_MEMORY)].copy()
    for metric, k in (("f1_weighted", 0), ("f1_macro", 1)):
        A[metric + "_imp"] = [r[metric] if r["status"] == "tamam" else maj[(r["dataset"], r["seed"])][k] for _, r in A.iterrows()]
    A["uyum"] = np.where(A["framework"].isin(BUDGETLESS), np.nan, (A["wall_s"] <= 1.1 * A["budget"]).astype(float))
    B = data[data["mode"].eq("fit") & data["memory"].isin(MEMORY_CAPS)].copy()
    C = data[data["mode"].eq("cold") & ok].copy()

    def per_ds(frame, metric, fw, budget=None):
        f = frame[frame.framework.eq(fw)]
        if budget is not None and fw not in BUDGETLESS:
            f = f[f.budget.eq(budget)]
        return f.groupby("dataset")[metric].mean()

    results = []

    def ratio_test(h, metric, frame):
        for fw in OTHERS:
            e = per_ds(frame[frame.status.eq("tamam")], metric, "eautomllite", MAIN_BUDGET)
            o = per_ds(frame[frame.status.eq("tamam")], metric, fw, MAIN_BUDGET)
            m = pd.concat([e, o], axis=1, keys=["e", "o"]).dropna()
            m = m[(m.e > 0) & (m.o > 0)]
            if len(m) < 6:
                results.append({"hipotez": h, "sistem": fw, "n": len(m), "deger": np.nan, "sinir": np.nan, "p": np.nan,
                                "not": "sınanamadı (< 6 eşleşen veri kümesi)"})
                continue
            lr = np.log(m.e / m.o).to_numpy()
            p = stats.wilcoxon(lr, alternative="less").pvalue
            results.append({"hipotez": h, "sistem": fw, "n": len(m), "deger": float(np.exp(-np.median(lr))), "sinir": np.nan,
                            "p": p, "not": "değer: medyan oran (sistem / eAutoMLLite), > 1 eAutoMLLite daha hafif"})

    def noninf_test(h, metric):
        for fw in OTHERS:
            e = per_ds(A, metric + "_imp", "eautomllite", MAIN_BUDGET)
            o = per_ds(A, metric + "_imp", fw, ACC_BUDGET)
            m = pd.concat([e, o], axis=1, keys=["e", "o"]).dropna()
            if len(m) < 6:
                results.append({"hipotez": h, "sistem": fw, "n": len(m), "deger": np.nan, "sinir": np.nan, "p": np.nan,
                                "not": "sınanamadı (< 6 eşleşen veri kümesi)"})
                continue
            loss = (m.o - m.e).to_numpy()
            p = stats.wilcoxon(loss - DELTA, alternative="less", zero_method="zsplit").pvalue
            results.append({"hipotez": h, "sistem": fw, "n": len(m), "deger": float(loss.mean()), "sinir": _boot_upper(loss),
                            "p": p, "not": f"değer: ortalama fark (sistem {ACC_BUDGET} s − eAutoMLLite), sınır: üst sınır"})

    # H36: 512 MB'ta tamamlanma (eşleştirilmiş tam McNemar)
    cap = B[B.memory.eq(MEMORY_CAPS[0])]
    comp = cap.assign(ok=cap.status.eq("tamam")).pivot_table(index="dataset", columns="framework", values="ok", aggfunc="max")
    for fw in OTHERS:
        if "eautomllite" not in comp or fw not in comp:
            results.append({"hipotez": "H36", "sistem": fw, "n": 0, "deger": np.nan, "sinir": np.nan, "p": np.nan,
                            "not": "sınanamadı (koşu yok)"})
            continue
        m = comp[["eautomllite", fw]].dropna().astype(bool)
        b = int((m.eautomllite & ~m[fw]).sum())
        c = int((~m.eautomllite & m[fw]).sum())
        p = stats.binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else 1.0
        results.append({"hipotez": "H36", "sistem": fw, "n": len(m), "deger": float(m[fw].mean()),
                        "sinir": float(m.eautomllite.mean()), "p": p,
                        "not": f"değer: sistemin tamamlanma oranı, sınır: eAutoMLLite'ın oranı (uyumsuz {b}/{c})"})
    ratio_test("H37", "latency_ms", A)
    ratio_test("H38", "peak_mb", C)
    noninf_test("H39", "f1_weighted")
    ratio_test("H40", "model_bytes", A)
    ratio_test("H41", "cold_start_s", C)
    noninf_test("H42", "f1_macro")
    res = pd.DataFrame(results)
    res["aile"] = res.hipotez.map({h: f for f, hs in FAMILIES.items() for h in hs})
    res["p_holm"] = np.nan
    for fam, g in res.groupby("aile"):
        valid = g.p.notna()
        res.loc[g.index[valid], "p_holm"] = holm(g.p[valid].to_numpy())
    noninf = res.hipotez.isin(["H39", "H42"])
    res["anlamli"] = (res.p_holm < ALPHA) & (~noninf | (res.sinir <= DELTA))
    res.round(5).to_csv(os.path.join(out, "karsilastirmalar.csv"), index=False)
    decisions = []
    for h in HYPOTHESES:
        g = res[res.hipotez.eq(h)]
        k = int(g.anlamli.sum())
        tested = int(g.p.notna().sum())
        karar = "Sınanamadı" if tested == 0 else ("Desteklendi" if k == len(OTHERS) else ("Kısmen" if k else "Desteklenmedi"))
        decisions.append({"hipotez": h, "aile": HYPOTHESES[h][0], "anlamli": k, "sinanan": tested, "karar": karar})
    dec = pd.DataFrame(decisions)
    dec.to_csv(os.path.join(out, "hipotezler.csv"), index=False)

    # betimsel
    curve = A.groupby(["framework", "budget"]).agg(f1_weighted=("f1_weighted_imp", "mean"), f1_macro=("f1_macro_imp", "mean"),
                                                   basari=("status", lambda s: (s == "tamam").mean()),
                                                   butce_uyumu=("uyum", "mean"), cpu_s=("cpu_s", "mean"),
                                                   duvar_s=("wall_s", "mean"), bellek_mb=("peak_mb", "mean")).reset_index()
    curve.round(4).to_csv(os.path.join(out, "butce_egrisi.csv"), index=False)
    mem_rows = []
    for fw in SYSTEMS:
        row = {"framework": fw}
        for cap_ in MEMORY_CAPS:
            f = B[B.framework.eq(fw) & B.memory.eq(cap_)]
            row[cap_] = f"{int(f.status.eq('tamam').sum())}/{len(f)}" if len(f) else "—"
            row[cap_ + "_bellek_asimi"] = int(f.status.eq("bellek aşımı").sum())
        mem_rows.append(row)
    pd.DataFrame(mem_rows).to_csv(os.path.join(out, "bellek_siniri.csv"), index=False)
    fp_path = os.path.join(args.out_dir, "kurulum_ayak_izi.csv")
    fp = pd.read_csv(fp_path) if os.path.exists(fp_path) else pd.DataFrame()
    a60 = A[A.status.eq("tamam") & (A.budget.eq(MAIN_BUDGET))]
    dep = a60.groupby("framework")[["latency_ms", "batch_ms_per_row", "model_bytes", "peak_mb", "cpu_s", "wall_s"]].median()
    if len(C):
        dep = dep.join(C.groupby("framework")[["cold_start_s", "load_s", "peak_mb"]].median().add_prefix("soguk_"), how="left")
    dep["model_mb"] = dep.pop("model_bytes") / 2**20
    dep.round(4).to_csv(os.path.join(out, "dagitim_ayak_izi.csv"))

    lines = ["# Hafiflik ön kaydı: sonuçlar", "", f"Kilit SHA-256: `{lock_hash}` ({locked['created_utc']}). "
             f"Veri kümesi: {len(names)}. Koşu: {len(data)} (tamam {int(ok.sum())}).", "", "## Hipotezler", "",
             "| Hipotez | Aile | Anlamlı karşılaştırma | Karar |", "|---|---|---|---|"]
    lines += [f"| {r.hipotez} | {r.aile} | {r.anlamli}/{len(OTHERS)} | {r.karar} |" for r in dec.itertuples()]
    lines += ["", "## Karşılaştırmalar", "", "| Hipotez | Sistem | n | Değer | Sınır | p | Holm p | Anlamlı |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r.hipotez} | {LABELS[r.sistem]} | {r.n} | {r.deger:.4g} | {r.sinir:.4g} | {r.p:.4g} | {r.p_holm:.4g} | "
              f"{'Evet' if r.anlamli else 'Hayır'} |" for r in res.itertuples()]
    lines += ["", "Notlar: " + "; ".join(sorted(set(res["not"])))]
    if len(fp):
        lines += ["", "## Kurulum ayak izi (temel imaj hariç)", "", "| Sistem | İmaj (MB) | Paket |", "|---|---|---|"]
        lines += [f"| {LABELS.get(r.framework, r.framework)} | {r.image_mb:.0f} | {r.packages} |" for r in fp.itertuples()]
    try:
        dep_txt = dep.round(3).to_markdown()
    except ImportError:
        dep_txt = dep.round(3).to_string()
    lines += ["", "## Dağıtım ayak izi (60 s bütçe, medyan)", "", dep_txt]
    lines += ["", "## Bütçe eğrisi", "", curve.round(4).to_string(index=False)]
    lines += ["", "## Bellek sınırı (tamamlanan / koşu)", "", pd.DataFrame(mem_rows).to_string(index=False)]
    lines += ["", "## Ön kayıttan sapmalar"] + ([f"- {d}" for d in dev] or ["- Yok."])
    with open(os.path.join(out, "hafiflik_rapor.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ============================================================================ giriş
def main():
    ap = argparse.ArgumentParser(description="Hafiflik ön kaydı (H36–H42)")
    ap.add_argument("command", choices=["lock", "verify", "build", "check", "butce", "bellek", "soguk", "analyze", "inner", "job"])
    ap.add_argument("--prereg-dir", default=PREREG_DIR)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--tabpfn-cache", default="tabpfn_agirliklar")
    ap.add_argument("--engine", choices=["docker", "local"], default="docker", help="local yalnızca deneme içindir")
    ap.add_argument("--frameworks", nargs="*")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--force", action="store_true")
    # kapsayıcı içi
    ap.add_argument("--mode", choices=["fit", "cold"], default="fit")
    ap.add_argument("--framework")
    ap.add_argument("--dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=MAIN_BUDGET)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--result")
    ap.add_argument("--save-model")
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--timeout", type=float, default=600)
    args = ap.parse_args()
    if args.command == "verify":
        _, h, dev = verify(args)
        print(f"Kilit {h}: " + ("sapma yok" if not dev else "; ".join(dev)))
        return
    {"lock": lock, "build": build, "check": check, "butce": butce, "bellek": bellek, "soguk": soguk, "analyze": analyze,
     "inner": inner, "job": job}[args.command](args)


if __name__ == "__main__":
    main()
