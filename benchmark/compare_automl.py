"""eAutoMLLite'ın hafifliğini diğer AutoML sistemleriyle aynı koşullarda karşılaştırır.

Ortak koşullar: aynı bilgisayar, aynı 19 klinik veri kümesi, aynı dış bölmeler (ana deneyle birebir),
aynı ölçüt (dış test weighted F1), aynı iş parçacığı sayısı ve iki ayar:

  kontrollu  Aynı dört model ailesi (lojistik regresyon, rastgele orman, ekstra ağaçlar, gradyan
             artırma); topluluk (ensemble/stacking) kapalı; aynı zaman bütçesi.
  varsayilan Her sistemin kutudan çıktığı hâli (tüm modeller, kendi topluluk yöntemleri); aynı zaman
             bütçesi. "Gerçek kullanımda" kaynak tüketimini gösterir.

Her (sistem, veri kümesi, tohum, ayar) koşusu ayrı bir süreçte çalışır; ana süreç bu sürecin ve tüm alt
süreçlerinin (H2O'nun Java sunucusu, TPOT/AutoGluon işçileri) CPU süresini ve toplam bellek tepesini
psutil ile 0.2 saniyede bir örnekler. Sistemler ayrı sanal ortamlara kurulabilir (--python-map).

Kullanım:
  python -m benchmark.compare_automl run --frameworks eautomllite flaml autogluon h2o tpot --setting kontrollu
  python -m benchmark.compare_automl footprint --frameworks eautomllite flaml autogluon h2o tpot
  python -m benchmark.compare_automl analyze
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
FRAMEWORKS = ["eautomllite", "flaml", "autogluon", "autogluon_bag", "h2o", "tpot", "pycaret", "autosklearn"]
PACKAGES = {"eautomllite": ["scikit-learn", "xgboost", "lightgbm", "optuna", "pandas", "numpy"],
            "flaml": ["flaml", "lightgbm", "xgboost", "scikit-learn"], "autogluon": ["autogluon.tabular"],
            "autogluon_bag": ["autogluon.tabular"], "h2o": ["h2o"], "tpot": ["tpot"],
            "pycaret": ["pycaret"], "autosklearn": ["auto-sklearn"]}
DELTA = 0.01


# --------------------------------------------------------------------------- veri
def load_split(data_dir, name, seed):
    from eautomllite.evaluation import make_task, outer_split
    from .run import BASE_SEED, grouped_outer_split
    with open(os.path.join(data_dir, "registry.json"), encoding="utf-8") as stream:
        info = json.load(stream)["datasets"][name]
    frame = pd.read_csv(os.path.join(data_dir, name + ".csv"))
    groups = frame.pop("__group__").to_numpy() if "__group__" in frame.columns else None
    task = make_task(frame, name, info["target"])
    rs = BASE_SEED + seed
    tr, te = outer_split(task, 0.2, rs) if groups is None else grouped_outer_split(task.y, groups, 0.2, rs)
    X = task.X.copy()
    X.columns = safe_names(X.columns)  # LightGBM/H2O özel karakterli adları reddediyor; tüm sistemler aynı adları alır
    for column in X.columns:  # tüm sistemler aynı tipte veri alsın: metin sütunları kategori
        if X[column].dtype == object:
            X[column] = X[column].astype("category")
    return X.iloc[tr].reset_index(drop=True), task.y[tr], X.iloc[te].reset_index(drop=True), task.y[te], rs


def safe_names(columns):
    import re
    out, seen = [], set()
    for i, c in enumerate(columns):
        name = re.sub(r"[^0-9A-Za-z_]+", "_", str(c)).strip("_") or f"f{i}"
        if name[0].isdigit():
            name = "f_" + name
        base, k = name, 1
        while name in seen:
            name, k = f"{base}_{k}", k + 1
        seen.add(name)
        out.append(name)
    return out


def dir_size(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


# --------------------------------------------------------------------------- uyarlayıcılar
def run_eautomllite(Xtr, ytr, Xte, setting, budget, seed, threads, work):
    import pickle
    from eautomllite import config
    from eautomllite.evaluation import evaluate_models_cv, select_shortlist
    from eautomllite.models import build_pipeline, default_models
    from .run import make_splits, subsample
    config.MODEL_THREADS = threads
    Xtr, Xte = _as_object(Xtr), _as_object(Xte)
    models = ["LogisticRegression", "RandomForest", "ExtraTrees", "GradientBoosting"] if setting == "kontrollu" \
        else default_models()
    n = int(min(max(2, round(len(ytr) / 0.8 * 0.25)), len(ytr)))  # %25 Scout: tüm veri kümesinin %25'i
    pos = subsample(np.arange(len(ytr)), ytr, None, n, seed + 25)
    splits = make_splits(ytr[pos], None, config.CV_SPLITS, config.CV_REPEATS, seed)
    table, _ = evaluate_models_cv(Xtr.iloc[pos], ytr[pos], models, splits=splits, seed=seed)
    best = select_shortlist(table, 2)[0]
    pipe = build_pipeline(best, None, None, False, seed)
    pipe.fit(Xtr, ytr)
    path = os.path.join(work, "model.pkl")
    with open(path, "wb") as stream:
        pickle.dump(pipe, stream)
    return pipe.predict(Xte), {"n_models": len(models), "selected": best, "model_bytes": os.path.getsize(path)}


def run_flaml(Xtr, ytr, Xte, setting, budget, seed, threads, work):
    import pickle
    from flaml import AutoML
    automl = AutoML()
    kwargs = dict(task="classification", metric="f1" if len(np.unique(ytr)) == 2 else "micro_f1",
                  time_budget=budget, n_jobs=threads, seed=seed, verbose=0, eval_method="cv", n_splits=5)
    if setting == "kontrollu":
        kwargs.update(estimator_list=["lrl2", "rf", "extra_tree", "lgbm"], ensemble=False)
    automl.fit(Xtr, ytr, **kwargs)
    path = os.path.join(work, "model.pkl")
    with open(path, "wb") as stream:
        pickle.dump(automl, stream)
    return automl.predict(Xte), {"selected": automl.best_estimator, "model_bytes": os.path.getsize(path)}


def run_autogluon(Xtr, ytr, Xte, setting, budget, seed, threads, work):
    from autogluon.tabular import TabularPredictor
    data = Xtr.copy()
    data["__label__"] = ytr
    path = os.path.join(work, "ag")
    predictor = TabularPredictor(label="__label__", eval_metric="f1_weighted", path=path, verbosity=0)
    kwargs = dict(time_limit=budget, ag_args_fit={"num_cpus": threads, "num_gpus": 0})
    if setting == "kontrollu":
        kwargs.update(hyperparameters={"LR": {}, "RF": {"criterion": "gini"}, "XT": {"criterion": "gini"}, "GBM": {}},
                      num_bag_folds=0, num_stack_levels=0, fit_weighted_ensemble=False)
    else:
        kwargs.update(presets="medium_quality")
    predictor.fit(data, **kwargs)
    pred = predictor.predict(Xte).to_numpy()
    return pred, {"n_models": len(predictor.model_names()), "selected": predictor.model_best,
                  "model_bytes": dir_size(path)}


def run_autogluon_bag(Xtr, ytr, Xte, setting, budget, seed, threads, work):
    """AutoGluon, 5 katlı torbalama ile (çapraz doğrulamalı model seçimi; eAutoMLLite'a daha adil koşul)."""
    from autogluon.tabular import TabularPredictor
    data = Xtr.copy()
    data["__label__"] = ytr
    path = os.path.join(work, "ag")
    predictor = TabularPredictor(label="__label__", eval_metric="f1_weighted", path=path, verbosity=0)
    kwargs = dict(time_limit=budget, num_bag_folds=5, num_bag_sets=1, num_stack_levels=0,
                  ag_args_fit={"num_cpus": threads, "num_gpus": 0},
                  ag_args_ensemble={"fold_fitting_strategy": "sequential_local"})
    if setting == "kontrollu":
        kwargs.update(hyperparameters={"LR": {}, "RF": {"criterion": "gini"}, "XT": {"criterion": "gini"}, "GBM": {}},
                      fit_weighted_ensemble=False)
    else:
        kwargs.update(presets="medium_quality")
    predictor.fit(data, **kwargs)
    pred = predictor.predict(Xte).to_numpy()
    return pred, {"n_models": len(predictor.model_names()), "selected": predictor.model_best,
                  "model_bytes": dir_size(path)}


def run_h2o(Xtr, ytr, Xte, setting, budget, seed, threads, work):
    import random
    import h2o
    from h2o.automl import H2OAutoML
    h2o.init(nthreads=threads, port=random.randint(40000, 60000), strict_version_check=False, verbose=False)
    h2o.no_progress()
    try:
        train = Xtr.copy()
        train["__label__"] = ytr.astype(str)
        htrain = h2o.H2OFrame(train, header=1)
        htrain["__label__"] = htrain["__label__"].asfactor()
        types = {k: v for k, v in htrain.types.items() if k != "__label__"}
        htest = h2o.H2OFrame(Xte, column_types=types, header=1)  # test, eğitimle aynı sütun tipleriyle okunur
        kwargs = dict(max_runtime_secs=budget, seed=seed, nfolds=5, verbosity=None)
        if setting == "kontrollu":
            kwargs.update(include_algos=["GLM", "DRF", "GBM"], max_models=4)
        aml = H2OAutoML(**kwargs)
        aml.train(y="__label__", training_frame=htrain)
        pred = aml.leader.predict(htest)["predict"].as_data_frame()["predict"].astype(int).to_numpy()
        if len(pred) != len(Xte):
            raise ValueError(f"H2O tahmin sayısı {len(pred)} ≠ test satırı {len(Xte)}")
        model_path = h2o.save_model(aml.leader, path=work, force=True)
        return pred, {"n_models": int(aml.leaderboard.nrows), "selected": aml.leader.model_id,
                      "model_bytes": os.path.getsize(model_path)}
    finally:
        h2o.cluster().shutdown()


def _as_object(X):
    return X.astype({c: object for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)})


def _numeric(Xtr, Xte):
    from eautomllite.preprocessing import TabularPreprocessor
    Xtr, Xte = _as_object(Xtr), _as_object(Xte)
    prep = TabularPreprocessor()
    return prep.fit_transform(Xtr), prep.transform(Xte)


TPOT_CLASSIC = {  # TPOT 0.12 (klasik) için kontrollü yapılandırma: yalnız dört sınıflandırıcı
    "sklearn.linear_model.LogisticRegression": {"C": [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0], "penalty": ["l2"], "max_iter": [1000]},
    "sklearn.ensemble.RandomForestClassifier": {"n_estimators": [100, 300], "max_features": [0.3, 0.6, 1.0],
                                                "min_samples_leaf": [1, 3, 5], "criterion": ["gini", "entropy"]},
    "sklearn.ensemble.ExtraTreesClassifier": {"n_estimators": [100, 300], "max_features": [0.3, 0.6, 1.0],
                                              "min_samples_leaf": [1, 3, 5], "criterion": ["gini", "entropy"]},
    "sklearn.ensemble.GradientBoostingClassifier": {"n_estimators": [100, 200], "learning_rate": [0.01, 0.1, 0.5],
                                                    "max_depth": [2, 3, 5], "subsample": [0.7, 1.0]},
}


def _tpot_final(pipe):
    """TPOT boru hattının son sınıflandırıcısının sınıf adı (sklearn Pipeline veya TPOT 1.x GraphPipeline)."""
    try:
        steps = getattr(pipe, "steps", None)
        if steps:
            return _tpot_final(steps[-1][1])
        graph = getattr(pipe, "graph", None)
        if graph is not None:  # TPOT 1.x: kök düğüm (girişi olmayan) son tahmincidir
            root = [n for n in graph.nodes if graph.in_degree(n) == 0][0]
            inst = graph.nodes[root].get("instance", root)
            return _tpot_final(inst)
    except Exception:  # noqa: BLE001
        pass
    return type(pipe).__name__


def run_tpot(Xtr, ytr, Xte, setting, budget, seed, threads, work):
    import pickle
    import tpot
    from tpot import TPOTClassifier
    A, B = _numeric(Xtr, Xte)  # TPOT yalnız sayısal veri alır; önişleme süresi ölçüme dahildir
    classic = str(tpot.__version__).startswith("0.")
    if classic:  # TPOT 0.12 API
        kwargs = dict(generations=None, population_size=20, max_time_mins=max(budget / 60, 0.5), cv=5,
                      scoring="f1_weighted", n_jobs=threads, random_state=seed, verbosity=0)
        if setting == "kontrollu":
            kwargs.update(config_dict=TPOT_CLASSIC, template="Classifier")
    else:  # TPOT 1.x API
        kwargs = dict(max_time_mins=budget / 60, n_jobs=threads, cv=5, random_state=seed, verbose=0,
                      scorers=["f1_weighted"], scorers_weights=[1])
        if setting == "kontrollu":
            try:
                from tpot.config import get_search_space
            except ImportError:
                from tpot.config.get_configspace import get_search_space
            kwargs["search_space"] = get_search_space(["LogisticRegression", "RandomForestClassifier",
                                                       "ExtraTreesClassifier", "GradientBoostingClassifier"],
                                                      random_state=seed)
    est = TPOTClassifier(**kwargs)
    est.fit(A, ytr)
    path = os.path.join(work, "model.pkl")
    with open(path, "wb") as stream:
        pickle.dump(est.fitted_pipeline_, stream)
    return est.predict(B), {"selected": _tpot_final(est.fitted_pipeline_), "pipeline": str(est.fitted_pipeline_),
                            "model_bytes": os.path.getsize(path),
                            "tpot_api": "klasik" if classic else "1.x"}


def run_pycaret(Xtr, ytr, Xte, setting, budget, seed, threads, work):  # Python ≤ 3.11 ortamında
    from pycaret.classification import compare_models, finalize_model, predict_model, save_model, setup
    data = Xtr.copy()
    data["__label__"] = ytr
    setup(data=data, target="__label__", session_id=seed, fold=5, n_jobs=threads, html=False, verbose=False)
    include = ["lr", "rf", "et", "gbc"] if setting == "kontrollu" else None
    best = compare_models(include=include, n_select=1, budget_time=budget / 60, verbose=False, sort="F1")
    final = finalize_model(best)
    pred = predict_model(final, data=Xte)["prediction_label"].to_numpy()
    save_model(final, os.path.join(work, "model"), verbose=False)
    return pred, {"selected": type(best).__name__, "model_bytes": os.path.getsize(os.path.join(work, "model.pkl"))}


def run_autosklearn(Xtr, ytr, Xte, setting, budget, seed, threads, work):  # yalnız Linux (Windows'ta WSL)
    import pickle
    from autosklearn.classification import AutoSklearnClassifier
    kwargs = dict(time_left_for_this_task=budget, seed=seed, n_jobs=threads, resampling_strategy="cv",
                  resampling_strategy_arguments={"folds": 5}, memory_limit=None)
    if setting == "kontrollu":
        kwargs.update(include={"classifier": ["sgd", "random_forest", "extra_trees", "gradient_boosting"]},
                      ensemble_class=None, initial_configurations_via_metalearning=0)
    est = AutoSklearnClassifier(**kwargs)
    est.fit(Xtr, ytr)
    est.refit(Xtr, ytr)
    path = os.path.join(work, "model.pkl")
    with open(path, "wb") as stream:
        pickle.dump(est, stream)
    return est.predict(Xte), {"model_bytes": os.path.getsize(path)}


ADAPTERS = {f: globals()[f"run_{f}"] for f in FRAMEWORKS}


# --------------------------------------------------------------------------- tek koşu (alt süreç)
def job(args):
    from sklearn.metrics import f1_score
    started = time.perf_counter()
    import_started = time.perf_counter()
    imports = {"flaml": "flaml", "autogluon": "autogluon.tabular", "autogluon_bag": "autogluon.tabular",
               "h2o": "h2o", "tpot": "tpot",
               "pycaret": "pycaret.classification", "autosklearn": "autosklearn.classification",
               "eautomllite": "eautomllite.evaluation"}
    __import__(imports[args.framework])
    import_s = time.perf_counter() - import_started
    from importlib import metadata
    try:
        version = metadata.version({"eautomllite": "scikit-learn", "autogluon": "autogluon.tabular",
                                    "autogluon_bag": "autogluon.tabular",
                                    "autosklearn": "auto-sklearn"}.get(args.framework, args.framework))
    except metadata.PackageNotFoundError:
        version = "?"
    Xtr, ytr, Xte, yte, rs = load_split(args.data_dir, args.dataset, args.seed)
    with tempfile.TemporaryDirectory() as work:
        fit_started = time.perf_counter()
        pred, extra = ADAPTERS[args.framework](Xtr, ytr, Xte, args.setting, args.budget, rs, args.threads, work)
        fit_s = time.perf_counter() - fit_started
    pred = np.asarray(pred).astype(int)
    result = {"f1": float(f1_score(yte, pred, average="weighted")), "import_s": import_s, "fit_predict_s": fit_s,
              "version": version, "python": sys.version.split()[0],
              "job_wall_s": time.perf_counter() - started, **extra}
    with open(args.result, "w", encoding="utf-8") as stream:
        json.dump(result, stream, default=str)


# --------------------------------------------------------------------------- ölçüm (ana süreç)
def monitored(cmd, timeout):
    import psutil
    started = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    root, peak, cpu = psutil.Process(proc.pid), 0, {}
    while proc.poll() is None:
        try:
            tree = [root] + root.children(recursive=True)
            rss = 0
            for p in tree:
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
            return {"status": "zaman aşımı"}, proc.stdout.read().decode(errors="ignore")[-2000:]
        time.sleep(0.2)
    log = proc.stdout.read().decode(errors="ignore")
    return {"status": "tamam" if proc.returncode == 0 else "hata", "wall_s": time.perf_counter() - started,
            "cpu_s": sum(cpu.values()), "peak_mb": peak / 2**20, "processes": len(cpu)}, log[-2000:]


def run(args):
    with open(os.path.join(args.data_dir, "registry.json"), encoding="utf-8") as stream:
        names = args.datasets or list(json.load(stream)["datasets"])
    python_map = json.load(open(args.python_map, encoding="utf-8")) if args.python_map else {}
    os.makedirs(os.path.join(args.out_dir, "raw"), exist_ok=True)
    order = sorted(args.frameworks, key=lambda f: f != "eautomllite")  # eşit bütçe için önce eAutoMLLite
    jobs = [(f, n, s) for s in args.seeds for n in names for f in order]
    print(f"{len(jobs)} koşu; ayar {args.setting}; bütçe {args.budget_mode} ({args.budget} s / alt sınır {args.min_budget} s); "
          f"iş parçacığı {args.threads}")
    for i, (fw, name, seed) in enumerate(jobs, start=1):
        path = os.path.join(args.out_dir, "raw", f"{args.setting}__{fw}__{name}__seed{seed}.json")
        if os.path.exists(path):
            if not args.retry_failed or json.load(open(path, encoding="utf-8")).get("status") == "tamam":
                continue
        result_file = path + ".part"
        budget = args.budget
        if args.budget_mode == "esit" and fw != "eautomllite":
            ref = os.path.join(args.out_dir, "raw", f"{args.setting}__eautomllite__{name}__seed{seed}.json")
            if not os.path.exists(ref):
                print(f"{fw} {name} tohum {seed}: eAutoMLLite referansı yok, atlandı (önce eautomllite koşmalı)")
                continue
            budget = int(np.ceil(max(args.min_budget, json.load(open(ref, encoding="utf-8")).get("wall_s", args.budget))))
        cmd = [python_map.get(fw, sys.executable), "-m", "benchmark.compare_automl", "job", "--framework", fw,
               "--dataset", name, "--seed", str(seed), "--setting", args.setting, "--budget", str(budget),
               "--threads", str(args.threads), "--data-dir", args.data_dir, "--result", result_file]
        usage, log = monitored(cmd, timeout=budget * 4 + 300)
        record = {"framework": fw, "dataset": name, "seed": seed, "setting": args.setting, "budget": budget,
                  "budget_mode": args.budget_mode,
                  "threads": args.threads, **usage}
        if usage["status"] == "tamam" and os.path.exists(result_file):
            record.update(json.load(open(result_file, encoding="utf-8")))
            os.remove(result_file)
        else:
            record["log"] = log
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, default=str)
        f1 = f"F1 {record['f1']:.3f}" if "f1" in record else record["status"]
        print(f"[{i}/{len(jobs)}] {fw} {name} tohum {seed}: {f1}, CPU {record.get('cpu_s', 0):.0f} s, "
              f"bellek {record.get('peak_mb', 0):.0f} MB", flush=True)


# --------------------------------------------------------------------------- kurulum ayak izi
def footprint(args):
    python_map = json.load(open(args.python_map, encoding="utf-8")) if args.python_map else {}
    rows = []
    code = r"""
import json, sys
from importlib import metadata
from packaging.requirements import Requirement
seen, stack = set(), list(sys.argv[1:])
while stack:
    name = stack.pop().lower().replace('_', '-')
    if name in seen: continue
    try: dist = metadata.distribution(name)
    except metadata.PackageNotFoundError: continue
    seen.add(name)
    for req in dist.requires or []:
        r = Requirement(req)
        if r.marker is None or r.marker.evaluate({'extra': ''}): stack.append(r.name)
size = 0
for name in seen:
    dist = metadata.distribution(name)
    for f in dist.files or []:
        try: size += f.locate().stat().st_size
        except OSError: pass
print(json.dumps({'packages': len(seen), 'mb': size / 2**20}))
"""
    for fw in args.frameworks:
        out = subprocess.run([python_map.get(fw, sys.executable), "-c", code, *PACKAGES[fw]],
                             capture_output=True, text=True)
        try:
            info = json.loads(out.stdout.strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            info = {"packages": None, "mb": None, "error": out.stderr[-300:]}
        rows.append({"framework": fw, **info})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "kurulum_ayak_izi.csv"), index=False)


# --------------------------------------------------------------------------- analiz
def analyze(args):
    from scipy import stats
    runs = [json.load(open(p, encoding="utf-8")) for p in glob.glob(os.path.join(args.out_dir, "raw", "*.json"))]
    data = pd.DataFrame(runs)
    ok = data[data["status"] == "tamam"]
    data.groupby(["setting", "framework"])["status"].value_counts().unstack(fill_value=0).to_csv(
        os.path.join(args.out_dir, "durum.csv"))
    per = ok.groupby(["setting", "framework", "dataset"])[["f1", "cpu_s", "wall_s", "peak_mb", "model_bytes"]].mean().reset_index()
    per.round(4).to_csv(os.path.join(args.out_dir, "veri_kumesi_bazinda.csv"), index=False)
    lines = ["# AutoML sistemleri karşılaştırması", ""]
    for setting, group in per.groupby("setting"):
        summary = group.groupby("framework")[["f1", "cpu_s", "wall_s", "peak_mb", "model_bytes"]].mean()
        summary["model_mb"] = summary.pop("model_bytes") / 2**20
        wide = group.pivot(index="dataset", columns="framework", values="f1").dropna()
        ranks = wide.rank(axis=1, ascending=False).mean()
        lines += [f"## Ayar: {setting} ({len(wide)} veri kümesi, tüm sistemlerde tamamlanan)", "",
                  "Sürümler: " + ", ".join(f"{f} {v}" for f, v in ok[ok['setting'] == setting].groupby('framework')['version'].first().items()), "",
                  "| Sistem | F1 | Ort. sıra | CPU (s) | Duvar (s) | Bellek tepe (MB) | Model (MB) |", "|---|---|---|---|---|---|---|"]
        for fw, r in summary.sort_values("cpu_s").iterrows():
            lines.append(f"| {fw} | {r['f1']:.4f} | {ranks.get(fw, np.nan):.2f} | {r['cpu_s']:.1f} | {r['wall_s']:.1f} | "
                         f"{r['peak_mb']:.0f} | {r['model_mb']:.2f} |")
        if wide.shape[1] >= 3 and len(wide) >= 5:
            stat, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
            lines += ["", f"Friedman (F1): χ² = {stat:.2f}, p = {p:.4f}"]
        if "eautomllite" in group["framework"].unique():
            lines += ["", "eAutoMLLite'a karşı (veri kümesi düzeyinde, eşleştirilmiş; Holm):", "",
                      "| Sistem | F1 farkı (diğer − eAutoMLLite) | H16 üst sınır | H16 p (aşağı kalmama) | H16 karar | CPU oranı | H17 p | "
                      "Bellek oranı | H18 p |",
                      "|---|---|---|---|---|---|---|---|---|"]
            out = []
            for fw in [f for f in group["framework"].unique() if f != "eautomllite"]:
                m = group[group["framework"].isin(["eautomllite", fw])].pivot(index="dataset", columns="framework")
                m = m.dropna()
                if len(m) < 5:
                    continue
                loss = (m[("f1", fw)] - m[("f1", "eautomllite")]).to_numpy()
                p16 = stats.wilcoxon(loss - DELTA, alternative="less", zero_method="zsplit").pvalue
                boot = np.random.default_rng(0).integers(0, len(loss), (10000, len(loss)))
                upper16 = float(np.percentile(loss[boot].mean(axis=1), 95))  # Denklem 7: tek yönlü %95 üst sınır
                cpu = np.log(m[("cpu_s", "eautomllite")] / m[("cpu_s", fw)])
                mem = np.log(m[("peak_mb", "eautomllite")] / m[("peak_mb", fw)])
                p17 = stats.wilcoxon(cpu, alternative="less").pvalue
                p18 = stats.wilcoxon(mem, alternative="less").pvalue
                out.append([fw, loss.mean(), p16, float(np.exp(-cpu.median())), p17, float(np.exp(-mem.median())), p18, upper16])
            if out:
                holm = {}
                for col in (2, 4, 6):
                    p = np.array([o[col] for o in out]); order = np.argsort(p); run_max = 0
                    for i, idx in enumerate(order):
                        run_max = max(run_max, min(1, (len(p) - i) * p[idx])); holm[(idx, col)] = run_max
                for i, o in enumerate(out):
                    karar = "Evet" if (o[7] <= DELTA and holm[(i, 2)] < 0.05) else "Hayır"  # iki ölçüt birlikte (Denklem 8)
                    lines.append(f"| {o[0]} | {o[1]:+.4f} | {o[7]:+.4f} | {holm[(i, 2)]:.4f} | {karar} | {o[3]:.1f}× | "
                                 f"{holm[(i, 4)]:.4f} | {o[5]:.1f}× | {holm[(i, 6)]:.4f} |")
                lines += ["", "CPU/bellek oranı: diğer sistemin eAutoMLLite'a oranı (medyan); >1 eAutoMLLite daha hafif."]
        lines.append("")
    if os.path.exists(os.path.join(args.out_dir, "kurulum_ayak_izi.csv")):
        fp = pd.read_csv(os.path.join(args.out_dir, "kurulum_ayak_izi.csv"))
        lines += ["## Kurulum ayak izi", "", "| Sistem | Paket sayısı | Disk (MB) |", "|---|---|---|"]
        lines += [f"| {r.framework} | {r.packages} | {r.mb:.0f} |" for r in fp.itertuples() if pd.notna(r.mb)]
    with open(os.path.join(args.out_dir, "karsilastirma_rapor.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="AutoML sistemleri karşılaştırması")
    parser.add_argument("command", choices=["run", "job", "footprint", "analyze"])
    parser.add_argument("--frameworks", nargs="*", default=["eautomllite", "flaml", "autogluon", "h2o", "tpot"])
    parser.add_argument("--framework")
    parser.add_argument("--data-dir", default="benchmark_data")
    parser.add_argument("--out-dir", default="automl_comparison")
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--dataset")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--setting", choices=["kontrollu", "varsayilan"], default="kontrollu")
    parser.add_argument("--budget", type=int, default=120, help="Zaman bütçesi (s); eAutoMLLite bütçe kullanmaz")
    parser.add_argument("--budget-mode", choices=["sabit", "esit"], default="esit",
                        help="esit: her sisteme o koşuda eAutoMLLite'ın harcadığı duvar süresi kadar bütçe verilir")
    parser.add_argument("--min-budget", type=int, default=30, help="Eşit bütçede alt sınır (s); sistemlerin açılış yükü için")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--retry-failed", action="store_true", help="Hata veya zaman aşımıyla biten koşuları yeniden dene")
    parser.add_argument("--python-map", help='Sistem → python yolu JSON (ayrı sanal ortamlar için)')
    parser.add_argument("--result")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    {"run": run, "job": job, "footprint": footprint, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
