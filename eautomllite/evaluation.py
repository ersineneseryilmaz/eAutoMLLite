"""Görev hazırlığı, dış bölme, tek CV döngüsü, ölçüm ve istatistik yardımcıları.

Önceki sürümde Scout, tam tarama, tekrarlı dış değerlendirme ve meta ablation
içinde dört kez tekrarlanan "kat hazırla → önişle → eğit → skorla" döngüsü
burada tek fonksiyondur: `evaluate_models_cv`.
"""
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split

from . import config
from .data import family_of, fingerprint, prepare_frame
from .models import build_pipeline

SEED = config.RANDOM_STATE
METRIC_KEYS = ("f1_weighted", "f1_macro", "balanced_accuracy")


@dataclass
class Task:
    name: str
    frame: pd.DataFrame
    target: str
    X: pd.DataFrame
    y: np.ndarray
    classes: list
    key: str
    family: str
    report: dict = field(default_factory=dict)


def make_task(raw_frame, name, target):
    frame, report = prepare_frame(raw_frame, target)
    if frame[target].nunique() < 2:
        raise ValueError("Sınıflandırma için hedefte en az iki sınıf gerekir.")
    X = frame.drop(columns=[target])
    if X.shape[1] == 0:
        raise ValueError("Hedef dışında en az bir öznitelik gerekir.")
    classes, y = np.unique(frame[target].astype(str).to_numpy(), return_inverse=True)
    return Task(name, frame, target, X, y.astype(int), [str(c) for c in classes],
                fingerprint(frame, target), family_of(name), report)


def outer_split(task, test_size=0.2, seed=SEED):
    counts = np.bincount(task.y)
    if counts.min() < 2:
        raise ValueError("Stratified dış bölme için her sınıfta en az iki örnek gerekir.")
    train, test = train_test_split(np.arange(len(task.y)), test_size=float(test_size), random_state=seed,
                                   stratify=task.y, shuffle=True)
    return np.sort(train), np.sort(test)


def cv_splits(y, n_splits=config.CV_SPLITS, n_repeats=1, seed=SEED):
    _, counts = np.unique(y, return_counts=True)
    k = int(min(n_splits, counts.min()))
    if len(counts) < 2 or k < 2:
        raise ValueError("Stratified CV için en az iki sınıf ve sınıf başına en az iki örnek gerekir.")
    splitter = (RepeatedStratifiedKFold(n_splits=k, n_repeats=int(n_repeats), random_state=seed)
                if n_repeats > 1 else StratifiedKFold(n_splits=k, shuffle=True, random_state=seed))
    return list(splitter.split(np.zeros(len(y)), y))


# ---------------------------------------------------------------------------
# Kaynak ölçümü
# ---------------------------------------------------------------------------
class MemoryMonitor:
    """Ölçüm aralığında süreç RSS değerini örnekler (nesneye özel ölçüm değildir)."""

    def __init__(self, interval_sec=0.02):
        self.interval_sec = interval_sec
        self.process = None
        if config.PSUTIL_AVAILABLE:
            import psutil
            self.process = psutil.Process(os.getpid())
        self.baseline = self.peak = None
        self._stop = threading.Event()
        self._thread = None

    def _rss(self):
        return self.process.memory_info().rss / (1024 * 1024)

    def start(self):
        if self.process is None:
            return self
        self.baseline = self.peak = self._rss()

        def sample():
            while not self._stop.wait(self.interval_sec):
                try:
                    self.peak = max(self.peak, self._rss())
                except Exception:  # noqa: BLE001
                    break

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self.process is None:
            return {"peak_rss_mb": None, "incremental_peak_mb": None}
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.peak = max(self.peak, self._rss())
        return {"peak_rss_mb": float(self.peak), "incremental_peak_mb": max(float(self.peak - self.baseline), 0.0)}


@contextmanager
def measure():
    result = {}
    monitor = MemoryMonitor().start()
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        yield result
    finally:
        result.update(wall_sec=time.perf_counter() - wall, cpu_sec=time.process_time() - cpu, **monitor.stop())


# ---------------------------------------------------------------------------
# Metrikler
# ---------------------------------------------------------------------------
def classification_metrics(y_true, y_pred):
    return {
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def per_class_metrics(y_true, y_pred, classes, prefix="Test_"):
    labels = list(range(len(classes)))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {}
    for i, name in enumerate(classes):
        key = "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in str(name)) or f"class_{i}"
        out[f"{prefix}Class_{key}_Precision"] = float(precision[i])
        out[f"{prefix}Class_{key}_Recall"] = float(recall[i])
        out[f"{prefix}Class_{key}_F1"] = float(f1[i])
    return out


def report_tables(y_true, y_pred, classes):
    labels = list(range(len(classes)))
    report = pd.DataFrame(classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                                output_dict=True, zero_division=0)).transpose()
    confusion = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels),
                             index=[f"Gerçek: {c}" for c in classes], columns=[f"Tahmin: {c}" for c in classes])
    return report.reset_index(names="Sınıf"), confusion.reset_index(names="")


# ---------------------------------------------------------------------------
# Tek CV döngüsü
# ---------------------------------------------------------------------------
def evaluate_models_cv(X, y, model_names, *, n_splits=config.CV_SPLITS, n_repeats=config.CV_REPEATS,
                       metric="f1_weighted", seed=SEED, oversample=False, context=None, params=None,
                       splits=None):
    """Her katta yeni bir Pipeline (önişleme + model) yalnızca eğitim bölümüne fit edilir."""
    y = np.asarray(y)
    splits = splits if splits is not None else cv_splits(y, n_splits, n_repeats, seed)
    rows = []
    for name in model_names:
        scores = {key: [] for key in METRIC_KEYS}
        fit_times, error = [], ""
        with measure() as usage:
            for train_idx, valid_idx in splits:
                try:
                    pipe = build_pipeline(name, (params or {}).get(name), context, oversample, seed)
                    started = time.perf_counter()
                    pipe.fit(X.iloc[train_idx], y[train_idx])
                    fit_times.append(time.perf_counter() - started)
                    for key, value in classification_metrics(y[valid_idx], pipe.predict(X.iloc[valid_idx])).items():
                        scores[key].append(value)
                except Exception as exc:  # noqa: BLE001 - hata satıra yazılır, gizlenmez
                    error = f"{type(exc).__name__}: {exc}"
                    break
        complete = len(scores["f1_weighted"]) == len(splits)

        def mean(key):
            return float(np.mean(scores[key])) if complete else None

        rows.append({
            "Model": name,
            "Selection_Score": mean(metric),
            "CV_F1_Weighted": mean("f1_weighted"),
            "CV_F1_Weighted_SD": float(np.std(scores["f1_weighted"], ddof=1)) if complete and len(splits) > 1 else None,
            "CV_F1_Macro": mean("f1_macro"),
            "CV_Balanced_Accuracy": mean("balanced_accuracy"),
            "Successful_Folds": len(scores["f1_weighted"]),
            "Total_Folds": len(splits),
            "Fit_Time_Sum(s)": float(np.sum(fit_times)),
            "CPU(s)": usage["cpu_sec"],
            "Wall(s)": usage["wall_sec"],
            "Peak_RSS_MB": usage["peak_rss_mb"],
            "Incremental_Peak_MB": usage["incremental_peak_mb"],
            "Error": error,
        })
    return pd.DataFrame(rows), splits


def select_shortlist(cv_table, top_k=2, epsilon=config.TIE_EPSILON):
    """En iyi skora epsilon kadar yakın adaylarda önce fit süresi, sonra bellek; liste skorla tamamlanır.

    Listenin ilk elemanı aynı zamanda final seçim kuralının kazananıdır.
    """
    valid = cv_table.dropna(subset=["Selection_Score"]).copy()
    if valid.empty:
        return []
    valid["_memory"] = pd.to_numeric(valid["Incremental_Peak_MB"], errors="coerce").fillna(0.0)
    best = valid["Selection_Score"].max()
    near = valid[valid["Selection_Score"] >= best - epsilon].sort_values(
        ["Fit_Time_Sum(s)", "_memory", "Selection_Score", "Model"], ascending=[True, True, False, True],
        kind="mergesort")
    chosen = near["Model"].head(int(top_k)).tolist()
    if len(chosen) < top_k:
        rest = valid[~valid["Model"].isin(chosen)].sort_values(
            ["Selection_Score", "Fit_Time_Sum(s)", "_memory", "Model"], ascending=[False, True, True, True],
            kind="mergesort")
        chosen += rest["Model"].head(int(top_k) - len(chosen)).tolist()
    return chosen


def fit_and_test(name, X_train, y_train, X_test, y_test, *, classes=None, params=None, context=None,
                 oversample=False, seed=SEED):
    """Dış eğitime fit, dış testte bir kez değerlendirme."""
    with measure() as usage:
        pipe = build_pipeline(name, params, context, oversample, seed)
        started = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_time = time.perf_counter() - started
        prediction = pipe.predict(X_test)
        train_f1 = f1_score(y_train, pipe.predict(X_train), average="weighted", zero_division=0)
    result = {"Model": name, **{"Test_" + k: v for k, v in classification_metrics(y_test, prediction).items()},
              "Train_F1_Weighted": float(train_f1), "Fit_Time(s)": fit_time, "CPU(s)": usage["cpu_sec"],
              "Peak_RSS_MB": usage["peak_rss_mb"], "Incremental_Peak_MB": usage["incremental_peak_mb"]}
    if classes is not None:
        result.update(per_class_metrics(y_test, prediction, classes))
    return pipe, result, prediction


def paired_statistics(baseline, candidate, n_bootstrap=5000, seed=SEED):
    """Eşleştirilmiş fark: ortalama, bootstrap %95 GA ve Wilcoxon işaretli sıra testi."""
    baseline, candidate = np.asarray(baseline, float), np.asarray(candidate, float)
    diff = candidate - baseline
    n = len(diff)
    out = {"n": n, "mean_diff": float(diff.mean()) if n else None, "ci_low": None, "ci_high": None,
           "wilcoxon_p": None, "wins": int((diff > 1e-12).sum()), "losses": int((diff < -1e-12).sum()),
           "ties": int((np.abs(diff) <= 1e-12).sum())}
    if n >= 2:
        rng = np.random.default_rng(seed)
        means = diff[rng.integers(0, n, size=(n_bootstrap, n))].mean(axis=1)
        out["ci_low"], out["ci_high"] = (float(v) for v in np.percentile(means, [2.5, 97.5]))
    if n >= 5 and np.any(np.abs(diff) > 1e-12):
        from scipy.stats import wilcoxon
        out["wilcoxon_p"] = float(wilcoxon(diff, zero_method="zsplit").pvalue)
    return out
