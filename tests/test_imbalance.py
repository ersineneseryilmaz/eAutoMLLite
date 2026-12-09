import json
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from eautomllite.imbalance import (NATIVE, OVERSAMPLE, WEIGHT, ThresholdClassifier, balancing_method, best_threshold,
                                   build_balanced_pipeline, build_pipeline_for, crossfit_thresholds, macro_f1_curve)
from eautomllite.models import build_pipeline

warnings.filterwarnings("ignore")


def imbalanced(n=1200, share=0.08, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    logit = 1.6 * X[:, 0] - 1.2 * X[:, 1] + 0.6 * X[:, 2]
    shift = np.quantile(logit, 1 - share)
    y = (logit + rng.normal(scale=0.8, size=n) > shift).astype(int)
    frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    frame["grup"] = rng.choice(["a", "b", "c"], n)
    frame["target"] = y
    return frame


def test_balancing_methods_follow_table():
    assert balancing_method("LogisticRegression") == NATIVE
    assert balancing_method("RandomForest") == NATIVE
    assert balancing_method("GradientBoosting") == WEIGHT
    assert balancing_method("GaussianNB") == WEIGHT
    assert balancing_method("KNN") == OVERSAMPLE
    assert balancing_method("MLP") == OVERSAMPLE


def test_balanced_pipeline_raises_minority_recall():
    frame = imbalanced()
    X, y = frame.drop(columns="target"), frame["target"].to_numpy()
    plain = build_pipeline("GradientBoosting").fit(X.iloc[:900], y[:900])
    balanced, method = build_balanced_pipeline("GradientBoosting")
    balanced.fit(X.iloc[:900], y[:900])
    assert method == WEIGHT
    recall = lambda p: ((p.predict(X.iloc[900:]) == 1) & (y[900:] == 1)).sum() / max(1, (y[900:] == 1).sum())
    assert recall(balanced) >= recall(plain)
    # yerleşik dengeli modeller iki kümede aynı Pipeline'dır
    a, b = build_pipeline_for("RandomForest", True), build_pipeline_for("RandomForest", False)
    assert a.get_params()["model"].get_params() == b.get_params()["model"].get_params()


def test_best_threshold_and_tie_rule():
    truth = np.array([0, 0, 0, 1, 1])
    prob = np.array([0.1, 0.2, 0.3, 0.35, 0.9])
    t, score = best_threshold(truth, prob)
    assert 0.3 < t <= 0.35 and score == pytest.approx(1.0)
    # olasılıklar yalnız 0/1 ise tüm eşikler eşittir: 0.5 seçilir
    assert best_threshold(np.array([0, 1, 1, 0]), np.array([0.0, 1.0, 1.0, 0.0]))[0] == pytest.approx(0.5)
    from sklearn.metrics import f1_score
    for t in (0.15, 0.32, 0.5, 0.95):
        expected = f1_score(truth, (prob >= t).astype(int), average="macro", zero_division=0)
        assert macro_f1_curve(truth, prob, [t])[0] == pytest.approx(expected)


def test_crossfit_threshold_ignores_own_fold_labels():
    rng = np.random.default_rng(3)
    truth = (rng.random(500) < 0.15).astype(int)
    prob = np.clip(0.3 * truth + rng.random(500) * 0.6, 0, 1)
    folds = np.arange(500) % 5
    before = crossfit_thresholds(truth, prob, folds)
    flipped = truth.copy()
    flipped[folds == 2] = 1 - flipped[folds == 2]
    after = crossfit_thresholds(flipped, prob, folds)
    assert before[2] == after[2]


def test_threshold_classifier_predicts_with_threshold():
    frame = imbalanced(seed=1)
    X, y = frame.drop(columns="target"), frame["target"].to_numpy()
    low = ThresholdClassifier(build_pipeline("LogisticRegression"), threshold=0.05, positive=1).fit(X, y)
    high = ThresholdClassifier(build_pipeline("LogisticRegression"), threshold=0.95, positive=1).fit(X, y)
    assert low.predict(X).sum() > high.predict(X).sum()


def test_runner_and_analysis_on_synthetic_data(tmp_path):
    from benchmark import dengesizlik as d
    data = tmp_path / "veri"
    data.mkdir()
    reg = {"datasets": {}, "analysis_set": ["sentetik_a", "sentetik_b"]}
    for i, name in enumerate(reg["analysis_set"]):
        imbalanced(n=700, share=0.1, seed=10 + i).to_csv(data / f"{name}.csv", index=False)
        reg["datasets"][name] = {"target": "target", "family": name}
    (data / "registry.json").write_text(json.dumps(reg), encoding="utf-8")
    args = SimpleNamespace(data_dirs=[str(data)], datasets=None, all_datasets=False, seeds=[0, 1],
                           models=["LogisticRegression", "GaussianNB", "DecisionTree", "GradientBoosting",
                                   "RandomForest", "ExtraTrees"],
                           max_rows=0, test_size=0.2, cv_splits=3, cv_repeats=1, out_dir=str(tmp_path / "out"),
                           analysis_dir=str(tmp_path / "analiz"), sources="yok", big_sources="yok",
                           reference_dirs=[], verbose=False)
    d.run(args)
    raw = json.loads((tmp_path / "out" / "raw" / "sentetik_a__seed0.json").read_text(encoding="utf-8"))
    weighted = raw["fitsets"]["agirlikli"]
    assert weighted["balancing"]["GaussianNB"] == WEIGHT and weighted["balancing"]["RandomForest"] == NATIVE
    tuned = {r["Model"]: r for r in weighted["cv"]["100"]["tuned"]}
    assert all(0 < tuned[m]["Threshold"] < 1 for m in tuned)
    d.analyze(args)
    summary = pd.read_csv(tmp_path / "analiz" / "ozet.csv")
    assert set(summary.variant) == set(d.VARIANTS)
    assert set(summary.condition) == {d.FULL, d.SCOUT, d.HAND25, d.HAND100}
    assert (tmp_path / "analiz" / "dengesizlik_rapor.md").exists()
