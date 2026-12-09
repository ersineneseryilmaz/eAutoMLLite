import warnings

import numpy as np
import pandas as pd
import pytest

from eautomllite import neural_meta
from eautomllite.data import prepare_frame, remove_duplicate_columns
from eautomllite.evaluation import (evaluate_models_cv, fit_and_test, make_task, outer_split, paired_statistics,
                                    select_shortlist)
from eautomllite.models import REGISTRY, build_estimator, sample_optuna, sample_random, standard_models
from eautomllite.preprocessing import OversampledClassifier, TabularPreprocessor

warnings.filterwarnings("ignore")


def synthetic(n=240, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    age, thal, old = rng.normal(55, 9, n), rng.normal(150, 20, n), np.abs(rng.normal(1, 1, n))
    sex = rng.integers(0, 2, n)
    logit = 0.05 * (age - 55) - 0.03 * (thal - 150) + 0.8 * old + 0.5 * sex - 1 + shift
    frame = pd.DataFrame({"patient_id": np.arange(n), "age": age, "sex": sex, "thalach": thal, "oldpeak": old,
                          "smoker": rng.choice(["yes", "no", "?"], n),
                          "target": (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)})
    frame.loc[rng.random(n) < 0.05, "thalach"] = np.nan
    return frame


# ------------------------------- MAML türevleri -------------------------------
def test_hvp_matches_finite_difference():
    assert neural_meta.check_hvp() < 1e-5


def test_maml_meta_gradient_matches_finite_difference():
    rng = np.random.default_rng(1)
    params = neural_meta.init_params(3, 4, 2, seed=1)
    Xs, ys = rng.normal(size=(10, 3)), rng.integers(0, 2, 10)
    Xq, yq = rng.normal(size=(8, 3)), rng.integers(0, 2, 8)
    episode = (Xs, ys, Xq, yq)

    def objective(theta):
        adapted, _ = neural_meta.adapt(theta, Xs, ys, 0.1, 3, np.random.default_rng(7), batch_size=4)
        return neural_meta.loss_grad(adapted, Xq, yq)[0]

    _, gradient = neural_meta.episode_gradient(params, episode, "MAML", 0.1, 3, seed=7, batch_size=4)
    direction = [rng.normal(size=p.shape) for p in params]
    eps = 1e-6
    numeric = (objective([p + eps * d for p, d in zip(params, direction)])
               - objective([p - eps * d for p, d in zip(params, direction)])) / (2 * eps)
    analytic = sum(float((g * d).sum()) for g, d in zip(gradient, direction))
    assert abs(numeric - analytic) / max(abs(numeric), 1e-9) < 1e-4


# ------------------------------- Veri temizliği -------------------------------
def test_target_is_never_removed_as_id():
    frame = pd.DataFrame({"record_no": [0, 1] * 10, "age": np.arange(20)})
    cleaned, report = prepare_frame(frame, "record_no")
    assert "record_no" in cleaned.columns


def test_duplicate_columns_require_identical_content():
    frame = pd.DataFrame([[1, 1, 5], [2, 2, 6]], columns=["a", "a.1", "b"])
    frame["b.1"] = [7, 8]  # farklı içerik: korunmalı
    cleaned, removed = remove_duplicate_columns(frame)
    assert removed == ["a.1"] and "b.1" in cleaned.columns


def test_clinical_names_not_mistaken_for_ids():
    frame = synthetic()
    frame["thyroid"] = np.arange(len(frame))
    cleaned, report = prepare_frame(frame, "target")
    assert "thyroid" in cleaned.columns and "patient_id" not in cleaned.columns


# ------------------------------- Önişleme sızıntısı -------------------------------
def test_preprocessor_uses_training_statistics_only():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan], "c": ["a", "b", "a", None]})
    test = pd.DataFrame({"x": [100.0, 200.0], "c": ["zzz", "a"]})
    prep = TabularPreprocessor().fit(train)
    scaler = prep.column_transformer_.named_transformers_["num"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(np.mean([1, 2, 3, 2]))  # medyan=2 ile doldurulmuş eğitim
    out = prep.transform(test)
    assert list(out.columns) == prep.feature_names_out_
    assert out.filter(like="c_").iloc[0].sum() == 0  # görülmemiş kategori: tüm one-hot sütunlar 0
    assert set(prep.feature_origin_.values()) == {"x", "c"}


def test_oversampling_only_affects_training():
    X = pd.DataFrame({"x": np.r_[np.zeros(18), np.ones(2)]})
    y = np.r_[np.zeros(18, int), np.ones(2, int)]
    model = OversampledClassifier(build_estimator("LogisticRegression")).fit(X, y)
    assert len(model.predict(X)) == len(X)


# ------------------------------- HPO uzayları -------------------------------
@pytest.mark.parametrize("name", [n for n in standard_models() if REGISTRY[n].hpo_space])
def test_hpo_space_builds_with_both_samplers(name):
    space = REGISTRY[name].hpo_space
    build_estimator(name, sample_random(space, np.random.default_rng(0)))
    optuna = pytest.importorskip("optuna")
    trial = optuna.create_study().ask()
    build_estimator(name, sample_optuna(space, trial))


# ------------------------------- CV ve seçim -------------------------------
def test_cv_loop_and_tie_break():
    task = make_task(synthetic(), "unit", "target")
    table, splits = evaluate_models_cv(task.X, task.y, ["LogisticRegression", "GaussianNB"], n_repeats=1)
    assert len(splits) == 5 and table["Error"].eq("").all()
    table.loc[:, "Selection_Score"] = [0.800, 0.797]
    table.loc[:, "Fit_Time_Sum(s)"] = [2.0, 1.0]
    assert select_shortlist(table, 2)[0] == "GaussianNB"  # ±0.005 içinde daha hızlı olan önce


def test_paired_statistics():
    stats = paired_statistics([0.7, 0.7, 0.7, 0.7, 0.7], [0.8, 0.75, 0.72, 0.71, 0.9])
    assert stats["wins"] == 5 and stats["ci_low"] > 0 and stats["wilcoxon_p"] is not None


# ------------------------------- Neural sızıntı koruması -------------------------------
def test_neural_meta_refuses_source_as_target():
    from eautomllite.workspace import Workspace
    workspace = Workspace("user:test")
    for i, name in enumerate(["srcA", "srcB", "tgt"]):
        frame, report = prepare_frame(synthetic(seed=i, shift=0.2 * i), "target")
        workspace.save_dataset(frame, name, "target")
    neural_meta.train_initializations(workspace, ["srcA", "srcB"], "tgt", ["Reptile"], True, iterations=3)
    raw_target, _ = workspace.load_dataset("tgt")
    raw_source, _ = workspace.load_dataset("srcA")
    target_context = neural_meta.make_context("user:test", make_task(raw_target, "tgt", "target"))
    source_context = neural_meta.make_context("user:test", make_task(raw_source, "srcA", "target"))
    assert "MLP_Reptile" in neural_meta.compatible_models(target_context)
    assert "MLP_Reptile" not in neural_meta.compatible_models(source_context)
    with pytest.raises(ValueError):
        model = neural_meta.MetaMLPClassifier("Reptile", context=source_context)
        task = make_task(raw_source, "srcA", "target")
        prep = TabularPreprocessor().fit(task.X)
        model.fit(prep.transform(task.X), task.y)


def test_special_character_column_names_work_with_lightgbm():
    pytest.importorskip("lightgbm")
    frame = synthetic().rename(columns={"age": "Age [years]", "thalach": "MDVP:Fo(Hz)"})
    task = make_task(frame, "names", "target")
    table, _ = evaluate_models_cv(task.X, task.y, ["LightGBM"], n_repeats=1)
    assert table["Error"].iloc[0] == ""


def test_landmarks_and_profile_modes():
    from eautomllite import meta
    from eautomllite.data import dataset_profile
    from eautomllite.landmarks import LANDMARKERS, compute_landmarks
    task = make_task(synthetic(), "lm", "target")
    marks = compute_landmarks(task.X, task.y)
    assert set(marks) == set(LANDMARKERS) and all(0 <= v <= 1 for v in marks.values())
    profile = dataset_profile(task.frame, "target", "lm", task.key)
    assert meta.profile_vector(profile, "landmark") is None
    profile["landmarks"] = marks
    assert len(meta.profile_vector(profile, "both")) == len(profile["vector"]) + len(marks)


# ------------------------------- Klinik ölçütler -------------------------------
def test_clinical_metrics_binary():
    from eautomllite.clinical import clinical_metrics, clinical_table, positive_class
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 0, 0, 1])
    y_pred = np.array([0, 0, 1, 0, 1, 1, 0, 0, 0, 1])
    prob = np.array([0.1, 0.2, 0.6, 0.3, 0.8, 0.7, 0.4, 0.2, 0.1, 0.9])
    m = clinical_metrics(y_true, y_pred, 1, prob)
    assert m["Sensitivity"] == pytest.approx(3 / 4) and m["Specificity"] == pytest.approx(5 / 6)
    assert m["PPV"] == pytest.approx(3 / 4) and m["NPV"] == pytest.approx(5 / 6)
    assert 0 < m["PR_AUC"] <= 1 and m["Brier"] == pytest.approx(np.mean((prob - y_true) ** 2))
    assert m["Calibration_In_The_Large"] == pytest.approx(prob.mean() - y_true.mean())
    assert np.isfinite(m["Calibration_Slope"])
    no_prob = clinical_metrics(y_true, y_pred, 1)
    assert np.isnan(no_prob["PR_AUC"]) and no_prob["Sensitivity"] == pytest.approx(3 / 4)
    assert positive_class(y_true, ["sağlıklı", "hasta"])[0] == 1  # risk sınıfı yoksa azınlık sınıfı
    assert positive_class(y_true, ["sağlıklı", "hasta"], "sağlıklı")[0] == 0  # risk sınıfı öncelikli
    table = clinical_table(m, "hasta", "azınlık sınıfı")
    assert list(table.columns) == ["Ölçüt", "Değer", "Ne anlatır"] and len(table) == 9


def test_clinical_columns_from_fitted_pipeline():
    from eautomllite.clinical import clinical_columns
    task = make_task(synthetic(), "clin", "target")
    train, test = outer_split(task)
    pipe, _, prediction = fit_and_test("LogisticRegression", task.X.iloc[train], task.y[train], task.X.iloc[test],
                                       task.y[test])
    result = clinical_columns(pipe, task.X.iloc[test], task.y[test], prediction, 1)
    for key in ("Test_Sensitivity", "Test_Specificity", "Test_PR_AUC", "Test_Brier", "Test_Calibration_Slope"):
        assert key in result and np.isfinite(result[key])


# ------------------------------- Havuzlanmış ön eğitim -------------------------------
def test_pooled_pretraining_option():
    from eautomllite.workspace import Workspace
    workspace = Workspace("user:pooled")
    for i, name in enumerate(["srcA", "srcB", "tgt"]):
        frame, report = prepare_frame(synthetic(seed=10 + i, shift=0.2 * i), "target")
        workspace.save_dataset(frame, name, "target")
    from eautomllite import neural_pooled
    message, costs, trace = neural_pooled.train_selected(workspace, ["srcA", "srcB"], "tgt", ["Pooled"], True,
                                                         iterations=4)
    assert "Pooled" in set(costs["Yöntem"]) and len(trace) == 4
    raw_target, _ = workspace.load_dataset("tgt")
    raw_source, _ = workspace.load_dataset("srcA")
    target_task = make_task(raw_target, "tgt", "target")
    target_context = neural_meta.make_context("user:pooled", target_task)
    source_context = neural_meta.make_context("user:pooled", make_task(raw_source, "srcA", "target"))
    spec = REGISTRY["MLP_Pooled"]
    assert spec.context_check(target_context)
    assert not spec.context_check(source_context)  # kaynak veri kümesi hedef olamaz
    assert "MLP_Pooled" in neural_pooled.available_names("user:pooled")
    prep = TabularPreprocessor().fit(target_task.X)
    model = spec.factory(None, target_context).fit(prep.transform(target_task.X), target_task.y)
    proba = model.predict_proba(prep.transform(target_task.X))
    assert proba.shape == (len(target_task.y), 2) and np.allclose(proba.sum(axis=1), 1)
