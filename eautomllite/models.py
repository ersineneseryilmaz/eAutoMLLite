"""Model kaydı, bildirimsel HPO uzayları ve Pipeline üretimi.

Her modelin HPO uzayı tek bir sözlükte tanımlanır; hem Random Search hem
Optuna örnekleyicileri bu tanımdan türetilir:

    ("float", alt, üst, log)   ("int", alt, üst)   ("cat", [seçenekler])
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config
from .preprocessing import OversampledClassifier, TabularPreprocessor

SEED = config.RANDOM_STATE


@dataclass
class ModelSpec:
    name: str
    factory: Callable  # (params: dict, context) -> estimator
    available: Callable[[], bool] = lambda: True
    family: str = "general"
    hpo_space: Optional[dict] = None
    default_ui: bool = True
    experimental: bool = False
    explainable: bool = True
    needs_context: bool = False
    context_check: Optional[Callable] = None
    description: str = ""


REGISTRY = {}


def register(spec):
    REGISTRY[spec.name] = spec
    return spec


def get_spec(name):
    if name not in REGISTRY:
        raise ValueError(f"Bilinmeyen model: {name}")
    return REGISTRY[name]


# ---------------------------------------------------------------------------
# HPO uzayı örnekleyicileri (tek tanımdan iki yöntem)
# ---------------------------------------------------------------------------
def sample_random(space, rng):
    params = {}
    for key, spec in space.items():
        kind = spec[0]
        if kind == "float":
            low, high, log = spec[1], spec[2], len(spec) > 3 and spec[3]
            params[key] = float(np.exp(rng.uniform(np.log(low), np.log(high))) if log else rng.uniform(low, high))
        elif kind == "int":
            params[key] = int(rng.integers(spec[1], spec[2] + 1))
        elif kind == "cat":
            params[key] = spec[1][int(rng.integers(len(spec[1])))]
        else:
            raise ValueError(f"Bilinmeyen HPO parametre tipi: {kind}")
    return params


def sample_optuna(space, trial):
    params = {}
    for key, spec in space.items():
        kind = spec[0]
        if kind == "float":
            params[key] = trial.suggest_float(key, spec[1], spec[2], log=len(spec) > 3 and spec[3])
        elif kind == "int":
            params[key] = trial.suggest_int(key, spec[1], spec[2])
        elif kind == "cat":
            params[key] = trial.suggest_categorical(key, list(spec[1]))
        else:
            raise ValueError(f"Bilinmeyen HPO parametre tipi: {kind}")
    return params


# ---------------------------------------------------------------------------
# Fabrikalar
# ---------------------------------------------------------------------------
def _factory(cls, **defaults):
    def build(params, context=None):
        merged = dict(defaults)
        merged.update(params or {})
        return cls(**merged)
    return build


def _mlp(params, context=None):
    params = dict(params or {})
    if "hidden_units" in params:
        params["hidden_layer_sizes"] = (int(params.pop("hidden_units")),)
    if "lr" in params:
        params["learning_rate_init"] = params.pop("lr")
    params.setdefault("hidden_layer_sizes", (100,))
    return MLPClassifier(max_iter=500, random_state=SEED, **params)


def _xgboost(params, context=None):
    import xgboost as xgb
    merged = {"verbosity": 0, "random_state": SEED, "n_jobs": config.MODEL_THREADS}
    merged.update(params or {})
    return xgb.XGBClassifier(**merged)


def _lightgbm(params, context=None):
    import lightgbm as lgb
    merged = {"verbose": -1, "random_state": SEED, "n_jobs": config.MODEL_THREADS}
    merged.update(params or {})
    return lgb.LGBMClassifier(**merged)


def _catboost(params, context=None):
    from catboost import CatBoostClassifier
    merged = {"verbose": 0, "random_state": SEED, "allow_writing_files": False, "thread_count": config.MODEL_THREADS}
    merged.update(params or {})
    return CatBoostClassifier(**merged)


class TabularCNNClassifier(ClassifierMixin, BaseEstimator):
    """Deneysel 1B CNN; sklearn arayüzü sayesinde diğer modellerle aynı akışı kullanır."""

    def __init__(self, epochs=10, batch_size=32, random_state=SEED):
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y):
        import tensorflow as tf
        from tensorflow.keras import layers, models
        tf.random.set_seed(self.random_state)
        values = np.asarray(X, dtype=float)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        network = models.Sequential([
            layers.Input(shape=(values.shape[1], 1)),
            layers.Conv1D(32, kernel_size=min(3, values.shape[1]), activation="relu"),
            layers.GlobalAveragePooling1D(),
            layers.Dense(64, activation="relu"),
            layers.Dense(len(self.classes_), activation="softmax"),
        ])
        network.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
        network.fit(values[..., None], encoded, epochs=self.epochs, batch_size=self.batch_size, verbose=0)
        self.model_ = network
        return self

    def predict_proba(self, X):
        return self.model_.predict(np.asarray(X, dtype=float)[..., None], verbose=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


TREE_DEPTHS = [None, 5, 8, 10, 15, 20, 30]
for _spec in [
    ModelSpec("XGBoost", _xgboost, lambda: config.XGB_AVAILABLE, "boosting", {
        "n_estimators": ("int", 50, 400), "learning_rate": ("float", 1e-3, 0.3, True),
        "max_depth": ("int", 3, 12), "subsample": ("float", 0.7, 1.0),
        "colsample_bytree": ("float", 0.7, 1.0)}),
    ModelSpec("LightGBM", _lightgbm, lambda: config.LGB_AVAILABLE, "boosting", {
        "n_estimators": ("int", 50, 400), "learning_rate": ("float", 1e-3, 0.3, True),
        "num_leaves": ("int", 8, 256), "max_depth": ("cat", [-1, 3, 5, 8, 10, 15]),
        "min_child_samples": ("int", 5, 50)}),
    ModelSpec("CatBoost", _catboost, lambda: config.CAT_AVAILABLE, "boosting", {
        "iterations": ("int", 50, 400), "learning_rate": ("float", 1e-3, 0.3, True),
        "depth": ("int", 3, 10), "l2_leaf_reg": ("float", 1.0, 10.0, True)}),
    ModelSpec("LogisticRegression",
              _factory(LogisticRegression, max_iter=2000, class_weight="balanced"), family="linear",
              hpo_space={"C": ("float", 1e-3, 100.0, True), "solver": ("cat", ["lbfgs", "newton-cg"])}),
    ModelSpec("SVM", _factory(SVC, probability=True, class_weight="balanced", random_state=SEED),
              family="kernel", hpo_space={
                  "C": ("float", 1e-2, 100.0, True), "kernel": ("cat", ["rbf", "linear", "poly"]),
                  "gamma": ("cat", ["scale", "auto"]), "degree": ("int", 2, 4)}),
    ModelSpec("KNN", _factory(KNeighborsClassifier, n_neighbors=5, weights="distance"), family="instance",
              hpo_space={"n_neighbors": ("int", 3, 25), "weights": ("cat", ["uniform", "distance"]),
                         "p": ("cat", [1, 2])}),
    ModelSpec("DecisionTree", _factory(DecisionTreeClassifier, class_weight="balanced", random_state=SEED),
              family="tree", hpo_space={
                  "criterion": ("cat", ["gini", "entropy", "log_loss"]),
                  "max_depth": ("cat", [None, 3, 5, 8, 10, 15, 20]),
                  "min_samples_split": ("int", 2, 10), "min_samples_leaf": ("int", 1, 5)}),
    ModelSpec("RandomForest", _factory(RandomForestClassifier, n_estimators=200, class_weight="balanced",
                                       n_jobs=-1, random_state=SEED), family="bagging", hpo_space={
        "n_estimators": ("int", 100, 500), "max_depth": ("cat", TREE_DEPTHS),
        "min_samples_split": ("int", 2, 10), "min_samples_leaf": ("int", 1, 4),
        "max_features": ("cat", ["sqrt", "log2", None])}),
    ModelSpec("ExtraTrees", _factory(ExtraTreesClassifier, n_estimators=300, class_weight="balanced",
                                     n_jobs=-1, random_state=SEED), family="bagging", hpo_space={
        "n_estimators": ("int", 100, 500), "max_depth": ("cat", TREE_DEPTHS),
        "min_samples_split": ("int", 2, 10), "min_samples_leaf": ("int", 1, 4),
        "max_features": ("cat", ["sqrt", "log2", None])}),
    ModelSpec("GradientBoosting", _factory(GradientBoostingClassifier, random_state=SEED), family="boosting",
              hpo_space={"n_estimators": ("int", 50, 300), "learning_rate": ("float", 1e-3, 0.3, True),
                         "max_depth": ("int", 2, 5), "subsample": ("float", 0.7, 1.0)}),
    ModelSpec("AdaBoost", _factory(AdaBoostClassifier, n_estimators=100, learning_rate=0.5, random_state=SEED),
              family="boosting", hpo_space={"n_estimators": ("int", 50, 400),
                                            "learning_rate": ("float", 1e-3, 1.0, True)}),
    ModelSpec("GaussianNB", _factory(GaussianNB), family="bayes",
              hpo_space={"var_smoothing": ("float", 1e-12, 1e-6, True)}),
    ModelSpec("MLP", _mlp, family="neural_network",
              hpo_space={"hidden_units": ("int", 20, 200), "lr": ("float", 1e-4, 1e-1, True),
                         "alpha": ("float", 1e-5, 1e-2, True)}),
    ModelSpec("CNN", lambda params, context=None: TabularCNNClassifier(**(params or {})),
              lambda: config.TF_AVAILABLE, "deep_learning", default_ui=False, experimental=True,
              explainable=False),
]:
    register(_spec)


# ---------------------------------------------------------------------------
# Pipeline ve model listeleri
# ---------------------------------------------------------------------------
def _is_available(spec):
    try:
        return bool(spec.available())
    except Exception:  # noqa: BLE001
        return False


def build_estimator(name, params=None, context=None):
    spec = get_spec(name)
    if not _is_available(spec):
        raise RuntimeError(f"{name} bu ortamda kullanılamıyor (kütüphane eksik olabilir).")
    return spec.factory(dict(params or {}), context)


def build_pipeline(name, params=None, context=None, oversample=False, random_state=SEED):
    estimator = build_estimator(name, params, context)
    if oversample:
        estimator = OversampledClassifier(estimator, random_state=random_state)
    return Pipeline([("prep", TabularPreprocessor()), ("model", estimator)])


def standard_models(include_experimental=None):
    include = config.SHOW_EXPERIMENTAL if include_experimental is None else include_experimental
    return [n for n, s in REGISTRY.items()
            if not s.needs_context and _is_available(s) and (include or not s.experimental)]


def available_models(context=None, include_experimental=None):
    """Bağlam verildiğinde yalnızca o veri kümesine uygun bağlamlı (neural) modelleri ekler."""
    names = standard_models(include_experimental)
    if context is not None:
        names += [n for n, s in REGISTRY.items()
                  if s.needs_context and s.context_check is not None and s.context_check(context)]
    return names


def default_models():
    return [n for n in standard_models() if REGISTRY[n].default_ui]


def hpo_models():
    return [n for n in standard_models() if REGISTRY[n].hpo_space]


def explainable_models():
    return [n for n in standard_models() if REGISTRY[n].explainable]
