"""Sınıf dengesizliğine duyarlı model seçimi: sınıf ağırlığı ve karar eşiği seçimi.

Bölüm 4.19 ve 4.20'de dengesiz veride macro F1 kaybının iki kaynağı görüldü: artırma modelleri, MLP, KNN ve Naive Bayes
sınıf ağırlığı olmadan eğitiliyor ve ikili sınıfta karar 0.5 eşiğinde veriliyor. Bu modül iki müdahaleyi tanımlar:

1. Sınıf ağırlığı (tüm modeller): Her model sınıfları eşit ağırlıkta görecek şekilde eğitilir. Kayıttaki yerleşik
   `class_weight="balanced"` modellere (LR, SVM, karar ağacı, RF, ET) dokunulmaz. Örnek ağırlığı kabul edenlere
   dengeli örnek ağırlığı verilir. Kabul etmeyenlerde (KNN) ve MLP'de, sürümden bağımsız olsun diye, eğitim katında
   rastgele aşırı örnekleme yapılır.
2. Eşik seçimi (ikili sınıf): Karar eşiği, iç doğrulamanın kat dışı olasılıklarında macro F1'i en yüksek yapan değer
   olarak seçilir. İç doğrulama skoru çapraz uydurmayla hesaplanır: her katın eşiği yalnızca diğer katların kat dışı
   olasılıklarından seçilir, o katın etiketleri eşik seçiminde kullanılmaz. Final model için eşik tüm kat dışı
   olasılıklardan seçilir.

Ön kayıtlarda kilitlenen dosyalar (evaluation.py, models.py, preprocessing.py vb.) değiştirilmez; yalnızca içe aktarılır.
"""
import inspect

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from . import config
from .models import build_estimator, build_pipeline
from .preprocessing import OversampledClassifier, TabularPreprocessor

SEED = config.RANDOM_STATE
NATIVE, WEIGHT, OVERSAMPLE = "yerleşik", "örnek ağırlığı", "aşırı örnekleme"
# Açık tablo: yöntem kütüphane sürümüne göre değişmesin.
BALANCING = {"XGBoost": WEIGHT, "LightGBM": WEIGHT, "CatBoost": WEIGHT, "GradientBoosting": WEIGHT,
             "AdaBoost": WEIGHT, "GaussianNB": WEIGHT, "MLP": OVERSAMPLE, "KNN": OVERSAMPLE}
THRESHOLD_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)


# ----------------------------------------------------------------------------- sınıf ağırlığı
def balancing_method(name, estimator=None):
    """Modelin dengeleme biçimi: yerleşik, örnek ağırlığı ya da aşırı örnekleme."""
    estimator = estimator if estimator is not None else build_estimator(name)
    if getattr(estimator, "class_weight", None) == "balanced":
        return NATIVE
    if name in BALANCING:
        return BALANCING[name]
    try:
        if "sample_weight" in inspect.signature(estimator.fit).parameters:
            return WEIGHT
    except (TypeError, ValueError):
        pass
    return OVERSAMPLE


class SampleWeightedClassifier(ClassifierMixin, BaseEstimator):
    """Eğitimde sınıfları eşit ağırlıklandıran sarmalayıcı (compute_sample_weight('balanced'))."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        y = np.asarray(y)
        weights = compute_sample_weight("balanced", y)
        self.estimator_ = clone(self.estimator).fit(X, y, sample_weight=weights)
        self.classes_ = getattr(self.estimator_, "classes_", np.unique(y))
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def build_balanced_pipeline(name, params=None, context=None, random_state=SEED):
    """Tüm modellerde sınıf dengelemeli Pipeline. Döner: (pipeline, dengeleme biçimi)."""
    estimator = build_estimator(name, params, context)
    method = balancing_method(name, estimator)
    if method == WEIGHT:
        estimator = SampleWeightedClassifier(estimator)
    elif method == OVERSAMPLE:
        estimator = OversampledClassifier(estimator, random_state=random_state)
    return Pipeline([("prep", TabularPreprocessor()), ("model", estimator)]), method


def build_pipeline_for(name, balanced, random_state=SEED):
    """Kayıttaki (mevcut) ya da tüm modellerde dengelemeli Pipeline."""
    if balanced:
        return build_balanced_pipeline(name, random_state=random_state)[0]
    return build_pipeline(name, None, None, False, random_state)


# ----------------------------------------------------------------------------- eşik seçimi
def macro_f1_curve(truth, probability, thresholds=THRESHOLD_GRID):
    """İkili sınıfta her eşik için macro F1 (pozitif ve negatif sınıf F1'lerinin ortalaması)."""
    truth = np.asarray(truth).astype(bool)
    probability = np.asarray(probability, float)
    thresholds = np.asarray(thresholds, float)
    decision = probability[None, :] >= thresholds[:, None]
    tp = (decision & truth).sum(axis=1)
    fp = (decision & ~truth).sum(axis=1)
    fn = (~decision & truth).sum(axis=1)
    tn = (~decision & ~truth).sum(axis=1)

    def f1(a, b, c):
        denominator = 2 * a + b + c
        return np.divide(2 * a, denominator, out=np.zeros(len(a), float), where=denominator > 0)

    return (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2


def best_threshold(truth, probability, thresholds=THRESHOLD_GRID):
    """Macro F1'i en yüksek yapan eşik; eşitlikte 0.5'e en yakın olan seçilir. Döner: (eşik, macro F1)."""
    thresholds = np.asarray(thresholds, float)
    curve = macro_f1_curve(truth, probability, thresholds)
    best = curve.max()
    tied = np.flatnonzero(curve >= best - 1e-12)
    pick = tied[np.argmin(np.abs(thresholds[tied] - 0.5))]
    return float(thresholds[pick]), float(curve[pick])


def apply_threshold(probability, threshold, positive, negative):
    """Pozitif sınıf olasılığı eşiği geçerse pozitif, değilse negatif etiket."""
    return np.where(np.asarray(probability, float) >= float(threshold), int(positive), int(negative))


def crossfit_thresholds(truth, probability, fold_of, thresholds=THRESHOLD_GRID):
    """Her kat için eşik yalnızca diğer katların kat dışı olasılıklarından seçilir.

    truth, probability, fold_of: aynı uzunlukta (bir tekrarın kat dışı tahminleri). Döner: {kat: eşik}.
    """
    truth, probability, fold_of = np.asarray(truth), np.asarray(probability, float), np.asarray(fold_of)
    out = {}
    for fold in np.unique(fold_of[fold_of >= 0]):
        others = (fold_of >= 0) & (fold_of != fold)
        out[int(fold)] = best_threshold(truth[others], probability[others], thresholds)[0]
    return out


class ThresholdClassifier(ClassifierMixin, BaseEstimator):
    """Eğitilmiş ikili sınıflandırıcıya sabit karar eşiği uygulayan sarmalayıcı (final model için)."""

    def __init__(self, estimator, threshold=0.5, positive=1):
        self.estimator = estimator
        self.threshold = threshold
        self.positive = positive

    def fit(self, X, y):
        self.estimator_ = self.estimator.fit(X, y)
        self.classes_ = np.asarray(self.estimator_.classes_)
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        labels = [int(c) for c in self.classes_]
        if len(labels) != 2:
            return self.estimator_.predict(X)
        positive = int(self.positive)
        negative = labels[1 - labels.index(positive)]
        probability = self.predict_proba(X)[:, labels.index(positive)]
        return apply_threshold(probability, self.threshold, positive, negative)
