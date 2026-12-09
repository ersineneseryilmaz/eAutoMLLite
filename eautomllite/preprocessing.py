"""scikit-learn uyumlu önişleme ve dengeleme bileşenleri.

`TabularPreprocessor` bir Pipeline adımıdır; CV/HPO/permutation importance
sırasında yalnızca ilgili eğitim katına fit edilir. Böylece kat içi sızıntı
yapısal olarak engellenir.

- Sayısal sütunlar: medyan doldurma + standartlaştırma
- Düşük kardinaliteli kategorik sütunlar: one-hot (ordinal sıra varsayımı yok)
- Yüksek kardinaliteli kategorik sütunlar: ordinal kod + standartlaştırma
"""
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config
from .data import is_numeric_like


def _as_frame(X):
    if isinstance(X, pd.DataFrame):
        frame = X.copy()
        frame.columns = [str(c) for c in frame.columns]
        return frame
    array = np.asarray(X)
    return pd.DataFrame(array, columns=[str(i) for i in range(array.shape[1])])


class TabularPreprocessor(TransformerMixin, BaseEstimator):
    def __init__(self, onehot_max_categories=config.ONEHOT_MAX_CATEGORIES):
        self.onehot_max_categories = onehot_max_categories

    def _coerce(self, frame):
        frame = frame.copy()
        for column in self.numeric_columns_:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
        for column in self.onehot_columns_ + self.ordinal_columns_:
            values = frame[column].astype(object)
            missing = values.isna()
            values = values.astype(str).astype(object)
            values[missing] = np.nan
            frame[column] = values
        return frame

    def fit(self, X, y=None):
        frame = _as_frame(X)
        self.input_columns_ = list(frame.columns)
        numeric, onehot, ordinal = [], [], []
        for column in frame.columns:
            series = frame[column]
            if pd.api.types.is_bool_dtype(series):
                onehot.append(column)
            elif is_numeric_like(series):
                numeric.append(column)
            elif series.nunique(dropna=True) <= self.onehot_max_categories:
                onehot.append(column)
            else:
                ordinal.append(column)
        self.numeric_columns_, self.onehot_columns_, self.ordinal_columns_ = numeric, onehot, ordinal
        constant = SimpleImputer(strategy="constant", fill_value="MISSING")
        transformers = []
        if numeric:
            transformers.append(("num", Pipeline([
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler())]), numeric))
        if onehot:
            transformers.append(("cat", Pipeline([
                ("impute", clone(constant)),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), onehot))
        if ordinal:
            transformers.append(("ord", Pipeline([
                ("impute", clone(constant)),
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                ("scale", StandardScaler())]), ordinal))
        if not transformers:
            raise ValueError("Önişleme için en az bir öznitelik gerekir.")
        coerced = self._coerce(frame)
        try:
            transformer = ColumnTransformer(transformers, verbose_feature_names_out=False).fit(coerced)
        except ValueError:  # one-hot adı başka bir sütun adıyla çakışırsa önekli adlar kullanılır
            transformer = ColumnTransformer(transformers).fit(coerced)
        self.column_transformer_ = transformer
        # LightGBM gibi kütüphaneler [ ] : , " gibi karakterli sütun adlarını reddeder;
        # çıktı adları güvenli hale getirilir (kaynak sütun eşlemesi feature_origin_ ile korunur).
        self.feature_names_out_ = _safe_unique_names(transformer.get_feature_names_out())
        origins = []
        for name, step, columns in transformer.transformers_:
            if name == "remainder":
                continue
            if name == "cat":
                encoder = step.named_steps["onehot"]
                for column, categories in zip(columns, encoder.categories_):
                    origins.extend([column] * len(categories))
            else:
                origins.extend(columns)
        if len(origins) != len(self.feature_names_out_):
            raise RuntimeError("Önişleme çıktı/kaynak sütun eşlemesi tutarsız.")
        self.feature_origin_ = dict(zip(self.feature_names_out_, origins))
        self.n_features_in_ = len(self.input_columns_)
        return self

    def transform(self, X):
        frame = _as_frame(X)
        for column in self.input_columns_:
            if column not in frame.columns:
                frame[column] = np.nan
        frame = frame[self.input_columns_]
        values = self.column_transformer_.transform(self._coerce(frame))
        return pd.DataFrame(np.asarray(values, dtype=float), columns=self.feature_names_out_, index=frame.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


def _safe_unique_names(names):
    out, seen = [], set()
    for name in names:
        base = re.sub(r"[^\w]+", "_", str(name), flags=re.UNICODE).strip("_") or "f"
        candidate, suffix = base, 1
        while candidate in seen:
            suffix += 1
            candidate = f"{base}_{suffix}"
        seen.add(candidate)
        out.append(candidate)
    return out


def random_oversample(X, y, random_state=config.RANDOM_STATE):
    """Azınlık sınıflarını yerine koymalı örnekleyerek çoğunluk sınıf boyutuna çıkarır."""
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    extra = [rng.choice(np.flatnonzero(y == c), size=counts.max() - n, replace=True)
             for c, n in zip(classes, counts) if n < counts.max()]
    order = np.concatenate([np.arange(len(y))] + extra) if extra else np.arange(len(y))
    if isinstance(X, pd.DataFrame):
        return X.iloc[order].reset_index(drop=True), y[order]
    return np.asarray(X)[order], y[order]


class OversampledClassifier(ClassifierMixin, BaseEstimator):
    """Yalnızca fit sırasında (eğitim katında) dengeleme yapan sarmalayıcı."""

    def __init__(self, estimator, random_state=config.RANDOM_STATE):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        X_res, y_res = random_oversample(X, y, self.random_state)
        self.estimator_ = clone(self.estimator).fit(X_res, y_res)
        self.classes_ = getattr(self.estimator_, "classes_", np.unique(y))
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)
