"""Landmarker meta-öznitelikleri (Pfahringer vd., 2000).

Basit ve hızlı öğrenicilerin küçük bir örneklemdeki dengeli doğruluğu, veri kümesinin "hangi tür
modele uygun" olduğunu özetler. Yalnızca verilen (dış eğitim) bölüm kullanılır; her öğrenici
önişlemeyle birlikte Pipeline içinde, 3 katlı tabakalı CV ile değerlendirilir.
"""
import warnings

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config
from .preprocessing import TabularPreprocessor

LANDMARKERS = {
    "lm_stump": lambda: DecisionTreeClassifier(max_depth=1, random_state=config.RANDOM_STATE),
    "lm_tree3": lambda: DecisionTreeClassifier(max_depth=3, random_state=config.RANDOM_STATE),
    "lm_1nn": lambda: KNeighborsClassifier(n_neighbors=1),
    "lm_nb": lambda: GaussianNB(),
    "lm_lda": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
}


def compute_landmarks(X, y, max_rows=500, seed=config.RANDOM_STATE):
    """X: ham öznitelik DataFrame'i (dış eğitim), y: kodlanmış etiketler. Dönüş: {ad: dengeli doğruluk}."""
    y = np.asarray(y)
    if len(y) > max_rows:
        positions, _ = train_test_split(np.arange(len(y)), train_size=max_rows, stratify=y, random_state=seed)
        X, y = X.iloc[np.sort(positions)], y[np.sort(positions)]
    _, counts = np.unique(y, return_counts=True)
    folds = int(min(3, counts.min()))
    out = {}
    for name, factory in LANDMARKERS.items():
        if folds < 2:
            out[name] = float("nan")
            continue
        pipe = Pipeline([("prep", TabularPreprocessor()), ("model", factory())])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                scores = cross_val_score(pipe, X, y, scoring="balanced_accuracy",
                                         cv=StratifiedKFold(folds, shuffle=True, random_state=seed))
                out[name] = float(np.mean(scores))
            except Exception:  # noqa: BLE001
                out[name] = float("nan")
    return out
