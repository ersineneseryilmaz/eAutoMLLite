"""Açıklanabilirlik: SHAP / permutation önemi, LIME, SHAP-LIME karşılaştırması, uzman füzyonu.

Önemler dönüştürülmüş öznitelikler (ör. one-hot) için hesaplanır ve kaynak
sütuna toplanarak raporlanır. Top-K seçimi yalnızca dış eğitim verisiyle yapılır.
"""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config
from .preprocessing import OversampledClassifier

TREE_HINTS = ("forest", "tree", "xgb", "lgbm", "catboost", "gradientboosting")


def pipeline_parts(pipe):
    model = pipe.named_steps["model"]
    if isinstance(model, OversampledClassifier):
        model = model.estimator_
    return pipe.named_steps["prep"], model


def _shap_array_to_importance(values, n_features):
    """SHAP çıktısını (liste, 2B veya 3B) özellik başına ortalama |değer| vektörüne indirger."""
    if hasattr(values, "values"):
        values = values.values
    if isinstance(values, list):
        return np.mean(np.vstack([_shap_array_to_importance(v, n_features) for v in values]), axis=0)
    array = np.asarray(values, dtype=float)
    axes = [i for i, size in enumerate(array.shape) if size == n_features]
    if not axes:
        raise ValueError(f"SHAP çıktısında öznitelik ekseni bulunamadı: {array.shape}")
    feature_axis = 1 if array.ndim >= 2 and array.shape[1] == n_features else axes[-1]
    importance = np.nanmean(np.abs(array), axis=tuple(i for i in range(array.ndim) if i != feature_axis))
    return np.nan_to_num(np.asarray(importance).reshape(-1))


def shap_importance_transformed(pipe, X, seed=config.RANDOM_STATE, max_samples=120):
    import shap
    prep, model = pipeline_parts(pipe)
    transformed = prep.transform(X)
    is_tree = hasattr(model, "feature_importances_") or any(h in type(model).__name__.lower() for h in TREE_HINTS)
    if is_tree:
        sample = transformed.sample(min(max_samples, len(transformed)), random_state=seed)
        values = shap.TreeExplainer(model).shap_values(sample)
    else:
        sample = transformed.sample(min(40, len(transformed)), random_state=seed)
        background = shap.sample(transformed, min(50, len(transformed)), random_state=seed)
        predict = model.predict_proba if hasattr(model, "predict_proba") else model.predict
        values = shap.KernelExplainer(predict, background).shap_values(sample, nsamples=200, silent=True)
    return pd.Series(_shap_array_to_importance(values, transformed.shape[1]), index=transformed.columns)


def original_importance(pipe, X, y, seed=config.RANDOM_STATE):
    """Kaynak sütun düzeyinde önem; SHAP başarısızsa permutation importance (F1 weighted)."""
    note = ""
    if config.SHAP_AVAILABLE:
        try:
            prep, _ = pipeline_parts(pipe)
            transformed = shap_importance_transformed(pipe, X, seed)
            aggregated = transformed.groupby(transformed.index.map(prep.feature_origin_)).sum()
            if float(aggregated.abs().sum()) > 1e-12:
                frame = aggregated.rename("importance").reset_index().rename(columns={"index": "feature"})
                frame["source"] = "SHAP mean(|value|)"
                return frame.sort_values("importance", ascending=False).reset_index(drop=True)
            note = "SHAP değerlerinin tamamı 0"
        except Exception as exc:  # noqa: BLE001
            note = f"SHAP kullanılamadı: {exc}"
            config.logger.info(note)
    sample_size = min(300, len(X))
    rng = np.random.default_rng(seed)
    positions = rng.choice(len(X), size=sample_size, replace=False)
    result = permutation_importance(pipe, X.iloc[positions], np.asarray(y)[positions], n_repeats=5,
                                    random_state=seed, scoring="f1_weighted")
    frame = pd.DataFrame({"feature": list(X.columns), "importance": result.importances_mean})
    frame["source"] = "Permutation importance" + (f" ({note})" if note else "")
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def _feature_from_rule(rule, names):
    for name in sorted(names, key=len, reverse=True):
        if str(name) in str(rule):
            return name
    return str(rule)


def lime_local(pipe, X, index, num_features, class_names, seed=config.RANDOM_STATE):
    from lime.lime_tabular import LimeTabularExplainer
    prep, model = pipeline_parts(pipe)
    transformed = prep.transform(X)
    index = int(max(0, min(int(index), len(transformed) - 1)))
    columns = list(transformed.columns)
    model_classes = [class_names[int(c)] for c in getattr(model, "classes_", range(len(class_names)))]
    explainer = LimeTabularExplainer(transformed.to_numpy(), feature_names=columns, class_names=model_classes,
                                     mode="classification", discretize_continuous=True, random_state=seed)
    explanation = explainer.explain_instance(
        transformed.iloc[index].to_numpy(),
        lambda values: model.predict_proba(pd.DataFrame(values, columns=columns)),
        num_features=max(1, min(int(num_features), len(columns))))
    rows = []
    for rule, weight in explanation.as_list():
        transformed_name = _feature_from_rule(rule, columns)
        rows.append({"feature_rule": rule, "feature": prep.feature_origin_.get(transformed_name, transformed_name),
                     "local_weight": float(weight), "abs_weight": float(abs(weight))})
    table = pd.DataFrame(rows).sort_values("abs_weight", ascending=False).reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table, index


def shap_lime_compare(pipe, X, y, top_k, index, class_names, seed=config.RANDOM_STATE):
    global_table = original_importance(pipe, X, y, seed).head(int(top_k))
    lime_table, used = lime_local(pipe, X, index, max(int(top_k) * 2, 10), class_names, seed)
    lime_top = lime_table.drop_duplicates("feature").head(int(top_k))
    global_set, lime_set = set(global_table["feature"]), set(lime_top["feature"])
    overlap = global_set & lime_set
    rows = []
    for feature in sorted(global_set | lime_set):
        g = global_table.index[global_table["feature"] == feature]
        lime_rows = lime_top[lime_top["feature"] == feature]
        rows.append({"feature": feature, "in_both": feature in overlap,
                     "global_rank": int(g[0]) + 1 if len(g) else None,
                     "lime_rank": int(lime_rows.index[0]) + 1 if len(lime_rows) else None,
                     "lime_rule": lime_rows["feature_rule"].iloc[0] if len(lime_rows) else None})
    ratio = len(overlap) / max(min(len(global_set), len(lime_set)), 1)
    text = (f"✅ Global ({global_table['source'].iloc[0]}) – LIME karşılaştırması\nTop-K: {top_k}, "
            f"LIME örnek indeksi (dış eğitim içinde): {used}\nOrtak özellik: {len(overlap)}; örtüşme oranı: "
            f"{ratio:.3f}\nDüşük örtüşme, tekil örnek davranışının genel model davranışından farklılaşabileceğini gösterir.")
    table = pd.DataFrame(rows).sort_values(["in_both", "global_rank"], ascending=[False, True], na_position="last")
    return text, table


def load_expert_scores(path):
    """Beklenen CSV kolonları: feature, expert_score, expert_note (opsiyonel)."""
    frame = pd.read_csv(path)
    for column in ("feature", "expert_score"):
        if column not in frame.columns:
            raise ValueError(f"Uzman skoru dosyasında '{column}' kolonu bulunmalıdır.")
    frame["feature"] = frame["feature"].astype(str).str.strip()
    frame["expert_score"] = pd.to_numeric(frame["expert_score"], errors="coerce").fillna(0.0)
    frame["expert_note"] = frame.get("expert_note", pd.Series("", index=frame.index)).fillna("").astype(str)
    frame = frame.groupby("feature", as_index=False).agg(
        expert_score=("expert_score", "max"),
        expert_note=("expert_note", lambda x: " | ".join(v for v in x if v.strip())))
    frame["expert_score_norm"] = _minmax(frame["expert_score"])
    return frame


def _minmax(series):
    series = pd.to_numeric(series, errors="coerce").fillna(0.0)
    low, high = float(series.min()), float(series.max())
    if high > low:
        return (series - low) / (high - low)
    return series / high if high > 0 else series * 0.0


def fuse_with_expert(importance, expert, lambda_model=0.70):
    """I_final = λ·I_model + (1−λ)·I_uzman (her iki skor 0–1 aralığına normalize)."""
    lam = float(np.clip(lambda_model, 0.0, 1.0))
    frame = importance[[c for c in ("feature", "importance", "source") if c in importance]].copy()
    frame["model_importance_norm"] = _minmax(frame["importance"])
    frame = frame.merge(expert, on="feature", how="left")
    if "source" in frame:
        frame["source"] = frame["source"] + " + uzman füzyonu"
    frame[["expert_score", "expert_score_norm"]] = frame[["expert_score", "expert_score_norm"]].fillna(0.0)
    frame["expert_note"] = frame["expert_note"].fillna("")
    frame["lambda_model"] = lam
    frame["final_importance"] = lam * frame["model_importance_norm"] + (1 - lam) * frame["expert_score_norm"]
    frame = frame.sort_values(["final_importance", "model_importance_norm"], ascending=False).reset_index(drop=True)
    frame["final_rank"] = np.arange(1, len(frame) + 1)
    return frame
