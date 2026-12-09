"""Veri temizliği, hedef/ID tespiti, veri kümesi kimliği ve meta profil.

Bu modüldeki işlemler istatistik öğrenmez (imputer/scaler yoktur); bu nedenle
dış bölmeden önce güvenle uygulanabilir. Öğrenen dönüşümler preprocessing.py
içindedir ve her zaman yalnızca eğitim katına fit edilir.
"""
import hashlib
import os
import re
import unicodedata

import numpy as np
import pandas as pd

MISSING_TOKENS = ["", " ", "?", "??", "???", "NA", "N/A", "na", "n/a", "NaN", "nan",
                  "NULL", "null", "-", "--"]

TARGET_CANDIDATES = [
    "target", "diagnosis", "Outcome", "outcome", "class", "Class", "classification", "label",
    "category", "result", "Result", "status", "Level", "diseases", "fetal_health",
    "Clinical Diagnosis", "DEATH_EVENT", "Severity", "Sleep Disorder", "Recurred",
]


def standardize_columns(frame):
    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame


def normalize_missing_values(frame):
    frame = frame.copy()
    for column in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = frame[column].replace(MISSING_TOKENS, np.nan)
    return frame


def is_numeric_like(series, threshold=0.85):
    if pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_numeric_dtype(series):
        return True
    values = series.replace(MISSING_TOKENS, np.nan).dropna()
    if len(values) == 0:
        return False
    return bool(pd.to_numeric(values, errors="coerce").notna().mean() >= threshold)


def remove_duplicate_columns(frame):
    """Yalnızca içerik olarak aynı olan kopya sütunları kaldırır.

    Aynı adı taşıyan ama içeriği farklı sütunlar silinmez, `ad.k` biçiminde
    yeniden adlandırılır. `x.1` gibi pandas kopya adları yalnızca `x` ile
    birebir aynıysa kaldırılır.
    """
    frame = frame.copy()
    removed, new_columns, seen = [], [], {}
    keep = []
    for position, column in enumerate(frame.columns):
        if column in seen:
            if frame.iloc[:, position].equals(frame.iloc[:, seen[column]]):
                removed.append(column)
                continue
            suffix = 1
            while f"{column}.{suffix}" in frame.columns or f"{column}.{suffix}" in new_columns:
                suffix += 1
            new_columns.append(f"{column}.{suffix}")
        else:
            seen[column] = position
            new_columns.append(column)
        keep.append(position)
    frame = frame.iloc[:, keep]
    frame.columns = new_columns
    for column in list(frame.columns):
        match = re.fullmatch(r"(.+)\.(\d+)", str(column))
        if match and match.group(1) in frame.columns and frame[column].equals(frame[match.group(1)]):
            frame = frame.drop(columns=[column])
            removed.append(column)
    return frame, removed


# ---------------------------------------------------------------------------
# ID sütunu tespiti
# ---------------------------------------------------------------------------
ID_ALWAYS_DROP_NAMES = {
    "id", "uid", "uuid", "guid", "patient_id", "patientid", "record_id", "recordid", "row_id", "rowid",
    "subject_id", "subjectid", "sample_id", "sampleid", "case_id", "caseid", "study_id", "studyid",
    "visit_id", "visitid", "encounter_id", "encounterid", "admission_id", "admissionid",
    "participant_id", "participantid",
}
ID_UNIQUE_CHECK_NAMES = {"no", "number", "index", "recordno", "record_no", "patient", "record",
                         "subject", "sample", "case", "participant"}
# İçinde "id" geçen ama tanımlayıcı olmayan yaygın klinik/ölçüm adları.
ID_FALSE_POSITIVE_TOKENS = {"acid", "fluid", "valid", "invalid", "covid", "rapid", "solid", "oxid", "lipid",
                            "resid", "candidate", "thyroid", "carotid", "steroid", "opioid", "liquid",
                            "humid", "pyramid", "keloid", "lymphoid", "myeloid"}
_ID_ENTITY = "patient|record|subject|sample|case|study|visit|encounter|admission|participant|person|row"
ID_STRONG_PATTERNS = [
    rf"^({_ID_ENTITY})[_ ]?(id|no|number|code)$",
    rf"^(id|no|number|code)[_ ]?({_ID_ENTITY})$",
    rf"^({_ID_ENTITY})[_ ]?identifier$",
]
ID_WEAK_PATTERNS = [r".+_id$", r".+_no$", r".+_number$", r".+_code$", r".+id$", r".+no$"]


def _normalize_id_name(column):
    name = re.sub(r"[\s\-]+", "_", str(column).strip().lower())
    return re.sub(r"_+", "_", name).strip("_")


def _has_high_uniqueness(series, min_unique_ratio=0.95, min_non_null=5):
    values = series.dropna()
    if len(values) < min_non_null:
        return False
    if values.astype(str).nunique() / max(len(values), 1) < min_unique_ratio:
        return False
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().mean() >= 0.90:
        numeric = numeric.dropna()
        return bool(len(numeric) and np.isclose(numeric % 1, 0).mean() >= 0.95)
    return True


def _looks_code_like(series, max_check=50):
    sample = series.dropna().astype(str).head(max_check)
    if len(sample) == 0:
        return False
    hits = sum(bool(re.search(r"[A-Za-z].*\d|\d.*[A-Za-z]|[_\-]", v.strip())) for v in sample)
    return hits / len(sample) >= 0.50


def id_column_reason(column, series):
    norm = _normalize_id_name(column)
    if any(token in norm.replace("_", "") for token in ID_FALSE_POSITIVE_TOKENS):
        return None
    if norm in ID_ALWAYS_DROP_NAMES:
        return "exact_id_name"
    if norm in ID_UNIQUE_CHECK_NAMES:
        return "ambiguous_name_with_high_uniqueness" if _has_high_uniqueness(series) else None
    if any(re.match(p, norm) for p in ID_STRONG_PATTERNS):
        return "strong_id_pattern"
    if any(re.match(p, norm) for p in ID_WEAK_PATTERNS):
        if _has_high_uniqueness(series) or _looks_code_like(series):
            return "weak_id_pattern_with_identifier_values"
    return None


def remove_id_columns(frame, protected_cols=None):
    protected = {str(c) for c in (protected_cols or [])}
    protected |= {_normalize_id_name(c) for c in protected}
    reasons = {}
    for column in frame.columns:
        if str(column) in protected or _normalize_id_name(column) in protected:
            continue
        reason = id_column_reason(column, frame[column])
        if reason:
            reasons[column] = reason
    return frame.drop(columns=list(reasons)), reasons


# ---------------------------------------------------------------------------
# Hedef sütun
# ---------------------------------------------------------------------------
def suggest_target_candidates(frame):
    if frame is None or frame.empty:
        return []
    ordered = [c for c in TARGET_CANDIDATES if c in frame.columns]
    prefixes = ("class", "diagnos", "out", "label", "target", "result", "status")
    ordered += [c for c in frame.columns if str(c).lower().strip().startswith(prefixes) and c not in ordered]
    for column in frame.columns:
        unique = frame[column].nunique(dropna=True)
        if column not in ordered and unique <= 20 and unique / max(len(frame), 1) < 0.2:
            ordered.append(column)
    return ordered


def prepare_frame(frame, target):
    """Öğrenmesiz temizlik: ad/eksik değer normalizasyonu, kopya ve ID sütunları.

    Hedef sütun hiçbir zaman ID temizliğiyle silinmez.
    """
    frame = normalize_missing_values(standardize_columns(frame))
    target = str(target).strip() if target is not None else None
    frame, duplicates = remove_duplicate_columns(frame)
    if not target or target not in frame.columns:
        raise ValueError(f"Hedef sütun bulunamadı: {target}")
    frame, id_reasons = remove_id_columns(frame, protected_cols=[target])
    before = len(frame)
    frame = frame.dropna(subset=[target]).reset_index(drop=True)
    report = {"removed_duplicates": duplicates, "removed_ids": id_reasons,
              "dropped_missing_target_rows": before - len(frame)}
    return frame, report


def prepare_prediction_frame(frame, target=None):
    """Tahmin girdisi: satır silmeden yalnızca ad ve eksik değer normalizasyonu."""
    frame = normalize_missing_values(standardize_columns(frame))
    if target and target in frame.columns:
        frame = frame.drop(columns=[target])
    return frame


def quality_summary(frame, target, report=None):
    report = report or {}
    rows, cols = frame.shape
    missing = int(frame.isna().sum().sum())
    numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    categorical = [c for c in frame.columns if c not in numeric]
    lines = [
        f"📏 Satır sayısı: {rows}", f"🧱 Sütun sayısı: {cols}",
        f"🔢 Sayısal sütun: {len(numeric)}", f"🏷️ Kategorik sütun: {len(categorical)}",
        f"🕳️ Eksik değer: {missing} (oran {missing / max(rows * cols, 1):.3f})",
        f"🧹 Kaldırılan kopya sütun: {len(report.get('removed_duplicates', []))}",
        f"🪪 Kaldırılan ID sütunu: {len(report.get('removed_ids', {}))}",
        f"🗑️ Hedefi eksik olduğu için çıkarılan satır: {report.get('dropped_missing_target_rows', 0)}",
    ]
    if target in frame.columns:
        counts = frame[target].astype(str).value_counts()
        lines.append(f"🎯 Hedef: {target} — {len(counts)} sınıf")
        if len(counts) > 1:
            ratio = counts.max() / max(counts.min(), 1)
            lines.append(f"⚖️ Dengesizlik oranı: {ratio:.2f}" + (" ⚠️ dengesiz" if ratio >= 3 else ""))
            if ratio >= 3:
                lines.append("ℹ️ Dengesiz veride seçim metriği olarak F1 (macro) veya Balanced accuracy önerilir.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Kavram eşleme, veri kümesi kimliği ve meta profil
# ---------------------------------------------------------------------------
def normalize_name(value):
    value = unicodedata.normalize("NFKD", str(value).strip().casefold().replace("ı", "i"))
    return "".join(ch for ch in value if ch.isalnum() and not unicodedata.combining(ch))


CONCEPT_ALIASES = {
    "age": ["age", "yas", "alter", "edad", "patient age"],
    "sex": ["sex", "gender", "cinsiyet", "geschlecht", "sexo"],
    "chest_pain_type": ["cp", "chestpain", "chest pain type", "gogus agrisi turu", "brustschmerztyp"],
    "resting_blood_pressure": ["trestbps", "restingBP", "resting blood pressure", "dinlenme kan basinci",
                               "ruheblutdruck"],
    "serum_cholesterol": ["chol", "serumcholestrol", "serum cholesterol", "serum kolesterolu", "cholesterin"],
    "fasting_glucose_threshold": ["fbs", "fastingbloodsugar", "fasting blood sugar indicator",
                                  "aclik kan sekeri gostergesi"],
    "resting_ecg": ["restecg", "restingrelectro", "resting ecg", "dinlenme ekg", "ruhe ekg"],
    "maximum_heart_rate": ["thalach", "maxheartrate", "maximum heart rate", "maksimum kalp hizi",
                           "maximale herzfrequenz"],
    "exercise_angina": ["exang", "exerciseangia", "exercise induced angina", "egzersize bagli anjina"],
    "st_depression": ["oldpeak", "st depression", "st depresyonu"],
    "st_slope": ["slope", "st slope", "st egimi"],
    "major_vessels": ["ca", "noofmajorvessels", "number of major vessels", "buyuk damar sayisi"],
    "thallium_result": ["thal", "thallium", "thallium result", "talyum sonucu"],
}
_ALIAS_LOOKUP = {normalize_name(alias): concept for concept, aliases in CONCEPT_ALIASES.items()
                 for alias in aliases}


def concept_of(name):
    normalized = normalize_name(name)
    return _ALIAS_LOOKUP.get(normalized, "column:" + normalized)


def family_of(dataset_name):
    name = os.path.splitext(os.path.basename(str(dataset_name)))[0]
    name = re.sub(r"(?:_preprocessed|_cleaned|_raw)$", "", name, flags=re.I)
    return normalize_name(name)


def fingerprint(frame, target):
    """Satır sırası ve bilinen sütun eş adlarından bağımsız kimlik koruması (benzerlik değil)."""
    columns = sorted(((("__target__" if c == target else concept_of(c)), str(c), c) for c in frame.columns),
                     key=lambda item: (item[0], item[1]))
    normalized = pd.DataFrame(index=frame.index)
    for i, (name, _, column) in enumerate(columns):
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            normalized[f"{i}:{name}"] = pd.to_numeric(series, errors="coerce").astype(float).round(12)
        else:
            normalized[f"{i}:{name}"] = series.astype("string").str.strip().fillna("__missing__")
    hashes = np.sort(pd.util.hash_pandas_object(normalized, index=False).to_numpy(dtype=np.uint64))
    digest = hashlib.sha256("|".join(normalized.columns).encode("utf-8"))
    digest.update(hashes.tobytes())
    return digest.hexdigest()


PROFILE_VERSION = 1


def dataset_profile(train_frame, target, dataset_name, dataset_key):
    """Meta tanımlayıcılar yalnızca dış eğitim bölümünden hesaplanır."""
    X = train_frame.drop(columns=[target])
    if X.shape[1] == 0:
        raise ValueError("Meta profil için hedef dışında en az bir öznitelik gerekir.")
    numeric = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    continuous = sorted([c for c in numeric if numeric[c].nunique() > 10],
                        key=lambda c: (concept_of(c), str(c)))[:32]
    shares = train_frame[target].astype(str).value_counts(normalize=True)
    entropy = float(-(shares * np.log2(shares)).sum()) / max(np.log2(len(shares)), 1.0)
    corr_mean = 0.0
    if len(continuous) > 1:
        corr = numeric[continuous].corr().to_numpy()
        values = np.abs(corr[np.triu_indices(len(continuous), 1)])
        finite = values[np.isfinite(values)]
        corr_mean = float(finite.mean()) if len(finite) else 0.0
    skew = numeric[continuous].skew().replace([np.inf, -np.inf], np.nan).fillna(0).clip(-5, 5)
    vector = [
        float(np.log1p(len(train_frame)) / 3),
        float(np.log1p(X.shape[1]) / 3),
        float(len(continuous) / max(X.shape[1], 1)),
        float(X.isna().to_numpy().mean()) if X.size else 0.0,
        float(shares.min()) if len(shares) else 0.0,
        entropy,
        float(np.mean([X[c].nunique() / max(len(X), 1) for c in X])),
        corr_mean,
        float(skew.mean() / 5) if len(skew) else 0.0,
    ]
    return {
        "version": PROFILE_VERSION, "dataset_key": dataset_key, "dataset": str(dataset_name),
        "family": family_of(dataset_name), "target": str(target), "n_classes": int(len(shares)),
        "train_rows": int(len(train_frame)), "n_features": int(X.shape[1]),
        "concepts": sorted({concept_of(c) for c in X}), "vector": vector, "scope": "outer_train_only",
    }
