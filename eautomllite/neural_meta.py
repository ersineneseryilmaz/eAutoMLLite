"""NumPy MLP meta-öğrenme: Reptile, birinci mertebe MAML ve tam MAML.

Tam MAML, tanh gizli katman + softmax çapraz entropi için analitik
Hessian-vektör çarpımlarıyla her iç SGD adımını türevler. `check_hvp`
sonlu farklarla bu türevi doğrular (tests/test_core.py).

Sızıntı koruması: hedef veri kümesinin ailesi/kimliği veya ortak kayıt
imzaları meta-eğitim kaynaklarında görülürse model eğitilmez.
"""
import threading
import time
import uuid

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from . import config, storage
from .data import concept_of
from .evaluation import MemoryMonitor, make_task, outer_split
from .models import ModelSpec, register
from .preprocessing import TabularPreprocessor

FORMAT = "numpy_tanh_meta_v1"
METHODS = ("Reptile", "FOMAML", "MAML")
MODEL_METHODS = {"MLP_Reptile": "Reptile", "MLP_FOMAML": "FOMAML", "MLP_MAML": "MAML",
                 "MLP_MetaBaseline": "Scratch"}
_CACHE = {}
_LOCK = threading.RLock()


# ---------------------------------------------------------------------------
# Matematik
# ---------------------------------------------------------------------------
def init_params(n_features, hidden_size, n_classes, seed=config.RANDOM_STATE):
    rng = np.random.default_rng(int(seed))
    return [rng.normal(0, np.sqrt(2 / (n_features + hidden_size)), (n_features, hidden_size)),
            np.zeros(hidden_size),
            rng.normal(0, np.sqrt(2 / (hidden_size + n_classes)), (hidden_size, n_classes)),
            np.zeros(n_classes)]


def forward(params, X):
    W1, b1, W2, b2 = params
    hidden = np.tanh(X @ W1 + b1)
    logits = hidden @ W2 + b2
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return hidden, probabilities


def loss_grad(params, X, y, l2=1e-4, vector=None):
    """CE kaybı, gradyan ve istenirse tam Hessian × `vector`."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    if len(X) == 0:
        raise ValueError("Boş neural eğitim kümesi.")
    W1, b1, W2, b2 = params
    H, P = forward(params, X)
    n = len(X)
    loss = float(-np.log(np.maximum(P[np.arange(n), y], 1e-300)).mean()
                 + l2 * (np.square(W1).sum() + np.square(W2).sum()) / 2)
    D2 = P.copy()
    D2[np.arange(n), y] -= 1
    D2 /= n
    T = 1 - H * H
    back = D2 @ W2.T
    D1 = back * T
    grad = [X.T @ D1 + l2 * W1, D1.sum(axis=0), H.T @ D2 + l2 * W2, D2.sum(axis=0)]
    if vector is None:
        return loss, grad
    V1, vb1, V2, vb2 = vector
    RH = T * (X @ V1 + vb1)
    Rlogits = RH @ W2 + H @ V2 + vb2
    RP = P * (Rlogits - (P * Rlogits).sum(axis=1, keepdims=True))
    RD2 = RP / n
    RD1 = (RD2 @ W2.T + D2 @ V2.T) * T - 2 * back * H * RH
    hvp = [X.T @ RD1 + l2 * V1, RD1.sum(axis=0), RH.T @ D2 + H.T @ RD2 + l2 * V2, RD2.sum(axis=0)]
    return loss, grad, hvp


def adapt(params, X, y, inner_lr, steps, rng, batch_size=32, l2=1e-4, keep_trajectory=False):
    weights = [p.copy() for p in params]
    trajectory = []
    for _ in range(int(steps)):
        indices = rng.choice(len(X), size=min(int(batch_size), len(X)), replace=False)
        Xb, yb = X[indices], y[indices]
        if keep_trajectory:
            trajectory.append(([p.copy() for p in weights], Xb, yb))
        _, gradient = loss_grad(weights, Xb, yb, l2)
        weights = [p - float(inner_lr) * g for p, g in zip(weights, gradient)]
        if not all(np.isfinite(p).all() for p in weights):
            raise ValueError("Neural ağırlıklar sonlu değil; inner öğrenme oranını azaltın.")
    return weights, trajectory


def episode_gradient(params, episode, method, inner_lr, steps, seed, batch_size=32, l2=1e-4):
    Xs, ys, Xq, yq = episode
    adapted, trajectory = adapt(params, Xs, ys, inner_lr, steps, np.random.default_rng(seed), batch_size, l2,
                                method == "MAML")
    query_loss, gradient = loss_grad(adapted, Xq, yq, l2)
    if method == "MAML":
        # theta[k+1] = theta[k] - alpha * grad Ls(theta[k]) adımlarının ters yönlü türevi
        for before, Xb, yb in reversed(trajectory):
            _, _, hvp = loss_grad(before, Xb, yb, l2, vector=gradient)
            gradient = [g - float(inner_lr) * h for g, h in zip(gradient, hvp)]
    elif method == "Reptile":
        gradient = [p - updated for p, updated in zip(params, adapted)]
    elif method != "FOMAML":
        raise ValueError("Bilinmeyen neural meta yöntemi.")
    return query_loss, gradient


def check_hvp(seed=0, eps=1e-6, n=12, d=4, h=5, c=3):
    """Analitik HVP ile merkezi sonlu fark arasındaki göreli hata."""
    rng = np.random.default_rng(seed)
    params = [rng.normal(size=(d, h)), rng.normal(size=h), rng.normal(size=(h, c)), rng.normal(size=c)]
    vector = [rng.normal(size=p.shape) for p in params]
    X, y = rng.normal(size=(n, d)), rng.integers(0, c, size=n)
    _, _, hvp = loss_grad(params, X, y, vector=vector)
    _, plus = loss_grad([p + eps * v for p, v in zip(params, vector)], X, y)
    _, minus = loss_grad([p - eps * v for p, v in zip(params, vector)], X, y)
    numeric = np.concatenate([((a - b) / (2 * eps)).ravel() for a, b in zip(plus, minus)])
    analytic = np.concatenate([x.ravel() for x in hvp])
    return float(np.linalg.norm(numeric - analytic) / max(np.linalg.norm(numeric), 1e-12))


# ---------------------------------------------------------------------------
# Kavram şeması ve kayıt imzaları
# ---------------------------------------------------------------------------
def numeric_concepts(frame, target):
    mapping = {}
    for column in frame.columns:
        if column != target and pd.api.types.is_numeric_dtype(frame[column]):
            concept = concept_of(column)
            if concept in mapping:
                raise ValueError(f"Bir kavram için birden fazla sütun var: {concept}")
            mapping[concept] = column
    return mapping


def row_keys(frame, target, schema):
    """Ortak ham ölçümler + etiket üzerinde muhafazakâr örtüşme koruması (öğrenilen öznitelik değil)."""
    mapping = numeric_concepts(frame, target)
    normalized = pd.DataFrame(index=frame.index)
    for concept in schema:
        normalized[concept] = pd.to_numeric(frame[mapping[concept]], errors="coerce").astype(float).round(12)
    normalized["__target__"] = frame[target].astype(str)
    return {str(v) for v in pd.util.hash_pandas_object(normalized, index=False).to_numpy(dtype=np.uint64)}


def project(X, schema):
    names = list(X.columns) if isinstance(X, pd.DataFrame) else []
    if not names:
        raise ValueError("Neural aday için sütun adları gerekli; uygulamanın Pipeline akışını kullanın.")
    concepts = [concept_of(name) for name in names]
    if any(concepts.count(c) != 1 for c in schema):
        raise ValueError("Neural başlangıcın ortak öznitelikleri eksik veya belirsiz.")
    return np.asarray(X, dtype=float)[:, [concepts.index(c) for c in schema]]


# ---------------------------------------------------------------------------
# Başlangıç paketleri ve görev bağlamı
# ---------------------------------------------------------------------------
def validate_bundle(bundle):
    if not bundle or bundle.get("format") != FORMAT:
        raise ValueError("Neural başlangıç biçimi desteklenmiyor.")
    d, h, c = len(bundle["schema"]), int(bundle["hidden_size"]), len(bundle["classes"])
    shapes = [(d, h), (h,), (h, c), (c,)]
    params = [np.asarray(p, dtype=float) for p in bundle["weights"]]
    if len(params) != 4 or any(p.shape != s or not np.isfinite(p).all() for p, s in zip(params, shapes)):
        raise ValueError("Neural ağırlık boyutları veya değerleri geçersiz.")
    if not (bundle.get("source_keys") and bundle.get("source_families") and bundle.get("source_row_keys")) \
            or c < 2 or d < 1:
        raise ValueError("Neural kaynak kimlikleri veya şema eksik.")
    return bundle


def load_bundle(owner, method):
    with _LOCK:
        if (owner, method) in _CACHE:
            return _CACHE[(owner, method)]
    try:
        bundle = storage.load_checkpoint(owner, method)
        bundle = validate_bundle(bundle) if bundle else None
    except Exception as exc:  # noqa: BLE001
        config.logger.warning("Neural başlangıç yüklenemedi (%s): %s", method, exc)
        bundle = None
    with _LOCK:
        _CACHE[(owner, method)] = bundle
    return bundle


def snapshot(owner):
    return {method: load_bundle(owner, method) for method in METHODS}


def latest_bundle(bundles):
    present = [b for b in (bundles or {}).values() if b]
    return max(present, key=lambda b: b["created_at"]) if present else None


def available_names(owner):
    """Arayüz seçenekleri: sahibinin eğitilmiş başlangıcı varsa neural adaylar listelenir."""
    bundles = snapshot(owner)
    latest = latest_bundle(bundles)
    if latest is None:
        return []
    names = [m for m, method in MODEL_METHODS.items()
             if method != "Scratch" and bundles.get(method)
             and bundles[method].get("comparison_group") == latest.get("comparison_group")]
    return names + ["MLP_MetaBaseline"]


class TaskContext:
    """Bir deney boyunca sabit tutulan görev kimliği ve neural başlangıç anlık görüntüsü."""

    def __init__(self, owner, task, bundles=None):
        self.owner = owner
        self.dataset_name = task.name
        self.family = task.family
        self.key = task.key
        self.classes = list(task.classes)
        self.target = task.target
        self.frame = task.frame
        self.bundles = bundles if bundles is not None else snapshot(owner)
        self._row_keys = {}
        self._compatible = None

    def __deepcopy__(self, memo):  # sklearn.clone her katta kopyalamasın
        return self

    def row_keys(self, schema):
        key = tuple(schema)
        if key not in self._row_keys:
            self._row_keys[key] = row_keys(self.frame, self.target, schema)
        return self._row_keys[key]


def make_context(owner, task):
    return TaskContext(owner, task)


def compatibility(bundle, context, require_source_exclusion=True):
    if bundle is None:
        return False, "Meta başlangıcı eğitilmedi."
    if require_source_exclusion and (context.family in bundle["source_families"]
                                     or context.key in bundle["source_keys"]):
        return False, "Hedef veri kümesi meta-eğitim kaynakları arasında."
    if list(context.classes) != list(bundle["classes"]):
        return False, "Hedef sınıf kodları neural başlangıçla uyumlu değil."
    names = [c for c in context.frame.columns if c != context.target]
    for concept in bundle["schema"]:
        matches = [c for c in names if concept_of(c) == concept]
        if len(matches) != 1 or not pd.api.types.is_numeric_dtype(context.frame[matches[0]]):
            return False, f"Ortak sayısal öznitelik eksik/belirsiz: {concept}"
    if require_source_exclusion and context.row_keys(bundle["schema"]) & set(bundle["source_row_keys"]):
        return False, "Hedefte meta-eğitim kaynaklarıyla örtüşen ortak kayıt imzaları bulundu."
    return True, "Uyumlu (birim/kategori/hedef anlamları kullanıcı doğrulamasına dayanır)."


def compatible_models(context):
    if context._compatible is None:
        latest = latest_bundle(context.bundles)
        names = []
        if latest is not None:
            for model, method in MODEL_METHODS.items():
                if method == "Scratch":
                    ok = compatibility(latest, context, require_source_exclusion=False)[0]
                else:
                    bundle = context.bundles.get(method)
                    ok = bool(bundle and bundle.get("comparison_group") == latest.get("comparison_group")
                              and compatibility(bundle, context)[0])
                if ok:
                    names.append(model)
        context._compatible = names
    return context._compatible


class MetaMLPClassifier(ClassifierMixin, BaseEstimator):
    """Dondurulmuş, kaynak-dışlanmış meta başlangıçtan yeni veriye uyarlanan küçük MLP."""

    def __init__(self, method="Reptile", context=None, inner_lr=None, adapt_steps=15, batch_size=32,
                 l2=1e-4, random_state=config.RANDOM_STATE):
        self.method = method
        self.context = context
        self.inner_lr = inner_lr
        self.adapt_steps = adapt_steps
        self.batch_size = batch_size
        self.l2 = l2
        self.random_state = random_state

    def __getstate__(self):
        # Kaydedilen pakete görev çerçevesi (hasta satırları) girmesin.
        state = self.__dict__.copy()
        state["context"] = None
        return state

    def fit(self, X, y):
        context = self.context
        if context is None:
            raise ValueError("Neural aday için görev bağlamı gerekli.")
        scratch = self.method == "Scratch"
        bundle = latest_bundle(context.bundles) if scratch else context.bundles.get(self.method)
        if bundle is None:
            raise ValueError("Önce MAML & Reptile sekmesinde meta-eğitim yapın.")
        validate_bundle(bundle)
        ok, reason = compatibility(bundle, context, require_source_exclusion=not scratch)
        if not ok:
            raise ValueError("Neural aday kullanılamaz: " + reason)
        self.classes_, encoded = np.unique(np.asarray(y), return_inverse=True)
        if len(self.classes_) != len(bundle["classes"]):
            raise ValueError("Eğitim katında bütün hedef sınıfları bulunmalıdır.")
        values = project(X, bundle["schema"])
        if not np.isfinite(values).all():
            raise ValueError("Neural girdide eksik/sonsuz değer var.")
        self.schema_ = list(bundle["schema"])
        self.n_features_in_ = np.asarray(X).shape[1]
        self.initialization_id_ = "random_same_architecture" if scratch else bundle["initialization_id"]
        initial = (init_params(len(self.schema_), bundle["hidden_size"], len(self.classes_), self.random_state)
                   if scratch else [np.asarray(p, dtype=float).copy() for p in bundle["weights"]])
        lr = float(self.inner_lr if self.inner_lr is not None else bundle["inner_lr"])
        if not 0 < lr <= 1 or not 1 <= int(self.adapt_steps) <= 1000 or int(self.batch_size) < 1:
            raise ValueError("Neural uyarlama parametreleri geçersiz.")
        started = time.perf_counter()
        self.weights_, _ = adapt(initial, values, encoded, lr, self.adapt_steps,
                                 np.random.default_rng(self.random_state), self.batch_size, self.l2)
        self.adaptation_seconds_ = time.perf_counter() - started
        self.meta_training_seconds_ = 0.0 if scratch else float(bundle["meta_total_seconds"])
        return self

    def predict_proba(self, X):
        return forward(self.weights_, project(X, self.schema_))[1]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


for _model, _method in MODEL_METHODS.items():
    register(ModelSpec(
        _model,
        factory=lambda params, context, m=_method: MetaMLPClassifier(method=m, context=context, **(params or {})),
        family="meta_neural", default_ui=False, explainable=False, needs_context=True,
        context_check=lambda context, n=_model: n in compatible_models(context),
        description="Meta başlangıçlı küçük MLP" if _method != "Scratch" else "Aynı mimari, rastgele başlangıç"))


def cost_columns(table, context):
    """Neural adaylar için tek seferlik meta-eğitim maliyetini tabloya ekler."""
    if table is None or table.empty or context is None:
        return table
    table = table.copy()
    for column in ("Meta_Training_OneOff_Time(s)", "Meta_Training_OneOff_CPU(s)", "Meta_Initialization_ID"):
        table[column] = None
    for index, row in table.iterrows():
        method = MODEL_METHODS.get(row["Model"])
        bundle = context.bundles.get(method) if method and method != "Scratch" else None
        if bundle:
            table.loc[index, "Meta_Training_OneOff_Time(s)"] = float(bundle["meta_total_seconds"])
            table.loc[index, "Meta_Training_OneOff_CPU(s)"] = float(bundle["meta_cpu_seconds"])
            table.loc[index, "Meta_Initialization_ID"] = bundle["initialization_id"]
    return table


# ---------------------------------------------------------------------------
# Meta-eğitim
# ---------------------------------------------------------------------------
def _load_partition(workspace, name, test_size):
    raw, meta = workspace.load_dataset(name)
    task = make_task(raw, name, meta["target"])
    train_idx, _ = outer_split(task, test_size)
    return task, task.frame.iloc[train_idx].reset_index(drop=True)


def build_tasks(workspace, source_names, target_name, test_size=0.2):
    target_task, target_train = _load_partition(workspace, target_name, test_size)
    classes = sorted(target_train[target_task.target].astype(str).unique().tolist())
    common = set(numeric_concepts(target_train, target_task.target))
    tasks, skipped = [], []
    for name in dict.fromkeys(source_names or []):
        task, train = _load_partition(workspace, name, test_size)
        if task.key == target_task.key or task.family == target_task.family:
            skipped.append(f"{name}: hedef kaynak olduğu için dışlandı")
            continue
        if any(task.key == t["key"] or task.family == t["family"] for t in tasks):
            skipped.append(f"{name}: tekrarlanan kaynak")
            continue
        if sorted(train[task.target].astype(str).unique().tolist()) != classes:
            skipped.append(f"{name}: sınıf kodları farklı")
            continue
        if train[task.target].astype(str).value_counts().min() < 2:
            skipped.append(f"{name}: destek/sorgu için sınıf başına yeterli örnek yok")
            continue
        mapping = numeric_concepts(train, task.target)
        common &= set(mapping)
        tasks.append({"name": name, "family": task.family, "key": task.key, "train": train,
                      "clean": task.frame, "target": task.target, "mapping": mapping})
    if not tasks:
        raise ValueError("Hedef dışında uyumlu bir kaynak veri kümesi gerekli. " + "; ".join(skipped))
    if not common:
        raise ValueError("Kaynaklar ve hedef arasında ortak sayısal kavram yok.")
    schema = sorted(common)
    target_rows = row_keys(target_task.frame, target_task.target, schema)
    independent = []
    for task in tasks:
        keys = row_keys(task["clean"], task["target"], schema)
        if keys & target_rows:
            skipped.append(f"{task['name']}: hedefle örtüşen ortak kayıt imzaları")
        else:
            task["row_keys"] = keys
            independent.append(task)
    if not independent:
        raise ValueError("Hedef kayıtlarıyla örtüşmeyen bir kaynak gerekli. " + "; ".join(skipped))
    return independent, schema, classes, skipped


def make_episode(task, schema, classes, support_per_class, query_per_class, rng):
    frame, target = task["train"], task["target"]
    labels = frame[target].astype(str).to_numpy()
    support_idx, query_idx = [], []
    for label in classes:
        indices = rng.permutation(np.flatnonzero(labels == label))
        n_support = min(int(support_per_class), max(1, len(indices) // 2))
        n_query = min(int(query_per_class), len(indices) - n_support)
        if n_support < 1 or n_query < 1:
            raise ValueError("Destek ve sorgu ayrımı için yeterli örnek yok.")
        support_idx.extend(indices[:n_support])
        query_idx.extend(indices[n_support:n_support + n_query])
    columns = [task["mapping"][c] for c in schema]
    class_index = {label: i for i, label in enumerate(classes)}
    support, query = frame.iloc[support_idx], frame.iloc[query_idx]
    # İmputer/ölçekleyici yalnızca destek kümesine fit edilir.
    preprocessor = TabularPreprocessor().fit(support[columns])
    Xs = project(preprocessor.transform(support[columns]), schema)
    Xq = project(preprocessor.transform(query[columns]), schema)
    ys = np.array([class_index[v] for v in support[target].astype(str)])
    yq = np.array([class_index[v] for v in query[target].astype(str)])
    return Xs, ys, Xq, yq


def train_initializations(workspace, source_names, target_name, methods, confirmed, iterations=80,
                          inner_steps=5, inner_lr=0.02, outer_lr=0.05, hidden_size=16, support_per_class=16,
                          query_per_class=8, seed=config.RANDOM_STATE, test_size=0.2):
    if not confirmed:
        raise ValueError("Ortak özniteliklerin birim/kodlamasını ve hedef sınıfların anlamını doğrulayın.")
    methods = list(dict.fromkeys(methods or []))
    if not methods or any(m not in METHODS for m in methods):
        raise ValueError("Reptile, FOMAML veya MAML seçin.")
    iterations, inner_steps, hidden_size = int(iterations), int(inner_steps), int(hidden_size)
    if not (1 <= iterations <= 1000 and 2 <= inner_steps <= 50 and 2 <= hidden_size <= 128):
        raise ValueError("İterasyon 1–1000, inner adım 2–50, gizli birim 2–128 olmalıdır.")
    if not (0 < float(inner_lr) <= 1 and 0 < float(outer_lr) <= 1):
        raise ValueError("Öğrenme oranları 0 ile 1 arasında olmalıdır.")
    if int(support_per_class) < 1 or int(query_per_class) < 1:
        raise ValueError("Destek/sorgu örnek sayısı pozitif olmalıdır.")

    total_started, prep_cpu_started = time.perf_counter(), time.process_time()
    prep_monitor = MemoryMonitor().start()
    try:
        tasks, schema, classes, skipped = build_tasks(workspace, source_names, target_name, test_size)
        rng = np.random.default_rng(seed)
        episodes = []
        for _ in range(iterations):
            batch = rng.choice(len(tasks), size=min(2, len(tasks)), replace=False)
            episodes.append([make_episode(tasks[int(i)], schema, classes, support_per_class, query_per_class, rng)
                             for i in batch])
    finally:
        prep_memory = prep_monitor.stop()
    prep_seconds = time.perf_counter() - total_started
    prep_cpu = time.process_time() - prep_cpu_started

    summaries, traces = [], []
    comparison_group = uuid.uuid4().hex
    for method in methods:
        monitor = MemoryMonitor().start()
        started, cpu_started = time.perf_counter(), time.process_time()
        weights = init_params(len(schema), hidden_size, len(classes), seed)
        try:
            for iteration, batch in enumerate(episodes):
                gradients, losses = [], []
                for j, episode in enumerate(batch):
                    loss, gradient = episode_gradient(weights, episode, method, float(inner_lr), inner_steps,
                                                      seed + iteration * 1009 + j)
                    losses.append(loss)
                    gradients.append(gradient)
                mean_gradient = [np.mean([g[k] for g in gradients], axis=0) for k in range(4)]
                weights = [p - float(outer_lr) * g for p, g in zip(weights, mean_gradient)]
                if not all(np.isfinite(p).all() for p in weights):
                    raise ValueError(f"{method} yakınsamadı; öğrenme oranlarını azaltın.")
                traces.append({"Yöntem": method, "Outer_İterasyon": iteration + 1,
                               "Meta_Eğitim_Query_CE": float(np.mean(losses))})
        finally:
            memory = monitor.stop()
        optimization_seconds = time.perf_counter() - started
        peaks = [v for v in (memory["peak_rss_mb"], prep_memory["peak_rss_mb"]) if v is not None]
        bundle = {
            "format": FORMAT, "method": method, "initialization_id": uuid.uuid4().hex,
            "comparison_group": comparison_group, "schema": schema, "classes": classes,
            "hidden_size": hidden_size, "weights": [p.tolist() for p in weights], "inner_lr": float(inner_lr),
            "outer_lr": float(outer_lr), "inner_steps": inner_steps, "iterations": iterations,
            "source_keys": [t["key"] for t in tasks], "source_families": [t["family"] for t in tasks],
            "source_names": [t["name"] for t in tasks], "heldout_target": str(target_name),
            "source_row_keys": sorted(set().union(*(t["row_keys"] for t in tasks))),
            "alignment_confirmed": True, "support_only_preprocessing": True,
            "meta_preparation_seconds": prep_seconds, "meta_optimization_seconds": optimization_seconds,
            "meta_total_seconds": prep_seconds + optimization_seconds,
            "meta_cpu_seconds": prep_cpu + time.process_time() - cpu_started,
            "meta_peak_rss_mb": max(peaks) if peaks else None, "created_at": storage.utc_now(),
            "environment": config.environment_info(),
        }
        storage.save_checkpoint(workspace.owner, method, bundle)
        with _LOCK:
            _CACHE[(workspace.owner, method)] = bundle
        summaries.append({"Yöntem": method, "Kaynak_Sayısı": len(tasks), "Ortak_Öznitelik": len(schema),
                          "Meta_Hazırlık(s)": prep_seconds, "Meta_Optimizasyon(s)": optimization_seconds,
                          "Meta_Toplam(s)": bundle["meta_total_seconds"], "Meta_CPU(s)": bundle["meta_cpu_seconds"],
                          "Meta_Peak_RSS_MB": bundle["meta_peak_rss_mb"]})
    message = (f"Neural meta-eğitim tamamlandı: {', '.join(methods)}.\n"
               f"Kaynaklar: {', '.join(t['name'] for t in tasks)}. Hedef dışlandı: {target_name}.\n"
               f"Ortak sayısal kavramlar ({len(schema)}): {', '.join(schema)}.\n"
               f"Toplam duvar süresi: {time.perf_counter() - total_started:.3f} s.\n"
               "Query CE değerleri meta-eğitim kaybıdır; bağımsız test başarısı değildir.")
    if len(tasks) < 2:
        message += "\nTek kaynakla episodik ön deney yapıldı; çok kaynaklı genelleme kanıtı sayılmaz."
    if skipped:
        message += "\n" + "\n".join(skipped)
    return message, pd.DataFrame(summaries), pd.DataFrame(traces)
