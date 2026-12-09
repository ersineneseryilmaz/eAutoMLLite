"""Havuzlanmış ön eğitim: sinirsel meta-öğrenme modülü için karşılaştırma taban çizgisi (MLP_Pooled).

Kaynak merkezlerin dış eğitim bölümleri tek bir eğitim kümesinde birleştirilir ve meta başlangıçlarla aynı küçük MLP,
meta-eğitimle aynı toplam gradyan adımıyla (iterasyon × görev sayısı × iç adım) ve sınıf dengeli mini yığınlarla
eğitilir. Hedefte meta başlangıçlarla aynı 15 adımlık uyarlama uygulanır. Ön kayıtlı çok merkezli tekrarda
(TİK4 raporu, Bölüm 4.19) yoğun bakımda meta başlangıçlardan daha iyi sonuç vermiştir.

Ön kayıtlarda kilitlenen `neural_meta.py` değiştirilmeden ayrı modül olarak eklenmiştir: aynı başlangıç paketi
biçimini, uyumluluk ve sızıntı denetimlerini ve `MetaMLPClassifier` uyarlamasını kullanır.
"""
import threading
import time
import uuid

import numpy as np
import pandas as pd

from . import config, neural_meta, storage
from .evaluation import MemoryMonitor
from .models import ModelSpec, register
from .preprocessing import TabularPreprocessor

METHOD = "Pooled"
MODEL = "MLP_Pooled"
LABEL = "Havuzlanmış ön eğitim (Pooled)"
LR_FACTOR = 2.5  # ön kayıtlı çalışmadaki ayar: öğrenme oranı = 2.5 × iç öğrenme oranı (α)
_CACHE = {}
_LOCK = threading.RLock()


def load_bundle(owner):
    with _LOCK:
        if owner in _CACHE:
            return _CACHE[owner]
    try:
        bundle = storage.load_checkpoint(owner, METHOD)
        bundle = neural_meta.validate_bundle(bundle) if bundle else None
    except Exception as exc:  # noqa: BLE001
        config.logger.warning("Havuzlanmış başlangıç yüklenemedi: %s", exc)
        bundle = None
    with _LOCK:
        _CACHE[owner] = bundle
    return bundle


def with_bundle(context):
    """Görev bağlamının başlangıç anlık görüntüsüne havuzlanmış paketi bir kez ekler."""
    if context is not None and METHOD not in context.bundles:
        context.bundles = {**context.bundles, METHOD: load_bundle(context.owner)}
    return context


def is_compatible(context):
    bundle = with_bundle(context).bundles.get(METHOD) if context is not None else None
    return bool(bundle) and neural_meta.compatibility(bundle, context)[0]


def available_names(owner):
    return [MODEL] if load_bundle(owner) else []


register(ModelSpec(
    MODEL,
    factory=lambda params, context: neural_meta.MetaMLPClassifier(method=METHOD, context=with_bundle(context),
                                                                  **(params or {})),
    family="meta_neural", default_ui=False, explainable=False, needs_context=True, context_check=is_compatible,
    description="Havuzlanmış ön eğitimli küçük MLP (sinirsel meta-öğrenme için taban çizgisi)"))


def training_set(tasks, schema, classes):
    """Önişleme her kaynağın kendi dış eğitim verisine fit edilir; hedef veri kullanılmaz."""
    class_index = {label: i for i, label in enumerate(classes)}
    Xs, ys = [], []
    for task in tasks:
        columns = [task["mapping"][c] for c in schema]
        frame = task["train"]
        preprocessor = TabularPreprocessor().fit(frame[columns])
        Xs.append(neural_meta.project(preprocessor.transform(frame[columns]), schema))
        ys.append(np.array([class_index[v] for v in frame[task["target"]].astype(str)]))
    return np.vstack(Xs), np.concatenate(ys)


def pretrain(X, y, n_classes, hidden_size, steps, lr, seed, batch_size=32, l2=1e-4, record_every=None):
    """Sınıf dengeli mini yığınlarla (her sınıftan eşit sayıda, iadeli) sıradan ön eğitim."""
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == c) for c in range(int(n_classes))]
    if any(len(ix) == 0 for ix in by_class):
        raise ValueError("Havuzlanmış ön eğitim için kaynaklarda her sınıftan örnek gerekir.")
    per_class = max(1, int(batch_size) // int(n_classes))
    weights = neural_meta.init_params(X.shape[1], hidden_size, n_classes, seed)
    trace = []
    for step in range(int(steps)):
        idx = np.concatenate([rng.choice(ix, size=per_class, replace=True) for ix in by_class])
        loss, gradient = neural_meta.loss_grad(weights, X[idx], y[idx], l2)
        weights = [p - float(lr) * g for p, g in zip(weights, gradient)]
        if not all(np.isfinite(p).all() for p in weights):
            raise ValueError("Havuzlanmış ön eğitim yakınsamadı; iç öğrenme oranını azaltın.")
        if record_every and (step + 1) % int(record_every) == 0:
            trace.append(float(loss))
    return weights, trace


def train(workspace, source_names, target_name, confirmed, iterations=80, inner_steps=5, inner_lr=0.02,
          hidden_size=16, seed=config.RANDOM_STATE, test_size=0.2):
    if not confirmed:
        raise ValueError("Ortak özniteliklerin birim/kodlamasını ve hedef sınıfların anlamını doğrulayın.")
    iterations, inner_steps, hidden_size = int(iterations), int(inner_steps), int(hidden_size)
    if not (1 <= iterations <= 1000 and 2 <= inner_steps <= 50 and 2 <= hidden_size <= 128):
        raise ValueError("İterasyon 1–1000, inner adım 2–50, gizli birim 2–128 olmalıdır.")
    if not 0 < float(inner_lr) <= 1:
        raise ValueError("Öğrenme oranı 0 ile 1 arasında olmalıdır.")
    started, cpu_started = time.perf_counter(), time.process_time()
    monitor = MemoryMonitor().start()
    try:
        tasks, schema, classes, skipped = neural_meta.build_tasks(workspace, source_names, target_name, test_size)
        per_iteration = min(2, len(tasks)) * inner_steps  # meta-eğitimle aynı toplam gradyan adımı
        X, y = training_set(tasks, schema, classes)
        weights, losses = pretrain(X, y, len(classes), hidden_size, iterations * per_iteration,
                                   LR_FACTOR * float(inner_lr), seed, record_every=per_iteration)
    finally:
        memory = monitor.stop()
    seconds, cpu = time.perf_counter() - started, time.process_time() - cpu_started
    bundle = {
        "format": neural_meta.FORMAT, "method": METHOD, "initialization_id": uuid.uuid4().hex,
        "comparison_group": uuid.uuid4().hex, "schema": schema, "classes": classes, "hidden_size": hidden_size,
        "weights": [p.tolist() for p in weights], "inner_lr": float(inner_lr), "pretrain_lr": LR_FACTOR * float(inner_lr),
        "inner_steps": inner_steps, "iterations": iterations, "pretrain_steps": iterations * per_iteration,
        "source_keys": [t["key"] for t in tasks], "source_families": [t["family"] for t in tasks],
        "source_names": [t["name"] for t in tasks], "heldout_target": str(target_name),
        "source_row_keys": sorted(set().union(*(t["row_keys"] for t in tasks))),
        "alignment_confirmed": True, "per_source_preprocessing": True, "class_balanced_batches": True,
        "meta_total_seconds": seconds, "meta_cpu_seconds": cpu, "meta_peak_rss_mb": memory["peak_rss_mb"],
        "created_at": storage.utc_now(), "environment": config.environment_info(),
    }
    storage.save_checkpoint(workspace.owner, METHOD, bundle)
    with _LOCK:
        _CACHE[workspace.owner] = bundle
    summary = pd.DataFrame([{"Yöntem": METHOD, "Kaynak_Sayısı": len(tasks), "Ortak_Öznitelik": len(schema),
                             "Meta_Hazırlık(s)": None, "Meta_Optimizasyon(s)": None, "Meta_Toplam(s)": seconds,
                             "Meta_CPU(s)": cpu, "Meta_Peak_RSS_MB": memory["peak_rss_mb"]}])
    trace = pd.DataFrame([{"Yöntem": METHOD, "Outer_İterasyon": i + 1, "Meta_Eğitim_Query_CE": loss}
                          for i, loss in enumerate(losses)])
    message = (f"Havuzlanmış ön eğitim tamamlandı ({MODEL}). Kaynaklar: {', '.join(t['name'] for t in tasks)}. "
               f"Hedef dışlandı: {target_name}. {len(y)} kaynak hasta, {iterations * per_iteration} gradyan adımı.\n"
               "Ön kayıtlı tekrarda meta başlangıçlardan daha iyi sonuç verdiği için taban çizgisi olarak önerilir. "
               "Pooled için iz değeri havuzlanmış eğitim kaybıdır, bağımsız test başarısı değildir.")
    if skipped:
        message += "\n" + "\n".join(skipped)
    return message, summary, trace


def train_selected(workspace, source_names, target_name, methods, confirmed, iterations=80, inner_steps=5,
                   inner_lr=0.02, outer_lr=0.05, hidden_size=16, support_per_class=16, query_per_class=8,
                   seed=config.RANDOM_STATE, test_size=0.2):
    """Arayüz girişi: meta yöntemleri neural_meta ile, Pooled'u bu modülle eğitir ve çıktıları birleştirir."""
    methods = list(dict.fromkeys(methods or []))
    meta_methods = [m for m in methods if m in neural_meta.METHODS]
    if not meta_methods and METHOD not in methods:
        raise ValueError("Reptile, FOMAML, MAML veya havuzlanmış ön eğitim (Pooled) seçin.")
    messages, costs, traces = [], [], []
    if meta_methods:
        message, cost, trace = neural_meta.train_initializations(
            workspace, source_names, target_name, meta_methods, confirmed, iterations, inner_steps, inner_lr,
            outer_lr, hidden_size, support_per_class, query_per_class, seed, test_size)
        messages.append(message), costs.append(cost), traces.append(trace)
    if METHOD in methods:
        message, cost, trace = train(workspace, source_names, target_name, confirmed, iterations, inner_steps,
                                     inner_lr, hidden_size, seed, test_size)
        messages.append(message), costs.append(cost), traces.append(trace)
    return "\n\n".join(messages), pd.concat(costs, ignore_index=True), pd.concat(traces, ignore_index=True)
