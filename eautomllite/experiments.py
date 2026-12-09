"""Deney akışları: Scout, final, tam tarama, HPO, XAI, tekrarlı dış değerlendirme,
nested CV, meta ablation ve tahmin.

Durum (dış bölmeler, Scout sonuçları) global değil, oturuma ait `Session`
nesnesinde tutulur; eşzamanlı kullanıcılar birbirinin deneyini ezmez.
"""
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import config, meta, neural_meta, neural_pooled, storage, xai
from .data import dataset_profile, prepare_prediction_frame
from .clinical import clinical_columns, clinical_table, positive_class
from .evaluation import (cv_splits, evaluate_models_cv, fit_and_test, make_task, measure, outer_split, paired_statistics,
                         report_tables, select_shortlist)
from .hpo import cv_score, tune
from .models import available_models, explainable_models, get_spec, hpo_models

SEED = config.RANDOM_STATE


@dataclass
class Session:
    splits: dict = field(default_factory=dict)
    scout: dict = field(default_factory=dict)


def metric_key(label):
    return config.SELECTION_METRICS.get(label, label if label in config.SELECTION_METRICS.values()
                                        else "f1_weighted")


def load_task(workspace, name):
    raw, dataset_meta = workspace.load_dataset(name)
    return make_task(raw, name, dataset_meta["target"]), dataset_meta


def get_split(session, task, test_size, seed=SEED):
    signature = f"{task.key}|{task.target}|{float(test_size):.6f}|{seed}"
    cached = session.splits.get(task.name)
    if cached and cached["signature"] == signature:
        return cached
    train_idx, test_idx = outer_split(task, test_size, seed)
    record = {"signature": signature, "train": train_idx, "test": test_idx, "test_size": float(test_size)}
    session.splits[task.name] = record
    return record


def resolve_pool(models, context):
    available = available_models(context)
    chosen = [m for m in (models or []) if m in available]
    return chosen or [m for m in available if not get_spec(m).needs_context]


def dropped_note(models, pool):
    dropped = [m for m in (models or []) if m not in pool]
    if not dropped:
        return ""
    return ("\n⚠️ Bu veri kümesi için kullanılamayan adaylar çıkarıldı (neural adaylarda kaynak/hedef örtüşmesi, "
            "şema ya da sınıf uyumsuzluğu veya eksik kütüphane): " + ", ".join(dropped))


def neural_in(pool):
    return [m for m in pool if m in neural_meta.MODEL_METHODS or m == neural_pooled.MODEL]


def _bar(frame, x, y, title, label):
    plot = frame.dropna(subset=[y]).copy()
    if plot.empty:
        return None
    plot["_text"] = plot[y].map(lambda v: f"{v:.3f}")
    figure = px.bar(plot, x=x, y=y, text="_text", title=title, labels={y: label})
    figure.update_traces(textposition="auto", cliponaxis=False)
    figure.update_layout(margin=dict(b=120), xaxis_tickangle=-30)
    return figure


def _importance_figure(table, title, top_n=20):
    plot = table.head(top_n).iloc[::-1]
    figure = px.bar(plot, x="importance", y="feature", orientation="h", title=title,
                    labels={"importance": "Önem", "feature": "Özellik"})
    figure.update_layout(height=max(350, 28 * len(plot) + 120))
    return figure


def _mb(value):
    return "ölçülemedi (psutil yok)" if value is None else f"{value:.1f} MB"


def _xy(task, indices):
    return task.X.iloc[indices], task.y[indices]


# ---------------------------------------------------------------------------
# Aktif meta önerisi ve Scout
# ---------------------------------------------------------------------------
def prepare_plan(session, workspace, name, test_size, top_k, models=None):
    task, _ = load_task(workspace, name)
    split = get_split(session, task, test_size)
    context = neural_meta.make_context(workspace.owner, task)
    pool = resolve_pool(models, context)
    return meta.plan_for_task(workspace.owner, task, split["train"], pool, top_k, neural_in(pool))


def run_scout(session, workspace, name, models, test_size, oversample, fraction_pct, metric_label, use_meta,
              top_k=3):
    task, _ = load_task(workspace, name)
    metric = metric_key(metric_label)
    split = get_split(session, task, test_size)
    context = neural_meta.make_context(workspace.owner, task)
    pool = resolve_pool(models, context)
    plan_text = "Meta önerisi kapalı; seçilen modellerle devam ediliyor." + dropped_note(models, pool)
    if use_meta:
        plan = meta.plan_for_task(workspace.owner, task, split["train"], pool, top_k, neural_in(pool))
        pool, plan_text = plan["chosen"], plan["summary"] + dropped_note(models, pool)

    fraction = float(fraction_pct) / 100.0
    train_idx = split["train"]
    n_rows = int(min(max(2, round(len(task.y) * fraction)), len(train_idx)))
    if n_rows < len(train_idx):
        subset, _ = train_test_split(train_idx, train_size=n_rows, random_state=SEED, stratify=task.y[train_idx])
        subset = np.sort(subset)
    else:
        subset = train_idx
    X, y = _xy(task, subset)
    with measure() as stage:
        table, splits = evaluate_models_cv(X, y, pool, metric=metric, oversample=oversample, context=context)
    shortlist = select_shortlist(table, top_k=2)
    table["Selected_Top2"] = table["Model"].isin(shortlist)
    table = neural_meta.cost_columns(table, context)
    session.scout[name] = {"signature": split["signature"], "table": table, "shortlist": shortlist,
                           "metric": metric, "fraction": fraction, "oversample": bool(oversample),
                           "test_size": float(test_size)}
    run_config = {"stage": "scout", "metric": metric, "fraction": fraction, "test_size": test_size,
                  "oversample": bool(oversample), "models": pool, "cv": f"{len(splits)} kat"}
    path = workspace.save_table(table, name, f"scout_{int(round(fraction * 100))}", run_config)
    feedback = meta.record_experience(workspace.owner, task, train_idx, table, metric,
                                      {"test_size": float(test_size), "scout_fraction": fraction,
                                       "cv_folds": len(splits), "split_signature": split["signature"]})
    storage.log_run(workspace.owner, name, "scout", {**run_config, "shortlist": shortlist, "stage_usage": stage})
    scores = table.set_index("Model")["Selection_Score"]
    summary = (f"{plan_text}\n\n✅ Scout tamamlandı: {name}\n"
               f"📊 Scout alt kümesi: {len(subset)}/{len(task.y)} satır (dış eğitim {len(train_idx)}; dış test "
               f"{len(split['test'])} satır Scout'ta kullanılmadı).\n"
               f"🔁 İç değerlendirme: {len(splits)} kat (Repeated Stratified CV); önişleme her katta yeniden fit edildi.\n"
               f"🎯 Seçim metriği: {metric_label}\n"
               f"🏆 Kısa liste (±{config.TIE_EPSILON} içinde önce süre, sonra bellek): "
               + (", ".join(f"{m} ({scores[m]:.4f})" for m in shortlist) or "bulunamadı") +
               f"\n🕒 Duvar: {stage['wall_sec']:.2f} s; CPU: {stage['cpu_sec']:.2f} s; tepe RSS: {_mb(stage['peak_rss_mb'])}\n"
               f"📁 {path}\n{feedback}")
    figure = _bar(table, "Model", "Selection_Score", f"Scout iç CV — {metric_label}", "Scout CV skoru")
    return summary, table, ", ".join(shortlist), figure


# ---------------------------------------------------------------------------
# Final eğitim ve tam tarama
# ---------------------------------------------------------------------------
def _fmt(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "—"
    return "—" if value != value else f"{value:.3f}"


def _package(task, dataset_meta, split, pipelines, best, metric, oversample, kind, extra=None):
    return {"format": "eautomllite_package_v2", "kind": kind, "dataset": task.name, "dataset_key": task.key,
            "target": task.target, "classes": task.classes, "feature_columns": list(task.X.columns),
            "pipelines": pipelines, "best_model": best, "risk_class": dataset_meta.get("risk_class"),
            "split": {"train": split["train"].tolist(), "test": split["test"].tolist(),
                      "signature": split["signature"], "test_size": split["test_size"]},
            "metric": metric, "oversample": bool(oversample), "environment": config.environment_info(),
            "created_at": storage.utc_now(), **(extra or {})}


def run_final(session, workspace, name):
    scout = session.scout.get(name)
    if not scout:
        raise ValueError("Bağımsız test kümesini seçim için kullanmamak adına önce bu veri kümesinde Scout çalıştırın.")
    task, dataset_meta = load_task(workspace, name)
    split = get_split(session, task, scout["test_size"])
    if split["signature"] != scout["signature"]:
        raise ValueError("Veri kümesi Scout'tan sonra değişmiş; Scout'u yeniden çalıştırın.")
    context = neural_meta.make_context(workspace.owner, task)
    X_train, y_train = _xy(task, split["train"])
    X_test, y_test = _xy(task, split["test"])
    positive, positive_label, positive_basis = positive_class(y_train, task.classes, dataset_meta.get("risk_class"))
    pipelines, rows, predictions = {}, [], {}
    with measure() as stage:
        for model in scout["shortlist"]:
            try:
                pipe, result, prediction = fit_and_test(model, X_train, y_train, X_test, y_test,
                                                        classes=task.classes, context=context,
                                                        oversample=scout["oversample"])
                result.update(clinical_columns(pipe, X_test, y_test, prediction, positive))
                pipelines[model], predictions[model] = pipe, prediction
                result["Error"] = ""
            except Exception as exc:  # noqa: BLE001
                result = {"Model": model, "Error": f"{type(exc).__name__}: {exc}"}
            rows.append(result)
    if not pipelines:
        raise RuntimeError("Kısa listedeki hiçbir model eğitilemedi: " + "; ".join(r["Error"] for r in rows))
    best = next(m for m in scout["shortlist"] if m in pipelines)  # Scout tie-break sırası; test seçim yapmaz
    results = pd.DataFrame(rows)
    scout_scores = scout["table"].set_index("Model")["Selection_Score"]
    results.insert(1, "Scout_Selection_Score", results["Model"].map(scout_scores))
    results = neural_meta.cost_columns(results, context)
    metric = scout["metric"]
    stem, _ = workspace.save_package(name, "final", _package(task, dataset_meta, split, pipelines, best, metric,
                                                             scout["oversample"], "final"))
    path = workspace.save_table(results, name, "final", {"stage": "final", "metric": metric,
                                                          "shortlist": scout["shortlist"]})
    report, confusion = report_tables(y_test, predictions[best], task.classes)
    best_metrics = results.set_index("Model").loc[best]
    clinical = clinical_table({k: best_metrics.get("Test_" + k) for k in
                               ("Sensitivity", "Specificity", "PPV", "NPV", "PR_AUC", "Brier", "Calibration_Slope",
                                "Calibration_In_The_Large", "Positive_Rate")}, positive_label, positive_basis)

    importance_figure, importance_note = None, ""
    if get_spec(best).explainable:
        try:
            importance = xai.original_importance(pipelines[best], X_train, y_train)
            importance_figure = _importance_figure(importance, f"Özellik önemi — {best} ({importance['source'].iloc[0]})")
        except Exception as exc:  # noqa: BLE001
            importance_note = f"Özellik önemi hesaplanamadı: {exc}"
    else:
        importance_note = "Seçilen neural aday için özellik önemi desteklenmiyor."

    comparison = results[["Model", "Scout_Selection_Score", f"Test_{metric}"]].melt(
        id_vars="Model", var_name="Değerlendirme", value_name="Skor")
    comparison_figure = px.bar(comparison, x="Model", y="Skor", color="Değerlendirme", barmode="group",
                               title="Scout iç CV ve dış test (farklı değerlendirme kümeleri)")
    best_row = results.set_index("Model").loc[best]
    storage.log_run(workspace.owner, name, "final", {"best_model": best, "metric": metric,
                                                     "test": best_row.get(f"Test_{metric}"), "usage": stage})
    summary = (f"✅ Final eğitim tamamlandı: {name}\n🏅 Kısa liste: {', '.join(scout['shortlist'])}\n"
               f"🏆 Scout iç doğrulaması ve tie-break kuralına göre seçilen model: {best}\n"
               f"📊 Seçilen modelin dış testi — {metric}: {best_row.get(f'Test_{metric}'):.4f}, "
               f"F1 weighted: {best_row.get('Test_f1_weighted'):.4f}\n"
               f"🩺 Klinik ölçütler pozitif sınıf '{positive_label}' ({positive_basis}) için: duyarlılık "
               f"{_fmt(best_row.get('Test_Sensitivity'))}, özgüllük {_fmt(best_row.get('Test_Specificity'))}, "
               f"PR-AUC {_fmt(best_row.get('Test_PR_AUC'))}\n"
               f"ℹ️ Dış test seçimde kullanılmadı; yalnızca raporlandı.\n"
               f"🕒 Duvar: {stage['wall_sec']:.2f} s; CPU: {stage['cpu_sec']:.2f} s\n"
               f"📦 Paket: {stem}\n📁 {path}\n{importance_note}")
    return summary, results, report, confusion, clinical, stem, importance_figure, comparison_figure


def run_full_benchmark(session, workspace, name, models, oversample, metric_label, test_size):
    task, dataset_meta = load_task(workspace, name)
    metric = metric_key(metric_label)
    scout = session.scout.get(name)
    if scout:
        test_size = scout["test_size"]
    split = get_split(session, task, test_size)
    context = neural_meta.make_context(workspace.owner, task)
    pool = resolve_pool(models, context)
    X_train, y_train = _xy(task, split["train"])
    X_test, y_test = _xy(task, split["test"])
    positive = positive_class(y_train, task.classes, dataset_meta.get("risk_class"))[0]
    with measure() as stage:
        table, splits = evaluate_models_cv(X_train, y_train, pool, metric=metric, oversample=oversample,
                                           context=context)
        test_rows = []
        for model in pool:
            try:
                pipe, result, prediction = fit_and_test(model, X_train, y_train, X_test, y_test, classes=task.classes,
                                                        context=context, oversample=oversample)
                result.update(clinical_columns(pipe, X_test, y_test, prediction, positive))
            except Exception as exc:  # noqa: BLE001
                result = {"Model": model, "Test_Error": f"{type(exc).__name__}: {exc}"}
            test_rows.append(result)
    table = table.merge(pd.DataFrame(test_rows), on="Model", how="left", suffixes=("", "_final"))
    if scout and scout["signature"] == split["signature"]:
        scout_scores = scout["table"].set_index("Model")["Selection_Score"]
        table.insert(1, "Scout_CV_Score", table["Model"].map(scout_scores))
        table.insert(2, "Scout_vs_Full_CV_Delta", table["Scout_CV_Score"] - table["Selection_Score"])
    table = neural_meta.cost_columns(table.sort_values("Selection_Score", ascending=False, na_position="last"),
                                     context)
    path = workspace.save_table(table, name, "all_models_cv_outer_test",
                                {"stage": "full_benchmark", "metric": metric, "cv_folds": len(splits)})
    storage.log_run(workspace.owner, name, "full_benchmark", {"metric": metric, "models": pool, "usage": stage})
    summary = (f"✅ Tam tarama: dış eğitimin tamamında {len(splits)} katlı tekrarlı Stratified CV + tek dış test.\n"
               f"📊 Dış eğitim {len(y_train)}, dış test {len(y_test)} satır; {len(pool)} model.\n"
               f"⚠️ Sıralama iç CV skoruna ({metric_label}) göredir; test sütunları yalnızca rapordur.\n"
               f"🕒 Duvar: {stage['wall_sec']:.2f} s; CPU: {stage['cpu_sec']:.2f} s\n📁 {path}")
    return summary, table


# ---------------------------------------------------------------------------
# HPO deneyi (dış bölme önce; HPO yalnızca dış eğitimde)
# ---------------------------------------------------------------------------
def run_hpo_experiment(session, workspace, name, model, method, n_trials, timeout, use_meta, metric_label,
                       test_size, oversample=False):
    task, dataset_meta = load_task(workspace, name)
    metric = metric_key(metric_label)
    split = get_split(session, task, test_size)
    note = ""
    if use_meta:
        candidates = hpo_models()
        plan = meta.plan_for_task(workspace.owner, task, split["train"], candidates, top_k=len(candidates))
        model = next((m for m in plan["ordered"] if m in candidates), model)
        note = f"🧠 Meta önerisiyle seçilen model: {model} ({plan['method']})\n"
    if not get_spec(model).hpo_space:
        raise ValueError(f"{model} için HPO uzayı tanımlı değil.")
    X_train, y_train = _xy(task, split["train"])
    X_test, y_test = _xy(task, split["test"])
    result = tune(model, X_train, y_train, method, n_trials, timeout, metric=metric, oversample=oversample)
    _, base, _ = fit_and_test(model, X_train, y_train, X_test, y_test, oversample=oversample)
    tuned_pipe, tuned, _ = fit_and_test(model, X_train, y_train, X_test, y_test, params=result["best_params"],
                                        oversample=oversample)
    key = f"Test_{metric}"
    gain = tuned[key] - base[key]
    stem, _ = workspace.save_package(name, f"hpo_{model}", _package(
        task, dataset_meta, split, {model: tuned_pipe}, model, metric, oversample, "hpo",
        {"hpo": {k: v for k, v in result.items() if k != "errors"}}))
    storage.log_improvement(workspace.owner, name, "HPO", method, model, base[key], tuned[key],
                            {**result, "metric": metric, "test_size": float(test_size)})
    table = pd.DataFrame([
        {"Koşul": "Varsayılan", "İç_CV": result["baseline_score"], **{k: v for k, v in base.items() if k != "Model"}},
        {"Koşul": f"{method} sonrası", "İç_CV": result["best_score"],
         **{k: v for k, v in tuned.items() if k != "Model"}},
    ])
    workspace.save_table(table, name, f"hpo_{model}", {"stage": "hpo", **{k: v for k, v in result.items()
                                                                         if k != "errors"}})
    cv_gain = result["cv_gain"]
    errors = ("\n⚠️ Başarısız deneme örnekleri: " + " | ".join(result["errors"])) if result["errors"] else ""
    summary = (f"{note}✅ HPO tamamlandı: {model} — {method}\n"
               f"🔁 Değerlendirilen deneme: {result['evaluated_trials']}, başarısız: {result['failed_trials']}; "
               f"{result['n_splits']} katlı karıştırılmış Stratified CV (yalnızca dış eğitim)\n"
               f"📌 İç CV: varsayılan {result['baseline_score']:.4f} → en iyi "
               f"{result['best_score'] if result['best_score'] is not None else float('nan'):.4f}"
               f" (fark {cv_gain if cv_gain is not None else float('nan'):+.4f})\n"
               f"🧪 Dış test ({metric}): varsayılan {base[key]:.4f} → HPO {tuned[key]:.4f} (gain {gain:+.4f})\n"
               f"ℹ️ Dış test HPO sırasında hiç görülmedi; iki model aynı bölmede bir kez değerlendirildi.\n"
               f"⚙️ En iyi parametreler: {json.dumps(result['best_params'], ensure_ascii=False, default=str)}\n"
               f"📦 Paket: {stem}{errors}")
    return summary, table


# ---------------------------------------------------------------------------
# XAI
# ---------------------------------------------------------------------------
XAI_METHODS = ["SHAP Global", "LIME Local", "SHAP-LIME Compare", "Uzman Destekli SHAP"]


def run_xai(workspace, package_stem, method, top_k, model_type, lime_index, expert_path=None, lambda_model=0.7):
    package = workspace.load_package(package_stem)
    task, dataset_meta = load_task(workspace, package["dataset"])
    if task.key != package["dataset_key"]:
        raise ValueError("Paketin veri kümesi değişmiş; final eğitimi yeniden çalıştırın.")
    split = {"train": np.asarray(package["split"]["train"]), "test": np.asarray(package["split"]["test"]),
             "signature": package["split"]["signature"], "test_size": package["split"]["test_size"]}
    X_train, y_train = _xy(task, split["train"])
    X_test, y_test = _xy(task, split["test"])
    top_k = max(1, min(int(top_k), X_train.shape[1]))

    if method in ("LIME Local", "SHAP-LIME Compare"):
        best = package["best_model"]
        if not get_spec(best).explainable:
            raise ValueError(f"{best} için LIME/SHAP desteklenmiyor.")
        if not config.LIME_AVAILABLE:
            raise RuntimeError("LIME yüklü değil.")
        pipe = package["pipelines"][best]
        if method == "LIME Local":
            table, used = xai.lime_local(pipe, X_train, lime_index, top_k, task.classes)
            return (f"✅ LIME Local — {best}\nAçıklanan örnek: dış eğitim içindeki {used}. satır\n"
                    "LIME tekil örnek düzeyinde açıklama üretir; yeniden eğitim yapmaz."), table
        return xai.shap_lime_compare(pipe, X_train, y_train, top_k, lime_index, task.classes)

    if method not in ("SHAP Global", "Uzman Destekli SHAP"):
        raise ValueError(f"Bilinmeyen XAI yöntemi: {method}")
    if model_type not in explainable_models():
        raise ValueError(f"{model_type} XAI yeniden eğitimi için uygun değil.")
    oversample = package.get("oversample", False)
    metric = package.get("metric", "f1_weighted")
    key = f"Test_{metric}"
    # 1) Tüm özelliklerle model ve önemler: yalnızca dış eğitim
    full_pipe, full, _ = fit_and_test(model_type, X_train, y_train, X_test, y_test, oversample=oversample)
    importance = xai.original_importance(full_pipe, X_train, y_train)
    rank_column = "importance"
    if method == "Uzman Destekli SHAP":
        if not expert_path:
            raise ValueError("Uzman özellik önem CSV dosyası yükleyin (feature, expert_score, expert_note).")
        importance = xai.fuse_with_expert(importance, xai.load_expert_scores(expert_path), lambda_model)
        rank_column = "final_importance"
    selected = importance.sort_values(rank_column, ascending=False)["feature"].head(top_k).tolist()
    # 2) Top-K ile yeniden eğitim; aynı dış testte bir kez değerlendirme
    sub_pipe, sub, _ = fit_and_test(model_type, X_train[selected], y_train, X_test[selected], y_test,
                                    oversample=oversample)
    gain = sub[key] - full[key]
    stem, _ = workspace.save_package(task.name, f"xai_{model_type}_top{top_k}", _package(
        task, dataset_meta, split, {model_type: sub_pipe}, model_type, metric, oversample, "xai",
        {"selected_features": selected, "xai_method": method}))
    storage.log_improvement(workspace.owner, task.name, "XAI", method, model_type, full[key], sub[key],
                            {"top_k": top_k, "selected": selected, "metric": metric,
                             "lambda_model": lambda_model if method == "Uzman Destekli SHAP" else None})
    importance["selected_top_k"] = importance["feature"].isin(selected)
    workspace.save_table(importance, task.name, f"xai_{model_type}_top{top_k}_importance",
                         {"method": method, "top_k": top_k})
    summary = (f"✅ {method}: {model_type}, Top-{top_k}\nÖnem kaynağı: {importance['source'].iloc[0]}\n"
               f"Seçilen özellikler: {selected}\n"
               f"🧪 Dış test ({metric}): tüm özellikler {full[key]:.4f} → Top-{top_k} {sub[key]:.4f} "
               f"(gain {gain:+.4f})\n"
               "ℹ️ Önemler ve seçim yalnızca dış eğitimle yapıldı; iki model aynı dış testte bir kez değerlendirildi.\n"
               f"📦 Paket: {stem}")
    return summary, importance


# ---------------------------------------------------------------------------
# Tekrarlı dış değerlendirme, nested CV, meta ablation
# ---------------------------------------------------------------------------
def run_repeated_external(workspace, name, models, test_size, n_repeats, oversample, metric_label):
    task, _ = load_task(workspace, name)
    metric = metric_key(metric_label)
    context = neural_meta.make_context(workspace.owner, task)
    pool = resolve_pool(models, context)
    detail, repeats = [], []
    for repeat in range(int(n_repeats)):
        seed = SEED + repeat
        train_idx, test_idx = outer_split(task, test_size, seed)
        X_train, y_train = _xy(task, train_idx)
        X_test, y_test = _xy(task, test_idx)
        with measure() as usage:
            cv_table, _ = evaluate_models_cv(X_train, y_train, pool, n_repeats=1, seed=seed, metric=metric,
                                             oversample=oversample, context=context)
            selected = (select_shortlist(cv_table, 1) or [None])[0]
            for model in pool:
                row = {"repeat": repeat + 1, "seed": seed, "model": model, "selected_by_cv": model == selected,
                       "inner_cv": cv_table.set_index("Model").loc[model, "Selection_Score"]}
                try:
                    _, result, _ = fit_and_test(model, X_train, y_train, X_test, y_test, context=context,
                                                oversample=oversample, seed=seed)
                    row.update({k: v for k, v in result.items() if k != "Model"})
                except Exception as exc:  # noqa: BLE001
                    row["error"] = str(exc)
                detail.append(row)
        selected_row = next((r for r in detail if r["repeat"] == repeat + 1 and r["selected_by_cv"]), {})
        repeats.append({"repeat": repeat + 1, "seed": seed, "selected_model": selected,
                        "selected_test": selected_row.get(f"Test_{metric}"), "wall_sec": usage["wall_sec"],
                        "cpu_sec": usage["cpu_sec"], "peak_rss_mb": usage["peak_rss_mb"]})
    detail = pd.DataFrame(detail)
    column = f"Test_{metric}"
    aggregate = (detail.groupby("model").agg(mean_test=(column, "mean"), std_test=(column, "std"),
                                             mean_inner_cv=("inner_cv", "mean"),
                                             selected_count=("selected_by_cv", "sum"))
                 .reset_index().sort_values("mean_inner_cv", ascending=False))
    repeats = pd.DataFrame(repeats)
    workspace.save_table(detail, name, "repeated_external_detail", {"metric": metric, "n_repeats": n_repeats})
    path = workspace.save_table(aggregate, name, "repeated_external_agg", {"metric": metric})
    storage.log_run(workspace.owner, name, "repeated_external", {"metric": metric, "n_repeats": int(n_repeats)})
    summary = (f"✅ Tekrarlı stratified dış değerlendirme ({n_repeats} tekrar).\n"
               f"Seçim her tekrarda yalnızca dış eğitim iç CV ile yapıldı ({metric_label}).\n"
               f"Seçilen modelin ortalama dış testi: {repeats['selected_test'].mean():.4f} "
               f"± {repeats['selected_test'].std():.4f}\n📁 {path}")
    return summary, aggregate, detail


def run_nested_cv(workspace, name, models, outer_splits, use_hpo, n_trials, oversample, metric_label):
    """Önişleme Pipeline içinde olduğundan her dış katta yapısal olarak sızıntısızdır."""
    task, _ = load_task(workspace, name)
    metric = metric_key(metric_label)
    context = neural_meta.make_context(workspace.owner, task)
    pool = resolve_pool(models, context)
    k = int(min(outer_splits, np.bincount(task.y).min()))
    if k < 2:
        raise ValueError("Nested CV için sınıf başına en az iki örnek gerekir.")
    method = "Optuna" if config.OPTUNA_AVAILABLE else "Random Search"
    inner_rows, outer_rows = [], []
    for fold, (train_idx, test_idx) in enumerate(
            StratifiedKFold(k, shuffle=True, random_state=SEED).split(task.X, task.y), start=1):
        X_train, y_train = _xy(task, train_idx)
        X_test, y_test = _xy(task, test_idx)
        best = (None, -np.inf, {})
        for model in pool:
            try:
                if use_hpo and get_spec(model).hpo_space:
                    result = tune(model, X_train, y_train, method, n_trials, metric=metric, context=context,
                                  oversample=oversample)
                    score, params = result["best_score"], result["best_params"]
                else:
                    score = cv_score(model, {}, X_train, y_train, splits=cv_splits(y_train), metric=metric,
                                     seed=SEED, context=context, oversample=oversample)
                    params = {}
                inner_rows.append({"outer_fold": fold, "model": model, "inner_score": score,
                                   "params": json.dumps(params, default=str)})
                if score is not None and score > best[1]:
                    best = (model, score, params)
            except Exception as exc:  # noqa: BLE001
                inner_rows.append({"outer_fold": fold, "model": model, "inner_score": None, "error": str(exc)})
        if best[0] is None:
            raise RuntimeError(f"Dış kat {fold} için model seçilemedi.")
        _, result, _ = fit_and_test(best[0], X_train, y_train, X_test, y_test, params=best[2], context=context,
                                    oversample=oversample)
        outer_rows.append({"outer_fold": fold, "selected_model": best[0], "inner_best": best[1],
                           **{k2: v for k2, v in result.items() if k2 != "Model"},
                           "params": json.dumps(best[2], default=str)})
    outer = pd.DataFrame(outer_rows)
    column = f"Test_{metric}"
    workspace.save_table(pd.DataFrame(inner_rows), name, "nested_cv_inner", {"metric": metric, "hpo": use_hpo})
    path = workspace.save_table(outer, name, "nested_cv_outer", {"metric": metric, "hpo": use_hpo})
    storage.log_run(workspace.owner, name, "nested_cv", {"metric": metric, "k": k, "hpo": bool(use_hpo)})
    summary = (f"✅ Nested CV ({k} dış kat, iç {'HPO: ' + method if use_hpo else 'varsayılan CV'}).\n"
               f"Dış test {metric_label}: {outer[column].mean():.4f} ± {outer[column].std():.4f}\n"
               f"Seçim sıklığı: {outer['selected_model'].value_counts().to_dict()}\n"
               f"Önişleme her dış ve iç katta yalnızca eğitim bölümüne fit edildi.\n📁 {path}")
    return summary, outer, pd.DataFrame(inner_rows)


def run_meta_ablation(workspace, name, models, test_size, n_repeats, oversample, top_k, metric_label):
    """Eşleştirilmiş: no-meta tüm adayları, meta yalnızca önerilenleri iç CV ile tarar; ikisi aynı testte."""
    task, _ = load_task(workspace, name)
    metric = metric_key(metric_label)
    context = neural_meta.make_context(workspace.owner, task)
    pool = resolve_pool(models, context)
    history = meta.load_history(workspace.owner)
    rows = []
    for repeat in range(int(n_repeats)):
        seed = SEED + repeat
        train_idx, test_idx = outer_split(task, test_size, seed)
        X_train, y_train = _xy(task, train_idx)
        X_test, y_test = _xy(task, test_idx)
        profile = dataset_profile(task.frame.iloc[train_idx], task.target, task.name, task.key)
        plan = meta.recommend(profile, history, pool, top_k, neural_in(pool), exclude_keys={task.key},
                              exclude_families={task.family})
        # Aynı katlarda bir kez hesaplanan CV; meta koşulunun skorları bu tablonun alt kümesidir.
        cv_table, _ = evaluate_models_cv(X_train, y_train, pool, n_repeats=1, seed=seed, metric=metric,
                                         oversample=oversample, context=context)
        no_meta = (select_shortlist(cv_table, 1) or [None])[0]
        meta_table = cv_table[cv_table["Model"].isin(plan["chosen"])]
        with_meta = (select_shortlist(meta_table, 1) or [None])[0]
        tested = {}
        for model in {m for m in (no_meta, with_meta) if m}:
            _, result, _ = fit_and_test(model, X_train, y_train, X_test, y_test, context=context,
                                        oversample=oversample, seed=seed)
            tested[model] = result[f"Test_{metric}"]
        cost = cv_table.set_index("Model")["Fit_Time_Sum(s)"]
        rows.append({"repeat": repeat + 1, "seed": seed, "meta_sources": plan["n_sources"],
                     "meta_candidates": "|".join(plan["chosen"]), "no_meta_model": no_meta,
                     "meta_model": with_meta, "no_meta_test": tested.get(no_meta),
                     "meta_test": tested.get(with_meta),
                     "no_meta_cv_fit_sec": float(cost.sum()),
                     "meta_cv_fit_sec": float(cost[cost.index.isin(plan["chosen"])].sum()) + plan["seconds"]})
    detail = pd.DataFrame(rows)
    valid = detail.dropna(subset=["no_meta_test", "meta_test"])
    stats = paired_statistics(valid["no_meta_test"], valid["meta_test"])
    saving = 1 - valid["meta_cv_fit_sec"].sum() / max(valid["no_meta_cv_fit_sec"].sum(), 1e-12)
    summary_table = pd.DataFrame([{**stats, "mean_no_meta": valid["no_meta_test"].mean(),
                                   "mean_meta": valid["meta_test"].mean(), "cv_cost_saving": saving,
                                   "metric": metric}])
    workspace.save_table(detail, name, "meta_ablation_detail", {"metric": metric, "top_k": top_k})
    storage.log_improvement(workspace.owner, name, "Meta", "Aktif meta", "Meta-öneri",
                            valid["no_meta_test"].mean(), valid["meta_test"].mean(),
                            {**stats, "cv_cost_saving": saving, "metric": metric})
    plot = detail.melt(id_vars="repeat", value_vars=["no_meta_test", "meta_test"], var_name="Koşul",
                       value_name="Dış test")
    figure = px.line(plot, x="repeat", y="Dış test", color="Koşul", markers=True,
                     title="Eşleştirilmiş Meta / No-Meta dış değerlendirme")
    fmt = (lambda v: "—" if v is None else f"{v:.4f}")
    text = (f"✅ Meta ablation ({len(valid)} geçerli eşleşme, metrik {metric_label}).\n"
            f"Ortalama fark (meta − no-meta): {fmt(stats['mean_diff'])}, %95 bootstrap GA "
            f"[{fmt(stats['ci_low'])}, {fmt(stats['ci_high'])}], Wilcoxon p={fmt(stats['wilcoxon_p'])}\n"
            f"Kazanma/kaybetme/eşitlik: {stats['wins']}/{stats['losses']}/{stats['ties']}\n"
            f"İç CV fit maliyetinde tasarruf: {saving:.1%}\n"
            "Meta önerileri her tekrarda yalnızca o tekrarın dış eğitiminden ve bu veri kümesi hariç geçmişten üretildi."
            + ("\n⚠️ Geçmiş yok: meta koşulu başlangıç portföyüne indirgenmiştir." if detail["meta_sources"].max() == 0
               else "") + ("\n⚠️ 5'ten az tekrar: Wilcoxon testi hesaplanmadı." if len(valid) < 5 else ""))
    return text, detail, summary_table, figure


def improvements_summary(owner):
    frame = storage.load_improvements(owner)
    if frame.empty:
        return "ℹ️ Henüz HPO / XAI / Meta iyileştirme kaydı yok.", frame, frame, None
    frame["gain"] = pd.to_numeric(frame["gain"], errors="coerce")
    grouped = (frame.groupby(["kind", "method", "model"], dropna=False)["gain"]
               .agg(mean_gain="mean", median_gain="median", count="count",
                    positive_rate=lambda s: float((s > 1e-6).mean()))
               .reset_index().sort_values("mean_gain", ascending=False))
    grouped["Etiket"] = grouped["kind"] + " | " + grouped["method"].fillna("") + " | " + grouped["model"].fillna("")
    figure = _bar(grouped, "Etiket", "mean_gain", "Ortalama dış test kazancı", "Ortalama gain")
    text = "\n".join(f"{kind}: ortalama gain {g['gain'].mean():+.4f} ({g['gain'].count()} kayıt)"
                     for kind, g in frame.groupby("kind"))
    text += "\nTüm gain değerleri aynı dış bölmede, temel ve iyileştirilmiş koşulun tek seferlik test farkıdır."
    return text, grouped.drop(columns="Etiket"), frame.drop(columns="details_json"), figure


# ---------------------------------------------------------------------------
# Tahmin
# ---------------------------------------------------------------------------
def _confidence_level(value):
    return "Yüksek" if value >= 0.85 else "Orta" if value >= 0.65 else "Düşük"


def predict(workspace, package_stem, model_name, frame):
    package = workspace.load_package(package_stem)
    model_name = model_name if model_name in package["pipelines"] else package["best_model"]
    pipe = package["pipelines"][model_name]
    X = prepare_prediction_frame(frame, package["target"])
    probabilities = np.asarray(pipe.predict_proba(X))
    labels = [package["classes"][int(c)] for c in pipe.classes_]
    best = probabilities.argmax(axis=1)
    output = pd.DataFrame({"prediction": [labels[i] for i in best],
                           "confidence_score": probabilities.max(axis=1)})
    output["confidence_level"] = output["confidence_score"].map(_confidence_level)
    output["used_model"] = model_name
    for i, label in enumerate(labels):
        output[f"prob_{label}"] = probabilities[:, i]
    return output, doctor_advice(output, package.get("risk_class"))


def doctor_advice(predictions, risk_class=None):
    lines = ["⚠️ Bu sistem yalnızca karar destek amaçlıdır; kesin tanı yerine geçmez.",
             "👨‍⚕️ Sonuçlar doktor / uzman hekim değerlendirmesiyle birlikte yorumlanmalıdır."]
    counts = predictions["prediction"].astype(str).value_counts()
    lines.append("📌 Tahmin dağılımı: " + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    lines.append(f"📊 Ortalama güven skoru: {predictions['confidence_score'].mean():.3f}")
    if risk_class:
        risky = predictions["prediction"].astype(str) == str(risk_class)
        ratio = float(risky.mean())
        confident = float((predictions.loc[risky, "confidence_score"] >= 0.85).mean()) if risky.any() else 0.0
        lines.append(f"🎯 Risk sınıfı ('{risk_class}') tahmin oranı: {ratio:.1%}")
        if ratio >= 0.5:
            lines.append("🚨 Riskli çıktı yoğun; gecikmeden uzman görüşü alınması önerilir." if confident >= 0.5
                         else "⚠️ Riskli çıktı oranı yüksek; kısa sürede klinik değerlendirme önerilir.")
        elif ratio > 0:
            lines.append("🩺 Riskli sınıf tahmini olan kayıtlar için hekim kontrolü önerilir.")
        else:
            lines.append("✅ Risk sınıfı tahmini yok; yine de klinik bulgular önceliklidir.")
    else:
        lines.append("ℹ️ Bu veri kümesi için risk sınıfı tanımlanmadığından risk yorumu yapılmadı "
                     "(Önişleme sekmesinde seçilebilir).")
    lines.append("📄 Laboratuvar, görüntüleme ve fizik muayene ile birlikte değerlendirme yapılmalıdır.")
    return "\n".join(lines)


def parse_record(text, feature_columns):
    raw = str(text or "").strip()
    if not raw:
        raise ValueError("Tek kayıt için JSON, key=value veya virgülle ayrılmış değer girin.")
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    if parsed is None:
        if "=" in raw:
            parsed = {}
            for part in raw.split(","):
                if "=" in part:
                    key, value = part.split("=", 1)
                    parsed[key.strip()] = value.strip()
        else:
            parsed = [p.strip() for p in raw.split(",")]
    if isinstance(parsed, list):
        if len(parsed) != len(feature_columns):
            raise ValueError(f"{len(feature_columns)} değer bekleniyor ({', '.join(feature_columns)}); "
                             f"{len(parsed)} girildi.")
        parsed = dict(zip(feature_columns, parsed))
    if not isinstance(parsed, dict):
        raise ValueError("Girdi çözümlenemedi.")
    row = {column: parsed.get(column, np.nan) for column in feature_columns}
    frame = pd.DataFrame([row])
    for column in frame.columns:
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.notna().all():
            frame[column] = converted
    return frame
