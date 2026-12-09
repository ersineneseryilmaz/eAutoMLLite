"""Gradio arayüzü. İş mantığı experiments/meta/neural_meta modüllerindedir;
buradaki fonksiyonlar yalnızca girdi/çıktı eşlemesi yapar.

Her kullanıcı/oturum kendi `Workspace` ve `Session` nesnesiyle çalışır.
"""
import functools
import os

import gradio as gr
import pandas as pd
import plotly.express as px

from . import config, meta, neural_meta, neural_pooled, storage
from . import experiments as ex
from .data import prepare_frame, quality_summary, standardize_columns, suggest_target_candidates
from .hpo import HPO_METHODS
from .models import default_models, explainable_models, hpo_models, standard_models
from .workspace import Workspace, cleanup_anonymous_workspaces, safe_name

METRIC_CHOICES = list(config.SELECTION_METRICS)


def _path(file):
    if file is None:
        return None
    return file if isinstance(file, str) else getattr(file, "name", None)


def guarded(extra_outputs=0):
    """Hata mesajını ilk çıktıya yazar; diğer çıktılara dokunmaz."""
    def decorator(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - kullanıcıya gösterilir ve günlüğe yazılır
                if isinstance(exc, ValueError):
                    config.logger.info("%s: %s", function.__name__, exc)
                else:
                    config.logger.exception("%s başarısız", function.__name__)
                message = f"❌ {exc}"
                return (message,) + (gr.update(),) * extra_outputs if extra_outputs else message
        return wrapper
    return decorator


def model_choices(owner):
    return standard_models() + neural_meta.available_names(owner) + neural_pooled.available_names(owner)


def dataset_update(workspace, preferred=None, current=None, multiselect=False):
    names = workspace.list_datasets()
    if multiselect:
        return gr.update(choices=names, value=[n for n in (current or []) if n in names])
    value = preferred if preferred in names else current if current in names else (names[0] if names else None)
    return gr.update(choices=names, value=value)


def package_update(workspace, preferred=None, current=None):
    names = workspace.list_packages()
    value = preferred if preferred in names else current if current in names else (names[0] if names else None)
    return gr.update(choices=names, value=value)


# ---------------------------------------------------------------------------
# Veri & önişleme
# ---------------------------------------------------------------------------
def on_file_change(file):
    path = _path(file)
    if not path:
        return gr.update(choices=[], value=None), gr.update(choices=[], value=None)
    frame = standardize_columns(pd.read_csv(path))
    suggestions = suggest_target_candidates(frame)
    ordered = suggestions + [c for c in frame.columns if c not in suggestions]
    return gr.update(choices=ordered, value=suggestions[0] if suggestions else None), \
        gr.update(choices=[], value=None)


def on_target_change(file, target):
    path = _path(file)
    if not path or not target:
        return gr.update(choices=[], value=None)
    frame = standardize_columns(pd.read_csv(path))
    if target not in frame.columns:
        return gr.update(choices=[], value=None)
    values = sorted(frame[target].dropna().astype(str).unique().tolist())
    return gr.update(choices=values if len(values) <= 50 else [], value=None)


@guarded(4)
def preprocess(file, target, risk_class, dataset_name, request: gr.Request):
    path = _path(file)
    if not path:
        raise ValueError("Lütfen bir CSV dosyası yükleyin.")
    if not target:
        raise ValueError("Hedef sütun seçilmeden önişleme tamamlanmaz.")
    workspace = Workspace.from_request(request)
    raw = pd.read_csv(path)
    name = safe_name(dataset_name or os.path.splitext(os.path.basename(path))[0])
    frame, report = prepare_frame(raw, target)
    if frame[target].nunique() < 2:
        raise ValueError("Hedef sütunda en az iki sınıf olmalı.")
    workspace.save_dataset(frame, name, target, risk_class or None, report)
    counts = frame[target].astype(str).value_counts().rename_axis("Sınıf").reset_index(name="Adet")
    figure = px.bar(counts, x="Sınıf", y="Adet", text="Adet", title=f"Sınıf dağılımı ({target})")
    message = (f"✅ Veri temizliği tamamlandı: {name}\n"
               "Eksik değer doldurma, kategorik kodlama ve ölçekleme her eğitim katında ayrıca fit edilir.\n"
               f"Kaldırılan kopya sütunlar: {report['removed_duplicates']}\n"
               f"Kaldırılan ID sütunları: {list(report['removed_ids'])}\n"
               f"Hedef: {target}; risk sınıfı: {risk_class or 'tanımlanmadı'}\n"
               "🔒 Veri yalnızca sizin çalışma alanınızda saklanır; 'Kayıtlar & Veri' sekmesinden silebilirsiniz.")
    return message, frame.head(10), figure, quality_summary(frame, target, report), name


def refresh_after_prepare(preferred, request: gr.Request):
    workspace = Workspace.from_request(request)
    single = [dataset_update(workspace, preferred) for _ in range(10)]
    return (*single, dataset_update(workspace, multiselect=True), dataset_update(workspace, preferred),
            package_update(workspace), package_update(workspace))


@guarded(5)
def auto_plan(name, preprocess_message, enabled, test_size, top_k, session, request: gr.Request):
    if not enabled or not name or not str(preprocess_message).startswith("✅"):
        return "Meta akışı kapalı veya önişleme tamamlanmadı.", pd.DataFrame(), pd.DataFrame(), \
            gr.update(), gr.update(), session
    workspace = Workspace.from_request(request)
    plan = ex.prepare_plan(session, workspace, name, test_size, top_k)
    return plan["summary"], plan["table"], plan["neighbors"], gr.update(value=plan["chosen"]), \
        gr.update(value=True), session


@guarded(4)
def auto_scout(name, run_flag, plan_summary, models, oversample, fraction, metric, test_size, top_k, session,
               request: gr.Request):
    if not run_flag or not name or not models or str(plan_summary).startswith(("❌", "Meta akışı kapalı")):
        return "Otomatik Scout çalıştırılmadı. Hızlı Eğitim sekmesinden devam edebilirsiniz.", None, "", None, \
            session
    workspace = Workspace.from_request(request)
    summary, table, shortlist, figure = ex.run_scout(session, workspace, name, models, test_size, oversample,
                                                     fraction, metric, True, top_k)
    return summary, table, shortlist, figure, session


# ---------------------------------------------------------------------------
# Eğitim
# ---------------------------------------------------------------------------
@guarded(4)
def scout(name, models, test_size, oversample, fraction, metric, use_meta, top_k, session, request: gr.Request):
    workspace = Workspace.from_request(request)
    summary, table, shortlist, figure = ex.run_scout(session, workspace, name, models, test_size, oversample,
                                                     fraction, metric, use_meta, top_k)
    return summary, table, shortlist, figure, session


@guarded(8)
def final(name, session, request: gr.Request):
    workspace = Workspace.from_request(request)
    summary, results, report, confusion, clinical, stem, importance, comparison = ex.run_final(session, workspace,
                                                                                                name)
    return summary, results, report, confusion, clinical, stem, importance, comparison, session


@guarded(2)
def full_benchmark(name, models, oversample, metric, test_size, session, request: gr.Request):
    workspace = Workspace.from_request(request)
    summary, table = ex.run_full_benchmark(session, workspace, name, models, oversample, metric, test_size)
    return summary, table, session


def refresh_packages(preferred, current_pred, current_xai, request: gr.Request):
    workspace = Workspace.from_request(request)
    return package_update(workspace, preferred, current_pred), package_update(workspace, preferred, current_xai)


def refresh_one(current, request: gr.Request):
    return dataset_update(Workspace.from_request(request), current=current)


def refresh_models(request: gr.Request):
    choices = model_choices(Workspace.from_request(request).owner)
    defaults = [m for m in default_models() if m in choices]
    return (gr.update(choices=choices, value=defaults), gr.update(choices=choices, value=choices),
            gr.update(choices=choices, value=defaults), gr.update(choices=choices, value=defaults),
            gr.update(choices=choices, value=defaults))


def on_load(request: gr.Request):
    workspace = Workspace.from_request(request)
    owner_text = ("👤 Oturum: yerel kullanım" if workspace.owner == "local"
                  else f"👤 Çalışma alanı: {workspace.owner.split(':', 1)[0]} (verileriniz yalnızca size görünür)")
    return (owner_text, *refresh_after_prepare(None, request), *refresh_models(request))


# ---------------------------------------------------------------------------
# Tahmin ve XAI
# ---------------------------------------------------------------------------
@guarded(1)
def package_models(stem, request: gr.Request):
    if not stem:
        return "Paket seçin.", gr.update(choices=[], value=None)
    package = Workspace.from_request(request).load_package(stem)
    info = (f"Veri kümesi: {package['dataset']} · hedef: {package['target']} · sınıflar: {package['classes']}\n"
            f"Beklenen özellikler ({len(package['feature_columns'])}): {', '.join(package['feature_columns'])}")
    if package.get("selected_features"):
        info += f"\nBu paketin modeli yalnızca şu özellikleri kullanır: {', '.join(package['selected_features'])}"
    models = list(package["pipelines"])
    return info, gr.update(choices=models, value=package["best_model"])


@guarded(2)
def predict_csv(file, stem, model, request: gr.Request):
    path = _path(file)
    if not path:
        raise ValueError("Tahmin için CSV yükleyin.")
    table, advice = ex.predict(Workspace.from_request(request), stem, model, pd.read_csv(path))
    return "✅ CSV tahmini tamamlandı.", table, advice


@guarded(2)
def predict_single(text, stem, model, request: gr.Request):
    workspace = Workspace.from_request(request)
    package = workspace.load_package(stem)
    frame = ex.parse_record(text, package["feature_columns"])
    table, advice = ex.predict(workspace, stem, model, frame)
    return "✅ Tahmin tamamlandı.", table, advice


@guarded(1)
def run_xai(stem, method, top_k, model_type, lime_index, expert_file, lambda_model, request: gr.Request):
    workspace = Workspace.from_request(request)
    text, table = ex.run_xai(workspace, stem, method, top_k, model_type, lime_index or 0, _path(expert_file),
                             lambda_model)
    return text, table


# ---------------------------------------------------------------------------
# Gelişmiş deneyler, meta, neural
# ---------------------------------------------------------------------------
@guarded(2)
def hpo(name, model, method, trials, timeout, use_meta, metric, test_size, oversample, session,
        request: gr.Request):
    workspace = Workspace.from_request(request)
    text, table = ex.run_hpo_experiment(session, workspace, name, model, method, trials, timeout, use_meta,
                                        metric, test_size, oversample)
    return text, table, session


@guarded(2)
def repeated_external(name, models, test_size, repeats, oversample, metric, request: gr.Request):
    return ex.run_repeated_external(Workspace.from_request(request), name, models, test_size, repeats,
                                    oversample, metric)


@guarded(2)
def nested(name, models, outer, use_hpo, trials, oversample, metric, request: gr.Request):
    return ex.run_nested_cv(Workspace.from_request(request), name, models, outer, use_hpo, trials, oversample,
                            metric)


@guarded(3)
def ablation(name, models, test_size, repeats, oversample, top_k, metric, request: gr.Request):
    return ex.run_meta_ablation(Workspace.from_request(request), name, models, test_size, repeats, oversample,
                                top_k, metric)


@guarded(3)
def improvements(request: gr.Request):
    return ex.improvements_summary(Workspace.from_request(request).owner)


@guarded(2)
def recommend(name, test_size, top_k, session, request: gr.Request):
    plan = ex.prepare_plan(session, Workspace.from_request(request), name, test_size, top_k)
    return plan["summary"], plan["table"], plan["neighbors"]


@guarded(2)
def lodo(request: gr.Request):
    return meta.lodo_evaluation(Workspace.from_request(request).owner)


@guarded(1)
def experiences(request: gr.Request):
    table = meta.experiences_table(Workspace.from_request(request).owner)
    scope = "paylaşımlı (tüm kullanıcılar)" if config.SHARED_META else "yalnızca sizin"
    return f"✅ {len(table)} meta deneyimi ({scope}; yalnızca tanımlayıcı ve iç CV skorları).", table


@guarded()
def import_legacy(request: gr.Request):
    count = meta.import_legacy(Workspace.from_request(request).owner)
    return f"✅ {count} eski meta deneyimi içe aktarıldı." if count else "ℹ️ İçe aktarılacak uyumlu eski kayıt yok."


@guarded(2)
def neural_train(sources, target, methods, confirmed, iterations, inner_steps, inner_lr, outer_lr, hidden,
                 support, query, request: gr.Request):
    workspace = Workspace.from_request(request)
    message, costs, trace = neural_pooled.train_selected(
        workspace, sources, target, methods, confirmed, iterations, inner_steps, inner_lr, outer_lr, hidden,
        support, query)
    return message, costs, trace


@guarded(1)
def runs(request: gr.Request):
    table = storage.load_runs(Workspace.from_request(request).owner)
    return f"✅ {len(table)} kayıt.", table


@guarded(2)
def export_results(dataset, only_selected, request: gr.Request):
    workspace = Workspace.from_request(request)
    table = workspace.list_results()
    path = workspace.export_results(dataset if only_selected else None)
    return f"✅ {os.path.basename(path)} hazır; aşağıdan indirebilirsiniz.", table, path


@guarded(1)
def delete_dataset(name, confirm, request: gr.Request):
    if not confirm:
        raise ValueError("Silmeyi onaylamak için kutuyu işaretleyin.")
    workspace = Workspace.from_request(request)
    removed = workspace.delete_dataset(name)
    return f"🗑️ {name}: {removed} dosya ve ilgili meta deneyimi silindi.", dataset_update(workspace)


@guarded()
def delete_everything(confirm, request: gr.Request):
    if not confirm:
        raise ValueError("Silmeyi onaylamak için kutuyu işaretleyin.")
    Workspace.from_request(request).delete_all()
    return "🗑️ Çalışma alanınızdaki tüm veriler, modeller ve kayıtlar silindi. Sayfayı yenileyin."


# ---------------------------------------------------------------------------
# Yerleşim
# ---------------------------------------------------------------------------
def _dataset_dropdown(label, multiselect=False):
    return gr.Dropdown(choices=[], value=[] if multiselect else None, label=label, multiselect=multiselect)


def build_demo():
    standard = standard_models()
    defaults = default_models()
    with gr.Blocks(title="eAutoMLLite") as demo:
        gr.Markdown("# eAutoMLLite\nVeri & Önişleme → Hızlı Eğitim (Scout) → Final → Tahmin · Açıklanabilirlik · "
                    "Gelişmiş Deneyler · MAML & Reptile · Meta-Öğrenme · Kayıtlar & Veri")
        owner_box = gr.Markdown()
        session = gr.State(ex.Session())
        prepared = gr.State(None)

        with gr.Tabs():
            with gr.Tab("🧹 Veri & Önişleme"):
                with gr.Row():
                    prep_file = gr.File(label="CSV dosyası", file_types=[".csv"])
                    with gr.Column():
                        prep_target = gr.Dropdown(choices=[], value=None, label="Hedef sütun (zorunlu)")
                        prep_risk = gr.Dropdown(choices=[], value=None,
                                                label="Risk / pozitif sınıf (opsiyonel; tahmin yorumunda kullanılır)")
                        prep_name = gr.Textbox(label="Veri kümesi adı (boşsa dosya adı)")
                        prep_btn = gr.Button("Önişle ve meta-öğrenme ile devam et", variant="primary")
                prep_status = gr.Textbox(label="Durum", lines=7)
                prep_preview = gr.Dataframe(label="Önizleme (ilk 10 satır)")
                with gr.Row():
                    prep_plot = gr.Plot(label="Sınıf dağılımı")
                    prep_quality = gr.Textbox(label="Veri kalite özeti", lines=12)
                with gr.Accordion("Önişleme sonrası aktif meta-öğrenme", open=True):
                    gr.Markdown("Test oranı, seçim metriği ve Scout ayarları **Hızlı Eğitim** sekmesinden alınır.")
                    with gr.Row():
                        meta_enabled = gr.Checkbox(value=True, label="Meta önerilerini otomatik hazırla")
                        meta_run = gr.Checkbox(value=True, label="Ardından Scout hızlı taramayı başlat")
                        meta_top_k = gr.Slider(1, 8, value=3, step=1,
                                               label="Top klasik model (+keşif ve uyumlu neural adaylar)")
                    meta_summary = gr.Textbox(label="Aktif meta-öğrenme durumu", lines=8)
                    meta_ranking = gr.Dataframe(label="Model önerileri")
                    meta_neighbors = gr.Dataframe(label="Kullanılan komşu veri kümeleri")

            with gr.Tab("⚡ Hızlı Eğitim"):
                with gr.Row():
                    scout_ds = _dataset_dropdown("Veri kümesi")
                    scout_refresh = gr.Button("🔄", scale=0)
                scout_models = gr.CheckboxGroup(choices=standard, value=defaults, label="Aday modeller")
                with gr.Row():
                    test_size = gr.Slider(0.05, 0.5, value=0.2, step=0.05, label="Bağımsız dış test oranı")
                    scout_fraction = gr.Slider(5, 100, value=20, step=1, label="Scout veri oranı (%)")
                    metric = gr.Dropdown(METRIC_CHOICES, value=config.DEFAULT_METRIC_LABEL,
                                         label="Seçim metriği (dengesiz veride macro/BA önerilir)")
                with gr.Row():
                    scout_oversample = gr.Checkbox(value=False, label="Oversample (yalnızca eğitim katında)")
                    scout_use_meta = gr.Checkbox(value=True, label="Aktif meta önerileriyle tara")
                    scout_btn = gr.Button("🔍 Hızlı Tarama", variant="primary")
                scout_summary = gr.Textbox(label="Scout özeti", lines=12)
                scout_table = gr.Dataframe(label="Scout iç CV sonuçları")
                scout_shortlist = gr.Textbox(label="Kısa liste (final adayları)")
                scout_plot = gr.Plot(label="Scout iç CV skoru")

            with gr.Tab("🏆 Final Eğitim"):
                gr.Markdown("Scout kısa listesi dış eğitimin tamamına fit edilir; dış test yalnızca raporlanır.")
                with gr.Row():
                    final_ds = _dataset_dropdown("Veri kümesi (önce Scout çalıştırılmış olmalı)")
                    final_refresh = gr.Button("🔄", scale=0)
                    final_btn = gr.Button("🏆 Final eğitim", variant="primary")
                final_summary = gr.Textbox(label="Özet", lines=10)
                final_results = gr.Dataframe(label="Final sonuçları")
                with gr.Row():
                    final_report = gr.Dataframe(label="Sınıflandırma raporu (seçilen model)")
                    final_confusion = gr.Dataframe(label="Karışıklık matrisi")
                final_clinical = gr.Dataframe(label="Klinik ölçütler (seçilen model; pozitif sınıf: risk sınıfı, "
                                                    "tanımlı değilse en az örnekli sınıf)")
                final_package = gr.Textbox(label="Model paketi")
                with gr.Row():
                    final_importance = gr.Plot(label="Özellik önemi (dış eğitim)")
                    final_comparison = gr.Plot(label="Scout CV vs dış test")
                gr.Markdown("### Tüm modeller: dış eğitimin tamamında tekrarlı CV + tek dış test")
                with gr.Row():
                    full_ds = _dataset_dropdown("Veri kümesi")
                    full_refresh = gr.Button("🔄", scale=0)
                full_models = gr.CheckboxGroup(choices=standard, value=standard, label="Modeller")
                with gr.Row():
                    full_oversample = gr.Checkbox(value=False, label="Oversample")
                    full_btn = gr.Button("🚀 Tümünü tara ve dış testte raporla")
                full_status = gr.Textbox(label="Durum", lines=6)
                full_table = gr.Dataframe(label="Tam tarama sonuçları")

            with gr.Tab("🔮 Tahmin"):
                with gr.Row():
                    pred_pkg = gr.Dropdown(choices=[], value=None, label="Model paketi")
                    pred_model = gr.Dropdown(choices=[], value=None, label="Paket içindeki model")
                pred_info = gr.Textbox(label="Paket bilgisi", lines=3)
                with gr.Row():
                    pred_file = gr.File(label="Tahmin CSV", file_types=[".csv"])
                    pred_btn = gr.Button("CSV ile tahmin")
                pred_status = gr.Textbox(label="Durum")
                pred_table = gr.Dataframe(label="Tahminler")
                pred_advice = gr.Textbox(label="Klinik yönlendirme", lines=8)
                gr.Markdown("**Tek kayıt:** JSON, `ad=değer` çiftleri veya paket bilgisindeki sırayla virgülle "
                            "ayrılmış değerler.")
                single_text = gr.Textbox(lines=3, label="Kayıt")
                single_btn = gr.Button("Tek kayıt tahmini")
                single_status = gr.Textbox(label="Durum")
                single_table = gr.Dataframe(label="Tahmin")
                single_advice = gr.Textbox(label="Klinik yönlendirme", lines=8)

            with gr.Tab("🧭 Açıklanabilirlik"):
                gr.Markdown("Tüm önemler ve Top-K seçimi yalnızca paketin **dış eğitim** bölümüyle yapılır; "
                            "Top-K modeli ile tüm özellikli model aynı dış testte bir kez karşılaştırılır.")
                with gr.Row():
                    xai_pkg = gr.Dropdown(choices=[], value=None, label="Model paketi (final)")
                    xai_method = gr.Dropdown(ex.XAI_METHODS, value="SHAP Global", label="Yöntem")
                with gr.Row():
                    xai_k = gr.Slider(1, 50, value=5, step=1, label="Top-K")
                    explainable = explainable_models()
                    xai_model = gr.Dropdown(explainable, value="RandomForest" if "RandomForest" in explainable
                                            else (explainable[0] if explainable else None),
                                            label="Top-K yeniden eğitim modeli")
                    xai_index = gr.Number(value=0, precision=0, label="LIME örnek indeksi (dış eğitim içinde)")
                with gr.Row():
                    xai_expert = gr.File(label="Uzman CSV (feature, expert_score, expert_note)",
                                         file_types=[".csv"])
                    xai_lambda = gr.Slider(0, 1, value=0.7, step=0.05, label="Model önemi ağırlığı λ")
                xai_btn = gr.Button("XAI çalıştır", variant="primary")
                xai_text = gr.Textbox(label="Sonuç", lines=9)
                xai_table = gr.Dataframe(label="Tablo")

            with gr.Tab("🧪 Gelişmiş Deneyler"):
                gr.Markdown("Dış test oranı ve seçim metriği **Hızlı Eğitim** sekmesindekiyle aynıdır.")
                with gr.Accordion("⚙️ HPO (dış bölme önce, HPO yalnızca dış eğitimde)", open=False):
                    with gr.Row():
                        hpo_ds = _dataset_dropdown("Veri kümesi")
                        hpo_model = gr.Dropdown(hpo_models(), value=(hpo_models() or [None])[0], label="Model")
                        hpo_method = gr.Dropdown(HPO_METHODS, value="Optuna" if config.OPTUNA_AVAILABLE
                                                 else "Random Search", label="Yöntem")
                    with gr.Row():
                        hpo_trials = gr.Slider(5, 200, value=30, step=5, label="Deneme sayısı")
                        hpo_timeout = gr.Number(value=0, label="Zaman limiti (s, 0=yok)")
                        hpo_meta = gr.Checkbox(value=False, label="Modeli meta önerisinden seç")
                        hpo_oversample = gr.Checkbox(value=False, label="Oversample")
                    hpo_btn = gr.Button("HPO çalıştır, karşılaştır ve kaydet")
                    hpo_text = gr.Textbox(label="Sonuç", lines=10)
                    hpo_table = gr.Dataframe(label="Varsayılan vs HPO")
                with gr.Accordion("🔁 Tekrarlı dış değerlendirme", open=False):
                    with gr.Row():
                        ext_ds = _dataset_dropdown("Veri kümesi")
                        ext_repeats = gr.Slider(3, 20, value=5, step=1, label="Tekrar")
                        ext_oversample = gr.Checkbox(value=False, label="Oversample")
                    ext_models = gr.CheckboxGroup(choices=standard, value=defaults, label="Modeller")
                    ext_btn = gr.Button("Çalıştır")
                    ext_text = gr.Textbox(label="Durum", lines=5)
                    ext_agg = gr.Dataframe(label="Model özeti")
                    ext_detail = gr.Dataframe(label="Detay")
                with gr.Accordion("🧬 Nested CV", open=False):
                    with gr.Row():
                        nested_ds = _dataset_dropdown("Veri kümesi")
                        nested_outer = gr.Slider(3, 10, value=5, step=1, label="Dış kat")
                        nested_hpo = gr.Checkbox(value=True, label="İç HPO")
                        nested_trials = gr.Slider(3, 100, value=10, step=1, label="İç HPO denemesi")
                        nested_oversample = gr.Checkbox(value=False, label="Oversample")
                    nested_models = gr.CheckboxGroup(choices=standard, value=defaults, label="Modeller")
                    nested_btn = gr.Button("Çalıştır")
                    nested_text = gr.Textbox(label="Durum", lines=6)
                    nested_outer_df = gr.Dataframe(label="Dış kat sonuçları")
                    nested_inner_df = gr.Dataframe(label="İç seçim detayları")
                with gr.Accordion("🧠 Meta vs No-Meta (eşleştirilmiş ablation)", open=False):
                    with gr.Row():
                        abl_ds = _dataset_dropdown("Veri kümesi")
                        abl_repeats = gr.Slider(3, 30, value=10, step=1, label="Tekrar (Wilcoxon için ≥5)")
                        abl_top_k = gr.Slider(1, 5, value=3, step=1, label="Meta top-k")
                        abl_oversample = gr.Checkbox(value=False, label="Oversample")
                    abl_models = gr.CheckboxGroup(choices=standard, value=defaults, label="Aday havuzu")
                    abl_btn = gr.Button("Çalıştır")
                    abl_text = gr.Textbox(label="Özet", lines=8)
                    abl_detail = gr.Dataframe(label="Tekrar bazlı sonuçlar")
                    abl_summary = gr.Dataframe(label="İstatistik özeti")
                    abl_plot = gr.Plot(label="Karşılaştırma")
                with gr.Accordion("📊 İyileştirme kayıtları (HPO / XAI / Meta gain)", open=False):
                    imp_btn = gr.Button("Kayıtları özetle")
                    imp_text = gr.Textbox(label="Özet", lines=5)
                    imp_grouped = gr.Dataframe(label="Tür / yöntem / model özeti")
                    imp_detail = gr.Dataframe(label="Tüm kayıtlar")
                    imp_plot = gr.Plot(label="Ortalama gain")

            with gr.Tab("🧬 MAML & Reptile"):
                gr.Markdown("Uyumlu kaynak veri kümelerinden küçük MLP için başlangıç ağırlıkları öğrenilir. "
                            "Hedef veri kümesi meta-eğitimden dışlanır; yalnızca dış eğitim bölümleri kullanılır. "
                            "**Havuzlanmış ön eğitim (Pooled)** kaynakları tek veri gibi birleştirip aynı MLP'yi "
                            "eğitir; ön kayıtlı çok merkezli tekrarda meta başlangıçlardan daha iyi sonuç verdiği "
                            "için karşılaştırma taban çizgisi olarak önerilir. Modül deneyseldir ve varsayılan "
                            "akışta kapalıdır.")
                neural_sources = _dataset_dropdown("Kaynak veri kümeleri", multiselect=True)
                neural_target = _dataset_dropdown("Hedef veri kümesi (dışlanır)")
                neural_methods = gr.CheckboxGroup([(m, m) for m in neural_meta.METHODS]
                                                  + [(neural_pooled.LABEL, neural_pooled.METHOD)],
                                                  value=list(neural_meta.METHODS) + [neural_pooled.METHOD],
                                                  label="Yöntemler")
                neural_confirm = gr.Checkbox(value=False, label="Ortak sayısal özniteliklerin birim/kodlamalarını ve "
                                                                "hedef sınıfların aynı anlamda olduğunu doğruladım")
                with gr.Row():
                    neural_iterations = gr.Slider(1, 500, value=80, step=1, label="Outer iterasyon")
                    neural_inner_steps = gr.Slider(2, 30, value=5, step=1, label="Inner SGD adımı")
                    neural_hidden = gr.Slider(2, 64, value=16, step=2, label="Gizli birim")
                with gr.Row():
                    neural_inner_lr = gr.Number(value=0.02, label="Inner öğrenme oranı (α)")
                    neural_outer_lr = gr.Number(value=0.05, label="Outer öğrenme oranı (β)")
                    neural_support = gr.Number(value=16, precision=0, label="Destek/sınıf")
                    neural_query = gr.Number(value=8, precision=0, label="Sorgu/sınıf")
                neural_btn = gr.Button("Meta-eğit ve neural adayları etkinleştir", variant="primary")
                neural_text = gr.Textbox(label="Durum", lines=8)
                neural_costs = gr.Dataframe(label="Meta-eğitim maliyeti")
                neural_trace = gr.Dataframe(label="Query CE (bağımsız test metriği değildir)")

            with gr.Tab("🧠 Meta-Öğrenme"):
                gr.Markdown("Tek meta kaynağı: Scout iç CV deneyimleri. Öneri, LODO ve ablation aynı politikayı kullanır.")
                with gr.Row():
                    exp_btn = gr.Button("Deneyimleri listele")
                    legacy_btn = gr.Button("Eski sürüm meta kayıtlarını içe aktar")
                exp_text = gr.Textbox(label="Durum")
                exp_table = gr.Dataframe(label="Meta deneyimleri")
                with gr.Row():
                    rec_ds = _dataset_dropdown("Öneri için veri kümesi")
                    rec_btn = gr.Button("Öneri üret")
                rec_text = gr.Textbox(label="Öneri", lines=7)
                rec_table = gr.Dataframe(label="Sıralama")
                rec_neighbors = gr.Dataframe(label="Komşular")
                lodo_btn = gr.Button("LODO değerlendirmesi")
                lodo_text = gr.Textbox(label="LODO özeti", lines=5)
                lodo_summary = gr.Dataframe(label="Özet")
                lodo_detail = gr.Dataframe(label="Veri kümesi bazlı")

            with gr.Tab("🗂️ Kayıtlar & Veri"):
                with gr.Row():
                    runs_btn = gr.Button("Deney geçmişi")
                    db_btn = gr.Button("Veritabanı bağlantısını test et")
                runs_text = gr.Textbox(label="Durum")
                runs_table = gr.Dataframe(label="Deney geçmişi")
                gr.Markdown("### Sonuç dosyaları (CSV + yapılandırma JSON)")
                with gr.Row():
                    export_ds = _dataset_dropdown("Veri kümesi")
                    export_only = gr.Checkbox(value=False, label="Yalnızca seçili veri kümesinin sonuçları")
                    export_btn = gr.Button("📦 Sonuçları zip olarak hazırla")
                export_text = gr.Textbox(label="Durum")
                export_table = gr.Dataframe(label="Çalışma alanındaki sonuç dosyaları")
                export_file = gr.File(label="İndir", interactive=False)
                gr.Markdown("### Veri yönetimi (KVKK)")
                with gr.Row():
                    del_ds = _dataset_dropdown("Silinecek veri kümesi")
                    del_confirm = gr.Checkbox(label="Onaylıyorum")
                    del_btn = gr.Button("Veri kümesini ve türevlerini sil", variant="stop")
                with gr.Row():
                    del_all_confirm = gr.Checkbox(label="Tüm çalışma alanımı silmeyi onaylıyorum")
                    del_all_btn = gr.Button("Tüm verilerimi sil", variant="stop")
                del_text = gr.Textbox(label="Durum")

        # ----------------------------- olaylar -----------------------------
        single_datasets = [scout_ds, final_ds, full_ds, hpo_ds, ext_ds, nested_ds, abl_ds, rec_ds, del_ds,
                           export_ds]
        all_dataset_outputs = single_datasets + [neural_sources, neural_target, pred_pkg, xai_pkg]
        model_groups = [scout_models, full_models, ext_models, nested_models, abl_models]
        demo.load(on_load, None, [owner_box] + all_dataset_outputs + model_groups)

        for dropdown, button in [(scout_ds, scout_refresh), (final_ds, final_refresh), (full_ds, full_refresh)]:
            button.click(refresh_one, [dropdown], [dropdown])

        prep_file.change(on_file_change, [prep_file], [prep_target, prep_risk])
        prep_target.change(on_target_change, [prep_file, prep_target], [prep_risk])
        (prep_btn.click(preprocess, [prep_file, prep_target, prep_risk, prep_name],
                        [prep_status, prep_preview, prep_plot, prep_quality, prepared])
         .then(refresh_after_prepare, [prepared], all_dataset_outputs)
         .then(auto_plan, [prepared, prep_status, meta_enabled, test_size, meta_top_k, session],
               [meta_summary, meta_ranking, meta_neighbors, scout_models, scout_use_meta, session])
         .then(auto_scout, [prepared, meta_run, meta_summary, scout_models, scout_oversample, scout_fraction,
                            metric, test_size, meta_top_k, session],
               [scout_summary, scout_table, scout_shortlist, scout_plot, session]))

        scout_btn.click(scout, [scout_ds, scout_models, test_size, scout_oversample, scout_fraction, metric,
                                scout_use_meta, meta_top_k, session],
                        [scout_summary, scout_table, scout_shortlist, scout_plot, session])
        (final_btn.click(final, [final_ds, session],
                         [final_summary, final_results, final_report, final_confusion, final_clinical,
                          final_package, final_importance, final_comparison, session])
         .then(refresh_packages, [final_package, pred_pkg, xai_pkg], [pred_pkg, xai_pkg]))
        full_btn.click(full_benchmark, [full_ds, full_models, full_oversample, metric, test_size, session],
                       [full_status, full_table, session])

        pred_pkg.change(package_models, [pred_pkg], [pred_info, pred_model])
        pred_btn.click(predict_csv, [pred_file, pred_pkg, pred_model], [pred_status, pred_table, pred_advice])
        single_btn.click(predict_single, [single_text, pred_pkg, pred_model],
                         [single_status, single_table, single_advice])

        (xai_btn.click(run_xai, [xai_pkg, xai_method, xai_k, xai_model, xai_index, xai_expert, xai_lambda],
                       [xai_text, xai_table])
         .then(refresh_packages, [xai_pkg, pred_pkg, xai_pkg], [pred_pkg, xai_pkg]))

        (hpo_btn.click(hpo, [hpo_ds, hpo_model, hpo_method, hpo_trials, hpo_timeout, hpo_meta, metric, test_size,
                             hpo_oversample, session], [hpo_text, hpo_table, session])
         .then(refresh_packages, [xai_pkg, pred_pkg, xai_pkg], [pred_pkg, xai_pkg]))
        ext_btn.click(repeated_external, [ext_ds, ext_models, test_size, ext_repeats, ext_oversample, metric],
                      [ext_text, ext_agg, ext_detail])
        nested_btn.click(nested, [nested_ds, nested_models, nested_outer, nested_hpo, nested_trials,
                                  nested_oversample, metric], [nested_text, nested_outer_df, nested_inner_df])
        abl_btn.click(ablation, [abl_ds, abl_models, test_size, abl_repeats, abl_oversample, abl_top_k, metric],
                      [abl_text, abl_detail, abl_summary, abl_plot])
        imp_btn.click(improvements, None, [imp_text, imp_grouped, imp_detail, imp_plot])

        (neural_btn.click(neural_train, [neural_sources, neural_target, neural_methods, neural_confirm,
                                         neural_iterations, neural_inner_steps, neural_inner_lr, neural_outer_lr,
                                         neural_hidden, neural_support, neural_query],
                          [neural_text, neural_costs, neural_trace])
         .then(refresh_models, None, model_groups))

        exp_btn.click(experiences, None, [exp_text, exp_table])
        legacy_btn.click(import_legacy, None, [exp_text])
        rec_btn.click(recommend, [rec_ds, test_size, meta_top_k, session], [rec_text, rec_table, rec_neighbors])
        lodo_btn.click(lodo, None, [lodo_text, lodo_summary, lodo_detail])

        runs_btn.click(runs, None, [runs_text, runs_table])
        db_btn.click(storage.test_connection, None, [runs_text])
        export_btn.click(export_results, [export_ds, export_only], [export_text, export_table, export_file])
        del_btn.click(delete_dataset, [del_ds, del_confirm], [del_text, del_ds])
        del_all_btn.click(delete_everything, [del_all_confirm], [del_text])

        gr.Markdown("SHAP, LIME, Optuna, XGBoost, LightGBM, CatBoost, TensorFlow ve psutil opsiyoneldir; "
                    "yüklü değilse ilgili seçenekler gizlenir.")
    return demo


def launch_kwargs():
    auth = (config.AUTH_USER, config.AUTH_PASSWORD) if config.AUTH_USER and config.AUTH_PASSWORD else None
    if config.IS_HF_SPACE and auth is None and not config.ALLOW_ANONYMOUS:
        raise RuntimeError(
            "Hugging Face Space üzerinde kimlik doğrulama zorunludur: APP_AUTH_USER ve APP_AUTH_PASSWORD "
            "secret'larını tanımlayın (yalnızca bilinçli bir demo için ALLOW_ANONYMOUS=1).")
    return {"server_name": config.SERVER_NAME, "server_port": config.SERVER_PORT, "auth": auth, "share": False}


def startup():
    config.setup_logging()
    config.ensure_dirs()
    storage.engine()
    cleanup_anonymous_workspaces()
    config.logger.info("Veri dizini: %s | Depo: %s", config.DATA_ROOT,
                       "PostgreSQL/Supabase" if config.DATABASE_URL else "SQLite")
