---
title: eAutoMLLite
sdk: gradio
sdk_version: 6.31.0
app_file: app.py
pinned: false
---

# eAutoMLLite 2.0

Sızıntıya dayanıklı, meta-öğrenme destekli tablo verisi AutoML platformu (Gradio).

## Dizin yapısı

```
app.py                      Giriş noktası (HF Spaces)
eautomllite/
  config.py                 Yollar, ortam değişkenleri, sabitler, logging, ortam bilgisi
  storage.py                Tek veritabanı katmanı (PostgreSQL/Supabase veya SQLite)
  workspace.py              Kullanıcı/oturum çalışma alanı, veri/paket saklama, silme
  data.py                   Öğrenmesiz temizlik, hedef/ID tespiti, kimlik, meta profil
  preprocessing.py          TabularPreprocessor (Pipeline adımı), oversampling sarmalayıcı
  models.py                 Model kaydı, bildirimsel HPO uzayları, Pipeline üretimi
  evaluation.py             Görev, dış bölme, TEK CV döngüsü, ölçüm, istatistik
  hpo.py                    None / Random Search / Optuna (aynı katlar, hata raporlu)
  meta.py                   Birleşik meta-öğrenme (öneri, LODO, eski kayıt aktarımı)
  neural_meta.py            NumPy Reptile / FOMAML / MAML (analitik HVP)
  xai.py                    SHAP/permutation, LIME, karşılaştırma, uzman füzyonu
  experiments.py            Scout, final, tam tarama, HPO, XAI, dış değerlendirme, ablation, tahmin
  ui.py                     Gradio arayüzü (yalnızca girdi/çıktı eşlemesi)
tests/test_core.py          Türev, sızıntı, temizlik, HPO ve seçim testleri
```

## Çalıştırma

```bash
pip install -r requirements.txt
python app.py            # http://127.0.0.1:7860
python -m pytest -q      # testler
```

## Tez deneyleri

Toplu Scout oranı ve meta-öğrenme deneyleri için `benchmark/README.md` dosyasına bakın:

```bash
pip install -r benchmark/requirements.txt
python -m benchmark.datasets --raw-dir VERI_KLASORU --out-dir benchmark_data
python -m benchmark.run
python -m benchmark.analyze --metric f1_weighted --delta 0.01   # ana analiz
python -m benchmark.analyze --metric f1_macro --delta 0.01      # duyarlılık analizi
```

## Sonuç dosyaları

Deney CSV'leri (ve her birinin `.config.json` yapılandırma kaydı) kullanıcının çalışma alanında tutulur.
**Kayıtlar & Veri → Sonuç dosyaları** bölümünden zip olarak indirilebilir. Hugging Face Space diski kalıcı
değildir; Space yeniden başlarsa bu dosyalar silinir (veritabanı kayıtları Supabase'de kalır).

## Ortam değişkenleri

| Değişken | Açıklama |
|---|---|
| `APP_AUTH_USER`, `APP_AUTH_PASSWORD` | Giriş bilgileri. HF Space'te **zorunlu** (yoksa uygulama başlamaz). |
| `ALLOW_ANONYMOUS=1` | Yalnızca bilinçli demo için kimlik doğrulamasız Space. |
| `DATABASE_URL` | PostgreSQL/Supabase; boşsa `eautoml_data/shared/eautomllite.sqlite3`. |
| `EAUTOML_BASE_DIR` | Veri kök dizini (varsayılan: çalışma dizini). |
| `EAUTOML_SHARED_META` | `1` (varsayılan): meta deneyimleri kullanıcılar arasında paylaşılır (yalnızca tanımlayıcı + iç CV skoru). |
| `EAUTOML_ANON_TTL_HOURS` | Anonim oturum verilerinin silinme süresi (varsayılan 24). |
| `EAUTOML_SEED`, `EAUTOML_CONCURRENCY`, `EAUTOML_EXPERIMENTAL`, `EAUTOML_LOG_LEVEL` | Tohum, eşzamanlılık, deneysel CNN, günlük düzeyi. |

## Önceki sürüme göre değişiklikler

**Hatalar:** tanımsız `log_runtime_error` kaldırıldı (hatalar tek `guarded` sarmalayıcısında); Nested CV kat
dosyaları artık diske yazılmıyor; tahmin, diskteki paketten çalışıyor; server-store/meta zinciri tek tabloya
indirildi; tek DB motoru ve tek şema; hedef sütun ID temizliğinden korunuyor; kopya sütunlar yalnızca içerik
aynıysa siliniyor; `Alkphos` hedef listesinden çıkarıldı; klinik yönlendirme kullanıcının seçtiği risk sınıfına
dayanıyor (`"1"` varsayımı yok).

**Metodoloji:** HPO önce dış bölme yapıp yalnızca dış eğitimde çalışıyor; gain aynı testte varsayılan vs HPO.
XAI önemleri ve Top-K seçimi yalnızca dış eğitimde; tüm-özellik ve Top-K modeli aynı testte karşılaştırılıyor.
HPO/XAI kayıtları meta tablosunu kirletmiyor (ayrı `improvement_runs`). HPO karıştırılmış StratifiedKFold
kullanıyor. Nominal kategoriler one-hot. Seçim metriği seçilebilir (F1 weighted/macro, balanced accuracy);
meta ablation'da bootstrap GA ve Wilcoxon.

**Dağıtım/gizlilik:** Oturum durumu `gr.State`; veriler kullanıcıya özel çalışma alanında; silme düğmeleri;
anonim veriler TTL ile temizleniyor; tüm yollar `BASE_DIR` altında; HF'de `0.0.0.0` ve zorunlu kimlik doğrulama.

**Sadeleştirme:** Önişleme sklearn `Pipeline` adımı; tek CV döngüsü (`evaluate_models_cv`); oversampling ve CNN
sklearn sarmalayıcıları; HPO uzayları tek tanımdan; klasik meta-sınıflandırıcı/regresör, kalite skoru, CSV
meta tabloları, Lite Nested CV ve kullanılmayan fonksiyonlar kaldırıldı.

## TİK4 sonrası eklemeler (Kasım 2026)

**Klinik ölçütler:** Final eğitim sekmesi seçilen model için duyarlılık, özgüllük, kesinlik (PPV), NPV, PR-AUC,
Brier skoru, kalibrasyon eğimi ve büyük ölçekte kalibrasyon farkını açıklamalı bir tabloyla raporlar. Pozitif sınıf
kullanıcının tanımladığı risk sınıfıdır; tanımlı değilse en az örnekli sınıf kullanılır. Duyarlılık ve özgüllük
modelin kendi kararıyla (ikili sınıfta 0.5 eşiği) hesaplanır, eşik ayarlanmaz. Aynı ölçütler tüm modellerin
tekrarlı değerlendirme tablosunda `Test_` önekiyle yer alır (`eautomllite/clinical.py`).

**Havuzlanmış ön eğitim:** MAML & Reptile sekmesinde "Havuzlanmış ön eğitim (Pooled)" seçeneği kaynak merkezlerin
verisini birleştirip aynı küçük MLP'yi eğitir ve `MLP_Pooled` adayını üretir. Ön kayıtlı çok merkezli tekrarda
meta başlangıçlardan daha iyi sonuç verdiği için taban çizgisi olarak önerilir (`eautomllite/neural_pooled.py`,
`docs/sinirsel_meta_modulu.md`).

**Sınıf dengesizliğine duyarlı seçim (keşifsel, Aralık 2026):** `eautomllite/imbalance.py` tüm modellerde sınıf
dengeleme (yerleşik ağırlık, örnek ağırlığı ya da aşırı örnekleme) ve iç doğrulamada macro F1'e göre karar eşiği
seçimini tanımlar. `benchmark/dengesizlik.py` bunları Bölüm 4.17 ve 4.20 verilerinde dört biçimde karşılaştırır.
Adımlar `DENGESIZLIK_ADIMLAR.md` dosyasındadır. Arayüze henüz eklenmedi; ön kayıtlı sınamadan sonra eklenecek.

**Ön kayıt kilitleri:** Ön kayıtlarda parmak izi alınan dosyalar (ör. `evaluation.py`, `neural_meta.py`)
değiştirilmedi; yeni özellikler ayrı modüllerde. Böylece tamamlanan ön kayıtların `verify` ve `analyze` adımları
yeniden çalıştırıldığında kod değişikliği uyarısı vermez.

## Geçiş notları

- Eski `metadata/*.csv`, `experiments.csv`, `ensemble_registry.csv` ve eski `.pkl` paketleri okunmaz.
  Veri kümelerini yeniden yükleyip Scout → Final çalıştırın.
- Eski aktif meta deneyimleri (`active_meta_experiences`) **Meta-Öğrenme → Eski sürüm meta kayıtlarını içe
  aktar** ile taşınabilir.
- Neural meta başlangıçlarını yeniden eğitin (artık kullanıcıya özel saklanıyor).
