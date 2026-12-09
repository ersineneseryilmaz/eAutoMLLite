# TİK4 ek analizleri: çalıştırma notları (16 Kasım 2026)

Bu not, komite geri bildirimlerinden sonra yapılan üç ek analizin ve AutoML karşılaştırmasındaki seçilen modellerin özetinin hangi sırayla ve hangi komutlarla çalıştırıldığını kaydeder. Üç betik de bu tarihte `benchmark/` klasörüne eklendi. Ön kayıtla kilitlenen dosyalara (`confirm.py`, `run.py`, `eautomllite/` çekirdek modülleri vb.) dokunulmadı. Bu analizler ön kayıtlı değildir, raporda keşifsel olarak sunulmuştur.

## Ön koşullar

- Komutlar proje kök klasöründe çalıştırılır. Bu klasörde `eautomllite\` ve `benchmark\` klasörleri bulunmalıdır. Betikler bu paketleri içe aktardığı için başka bir klasörde "No module named benchmark..." hatası alınır.
- Ek paketler: `python -m pip install shap lime`
- Ortam: Python 3.12, scikit-learn 1.8.0, ana deneylerin yapıldığı bilgisayar (Intel i7-9750H, 16 GB RAM).
- Komutlar PowerShell'e tek tek yapıştırılmalıdır. Hepsi birlikte yapıştırılırsa art arda çalışır ve hata ayıklamak zorlaşır.

## 0. Veri kümelerinin hazırlanması (yalnızca `benchmark_data` yoksa)

```
python -m benchmark.datasets --raw-dir VERI_KLASORU --out-dir benchmark_data
```

Ana deneydeki 19 veri kümesini aynı temizlik kurallarıyla hazırlar ve `benchmark_data\registry.json` dosyasını üretir. XAI analizi bu klasörü kullanır. Ana deney için daha önce hazırlanan klasör aynen kullanılabilir.

## 1. Duyarlılık analizi (Bölüm 4.7, Tablo 16)

```
python -m benchmark.duyarlilik_analizi --raw-dir benchmark_results\raw_f1_weighted --out duyarlilik_tablosu.csv
```

**Ne işe yarar:** Komitenin macro F1 kırılganlığı eleştirisini yanıtlar. Yeni model eğitmez, ana deneyin 95 ham sonuç dosyasını (19 veri kümesi × 5 tohum) yeniden okur. Üç koşulu karşılaştırır: 12 adaylı %25 Scout, dört adaylı el ile portföyün (LR, RF, ET, GB) %25 alt örneklemde seçimi ve aynı portföyün tam veride seçimi. Her koşulda model seçimi ve değerlendirme aynı metrikle yapılır (weighted F1, macro F1, dengeli doğruluk). Analiz iki veri kümesi grubunda tekrarlanır: 19 veri kümesinin tamamı ve sorunlu üçü (sleep_disorder, lung_result, lung_level) çıkarılmış 16 veri kümesi.

**Süre:** Birkaç saniye.

**Çıktı:** `duyarlilik_tablosu.csv` (18 satır: 3 metrik × 2 grup × 3 koşul). Bu dosya rapordaki Tablo 16 ile birebir aynı çıkmıştır.

**Ana bulgu:** 12 adaylı Scout yalnızca 19 veri kümesindeki weighted F1 analizinde eşdeğerdir. Dört adaylı portföy altı analizin tamamında eşdeğer kalmıştır. Kırılganlığın kaynağı, küçük alt örneklemde 12 aday arasından yapılan seçimin gürültüsüdür.

## 2. XAI değerlendirmesi (Bölüm 4.15, Tablo 31 ve 32)

```
python -m benchmark.xai_eval --data-dir benchmark_data --out xai_results --jobs 4
```

**Ne işe yarar:** SHAP tabanlı öznitelik seçiminin başarım ve maliyete etkisini ölçer. Ana deneyle aynı 19 veri kümesi ve aynı 5 dış bölme kullanılır (random_state = 1000 + tohum, parkinsons'ta kişi gruplu bölme). Her bölmede rastgele orman (TreeSHAP) ve lojistik regresyon (KernelSHAP) için şunlar yapılır:

1. Model tüm özniteliklerle eğitilir ve dış testte değerlendirilir.
2. Öznitelik önemleri yalnızca dış eğitim verisiyle üç yöntemle hesaplanır: SHAP, permutation önemi ve LIME.
3. Model en önemli K öznitelikle (K = 5 ve özniteliklerin %50'si) yeniden eğitilir. Karşılaştırma için aynı sayıda rastgele öznitelikle de eğitilir.
4. Açıklama kalitesi ölçülür: SHAP ile permutation arasındaki Spearman korelasyonu, SHAP ile LIME'ın ilk 5 örtüşmesi ve SHAP ilk 5'inin bölmeler arası kararlılığı (Jaccard).

**Süre:** Yaklaşık 1 saat. En uzun süren veri kümeleri fetal_health ve dermatology'dir.

**Çıktılar (`xai_results\`):**

| Dosya | İçerik | Raporda |
|---|---|---|
| `xai_kosu.csv` | Her veri kümesi × tohum × model × seçim için F1, süre, bellek | Ek tablolar, 13_XAI_Kosu |
| `xai_aciklama.csv` | Her koşu için açıklama süreleri, korelasyon, örtüşme, ilk 5 öznitelik | |
| `xai_esdegerlik.csv` | Top-K'nın tüm özniteliklere göre kaybı ve eşdeğerlik testi | Tablo 31 |
| `xai_aciklama_ozet.csv` | Model bazında tutarlılık, kararlılık ve süre özeti | Tablo 32 |
| `xai_rastgeleye_ustunluk.csv` | SHAP Top-K'nın rastgele K'ya üstünlüğü (Wilcoxon) | Bölüm 4.15 metni |

Yalnızca analizi yeniden yapmak için, koşuları tekrarlamadan:

```
python -m benchmark.xai_eval --analyze xai_results
```

**Ana bulgu:** SHAP'in seçtiği öznitelikler rastgele seçimden açıkça daha iyidir (macro F1 farkı 0.026–0.042). Ancak hiçbir Top-K koşulu tüm özniteliklerle eğitime eşdeğer değildir ve eğitim süresi en fazla 2.1 kat kısalır. XAI bileşeni bu nedenle maliyet aracı olarak değil, açıklama katmanı olarak konumlandırılmıştır.

**Not:** Bu analiz önce bulut ortamında, sonra ana bilgisayarda çalıştırıldı. Rastgele orman satırları ve SHAP değerleri iki ortamda biraz farklı çıktı (büyük olasılıkla scikit-learn/shap sürüm farkı). Raporda ana bilgisayarın sonuçları kullanıldı.

## 3. Sinirsel meta-öğrenme vaka çalışması (Bölüm 4.16, Tablo 33)

```
python -m benchmark.neural_meta_case --data "C:\Users\ersinenes\Desktop\eautomllite_xai\dataset\heart_statlog_cleveland_hungary_final.csv" --out neural_meta_case
```

**Ne işe yarar:** Reptile, FOMAML ve MAML modüllerinin hangi koşulda yarar sağladığını sınar. Bu modüller ortak öznitelik şeması gerektirdiği için ana karşılaştırmalara alınamamıştı. UCI Heart Disease koleksiyonunun dört merkezi aynı 11 öznitelikle kayıtlı olduğundan bu veri kullanıldı. Senaryo, yeni bir hastanenin az sayıda etiketli hastayla sisteme katılmasıdır.

- Her seferinde bir merkez (Cleveland, Macaristan veya VA) hedef olarak ayrılır ve meta-eğitimde hiç kullanılmaz.
- Meta başlangıç kalan merkezlerden epizodik olarak öğrenilir (300 dış iterasyon, 5 iç adım, 16 gizli birimli MLP).
- Hedef merkezde sınıf başına K = 5, 10, 20 etiketli hasta ile 15 adımlık uyarlama yapılır, kalan hastalar test kümesidir.
- Karşılaştırma: rastgele başlangıçlı MLP, havuzlanmış ön eğitim, yalnız hedef verisiyle lojistik regresyon ve rastgele orman.
- Her hedef merkez ve K için 20 tekrar yapılır. Hiperparametreler modülün varsayılanlarıdır (`ayarlar.json`).

**Veri dosyası uyarısı:** Betik merkezleri satır sırasına göre ayırır (0–293 Macaristan, 294–416 İsviçre, 417–616 VA, 617–886 Statlog (kullanılmaz), 887–1189 Cleveland). Dosya Excel'de sıralanır veya yeniden kaydedilirse merkezler karışır. Dosya olduğu gibi kullanılmalıdır. Statlog, Cleveland kayıtlarının alt kümesi olduğu için sızıntıyı önlemek amacıyla dışarıda bırakılır. İsviçre'de yalnızca 8 sağlıklı birey olduğu için bu merkez yalnızca kaynak olarak kullanılır.

**Süre:** Birkaç dakika.

**Çıktılar (`neural_meta_case\`):**

| Dosya | İçerik | Raporda |
|---|---|---|
| `neural_meta_kosu.csv` | Her hedef × K × tekrar × yöntem için weighted ve macro F1 | Ek tablolar, 14_Sinirsel_Meta |
| `neural_meta_ozet.csv` | K ve yönteme göre ortalamalar | Tablo 33 |
| `neural_meta_merkez.csv` | Hedef merkez bazında macro F1 | Bölüm 4.16 metni |
| `neural_meta_testler.csv` | Meta yöntemlerin referanslarla eşleştirilmiş karşılaştırması (Wilcoxon) | Bölüm 4.16 metni |
| `ayarlar.json` | Kullanılan hiperparametreler | |

**Ana bulgu:** Sınıf başına 5 etiketli hastada FOMAML ve MAML, lojistik regresyondan 0.050, rastgele ormandan 0.040 daha yüksek macro F1 verir. Sınıf başına 20 hastada avantaj kaybolur. Modüller tezde ortak şemalı çok merkezli veriler için deneysel bileşen olarak konumlandırılmıştır. Doğruluk sonuçları bulut ortamı ve ana bilgisayarda birebir aynı çıkmıştır.

## 4. AutoML karşılaştırmasında seçilen modeller (Bölüm 4.12, Tablo 23 ve 25)

Bu adım ayrı proje klasöründe çalıştırılır: `C:\Users\ersinenes\Desktop\eautomllite_AllAutoML`. Altı sistemin (eAutoMLLite, TPOT, H2O, FLAML, AutoGluon, torbalamalı AutoGluon) tüm koşuları bu klasördeki `automl_comparison\raw\` altındadır. `secilen_modeller.py` dosyası bu projenin `benchmark\` klasörüne kopyalanmalıdır.

```
cd C:\Users\ersinenes\Desktop\eautomllite_AllAutoML
python -m benchmark.secilen_modeller --out-dir C:\Users\ersinenes\Desktop\eautomllite_AllAutoML\automl_comparison
```

`--out-dir` olarak `raw` klasörünün kendisi değil, bir üstündeki `automl_comparison` klasörü verilir.

**Ne işe yarar:** Yeni koşu yapmaz. `compare_automl.py`'nin her koşu için kaydettiği "selected" alanını okur (FLAML: best_estimator, AutoGluon: model_best, H2O: leader, TPOT: boru hattı, eAutoMLLite: Scout'un ilk modeli) ve farklı adları ortak model ailelerine çevirir (ör. `rf`, `RandomForestGini`, `DRF_1` → Rastgele orman).

**Süre:** Birkaç saniye.

**Çıktılar (`automl_comparison\`):** `secilen_model_ozet.csv` (ayar × sistem × model ailesi için koşu sayısı ve oranı) ve `secilen_model_kosu.csv` (her koşuda seçilen modelin ham adı). Rapordaki Tablo 23 ve 25'in "En sık seçilen modeller" sütunu ile ek tablolardaki 15_Secilen_Modeller sayfası bu dosyalardan üretilmiştir.

**TPOT varsayılan ayar (17 Kasım 2026 ek):** Özgün koşularda `compare_automl.py` TPOT boru hattını 200 karakterle kısalttığı için son sınıflandırıcı kayıtta yoktu. `compare_automl.py` düzeltildi (`_tpot_final` son sınıflandırıcının adını "selected", boru hattının tamamını "pipeline" alanına yazar) ve yalnızca TPOT'un varsayılan koşuları yeni bir klasörde tekrarlandı:

```
cd C:\Users\ersinenes\Desktop\eautomllite_AllAutoML
Copy-Item benchmark\compare_automl.py benchmark\compare_automl_yedek.py
New-Item -ItemType Directory -Force automl_comparison_tpot\raw
Copy-Item automl_comparison\raw\varsayilan__eautomllite__*.json automl_comparison_tpot\raw\
python -m benchmark.compare_automl run --frameworks tpot --setting varsayilan --out-dir automl_comparison_tpot
python -m benchmark.secilen_modeller --out-dir automl_comparison_tpot
```

eAutoMLLite dosyaları yalnızca TPOT'a aynı süre bütçesini vermek için kopyalanır. Tekrar koşusu (57 koşu) birkaç saat sürdü. Raporda Tablo 25'in TPOT hücresi bu tekrar koşusundan alınmıştır, F1 ve süre değerleri ise özgün koşulardan kalmıştır. Zaman sınırlı arama nedeniyle tekrar koşusunun seçimleri özgün koşularınkiyle birebir aynı olmayabilir (tablo notunda belirtildi).

## Önerilen çalıştırma sırası

1. `benchmark.duyarlilik_analizi` (hızlı, yalnızca ham sonuçları okur)
2. `benchmark.neural_meta_case` (birkaç dakika)
3. `benchmark.xai_eval` (yaklaşık 1 saat)
4. `benchmark.secilen_modeller` (AutoML karşılaştırma klasöründe, birkaç saniye)

Sıra sonuçları etkilemez. Analizler birbirinden bağımsızdır.

## Sonuçların rapora ve ek tablolara aktarılması

Üç analizin çıktıları `Tez_Izleme_Komitesi_Raporu_v16.docx` raporuna ve `eAutoMLLite_TIK4_Ek_Tablolar.xlsx` dosyasına aktarılmıştır (11_Duyarlilik, 12_XAI, 13_XAI_Kosu, 14_Sinirsel_Meta sayfaları). Ana bilgisayardaki ham çıktıların kopyaları proje klasöründe `sonuclar\xai_results_ana_bilgisayar` ve `sonuclar\neural_meta_ana_bilgisayar` altındadır.
