# Ön kayıt: eAutoMLLite meta önerisinin büyük ve dengesiz klinik veride sınanması

Tarih (UTC): 2026-11-19T18:34:04+00:00  
Kilit dosyası SHA-256: `3edbef3d627bfacb49fef1359fa0587e2d399d0fd5f7afe52815e26045ffd21d`

## Amaç
Bölüm 4.17'de sabit dört adaylı portföy, azınlık sınıfı küçük iki veri kümesinde macro F1'de kayıp vermiştir. Bu çalışma, veri profiline göre aday öneren meta-öğrenmenin bu kaybı giderip gideremediğini yeni büyük ve dengesiz klinik veri kümelerinde sınar.

## Hipotezler
- **H31** (birincil): Meta-B önerisi (OpenML + büyük klinik deneyim, 4 aday) %25 alt örneklemle seçim ve değerlendirme macro F1 ile yapıldığında, 12 modelli tam taramadan δ = 0.01 sınırında aşağı kalmaz (tek yönlü %95 bootstrap üst sınırı ≤ δ ve tek yönlü Wilcoxon, kayıp − δ < 0).
- **H32** (birincil): Macro F1'de Meta-B %25, el ile portföy %25'ten (LR, RF, ET, GB) yüksek skorlu model seçer (fark = Meta-B − el ile, tek yönlü Wilcoxon ve ortalama farkın tek yönlü %95 bootstrap alt sınırı > 0).
- **H33** (birincil): Meta-B %25'in seçim aşaması CPU süresi tam taramadan en az 2 kat düşüktür (tek yönlü Wilcoxon, log(CPU_tam / CPU_meta) − log 2 > 0).
- **H34** (ikincil): Meta-A önerisi (yalnız OpenML deneyimi) %25 macro F1'de tam taramadan δ = 0.01 sınırında aşağı kalmaz.
- **H35** (ikincil): Meta-B %25 weighted F1'de tam taramadan δ = 0.01 sınırında aşağı kalmaz.

## Analiz planı
- **soru:** Veri profiline göre aday öneren meta-öğrenme, büyük ve dengesiz klinik veride sabit dar portföyün macro F1 kaybını giderip tam taramaya yakın doğruluğu daha düşük maliyetle sağlar mı?
- **veri kümeleri:** Ön kayıtta listelenen 7 birincil aday. Kopyalar çıkarıldıktan sonra ≥ 5000 tekil satır, azınlık sınıf ≥ 100 kayıt ve oranı ≤ %20, ana 19 / bağımsız 15 / OpenML / Bölüm 4.17 kaynaklarıyla aynı aileden olmayan ve satır örtüşmesi ≤ %20. Uygun birincil aday 6'dan azsa yedek eklenir.
- **hazırlık:** hazirla_meta_dengesiz.py içindeki önceden yazılmış dönüşümler. intake adımı benchmark.buyuk_veri ile aynıdır: hedef eksikleri ve kopyalar çıkarılır, 30000 satırdan büyük veride hedefe göre tabakalı sabit örneklem (tohum 2026) alınır.
- **protokol:** benchmark.run: 3 tohum (0, 1, 2), %80/%20 dış bölme, 5 × 1 tabakalı CV, 12 model, Scout %15–%30. Bölüm 4.17 ile aynıdır.
- **meta önerisi:** eautomllite.meta.recommend, temel profil, ilk 3 + keşif adayı (4 aday), hedef veri kümesi ve aynı ailedekiler deneyimden çıkarılır. Meta-A deneyimi: OpenML 52 görev. Meta-B deneyimi: OpenML + Bölüm 4.17'nin 6 veri kümesi (tohum 0). Deneyim tabanları kilitte parmak iziyle dondurulur. Öneri süresi CPU'ya eklenir.
- **metrikler:** Birincil: macro F1 (seçim, deneyim ve değerlendirme). İkincil: weighted F1. Betimsel: dengeli doğruluk.
- **karar kuralı:** Aşağı kalmama: üst sınır ≤ δ ve Holm düzeltmeli Wilcoxon p < 0.05. Üstünlük (H32): Holm düzeltmeli Wilcoxon p < 0.05 ve bootstrap alt sınırı > 0. Birim veri kümesidir (tohumlar önce ortalanır). B = 10000, tohum 2026.
- **aileler:** Birincil H31–H33 ve ikincil H34–H35 ayrı Holm ile düzeltilir.
- **betimsel:** Meta önerilerinde portföy dışı model oranı (DT, MLP, SVM, KNN, NB, AdaBoost, XGBoost, LightGBM), Hit@2, veri kümesi bazında tablolar ve klinik ölçütler (klinik adımı): pozitif sınıf duyarlılığı, özgüllük, PR-AUC, Brier skoru, kalibrasyon eğimi ve büyük ölçekte kalibrasyon farkı. Pozitif sınıf azınlık sınıfıdır.
- **keşifsel:** Bölüm 4.17'nin koşularında aynı koşullar (Meta-B'de hedef veri kümesi deneyimden çıkarılarak) hesaplanır. Sonuçlar önceden görüldüğü için bu analiz doğrulayıcı değildir.
- **raporlama:** Sonuçlar desteklensin ya da desteklenmesin bu plana göre raporlanır. Her sapma gerekçesiyle belirtilir.

## Aday veri kümeleri (sabit liste)

| Ad | Rol | Kaynak | Görev |
|---|---|---|---|
| sepsis_a | birincil | PhysioNet/CinC Challenge 2019, eğitim seti A (Reyna vd., 2020) | Yoğun bakımda sepsis gelişimi (ilk 6 saat) |
| sepsis_b | birincil | PhysioNet/CinC Challenge 2019, eğitim seti B (ayrı hastane sistemi) | Yoğun bakımda sepsis gelişimi (ilk 6 saat) |
| nhanes_diyabet | birincil | NHANES 2017–Mart 2020 pandemi öncesi (CDC/NCHS) | Erişkinlerde diyabet (tanı ya da HbA1c ≥ %6.5) |
| cin_diyabet | birincil | Dryad doi:10.5061/dryad.ft8750v (Chen vd., 2018) | Sağlık taraması kohortunda izlemde diyabet |
| hcpa_postop | birincil | Zenodo 19091303 (Hospital de Clínicas de Porto Alegre) | Cerrahide hastane içi 30 günlük ölüm |
| sparcs_ny | birincil | New York SPARCS de-identified inpatient discharges 2019 | Yatışta hastanede ölüm |
| sivep_srag | birincil | Brezilya OpenDataSUS SIVEP-Gripe 2023 | Hastaneye yatırılan SRAG olgularında ölüm |
| cerner_sepsis | yedek-1 | Zenodo 5001844 (Amland & Sutariya, 2019) | Sepsis gözetimi kohortunda ölüm |

## Değerlendirilip alınmayanlar

| Veri | Neden |
|---|---|
| Bölüm 4.17'nin veri kümeleri ve yedekleri | Sonuçları görüldü. Yalnızca Meta-B deneyim tabanında ve keşifsel analizde kullanılır. |
| NAGALA (Okamura vd., 2019, Dryad doi:10.5061/dryad.8q0p192) | Veri seti 15 Kasım 2026'da yazarların isteğiyle geri çekilmiş. |
| MIMIC-IV ve eICU türevi CHF verisi (Dryad doi:10.5061/dryad.tx95x6b18) | eICU, WiDS 2020 (GOSSIS) ile aynı kaynak ailesinden. |
| MIMIC-III kalp yetmezliği (Dryad doi:10.5061/dryad.0p2ngf1zd) | 1.177 hasta, boyut ölçütünün altında. |
| BRFSS 2015 Heart Disease Health Indicators | Bölüm 4.17'deki BRFSS 2014 ile aynı anket ailesi. |
| Kaggle Stroke Prediction ve Diabetes Prediction | Kaynağı doğrulanamadı, sentetik olabilir. |

## Dondurulan bileşenler
- Kod dosyaları: 15
- Deneyim tabanı openml: 52 dosya, SHA-256 `2c6d7ee17658ce2933ed4ddc3438eb6f691a63632ff5c7aada0f1c0bc8eb9dcb`
- Deneyim tabanı buyuk_klinik: 18 dosya, SHA-256 `b8b002f0450bccd8d855fc2b4ffaa98f47bd9cecc8fb43bd3d40a230a4f1774b`

## Taahhüt
Veri kümeleri bu kayıttan sonra indirilecek ve hazırlanacaktır. Sonuçlar, hipotezler desteklensin ya da desteklenmesin, bu plana göre raporlanacaktır.
