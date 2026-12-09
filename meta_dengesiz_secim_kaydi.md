# Veri seçim kaydı: meta önerisinin büyük ve dengesiz veride sınanması

Ön kayıt: `preregistration_meta_dengesiz/kilit.json` (tarih ve SHA-256 kilitleme sonrasında buraya yazılacak).
Bu kayıt, aday veri kümeleri indirilmeden ve hiçbir model çalıştırılmadan önce yazılmıştır.

## Neden bu çalışma

Bölüm 4.17'de dört adaylı el ile portföy (LR, RF, ET, GB) weighted F1'de tam taramadan aşağı kalmamış, ancak macro F1'de aşağı kalmama gösterilememiştir (H23). Kayıp, azınlık oranı %9 ve %14 olan iki veri kümesinde yoğunlaşmıştır. Bu veri kümelerinde tam tarama macro F1'e göre portföyde olmayan modelleri (karar ağacı, MLP, SVM) seçmiştir. Sabit bir portföy veriden bağımsızdır. Meta önerisi ise veri profiline (boyut, dengesizlik, öznitelik türleri vb.) göre aday seçer. Bu çalışma, meta-öğrenmenin tam bu durumda sabit portföyden daha iyi aday seçip seçmediğini sınar. Bölüm 4.17'nin sonuçları görüldüğü için doğrulayıcı sınama yeni veri kümeleriyle yapılır.

## Seçim kuralı

1. Aday listesi aşağıda sabittir. Listeye sonradan ekleme veya çıkarma yapılmaz.
2. Adaylar yalnızca yayın sayfalarındaki bilgilere göre belirlenmiştir: gerçek hasta veya katılımcı kayıtları, açık ya da kayıtla erişilebilir lisans, ikili klinik hedef, beklenen boyut ≥ 5.000 ve beklenen azınlık oranı ≤ %20. Bölüm 4.17'nin ve önceki çalışmaların kaynaklarıyla aynı aileden gelmeme.
3. Her aday `hazirla_meta_dengesiz.py` içindeki önceden yazılmış dönüşümle hazırlanır. Sonuç, izlem, tedavi sonrası ve hazır tahmin sütunları ile kimlik ve tarih sütunları çıkarılır.
4. `benchmark.meta_dengesiz check` denetiminden geçen birincil adayların tamamı analize alınır: ≥ 5.000 tekil satır, azınlık sınıf ≥ 100 kayıt ve oranı ≤ %20, önceki çalışmalarla satır örtüşmesi ≤ %20.
5. Uygun birincil aday sayısı 6'nın altında kalırsa yedek eklenir. Yine de 6'ya ulaşılamazsa çalışma sapma olarak raporlanır. Altı veri kümesiyle ulaşılabilecek en küçük tek yönlü Wilcoxon p değeri 0.0156'dır ve üç birincil hipotezin Holm düzeltmesinden sonra anlamlı çıkabilmesi için en az 6 veri kümesi gerekir.
6. Sızıntı denetiminde (`audit`) işaretlenen sütunlar yalnızca anlamlarına göre değerlendirilir. Çıkarılan her sütun bu kayda tarihli ek olarak yazılır ve karar model sonuçları görülmeden verilir.

## Adaylar

| Ad | Rol | Kaynak | Hedef | Önceden yazılmış dönüşüm |
|---|---|---|---|---|
| sepsis_a | birincil | PhysioNet/CinC Challenge 2019, eğitim seti A (Reyna vd., 2020), açık erişim | Yatış boyunca sepsis (Sepsis-3) | Hasta düzeyinde ilk 6 yoğun bakım saatinin özetleri (değişken başına ortalama, en küçük, en büyük, son değer, ölçüm sayısı), yaş, cinsiyet, birim, hastaneden yoğun bakıma geçen süre. İlk 6 saatte etiketi 1 olan hastalar dışlanır. |
| sepsis_b | birincil | Aynı yarışmanın eğitim seti B (ayrı hastane sistemi) | Aynı | Aynı |
| nhanes_diyabet | birincil | NHANES 2017–Mart 2020 pandemi öncesi (CDC/NCHS), kamu malı | Diyabet: hekim tanısı ya da HbA1c ≥ %6.5 | 20 yaş ve üzeri. Demografi, antropometri, kan basıncı (3 ölçüm ortalaması), lipidler, biyokimya, albümin/kreatinin, sigara. HbA1c, tanı ve ilaç soruları öznitelik değildir. |
| cin_diyabet | birincil | Dryad doi:10.5061/dryad.ft8750v (Chen vd., 2018), Rich Healthcare Group sağlık taraması | İzlemde diyabet ("censor of diabetes at followup") | Başlangıç ölçümleri tutulur. İzlem süresi, son ziyaret FPG'si, izlemde tanı ve kimlik sütunları çıkarılır. |
| hcpa_postop | birincil | Zenodo 19091303 (Hospital de Clínicas de Porto Alegre), CC BY 4.0 | Hastane içi 30 günlük postoperatif ölüm | Hedef adında "obito", "death" veya "mort" geçen tek sütundur. Belirsizse ad, değerlere bakılmadan R koduyla seçilir ve ek olarak yazılır. Kimlik ve tarih sütunları çıkarılır. |
| sparcs_ny | birincil | New York SPARCS de-identified inpatient discharges 2019 (health.data.ny.gov) | Hastanede ölüm (Patient Disposition = Expired) | Yalnızca yaş grubu, cinsiyet, ırk, etnisite, yatış türü, acil servis göstergesi, ödeme türü, bölge, tanı ve işlem kodları, APR DRG ve MDC kodları tutulur. Yatış süresi, ücret ve maliyet, APR ölüm riski ve şiddet puanı çıkarılır. |
| sivep_srag | birincil | Brezilya OpenDataSUS SIVEP-Gripe 2023 | Hastaneye yatırılan ağır akut solunum yolu enfeksiyonu (SRAG) olgularında ölüm (EVOLUCAO 2 veya 3) | Yalnızca başvurudaki demografi, belirtiler, eşlik eden hastalıklar ve aşı bilgisi. Yoğun bakım, solunum desteği, görüntüleme, laboratuvar, son sınıflandırma ve tarih sütunları çıkarılır. 9 = bilinmiyor eksik değerdir. |
| cerner_sepsis | yedek-1 | Zenodo 5001844 (Amland & Sutariya, 2019), CC0 | Ölüm | Hedef adında "mortal", "death", "expired" veya "died" geçen tek sütundur. Yatış süresi, kimlik ve tarih sütunları çıkarılır. |

sepsis_a ve sepsis_b aynı yarışmadan, ancak ayrı hastane sistemlerinden gelir ve hastaları örtüşmez. Analizde iki ayrı veri kümesi olarak sayılırlar. Bu durum sınırlılık olarak raporlanır.

## Deneyim tabanları (kilitte dondurulur)

- **Meta-A:** OpenML deneyim tabanı (52 görev, `openml_results/raw_f1_weighted`, tohum 0).
- **Meta-B:** OpenML + Bölüm 4.17'nin büyük klinik koşuları (6 veri kümesi, `buyuk_results/raw_f1_weighted`, tohum 0).

Meta-B, "deneyim biriktikçe meta önerisi iyileşir" önermesinin doğrudan sınamasıdır: sistem, Bölüm 4.17'de büyük ve dengesiz klinik veriden edindiği deneyimi yeni büyük ve dengesiz veri kümelerine aktarır.

## Değerlendirilip alınmayanlar

| Veri | Neden |
|---|---|
| Bölüm 4.17'nin veri kümeleri ve yedekleri | Sonuçları görüldü. Yalnızca Meta-B deneyim tabanında ve keşifsel analizde kullanılır. |
| NAGALA (Okamura vd., 2019, Dryad doi:10.5061/dryad.8q0p192) | Veri seti 15 Kasım 2026'da yazarların isteğiyle geri çekilmiş. |
| MIMIC-IV ve eICU türevi CHF verisi (Dryad doi:10.5061/dryad.tx95x6b18) | eICU, WiDS 2020 (GOSSIS) ile aynı kaynak ailesinden. |
| MIMIC-III kalp yetmezliği (Dryad doi:10.5061/dryad.0p2ngf1zd) | 1.177 hasta, boyut ölçütünün altında. |
| BRFSS 2015 Heart Disease Health Indicators | Bölüm 4.17'deki BRFSS 2014 ile aynı anket ailesi. |
| Kaggle Stroke Prediction ve Diabetes Prediction | Kaynağı doğrulanamadı, sentetik olabilir. |

## Sabitler

- Satır sınırı: 30.000 (hedefe göre tabakalı sabit örneklem, tohum 2026). Bölüm 4.17 ile aynı.
- Protokol: 3 tohum, %80/%20 dış bölme, 5 × 1 tabakalı CV, 12 model, Scout %15–%30. Bölüm 4.17 ile aynı.
- Birincil metrik: macro F1. Pozitif sınıf (klinik ölçütlerde): azınlık sınıfı.

## Ekler

(İndirme, hazırlama ve sızıntı denetimi sırasında verilen kararlar buraya tarihleriyle yazılacaktır.)
