# Ön kayıt: eAutoMLLite'ta sınıf dengesizliğine duyarlı model seçiminin sınanması

Tarih (UTC): 2026-11-26T17:41:07+00:00  
Kilit dosyası SHA-256: `8612241f4f8ba0c2065dc54139e0b3c24cf65fb0ffccb412a1a7e225697a82be`

## Amaç
Bölüm 4.20'de dört adaylı seçim büyük ve dengesiz veride macro F1 kaybı vermiştir. Keşifsel çalışma kaybın 0.5 karar eşiğinden kaynaklandığını ve eşiği iç doğrulamada seçmenin hem tam taramayı hem dört adaylı seçimi iyileştirdiğini göstermiştir. Bu çalışma bulguyu yeni veri kümelerinde sınar.

## Keşifsel dayanak
Keşifsel çalışmada (12 veri kümesi × 3 tohum, Bölüm 4.17 ve 4.20 verileri) eşikli tam tarama bugünkü tam taramadan macro F1'de ortalama +0.036 (%95 GA +0.026, +0.047) yüksek ve 12/12 veri kümesinde öndeydi; eşikli el ile %25 +0.032 (+0.023, +0.041), 12/12; weighted F1 değişimi +0.021 (alt sınır +0.0095). Eşikli el ile %25'in eşikli tam taramaya göre kaybı 0.0040 (üst sınır 0.0084), el ile %100'ün 0.0004 (0.0015). Seçilen modelin Brier skoru 0.108'den 0.084'e indi. Sınıf ağırlığı eşiğe ek kazanç sağlamadı (+0.001) ve kalibrasyonu bozdu.

## Hipotezler
- **H43** (birincil): Eşik seçimi tam taramanın macro F1'ini artırır: eşikli tam tarama (12) − bugünkü tam tarama (12) > 0 (tek yönlü Wilcoxon ve ortalama farkın tek yönlü %95 bootstrap alt sınırı > 0).
- **H44** (birincil): Eşikli el ile portföy %25 (LR, RF, ET, GB), bugünkü tam taramadan (12, %100) yüksek macro F1 verir (aynı üstünlük ölçütü).
- **H45** (birincil): Eşik seçimi weighted F1'i düşürmez: eşikli tam tarama, bugünkü tam taramadan weighted F1'de δ = 0.01 sınırında aşağı kalmaz (tek yönlü %95 bootstrap üst sınırı ≤ δ ve tek yönlü Wilcoxon, kayıp − δ < 0).
- **H46** (ikincil): Eşikli el ile portföy %25, eşikli tam taramadan macro F1'de δ = 0.01 sınırında aşağı kalmaz.
- **H47** (ikincil): Eşikli el ile portföy %100, eşikli tam taramadan macro F1'de δ = 0.01 sınırında aşağı kalmaz.
- **H48** (ikincil): Eşikli tam taramanın seçtiği modelin dış test Brier skoru, bugünkü tam taramanınkinden δ = 0.01 sınırında kötü değildir (Brier artışı için aşağı kalmama).

## Analiz planı
- **soru:** Karar eşiğini iç doğrulamada macro F1'e göre seçmek, büyük ve dengesiz klinik veride seçilen modelin macro F1'ini artırır ve dört adaylı ucuz seçimi bugünkü tam taramadan iyi yapar mı?
- **veri kümeleri:** Ön kayıtta listelenen 6 birincil aday. Kopyalar çıkarıldıktan sonra ≥ 5000 tekil satır, ikili hedef, azınlık sınıf ≥ 100 kayıt ve oranı ≤ %20, önceki çalışmaların (ana 19, bağımsız 15, OpenML 52, Bölüm 4.17 ve 4.20) kaynaklarıyla aynı aileden olmayan ve satır örtüşmesi ≤ %20. Uygun birincil aday 6'dan azsa yedek eklenir. Ortak kurum (CDC/NCHS) farklı veri sistemleri aynı aile sayılmaz; aynı kişileri içermezler.
- **hazırlık:** hazirla_dengesizlik.py içindeki önceden yazılmış beyaz listeli dönüşümler. intake adımı benchmark.buyuk_veri ile aynıdır: hedef eksikleri ve kopyalar çıkarılır, 30000 satırdan büyük veride hedefe göre tabakalı sabit örneklem (tohum 2026) alınır.
- **protokol:** benchmark.dengesizlik run: 3 tohum (0, 1, 2), %80/%20 dış bölme, %25 alt örneklem, 5 × 1 tabakalı CV, 12 model. Keşifsel çalışmayla aynıdır.
- **dengeleme biçimleri:** Mevcut: kayıttaki ayarlar, karar predict ile. Eşik: aynı modeller, ikili sınıfta karar eşiği 0.01–0.99 ızgarasında kat dışı olasılıklarla macro F1'i en yüksek yapan değer; iç doğrulama skoru çapraz uydurmayla (her katın eşiği diğer katlardan), final eşik tüm kat dışı olasılıklardan; %25 koşulunda eşik alt örneklemden. Ağırlık ve Ağırlık + eşik: tüm modeller sınıf dengeli (eautomllite.imbalance). Pozitif sınıf azınlık sınıfıdır.
- **seçim kuralı:** Ana deneyle aynı: macro F1'de en iyiye 0.005 yakın adaylardan fit süresi en kısa olan. Seçilen model dış eğitimin tamamıyla eğitilip dış testte bir kez değerlendirilir.
- **metrikler:** Birincil: dış test macro F1. İkincil: weighted F1 ve Brier skoru. Bilgi amaçlı: duyarlılık, özgüllük, PPV, NPV, PR-AUC, kalibrasyon eğimi ve büyük ölçekte kalibrasyon farkı.
- **karar kuralı:** Üstünlük (H43, H44): Holm düzeltmeli tek yönlü Wilcoxon p < 0.05 ve bootstrap alt sınırı > 0. Aşağı kalmama (H45–H48): üst sınır ≤ δ ve Holm düzeltmeli Wilcoxon p < 0.05. Birim veri kümesidir (tohumlar önce ortalanır). B = 10000, tohum 2026.
- **aileler:** Birincil H43–H45 ve ikincil H46–H48 ayrı Holm ile düzeltilir.
- **bilgi amaçlı:** Ağırlık ve Ağırlık + eşik biçimleri, Scout %25, Meta-B %25 (OpenML + Bölüm 4.17 deneyimi), seçilen modeller, eşik değerleri, veri kümesi bazında tablolar ve klinik ölçütler.
- **raporlama:** Sonuçlar desteklensin ya da desteklenmesin bu plana göre raporlanır. Her sapma gerekçesiyle belirtilir.

## Aday veri kümeleri (sabit liste)

| Ad | Rol | Kaynak | Görev |
|---|---|---|---|
| nhamcs_acil | birincil | NHAMCS 2022 acil servis kamu kullanım dosyası (CDC/NCHS) | Acil servisten hastaneye yatış |
| dogum_erken | birincil | ABD doğum kayıtları 2023, NVSS Natality (CDC/NCHS) | Erken doğum (< 37 hafta), doğum öncesi bilgilerle |
| nhis_kah | birincil | NHIS 2023 Sample Adult (CDC/NCHS) | Koroner arter hastalığı tanısı |
| nsduh_depresyon | birincil | NSDUH 2023 kamu kullanım dosyası (SAMHSA) | Erişkinlerde son bir yılda majör depresif dönem |
| meps_yatis | birincil | MEPS 2022 Full Year Consolidated, HC-243 (AHRQ) | Yıl içinde hastane yatışı |
| vitaldb_yb | birincil | VitalDB (Seoul National University Hospital, CC BY 4.0) | Ameliyat sonrası yoğun bakıma yatış |
| mimic_acil | yedek-1 | MIMIC-IV-ED 2.2 + MIMIC-IV (PhysioNet, credentialed erişim) | Acil başvurusu sonrası hastanede ölüm |

## Değerlendirilip alınmayanlar

| Veri | Neden |
|---|---|
| Bölüm 4.14, 4.17 ve 4.20'nin veri kümeleri ve aynı kaynakların başka yılları (NHANES, BRFSS, SPARCS, SIVEP, Meksika COVID-19, WiDS/eICU, PhysioNet 2012 ve 2019 vb.) | Sonuçları görüldü ya da aynı aileden. |
| VitalDB hastane içi ölüm | 57 olgu (%0.9); en az 100 azınlık ölçütünü karşılamaz. VitalDB'de hedef yoğun bakımdır. |
| INSPIRE (PhysioNet) | Credentialed erişim gerekir ve VitalDB ile aynı hastaneden (Seul Ulusal Üniversitesi Hastanesi). |
| NVSS doğum kayıtlarında yenidoğan yoğun bakımı (NICU) | Erken doğumla aynı veri ailesi; tek hedef seçildi. |
| Hero DMC Heart Institute yatışları (Kaggle) | Yayında veri 'istek üzerine' denmiş; Kaggle kopyasının kaynağı doğrulanamadı. |
| Şili DEIS hastane taburculukları | Değişken adları ve indirme adresi belgelerden doğrulanamadı. |
| Arjantin COVID-19 vaka verisi | Öznitelikler yaş, cinsiyet ve il ile sınırlı; Meksika COVID-19 göreviyle benzer. |

## Dondurulan bileşenler
- Kod dosyaları: 19
- Deneyim tabanı openml: 52 dosya, SHA-256 `2c6d7ee17658ce2933ed4ddc3438eb6f691a63632ff5c7aada0f1c0bc8eb9dcb`
- Deneyim tabanı buyuk_klinik: 18 dosya, SHA-256 `b8b002f0450bccd8d855fc2b4ffaa98f47bd9cecc8fb43bd3d40a230a4f1774b`

## Taahhüt
Veri kümeleri bu kayıttan sonra indirilecek ve hazırlanacaktır. Sonuçlar, hipotezler desteklensin ya da desteklenmesin, bu plana göre raporlanacaktır.
