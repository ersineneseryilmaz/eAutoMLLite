# Sonuç raporu: Meta önerisinin büyük ve dengesiz klinik veride ön kayıtlı sınanması (H31–H35)

**Proje:** eAutoMLLite – Independent clinical validation (https://osf.io/s4wkn)
**Kilit zamanı:** 19 Kasım 2026, 18:34 UTC. Kilit dosyası, SHA-256 parmak izi, deneyim tabanlarının parmak izleri ve ön kayıt metni bu kayıttaki dosyalardadır.
**Rapor tarihi:** 24 Kasım 2026

## Summary (English)

On six new large and imbalanced clinical datasets (minority class 2–19%), a profile-based meta recommendation (four candidates, 25% subsample) did not show non-inferiority to a full 12-model search in macro F1 (loss 0.018, upper bound 0.030) and did not select better models than a fixed expert portfolio. It reduced selection CPU time by a median factor of 13.2 and was non-inferior in weighted F1. Results were unchanged in a sensitivity analysis that added a seventh dataset. The best condition was the 12-model scout on a 25% subsample (macro F1 loss −0.005).

## Yöntem (ön kayda uygun)

- Analize giren 6 veri kümesi: yoğun bakımda sepsis gelişimi (PhysioNet 2019, set A), erişkinlerde diyabet (NHANES 2017–2020), sağlık taramasında izlemde diyabet (Çin), cerrahide 30 günlük ölüm (Porto Alegre), New York yatışlarında hastanede ölüm (SPARCS 2019) ve Brezilya SRAG yatışlarında ölüm (SIVEP-Gripe 2023).
- Birincil ölçüt macro F1; seçim, deneyim ve değerlendirme bu metrikle yapıldı. Meta-A yalnız OpenML deneyimini, Meta-B ayrıca büyük klinik deneyimi kullanır. Hedef ve aynı ailedeki veri kümeleri deneyimden çıkarıldı.
- 3 tohum, %80/%20 dış bölme, 5 × 1 tabakalı çapraz doğrulama, 12 model, 30.000 satırla sınırlı tabakalı örneklem. Birincil (H31–H33) ve ikincil (H34–H35) aileler ayrı Holm düzeltmeli.

## Hipotezlerin sonuçları

| Hipotez | Öngörü | 6 veri kümesi (ön kayıtlı) | Karar | 7 veri kümesi (duyarlılık) |
|---|---|---|---|---|
| H31 | Meta-B %25 macro F1'de aşağı kalmaz | Kayıp 0.0180, üst sınır 0.0300, Holm p = 0.844 | Desteklenmedi | 0.0151, üst sınır 0.0263, desteklenmedi |
| H32 | Meta-B %25, el ile portföyden yüksek macro F1 verir | Fark −0.0043, alt sınır −0.0200, Holm p = 0.625 | Desteklenmedi | +0.0007, alt sınır −0.0129, desteklenmedi |
| H33 | Meta-B %25 CPU süresini en az 2 kat azaltır | Medyan 13.2 kat (8.7–27.1), Holm p = 0.047 | Desteklendi | 11.3 kat, desteklendi |
| H34 | Meta-A %25 macro F1'de aşağı kalmaz | Kayıp 0.0189, üst sınır 0.0311, Holm p = 0.844 | Desteklenmedi | 0.0199, üst sınır 0.0302, desteklenmedi |
| H35 | Meta-B %25 weighted F1'de aşağı kalmaz | Kayıp −0.0011, üst sınır −0.0003, Holm p = 0.031 | Desteklendi | −0.0009, üst sınır −0.0002, desteklendi |

## Ön kayıtlı olmayan ek bulgular

- En iyi sonucu 12 adayı %25 alt örneklemde tarayan Scout verdi: macro F1 kaybı −0.005 (üst sınır 0.0002), maliyet medyan 3.2 kat düşük.
- Meta-B'nin 13.2 katlık hızlanması dört adaylı el ile portföyün hızlanmasıyla (14.1 kat) aynı düzeyde; maliyet kazancı aday sayısının azaltılmasından geliyor.
- Kayıp New York (0.046), cerrahi (0.032) ve sepsis (0.024) verilerinde toplandı. Önerilen adaylar sınıf ağırlıksız artırma modellerinde toplanırken tam tarama macro F1'e göre sıklıkla SVM, MLP ve karar ağacını seçti.
- Ön kayıtta keşifsel olarak planlanan ve sonuçları önceden görülmüş verilerle (Bölüm 4.17 verileri) yapılan analizde Meta-B el ile portföyden 0.0067 yüksekti; bu bulgu yeni verilerde tekrarlanmadı.

## Ön kayıttan sapmalar

- Kilitten sonra hazırlama betiğinde indirme ve okuma hataları düzeltildi.
- Cerrahi kohortunda veri setini paylaşan çalışmanın kendi modelinin tahmin olasılığı (`xgboost_preds`) sızıntı eşiğinin altında kalsa da (0.79) anlamı gereği öznitelik olamayacağı için çıkarıldı.
- İkinci sepsis seti (set B) ilk hazırlamada indirilemediği için ana analize girmedi; sonradan elle indirilip kayıtlı dönüşümlerle hazırlandı ve yalnızca 7 veri kümeli duyarlılık analizinde kullanıldı.
- Yedek aday kayıtlı hedef tanımını (ölüm) taşıyan bir sütun içermediği için uygun bulunmadı.
- Bu değişiklikler tarihleriyle seçim kaydına yazıldı. Hedef tanımları, hipotezler ve analiz planı değişmedi.

## Yorum

Meta önerisi büyük ve dengesiz veride doğruluğu koruyarak maliyeti düşürmüş (H33, H35), ancak dar portföyün macro F1 kaybını giderememiştir. Bu durumda önerilen yol, 12 adayı koruyup veriyi alt örneklemektir. Sınıf ağırlığı ve karar eşiğinin seçimle birlikte ele alınması sonraki çalışmanın konusudur.

## Veri ve kod

`benchmark/meta_dengesiz.py`, `hazirla_meta_dengesiz.py`, seçim kaydı `meta_dengesiz_secim_kaydi.md`; analiz çıktıları `meta_dengesiz_analysis`, `meta_dengesiz_analysis_7`; sonuçlar `eAutoMLLite_TIK4_Ek_Tablolar.xlsx` (21_Meta_Dengesiz, 22_Meta_Dengesiz_Kosu, 23_Meta_Dengesiz_7). Ayrıntı: TİK4 raporu, Bölüm 4.20.
