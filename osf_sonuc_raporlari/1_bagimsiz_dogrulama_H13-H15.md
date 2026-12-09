# Sonuç raporu: Bağımsız klinik veri kümeleriyle ön kayıtlı doğrulama (H13–H15)

**Proje:** eAutoMLLite – Independent clinical validation (https://osf.io/s4wkn)
**Kilit zamanı:** 15 Kasım 2026, 14:36 UTC. Kilit dosyası, SHA-256 parmak izi ve ön kayıt metni bu kayıttaki `on_kayit.md` ve `kilit.json` dosyalarındadır.
**Rapor tarihi:** 24 Kasım 2026

## Summary (English)

We tested, on 15 previously unused UCI clinical datasets, whether an OpenML-based meta recommendation (4 candidates) on a 25% subsample is non-inferior to a full 12-model search (δ = 0.01) and cheaper than a fixed expert portfolio. The cost advantage replicated (H14 supported: median CPU ratio 0.58, cheaper on 15/15 datasets). Non-inferiority on the 25% subsample was not shown for the meta recommendation (H13) or for the 12-model 25% scout (H15). Four-candidate selection on the full training data stayed close to the full search (not preregistered).

## Yöntem (ön kayda uygun)

- 15 UCI klinik veri kümesi, medyan 470 satır. Uygunluk denetiminden geçen adayların tamamı analize alındı.
- Her veri kümesinde 5 tohum, tabakalı %80/%20 dış bölme, 5 kat × 5 tekrarlı iç çapraz doğrulama: 75 koşu.
- Karar kuralı: ortalama kaybın tek yönlü %95 bootstrap üst sınırı ≤ 0.01 ve tek yönlü Wilcoxon testi p < 0.05. H13 ve H14 Holm düzeltmeli.

## Hipotezlerin sonuçları

| Hipotez | Öngörü | Sonuç değeri | Karar |
|---|---|---|---|
| H13 (birincil) | Meta (OpenML) %25, tam taramadan δ = 0.01 sınırında aşağı kalmaz | Kayıp 0.0059, üst sınır 0.0125, Holm p = 0.180 | Desteklenmedi |
| H14 (birincil) | Meta (OpenML) %25'in CPU süresi el ile portföy %25'ten düşüktür | Medyan oran 0.58, 15/15 veri kümesinde düşük, Holm p < 0.001 | Desteklendi |
| H15 (ikincil) | Scout %25 (12 model) tam taramadan aşağı kalmaz | Kayıp 0.0120, üst sınır 0.0182, p = 0.619 | Desteklenmedi |

## Ön kayıtlı olmayan ek bulgular

- Tam veride dört adaylı seçimler tam taramaya yakın kaldı: el ile portföy kayıp −0.0017 (üst sınır 0.0048), 2.43 kat daha ucuz; meta önerisi kayıp 0.0016 (üst sınır 0.0071), 3.56 kat daha ucuz.
- Keşifsel iki yönlü eşdeğerlik (TOST, δ = 0.01) bu iki koşulda sağlandı.
- En büyük kayıplar küçük ya da zor görevlerde görüldü (Scout %25: Haberman 0.037, maternal sağlık 0.034, HCV 0.033).

## Ön kayıttan sapmalar

- Analiz planından sapma yoktur.
- Hazırlama kuralının uygulanmasında bir eksiklik (UCI'nin bazı ikincil hedefleri öznitelik olarak etiketlemesi) model koşusundan önce, yalnızca sütunların anlamına dayanarak giderildi ve seçim kaydına tarihli ek olarak yazıldı.

## Yorum

Aday sayısını dörde indirmenin maliyet avantajı yeni veride tekrarlandı. Küçük veri kümelerinde %25 alt örneklemle yapılan seçimin aşağı kalmadığı ise gösterilemedi; bu nedenle alt örneklemli tarama küçük veride varsayılan olarak önerilmemektedir.

## Veri ve kod

`benchmark/confirm.py`, `benchmark/meta_eval.py`, `benchmark/portfolio.py`; veri kümesi bazında sonuçlar TİK4 raporu Ek J ve `eAutoMLLite_TIK4_Ek_Tablolar.xlsx` (10_Bagimsiz_Dogrulama). Ayrıntı: TİK4 raporu, Bölüm 4.14.
