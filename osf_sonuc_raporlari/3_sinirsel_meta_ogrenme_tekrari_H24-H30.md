# Sonuç raporu: Sinirsel meta-öğrenmenin ön kayıtlı çok merkezli tekrarı (H24–H30)

**Proje:** eAutoMLLite – Independent clinical validation (https://osf.io/s4wkn)
**Kilit zamanı:** 19 Kasım 2026, 18:34 UTC. Kilit dosyası, SHA-256 parmak izi, ön kayıt metni ve şema eşlemeleri bu kayıttaki dosyalardadır.
**Rapor tarihi:** 24 Kasım 2026

## Summary (English)

We tried to replicate an exploratory finding that FOMAML/MAML initializations help a new hospital with five labelled patients per class. In an Indian heart-disease cohort FOMAML trailed logistic regression trained on target data only (H24 not supported). Across 56 ICU hospitals (WiDS 2020) FOMAML beat target-only logistic regression by 0.059 macro F1 in all 56 hospitals (H25 supported), but ordinary pooled pre-training on the same source hospitals was better than FOMAML by 0.059, in all 56 hospitals (H26 not supported). In an Iranian cohort sharing only seven features FOMAML trailed logistic regression by 0.096 (H29 not supported). The gain therefore comes from using source data, not from meta-learning; the module remains experimental.

## Yöntem (ön kayda uygun)

- Kalp ailesi: UCI'ın dört merkezi kaynak; hedefler Hindistan kohortu (1.000 hasta, 11 ortak öznitelik) ve İran Z-Alizadeh Sani kohortu (303 hasta, 7 ortak öznitelik). Birim: kohortun 50 rastgele bölmesi.
- Yoğun bakım ailesi: WiDS 2020; en az 300 hasta ve 40 ölümü olan 56 hastane hedef, en az 30 ölümü olan 66 hastane kaynak; 36 ortak öznitelik. Birim: hastane (10 tekrar ortalaması).
- Hedefte sınıf başına K ∈ {2, 5, 10, 20, 30} etiketli hasta; kalan hastalar test. Birincil ölçüt macro F1. Hiperparametreler önceki vaka çalışmasından değiştirilmeden alındı.
- Üstünlük ölçütü: Holm düzeltmeli tek yönlü Wilcoxon p < 0.05 ve ortalama farkın tek yönlü %95 bootstrap alt sınırı > 0. Birincil (H24–H26) ve ikincil (H27–H30) aileler ayrı düzeltildi.

## Hipotezlerin sonuçları

| Hipotez | Aile | Karşılaştırma (K = 5) | Ortalama fark (alt sınır) | Holm p | Karar |
|---|---|---|---|---|---|
| H24 | Birincil | Hindistan: FOMAML − lojistik regresyon | −0.0204 (−0.0317) | 1.000 | Desteklenmedi |
| H25 | Birincil | Yoğun bakım: FOMAML − lojistik regresyon | +0.0590 (+0.0537) | < 0.001 | Desteklendi |
| H26 | Birincil | Yoğun bakım: FOMAML − havuzlanmış ön eğitim | −0.0591 (−0.0621) | 1.000 | Desteklenmedi |
| H27 | İkincil | Hindistan: FOMAML − havuzlanmış ön eğitim | +0.0138 (+0.0033) | 0.027 | Desteklendi |
| H28 | İkincil | Yoğun bakım: üstünlük K = 5 − K = 20 | +0.0096 (+0.0046) | 0.014 | Desteklendi |
| H29 | İkincil | İran: FOMAML − lojistik regresyon | −0.0955 (−0.1120) | 1.000 | Desteklenmedi |
| H30 | İkincil | Yoğun bakım: tüm kaynaklar − 3 kaynak | +0.0054 (+0.0038) | < 0.001 | Desteklendi |

## Ön kayıtlı olmayan ek bulgular

- Hindistan kohortunda FOMAML lojistik regresyonu yalnızca sınıf başına 2 hastada geçti (+0.056); K ≥ 5'te fark negatif ve K büyüdükçe açılıyor. Ön kayıttaki tanımla iki kalp kohortunda yarar sınırı K* tanımsız, yoğun bakımda K* = 30.
- Yoğun bakımda K = 5'te FOMAML'ın ölüm duyarlılığı 0.743, özgüllüğü 0.763; havuzlanmış ön eğitimde 0.592 ve 0.877. Sınıf dengeli destek kümesiyle uyarlanan bütün yöntemler ölüm riskini gözlenen orandan yüksek tahmin etti (kalibrasyon farkı FOMAML'da +0.26, havuzlanmış ön eğitimde +0.15).
- Meta-eğitim maliyeti hedef ve tekrar başına 1.4–2.3 s CPU.

## Ön kayıttan sapmalar

Kod ve analiz planından sapma yoktur. İran kohortu ilk hazırlamada otomatik olarak indirilemediği için UCI'dan elle indirildi ve kayıtlı şema eşlemesiyle, kod değiştirilmeden sonradan analize eklendi. Bu gecikme seçim kaydına tarihli ek olarak yazıldı.

## Yorum

Birincil hipotezlerden yalnızca H25 desteklendi. H25'in desteklenip H26'nın desteklenmemesi, yoğun bakımdaki kazancın meta-öğrenmeden değil kaynak hastanelerin verisinin kullanılmasından geldiğini gösterir. Sinirsel meta-öğrenme modülü varsayılan akışa alınmamış, deneysel bileşen olarak kalmıştır. Havuzlanmış ön eğitim, çok merkezli az etiketli senaryolar için taban çizgisi olarak platforma eklenmiştir (MLP_Pooled).

## Veri ve kod

`benchmark/sinirsel_meta_onkayit.py`, `hazirla_sinirsel_meta.py`, seçim kaydı `sinirsel_meta_secim_kaydi.md`; analiz çıktıları `sinirsel_analiz`; sonuçlar `eAutoMLLite_TIK4_Ek_Tablolar.xlsx` (20_Sinirsel_Onkayit). Ayrıntı: TİK4 raporu, Bölüm 4.19.
