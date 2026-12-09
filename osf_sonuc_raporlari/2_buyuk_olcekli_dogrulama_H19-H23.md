# Sonuç raporu: Büyük ölçekli klinik veri kümeleriyle ön kayıtlı doğrulama (H19–H23)

**Proje:** eAutoMLLite – Independent clinical validation (https://osf.io/s4wkn)
**Kilit zamanı:** 17 Kasım 2026, 16:19 UTC. Kilit dosyası, SHA-256 parmak izi ve ön kayıt metni bu kayıttaki `on_kayit.md` ve `kilit.json` dosyalarındadır.
**Rapor tarihi:** 24 Kasım 2026

## Summary (English)

On six real clinical datasets with more than 5,000 records, a 12-model scout search on a 25% subsample was non-inferior to the full search in weighted F1 (loss 0.0006, upper bound 0.0019) and macro F1 (loss 0.0001), and reduced selection CPU time by a median factor of 5.3. A fixed four-model portfolio was non-inferior in weighted F1 but not in macro F1 (loss 0.0102), with the loss concentrated in two datasets with small minority classes. Four of five hypotheses were supported; there were no deviations.

## Yöntem (ön kayda uygun)

- Analize giren 6 veri kümesi: diyabette 30 gün içinde yeniden yatış (UCI 296), BRFSS 2014 diyabet (UCI 891), SUPPORT hastane içi ölüm (UCI 880), PhysioNet 2012 yoğun bakım ölümü, Meksika COVID-19 ölümü ve WiDS 2020 (GOSSIS) yoğun bakım ölümü. 30.000 satırdan büyük olanlardan hedefe göre tabakalı sabit örneklem alındı (tohum 2026).
- 3 tohum, %80/%20 dış bölme, 5 × 1 tabakalı çapraz doğrulama, 12 model.
- Birincil aile H19–H21, ikincil aile H22–H23; her aile ayrı Holm düzeltmesiyle değerlendirildi.

## Hipotezlerin sonuçları

| Hipotez | Öngörü | Sonuç değeri | Karar |
|---|---|---|---|
| H19 | Scout %25 weighted F1'de aşağı kalmaz | Kayıp 0.0006, üst sınır 0.0019, Holm p = 0.047 | Desteklendi |
| H20 | Scout %25 CPU süresini en az 2 kat azaltır | Medyan 5.33 kat (3.4–7.5), Holm p = 0.047 | Desteklendi |
| H21 | El ile portföy %25 weighted F1'de aşağı kalmaz | Kayıp 0.0011, üst sınır 0.0026, Holm p = 0.047 | Desteklendi |
| H22 | Scout %25 macro F1'de aşağı kalmaz | Kayıp 0.0001, üst sınır 0.0030, Holm p = 0.031 | Desteklendi |
| H23 | El ile portföy %25 macro F1'de aşağı kalmaz | Kayıp 0.0102, üst sınır 0.0223, p = 0.500 | Desteklenmedi |

Altı veri kümesiyle tek yönlü Wilcoxon testinin ulaşabileceği en küçük p değeri 0.0156'dır; desteklenen hipotezlerde sonuç altı veri kümesinin altısında aynı yöndedir.

## Ön kayıtlı olmayan ek bulgular

- Dört Scout oranında (%15–30) weighted F1 kaybı 0.002'nin altında, hızlanma 4.2–9.8 kat.
- %25 Scout'ta tam taramanın en iyi modeli ilk iki aday arasında %89 oranında bulundu (küçük veride yaklaşık %35).
- H23'teki kayıp diyabette yeniden yatış (0.041) ve PhysioNet 2012 (0.021) verilerinde toplandı. Dengeli doğrulukta (ön kayıt dışı ölçüt) tüm koşulların üst sınırı 0.004'ün altında kaldı.
- Keşifsel iki yönlü eşdeğerlik (TOST) H19, H21 ve H22 koşullarında sağlandı.

## Ön kayıttan sapmalar

Sapma yoktur. Einstein COVID-19 verisi kopyalar çıkarıldıktan sonra 1.116 tekil satırla 5.000 satır ölçütünü sağlamadığı için kayıtlı kurala göre dışlandı. Uygun birincil aday sayısı alt sınıra (6) ulaştığı için yedek adaylar kullanılmadı.

## Yorum

Alt örneklemli taramanın asıl iddiası olan büyük veride hızlanma ve aşağı kalmama, altı bağımsız klinik veri kümesinde ön kayıtlı olarak doğrulandı. Sabit dört adaylı portföy büyük ve dengesiz veride azınlık sınıfa duyarlı metrikte kayıp verebilmektedir.

## Veri ve kod

`benchmark/buyuk_veri.py`, `hazirla_buyuk_veri.py`, seçim kaydı `buyuk_veri_secim_kaydi.md`; sonuçlar `eAutoMLLite_TIK4_Ek_Tablolar.xlsx` (16_Buyuk_Veri, 17_Buyuk_Veri_Kosu). Ayrıntı: TİK4 raporu, Bölüm 4.17.
