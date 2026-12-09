# Sınıf dengesizliğine duyarlı model seçimi: keşifsel sonuçlar

Veri kümesi: 1 (sepsis_a); koşu: 1. Seçim ve birincil ölçüt macro F1. Veriler önceden görüldüğü için sonuçlar keşifseldir; p değerleri düzeltilmemiştir.

## Nasıl okunur

- **Kayıp:** aynı dengeleme biçimindeki tam taramanın test macro F1'i − koşulun test macro F1'i. Pozitifse koşul tam taramadan kötü. Üst sınır tek yönlü %95 bootstrap; δ = 0.01.
- **Kazanç:** koşulun test macro F1'i − bugünkü sistemin (Mevcut) tam taramasının test macro F1'i. Pozitifse bugünkünden iyi.
- **Weighted değişim:** aynı karşılaştırma weighted F1 ile (azınlık sınıfa odaklanmanın genel doğruluğa maliyeti).

## Ana tablo

| Biçim | Koşul | Macro F1 | Kayıp | Üst sınır | Kayıp > δ | Kazanç [%95 GA] | Weighted değişim | CPU hızlanması |
|---|---|---|---|---|---|---|---|---|
| Mevcut | Tam tarama (12) | 0.5319 | +0.0000 | — | 0/1 | +0.0000 [—, —] | +0.0000 | 1.00× |
| Mevcut | Scout %25 (12) | 0.5319 | +0.0000 | — | 0/1 | +0.0000 [—, —] | +0.0000 | 1.69× |
| Mevcut | El ile %25 (4) | 0.5226 | +0.0094 | — | 0/1 | -0.0094 [—, —] | +0.0383 | 4.24× |
| Mevcut | El ile %100 (4) | 0.4902 | +0.0418 | — | 1/1 | -0.0418 [—, —] | -0.0649 | 2.67× |
| Mevcut | Meta-B %25 (4) | 0.5226 | +0.0094 | — | 0/1 | -0.0094 [—, —] | +0.0383 | 3.23× |
| Ağırlık | Tam tarama (12) | 0.5103 | +0.0000 | — | 0/1 | -0.0217 [—, —] | -0.0204 | 1.00× |
| Ağırlık | Scout %25 (12) | 0.5319 | -0.0217 | — | 0/1 | +0.0000 [—, —] | +0.0000 | 1.72× |
| Ağırlık | El ile %25 (4) | 0.5867 | -0.0764 | — | 0/1 | +0.0547 [—, —] | +0.0292 | 4.50× |
| Ağırlık | El ile %100 (4) | 0.4902 | +0.0201 | — | 1/1 | -0.0418 [—, —] | -0.0649 | 2.84× |
| Ağırlık | Meta-B %25 (4) | 0.5601 | -0.0498 | — | 0/1 | +0.0281 [—, —] | +0.0322 | 3.19× |
| Eşik | Tam tarama (12) | 0.5278 | +0.0000 | — | 0/1 | -0.0042 [—, —] | -0.0148 | 1.00× |
| Eşik | Scout %25 (12) | 0.5379 | -0.0101 | — | 0/1 | +0.0059 [—, —] | +0.0309 | 1.72× |
| Eşik | El ile %25 (4) | 0.5379 | -0.0101 | — | 0/1 | +0.0059 [—, —] | +0.0309 | 4.20× |
| Eşik | El ile %100 (4) | 0.5278 | +0.0000 | — | 0/1 | -0.0042 [—, —] | -0.0148 | 2.77× |
| Eşik | Meta-B %25 (4) | 0.5130 | +0.0148 | — | 1/1 | -0.0190 [—, —] | +0.0307 | 3.98× |
| Ağırlık + eşik | Tam tarama (12) | 0.5278 | +0.0000 | — | 0/1 | -0.0042 [—, —] | -0.0148 | 1.00× |
| Ağırlık + eşik | Scout %25 (12) | 0.5379 | -0.0101 | — | 0/1 | +0.0059 [—, —] | +0.0309 | 1.69× |
| Ağırlık + eşik | El ile %25 (4) | 0.5379 | -0.0101 | — | 0/1 | +0.0059 [—, —] | +0.0309 | 4.37× |
| Ağırlık + eşik | El ile %100 (4) | 0.5278 | +0.0000 | — | 0/1 | -0.0042 [—, —] | -0.0148 | 2.92× |
| Ağırlık + eşik | Meta-B %25 (4) | 0.5601 | -0.0323 | — | 0/1 | +0.0281 [—, —] | +0.0322 | 3.48× |

## Klinik ölçütler (seçilen model, dış test, veri kümeleri ortalaması)

| Biçim | Koşul | Duyarlılık | Özgüllük | PPV | PR-AUC | Brier | Kalibrasyon farkı | Eşik |
|---|---|---|---|---|---|---|---|---|
| Mevcut | Tam tarama (12) | 0.190 | 0.896 | 0.121 | 0.154 | 0.064 | +0.002 | — |
| Mevcut | Scout %25 (12) | 0.190 | 0.896 | 0.121 | 0.154 | 0.064 | +0.002 | — |
| Mevcut | El ile %25 (4) | 0.048 | 0.993 | 0.333 | 0.156 | 0.065 | -0.015 | — |
| Mevcut | Meta-B %25 (4) | 0.048 | 0.993 | 0.333 | 0.156 | 0.065 | -0.015 | — |
| Ağırlık | Tam tarama (12) | 0.190 | 0.860 | 0.093 | 0.088 | 0.140 | +0.068 | — |
| Ağırlık | Scout %25 (12) | 0.190 | 0.896 | 0.121 | 0.154 | 0.064 | +0.002 | — |
| Ağırlık | El ile %25 (4) | 0.238 | 0.939 | 0.227 | 0.173 | 0.100 | +0.151 | — |
| Ağırlık | Meta-B %25 (4) | 0.143 | 0.961 | 0.214 | 0.127 | 0.085 | -0.019 | — |
| Eşik | Tam tarama (12) | 0.238 | 0.864 | 0.116 | 0.203 | 0.063 | +0.003 | 0.13 |
| Eşik | Scout %25 (12) | 0.095 | 0.968 | 0.182 | 0.157 | 0.065 | +0.005 | 0.19 |
| Eşik | El ile %25 (4) | 0.095 | 0.968 | 0.182 | 0.157 | 0.065 | +0.005 | 0.19 |
| Eşik | Meta-B %25 (4) | 0.048 | 0.978 | 0.143 | 0.093 | 0.189 | +0.238 | 0.97 |
| Ağırlık + eşik | Tam tarama (12) | 0.238 | 0.864 | 0.116 | 0.203 | 0.063 | +0.003 | 0.13 |
| Ağırlık + eşik | Scout %25 (12) | 0.095 | 0.968 | 0.182 | 0.157 | 0.065 | +0.005 | 0.19 |
| Ağırlık + eşik | El ile %25 (4) | 0.095 | 0.968 | 0.182 | 0.157 | 0.065 | +0.005 | 0.19 |
| Ağırlık + eşik | Meta-B %25 (4) | 0.143 | 0.961 | 0.214 | 0.127 | 0.085 | -0.019 | 0.49 |

Kalibrasyon farkı: ortalama tahmin edilen risk − gözlenen oran. Sınıf ağırlığı olasılıkları yukarı çeker; eşik seçimi olasılıkları değiştirmez, yalnızca kararı değiştirir.

## Veri kümesi bazında macro F1 (tam tarama / el ile %25, tohum ortalaması)

| Kaynak | Veri kümesi | Mevcut: tam / el ile | Ağırlık: tam / el ile | Eşik: tam / el ile | Ağırlık + eşik: tam / el ile |
|---|---|---|---|---|---|
| 4.20 | sepsis_a | 0.532 / 0.523 | 0.510 / 0.587 | 0.528 / 0.538 | 0.528 / 0.538 |

## Tam taramanın seçtiği modeller (koşu sayısı)

| Biçim | ExtraTrees | KNN | SVM |
|---|---|---|---|
| Mevcut | 0 | 0 | 1 |
| Ağırlık | 0 | 1 | 0 |
| Eşik | 1 | 0 | 0 |
| Ağırlık + eşik | 1 | 0 | 0 |
