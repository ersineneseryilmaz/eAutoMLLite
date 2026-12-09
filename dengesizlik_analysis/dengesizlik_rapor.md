# Sınıf dengesizliğine duyarlı model seçimi: keşifsel sonuçlar

Veri kümesi: 12 (cdc_diabetes, cin_diyabet, covid_mexico, diabetes130, hcpa_postop, nhanes_diyabet, physionet2012, sepsis_a, sivep_srag, sparcs_ny, support2, wids2020); koşu: 36. Seçim ve birincil ölçüt macro F1. Veriler önceden görüldüğü için sonuçlar keşifseldir; p değerleri düzeltilmemiştir.

## Nasıl okunur

- **Kayıp:** aynı dengeleme biçimindeki tam taramanın test macro F1'i − koşulun test macro F1'i. Pozitifse koşul tam taramadan kötü. Üst sınır tek yönlü %95 bootstrap; δ = 0.01.
- **Kazanç:** koşulun test macro F1'i − bugünkü sistemin (Mevcut) tam taramasının test macro F1'i. Pozitifse bugünkünden iyi.
- **Weighted değişim:** aynı karşılaştırma weighted F1 ile (azınlık sınıfa odaklanmanın genel doğruluğa maliyeti).

## Ana tablo

| Biçim | Koşul | Macro F1 | Kayıp | Üst sınır | Kayıp > δ | Kazanç [%95 GA] | Weighted değişim | CPU hızlanması |
|---|---|---|---|---|---|---|---|---|
| Mevcut | Tam tarama (12) | 0.6433 | +0.0000 | — | 0/12 | +0.0000 [+0.0000, +0.0000] | +0.0000 | 1.00× |
| Mevcut | Scout %25 (12) | 0.6457 | -0.0025 | 0.0006 | 0/12 | +0.0025 [-0.0010, +0.0069] | -0.0010 | 3.67× |
| Mevcut | El ile %25 (4) | 0.6313 | +0.0119 | 0.0194 | 5/12 | -0.0119 [-0.0207, -0.0037] | -0.0152 | 14.78× |
| Mevcut | El ile %100 (4) | 0.6304 | +0.0128 | 0.0198 | 5/12 | -0.0128 [-0.0213, -0.0054] | -0.0231 | 4.62× |
| Mevcut | Meta-B %25 (4) | 0.6325 | +0.0107 | 0.0183 | 4/12 | -0.0107 [-0.0201, -0.0024] | -0.0045 | 15.36× |
| Ağırlık | Tam tarama (12) | 0.6589 | +0.0000 | — | 0/12 | +0.0156 [+0.0081, +0.0240] | -0.0072 | 1.00× |
| Ağırlık | Scout %25 (12) | 0.6503 | +0.0086 | 0.0141 | 4/12 | +0.0070 [+0.0007, +0.0149] | -0.0188 | 4.84× |
| Ağırlık | El ile %25 (4) | 0.6312 | +0.0277 | 0.0401 | 8/12 | -0.0121 [-0.0218, -0.0034] | -0.0329 | 14.80× |
| Ağırlık | El ile %100 (4) | 0.6310 | +0.0279 | 0.0402 | 8/12 | -0.0122 [-0.0220, -0.0037] | -0.0329 | 4.57× |
| Ağırlık | Meta-B %25 (4) | 0.6524 | +0.0065 | 0.0115 | 4/12 | +0.0091 [+0.0028, +0.0166] | -0.0128 | 16.41× |
| Eşik | Tam tarama (12) | 0.6792 | +0.0000 | — | 0/12 | +0.0359 [+0.0264, +0.0466] | +0.0207 | 1.00× |
| Eşik | Scout %25 (12) | 0.6729 | +0.0063 | 0.0103 | 6/12 | +0.0297 [+0.0196, +0.0399] | +0.0150 | 5.24× |
| Eşik | El ile %25 (4) | 0.6752 | +0.0040 | 0.0084 | 3/12 | +0.0319 [+0.0232, +0.0414] | +0.0190 | 10.98× |
| Eşik | El ile %100 (4) | 0.6788 | +0.0004 | 0.0015 | 0/12 | +0.0355 [+0.0263, +0.0460] | +0.0211 | 3.91× |
| Eşik | Meta-B %25 (4) | 0.6704 | +0.0088 | 0.0142 | 5/12 | +0.0271 [+0.0185, +0.0362] | +0.0136 | 14.30× |
| Ağırlık + eşik | Tam tarama (12) | 0.6803 | +0.0000 | — | 0/12 | +0.0370 [+0.0274, +0.0469] | +0.0185 | 1.00× |
| Ağırlık + eşik | Scout %25 (12) | 0.6677 | +0.0126 | 0.0176 | 7/12 | +0.0244 [+0.0119, +0.0373] | +0.0070 | 4.96× |
| Ağırlık + eşik | El ile %25 (4) | 0.6739 | +0.0063 | 0.0098 | 4/12 | +0.0307 [+0.0223, +0.0401] | +0.0159 | 12.18× |
| Ağırlık + eşik | El ile %100 (4) | 0.6784 | +0.0018 | 0.0039 | 1/12 | +0.0352 [+0.0253, +0.0455] | +0.0189 | 4.24× |
| Ağırlık + eşik | Meta-B %25 (4) | 0.6648 | +0.0155 | 0.0216 | 6/12 | +0.0215 [+0.0096, +0.0324] | +0.0049 | 16.46× |

## Klinik ölçütler (seçilen model, dış test, veri kümeleri ortalaması)

| Biçim | Koşul | Duyarlılık | Özgüllük | PPV | PR-AUC | Brier | Kalibrasyon farkı | Eşik |
|---|---|---|---|---|---|---|---|---|
| Mevcut | Tam tarama (12) | 0.464 | 0.876 | 0.377 | 0.372 | 0.108 | +0.058 | — |
| Mevcut | Scout %25 (12) | 0.483 | 0.874 | 0.379 | 0.373 | 0.107 | +0.053 | — |
| Mevcut | El ile %25 (4) | 0.542 | 0.845 | 0.378 | 0.395 | 0.121 | +0.133 | — |
| Mevcut | Meta-B %25 (4) | 0.498 | 0.869 | 0.403 | 0.397 | 0.111 | +0.103 | — |
| Ağırlık | Tam tarama (12) | 0.605 | 0.843 | 0.345 | 0.409 | 0.116 | +0.135 | — |
| Ağırlık | Scout %25 (12) | 0.650 | 0.820 | 0.330 | 0.403 | 0.126 | +0.159 | — |
| Ağırlık | El ile %25 (4) | 0.706 | 0.792 | 0.295 | 0.407 | 0.140 | +0.200 | — |
| Ağırlık | Meta-B %25 (4) | 0.616 | 0.833 | 0.343 | 0.406 | 0.120 | +0.140 | — |
| Eşik | Tam tarama (12) | 0.473 | 0.912 | 0.409 | 0.422 | 0.084 | +0.025 | 0.30 |
| Eşik | Scout %25 (12) | 0.506 | 0.898 | 0.386 | 0.410 | 0.108 | +0.100 | 0.38 |
| Eşik | El ile %25 (4) | 0.481 | 0.909 | 0.397 | 0.406 | 0.107 | +0.085 | 0.39 |
| Eşik | Meta-B %25 (4) | 0.509 | 0.896 | 0.380 | 0.409 | 0.118 | +0.114 | 0.45 |
| Ağırlık + eşik | Tam tarama (12) | 0.496 | 0.905 | 0.400 | 0.423 | 0.134 | +0.179 | 0.61 |
| Ağırlık + eşik | Scout %25 (12) | 0.546 | 0.880 | 0.364 | 0.413 | 0.138 | +0.181 | 0.50 |
| Ağırlık + eşik | El ile %25 (4) | 0.502 | 0.901 | 0.388 | 0.408 | 0.130 | +0.159 | 0.52 |
| Ağırlık + eşik | Meta-B %25 (4) | 0.552 | 0.876 | 0.365 | 0.412 | 0.135 | +0.176 | 0.60 |

Kalibrasyon farkı: ortalama tahmin edilen risk − gözlenen oran. Sınıf ağırlığı olasılıkları yukarı çeker; eşik seçimi olasılıkları değiştirmez, yalnızca kararı değiştirir.

## Veri kümesi bazında macro F1 (tam tarama / el ile %25, tohum ortalaması)

| Kaynak | Veri kümesi | Mevcut: tam / el ile | Ağırlık: tam / el ile | Eşik: tam / el ile | Ağırlık + eşik: tam / el ile |
|---|---|---|---|---|---|
| 4.17 | cdc_diabetes | 0.633 / 0.632 | 0.634 / 0.634 | 0.671 / 0.671 | 0.673 / 0.671 |
| 4.17 | covid_mexico | 0.686 / 0.686 | 0.694 / 0.694 | 0.716 / 0.718 | 0.716 / 0.716 |
| 4.17 | diabetes130 | 0.517 / 0.475 | 0.531 / 0.489 | 0.553 / 0.546 | 0.559 / 0.542 |
| 4.17 | physionet2012 | 0.705 / 0.684 | 0.728 / 0.694 | 0.722 / 0.724 | 0.714 / 0.715 |
| 4.17 | support2 | 0.794 / 0.806 | 0.795 / 0.794 | 0.806 / 0.811 | 0.807 / 0.809 |
| 4.17 | wids2020 | 0.706 / 0.697 | 0.707 / 0.668 | 0.736 / 0.714 | 0.737 / 0.719 |
| 4.20 | cin_diyabet | 0.584 / 0.573 | 0.633 / 0.559 | 0.662 / 0.653 | 0.657 / 0.653 |
| 4.20 | hcpa_postop | 0.645 / 0.613 | 0.674 / 0.601 | 0.701 / 0.687 | 0.701 / 0.687 |
| 4.20 | nhanes_diyabet | 0.689 / 0.680 | 0.708 / 0.687 | 0.704 / 0.700 | 0.709 / 0.704 |
| 4.20 | sepsis_a | 0.564 / 0.534 | 0.590 / 0.557 | 0.591 / 0.597 | 0.598 / 0.601 |
| 4.20 | sivep_srag | 0.635 / 0.635 | 0.651 / 0.635 | 0.687 / 0.672 | 0.682 / 0.670 |
| 4.20 | sparcs_ny | 0.562 / 0.561 | 0.562 / 0.561 | 0.600 / 0.609 | 0.611 / 0.601 |

## Tam taramanın seçtiği modeller (koşu sayısı)

| Biçim | AdaBoost | DecisionTree | ExtraTrees | GaussianNB | GradientBoosting | LightGBM | LogisticRegression | MLP | SVM | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|
| Mevcut | 0 | 5 | 0 | 3 | 0 | 6 | 9 | 5 | 7 | 1 |
| Ağırlık | 0 | 0 | 0 | 0 | 0 | 23 | 3 | 1 | 0 | 9 |
| Eşik | 1 | 0 | 4 | 0 | 6 | 19 | 4 | 0 | 0 | 2 |
| Ağırlık + eşik | 3 | 0 | 4 | 0 | 3 | 20 | 6 | 0 | 0 | 0 |

## Önceki koşuların yeniden üretimi (Mevcut biçimi)

Model test macro F1'lerinde en büyük mutlak fark: 0.000000 (36 koşu). Sıfıra yakın değer bölmelerin ve modellerin aynı olduğunu gösterir; kütüphane sürümü farklıysa küçük farklar beklenir.
