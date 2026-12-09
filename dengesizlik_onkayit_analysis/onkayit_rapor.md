# Sınıf dengesizliğine duyarlı seçim: ön kayıtlı sonuçlar

Kilit dosyası SHA-256: `8612241f4f8ba0c2065dc54139e0b3c24cf65fb0ffccb412a1a7e225697a82be` (ön kayıt: 2026-11-26T17:41:07+00:00). Veri kümesi: 6 (dogum_erken, meps_yatis, nhamcs_acil, nhis_kah, nsduh_depresyon, vitaldb_yb); koşu: 18.

## Önceden kayıtlı hipotezler

| Hipotez | Aile | Tür | n | Değer | Sınır | Lehte / aşan veri | p | Holm p | Karar |
|---|---|---|---|---|---|---|---|---|---|
| H43 | birincil | üstünlük | 6 | +0.0356 | +0.0209 | 6 | 0.0156 | 0.0469 | Desteklendi |
| H44 | birincil | üstünlük | 6 | +0.0345 | +0.0244 | 6 | 0.0156 | 0.0469 | Desteklendi |
| H45 | birincil | aşağı kalmama | 6 | -0.0340 | -0.0179 | 0 | 0.0156 | 0.0469 | Desteklendi |
| H46 | ikincil | aşağı kalmama | 6 | +0.0010 | +0.0055 | 0 | 0.0156 | 0.0469 | Desteklendi |
| H47 | ikincil | aşağı kalmama | 6 | +0.0005 | +0.0019 | 0 | 0.0156 | 0.0469 | Desteklendi |
| H48 | ikincil | aşağı kalmama | 6 | -0.0067 | +0.0138 | 2 | 0.1562 | 0.1562 | Desteklenmedi |

Değer: üstünlükte ortalama fark (alt sınır), aşağı kalmamada ortalama kayıp (üst sınır). Üstünlükte 'lehte' farkın pozitif olduğu, aşağı kalmamada 'aşan' kaybın δ'yı aştığı veri kümesi sayısıdır.

## Bilgi amaçlı özet (veri kümeleri ortalaması)

| Biçim | Koşul | Macro F1 | Kayıp | Üst sınır | Kazanç | Weighted değişim | CPU hızlanması |
|---|---|---|---|---|---|---|---|
| Mevcut | Tam tarama (12) | 0.6469 | +0.0000 | — | +0.0000 | +0.0000 | 1.00× |
| Mevcut | Scout %25 (12) | 0.6468 | +0.0001 | 0.0048 | -0.0001 | -0.0063 | 3.27× |
| Mevcut | El ile %25 (4) | 0.6282 | +0.0187 | 0.0293 | -0.0187 | -0.0324 | 20.26× |
| Mevcut | El ile %100 (4) | 0.6310 | +0.0159 | 0.0277 | -0.0159 | -0.0234 | 6.66× |
| Mevcut | Meta-B %25 (4) | 0.6302 | +0.0167 | 0.0334 | -0.0167 | -0.0164 | 11.85× |
| Ağırlık | Tam tarama (12) | 0.6598 | +0.0000 | — | +0.0128 | +0.0008 | 1.00× |
| Ağırlık | Scout %25 (12) | 0.6518 | +0.0079 | 0.0157 | +0.0049 | -0.0083 | 4.72× |
| Ağırlık | El ile %25 (4) | 0.6337 | +0.0261 | 0.0336 | -0.0132 | -0.0320 | 23.96× |
| Ağırlık | El ile %100 (4) | 0.6326 | +0.0271 | 0.0351 | -0.0143 | -0.0312 | 7.87× |
| Ağırlık | Meta-B %25 (4) | 0.6487 | +0.0110 | 0.0181 | +0.0018 | -0.0134 | 14.29× |
| Eşik | Tam tarama (12) | 0.6825 | +0.0000 | — | +0.0356 | +0.0340 | 1.00× |
| Eşik | Scout %25 (12) | 0.6810 | +0.0014 | 0.0055 | +0.0341 | +0.0342 | 5.08× |
| Eşik | El ile %25 (4) | 0.6814 | +0.0010 | 0.0055 | +0.0345 | +0.0351 | 20.89× |
| Eşik | El ile %100 (4) | 0.6820 | +0.0005 | 0.0019 | +0.0351 | +0.0335 | 6.36× |
| Eşik | Meta-B %25 (4) | 0.6730 | +0.0094 | 0.0177 | +0.0261 | +0.0306 | 17.37× |
| Ağırlık + eşik | Tam tarama (12) | 0.6831 | +0.0000 | — | +0.0362 | +0.0332 | 1.00× |
| Ağırlık + eşik | Scout %25 (12) | 0.6759 | +0.0072 | 0.0121 | +0.0290 | +0.0284 | 5.10× |
| Ağırlık + eşik | El ile %25 (4) | 0.6797 | +0.0034 | 0.0062 | +0.0328 | +0.0345 | 25.38× |
| Ağırlık + eşik | El ile %100 (4) | 0.6831 | -0.0000 | 0.0025 | +0.0362 | +0.0349 | 7.73× |
| Ağırlık + eşik | Meta-B %25 (4) | 0.6744 | +0.0087 | 0.0147 | +0.0275 | +0.0284 | 19.91× |

## Ön kayıttan sapmalar
- Kod değişti: hazirla_dengesizlik.py
