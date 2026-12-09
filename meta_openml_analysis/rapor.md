# Meta-öğrenme: OpenML deneyim tabanı

Hedef koşu: 95; kaynak görev: 52; δ = 0.01; k = 4 (önceden sabit).

## Eşdeğerlik (tam taramaya göre)

| Koşul | Oran | Ort. kayıp | Tek yönlü üst sınır | p (Holm) | Eşdeğer | CPU hızlanması |
|---|---|---|---|---|---|---|
| El ile portföy | 15 | 0.0007 | 0.0064 | 0.0373 | True | 2.8539 |
| El ile portföy | 20 | 0.0066 | 0.0139 | 0.0955 | False | 2.7903 |
| El ile portföy | 25 | -0.0042 | 0.0018 | 0.0042 | True | 2.7437 |
| El ile portföy | 30 | 0.0052 | 0.0125 | 0.1216 | False | 2.6308 |
| El ile portföy | 100 | -0.0002 | 0.0038 | 0.0042 | True | 2.2002 |
| Meta ile (OpenML + klinik) | 15 | 0.0048 | 0.0124 | 0.0966 | False | 4.3709 |
| Meta ile (OpenML + klinik) | 20 | 0.0054 | 0.0145 | 0.1253 | False | 4.2429 |
| Meta ile (OpenML + klinik) | 25 | 0.0073 | 0.0158 | 0.1377 | False | 4.0971 |
| Meta ile (OpenML + klinik) | 30 | 0.0042 | 0.0109 | 0.1253 | False | 3.8904 |
| Meta ile (OpenML + klinik) | 100 | 0.0009 | 0.0055 | 0.0155 | True | 2.9483 |
| Meta ile (OpenML) | 15 | 0.0056 | 0.0137 | 0.0770 | False | 6.0411 |
| Meta ile (OpenML) | 20 | 0.0076 | 0.0150 | 0.0766 | False | 5.6771 |
| Meta ile (OpenML) | 25 | 0.0001 | 0.0078 | 0.0282 | True | 5.4925 |
| Meta ile (OpenML) | 30 | 0.0020 | 0.0075 | 0.0663 | False | 5.2419 |
| Meta ile (OpenML) | 100 | -0.0026 | 0.0020 | 0.0031 | True | 3.7427 |
| Meta olmadan (12) | 15 | 0.0103 | 0.0181 | 0.7381 | False | 1.4305 |
| Meta olmadan (12) | 20 | 0.0113 | 0.0205 | 0.7381 | False | 1.3832 |
| Meta olmadan (12) | 25 | 0.0001 | 0.0095 | 0.0165 | True | 1.3499 |
| Meta olmadan (12) | 30 | 0.0066 | 0.0150 | 0.3380 | False | 1.2887 |
| Meta olmadan (12) | 100 | 0.0000 | 0.0000 | 0.0000 | True | 1.0000 |
| Rastgele (4) | 15 | 0.0135 | 0.0199 | 0.5169 | False | 4.2275 |
| Rastgele (4) | 20 | 0.0091 | 0.0160 | 0.4202 | False | 4.0261 |
| Rastgele (4) | 25 | 0.0071 | 0.0128 | 0.4202 | False | 3.9534 |
| Rastgele (4) | 30 | 0.0061 | 0.0118 | 0.4202 | False | 3.7540 |
| Rastgele (4) | 100 | 0.0035 | 0.0065 | 0.0029 | True | 2.9718 |
| Öğrenilmiş portföy (OpenML + klinik) | 15 | 0.0065 | 0.0129 | 0.1688 | False | 3.6456 |
| Öğrenilmiş portföy (OpenML + klinik) | 20 | 0.0062 | 0.0141 | 0.1688 | False | 3.4737 |
| Öğrenilmiş portföy (OpenML + klinik) | 25 | 0.0021 | 0.0107 | 0.0460 | False | 3.3728 |
| Öğrenilmiş portföy (OpenML + klinik) | 30 | 0.0018 | 0.0107 | 0.0903 | False | 3.1265 |
| Öğrenilmiş portföy (OpenML + klinik) | 100 | -0.0027 | 0.0038 | 0.0222 | True | 2.1332 |
| Öğrenilmiş portföy (OpenML) | 15 | 0.0056 | 0.0136 | 0.2170 | False | 3.2348 |
| Öğrenilmiş portföy (OpenML) | 20 | 0.0080 | 0.0166 | 0.2170 | False | 3.0757 |
| Öğrenilmiş portföy (OpenML) | 25 | 0.0036 | 0.0121 | 0.1749 | False | 2.9413 |
| Öğrenilmiş portföy (OpenML) | 30 | 0.0037 | 0.0135 | 0.2170 | False | 2.7353 |
| Öğrenilmiş portföy (OpenML) | 100 | -0.0003 | 0.0077 | 0.1003 | False | 1.8711 |
| Öğrenilmiş portföy (yalnız klinik) | 15 | 0.0074 | 0.0143 | 0.6620 | False | 4.4075 |
| Öğrenilmiş portföy (yalnız klinik) | 20 | 0.0050 | 0.0119 | 0.6620 | False | 4.2394 |
| Öğrenilmiş portföy (yalnız klinik) | 25 | 0.0071 | 0.0139 | 0.6620 | False | 4.1230 |
| Öğrenilmiş portföy (yalnız klinik) | 30 | 0.0052 | 0.0101 | 0.3341 | False | 3.7980 |
| Öğrenilmiş portföy (yalnız klinik) | 100 | 0.0056 | 0.0099 | 0.3637 | False | 2.6793 |

## El ile portföye karşı (H2)

| Oran | Koşul | Fark (koşul − el ile) | p (çift yönlü) | Veri kümesi |
|---|---|---|---|---|
| 15 | Meta ile (OpenML + klinik) | 0.0041 | 0.1568 | 18 |
| 15 | Meta ile (OpenML) | 0.0049 | 0.8106 | 18 |
| 15 | Öğrenilmiş portföy (OpenML + klinik) | 0.0058 | 0.1634 | 18 |
| 15 | Öğrenilmiş portföy (OpenML) | 0.0049 | 0.4330 | 18 |
| 15 | Öğrenilmiş portföy (yalnız klinik) | 0.0067 | 0.0248 | 18 |
| 20 | Meta ile (OpenML + klinik) | -0.0012 | 0.7171 | 19 |
| 20 | Meta ile (OpenML) | 0.0010 | 0.4440 | 19 |
| 20 | Öğrenilmiş portföy (OpenML + klinik) | -0.0004 | 0.8880 | 19 |
| 20 | Öğrenilmiş portföy (OpenML) | 0.0015 | 0.9519 | 19 |
| 20 | Öğrenilmiş portföy (yalnız klinik) | -0.0016 | 0.9199 | 19 |
| 25 | Meta ile (OpenML + klinik) | 0.0115 | 0.0217 | 19 |
| 25 | Meta ile (OpenML) | 0.0043 | 0.1977 | 19 |
| 25 | Öğrenilmiş portföy (OpenML + klinik) | 0.0063 | 0.2049 | 19 |
| 25 | Öğrenilmiş portföy (OpenML) | 0.0078 | 0.0207 | 19 |
| 25 | Öğrenilmiş portföy (yalnız klinik) | 0.0113 | 0.0106 | 19 |
| 30 | Meta ile (OpenML + klinik) | -0.0009 | 0.9519 | 19 |
| 30 | Meta ile (OpenML) | -0.0032 | 0.8248 | 19 |
| 30 | Öğrenilmiş portföy (OpenML + klinik) | -0.0034 | 0.7936 | 19 |
| 30 | Öğrenilmiş portföy (OpenML) | -0.0014 | 0.4207 | 19 |
| 30 | Öğrenilmiş portföy (yalnız klinik) | 0.0000 | 0.6435 | 19 |
| 100 | Meta ile (OpenML + klinik) | 0.0011 | 0.9196 | 19 |
| 100 | Meta ile (OpenML) | -0.0024 | 0.1994 | 19 |
| 100 | Öğrenilmiş portföy (OpenML + klinik) | -0.0026 | 0.3652 | 19 |
| 100 | Öğrenilmiş portföy (OpenML) | -0.0001 | 0.5869 | 19 |
| 100 | Öğrenilmiş portföy (yalnız klinik) | 0.0058 | 0.0671 | 19 |

## Öğrenme eğrisi (H3)

- Meta ile, %25: Spearman ρ(kaynak sayısı, kayıp) = 0.028 (p = 0.7654)
- Meta ile, %100: Spearman ρ(kaynak sayısı, kayıp) = -0.006 (p = 0.9472)
- Öğrenilmiş portföy, %25: Spearman ρ(kaynak sayısı, kayıp) = 0.127 (p = 0.1776)
- Öğrenilmiş portföy, %100: Spearman ρ(kaynak sayısı, kayıp) = 0.001 (p = 0.9888)
