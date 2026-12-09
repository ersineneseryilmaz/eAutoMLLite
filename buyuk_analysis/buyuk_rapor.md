# Büyük ölçekli doğrulama sonuçları (ön kayıtlı)

Kilit dosyası SHA-256: `9790560b4c1bf46fc4f564ea3560e0575597656627bfe68955c9ce3ee6eb72ff` (ön kayıt: 2026-11-17T16:19:08+00:00).
Veri kümesi: 6; koşu: 18; δ = 0.01.

## Birincil hipotezler (Holm)
- **H19** Scout %25 eşdeğerliği (weighted F1): kayıp 0.0006, üst sınır 0.0019, p = 0.0156, Holm p = 0.0469, kayıp > δ olan veri kümesi 0 → **desteklendi**.
- **H20** Scout %25 CPU hızlanması ≥ 2×: medyan 5.33×, p = 0.0156, Holm p = 0.0469 → **desteklendi**.
- **H21** El ile %25 eşdeğerliği (weighted F1): kayıp 0.0011, üst sınır 0.0026, p = 0.0156, Holm p = 0.0469 → **desteklendi**.

## İkincil hipotezler (Holm)
- **H22** Scout %25 eşdeğerliği (macro F1): kayıp 0.0001, üst sınır 0.0030, Holm p = 0.0312 → **desteklendi**.
- **H23** El ile %25 eşdeğerliği (macro F1): kayıp 0.0102, üst sınır 0.0223, Holm p = 0.5000 → **desteklenmedi**.

## Betimsel özet (weighted F1; veri kümeleri ortalaması)

| Koşul | F1 | Kayıp | Üst sınır | CPU (s) | CPU hızlanması | Bellek (MB) | Hit@2 |
|---|---|---|---|---|---|---|---|
| El ile %100 (4) | 0.8507 | 0.0011 | 0.0026 | 307.8 | 3.89× | 245.6 | 0.00 |
| El ile %25 (4) | 0.8506 | 0.0011 | 0.0026 | 108.5 | 11.15× | 225.4 | 0.00 |
| Scout %15 (12) | 0.8512 | 0.0005 | 0.0015 | 114.0 | 9.83× | 78.8 | 0.72 |
| Scout %20 (12) | 0.8501 | 0.0016 | 0.0051 | 156.6 | 7.05× | 92.4 | 0.83 |
| Scout %25 (12) | 0.8511 | 0.0006 | 0.0019 | 197.0 | 5.33× | 107.7 | 0.89 |
| Scout %30 (12) | 0.8501 | 0.0016 | 0.0036 | 246.2 | 4.19× | 118.8 | 0.83 |
| Tam tarama (12) | 0.8517 | 0.0000 | nan | 1188.9 | 1.00× | 238.9 | 1.00 |

## Betimsel: dengeli doğruluk

| Koşul | Kayıp | Üst sınır |
|---|---|---|
| El ile %100 (4) | 0.0012 | 0.0037 |
| El ile %25 (4) | 0.0012 | 0.0037 |
| Scout %15 (12) | 0.0010 | 0.0029 |
| Scout %20 (12) | 0.0012 | 0.0037 |
| Scout %25 (12) | 0.0008 | 0.0023 |
| Scout %30 (12) | 0.0008 | 0.0023 |

## Ön kayıttan sapmalar
- Yok.
