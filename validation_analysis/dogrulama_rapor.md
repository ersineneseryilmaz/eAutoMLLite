# Doğrulama çalışması sonuçları (ön kayıtlı)

Kilit dosyası SHA-256: `fa294b18869c87a110dafea026d692e7691ba7b6e7e537f5febdce23c5d4f155` (ön kayıt: 2026-11-15T14:36:53+00:00).
Hedef veri kümesi: 15; koşu: 75; δ = 0.01.

## Birincil hipotezler (Holm)
- **H13** — Meta (OpenML) %25 eşdeğerliği: ortalama kayıp 0.0059, üst sınır 0.0125, p = 0.1796, Holm p = 0.1796 → **desteklenmedi**.
- **H14** — Meta (OpenML) / el ile portföy CPU oranı (medyan): 0.58, p = 0.0000, Holm p = 0.0001 → **desteklendi**.

## İkincil hipotez
- **H15** — Scout %25 (12) eşdeğerliği: ortalama kayıp 0.0120, üst sınır 0.0182, p = 0.6192 → **desteklenmedi**.

## Betimsel özet (veri kümeleri ortalaması)

| Koşul | F1 | CPU (s) | Duvar (s) | Bellek (MB) | CPU hızlanması |
|---|---|---|---|---|---|
| El ile portföy %100 | 0.7374 | 38.9 | 32.3 | 6.06 | 2.43× |
| El ile portföy %25 | 0.7271 | 28.5 | 26.8 | 3.98 | 3.31× |
| Meta (OpenML) %100 | 0.7340 | 26.5 | 24.6 | 2.12 | 3.56× |
| Meta (OpenML) %25 | 0.7297 | 17.1 | 15.5 | 1.62 | 5.53× |
| Scout %25 (12) | 0.7236 | 63.1 | 52.8 | 2.83 | 1.49× |
| Tam tarama (12) | 0.7356 | 94.3 | 77.4 | 6.29 | 1.00× |

## Ön kayıttan sapmalar
- Yok.
