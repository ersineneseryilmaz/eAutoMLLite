# Duyarlılık analizi: TabPFN doğruluğu (tahmin süresi ölçümü olmadan yeniden koşu)

Kaynaklara göre TabPFN koşuları: ana: 22, düzeltme: 17, çoğunluk sınıfı: 6

| Hipotez | Metrik | n | Ortalama fark (TabPFN − eAutoMLLite) | Üst sınır | p (düzeltmesiz) |
|---|---|---|---|---|---|
| H39 | f1_weighted | 15 | -0.0326 | +0.0162 | 0.1947 |
| H42 | f1_macro | 15 | -0.0525 | +0.0051 | 0.1039 |

Bellek aşımıyla biten TabPFN koşuları (4 GB) kayıtlı plana göre çoğunluk sınıfı skoruyla kalır.
Bu analiz sonuçlar görüldükten sonra eklenmiştir; ön kayıtlı karar değişmez, duyarlılık analizi olarak raporlanır.
