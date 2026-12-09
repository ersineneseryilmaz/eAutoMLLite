# Sınıf dengesizliğine duyarlı model seçimi: keşifsel çalışma, adım adım

Bu çalışma, TİK4 raporunun Bölüm 7'sindeki plan tablosunun "Sınıf dengesizliğine duyarlı model seçimi" satırının ilk
(keşifsel) aşamasıdır. Bulgular, yeni verilerle yapılacak ön kayıtlı sınamanın hipotezlerini belirler.

## Neden

Bölüm 4.20'de meta önerisi büyük ve dengesiz veride macro F1'de kayıp verdi. Kaybın nedeni modellerin bir kısmının
azınlık sınıfı (çoğunlukla ölüm ya da hastalık) az tahmin etmesiydi:

- LR, SVM, karar ağacı, RF ve ET sınıf ağırlıklı eğitiliyor; XGBoost, LightGBM, gradyan artırma, AdaBoost, MLP, KNN ve
  Naive Bayes eğitilmiyor.
- İkili sınıfta karar 0.5 eşiğinde veriliyor. Azınlık sınıfı %2–%10 olan veride bu eşik çok yüksek kalıyor. Örneğin
  New York verisinde seçilen XGBoost ölümlerin yalnızca %2–4'ünü yakaladı.

## Ne sınanıyor

Dört dengeleme biçimi karşılaştırılır:

| Biçim | Sınıf ağırlığı | Karar eşiği |
|---|---|---|
| Mevcut | Bugünkü sistem: yalnız LR, SVM, DT, RF, ET | 0.5 |
| Ağırlık | Tüm modeller | 0.5 |
| Eşik | Bugünkü sistem | İç doğrulamada macro F1'e göre seçilir |
| Ağırlık + eşik | Tüm modeller | İç doğrulamada macro F1'e göre seçilir |

- **Sınıf ağırlığı:** Örnek ağırlığı kabul eden modellere (XGBoost, LightGBM, gradyan artırma, AdaBoost, Naive Bayes)
  dengeli ağırlık verilir. KNN ve MLP'de eğitim katında azınlık sınıfı rastgele çoğaltılır (aşırı örnekleme).
- **Eşik seçimi:** Her model için 0.01–0.99 arasındaki eşiklerden kat dışı tahminlerde macro F1'i en yüksek yapan
  seçilir. İç doğrulama skoru dürüst kalsın diye her katın eşiği yalnızca diğer katların tahminlerinden seçilir. Final
  modelin eşiği tüm kat dışı tahminlerden seçilir. Scout %25'te eşik %25 alt örneklemden gelir.

Her biçimde aynı koşullar kurulur: tam tarama (12 model), Scout %25 (12), el ile portföy %25 ve %100 (LR, RF, ET, GB) ve
Meta-B %25. Seçim macro F1 ile yapılır. Ana kural aynıdır: en iyiye 0.005 yakın adaylardan en hızlısı seçilir.

Bölmeler `benchmark.run` ile birebir aynıdır. Bu yüzden "Mevcut" biçimi Bölüm 4.17 ve 4.20 sonuçlarını yeniden üretir.
`analyze` adımı bunu ayrıca denetler.

## Neye bakacağız

1. **Kayıp kapanıyor mu?** Ağırlık ve eşikle el ile portföy ve Meta-B, aynı biçimin tam taramasına yaklaşıyor mu?
2. **Bugünkü sistemden iyi mi?** Yeni biçimlerin seçtiği modelin macro F1'i, bugünkü tam taramanınkinden yüksek mi?
3. **Bedeli ne?** Weighted F1 ne kadar düşüyor? Duyarlılık artarken özgüllük ve PPV ne kadar azalıyor? Sınıf ağırlığı
   olasılıkları şişirdiği için kalibrasyon ne kadar bozuluyor?

## Ön koşullar

Komutları Bölüm 4.17 ve 4.20 koşularını yaptığınız proje klasöründe çalıştırın. Şu klasörler orada olmalı:

- `benchmark_data_buyuk` ve `benchmark_data_meta`: veri kümeleri ve `registry.json`
- `openml_results\raw_f1_weighted` ve `buyuk_results\raw_f1_weighted`: Meta-B'nin deneyim tabanı
- `meta_dengesiz_results\raw_f1_weighted`: yeniden üretim denetimi için (yoksa denetim atlanır)

Yeni dosyalar:

| Dosya | Yeri |
|---|---|
| `imbalance.py` | `eautomllite\` |
| `dengesizlik.py` | `benchmark\` |
| `test_imbalance.py` | `tests\` |
| `DENGESIZLIK_ADIMLAR.md` | proje kök klasörü |

Ön kayıtlarda kilitlenen dosyalara dokunulmadı.

## Adım 1. Testler

```
python -m pytest -q tests
```

33 test geçmeli.

## Adım 2. Deneme (2–5 dakika)

```
python -m benchmark.dengesizlik smoke
```

İlk veri kümesinden 1.500 satırlık örneklemle tek tohum koşar ve bir deneme raporu yazar. Hata çıkarsa ekran çıktısını
gönderin. Sonra `dengesizlik_smoke` ve `dengesizlik_smoke_analiz` klasörlerini silebilirsiniz.

## Adım 3. Koşu

Önerilen sıra: önce tüm veri kümelerinde tohum 0 (ilk tablo bir gecede çıkar), sonra tohum 1 ve 2.

```
python -m benchmark.dengesizlik run --seeds 0
python -m benchmark.dengesizlik run --seeds 1 2
```

Varsayılan veri kümeleri iki klasörün `analysis_set` listeleridir: Bölüm 4.20'nin 6 ve Bölüm 4.17'nin 6 veri kümesi.
Yalnızca bazılarını koşmak için `--datasets sepsis_a sparcs_ny` gibi adlarını verin.

**Süre:** Veri kümesi ve tohum başına yaklaşık 30–60 dakika. 12 veri kümesi × 1 tohum yaklaşık bir gece sürer.
Yarıda kalırsa aynı komut kaldığı yerden devam eder. Koşu sırasında bilgisayarda başka ağır iş çalıştırmayın; CPU
süresi ölçülüyor.

## Adım 4. Analiz

```
python -m benchmark.dengesizlik analyze
```

Analiz eldeki koşularla çalışır; tohum 0 bittikten sonra da çalıştırabilirsiniz. Çıktılar `dengesizlik_analysis\`
klasörüne yazılır:

- `dengesizlik_rapor.md`: ana tablo, klinik ölçütler, veri kümesi bazında sonuçlar, seçilen modeller ve yeniden üretim
  denetimi
- `ozet.csv`, `klinik_ozet.csv`, `veri_kumesi.csv`, `kosu.csv`, `secilen_modeller.csv`, `yeniden_uretim.csv`

Bu klasörü zip'leyip gönderin.

## Sınırlılıklar

- Veriler daha önce görüldü. Sonuçlar keşifseldir ve p değerleri düzeltilmemiştir. Doğrulayıcı sınama yeni verilerle,
  ön kayıtla yapılacak.
- Eşik seçimi yalnız ikili sınıfta tanımlıdır. Bu çalışmadaki tüm veri kümeleri ikilidir.
- Pozitif sınıf azınlık sınıfıdır (Bölüm 4.20 klinik adımıyla aynı).
