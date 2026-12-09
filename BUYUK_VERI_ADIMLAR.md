# Büyük ölçekli ön kayıtlı doğrulama: adım adım

Bu çalışma TİK4 raporunun 7. bölümündeki plan tablosunun ilk satırıdır. Amaç, alt örneklemli taramanın (Scout) ve dört adaylı dar portföyün 5.000 satırın üzerindeki gerçek klinik kayıtlarda tam taramaya eşdeğer doğruluğu daha düşük maliyetle sağlayıp sağlamadığını, hipotezleri önceden kilitleyerek sınamaktır.

## Dosyalar

| Dosya | Yeri | Görevi |
|---|---|---|
| `benchmark/buyuk_veri.py` | `benchmark\` | Ön kayıt (lock), hazırlık (intake), sızıntı denetimi (audit), uygunluk (check), analiz (analyze) |
| `hazirla_buyuk_veri.py` | proje kök klasörü | Aday veri kümelerini indirir veya okur ve önceden yazılmış dönüşümleri uygular |
| `buyuk_veri_secim_kaydi.md` | proje kök klasörü | Aday listesi, seçim kuralı ve sonradan verilen kararların tarihli ekleri |

Hipotezler (H19–H23), analiz planı ve aday listesi `benchmark/buyuk_veri.py` içinde yazılıdır ve `lock` adımında dondurulur.

## Hipotezler

| | Tür | İfade |
|---|---|---|
| H19 | birincil | %25 Scout (12 model) tam taramaya weighted F1'de δ = 0.01 sınırında eşdeğerdir. |
| H20 | birincil | %25 Scout'un seçim aşaması CPU süresi tam taramadan en az 2 kat düşüktür. |
| H21 | birincil | Dört adaylı el ile portföy %25 alt örneklemde tam taramaya weighted F1'de eşdeğerdir. |
| H22 | ikincil | Seçim ve değerlendirme macro F1 ile yapıldığında %25 Scout eşdeğerdir. |
| H23 | ikincil | Seçim ve değerlendirme macro F1 ile yapıldığında el ile portföy %25 eşdeğerdir. |

Birincil (H19–H21) ve ikincil (H22–H23) aileler ayrı ayrı Holm ile düzeltilir. Birim veri kümesidir.

## Ön koşullar

- Komutlar bağımsız doğrulamayı yaptığınız proje klasöründe çalıştırılır. Uygunluk denetimi önceki çalışmalarla örtüşmeyi şu klasörlerden denetler: `benchmark_data` (ana 19), `benchmark_data_validation` (bağımsız 15), `benchmark_data_openml` (OpenML kaynakları). Bu klasörler orada değilse denetim uyarı verir ve o kaynakla örtüşmeyi atlar.
- `python -m pip install -U certifi openpyxl`
- Yeterli disk alanı: ham dosyalar birlikte yaklaşık 1 GB.

## Adım 1. Ön kayıt (veriler indirilmeden önce)

```
python -m benchmark.buyuk_veri lock
```

`preregistration_buyuk\kilit.json` ve `preregistration_buyuk\on_kayit.md` oluşur. Ekranda kilit dosyasının SHA-256 değeri yazar.

Bu iki dosyayı ve `buyuk_veri_secim_kaydi.md` dosyasını OSF'ye yükleyin. Bağımsız doğrulamadaki gibi s4wkn projesine yeni bir bileşen (component) ekleyip orada zaman damgalı bir kayıt (registration) oluşturabilirsiniz. Ardından `buyuk_veri_secim_kaydi.md` dosyasının başındaki ön kayıt satırına tarihi ve SHA-256 değerini yazın.

**Bu adımdan önce hiçbir aday veri kümesini indirmeyin, açmayın.**

## Adım 2. Elle indirilecek dosyalar

Kilitledikten sonra şu dosyaları indirip proje klasöründe `buyuk_ham\` alt klasörüne koyun. Dosyaları açıp incelemeyin, yalnızca klasöre koyun.

| Aday | Nereden | Dosya |
|---|---|---|
| covid_mexico | kaggle.com/datasets/meirnizri/covid19-dataset | `Covid Data.csv` |
| einstein_covid | kaggle.com/datasets/einsteindata4u/covid19 | `dataset.xlsx` |
| wids2020 | physionet.org/content/widsdatathon2020 (PhysioNet hesabı ve veri kullanım sözleşmesi gerekir) | `training_v2.csv` |

WiDS 2020 için sözleşmeyi imzalamazsanız bu aday "indirilemedi" olarak raporlanır. Diğer altı birincil aday yeterlidir.

UCI adayları (diabetes130, cdc_diabetes, support2, thyroid_ann, sepsis_survival) ve PhysioNet 2012 betik tarafından otomatik indirilir.

## Adım 3. Hazırlık

```
python hazirla_buyuk_veri.py
python -m benchmark.buyuk_veri intake
```

İlk komut adayları indirir ve dönüştürür. Ekrana her aday için satır, sütun ve sınıf bilgisi yazar, `buyuk_veri_spec.json` dosyasını oluşturur. PhysioNet 2012'nin indirilmesi ve özetlenmesi birkaç dakika sürebilir.

`intake` kimlik ve sızıntı sütunlarını çıkarır, kopya satırları siler ve 30.000 satırdan büyük veri kümelerinden sabit bir örneklem alır. Sonuç `benchmark_data_buyuk\` klasörüne ve `hazirlik_raporu.csv` dosyasına yazılır.

## Adım 4. Sızıntı denetimi

```
python -m benchmark.buyuk_veri audit
```

Her sütunun hedefi tek başına ne kadar ayırdığını ölçer. Bir model seçimi değildir. "İNCELE" yazan bir sütun varsa yalnızca anlamına bakarak karar verin: tanı testi sonucu, tedavi sonrası ölçüm ya da sonuçla eş zamanlı bilgi taşıyorsa çıkarılır. Karar verilirken model sonuçlarına bakılmaz.

Çıkarmaya karar verdiğiniz sütunu `buyuk_veri_spec.json` içinde ilgili adayın `drop_columns` listesine ekleyin. Kod dosyalarını değiştirmeyin, değiştirirseniz kilit bozulur. Kararı `buyuk_veri_secim_kaydi.md` dosyasının sonundaki "Ekler" bölümüne tarihiyle yazın. Ardından `intake` ve `audit` komutlarını yeniden çalıştırın.

## Adım 5. Uygunluk denetimi

```
python -m benchmark.buyuk_veri check
```

Şunları denetler: en az 5.000 tekil satır, en küçük sınıfta en az 50 kayıt ve önceki çalışmalarla aile ya da satır örtüşmesi olmaması. Hangi veri kümelerinin analize gireceğini belirler. Uygun birincil aday 6'dan azsa yedekleri sırayla ekler. Sonunda koşu komutunu ekrana yazar.

## Adım 6. Koşu

`check` adımının ekrana yazdığı komutu çalıştırın. Komut şu biçimdedir:

```
python -m benchmark.run --data-dir benchmark_data_buyuk --out-dir buyuk_results --seeds 0 1 2 --cv-repeats 1 --datasets diabetes130 cdc_diabetes ...
```

**Süre:** Veri kümesi ve tohum başına yaklaşık 20–40 dakika sürer. 7 veri kümesi × 3 tohum için toplam 10–15 saat bekleyin. Koşu yarıda kalırsa aynı komut kaldığı yerden devam eder. Bilgisayarın uyku moduna geçmesini kapatın.

## Adım 7. Analiz

```
python -m benchmark.buyuk_veri analyze
```

Kilidi doğrular, yalnızca kayıtlı testleri hesaplar ve sapmaları listeler. Çıktılar `buyuk_analysis\` klasörüne yazılır:

- `buyuk_rapor.md`: hipotez sonuçları, betimsel özet, sapmalar
- `buyuk_kosu.csv`: koşu × metrik × koşul düzeyinde skor, CPU, duvar süresi, bellek, Hit@2
- `buyuk_veri_kumesi.csv`: veri kümesi bazında ortalamalar

Bu üç dosya ile `benchmark_data_buyuk\hazirlik_raporu.csv`, `sizinti_denetimi.csv` ve `uygunluk_denetimi.csv` dosyalarını gönderin. Sonuçları rapora (tez ya da TİK5) ve ek tablolara aktaralım.

## Bilinen sınırlılıklar

- 30.000 satır sınırı nedeniyle en büyük veri kümelerinin tamamı kullanılmaz. Bu sınır ön kayıtta gerekçesiyle yazılıdır.
- CV 5 × 1'dir (ana deneyde 5 × 5). Bu, ölçek deneyindeki ayarla aynıdır ve süre gereği seçilmiştir.
- 6–7 veri kümesiyle Wilcoxon testinin gücü sınırlıdır. Tek yönlü testte ulaşılabilecek en küçük p değeri 7 veri kümesiyle 0.0078, 6 veri kümesiyle 0.0156'dır. Bu nedenle birincil hipotezlerin Holm sonrası anlamlı çıkması için veri kümelerinin hemen hepsinde aynı yönde sonuç gerekir.
