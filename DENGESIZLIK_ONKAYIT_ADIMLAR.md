# Sınıf dengesizliğine duyarlı seçimin ön kayıtlı sınanması: adım adım

Bu çalışma keşifsel dengesizlik çalışmasının (`DENGESIZLIK_ADIMLAR.md`) doğrulayıcı aşamasıdır. Hipotezler, analiz
planı, aday listesi ve kod parmak izleri veri indirilmeden önce kilitlenir.

## Dosyalar

| Dosya | Yeri | Görevi |
|---|---|---|
| `benchmark/dengesizlik_onkayit.py` | `benchmark\` | Ön kayıt, hazırlık, sızıntı ve uygunluk denetimi, analiz |
| `hazirla_dengesizlik.py` | proje kök klasörü | Adayları indirir veya okur ve önceden yazılmış dönüşümleri uygular |
| `dengesizlik_secim_kaydi.md` | proje kök klasörü | Adaylar, dönüşümler, seçim kuralı ve tarihli ekler |

## Hipotezler

| | Tür | İfade |
|---|---|---|
| H43 | birincil | Eşikli tam tarama, bugünkü tam taramadan yüksek macro F1 verir |
| H44 | birincil | Eşikli el ile portföy %25, bugünkü tam taramadan yüksek macro F1 verir |
| H45 | birincil | Eşik seçimi weighted F1'i 0.01'den fazla düşürmez |
| H46 | ikincil | Eşikli el ile %25, eşikli tam taramadan macro F1'de 0.01 sınırında aşağı kalmaz |
| H47 | ikincil | Eşikli el ile %100, eşikli tam taramadan macro F1'de 0.01 sınırında aşağı kalmaz |
| H48 | ikincil | Eşik seçimi, seçilen modelin Brier skorunu 0.01'den fazla kötüleştirmez |

H44 sistemin pratik iddiasıdır: verinin dörtte biri ve dört adayla, bugünkü en pahalı seçimden daha iyi model.

Altı veri kümesiyle tek yönlü Wilcoxon testinin ulaşabileceği en küçük p değeri 0.0156'dır; Holm düzeltmesinden sonra
birincil hipotezlerin desteklenmesi için altı veri kümesinin hepsinde aynı yön gerekir. Yedi veri kümesi bu sınırı
gevşetir; bu yüzden MIMIC-IV-ED yedek olarak listelendi.

## Ön koşullar

- Komutları önceki çalışmaları yürüttüğünüz proje klasöründe çalıştırın. Meta-B (bilgi amaçlı) için
  `openml_results\raw_f1_weighted` ve `buyuk_results\raw_f1_weighted` orada olmalı.
- Uygunluk denetimi önceki çalışmalarla örtüşmeyi `benchmark_data`, `benchmark_data_validation`,
  `benchmark_data_openml`, `benchmark_data_buyuk` ve `benchmark_data_meta` klasörlerinden denetler.
- `python -m pip install -U certifi`
- Disk: ham dosyalar birlikte yaklaşık 1 GB (doğum kayıtları zip'i yaklaşık 250 MB, açılınca 5 GB'a yakın; betik zip'i
  açmadan okur).
- MIMIC-IV-ED yedeği için PhysioNet'te credentialed erişim gerekir (CITI "Data or Specimens Only Research" eğitimi ve
  kimlik doğrulama, onay birkaç gün ile iki hafta sürebilir). Yedek ancak birincillerden biri elenirse kullanılır;
  erişim istemek isterseniz şimdi başlatın.

## Adım 1. Ön kayıt (veriler indirilmeden önce)

```
python -m benchmark.dengesizlik_onkayit lock
```

`preregistration_dengesizlik\kilit.json`, `on_kayit.md` ve `dengesizlik_secim_kaydi.md` dosyalarını OSF'ye yükleyin
(s4wkn projesinde yeni bir kayıt). Kilit tarihini ve SHA-256 değerini seçim kaydının başına yazın.

## Adım 2. Hazırlık

```
python hazirla_dengesizlik.py
python -m benchmark.dengesizlik_onkayit intake
```

Betik dosyaları kendisi indirmeyi dener. İndirme başarısız olursa dosyayı açıp incelemeden `dengesizlik_ham\` klasörüne
koyun ve betiği yeniden çalıştırın:

| Aday | Nereden | Dosya |
|---|---|---|
| nhamcs_acil | ftp.cdc.gov → NCHS → Dataset_Documentation → NHAMCS → stata | `ed2022-stata.zip` |
| dogum_erken | ftp.cdc.gov → NCHS → Datasets → DVS → natality | `Nat2023us.zip`. Zip Deflate64 ile sıkıştırıldığı için Python açamaz: Windows Gezgini'nde "Tümünü ayıkla" ya da 7-Zip ile açıp içindeki `Nat2023PublicUS...txt` dosyasını koyun (yaklaşık 5 GB) |
| nhis_kah | ftp.cdc.gov → NCHS → Datasets → NHIS → 2023 | `adult23csv.zip` |
| nsduh_depresyon | samhsa.gov → NSDUH 2023 Public-use Data → Delimited (TSV). Site betikle indirmeye izin vermiyor (HTTP 403); tarayıcıyla indirin | `nsduh-2023-ds0001-bndl-data-tsv_v2.zip` (adını değiştirmeyin) |
| meps_yatis | meps.ahrq.gov → HC-243 (2022 Full Year Consolidated) → Stata | `h243dta.zip` |
| vitaldb_yb | api.vitaldb.net/cases (otomatik) | `vitaldb_cases.csv.gz` |
| mimic_acil | physionet.org (credentialed) → MIMIC-IV-ED ve MIMIC-IV | `dengesizlik_ham\mimic\` altına edstays, triage, patients, admissions |

Betik ekrana her aday için satır ve sütun sayısını ve dosyada bulunmayan öznitelik adlarını yazar. "Hedef sütunu yok"
hatası çıkarsa hedef adını yalnızca kod kitabına bakarak düzeltin ve kararı seçim kaydına tarihiyle yazın. Doğum
kayıtlarında "konum denetimi başarısız" hatası alırsanız ekran çıktısını gönderin.

## Adım 3. Sızıntı denetimi

```
python -m benchmark.dengesizlik_onkayit audit
```

"İNCELE" yazan sütunlarda yalnızca anlama bakarak karar verin, çıkarılacak sütunu `dengesizlik_spec.json` içindeki
`drop_columns` listesine ekleyin, kararı seçim kaydına yazın ve `intake` ile `audit` adımlarını yeniden çalıştırın.

## Adım 4. Uygunluk denetimi

```
python -m benchmark.dengesizlik_onkayit check
```

Ekrana analize girecek veri kümelerini ve koşu komutunu yazar.

## Adım 5. Koşu

```
python -m benchmark.dengesizlik run --data-dirs benchmark_data_dengesizlik --out-dir dengesizlik_onkayit_results --seeds 0 1 2
```

**Süre:** Keşifsel çalışmayla aynı ölçekte; veri kümesi ve tohum başına 30–60 dakika, 6 veri kümesi × 3 tohum için
yaklaşık 10–18 saat. Yarıda kalırsa aynı komut kaldığı yerden devam eder.

## Adım 6. Analiz

```
python -m benchmark.dengesizlik_onkayit analyze
```

`dengesizlik_onkayit_analysis\` klasörünü ve `benchmark_data_dengesizlik\hazirlik_raporu.csv`,
`sizinti_denetimi.csv` ve `uygunluk_denetimi.csv` dosyalarını gönderin.

## Bilinen sınırlılıklar

- Adayların üçü anket verisidir (NHIS, NSDUH, MEPS). Hedefler bu anketlerde tanı ya da kullanım bildirimine dayanır.
- Anket verilerinde öznitelikler ve hedef aynı dönemde ölçülür; tahmin, önceden kestirmeden çok sınıflandırmadır.
- VitalDB'de yoğun bakım kararı kısmen ameliyattan önce planlanır; ameliyat türü güçlü bir öznitelik olabilir.
- Anket ağırlıkları kullanılmaz; sonuçlar örnekleme aittir, nüfusa genellenmez.
