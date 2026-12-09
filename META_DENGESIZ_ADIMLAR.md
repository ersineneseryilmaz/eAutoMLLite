# Meta önerisinin büyük ve dengesiz veride sınanması: adım adım

Bu çalışma, TİK4 raporunun Bölüm 7'sindeki plan tablosunun üçüncü satırıdır. Amaç, veri profiline göre aday öneren meta-öğrenmenin, Bölüm 4.17'de sabit portföyün macro F1 kaybı verdiği büyük ve dengesiz klinik veride bu kaybı giderip gideremediğini yeni veri kümelerinde, önceden kilitlenen hipotezlerle sınamaktır.

## Dosyalar

| Dosya | Yeri | Görevi |
|---|---|---|
| `benchmark/meta_dengesiz.py` | `benchmark\` | Ön kayıt, hazırlık, sızıntı ve uygunluk denetimi, analiz, klinik ölçütler, Bölüm 4.17 keşifsel analizi |
| `hazirla_meta_dengesiz.py` | proje kök klasörü | Adayları indirir veya okur ve önceden yazılmış dönüşümleri uygular |
| `meta_dengesiz_secim_kaydi.md` | proje kök klasörü | Adaylar, dönüşümler, seçim kuralı ve tarihli ekler |

## Hipotezler

| | Tür | İfade (%25 alt örneklem) |
|---|---|---|
| H31 | birincil | Meta-B (OpenML + büyük klinik deneyim), macro F1'de tam taramadan δ = 0.01 sınırında aşağı kalmaz |
| H32 | birincil | Macro F1'de Meta-B, el ile portföyden yüksek skorlu model seçer |
| H33 | birincil | Meta-B'nin seçim CPU süresi tam taramadan en az 2 kat düşüktür |
| H34 | ikincil | Meta-A (yalnız OpenML) macro F1'de tam taramadan aşağı kalmaz |
| H35 | ikincil | Meta-B weighted F1'de tam taramadan aşağı kalmaz |

Meta-öğrenmenin sistemdeki katkısını en doğrudan H32 gösterir. H31 desteklenip H32 desteklenmezse meta önerisi kaybı gidermiş ama sabit portföyden daha iyi olmamış demektir.

## Ön koşullar

- Komutları büyük veri çalışmasını yürüttüğünüz proje klasöründe çalıştırın. Meta-B'nin deneyim tabanı orada `buyuk_results\raw_f1_weighted` altında, OpenML deneyim tabanı `openml_results\raw_f1_weighted` altında olmalı. Yollar farklıysa her komuta `--sources` ve `--big-sources` ile verin.
- Uygunluk denetimi önceki çalışmalarla örtüşmeyi `benchmark_data`, `benchmark_data_validation`, `benchmark_data_openml` ve `benchmark_data_buyuk` klasörlerinden denetler.
- `python -m pip install -U certifi openpyxl`
- Disk: ham dosyalar birlikte yaklaşık 2–3 GB (SPARCS ve SIVEP büyük).

## Adım 1. Ön kayıt (veriler indirilmeden önce)

```
python -m benchmark.meta_dengesiz lock
```

Ekranda iki deneyim tabanının dosya sayısını ve SHA-256 değerlerini görmelisiniz. "Deneyim tabanı bulunamadı" uyarısı çıkarsa yolları verip `--force` ile yeniden kilitleyin (henüz veri indirilmediği için bu bir sapma değildir).

`preregistration_meta_dengesiz\kilit.json`, `on_kayit.md` ve `meta_dengesiz_secim_kaydi.md` dosyalarını OSF'ye yükleyin.

## Adım 2. Elle indirilecek dosyalar

Dosyaları açıp incelemeden `meta_ham\` klasörüne koyun.

| Aday | Nereden | Dosya |
|---|---|---|
| cin_diyabet | datadryad.org, doi:10.5061/dryad.ft8750v | `RC Health Care Data-20180820.xlsx` |
| sparcs_ny | health.data.ny.gov, "Hospital Inpatient Discharges (SPARCS De-Identified): 2019", Export → CSV | `sparcs_2019.csv` olarak kaydedin |
| sivep_srag | opendatasus.saude.gov.br, "SRAG 2023 - Banco de Dados de Síndrome Respiratória Aguda Grave" | `INFLUD23-....csv` |

PhysioNet 2019, NHANES, HCPA ve Cerner betik tarafından otomatik indirilir. PhysioNet indirmesi başarısız olursa physionet.org/content/challenge-2019 sayfasından "Download the ZIP file" ile indirip `meta_ham\physionet2019.zip` olarak koyun. NHANES dosyalarından biri indirilemezse CDC sayfasından `.xpt` dosyasını `meta_ham\` içine koyun.

## Adım 3. Hazırlık

```
python hazirla_meta_dengesiz.py
python -m benchmark.meta_dengesiz intake
```

İlk komut ekrana yalnızca satır ve sütun sayılarını yazar. Bir aday için "Hedef sütunu belirsiz" hatası çıkarsa hedef adını yalnızca sütun adlarına ve veri kümesinin belgelerine bakarak seçin, `meta_dengesiz_spec.json` içinde o adayı elle ekleyin ve kararı seçim kaydına tarihiyle yazın.

## Adım 4. Sızıntı denetimi

```
python -m benchmark.meta_dengesiz audit
```

"İNCELE" yazan sütunlarda yalnızca anlama bakarak karar verin, çıkarılacak sütunu `meta_dengesiz_spec.json` içindeki `drop_columns` listesine ekleyin, kararı seçim kaydına yazın ve `intake` ile `audit` adımlarını yeniden çalıştırın.

## Adım 5. Uygunluk denetimi

```
python -m benchmark.meta_dengesiz check
```

Ekrana koşu komutunu yazar.

## Adım 6. Koşu

`check` adımının yazdığı komutu çalıştırın:

```
python -m benchmark.run --data-dir benchmark_data_meta --out-dir meta_dengesiz_results --seeds 0 1 2 --cv-repeats 1 --datasets ...
```

**Süre:** Bölüm 4.17 ile aynı ölçekte, veri kümesi ve tohum başına 20–40 dakika. 7 veri kümesi × 3 tohum için 10–15 saat. Yarıda kalırsa aynı komut kaldığı yerden devam eder.

## Adım 7. Analiz

```
python -m benchmark.meta_dengesiz analyze
python -m benchmark.meta_dengesiz klinik
python -m benchmark.meta_dengesiz kesif417 --out-dir meta_kesif_417
```

- `analyze`: H31–H35, betimsel özet (`meta_dengesiz_analysis\meta_rapor.md`, `hipotezler.csv`, `meta_veri_kumesi.csv`, `meta_kosu.csv`)
- `klinik`: her koşulun seçtiği modeli dış bölmede yeniden eğitip azınlık sınıfı duyarlılığı, özgüllük, PR-AUC, Brier skoru ve kalibrasyonu hesaplar (`klinik_ozet.csv`). Betimseldir. SVM seçilen büyük veri kümelerinde birkaç dakika sürebilir.
- `kesif417`: Bölüm 4.17'nin koşularında aynı koşulları keşifsel olarak hesaplar (Meta-B'de hedef veri kümesi deneyimden çıkarılır). Ön kayıttan bağımsız çalıştırılabilir ve sonuçlar önceden görüldüğü için doğrulayıcı değildir.

Bu klasörlerdeki dosyalarla birlikte `benchmark_data_meta\hazirlik_raporu.csv`, `sizinti_denetimi.csv` ve `uygunluk_denetimi.csv` dosyalarını gönderin.

## Bilinen sınırlılıklar

- 6–7 veri kümesiyle Wilcoxon testinin gücü sınırlıdır. Birincil hipotezlerin desteklenmesi için veri kümelerinin hemen hepsinde aynı yönde sonuç gerekir.
- sepsis_a ve sepsis_b aynı yarışmadan, farklı hastane sistemlerinden gelir.
- SPARCS ve SIVEP'te tanı kodları ve başvuru bilgileri taburculuk kaydından gelir. Sızıntı denetimi bu riski azaltır, ancak tamamen ortadan kaldırmaz.
- Meta-B'nin klinik deneyimi 6 veri kümesiyle sınırlıdır.
