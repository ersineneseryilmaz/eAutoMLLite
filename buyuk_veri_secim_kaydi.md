# Veri kümesi seçim kaydı: eAutoMLLite büyük ölçekli doğrulama çalışması

Ön kayıt: `preregistration_buyuk/kilit.json` (tarih ve SHA-256 kilitleme sonrasında buraya yazılacak).
Bu kayıt, aday veri kümeleri indirilmeden ve hiçbir model çalıştırılmadan önce yazılmıştır.

## Neden bu çalışma

TİK4 komitesi iki noktaya dikkat çekti. Ana deneydeki veri kümelerinin medyan boyutu 383 satırdır ve alt örneklemli taramanın asıl motivasyonu olan hız kazancı bu boyutta 1.3–1.4 katla sınırlı kalmıştır. Büyük veri bulgusu ise tek bir veri kümesine (Cardiovascular Disease) dayanmaktadır. Komite, sentetik olmayan, gerçek klinik kayıtlardan oluşan ve tercihen 5.000 satırın üzerindeki veri kümeleriyle yeni bir doğrulama önermiştir. 15 veri kümeli bağımsız doğrulamada (Eryılmaz, 2026a) %25 alt örneklemle yapılan seçimin küçük veride eşdeğerliği gösterilememişti. Bu çalışma aynı soruyu büyük veride sınar.

## Seçim kuralı

1. Aday listesi aşağıda sabittir. Listeye sonradan ekleme veya çıkarma yapılmaz.
2. Adaylar yalnızca yayın sayfalarındaki bilgilere göre belirlenmiştir: gerçek hasta veya katılımcı kayıtları (sentetik değil), açık ya da kayıtla erişilebilir lisans, en az 5.000 kayıt, ikili ya da az sınıflı klinik hedef ve önceki çalışmalarla (ana 19 veri kümesi, bağımsız 15 veri kümesi, 52 OpenML kaynağı, ölçek deneyindeki Cardiovascular Disease) aynı kaynaktan gelmeme.
3. Her aday `hazirla_buyuk_veri.py` içindeki önceden yazılmış dönüşümle hazırlanır. Hedef dışındaki sonuç, izlem, tedavi sonrası ve hazır tahmin sütunları ile kimlik sütunları çıkarılır.
4. `benchmark.buyuk_veri check` denetiminden geçen birincil adayların tamamı analize alınır. Sonuçlara bakılarak seçim yapılmaz.
5. Uygun birincil aday sayısı 6'nın altında kalırsa yedekler sırasıyla eklenir. Yine de 6'ya ulaşılamazsa çalışma sapma olarak raporlanır.
6. Sızıntı denetiminde (`audit`) işaretlenen sütunlar yalnızca anlamlarına göre değerlendirilir. Çıkarılan her sütun bu kayda tarihli bir ek olarak yazılır ve bu karar model sonuçları görülmeden verilir.

## Adaylar

| Ad | Rol | Kaynak | Hedef | Çıkarılan sütunlar (kimlikler dahil) | Not |
|---|---|---|---|---|---|
| diabetes130 | birincil | UCI 296 (Clore vd., 2014) | 30 gün içinde yeniden yatış (`readmitted == "<30"`) | readmitted, encounter_id, patient_nbr | Hastanın ilk yatışı tutulur. Ölüm ve hospis taburculukları (kod 11, 13, 14, 19, 20, 21) çıkarılır. |
| cdc_diabetes | birincil | UCI 891 (BRFSS 2014) | Diabetes_binary | kimlik varsa | Anket verisidir. Kopyalar çıkarılır. |
| support2 | birincil | UCI 880 (Harrell, 1995) | hospdead | death, d.time, slos, sfdm2, charges, totcst, totmcst, surv2m, surv6m, prg2m, prg6m, dnr, dnrday, id | Model ve hekim sağkalım tahminleri ile izlem/sonuç sütunları çıkarılır. |
| physionet2012 | birincil | PhysioNet challenge-2012 (Silva vd., 2012) | In-hospital_death | RecordID, SAPS-I, SOFA, Length_of_stay, Survival | İlk 48 saatin zaman serilerinden değişken başına ilk, son, en küçük, en büyük, ortalama ve ölçüm sayısı. Erişilebilen set-a/b/c kullanılır. |
| covid_mexico | birincil | Kaggle meirnizri/covid19-dataset (Meksika Sağlık Bakanlığı açık verisi) | Ölüm (DATE_DIED ≠ 9999-99-99) | DATE_DIED, INTUBED, ICU | Yatış sırasında oluşan entübasyon ve yoğun bakım bilgisi çıkarılır. 97/98/99 eksik değerdir. |
| einstein_covid | birincil | Kaggle einsteindata4u/covid19 (Hospital Israelita Albert Einstein) | SARS-CoV-2 test sonucu | Patient ID, servis/yarı yoğun/yoğun bakım yatış sütunları | Test sonrası yatış bilgisi çıkarılır. |
| wids2020 | birincil | PhysioNet widsdatathon2020 (Lee vd., 2020) | hospital_death | encounter_id, patient_id, hospital_id, icu_id, apache_4a_hospital_death_prob, apache_4a_icu_death_prob | Erişim için PhysioNet kaydı ve veri kullanım sözleşmesi gerekir. Erişilemezse "indirilemedi" olarak raporlanır. |
| thyroid_ann | yedek-1 | UCI 102 (Quinlan, 1986) | Class | | OpenML "sick" ile aynı kaynaktan olabilir. Satır örtüşmesi denetimi karar verir. |
| sepsis_survival | yedek-2 | UCI 827 (Chicco & Jurman, 2020) | hospital_outcome_1alive_0dead | | Yalnızca 3 öznitelik vardır. Kopya çıkarma kuralı tek tip uygulanır. |

## Değerlendirilip alınmayanlar

| Veri kümesi | Neden alınmadı |
|---|---|
| Cardiovascular Disease (Ulianova, 70.000) | Ölçek deneyinde kullanıldı. |
| Heart Disease Health Indicators (BRFSS 2015) | cdc_diabetes ile aynı anket ailesi. |
| Stroke Prediction (Kaggle) | Kaynağı ve gerçek kayıt olup olmadığı doğrulanamadı. |
| Diabetes Prediction (Kaggle, 100.000) | Kaynağı doğrulanamadı, sentetik olabilir. |
| Estimation of Obesity Levels (UCI 544) | Kayıtların %77'si sentetik. |
| Epileptic Seizure Recognition (UCI 388) | Aynı kayıtların parçalara bölünmesiyle üretilmiş, bağımsız gözlem değil. |
| MIMIC-IV, eICU | Kimlik doğrulamalı erişim ve eğitim şartı. Bu dönemde uygulanabilir değil. |

## Sabitler

- Satır sınırı: 30.000. Daha büyük veri kümelerinden hedefe göre tabakalı sabit bir örneklem alınır (tohum 2026). Gerekçe: 12 modelli tam taramanın (SVM dahil) 70.000 satırda yaklaşık 56 dakika CPU gerektirmesi ve çalışmanın tek bir dizüstü bilgisayarda tamamlanabilmesi.
- Uygunluk: kopyalar çıkarıldıktan sonra en az 5.000 tekil satır, en küçük sınıf en az 50, önceki çalışmalarla satır örtüşmesi %20'nin altında.
- Protokol: 3 tohum, %80/%20 dış bölme, 5 × 1 tabakalı CV (ölçek deneyiyle aynı), 12 model, Scout %15–%30.

## Ekler

(İndirme, hazırlama ve sızıntı denetimi sırasında verilen kararlar buraya tarihleriyle yazılacaktır.)
