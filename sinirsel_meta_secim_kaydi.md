# Veri seçim kaydı: sinirsel meta-öğrenmenin çok merkezli tekrarı

Ön kayıt: `preregistration_sinirsel/kilit.json` (tarih ve SHA-256 kilitleme sonrasında buraya yazılacak).
Bu kayıt, hazırlık betiği çalıştırılmadan ve hiçbir model eğitilmeden önce yazılmıştır.

## Neden bu çalışma

TİK4 raporunun Bölüm 4.16'sında UCI Heart Disease koleksiyonunun dört merkeziyle yapılan vaka çalışmasında, yeni bir merkez sınıf başına yalnızca 5 etiketli hastayla sisteme katıldığında FOMAML ve MAML başlangıçları en yüksek macro F1 değerini vermiştir (0.792 ve 0.793). Bu değer yalnızca hedef merkezin verisiyle eğitilen lojistik regresyondan 0.050, havuzlanmış ön eğitimden 0.036 yüksektir. Avantaj sınıf başına 10 hastada kaybolmuş, 20 hastada tersine dönmüştür. Çalışma ön kayıtlı değildi, üç hedef merkeze dayanıyordu ve tekrarlar aynı merkezin farklı bölmeleriydi. Komite ve tez planı, meta-öğrenmenin sistemdeki etkisini gösterecek çalışmalara odaklanmayı önermektedir. Bu çalışma bulguyu yeni merkezlerde, aynı hiperparametrelerle ve önceden kilitlenen hipotezlerle sınar.

## Seçim kuralı

1. Aday listesi aşağıda sabittir. Listeye sonradan ekleme veya çıkarma yapılmaz.
2. Adaylar yalnızca yayın sayfalarındaki bilgilere göre belirlenmiştir: gerçek hasta kayıtları, açık ya da kayıtla erişilebilir lisans, ikili klinik hedef ve UCI'ın dört merkeziyle ortak öznitelik şeması (tam ya da önceden tanımlı eşlemeyle kısmi).
3. Her aday `hazirla_sinirsel_meta.py` içindeki önceden yazılmış eşlemeyle ortak şemaya dönüştürülür. Eşleme hedef sütununa bakılarak değiştirilmez.
4. `benchmark.sinirsel_meta_onkayit check` denetiminden geçen adayların tamamı analize alınır.
5. Hiperparametreler Bölüm 4.16 ile aynıdır ve değiştirilmez. Tek tasarım eki, havuzlanmış ön eğitimde sınıf dengeli mini yığınların kullanılmasıdır (aşağıya bakınız). Bu ek veriler görülmeden yazılmıştır.

## Aileler ve adaylar

### A. Kalp hastalığı (ortak 11 öznitelik)

Öznitelikler: yaş, cinsiyet, göğüs ağrısı türü, istirahat kan basıncı, kolesterol, açlık kan şekeri (> 120 mg/dl), istirahat EKG'si, en yüksek kalp hızı, egzersizle anjina, oldpeak, ST eğimi. Kolesterol ve kan basıncında 0 eksik değerdir.

| Ad | Rol | Kaynak | Not |
|---|---|---|---|
| UCI dört merkez | Kaynak | UCI Heart Disease (Janosi vd., 1989): Cleveland 303, Macaristan 294, İsviçre 123, Long Beach VA 200 | Bölüm 4.16 ile aynı dosya ve bloklar. Statlog alınmaz. |
| hindistan | Hedef, birincil (H24, H27) | Mendeley Data, Doppala & Bhattacharyya (2021), doi:10.17632/dzz48mvjht.1, CC BY 4.0 | Hindistan'da çok uzmanlıklı bir hastane, 1.000 hasta. 11 öznitelik doğrudan eşlenir. Damar sayısı (noofmajorvessels) kaynaklarda olmadığı için kullanılmaz. |
| zalizadeh | Hedef, ikincil (H29) | UCI 412, Alizadehsani vd. (2013), doi:10.24432/C5Q31T, CC BY 4.0 | İran, 303 hasta, anjiyografiyle koroner arter hastalığı. Kısmi şema, aşağıdaki eşlemeyle 7 öznitelik. |

**Hindistan kohortunda kodlama.** Kategorik öznitelikler destek kümesiyle standartlaştırıldığı için sabit kod kaydırmaları (0–3 ve 1–4) sonucu değiştirmez. Önemli olan, kategorilerin anlamsal sırasının UCI ile aynı olmasıdır (göğüs ağrısı: tipik anjina, atipik anjina, anjina dışı ağrı, asemptomatik; EKG: normal, ST-T anormalliği, sol ventrikül hipertrofisi; ST eğimi: yukarı, düz, aşağı). Bu sıra veri kümesinin yayın açıklamasıyla doğrulanır ve kodlar değiştirilmeden kullanılır.

**İran kohortunda önceden yazılmış eşleme (kısmi şema).**

| Ortak öznitelik | Z-Alizadeh Sani sütunu | Kural |
|---|---|---|
| yaş | Age | Doğrudan |
| cinsiyet | Sex | Male = 1, diğer = 0 |
| göğüs ağrısı türü | Typical Chest Pain, Atypical, Nonanginal | Tipik = 1, atipik = 2, anjina dışı = 3, hiçbiri = 4 (asemptomatik) |
| istirahat kan basıncı | BP | Doğrudan |
| açlık kan şekeri | FBS | > 120 mg/dl ise 1 |
| istirahat EKG'si | LVH, St Elevation, St Depression, Tinversion | LVH = 2, ST yükselmesi, ST çökmesi veya T inversiyonu = 1, diğer = 0 |
| egzersizle anjina | Exertional CP | Y = 1 (yaklaşık eşleme: eforla gelen göğüs ağrısı) |
| hedef | Cath | Cad = 1, Normal = 0 |

Kolesterol (yalnızca LDL, HDL ve TG var), en yüksek kalp hızı, oldpeak ve ST eğimi bu veride yoktur. Kaynak merkezler de aynı 7 özniteliğe indirilir ve meta-eğitim bu alt şemayla yapılır. Eşlenemeyen bir öznitelik alt şemadan çıkarılır ve bu kayda tarihli ek olarak yazılır. 6'dan az öznitelik kalırsa aday uygun değildir.

### B. Yoğun bakım, hastane düzeyi (WiDS 2020 / GOSSIS)

| Ad | Rol | Kaynak | Not |
|---|---|---|---|
| wids2020 | Kaynak ve hedef (H25, H26, H28) | PhysioNet WiDS Datathon 2020 (Lee vd., 2020) | Her hastane bir merkezdir. Hedef: ≥ 300 kayıt ve ≥ 40 ölüm. Kaynak: hedef dışındaki ≥ 30 ölümlü hastaneler. |

Önceden sabitlenen 36 öznitelik: age, bmi, gender, elective_surgery, apache_post_operative, ventilated_apache, intubated_apache, arf_apache, gcs_eyes_apache, gcs_motor_apache, gcs_verbal_apache, heart_rate_apache, map_apache, resprate_apache, temp_apache, bun_apache, creatinine_apache, glucose_apache, sodium_apache, wbc_apache, hematocrit_apache, d1_spo2_min, d1_sysbp_min, d1_heartrate_max, d1_lactate_max, d1_platelets_min, d1_potassium_max, d1_hco3_min, aids, cirrhosis, diabetes_mellitus, hepatic_failure, immunosuppression, leukemia, lymphoma, solid_tumor_with_metastasis. Bunlar APACHE IV fizyoloji değişkenleri, ilk gün ölçümleri ve eşlik eden hastalıklardır. APACHE ölüm olasılıkları (hazır tahminler) ve kimlik sütunları kullanılmaz. Dosyada bulunmayan öznitelik çıkarılır ve hazırlık raporunda listelenir. Uygun hedef hastane sayısı 10'dan azsa H25, H26 ve H28 sınanamadı olarak raporlanır.

## Önceki kullanım (açıklama)

- UCI'ın dört merkezi Bölüm 4.16'da kullanılmıştır. Bu çalışmada yalnızca kaynaktır.
- Hindistan kohortu ana deneydeki 19 veri kümesinden biridir (model seçimi). Meta başlangıcın bu kohorttaki etkisi hiç sınanmamıştır.
- WiDS 2020, büyük ölçekli doğrulamada (Bölüm 4.17) hastaneler birleştirilerek model seçimi için kullanılmıştır. Hastane düzeyinde az etiketli uyarlama hiç sınanmamıştır.
- Z-Alizadeh Sani daha önce hiçbir çalışmada kullanılmamıştır.

## Havuzlanmış ön eğitim (tasarım eki)

Bölüm 4.16'da havuzlanmış ön eğitim, kaynakların sınıf oranıyla örneklenen mini yığınlar kullanıyordu. Kalp verisinde sınıflar dengeye yakın olduğu için bu fark önemsizdi. Yoğun bakım ölümünde olay oranı yaklaşık %9 olduğundan aynı yöntem çoğunluk sınıfına kayan bir başlangıç üretir ve meta-öğrenme karşılaştırmasını meta-öğrenme lehine çarpıtır. Meta epizotları sınıf dengeli olduğu için havuzlanmış ön eğitimde de sınıf dengeli mini yığınlar (her sınıftan batch/2 örnek, iadeli) kullanılır. Toplam gradyan adımı Bölüm 4.16 ile aynıdır.

## Değerlendirilip alınmayanlar

| Veri | Neden |
|---|---|
| Statlog Heart (UCI 145) | Cleveland kayıtlarının yeniden işlenmiş alt kümesi. |
| IEEE DataPort birleşik kalp veri kümesi (Siddhartha, 2020), Kaggle Heart Failure Prediction (918), Mendeley doi:10.17632/nt4y898vyh.1 (918 hasta) | Aynı beş UCI kaynağının birleştirilmiş kopyaları. |
| FLamby Fed-Heart-Disease | Aynı dört UCI merkezi. |
| Mendeley doi:10.17632/65gxgy2nmg.1 (Irak Kürdistanı, 1.319 hasta) | Farklı şema (troponin, CK-MB) ve farklı hedef (kalp krizi). |
| Mendeley doi:10.17632/xjhrfdzymx.3 (Özbekistan, 1.294 hasta) | 12 sınıflı tanı hedefi, ortak şema yok. |
| eICU-CRD Demo | Hastane başına kayıt sayısı hedef ölçütünü karşılamaz. |
| PhysioNet 2019 sepsis | Yalnızca iki açık hastane, hedef merkez sayısı yetersiz. |

## Sabitler

- K (sınıf başına destek): 2, 5, 10, 20, 30. Birincil K = 5. Yarar sınırı K* betimseldir.
- Kaynak merkez sayısı (yalnız FOMAML, rastgele alt küme): kalpte 2 ve 3 (tümü 4), WiDS'te 3, 10 ve 30 (tümü uygun kaynak hastaneler). H30: tüm kaynaklar ile 3 kaynak karşılaştırması.
- Tekrar: kalp hedeflerinde 50, WiDS hastanelerinde 10.
- Uygunluk (kalp hedefi): ≥ 100 satır, her sınıfta ≥ 30 hasta, UCI kaynaklarıyla satır örtüşmesi ≤ %20.
- Karar kuralı: Holm düzeltmeli tek yönlü Wilcoxon p < 0.05 ve ortalama farkın tek yönlü %95 bootstrap alt sınırı > 0 (B = 10.000, tohum 2026).

## Ekler

(Hazırlama ve uygunluk denetimi sırasında verilen kararlar buraya tarihleriyle yazılacaktır.)
