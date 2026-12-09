# Ön kayıt: eAutoMLLite büyük ölçekli doğrulama çalışması

Tarih (UTC): 2026-11-17T16:19:08+00:00  
Kilit dosyası SHA-256: `9790560b4c1bf46fc4f564ea3560e0575597656627bfe68955c9ce3ee6eb72ff`

## Amaç
Küçük klinik veri kümelerinde (medyan 383 satır) sınırlı kalan alt örneklemli taramanın ve dört adaylı dar portföyün, 5.000 satırın üzerindeki gerçek klinik kayıtlarda tam taramaya eşdeğer doğruluğu daha düşük maliyetle sağlayıp sağlamadığının sınanması. Çalışma, TİK4 komitesinin önerisi ve 15 veri kümeli bağımsız doğrulamanın (Eryılmaz, 2026a) sonuçları üzerine tasarlanmıştır.

## Hipotezler
- **H19** (birincil): %25 Scout (12 model) ile yapılan seçim, 12 modelli tam veri taramasına weighted F1'de δ = 0.01 sınırında eşdeğerdir (tek yönlü %95 bootstrap üst sınırı ≤ δ ve tek yönlü Wilcoxon, kayıp − δ < 0).
- **H20** (birincil): %25 Scout'un seçim aşaması CPU süresi tam taramadan en az 2 kat düşüktür (tek yönlü Wilcoxon, log(CPU_tam / CPU_scout) − log 2 > 0).
- **H21** (birincil): Dört adaylı el ile portföyün (LR, RF, ET, GB) %25 alt örneklemde seçimi, tam taramaya weighted F1'de δ = 0.01 sınırında eşdeğerdir.
- **H22** (ikincil): Seçim ve değerlendirme macro F1 ile yapıldığında %25 Scout (12 model) tam taramaya δ = 0.01 sınırında eşdeğerdir.
- **H23** (ikincil): Seçim ve değerlendirme macro F1 ile yapıldığında el ile portföy %25 tam taramaya δ = 0.01 sınırında eşdeğerdir.

## Analiz planı
- **veri kümeleri:** Ön kayıtta listelenen 7 birincil aday; kopyalar çıkarıldıktan sonra ≥ 5000 satır, en küçük sınıf ≥ 50, ana 19 / bağımsız 15 / OpenML kaynaklarıyla aynı aileden olmayan ve satır örtüşmesi ≤ %20. Uygun birincil aday 6'dan azsa yedekler sırasıyla eklenir.
- **hazırlık:** hazirla_buyuk_veri.py içindeki önceden yazılmış dönüşümler. Hedef eksikleri ve kopya satırlar çıkarılır. 30000 satırdan büyük veri kümelerinden hedefe göre tabakalı 30000 satırlık sabit bir örneklem (tohum 2026) alınır.
- **protokol:** benchmark.run: 3 tohum (0, 1, 2), %80/%20 dış bölme, 5 × 1 tabakalı CV, 12 model, Scout %15–%30. Seçim kuralı ana deneyle aynıdır.
- **koşullar:** Tam tarama (12, %100), Scout %15/%20/%25/%30 (12), el ile portföy %25 ve %100 (4).
- **metrikler:** Birincil: weighted F1 (seçim ve değerlendirme). İkincil: macro F1. Betimsel: dengeli doğruluk.
- **kayıp:** Tam taramanın seçtiği modelin dış test skoru − koşulun seçtiğininki.
- **maliyet:** Seçim aşaması CPU (iç CV + ilk 2 modelin final eğitimi), duvar süresi ve bellek tepesi.
- **istatistik:** Birim veri kümesidir (tohumlar önce ortalanır). δ = 0.01. Bootstrap 10.000 tekrar (tohum 2026). Birincil aile (H19–H21) ve ikincil aile (H22–H23) ayrı ayrı Holm ile düzeltilir.
- **betimsel:** Diğer Scout oranları, el ile portföy %100, dengeli doğruluk, CPU/duvar hızlanması, bellek, Hit@2, veri kümesi bazında tablolar.
- **raporlama:** Sonuçlar desteklensin ya da desteklenmesin bu plana göre raporlanır. Her sapma gerekçesiyle belirtilir.

## Aday veri kümeleri (sabit liste)

| Ad | Rol | Kaynak | Görev |
|---|---|---|---|
| diabetes130 | birincil | UCI 296 | Diyabetli hastalarda 30 gün içinde yeniden yatış (hastanın ilk yatışı) |
| cdc_diabetes | birincil | UCI 891 | BRFSS 2014 anketinde diyabet/prediyabet |
| support2 | birincil | UCI 880 | Ciddi hastalıkla yatan erişkinlerde hastane içi ölüm |
| physionet2012 | birincil | PhysioNet challenge-2012 | Yoğun bakımda hastane içi ölüm (ilk 48 saatin özetleri) |
| covid_mexico | birincil | Kaggle meirnizri/covid19-dataset (Meksika Sağlık Bakanlığı açık verisi) | COVID-19 hastalarında ölüm |
| einstein_covid | birincil | Kaggle einsteindata4u/covid19 (Hospital Israelita Albert Einstein) | Acil serviste SARS-CoV-2 pozitifliği |
| wids2020 | birincil | PhysioNet widsdatathon2020 (veri kullanım sözleşmesi) | Yoğun bakımda hastane içi ölüm (GOSSIS) |
| thyroid_ann | yedek-1 | UCI 102 | Tiroit işlev bozukluğu |
| sepsis_survival | yedek-2 | UCI 827 | Sepsis yatışlarında sağkalım |

Adaylar yalnızca açıklama sayfalarındaki bilgilere (boyut, erişim, gerçek hasta kaydı olması, önceki çalışmalarla örtüşmeme) göre belirlenmiştir. Hiçbiri bu kayıttan önce indirilmemiş ve modellenmemiştir.

## Dondurulan bileşenler
- Kod dosyaları: 14 (parmak izleri kilit.json içinde)

## Taahhüt
Veri kümeleri bu kayıttan sonra indirilecek ve hazırlanacaktır. Sonuçlar, hipotezler desteklensin ya da desteklenmesin, bu plana göre raporlanacaktır.
