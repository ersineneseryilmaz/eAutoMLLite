# Sinirsel meta-öğrenmenin ön kayıtlı çok merkezli tekrarı: adım adım

Bu çalışma, TİK4 raporunun Bölüm 7'sindeki plan tablosunun ilk iki satırını karşılar. Birinci amaç, Bölüm 4.16'daki bulguyu (sınıf başına 5 etiketli hastayla FOMAML ve MAML başlangıçlarının en yüksek macro F1'i vermesi) farklı ülkelerden ortak şemalı kalp hastalığı kohortlarında tekrarlamaktır. İkinci amaç, WiDS 2020'de her hastaneyi sırayla yeni merkez kabul ederek sinirsel meta-öğrenmenin kaç etiketli hastaya kadar yarar sağladığını (K eğrisi) ve kaynak merkez sayısının etkisini ölçmektir.

## Dosyalar

| Dosya | Yeri | Görevi |
|---|---|---|
| `benchmark/sinirsel_meta_onkayit.py` | `benchmark\` | Ön kayıt (lock), uygunluk (check), koşu (run), analiz (analyze) |
| `hazirla_sinirsel_meta.py` | proje kök klasörü | Kaynak ve hedef merkezleri ortak şemaya dönüştürür (önceden yazılmış eşlemeler) |
| `sinirsel_meta_secim_kaydi.md` | proje kök klasörü | Aday listesi, eşlemeler, seçim kuralı ve tarihli ekler |

`benchmark/neural_meta_case.py` ve `eautomllite/neural_meta.py` da kilitlenir, çünkü hiperparametreler ve yöntemler oradan gelir.

## Hipotezler

| | Tür | Aile | İfade (K = 5, macro F1) | Birim |
|---|---|---|---|---|
| H24 | birincil | Kalp | Hindistan kohortunda FOMAML > yalnız destekle lojistik regresyon | tekrar (50) |
| H25 | birincil | Yoğun bakım | WiDS hastanelerinde FOMAML > yalnız destekle lojistik regresyon | hastane |
| H26 | birincil | Yoğun bakım | WiDS hastanelerinde FOMAML > havuzlanmış ön eğitim | hastane |
| H27 | ikincil | Kalp | Hindistan kohortunda FOMAML > havuzlanmış ön eğitim | tekrar |
| H28 | ikincil | Yoğun bakım | FOMAML'ın LR'ye üstünlüğü K = 5'te K = 20'dekinden büyüktür | hastane |
| H29 | ikincil | Kalp | İran kohortunda (kısmi şema) FOMAML > lojistik regresyon | tekrar |
| H30 | ikincil | Yoğun bakım | Tüm kaynak hastanelerle meta-eğitilen FOMAML > 3 kaynak hastaneyle meta-eğitilen FOMAML | hastane |

Karar kuralı: Holm düzeltmeli tek yönlü Wilcoxon p < 0.05 ve ortalama farkın tek yönlü %95 bootstrap alt sınırı > 0. Birincil (H24–H26) ve ikincil (H27–H30) aileler ayrı düzeltilir.

**K eğrisi ve kaynak merkez sayısı.** K ∈ {2, 5, 10, 20, 30}. Yarar sınırı K* (betimsel), FOMAML − LR farkının %95 bootstrap alt sınırının K = 5'ten bu K'ya kadar bütün değerlerde 0'ın üzerinde kaldığı en büyük K'dır (K = 2 ayrıca raporlanır). Her tekrarda FOMAML ayrıca rastgele seçilen m kaynak merkezle meta-eğitilir (kalpte m = 2, 3, tümü 4; WiDS'te m = 3, 10, 30, tümü). Sonuçlar `k_egrisi.csv` ve `kaynak_sayisi_*.csv` dosyalarına yazılır.

H26 meta-öğrenmenin sıradan aktarımdan farkını sınadığı için en kritik hipotezdir. H25 desteklenip H26 desteklenmezse kazanç meta-öğrenmeden değil, kaynak verinin kullanılmasından gelir.

## Ön koşullar

Komutları büyük veri çalışmasını yürüttüğünüz proje klasöründe çalıştırın, çünkü WiDS dosyası orada `buyuk_ham\training_v2.csv` olarak duruyor. Gerekenler:

- `heart_statlog_cleveland_hungary_final.csv` (Bölüm 4.16'da kullandığınız dosya, `eautomllite_xai\dataset\` altında)
- `Cardiovascular_Disease_Dataset.csv` (ana deneydeki Hindistan kohortu, `benchmark_data\` altında)
- `buyuk_ham\training_v2.csv`
- İnternet bağlantısı (Z-Alizadeh Sani, UCI'dan otomatik indirilir)

## Adım 1. Ön kayıt (hazırlıktan önce)

```
python -m benchmark.sinirsel_meta_onkayit lock
```

`preregistration_sinirsel\kilit.json` ve `preregistration_sinirsel\on_kayit.md` oluşur. Ekranda kilit dosyasının SHA-256 değeri yazar.

Bu iki dosyayı ve `sinirsel_meta_secim_kaydi.md` dosyasını OSF'ye yükleyin. Önceki iki çalışmadaki gibi s4wkn projesine yeni bir bileşen ekleyip orada zaman damgalı bir kayıt oluşturabilirsiniz. Ardından seçim kaydının başındaki ön kayıt satırına tarihi ve SHA-256 değerini yazın.

**Bu adımdan önce Z-Alizadeh Sani'yi indirmeyin, açmayın ve hazırlık betiğini çalıştırmayın.**

## Adım 2. Hazırlık

```
python hazirla_sinirsel_meta.py --uci "C:\Users\ersinenes\Desktop\eautomllite_xai\dataset\heart_statlog_cleveland_hungary_final.csv" --hindistan benchmark_data\Cardiovascular_Disease_Dataset.csv --wids buyuk_ham\training_v2.csv
```

Dosya yolları sizde farklıysa uygun biçimde değiştirin. Betik ekrana yalnızca satır ve öznitelik sayılarını yazar, hedef dağılımını göstermez. `sinirsel_ham\` klasörü ve `sinirsel_meta_spec.json` oluşur.

Z-Alizadeh Sani indirilemezse UCI sayfasından (archive.ics.uci.edu/dataset/412) CSV dosyasını indirip `sinirsel_ham\z_alizadeh_sani.csv` olarak koyun ve komutu yeniden çalıştırın.

Ekranda "eşlenemedi" ya da "eksik" yazan bir öznitelik varsa bunu tarihiyle seçim kaydının "Ekler" bölümüne yazın. Kod dosyalarını değiştirmeyin, değiştirirseniz kilit bozulur.

## Adım 3. Uygunluk denetimi

```
python -m benchmark.sinirsel_meta_onkayit check
```

Kalp hedefleri için satır ve sınıf sayısını ve UCI kaynaklarıyla satır örtüşmesini, WiDS için hedef ve kaynak hastane sayısını denetler. Sonuç `sinirsel_sonuclar\uygunluk.csv` dosyasına yazılır.

## Adım 4. Koşu

```
python -m benchmark.sinirsel_meta_onkayit run
```

**Süre:** Kalp hedefi başına yaklaşık 5–8 dakika. WiDS'te hastane başına yaklaşık 1–2 dakika (10 tekrar, kaynak alt kümeleri dahil). Uygun hastane sayısına göre toplam 1–2 saat bekleyin. Koşu yarıda kalırsa aynı komut kaldığı yerden devam eder (tamamlanan merkezler `sinirsel_sonuclar\kosu\` altında saklanır).

## Adım 5. Analiz

```
python -m benchmark.sinirsel_meta_onkayit analyze
```

Kilidi doğrular, yalnızca kayıtlı testleri hesaplar ve sapmaları listeler. Çıktılar `sinirsel_analiz\` klasörüne yazılır:

- `sinirsel_rapor.md`: hipotez sonuçları, betimsel özet, sapmalar
- `hipotezler.csv`: H24–H30
- `k_egrisi.csv`: K'ya göre FOMAML − LR ve FOMAML − havuzlanmış ön eğitim farkları ve yarar sınırı K*
- `kaynak_sayisi_kalp.csv`, `kaynak_sayisi_wids.csv`: K × kaynak merkez sayısı tablosu
- `merkez_bazinda.csv`: hedef × K × yöntem ortalamaları (macro F1, duyarlılık, özgüllük, PR-AUC, Brier, kalibrasyon)
- `ozet.csv` ve `sinirsel_kosu.csv`

Bu dosyalarla birlikte `sinirsel_sonuclar\uygunluk.csv` dosyasını gönderin. Sonuçları rapora aktaralım.

## Bilinen sınırlılıklar

- Kalp ailesinde ortak şemayla erişilebilen yeni kohort sayısı azdır (bir tam şema, bir kısmi şema). Bu ailede birim tekrar olduğu için çıkarım o kohortun bölmeleri için geçerlidir. Kohortlar arası genelleme WiDS ailesinde hastane birimiyle sınanır.
- İran kohortunda egzersizle anjina "eforla gelen göğüs ağrısı" ile yaklaşık olarak eşlenmiştir ve dört öznitelik yoktur.
- Hindistan kohortu ve WiDS 2020 önceki çalışmalarda model seçimi için kullanılmıştır. Bu çalışmanın sorusu bu verilerde hiç sınanmamıştır, ancak bu durum ön kayıtta açıkça belirtilmiştir.
- Hiperparametreler Bölüm 4.16'dan aynen alınmıştır. Yoğun bakım verisi için ayarlanmamışlardır.
