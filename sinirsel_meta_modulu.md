# Sinirsel meta-öğrenme modülü: deneysel bileşen tanımı

Bu belge, eAutoMLLite'taki sinirsel meta-öğrenme modülünün (`eautomllite/neural_meta.py`, arayüzde "🧬 MAML & Reptile" sekmesi) tezdeki ve uygulamadaki yerini tanımlar. Modül **deneysel bir bileşendir**: varsayılan model seçim akışına girmez, yalnızca aşağıdaki koşullar sağlandığında ve kullanıcı açıkça meta-eğitim yaptığında aday listesine eklenir.

## 1. Amaç

Ortak öznitelik şemasını paylaşan birden fazla klinik merkez varken, yeni bir merkez sisteme **çok az etiketli hastayla** katıldığında, diğer merkezlerden öğrenilen bir başlangıç noktasıyla küçük bir sinir ağını hızla uyarlamak. Modül genel amaçlı model seçimi için değil, bu dar senaryo için tasarlanmıştır.

## 2. Kullanım koşulları

| Koşul | Açıklama | Kodda denetlenir mi |
|---|---|---|
| Ortak sayısal öznitelik şeması | Kaynak ve hedef veri kümelerinde aynı klinik kavramlar (ör. yaş, kan basıncı, kolesterol) sayısal sütun olarak bulunmalıdır. Şema, sütun adlarının kavram eşlemesiyle (`concept_of`) kurulur. | Evet (`build_tasks`, `compatibility`) |
| Birim ve kodlama uyumu | Ortak özniteliklerin birimleri, kategori kodları ve hedef sınıfların anlamı merkezler arasında aynı olmalıdır. | Hayır. Kullanıcı arayüzde onay kutusuyla doğrular. |
| Aynı sınıf kodları | Kaynak ve hedefte hedef sınıfları aynı olmalıdır. | Evet |
| Kaynak merkez sayısı | Kod en az 1 kaynakla çalışır, ancak tek kaynak yalnızca ön deney sayılır (arayüz uyarı verir). **Önerilen en az üç kaynak merkezdir.** Bölüm 4.16'daki kanıt üç kaynakla elde edilmiştir. | Kısmen (tek kaynak uyarısı) |
| Az etiketli hedef | Keşifsel vaka çalışmasında yarar sınıf başına yaklaşık 5 hastada gözlenmiştir. Ön kayıtlı tekrarda (Bölüm 4.19) kalp kohortunda yarar yalnızca sınıf başına 2 hastada kalmış, 5 hastadan itibaren yalnız hedef verisiyle eğitilen lojistik regresyon ve rastgele orman daha iyi olmuştur. | Hayır (kanıta dayalı öneri) |
| Hedefin kaynaklardan dışlanması | Hedef veri kümesi ve aynı ailedekiler meta-eğitime alınmaz. Hedefle ortak kayıt imzası taşıyan kaynaklar dışlanır. | Evet |

## 3. Girdiler

- **Kaynak veri kümeleri:** Çalışma alanındaki veri kümelerinin yalnızca dış eğitim bölümleri.
- **Hedef veri kümesi:** Meta-eğitimden dışlanır, yalnızca şema ve sınıf uyumu için kullanılır.
- **Yöntemler:** Reptile (Nichol vd., 2018), birinci mertebe MAML (FOMAML) ve analitik Hessian-vektör çarpımlarıyla tam MAML (Finn vd., 2017).
- **Hiperparametreler** (arayüz varsayılanları, parantez içinde Bölüm 4.16 ve ön kayıtlı çalışmalardaki değerler):

| Parametre | Varsayılan | Çalışmalarda |
|---|---|---|
| Dış iterasyon | 80 | 300 |
| İç SGD adımı | 5 | 5 |
| İç öğrenme oranı (α) | 0.02 | 0.02 |
| Dış öğrenme oranı (β) | 0.05 | 0.05 |
| Gizli birim (tanh) | 16 | 16 |
| Destek / sorgu örneği (sınıf başına) | 16 / 8 | 16 / 8 |
| Hedefte uyarlama adımı | 15 | 15 |
| Mini yığın | 32 | 32 |
| L2 düzenlileştirme | 1e-4 | 1e-4 |

Kılavuz önerisi: dış iterasyonu 300 olarak ayarlayın. 80 iterasyon arayüzde hızlı deneme içindir ve kanıtın elde edildiği ayar değildir.

## 4. İşleyiş

1. Ortak şema ve sınıflar belirlenir, uyumsuz ya da hedefle örtüşen kaynaklar gerekçesiyle dışlanır.
2. Her dış iterasyonda iki kaynak merkez seçilir. Her merkezden sınıf dengeli bir destek ve sorgu kümesi (epizot) alınır. Önişleme yalnızca destek örnekleriyle yapılır.
3. Seçilen yöntemle meta-gradyan hesaplanır ve başlangıç ağırlıkları güncellenir.
4. Hedef veri kümesinde model seçimi yapılırken meta başlangıç, iç çapraz doğrulamanın her eğitim katında 15 SGD adımıyla uyarlanır.

## 5. Çıktılar

- **Başlangıç paketi** (`numpy_tanh_meta_v1`, kullanıcı başına saklanır): şema, sınıflar, ağırlıklar, hiperparametreler, kaynak kimlikleri, aileleri ve kayıt imzaları, meta-eğitim süresi, CPU ve bellek.
- **Aday modeller:** `MLP_Reptile`, `MLP_FOMAML`, `MLP_MAML` ve karşılaştırma için aynı mimarinin rastgele başlangıçlı hâli `MLP_MetaBaseline`. Adaylar yalnızca hedef veri kümesi uyumluysa listelenir.
- **Raporlar:** meta-eğitim maliyet tablosu ve sorgu çapraz entropi izi. Sorgu kaybı meta-eğitim ölçüsüdür, bağımsız test başarımı değildir.

## 6. Varsayılan akıştaki durumu

- Varsayılan model listesinde değildir (`default_ui=False`).
- Alt örneklemli tarama, meta önerisi ve el ile portföy akışlarına otomatik olarak girmez.
- Kullanıcı meta-eğitim yapmadıkça ve hedef uyumlu olmadıkça görünmez.
- Açıklanabilirlik (SHAP) raporlarına dahil değildir (`explainable=False`).

## 7. Güvenlik ve sızıntı korumaları

- Hedef veri kümesi ve aynı ailedekiler meta-eğitimden dışlanır. Yine de kaynak listesindeyse aday eğitilmez.
- Ortak öznitelikler ve etiket üzerinden kayıt imzaları karşılaştırılır. Örtüşme varsa kaynak dışlanır ya da aday eğitilmez.
- Kaydedilen pakete hasta satırları girmez (görev çerçevesi serileştirilmez).
- Tam MAML'ın analitik Hessian-vektör çarpımları sonlu farklarla doğrulanır (`check_hvp`, `tests/`).

## 8. Kanıt düzeyi

| Kaynak | Bulgu | Düzey |
|---|---|---|
| Bölüm 4.16 (UCI dört merkez, 3 hedef × 20 tekrar) | Sınıf başına 5 hastada FOMAML ve MAML en yüksek macro F1 (0.792 ve 0.793), yalnız hedefle eğitilen LR'den 0.050, havuzlanmış ön eğitimden 0.036 yüksek. 10 hastada fark yok, 20 hastada RF daha iyi. | Keşifsel, ön kayıtlı değil |
| Ön kayıtlı çok merkezli tekrar (H24–H30, Bölüm 4.19) | Hindistan kohortunda K = 5'te FOMAML lojistik regresyonun 0.020 gerisinde (H24 desteklenmedi). WiDS 2020'nin 56 hastanesinde FOMAML lojistik regresyondan 0.059 yüksek (H25), ancak havuzlanmış ön eğitimden 0.059 düşük (H26 desteklenmedi, 56 hastanenin hiçbirinde önde değil). Yalnızca 7 özniteliğin ortak olduğu İran kohortunda FOMAML lojistik regresyonun 0.096 gerisinde (H29 desteklenmedi). | Ön kayıtlı, birincil hipotezler büyük ölçüde desteklenmedi |

Modülün genel kullanıma açılması ön kayıtlı tekrarın birincil hipotezlerinin (H24–H26) desteklenmesine bağlanmıştı. H24 ve H26 desteklenmediği için modül **deneysel kalmaktadır**. Yoğun bakımdaki yarar sıradan aktarımla (havuzlanmış ön eğitim) daha basit biçimde ve daha yüksek düzeyde elde edilmektedir. Bu nedenle çok merkezli az etiketli senaryolarda önce havuzlanmış ön eğitim denenmelidir.

## 9. Ne zaman kullanılmamalı

- Hedef merkezde sınıf başına 5 ya da daha fazla etiketli hasta varsa (ön kayıtlı tekrarda yalnız hedef verisiyle eğitilen standart modeller eşit ya da daha iyi sonuç vermiştir).
- Kaynak merkezlerin verisi doğrudan birleştirilebiliyorsa (havuzlanmış ön eğitim yoğun bakımda daha iyi sonuç vermiştir).
- Hedefte sınıflar dengesizse ve olasılıklar karar için kullanılacaksa: dengeli destek kümesi olasılıkları yukarı kaydırır (WiDS'te kalibrasyon farkı yaklaşık +0.26). Önsel ya da eşik düzeltmesi yapılmadan kullanılmamalıdır.
- Kaynaklar ve hedef arasında birim, kodlama ya da hedef tanımı doğrulanamıyorsa.
- Yalnızca bir kaynak merkez varsa.
- Öznitelikler çoğunlukla kategorikse (modül yalnız sayısal ortak kavramları kullanır).

## 10. Bilinen sınırlılıklar

- Tek gizli katmanlı küçük bir MLP'dir. Hiperparametreler ayarlanmamıştır.
- Arayüz varsayılanı (80 iterasyon) çalışmalardaki ayardan (300) farklıdır.
- Ön kayıtlı tekrarda kalp ailesinde iki yeni kohort analiz edilmiştir. Ortak öznitelik sayısı azaldığında (İran, 7 öznitelik) meta başlangıcın yararı kaybolmuştur. Yoğun bakım kanıtı tek bir veri kaynağının (WiDS 2020) 56 hastanesine dayanır.
- Hiperparametreler yoğun bakım verisi için ayarlanmamıştır.
- 1B CNN modülü değerlendirilmemiştir ve bu tanımın kapsamı dışındadır.
