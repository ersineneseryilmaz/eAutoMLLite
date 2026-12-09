# Veri kümesi seçim kaydı: sınıf dengesizliğine duyarlı seçimin ön kayıtlı sınanması

Ön kayıt: `preregistration_dengesizlik/kilit.json` (tarih ve SHA-256 kilitleme sonrasında buraya yazılacak).
Bu kayıt, aday veri kümeleri indirilmeden ve hiçbir model çalıştırılmadan önce, yalnızca yayın ve belge sayfalarına
bakılarak yazılmıştır.

## Neden bu çalışma

Bölüm 4.20'de dört adaylı seçim büyük ve dengesiz veride macro F1 kaybı vermiştir. Bölüm 4.17 ve 4.20'nin 12 veri
kümesinde yapılan keşifsel çalışma (`benchmark.dengesizlik`, 3 tohum) kaybın büyük ölçüde 0.5 karar eşiğinden
kaynaklandığını göstermiştir: eşiği iç doğrulamada macro F1'e göre seçmek tam taramanın macro F1'ini ortalama 0.036
artırmış (12/12 veri kümesi) ve dört adaylı el ile portföyü verinin %25'iyle bugünkü tam taramadan 0.032 daha iyi
yapmıştır. Bu veriler önceden görüldüğü için bulgu yeni veri kümelerinde, hipotezler önceden kilitlenerek sınanır.

## Seçim kuralı

1. Aday listesi aşağıda sabittir. Listeye sonradan ekleme veya çıkarma yapılmaz.
2. Adaylar yalnızca yayın ve belge sayfalarına göre belirlenmiştir: gerçek kayıtlar (sentetik değil), açık ya da
   kayıtla erişilebilir lisans, ikili klinik hedef, beklenen azınlık oranı %20'nin altında ve önceki çalışmalarla (ana 19,
   bağımsız 15, OpenML 52, ölçek deneyi, Bölüm 4.17 ve 4.20) aynı kaynaktan gelmeme.
3. Her aday `hazirla_dengesizlik.py` içindeki önceden yazılmış beyaz listeli dönüşümle hazırlanır. Yalnızca listelenen
   öznitelikler okunur; hedefle aynı anda ya da hedeften sonra oluşan bilgiler okunmaz.
4. `benchmark.dengesizlik_onkayit check` denetiminden geçen birincil adayların tamamı analize alınır: kopyalar
   çıkarıldıktan sonra en az 5.000 tekil satır, ikili hedef, azınlık sınıf en az 100 kayıt ve oranı en fazla %20, önceki
   çalışmalarla aile ve satır örtüşmesi yok. Sonuçlara bakılarak seçim yapılmaz.
5. Uygun birincil aday sayısı 6'nın altında kalırsa yedek eklenir. Yine de 6'ya ulaşılamazsa çalışma sapma olarak
   raporlanır.
6. Sızıntı denetiminde (`audit`) işaretlenen sütunlar yalnızca anlamlarına göre değerlendirilir. Çıkarılan her sütun bu
   kayda tarihli bir ek olarak yazılır ve bu karar model sonuçları görülmeden verilir.
7. Bir aday indirilemez ya da hedef sütunu bulunamazsa nedeni bu kayda tarihli olarak yazılır; hedef adı yalnızca
   belgelere bakılarak düzeltilir.

## Adaylar

| Ad | Rol | Kaynak | Hedef | Tutulan bilgiler | Okunmayan bilgiler | Belge |
|---|---|---|---|---|---|---|
| nhamcs_acil | birincil | NHAMCS 2022 acil servis (CDC/NCHS), 16.025 ziyaret | Bu hastaneye yatış (ADMITHOS = 1); ABD genelinde %11.5 | Ziyaret ayı, günü, saati; yaş, cinsiyet, ırk/etnisite, ikamet, geliş şekli, ödeme; ilk vital bulgular, ağrı, aciliyet düzeyi; son 72 saatte başvuru; ilk iki başvuru nedeninin modül kodu; 22 kronik hastalık; bölge | Bekleme ve kalış süresi, tanılar, tetkikler, işlemler, ilaçlar, triyaj sonrası vitaller, taburculuk. Acile ölü gelenler ve acilde ölenler çıkarılır | doc22-ed-508.pdf; 2022 ED web tabloları (Tablo 23) |
| dogum_erken | birincil | ABD doğum kayıtları 2023, NVSS Natality (CDC/NCHS), 3.596.017 doğum | Erken doğum (obstetrik tahmin < 37 hafta); 2023 oranı %10.41 | Anne yaşı, doğum yeri, ırk, Hispanik köken, medeni durum, eğitim, baba yaşı; önceki doğum ve gebelikler; doğum öncesi bakımın başladığı ay; WIC; gebelik öncesi ve ilk üç ay sigara; boy, VKİ, gebelik öncesi kilo; risk faktörleri; gebelikteki enfeksiyonlar; çoğul gebelik; bebeğin cinsiyeti; ödeme | Doğum öncesi vizit sayısı, doğumdaki kilo, kilo alımı, son üç ay sigara (gebelik süresine bağlı); doğum, eylem ve yenidoğan bilgileri. ABD dışında yaşayanlar çıkarılır. Sabit rastgele ön örneklem (%6, tohum 2026) | UserGuide2023.pdf (konumlar); NCHS Data Brief 507 |
| nhis_kah | birincil | NHIS 2023 Sample Adult (CDC/NCHS), 29.522 yetişkin | Koroner arter hastalığı tanısı (CHDEV_A); ağırlıksız 1.833 evet (%6.21) | Yaş, cinsiyet, ırk/etnisite, eğitim, medeni durum, bölge, kentsellik, gelir, sigorta, genel sağlık, VKİ kategorisi, sigara, fiziksel aktivite, hipertansiyon ve ilacı, kolesterol ve ilacı, diyabet, astım, KOAH, kanser, artrit, böbrek, inme, depresyon, anksiyete | Anjina, kalp krizi ve kalple ilgili diğer sorular | Adult-codebook.pdf; srvydesc-508.pdf |
| nsduh_depresyon | birincil | NSDUH 2023 kamu kullanım dosyası (SAMHSA) | Erişkinlerde son bir yılda majör depresif dönem (AMDEYR) | Yaş grubu, cinsiyet, ırk, eğitim, medeni durum, gelir, çalışma, yerleşim, sigorta, genel sağlık, madde kullanımı | Ruh sağlığı modülünün tamamı (depresyon belirtileri, intihar düşüncesi, psikolojik sıkıntı, ruh sağlığı hizmeti ve tedavisi). Ergenler çıkarılır | 2023 PUF dosya listesi (data.gov); kod kitabı |
| meps_yatis | birincil | MEPS 2022 Full Year Consolidated, HC-243 (AHRQ) | Yıl içinde en az bir hastane yatışı (IPDIS22 > 0) | Yaş, cinsiyet, ırk/etnisite, bölge, medeni durum, eğitim, gelir, sigorta; ilk görüşme turunda genel ve ruhsal sağlık ile kısıtlılıklar; kronik hastalık tanıları | Yatış, acil ve ayaktan başvuru sayıları, harcamalar, sonraki turlarda ölçülenler. 18 yaş altı ve ağırlığı sıfır olanlar çıkarılır | MEPS HC-243 belgeleri |
| vitaldb_yb | birincil | VitalDB (Seul Ulusal Üniversitesi Hastanesi, CC BY 4.0), 6.388 ameliyat | Ameliyat sonrası yoğun bakıma yatış (los_icu > 0) | Ameliyat öncesi demografi, ASA, acil ameliyat, bölüm, ameliyat türü ve yaklaşımı, eşlik eden hastalıklar, laboratuvar; ameliyat sonunda bilinen anestezi türü, havayolu, kan kaybı, idrar, sıvı ve kan ürünleri, ilaç dozları, ameliyat ve anestezi süresi | Kimlik ve zaman sütunları, yatış ve taburculuk, ameliyat sonrası yatış süresi, ölüm, serbest metin tanı ve ameliyat adı | vitaldb.net/dataset; PhysioNet VitalDB 1.0.0 |
| mimic_acil | yedek-1 | MIMIC-IV-ED 2.2 + MIMIC-IV (PhysioNet, credentialed) | Acil başvurusunu izleyen yatışta hastanede ölüm | Triyajdaki yaş, cinsiyet, ırk, geliş şekli, vital bulgular, ağrı, aciliyet düzeyi, şikâyetin ilk sözcüğü | Acil çıkış zamanı ve sonucu, tanılar, ilaçlar, yatış bilgileri | PhysioNet MIMIC-IV-ED |

Notlar:

- NHAMCS, NVSS Natality ve NHIS aynı kurumun (CDC/NCHS) farklı veri sistemleridir; aynı kişileri içermezler ve önceki
  çalışmalardaki NHANES ile de aynı aile sayılmazlar.
- VitalDB'de hastane içi ölüm 57 olgudur (%0.9) ve en az 100 azınlık ölçütünü karşılamaz. Bu yüzden hedef yoğun bakıma
  yatıştır. Yoğun bakım oranı belgelerde yoktur; %20'yi aşarsa aday uygunluk denetiminde elenir.
- NSDUH ve MEPS'te öznitelik adları kod kitabından okunmuştur; dosyada bulunmayan adlar atlanır ve hazırlama çıktısına
  yazılır. NSDUH'ta 8'den az öznitelik bulunursa betik durur.
- MIMIC-IV-ED için PhysioNet credentialed erişim (CITI eğitimi ve veri kullanım sözleşmesi) gerekir. Erişim yoksa
  "indirilemedi" olarak raporlanır.

## Değerlendirilip alınmayanlar

| Veri | Neden |
|---|---|
| Bölüm 4.14, 4.17 ve 4.20'nin veri kümeleri ve aynı kaynakların başka yılları | Sonuçları görüldü ya da aynı aileden |
| VitalDB hastane içi ölüm | 57 olgu; en az 100 azınlık ölçütünü karşılamaz |
| INSPIRE (PhysioNet) | Credentialed erişim gerekir ve VitalDB ile aynı hastaneden |
| NVSS doğum kayıtlarında yenidoğan yoğun bakımı | Erken doğumla aynı veri ailesi |
| Hero DMC Heart Institute yatışları (Kaggle) | Yayında veri "istek üzerine" denmiş; Kaggle kopyasının kaynağı doğrulanamadı |
| Şili DEIS hastane taburculukları | Değişken adları ve indirme adresi belgelerden doğrulanamadı |
| Arjantin COVID-19 vaka verisi | Öznitelikler yaş, cinsiyet ve il ile sınırlı; Meksika COVID-19 göreviyle benzer |

## Tarihli ekler

(Kilitten sonraki her karar buraya tarihiyle yazılır.)

- **26.11.2026, hazırlık (ilk çalıştırma, kilitten sonra):** Hazırlama betiği yalnızca satır ve sütun sayılarını yazdı; hedef dağılımı ve
  model sonucu görülmedi. Üç aday hazırlanamadı ve betikte yalnızca okuma ve indirme düzeltmeleri yapıldı; hedef
  tanımları, öznitelik listeleri, hipotezler ve analiz planı değişmedi:
  - dogum_erken: CDC zip'i Deflate64 ile sıkıştırılmış ve Python'un zip modülü açamıyor. Zip Windows'ta açılıp içindeki
    metin dosyası okunur; betiğe bu dosya adının kalıbı (`Nat2023*.txt`) eklendi.
  - nsduh_depresyon: SAMHSA sitesi betikle indirmeyi engelledi (HTTP 403). Dosya tarayıcıyla indirildi ve Stata
    biçiminde (`NSDUH_2023.dta`) geldi. Betiğe yalnızca beyaz listedeki sütunları ve hedefi okuyan Stata okuyucusu
    eklendi.
  - vitaldb_yb: VitalDB web API'sinde ameliyat sonrası yoğun bakım süresinin adı `icu_days`'tir (belgelerde `los_icu`).
    Betiğe bu eş ad eklendi.
  - Bu düzeltmeler kilitten sonra `hazirla_dengesizlik.py` dosyasında yapıldığı için analiz adımı bu dosyanın parmak
    izinin değiştiğini sapma olarak raporlayacaktır.
  - nhis_kah: Beyaz listedeki PA18_02R_A (fiziksel aktivite) ve KIDWEAKEV_A (böbrek hastalığı) 2023 dosyasında yok;
    kural gereği atlandı.
