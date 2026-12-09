# Hafiflik ön kaydı (H36–H42): adım adım

Bu çalışma, eAutoMLLite'ın hafifliğini model seçim aşamasının ötesinde ölçer: kurulum boyutu, sınırlı bellekte çalışabilme, hasta başına tahmin süresi, model boyutu ve soğuk başlangıç. Doğruluktan ödün verilip verilmediği de sınanır: eAutoMLLite'ın kendi süresindeki sonucu, diğer sistemlerin 180 saniyelik bütçedeki sonucuyla karşılaştırılır.

Her sistem kendi Docker imajında, 1 çekirdek ve 1 iş parçacığıyla çalışır. Karşılaştırılan sistemler FLAML, AutoGluon, H2O, TPOT ve TabPFN'dir. Veri, bağımsız doğrulamanın 15 UCI veri kümesidir (`benchmark_data_validation`). Diğer sistemler bu verilerde hiç çalıştırılmadığı için doğruluk karşılaştırması da doğrulayıcı niteliktedir.

## Hipotezler

| | Aile | İfade |
|---|---|---|
| H36 | birincil | 512 MB bellekte eAutoMLLite'ın tamamlandığı veri kümesi sayısı her sistemden yüksektir |
| H37 | birincil | Hasta başına tahmin süresi eAutoMLLite'ta her sistemden kısadır |
| H38 | birincil | Modeli yükleyip tahmin ederken bellek tepesi eAutoMLLite'ta her sistemden düşüktür |
| H39 | birincil | eAutoMLLite'ın weighted F1'i, her sistemin 180 s bütçedeki F1'inden δ = 0.01 sınırında aşağı kalmaz |
| H40 | ikincil | Kaydedilen model eAutoMLLite'ta her sistemden küçüktür |
| H41 | ikincil | Soğuk başlangıç süresi eAutoMLLite'ta her sistemden kısadır |
| H42 | ikincil | H39, macro F1 ile |

Her hipotez beş karşılaştırma içerir. Holm düzeltmesi aile içindeki tüm karşılaştırmalara uygulanır. Beşi de anlamlıysa "Desteklendi", 1–4'ü anlamlıysa "Kısmen" kararı verilir.

## Dosyalar

| Dosya | Yeri |
|---|---|
| `benchmark/hafiflik.py` | `benchmark\` |
| `docker/hafiflik/*.Dockerfile` ve `*.Dockerfile.dockerignore` (12 dosya) | `docker\hafiflik\` |

## 0. Hazırlık (bir kez)

**Docker belleği.** Docker Desktop WSL2 ile çalışır. Koşular 4 GB sınırla yapılacağı için WSL'e en az 8 GB bellek verin. `C:\Users\ersinenes\.wslconfig` dosyasını oluşturun (yoksa) ve şunu yazın:

```
[wsl2]
memory=10GB
processors=4
```

Ardından PowerShell'de `wsl --shutdown` çalıştırın ve Docker Desktop'ı yeniden başlatın.

**TabPFN lisansı.** Yeni TabPFN ağırlıkları lisans onayı gerektirir.
1. ux.priorlabs.ai adresinde hesap açın ve License sekmesinde lisansı kabul edin.
2. Verilen erişim anahtarını kopyalayın.
3. Her yeni PowerShell penceresinde anahtarı tanımlayın (aşağıdaki 1. adımda).

Ağırlıklar ilk koşuda proje klasöründeki `tabpfn_agirliklar\` klasörüne iner ve sonraki koşularda yeniden kullanılır.

## 1. Başlangıç (her yeni PowerShell penceresinde)

```powershell
Set-Location C:\Users\ersinenes\Desktop\eautomllite_sinirselmeta
$env:PYTHONIOENCODING = "utf-8"
$env:TABPFN_TOKEN = "BURAYA_ANAHTAR"
```

## 2. Ön kayıt (koşulardan önce)

```powershell
python -m benchmark.hafiflik lock
Get-FileHash preregistration_hafiflik\kilit.json -Algorithm SHA256
```

`preregistration_hafiflik\kilit.json` ve `on_kayit.md` dosyalarını OSF projesine yeni bir kayıt olarak yükleyin.

**Bu adımdan sonra `benchmark\hafiflik.py` dosyasını ve Dockerfile'ları değiştirmeyin.**

## 3. İmajların kurulumu (30–60 dakika, internet gerekir)

```powershell
python -m benchmark.hafiflik build
```

Bu adım altı sistemin her biri için iki imaj kurar. Birincisi yalnızca sistemin kendi paketlerini içerir ve kurulum boyutu bununla ölçülür. İkincisine ölçüm kodu da eklenir ve koşular onunla yapılır. Kurulum ayak izi `hafiflik_sonuclar\kurulum_ayak_izi.csv` dosyasına yazılır. AutoGluon ve TabPFN imajları büyüktür, ilk kurulum uzun sürebilir.

## 4. Denetim (yaklaşık 10 dakika)

```powershell
python -m benchmark.hafiflik check
```

Bu adım şunları denetler:
- Docker'ın çalıştığını ve kullanabildiği belleği
- imajların kurulu olduğunu
- TabPFN anahtarını

Ardından en küçük veri kümesinde her sistemle 10 saniyelik bir deneme koşusu ve bir soğuk başlangıç denemesi yapar. Bu sonuçlar analize katılmaz. Son satırda "Bölme özdeşliği: tamam" yazmalı, yani altı imaj da aynı test bölmesini kullanıyor olmalı. Bir sistem "hata" verirse çıktıyı bana gönderin. Asıl koşulara başlamayın.

## 5. Koşular

Uzun koşular boyunca bilgisayarın uykuya geçmemesi gerekir. Ölçümler CPU süresine dayandığı için bilgisayarı yoğun kullanmamaya çalışın. Bütün koşular kaldığı yerden devam eder: aynı komutu yeniden çalıştırmak tamamlanan koşuları atlar.

```powershell
powercfg /change standby-timeout-ac 0
python -m benchmark.hafiflik butce
```

**A. Sabit bütçe.** 810 koşu, yaklaşık 18–22 saat. İki gece sürebilir. Koşuyu kesip ertesi gün aynı komutla sürdürebilirsiniz.

```powershell
python -m benchmark.hafiflik bellek
python -m benchmark.hafiflik soguk
powercfg /change standby-timeout-ac 30
```

**B. Bellek sınırı.** 270 koşu, yaklaşık 5–6 saat.

**C. Soğuk başlangıç.** 90 koşu, yaklaşık 30 dakika. A'dan sonra çalıştırılmalıdır, çünkü A'da kaydedilen modelleri kullanır.

Hata ya da zaman aşımıyla biten koşular, kayıtlı plana göre başarısız sayılır. Bunları yeniden denemeyin. Yalnızca elektrik kesintisi ya da Docker'ın kapanması gibi teknik bir neden varsa `--retry-failed` ile yeniden çalıştırın ve bunu bana bildirin.

## 6. Analiz

```powershell
python -m benchmark.hafiflik analyze
Compress-Archive hafiflik_sonuclar\analiz, hafiflik_sonuclar\kurulum_ayak_izi.csv hafiflik_analiz.zip -Force
```

`hafiflik_analiz.zip` dosyasını gönderin. Analiz klasöründe şu dosyalar bulunur:
- `hafiflik_rapor.md`
- `hipotezler.csv` ve `karsilastirmalar.csv`
- `butce_egrisi.csv`
- `bellek_siniri.csv`
- `dagitim_ayak_izi.csv`
- tüm koşuların tablosu

## Bilinen sınırlılıklar

- Enerji tüketimi Windows/WSL2 ortamında doğrudan ölçülemediği için çalışmanın kapsamı dışındadır.
- H2O'nun Java sunucusu, kapsayıcının bellek sınırına göre kendi yığın boyutunu seçer. Ayarlara dokunulmadığı için bu davranış "kutudan çıktığı hâli" yansıtır.
- TabPFN CPU'da çalıştırılmaktadır. GPU'lu bir ortamda süreleri çok daha kısa olabilir.
- AutoGluon ve TabPFN, CUDA paketleri olmayan torch CPU sürümüyle kurulmuştur. Bu, onların kurulum boyutunu olabilecek en küçük düzeyde tutar.
