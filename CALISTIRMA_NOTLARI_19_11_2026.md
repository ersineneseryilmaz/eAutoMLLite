# Ön kayıtlı iki çalışmanın PowerShell komutları (19 Kasım 2026)

Proje klasörü: `C:\\Users\\ersinenes\\Desktop\\eautomllite\_sinirselmeta`. Komutları blok blok yapıştırın.

## 0\. Başlangıç (her yeni PowerShell penceresinde)

```powershell
Set-Location C:\\Users\\ersinenes\\Desktop\\eautomllite\_sinirselmeta
$env:PYTHONIOENCODING = "utf-8"
python -m pip install -U certifi openpyxl
```

## 1\. İki ön kaydı kilitleme (hiçbir veri hazırlanmadan önce)

```powershell
python -m benchmark.sinirsel\_meta\_onkayit lock
python -m benchmark.meta\_dengesiz lock
Get-FileHash preregistration\_sinirsel\\kilit.json -Algorithm SHA256
Get-FileHash preregistration\_meta\_dengesiz\\kilit.json -Algorithm SHA256
```

Meta kilidinin çıktısında iki deneyim tabanı görünmeli: `openml` 52 dosya, `buyuk\_klinik` 18 dosya.

OSF'ye yükleyin:

* Sinirsel: `preregistration\_sinirsel\\kilit.json`, `preregistration\_sinirsel\\on\_kayit.md`, `sinirsel\_meta\_secim\_kaydi.md`
* Meta: `preregistration\_meta\_dengesiz\\kilit.json`, `preregistration\_meta\_dengesiz\\on\_kayit.md`, `meta\_dengesiz\_secim\_kaydi.md`

Ardından iki seçim kaydının başındaki ön kayıt satırına tarihi ve SHA-256 değerini yazın.

## 2\. Sinirsel meta-öğrenme (H24–H30)

UCI'ın dört merkezi, Bölüm 4.16'daki dosyanın aynısından alınır:

```powershell
Copy-Item "C:\\Users\\ersinenes\\Desktop\\eautomllite\_xai\\dataset\\heart\_statlog\_cleveland\_hungary\_final.csv" dataset\\
python hazirla\_sinirsel\_meta.py --uci dataset\\heart\_statlog\_cleveland\_hungary\_final.csv --hindistan dataset\\Cardiovascular\_Disease\_Dataset.csv --wids buyuk\_ham\\wids2020.csv
python -m benchmark.sinirsel\_meta\_onkayit check
```

```powershell
python -m benchmark.sinirsel\_meta\_onkayit run
python -m benchmark.sinirsel\_meta\_onkayit analyze
```

Gönderilecekler: `sinirsel\_analiz\\` klasörü ve `sinirsel\_sonuclar\\uygunluk.csv`.

## 3\. Meta önerisi, büyük ve dengesiz veri (H31–H35)

Elle indirilecekler (indirme klasörüne):

* Dryad doi:10.5061/dryad.ft8750v → `RC Health Care Data-20180820.xlsx` (zip gelirse önce açın)
* health.data.ny.gov → "Hospital Inpatient Discharges (SPARCS De-Identified): 2019" → Export → CSV
* opendatasus.saude.gov.br → "SRAG 2023" → `INFLUD23-....csv`

```powershell
New-Item -ItemType Directory -Force meta\_ham | Out-Null
Move-Item "$env:USERPROFILE\\Downloads\\RC Health Care Data-20180820.xlsx" meta\_ham\\
Move-Item "$env:USERPROFILE\\Downloads\\Hospital\_Inpatient\_Discharges\*2019\*.csv" meta\_ham\\sparcs\_2019.csv
Move-Item "$env:USERPROFILE\\Downloads\\INFLUD23\*.csv" meta\_ham\\
```

```powershell
python hazirla\_meta\_dengesiz.py
python -m benchmark.meta\_dengesiz intake
python -m benchmark.meta\_dengesiz audit
python -m benchmark.meta\_dengesiz check
```

Uzun koşu (10–15 saat). Uyku modunu kapatıp koşuyu başlatın:

```powershell
powercfg /change standby-timeout-ac 0
$ds = (Get-Content benchmark\_data\_meta\\registry.json -Raw | ConvertFrom-Json).analysis\_set
python -m benchmark.run --data-dir benchmark\_data\_meta --out-dir meta\_dengesiz\_results --seeds 0 1 2 --cv-repeats 1 --datasets $ds
```

```powershell
python -m benchmark.meta\_dengesiz analyze
python -m benchmark.meta\_dengesiz klinik
python -m benchmark.meta\_dengesiz kesif417 --out-dir meta\_kesif\_417
powercfg /change standby-timeout-ac 30
```

Analizler: 

Sinirsel çalışma: sinirsel\_analiz\\ klasörü ve sinirsel\_sonuclar\\uygunluk.csv

Meta çalışması: meta\_dengesiz\_analysis\\ ve meta\_kesif\_417\\ klasörleri, ayrıca benchmark\_data\_meta\\ altındaki üç denetim dosyası

