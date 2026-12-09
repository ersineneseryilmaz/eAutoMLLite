# Sonuç raporu: Hafifliğin model seçimi ötesinde ön kayıtlı sınanması (H36–H42)

**Kayıt:** eAutoMLLite – Lightweight - Lite (https://osf.io/8d4m5), proje: https://osf.io/s4wkn
**Kilit zamanı:** 21 Kasım 2026, 19:47 UTC. Kilit dosyası, kod ve Dockerfile parmak izleri ve ön kayıt metni bu kayıttaki dosyalardadır.
**Rapor tarihi:** 24 Kasım 2026

## Summary (English)

In isolated single-core Docker containers on 15 clinical datasets (1,162 runs, no deviations), we compared eAutoMLLite with FLAML, AutoGluon, H2O, TPOT and TabPFN on installation size, memory-limited completion, per-patient prediction latency, deployment memory, model size, cold start and accuracy. No hypothesis was supported against all five systems: five were partially supported (significant against the heavier systems, not against FLAML) and the two accuracy hypotheses were not supported. eAutoMLLite had the smallest image (447 MB) and the lowest training memory (160 MB) and ran on all datasets at 512 MB; FLAML was faster at prediction. A protocol issue made TabPFN's preregistered accuracy a measurement artefact; a post-hoc sensitivity analysis is reported separately and does not change any decision.

## Yöntem (ön kayda uygun)

- Veri: bağımsız doğrulamanın 15 veri kümesi ve aynı üç dış bölme. Diğer sistemler bu verilerde daha önce çalıştırılmadı.
- Her sistem yalnızca kendi paketlerinin kurulu olduğu bir Docker imajında, tek çekirdek ve tek iş parçacığıyla. Diğer sistemlere 10, 30, 60 ve 180 s bütçe; eAutoMLLite ve TabPFN bütçesiz. Bellek sınırı doğruluk ve dağıtım ölçümlerinde 4 GB, bellek deneyinde 512 MB, 1 GB ve 2 GB.
- Sürümler: FLAML 2.8.0, AutoGluon 1.6.3, H2O 3.46.0.12, TPOT 1.1.0, TabPFN 10.2.0 (CPU).
- Her hipotez beş karşılaştırma içerir; Holm düzeltmesi aile içindeki tüm karşılaştırmalara uygulandı (birincil 20, ikincil 15). Beşi de anlamlıysa "desteklendi", bir kısmı anlamlıysa "kısmen".

## Hipotezlerin sonuçları

| Hipotez | Ölçüt | eAutoMLLite | FLAML | AutoGluon | H2O | TPOT | TabPFN | Karar |
|---|---|---|---|---|---|---|---|---|
| H36 | 512 MB'ta tamamlanan veri kümesi | 15/15 | 15/15 | 14/15 | 15/15 | 4/15* | 0/15* | Kısmen |
| H37 | Tahmin süresi (ms/hasta) | 17.6 | 7.4 | 13.0 | 262* | 15.6 | 12543 (n = 8) | Kısmen |
| H38 | Çalıştırma belleği (MB) | 156 | 184 | 454* | 364* | 257* | 2597 (n = 7) | Kısmen |
| H39 | Weighted F1 (diğerleri 180 s) | 0.725 | 0.718 | 0.715 | 0.705 | 0.731 | 0.629** | Desteklenmedi |
| H40 | Model boyutu (MB) | 0.14 | 0.50 | 17.4* | 0.22 | 0.10 | 835* | Kısmen |
| H41 | Soğuk başlangıç (s) | 2.8 | 3.0 | 5.4* | 11.3* | 4.3* | 25.7 (n = 7) | Kısmen |
| H42 | Macro F1 (diğerleri 180 s) | 0.631 | 0.625 | 0.625 | 0.634 | 0.645 | 0.507** | Desteklenmedi |

\* Holm düzeltmeli anlamlı karşılaştırma. ** Ölçüm yapıntısı (aşağıda). H37, H38, H40, H41 tüm koşuların medyanıdır; testler veri kümesi düzeyindeki eşleştirilmiş log oranlar üzerinedir. H39'da FLAML, AutoGluon ve H2O'ya karşı üst sınırlar 0.01'in altında kaldı (0.008, 0.004, 0.0005), ancak p değerleri (0.015–0.047) 20 karşılaştırmalık Holm düzeltmesini geçemedi; TPOT'a karşı üst sınır 0.022.

## Ön kayıtlı olmayan ek bulgular

- Kurulum boyutu (temel Python imajı hariç): eAutoMLLite 447 MB, H2O 814 MB (Java dahil), FLAML 1.772 MB, TPOT 1.837 MB, TabPFN 1.854 MB + 835 MB ağırlık, AutoGluon 3.507 MB. eAutoMLLite imajı önerilen akışın çekirdeğini içerir; arayüz ve isteğe bağlı bileşenler dahil değildir.
- Eğitim belleği: eAutoMLLite 160 MB, diğerleri 196–2.672 MB.
- eAutoMLLite'ın tahmin süresi seçilen modele bağlı: lojistik regresyon 7.9 ms, gradyan artırma 15.2 ms, rastgele orman 23.7 ms, ekstra ağaçlar 31.8 ms.
- eAutoMLLite'ın doğruluğunun 0.01 altındaki düzeye FLAML ve AutoGluon 30 s, H2O ve TPOT 60 s bütçeyle ulaştı. eAutoMLLite ortalama 28 s CPU kullandı.

## TabPFN ölçüm sorunu ve duyarlılık analizi

Kayıtlı protokolde tahmin süresi ölçümü (yaklaşık 54 tek satırlık ve 3 toplu tahmin) koşunun 1800 s'lik süre sınırının içindeydi. CPU'da tek satırlık tahmin 5–30 s sürdüğü için TabPFN'in 45 koşusundan 17'si doğruluk kaydedilmeden zaman aşımına uğradı ve kayıtlı plana göre çoğunluk sınıfı skoru aldı. Sonuçlar görüldükten sonra bu 17 koşu tahmin süresi ölçülmeden, aynı imaj, bölme, bellek ve süre sınırıyla yeniden koşuldu (`benchmark/hafiflik_duzeltme.py`); tamamı 64–229 s içinde bitti. Duyarlılık analizinde TabPFN'in eAutoMLLite'a göre weighted F1 farkı −0.033 (üst sınır 0.016, p = 0.19), macro F1 farkı −0.053 oldu. Kalan farkı 4 GB sınırında bellek aşımıyla biten iki veri kümesi belirledi. Ön kayıtlı kararlar değişmez.

## Ön kayıttan sapmalar

Sapma yoktur. TabPFN düzeltmesi sonuçlar görüldükten sonra yapılan bir duyarlılık analizidir ve ön kayıtlı kararların yerine geçmez.

## Yorum

eAutoMLLite'ın hafifliği en açık biçimde kurulum boyutunda, eğitim belleğinde ve sınırlı bellekte çalışabilmede görülmektedir. Tahmin süresi ve model boyutu seçilen modele bağlıdır ve hafif olarak tasarlanmış FLAML bu ölçütlerde başa baş ya da daha iyidir. Doğrulukta diğer sistemlerin 180 s sonuçlarıyla aynı düzeyde kalınmış, ancak ön kayıtlı aşağı kalmama ölçütü sağlanamamıştır.

## Veri ve kod

`benchmark/hafiflik.py`, `benchmark/hafiflik_duzeltme.py`, `docker/hafiflik/`; analiz çıktıları `hafiflik_sonuclar/analiz`, `hafiflik_sonuclar_duzeltme/analiz`; sonuçlar `eAutoMLLite_TIK4_Ek_Tablolar.xlsx` (24_Hafiflik, 25_Hafiflik_Kosu). Ayrıntı: TİK4 raporu, Bölüm 4.21.
