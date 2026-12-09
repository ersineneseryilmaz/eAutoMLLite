# Ön kayıt: eAutoMLLite sinirsel meta-öğrenmenin çok merkezli tekrarı

Tarih (UTC): 2026-11-19T18:34:02+00:00  
Kilit dosyası SHA-256: `27090e4bce6543e3ee01439c5d26376d52bc0fbe36e0a943d98f7ec7239e76f8`

## Amaç
TİK4 raporunun Bölüm 4.16'sındaki bulgunun (yeni bir merkezde sınıf başına 5 etiketli hastayla FOMAML ve MAML başlangıçlarının en yüksek macro F1'i vermesi) farklı ülkelerden ortak şemalı kalp hastalığı kohortlarında ve hastane düzeyinde çok merkezli yoğun bakım verisinde, aynı hiperparametrelerle ve önceden kilitlenen hipotezlerle sınanması.

## Hipotezler
- **H24** (birincil): Hindistan kohortunda, sınıf başına K = 5 etiketli hastayla, FOMAML başlangıcının macro F1 değeri yalnızca destek verisiyle eğitilen lojistik regresyonunkinden yüksektir (birim: tekrar).
- **H25** (birincil): WiDS 2020 hastanelerinde, K = 5'te FOMAML başlangıcının macro F1 değeri yalnızca destek verisiyle eğitilen lojistik regresyonunkinden yüksektir (birim: hastane).
- **H26** (birincil): WiDS 2020 hastanelerinde, K = 5'te FOMAML başlangıcının macro F1 değeri, aynı kaynaklarla havuzlanmış ön eğitim ve aynı ince ayarla elde edilenden yüksektir (birim: hastane).
- **H27** (ikincil): Hindistan kohortunda, K = 5'te FOMAML, havuzlanmış ön eğitimden yüksek macro F1 verir (birim: tekrar).
- **H28** (ikincil): WiDS 2020 hastanelerinde FOMAML'ın lojistik regresyona üstünlüğü K arttıkça azalır: (FOMAML − LR)_K=5 − (FOMAML − LR)_K=20 > 0 (birim: hastane).
- **H29** (ikincil): İran kohortunda (kısmi şema), K = 5'te FOMAML, yalnızca destek verisiyle eğitilen lojistik regresyondan yüksek macro F1 verir (birim: tekrar).
- **H30** (ikincil): WiDS 2020 hastanelerinde, K = 5'te tüm kaynak hastanelerle meta-eğitilen FOMAML, rastgele seçilen 3 kaynak hastaneyle meta-eğitilen FOMAML'dan yüksek macro F1 verir (kaynak merkez sayısının etkisi, birim: hastane).

## Analiz planı
- **soru:** Ortak şemalı merkezlerden öğrenilen meta başlangıç, yeni bir merkezde çok az etiketli hastayla yalnızca o merkezin verisiyle kurulan modelden ve sıradan aktarımdan (havuzlanmış ön eğitim) daha iyi sonuç verir mi?
- **hiperparametreler:** Bölüm 4.16 ile aynıdır ve değiştirilmez (kilit.json içinde). Ayar yapılmaz.
- **protokol:** Birini-dışarıda-bırak: hedef merkez meta-eğitimde görülmez. Hedefte sınıf başına K ∈ [2, 5, 10, 20, 30] destek örneği, kalan hastalar test kümesidir. Eksik değer doldurma ve ölçekleme yalnızca destek örnekleriyle yapılır. Tekrar: kalp hedeflerinde 50, WiDS hastanelerinde 10.
- **yöntemler:** Reptile, FOMAML, MAML, Havuzlanmış ön eğitim, Rastgele başlangıç (15 adım), Rastgele başlangıç (200 adım), Lojistik regresyon (yalnız destek), Rastgele orman (yalnız destek). Birincil yöntem FOMAML'dır (Bölüm 4.16'da MAML ile aynı başarım, daha düşük maliyet).
- **havuzlanmış ön eğitim:** Meta-eğitimle aynı toplam gradyan adımı (iterasyon × 2 görev × iç adım), sınıf dengeli mini yığınlarla (her sınıftan batch/2 örnek). Ardından hedefte meta başlangıçlarla aynı ince ayar.
- **kalp ailesi:** Kaynaklar UCI'ın dört merkezidir. Hindistan kohortu tam şemayla (11 öznitelik), İran kohortu önceden yazılmış eşlemeyle kısmi şemayla değerlendirilir. Kısmi şemada kaynaklar da aynı alt şemaya indirilir ve meta-eğitim bu alt şemayla yapılır.
- **wids ailesi:** Her hastane bir merkezdir. Hedef: ≥ 300 kayıt ve ≥ 40 ölüm. Kaynak: hedef dışındaki ≥ 30 ölümlü hastaneler. Uygun hedef hastane sayısı 10'dan azsa H25, H26 ve H28 sınanamadı olarak raporlanır.
- **uygunluk:** Kalp hedefi: ≥ 100 satır, her sınıfta ≥ 30 hasta, UCI kaynaklarıyla satır örtüşmesi ≤ %20. Kısmi şemada en az 6 öznitelik eşlenmelidir.
- **birincil ölçüt:** Pozitif sınıfı hastalık veya ölüm olan ikili hedefte dış test macro F1.
- **karar kuralı:** Fark d = FOMAML − referans (H28'de K = 5 ve K = 20 farklarının farkı). Bir hipotez, birim düzeyindeki d değerlerinin tek yönlü Wilcoxon testi (alternatif: büyüktür, zsplit) aile içinde Holm düzeltmesinden sonra p < 0.05 verdiğinde ve ortalama d'nin tek yönlü %95 bootstrap alt sınırı > 0 olduğunda desteklenir (B = 10000, tohum 2026).
- **aileler:** Birincil: H24, H25, H26. İkincil: H27, H28, H29, H30. Holm düzeltmesi aile içinde ayrı uygulanır.
- **K eğrisi:** K ∈ [2, 5, 10, 20, 30]. Yarar sınırı K* (betimsel): FOMAML − LR farkının birim düzeyindeki ortalamasının tek yönlü %95 bootstrap alt sınırının K = 5'ten bu K'ya kadar bütün değerlerde 0'ın üzerinde kaldığı en büyük K (K = 2 ayrıca raporlanır). Aynı tanım havuzlanmış ön eğitim için de raporlanır.
- **kaynak merkez sayısı:** Her tekrarda FOMAML ayrıca rastgele seçilen m kaynak merkezle meta-eğitilir: kalpte m ∈ [2, 3] (tümü 4), WiDS'te m ∈ [3, 10, 30] (tümü uygun kaynak hastaneler). Alt küme her tekrarda tekrar tohumuyla çekilir. Betimsel olarak m ile macro F1 arasındaki Spearman korelasyonu ve K × m tablosu raporlanır.
- **betimsel:** Diğer yöntemler ve K değerleri, weighted F1, pozitif sınıf duyarlılığı, özgüllük, PR-AUC, Brier skoru, kalibrasyon eğimi ve büyük ölçekte kalibrasyon farkı (ortalama olasılık − gözlenen oran), meta-eğitim CPU süresi, hastane bazında sonuçlar.
- **sınırlılık:** Kalp ailesinde birim tekrardır, bu nedenle çıkarım o kohortun bölmeleri için geçerlidir. Kohortlar arası genelleme WiDS ailesinde hastane birimiyle sınanır.
- **önceki kullanım:** Hindistan kohortu ana deneyde (19 veri kümesi), WiDS 2020 büyük ölçekli doğrulamada model seçimi için kullanılmıştır. UCI'ın dört merkezi Bölüm 4.16'da kullanılmıştır. Bu çalışmanın sorusu (meta başlangıcın az etiketli uyarlamadaki etkisi) Hindistan, İran ve WiDS verilerinde hiç sınanmamıştır.
- **raporlama:** Sonuçlar desteklensin ya da desteklenmesin bu plana göre raporlanır. Her sapma gerekçesiyle belirtilir.

## Sabit hiperparametreler (Bölüm 4.16)

```
{"iterations": 300, "inner_steps": 5, "inner_lr": 0.02, "outer_lr": 0.05, "hidden": 16, "support": 16, "query": 8, "adapt_steps": 15, "batch": 32}
```

## Aday veriler (sabit liste)

| Ad | Rol | Kaynak | Not |
|---|---|---|---|
| uci_dort_merkez | kalp kaynağı | UCI Heart Disease (Janosi vd., 1989): Cleveland, Macaristan, İsviçre, Long Beach VA | Bölüm 4.16 ile aynı dört merkez. Statlog, Cleveland'ın alt kümesi olduğu için alınmaz. |
| hindistan | kalp hedefi (birincil) | Mendeley Data, Doppala & Bhattacharyya (2021), doi:10.17632/dzz48mvjht.1 | Hindistan'da çok uzmanlıklı bir hastane, 1.000 hasta, UCI ile aynı 11 öznitelik (+ damar sayısı, kullanılmaz). |
| zalizadeh | kalp hedefi (ikincil, kısmi şema) | UCI 412, Alizadehsani vd. (2013), doi:10.24432/C5Q31T | İran, 303 hasta, koroner arter hastalığı (anjiyografi). Önceden yazılmış eşlemeyle 7 ortak öznitelik. |
| wids2020 | yoğun bakım (hastane düzeyi) | PhysioNet WiDS Datathon 2020 (Lee vd., 2020), GOSSIS | Hastane kimliği taşıyan çok merkezli yoğun bakım kayıtları, hastane içi ölüm, önceden sabitlenen 36 öznitelik. |

## Değerlendirilip alınmayanlar

| Veri | Neden |
|---|---|
| Statlog Heart (UCI 145) | Cleveland kayıtlarının yeniden işlenmiş alt kümesi. |
| IEEE DataPort birleşik kalp veri kümesi (Siddhartha, 2020), Kaggle Heart Failure Prediction (918) ve Mendeley doi:10.17632/nt4y898vyh.1 (918 hasta) | Aynı beş UCI kaynağının birleştirilmiş kopyaları. |
| FLamby Fed-Heart-Disease | Aynı dört UCI merkezi. |
| Mendeley doi:10.17632/65gxgy2nmg.1 (Irak Kürdistanı, 1.319 hasta) | Farklı şema (troponin, CK-MB) ve farklı hedef (kalp krizi). |
| Mendeley doi:10.17632/xjhrfdzymx.3 (Özbekistan, 1.294 hasta) | 12 sınıflı tanı hedefi, ortak şema yok. |
| eICU-CRD Demo | Hastane başına kayıt sayısı hedef ölçütünü karşılamaz. |
| PhysioNet 2019 sepsis | Yalnızca iki açık hastane, hedef merkez sayısı yetersiz. |

## Dondurulan bileşenler
- Kod dosyaları: 4 (parmak izleri kilit.json içinde)

## Taahhüt
Hazırlık betiği bu kayıttan sonra çalıştırılacaktır. Sonuçlar, hipotezler desteklensin ya da desteklenmesin, bu plana göre raporlanacaktır.
