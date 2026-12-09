# Ön kayıt: eAutoMLLite doğrulama çalışması

Tarih (UTC): 2026-11-15T14:36:53+00:00  
Kilit dosyası SHA-256: `fa294b18869c87a110dafea026d692e7691ba7b6e7e537f5febdce23c5d4f155`

## Amaç
Keşifsel olarak gözlenen bulgunun — OpenML deneyimine dayalı meta önerisinin, alt örneklemli taramada tam veri taramasına eşdeğer doğrulukla en yüksek maliyet tasarrufunu sağlaması — daha önce kullanılmamış klinik veri kümelerinde sınanması.

## Hipotezler
- **H13** (birincil): OpenML deneyimine dayalı meta önerisi (4 aday), %25 Scout ile, 12 modelli tam veri taramasına δ = 0.01 sınırında eşdeğerdir (tek yönlü %95 bootstrap üst sınırı ≤ δ ve tek yönlü Wilcoxon, kayıp − δ < 0).
- **H14** (birincil): Aynı koşulda (%25 Scout) meta önerisinin CPU maliyeti, el ile tanımlı portföyün (LR, RF, ET, GB) CPU maliyetinden düşüktür (tek yönlü eşleştirilmiş Wilcoxon, log oran < 0).
- **H15** (ikincil): Varsayılan ayarlarla %25 Scout (12 model), tam veri taramasına δ = 0.01 sınırında eşdeğerdir (ana bulgunun bağımsız verilerde tekrarı; düzeltmesiz α = 0.05).

## Analiz planı
- **delta:** 0.01
- **alpha:** 0.05
- **percent:** 25
- **unit:** veri kümesi (tohumlar önce veri kümesi içinde ortalanır)
- **metric:** f1_weighted (dış test)
- **multiplicity:** H13 ve H14 Holm ile düzeltilir; H15 ikincildir
- **meta:** eautomllite.meta.recommend, temel profil, ilk 3 + keşif, kaynak = yalnız OpenML deneyim tabanı
- **reference:** 12 model, %100 tam veri taraması, seçim kuralı ana deneyle aynı
- **cost:** seçim aşaması CPU (iç CV + ilk 2 modelin final eğitimi; meta öneri süresi dahil)
- **datasets:** 100-5000 satır, en küçük sınıf ≥ 10, ana 19 veri kümesi ve OpenML kaynaklarıyla örtüşmeyen, sızıntı denetiminden geçen açık klinik sınıflandırma görevleri; en az 10 veri kümesi
- **protocol:** benchmark.run varsayılanları: 5 tohum, %80/%20 dış bölme, 5×5 tabakalı CV, Scout %15-%30
- **reporting:** Sonuç ne olursa olsun raporlanır; ön kayıttan her sapma gerekçesiyle belirtilir.
- **descriptive:** El ile portföy (%25, %100), meta önerisi %100, CPU/duvar hızlanmaları, veri kümesi bazında tablolar

## Dondurulan bileşenler
- Deneyim tabanı: 52 OpenML kaynak koşusu, SHA-256 `2c6d7ee17658ce2933ed4ddc3438eb6f691a63632ff5c7aada0f1c0bc8eb9dcb`
- Kod dosyaları: 12 dosya (kilit.json içinde parmak izleri)
- Hariç tutulacak ana veri kümeleri: 19 (ve aynı aileden olanlar)

## Taahhüt
Yeni veri kümeleri bu kayıttan sonra seçilecek ve hazırlanacaktır. Sonuçlar, hipotezler desteklensin ya da desteklenmesin, bu plana göre raporlanacaktır.
