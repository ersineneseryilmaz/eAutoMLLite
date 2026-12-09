# Veri kümesi seçim kaydı: eAutoMLLite bağımsız doğrulama çalışması

Ön kayıt: kilit.json, 2026-11-15T14:36:53Z (SHA-256 `fa294b18869c87a110dafea026d692e7691ba7b6e7e537f5febdce23c5d4f155`)
Bu kayıt, aday veri kümeleri indirilmeden ve hiçbir model çalıştırılmadan önce yazılmıştır.

## Seçim kuralı
1. Aday listesi aşağıda sabittir; listeye sonradan ekleme veya çıkarma yapılmaz.
2. Her aday aynı kurallarla hazırlanır (`hazirla_dogrulama.py`): UCI'nin işaretlediği diğer hedef sütunları, sonuç zamanı / tedavi sonrası bilgi taşıyan sütunlar ve kimlik sütunları çıkarılır.
3. `benchmark.confirm check` denetiminden geçen adayların TAMAMI analize alınır (birincil ve yedek ayrımı yapılmaz; sonuçlara bakılarak seçim yapılmaz).
4. Uygun aday sayısı 10'un altında kalırsa çalışma sapma olarak raporlanır; yeni aday eklenmesi gerekirse bu kayda tarihli bir ek yazılır.

## Adaylar (15)
| Ad | UCI id | Hedef | Çıkarılan sızıntı / kimlik sütunları (diğer hedeflere ek olarak) |
|---|---|---|---|
| cervical_cancer | 383 | Biopsy | — (Hinselmann, Schiller, Citology diğer hedeflerdir) |
| thoracic_surgery | 277 | Risk1Yr | — |
| haberman | 43 | survival_status | — |
| vertebral_column | 212 | class (3 sınıf) | — |
| maternal_health | 863 | RiskLevel (3 sınıf) | — |
| early_diabetes | 529 | class | — |
| glioma_grading | 759 | Grade | Project, Case_ID |
| appendicitis | 938 | Diagnosis | US_Number, Diagnosis_Presumptive (Management, Severity diğer hedeflerdir) |
| aids_actg175 | 890 | cid | time (takip süresi), pidnum |
| cirrhosis | 878 | Status (3 sınıf) | N_Days (takip süresi), ID |
| breast_coimbra | 451 | Classification | — |
| retinopathy | 329 | Class | — |
| hcv_egypt | 503 | Baseline histological staging | RNA 12, RNA EOT, RNA EF, Baseline histological Grading |
| bone_marrow | 565 | survival_status | survival_time |
| mi_complications | 579 | ZSN | — (diğer 11 komplikasyon hedefi çıkarılır) |

Hiçbiri ana 19 veri kümesiyle veya 52 OpenML kaynak göreviyle aynı kaynaktan gelmemektedir; satır düzeyindeki örtüşme `check` adımında ayrıca denetlenir.

## Ek 1 (2026-11-15, model çalıştırılmadan önce): sızıntı kuralının uygulanmasında düzeltme
`intake` çıktısı incelendiğinde, kural 2'nin bazı veri kümelerinde eksik uygulandığı görüldü: UCI API'si bazı ikincil hedefleri "öznitelik" olarak etiketlediği için otomatik olarak çıkarılmamışlardı. Aday listesi ve seçim kuralı değişmeden, kural 2 aşağıdaki sütunlara da uygulanmıştır. Bu kararlar yalnızca sütunların anlamına (tanı testi sonucu ya da tedavi/nakil sonrası ölçüm) dayanmaktadır; hiçbir model sonucu görülmemiştir.

| Veri kümesi | Ek çıkarılan sütunlar | Gerekçe |
|---|---|---|
| cervical_cancer | Hinselmann, Schiller, Citology | Biyopsiyle eş zamanlı tanı testlerinin sonuçları (tabloda zaten "diğer hedef" olarak öngörülmüştü) |
| aids_actg175 | cd420, cd820 | 20. hafta CD4/CD8 sayıları: tedavi sonrası ölçüm |
| appendicitis | Length_of_Stay | Hastanede kalış süresi: tanı ve tedavi sonrası bilgi |
| bone_marrow | Relapse, aGvHDIIIIV, IIIV, extcGvHD, ANCrecovery, PLTrecovery, time_to_aGvHD_III_IV | Nakil sonrası gelişen olaylar ve süreleri |
