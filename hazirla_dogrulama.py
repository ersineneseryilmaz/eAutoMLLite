# -*- coding: utf-8 -*-
"""Bağımsız doğrulama çalışması için aday veri kümelerini UCI'den indirir ve
`validation_datasets.json` dosyasını üretir.

Ön kayıttan (benchmark.confirm lock, 2026-11-15 14:36 UTC) SONRA çalıştırılır.
Bu betik veriye bakıp seçim yapmaz: listedeki her aday aynı kurallarla indirilir;
analize hangilerinin gireceğine yalnızca `benchmark.confirm check` karar verir.

Sızıntı kuralları (her veri kümesi için aynı):
  * UCI'nin "hedef" olarak işaretlediği diğer tüm sütunlar çıkarılır (ör. rahim ağzı kanserinde
    Hinselmann, Schiller, Citology; apandisitte Management, Severity).
  * Sonuç zamanını veya tedavi sonrası bilgiyi taşıyan sütunlar çıkarılır (aşağıda `leak`).
  * Kimlik sütunları çıkarılır.

Kullanım (proje klasöründe):
  python -m pip install -U certifi
  python hazirla_dogrulama.py
  python -m benchmark.confirm intake --spec validation_datasets.json
  python -m benchmark.confirm check
"""
import json
import os
import sys

OUT_DIR = "dogrulama_ham"

# ad: (UCI id, tercih edilen hedef(ler) sırayla, ek sızıntı/kimlik sütunları, açıklama)
CANDIDATES = {
    # --- birincil adaylar (12)
    "cervical_cancer":   (383, ["Biopsy"], ["Hinselmann", "Schiller", "Citology"], "Rahim ağzı kanseri risk faktörleri; hedef biyopsi sonucu"),
    "thoracic_surgery":  (277, ["Risk1Yr", "Risk1Y"], [], "Akciğer kanseri cerrahisi sonrası 1 yıllık sağkalım"),
    "haberman":          (43, ["survival_status", "Survival_status", "class"], [], "Meme kanseri cerrahisi sonrası 5 yıllık sağkalım"),
    "vertebral_column":  (212, ["class", "Class"], [], "Ortopedik hasta sınıflaması (3 sınıf)"),
    "maternal_health":   (863, ["RiskLevel"], [], "Gebelikte maternal sağlık riski (3 sınıf)"),
    "early_diabetes":    (529, ["class", "Class"], [], "Erken evre diyabet riski anketi (Pima'dan farklı kaynak)"),
    "glioma_grading":    (759, ["Grade"], ["Project", "Case_ID"], "Glioma derecelendirme (LGG/GBM), klinik ve mutasyon"),
    "appendicitis":      (938, ["Diagnosis"], ["US_Number", "Diagnosis_Presumptive", "Length_of_Stay"], "Çocuk apandisiti tanısı"),
    "aids_actg175":      (890, ["cid"], ["time", "pidnum", "cd420", "cd820"], "AIDS klinik çalışması: olay (cid); takip süresi çıkarılır"),
    "cirrhosis":         (878, ["Status"], ["N_Days", "ID"], "Siroz hastalarında sağkalım durumu; takip süresi çıkarılır"),
    "breast_coimbra":    (451, ["Classification"], [], "Kan analizleriyle meme kanseri (Coimbra; WDBC'den farklı)"),
    "retinopathy":       (329, ["Class", "class"], [], "Diyabetik retinopati (Debrecen), görüntü öznitelikleri"),
    # --- yedek adaylar (3)
    "hcv_egypt":         (503, ["Baselinehistological staging", "Baseline histological staging"],
                          ["RNA 12", "RNA EOT", "RNA EF", "Baseline histological Grading"],
                          "Mısırlı HCV hastalarında histolojik evre; tedavi sonrası RNA ölçümleri çıkarılır"),
    "bone_marrow":       (565, ["survival_status"], ["survival_time", "Relapse", "aGvHDIIIIV", "IIIV", "extcGvHD", "ANCrecovery", "PLTrecovery",
                           "time_to_aGvHD_III_IV"], "Çocuk kemik iliği nakli sonrası sağkalım"),
    "mi_complications":  (579, ["ZSN"], [], "Miyokard enfarktüsü komplikasyonları; hedef kronik kalp yetmezliği"),
}


API = "https://archive.ics.uci.edu/api/dataset?id={}"


def _context():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _get(url, timeout=60):
    import urllib.request
    request = urllib.request.Request(url, headers={"User-Agent": "eautomllite-dogrulama/1.0"})
    with urllib.request.urlopen(request, context=_context(), timeout=timeout) as response:
        return response.read()


def fetch(uci_id):
    """UCI API'sinden üst veri ve veri dosyası (CSV) — sertifikalar certifi ile doğrulanır.

    ucimlrepo, CSV'yi pandas ile doğrudan okur; Windows'ta bu adım sertifika hatası verebildiği
    için dosya burada certifi bağlamıyla indirilir.
    """
    import io
    import pandas as pd
    meta = json.loads(_get(API.format(uci_id)).decode("utf-8"))
    data = meta.get("data", meta)
    url = data.get("data_url")
    if not url:
        raise RuntimeError("API veri dosyası adresi vermedi (data_url yok)")
    frame = pd.read_csv(io.BytesIO(_get(url)))
    variables = data.get("variables") or []
    targets = [v["name"] for v in variables if str(v.get("role", "")).lower() == "target"]
    ids = [v["name"] for v in variables if str(v.get("role", "")).lower() == "id"]
    citation = (data.get("intro_paper") or {}).get("citation") if isinstance(data.get("intro_paper"), dict) else None
    return frame, targets, ids, {"name": data.get("name", ""), "repository_url": data.get("repository_url", ""),
                                 "citation": citation or data.get("name", "")}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    spec, report = {}, []
    for name, (uci_id, wanted, leak, note) in CANDIDATES.items():
        try:
            frame, targets, ids, meta = fetch(uci_id)
        except Exception as exc:  # noqa: BLE001
            report.append(f"{name:18s} HATA: indirilemedi ({type(exc).__name__}: {str(exc)[:200]})")
            continue
        target = next((t for t in wanted if t in frame.columns), None)
        if target is None:
            report.append(f"{name:18s} HATA: hedef bulunamadı. UCI hedefleri: {targets}; sütunlar: {list(frame.columns)[:40]}")
            continue
        drop = sorted({c for c in targets + leak + ids if c in frame.columns and c != target})
        path = os.path.join(OUT_DIR, f"{name}.csv")
        frame.to_csv(path, index=False)
        spec[name] = {
            "file": path, "target": target, "family": name, "drop_columns": drop,
            "source": f"UCI Machine Learning Repository, id {uci_id}: {meta['repository_url']}",
            "citation": meta["citation"],
            "notes": f"{note}. Çıkarılan sütunlar (diğer hedefler, sızıntı, kimlik): {', '.join(drop) or 'yok'}",
        }
        counts = frame[target].value_counts()
        report.append(f"{name:18s} tamam: {len(frame)} satır, hedef '{target}' ({len(counts)} sınıf, en küçük {counts.min()}), "
                      f"çıkarılan {len(drop)} sütun")
    with open("validation_datasets.json", "w", encoding="utf-8") as stream:
        json.dump(spec, stream, ensure_ascii=False, indent=2)
    print("\n".join(report))
    print(f"\n{len(spec)} aday validation_datasets.json dosyasına yazıldı.")
    if len(spec) < len(CANDIDATES):
        print("İndirilemeyenler için önce şunu deneyin: python -m pip install -U certifi  (ve betiği yeniden çalıştırın)")


if __name__ == "__main__":
    main()
