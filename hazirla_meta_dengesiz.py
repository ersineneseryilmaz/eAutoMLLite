# -*- coding: utf-8 -*-
"""Meta önerisinin büyük ve dengesiz veride sınanması: aday veri kümelerini indirir / okur ve önceden yazılmış
dönüşümleri uygular.

ÖN KAYITTAN (python -m benchmark.meta_dengesiz lock) SONRA çalıştırılır. Betik hedef dağılımına bakarak karar vermez.
Analize hangi veri kümelerinin gireceğine `benchmark.meta_dengesiz check` karar verir.

Kaynaklar (dosyalar meta_ham\\ klasörüne konur, otomatik indirme denenir):
  sepsis_a, sepsis_b  PhysioNet/CinC Challenge 2019 (Reyna vd., 2020), training_setA ve training_setB (.psv)
  nhanes_diyabet      NHANES 2017–Mart 2020 pandemi öncesi dosyaları (CDC/NCHS), .xpt
  cin_diyabet         Dryad doi:10.5061/dryad.ft8750v (Chen vd., 2018) -> RC Health Care Data-20180820.xlsx
  hcpa_postop         Zenodo 19091303 (Hospital de Clínicas de Porto Alegre) -> dataset.csv
  sparcs_ny           New York SPARCS de-identified inpatient discharges 2019 (health.data.ny.gov) -> sparcs_2019.csv
  sivep_srag          Brezilya SIVEP-Gripe SRAG 2023 (OpenDataSUS) -> INFLUD23*.csv
  cerner_sepsis       (yedek) Zenodo 5001844 (Amland & Sutariya, 2019) -> Dryad_data_1508.xlsx

Kullanım:
  python -m pip install -U certifi openpyxl
  python hazirla_meta_dengesiz.py
  python -m benchmark.meta_dengesiz intake
"""
import glob
import io
import json
import os
import re
import ssl
import urllib.request
import zipfile

import numpy as np
import pandas as pd

RAW = "meta_ham"
SPEC = "meta_dengesiz_spec.json"
PHYSIONET_ZIP = "https://archive.physionet.org/users/shared/challenge-2019/{}.zip"  # training_setA.zip, training_setB.zip
NHANES_URLS = ["https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{}.xpt",
               "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/{}.XPT"]
HCPA_URL = "https://zenodo.org/records/19091303/files/dataset.csv?download=1"
CERNER_URL = "https://zenodo.org/records/5001844/files/Dryad_data_1508.xlsx?download=1"


def _context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _get(url, timeout=600):
    req = urllib.request.Request(url, headers={"User-Agent": "eautomllite-meta-dengesiz/1.0"})
    with urllib.request.urlopen(req, context=_context(), timeout=timeout) as r:
        return r.read()


def _local(pattern):
    files = sorted(glob.glob(os.path.join(RAW, pattern)))
    return files[0] if files else None


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _token(name, tokens):
    """Sütun adı bu sözcüklerden birini ayrı bir parça olarak içeriyor mu (ör. 'data_cirurgia', 'patient id')."""
    parts = re.split(r"[^a-z0-9]+", str(name).lower())
    return any(t in parts for t in tokens)


def _find(frame, *keys):
    """Adı verilen anahtar sözcükleri (normalize edilmiş) içeren ilk sütun."""
    for k in keys:
        for c in frame.columns:
            if _norm(k) in _norm(c):
                return c
    return None


# ----------------------------------------------------------------------------- PhysioNet 2019
SEPSIS_VARS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2", "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2",
               "SaO2", "AST", "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose",
               "Lactate", "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT",
               "WBC", "Fibrinogen", "Platelets"]
WINDOW_H = 6


def _physionet_files(set_name):
    folder = os.path.join(RAW, "physionet2019")
    files = glob.glob(os.path.join(folder, "**", set_name, "*.psv"), recursive=True) or \
        glob.glob(os.path.join(folder, set_name, "**", "*.psv"), recursive=True)
    if files:
        return files
    os.makedirs(folder, exist_ok=True)
    zpath = _local(f"{set_name}.zip") or os.path.join(folder, f"{set_name}.zip")
    if not os.path.exists(zpath) or os.path.getsize(zpath) == 0:
        data = _get(PHYSIONET_ZIP.format(set_name), timeout=1800)  # önce indir, sonra yaz (yarım dosya kalmasın)
        with open(zpath, "wb") as s:
            s.write(data)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(os.path.join(folder, set_name) if not any(n.startswith(set_name) for n in z.namelist()) else folder)
    return glob.glob(os.path.join(folder, "**", set_name, "*.psv"), recursive=True) or \
        glob.glob(os.path.join(folder, set_name, "**", "*.psv"), recursive=True)


def prep_sepsis(set_name):
    """Hasta düzeyi: yoğun bakımın ilk 6 saatindeki ölçümlerden değişken başına ortalama, en küçük, en büyük, son değer
    ve ölçüm sayısı, ayrıca yaş, cinsiyet, birim ve hastane yatışından yoğun bakıma geçen süre. Hedef: yatışın herhangi bir
    anında sepsis etiketi. İlk 6 saatte etiketi 1 olan hastalar (başlangıçta sepsis) dışlanır. Etiket 6 saat önden
    kaydırılmış olduğu için bu kural pencere içinde sepsis başlangıcı olan hastaları çıkarır."""
    files = _physionet_files(set_name)
    if not files:
        raise RuntimeError(f"{set_name} dosyaları bulunamadı (meta_ham\\physionet2019 altına zip açın)")
    rows = []
    for path in files:
        ts = pd.read_csv(path, sep="|")
        win = ts[ts["ICULOS"] <= WINDOW_H]
        if win.empty or win["SepsisLabel"].max() == 1:
            continue
        rec = {"Age": win["Age"].iloc[0], "Gender": win["Gender"].iloc[0], "Unit1": win["Unit1"].iloc[0],
               "Unit2": win["Unit2"].iloc[0], "HospAdmTime": win["HospAdmTime"].iloc[0], "sepsis": int(ts["SepsisLabel"].max())}
        for v in SEPSIS_VARS:
            x = win[v].dropna()
            rec.update({f"{v}_mean": x.mean() if len(x) else np.nan, f"{v}_min": x.min() if len(x) else np.nan,
                        f"{v}_max": x.max() if len(x) else np.nan, f"{v}_last": x.iloc[-1] if len(x) else np.nan,
                        f"{v}_n": len(x)})
        rows.append(rec)
    return pd.DataFrame(rows), "sepsis", [], f"Yoğun bakımda sepsis gelişimi ({set_name}, ilk {WINDOW_H} saat)"


# ----------------------------------------------------------------------------- NHANES
NHANES_FILES = {"P_DEMO": ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "INDFMPIR", "DMDEDUC2"],
                "P_BMX": ["SEQN", "BMXBMI", "BMXWAIST", "BMXHT", "BMXWT"],
                "P_BPXO": ["SEQN", "BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3", "BPXOPLS1"],
                "P_TCHOL": ["SEQN", "LBXTC"], "P_HDL": ["SEQN", "LBDHDD"],
                "P_BIOPRO": ["SEQN", "LBXSCR", "LBXSATSI", "LBXSASSI", "LBXSUA", "LBXSTR", "LBXSAL"],
                "P_SMQ": ["SEQN", "SMQ020"], "P_ALB_CR": ["SEQN", "URDACT"],
                "P_GHB": ["SEQN", "LBXGH"], "P_DIQ": ["SEQN", "DIQ010"]}


def _xpt(name):
    local = _local(f"{name}.xpt") or _local(f"{name}.XPT")
    if local:
        return pd.read_sas(local, format="xport")
    last = None
    for pattern in NHANES_URLS:
        try:
            return pd.read_sas(io.BytesIO(_get(pattern.format(name))), format="xport")
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(f"{name} indirilemedi ({type(last).__name__}); dosyayı meta_ham\\{name}.xpt olarak koyun")


def prep_nhanes():
    """Hedef: diyabet (hekim tanısı DIQ010 = 1 ya da HbA1c ≥ %6.5). 20 yaş ve üzeri. HbA1c, tanı ve ilaç soruları
    öznitelik olarak kullanılmaz. Kan basıncı üç ölçümün ortalamasıdır."""
    frame = None
    for name, cols in NHANES_FILES.items():
        part = _xpt(name)
        part = part[[c for c in cols if c in part.columns]]
        frame = part if frame is None else frame.merge(part, on="SEQN", how="left")
    frame = frame[frame["RIDAGEYR"] >= 20]
    dx = frame["DIQ010"] == 1
    a1c = frame["LBXGH"] >= 6.5
    known = frame["DIQ010"].isin([1, 2, 3]) | frame["LBXGH"].notna()
    frame = frame[known].copy()
    frame["diyabet"] = (dx[known] | a1c[known]).astype(int)
    for kind in ("SY", "DI"):
        cols = [c for c in frame.columns if c.startswith(f"BPXO{kind}")]
        frame[f"BPXO{kind}_ort"] = frame[cols].mean(axis=1)
        frame = frame.drop(columns=cols)
    frame.loc[frame["SMQ020"].isin([7, 9]), "SMQ020"] = np.nan
    frame.loc[frame["DMDEDUC2"].isin([7, 9]), "DMDEDUC2"] = np.nan
    return frame, "diyabet", ["SEQN", "LBXGH", "DIQ010"], "NHANES 2017–2020 erişkinlerde diyabet"


# ----------------------------------------------------------------------------- Çin sağlık taraması (Chen vd., 2018)
def prep_cin():
    """Hedef: izlemde diyabet (veri setindeki 'censor of diabetes at followup'). İzlem süresi, son ziyaret FPG'si ve
    izlemde tanı sütunları çıkarılır. Başlangıç ölçümleri (FPG dahil) öznitelik olarak kalır."""
    path = _local("RC*Health*Care*.xlsx") or _local("*ft8750v*.xlsx")
    if not path:
        raise RuntimeError("RC Health Care Data-20180820.xlsx bulunamadı (Dryad'dan indirip meta_ham\\ içine koyun)")
    f = pd.read_excel(path)
    target = _find(f, "censor of diabetes")
    if target is None:
        raise RuntimeError("Hedef sütunu ('censor of diabetes at followup') bulunamadı")
    drop = [c for c in f.columns if any(k in _norm(c) for k in ("finalvisit", "yearoffollowup", "diagnosedduring", "followupyear"))]
    drop += [c for c in f.columns if _norm(c) in ("id", "no", "number")]
    return f, target, drop, "Çin sağlık taraması kohortunda izlemde diyabet"


# ----------------------------------------------------------------------------- HCPA postoperatif ölüm
def prep_hcpa():
    """Hedef: hastane içi 30 günlük postoperatif ölüm. Hedef sütunu adında 'obito', 'death' veya 'mort' geçen tek
    sütundur. Birden fazla ya da hiç bulunmazsa betik durur ve hedef adı yalnızca sütun adı ile R kodu (R_CODE.txt)
    okunarak seçim kaydına yazılır. Tarih, süre ve kimlik sütunları çıkarılır."""
    path = _local("dataset*.csv") or os.path.join(RAW, "dataset.csv")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        data = _get(HCPA_URL, timeout=1800)  # önce indir, sonra yaz
        with open(path, "wb") as s:
            s.write(data)
    f = pd.read_csv(path, sep=None, engine="python")
    cands = [c for c in f.columns if any(k in _norm(c) for k in ("obito", "death", "mort"))]
    if len(cands) != 1:
        raise RuntimeError(f"Hedef sütunu belirsiz: {cands}. Seçim kaydına ad yazılmalı (değerlere bakmadan).")
    drop = [c for c in f.columns if c != cands[0] and _token(c, ("id", "data", "date", "dt"))]
    # 20.11.2026 eki: kaynak çalışmanın kendi modelinin hedef için ürettiği tahminler (ör. xgboost_preds) öznitelik olamaz
    drop += [c for c in f.columns if c != cands[0] and c not in drop
             and _token(c, ("pred", "preds", "prediction", "predicted", "prob", "probability", "tiles", "bootstrap"))]
    print(f"  hcpa_postop sütunları: {[c for c in f.columns if c not in drop]}")
    return f, cands[0], drop, "Cerrahi hastalarında hastane içi 30 günlük ölüm (Porto Alegre)"


# ----------------------------------------------------------------------------- SPARCS
SPARCS_KEEP = ["Age Group", "Gender", "Race", "Ethnicity", "Type of Admission", "Emergency Department Indicator",
               "Payment Typology 1", "Health Service Area", "CCS Diagnosis Code", "CCSR Diagnosis Code",
               "CCS Procedure Code", "CCSR Procedure Code", "APR DRG Code", "APR MDC Code", "APR Medical Surgical Description"]


def prep_sparcs():
    """Hedef: hastanede ölüm (Patient Disposition = Expired). Yalnızca kabul anında ya da kodlamada bilinen alanlar
    tutulur. Yatış süresi, ücret ve maliyet, APR ölüm riski ve hastalık şiddeti (taburculuktaki tüm tanılardan
    hesaplanır), tesis adları ve açıklama sütunları çıkarılır."""
    path = _local("sparcs*.csv") or _local("Hospital_Inpatient_Discharges*.csv")
    if not path:
        raise RuntimeError("SPARCS 2019 CSV bulunamadı (health.data.ny.gov'dan indirip meta_ham\\sparcs_2019.csv yapın)")
    f = pd.read_csv(path, low_memory=False)
    disp = _find(f, "Patient Disposition")
    f["olum"] = (f[disp].astype(str).str.strip().str.lower() == "expired").astype(int)
    keep = [c for c in SPARCS_KEEP if c in f.columns]
    return f[keep + ["olum"]], "olum", [], "New York yatışlarında hastanede ölüm (SPARCS 2019)"


# ----------------------------------------------------------------------------- SIVEP-Gripe
SIVEP_KEEP = ["CS_SEXO", "NU_IDADE_N", "TP_IDADE", "CS_GESTANT", "CS_RACA", "CS_ESCOL_N", "CS_ZONA", "SG_UF_NOT",
              "NOSOCOMIAL", "FEBRE", "TOSSE", "GARGANTA", "DISPNEIA", "DESC_RESP", "SATURACAO", "DIARREIA", "VOMITO",
              "DOR_ABD", "FADIGA", "PERD_OLFT", "PERD_PALA", "PUERPERA", "FATOR_RISC", "CARDIOPATI", "HEMATOLOGI",
              "SIND_DOWN", "HEPATICA", "ASMA", "DIABETES", "NEUROLOGIC", "PNEUMOPATI", "IMUNODEPRE", "RENAL", "OBESIDADE",
              "VACINA", "VACINA_COV"]


def prep_sivep():
    """Hedef: hastaneye yatırılan SRAG olgularında ölüm (EVOLUCAO 2 veya 3 = 1, 1 = 0, diğerleri çıkarılır). Yalnızca
    başvuru anındaki demografi, belirti ve eşlik eden hastalıklar tutulur. Yoğun bakım, solunum desteği, görüntüleme,
    laboratuvar, son sınıflandırma ve tüm tarih sütunları çıkarılır. 9 = bilinmiyor eksik değerdir."""
    path = _local("INFLUD23*.csv") or _local("*srag*2023*.csv")
    if not path:
        raise RuntimeError("SIVEP-Gripe 2023 CSV bulunamadı (OpenDataSUS'tan indirip meta_ham\\ içine koyun)")
    f = pd.read_csv(path, sep=";", low_memory=False, encoding="latin-1")
    if "HOSPITAL" in f:
        f = f[f["HOSPITAL"] == 1]
    f = f[f["EVOLUCAO"].isin([1, 2, 3])].copy()
    f["olum"] = f["EVOLUCAO"].isin([2, 3]).astype(int)
    keep = [c for c in SIVEP_KEEP if c in f.columns]
    out = f[keep + ["olum"]].copy()
    for c in keep:
        if c not in ("NU_IDADE_N", "TP_IDADE", "SG_UF_NOT"):
            out.loc[out[c] == 9, c] = np.nan
    return out, "olum", [], "Brezilya'da hastaneye yatırılan SRAG olgularında ölüm (2023)"


# ----------------------------------------------------------------------------- Cerner sepsis (yedek)
def prep_cerner():
    path = _local("Dryad_data_1508*.xlsx") or os.path.join(RAW, "Dryad_data_1508.xlsx")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        data = _get(CERNER_URL, timeout=1800)  # önce indir, sonra yaz
        with open(path, "wb") as s:
            s.write(data)
    f = pd.read_excel(path)
    cands = [c for c in f.columns if any(k in _norm(c) for k in ("mortal", "death", "expired", "died"))]
    if len(cands) != 1:
        raise RuntimeError(f"Hedef sütunu belirsiz: {cands}. Sütun adları: {list(f.columns)}")
    drop = [c for c in f.columns if c != cands[0] and (_token(c, ("id", "date", "los")) or "lengthofstay" in _norm(c))]
    return f, cands[0], drop, "Sepsis gözetimi kohortunda ölüm (Cerner)"


CANDIDATES = {  # ad: (hazırlama, rol, kaynak, aile)
    "sepsis_a": (lambda: prep_sepsis("training_setA"), "birincil", "PhysioNet challenge-2019 set A", "physionet2019_a"),
    "sepsis_b": (lambda: prep_sepsis("training_setB"), "birincil", "PhysioNet challenge-2019 set B", "physionet2019_b"),
    "nhanes_diyabet": (prep_nhanes, "birincil", "NHANES 2017–Mart 2020 (CDC/NCHS)", "nhanes"),
    "cin_diyabet": (prep_cin, "birincil", "Dryad doi:10.5061/dryad.ft8750v", "rich_healthcare_china"),
    "hcpa_postop": (prep_hcpa, "birincil", "Zenodo 19091303", "hcpa_postop"),
    "sparcs_ny": (prep_sparcs, "birincil", "New York SPARCS 2019", "sparcs_ny"),
    "sivep_srag": (prep_sivep, "birincil", "OpenDataSUS SIVEP-Gripe 2023", "sivep_brazil"),
    "cerner_sepsis": (prep_cerner, "yedek-1", "Zenodo 5001844", "cerner_sepsis"),
}


def main():
    os.makedirs(RAW, exist_ok=True)
    spec, report = {}, []
    for name, (fn, role, source, family) in CANDIDATES.items():
        try:
            frame, target, drop, note = fn()
        except Exception as exc:  # noqa: BLE001
            report.append(f"{name:15s} [{role}] HATA: {type(exc).__name__}: {str(exc)[:220]}")
            continue
        path = os.path.join(RAW, f"{name}.csv")
        frame.to_csv(path, index=False)
        drop = sorted({c for c in drop if c in frame.columns and c != target})
        spec[name] = {"file": path, "target": target, "family": family, "role": role, "drop_columns": drop,
                      "source": source, "notes": f"{note}. Çıkarılan sütunlar: {', '.join(drop) or 'yok'}"}
        report.append(f"{name:15s} [{role}] tamam: {len(frame)} satır, {frame.shape[1]} sütun, hedef '{target}', "
                      f"çıkarılan {len(drop)} sütun")
    with open(SPEC, "w", encoding="utf-8") as s:
        json.dump(spec, s, ensure_ascii=False, indent=2)
    print("\n".join(report))
    print(f"\n{len(spec)} aday {SPEC} dosyasına yazıldı. Sonraki adım: python -m benchmark.meta_dengesiz intake")


if __name__ == "__main__":
    main()
