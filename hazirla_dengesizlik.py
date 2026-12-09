# -*- coding: utf-8 -*-
"""Sınıf dengesizliğine duyarlı seçimin ön kayıtlı sınanması: aday veri kümelerini indirir / okur ve önceden yazılmış
dönüşümleri uygular.

ÖN KAYITTAN (python -m benchmark.dengesizlik_onkayit lock) SONRA çalıştırılır. Betik hedef dağılımına bakarak karar
vermez. Analize hangi veri kümelerinin gireceğine `benchmark.dengesizlik_onkayit check` karar verir.

Tüm dönüşümler beyaz listelidir: yalnızca listelenen öznitelikler tutulur, hedefle aynı anda ya da hedeften sonra
oluşan bilgiler (taburculuk, tanı sonrası, doğum sırası vb.) hiç okunmaz. Listedeki bir sütun dosyada yoksa atlanır ve
ekrana yazılır. Hedef sütunu yoksa betik durur; hedef adı yalnızca belgelere bakılarak seçim kaydına yazılır.

Kaynaklar (dosyalar dengesizlik_ham\\ klasörüne konur, otomatik indirme denenir):
  nhamcs_acil      NHAMCS 2022 acil servis kamu kullanım dosyası (CDC/NCHS), Stata
  dogum_erken      ABD doğum kayıtları 2023 (CDC/NCHS NVSS), sabit genişlikli metin (Nat2023us)
  nhis_kah         NHIS 2023 Sample Adult (CDC/NCHS), CSV
  nsduh_depresyon  NSDUH 2023 kamu kullanım dosyası (SAMHSA), sekmeyle ayrılmış metin
  meps_yatis       MEPS 2022 Full Year Consolidated (AHRQ, HC-243), Stata
  vitaldb_yb       VitalDB klinik bilgi tablosu (Seul Ulusal Üniversitesi Hastanesi), CSV
  mimic_acil       (yedek-1, PhysioNet credentialed erişim) MIMIC-IV-ED 2.2 + MIMIC-IV hosp

Kullanım:
  python -m pip install -U certifi
  python hazirla_dengesizlik.py
  python -m benchmark.dengesizlik_onkayit intake
"""
import glob
import gzip
import io
import json
import os
import ssl
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd

try:  # CDC doğum kayıtları zip'i Deflate64 ile sıkıştırılmış; paket kuruluysa zip doğrudan okunur
    import zipfile_deflate64  # noqa: F401
except ImportError:
    pass

RAW = "dengesizlik_ham"
SPEC = "dengesizlik_spec.json"
SAMPLE_SEED = 2026
URLS = {
    "nhamcs": "https://ftp.cdc.gov/pub/health_statistics/nchs/dataset_documentation/NHAMCS/stata/ed2022-stata.zip",
    "natality": "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/DVS/natality/Nat2023us.zip",
    "nhis": "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2023/adult23csv.zip",
    "nsduh": "https://www.samhsa.gov/data/system/files/media-puf-file/nsduh-2023-ds0001-bndl-data-tsv_v2.zip",
    "meps": "https://meps.ahrq.gov/mepsweb/data_files/pufs/h243/h243dta.zip",
    "vitaldb": "https://api.vitaldb.net/cases",
}


def _context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _get(url, timeout=1800):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (eautomllite-dengesizlik/1.0)"})
    try:
        with urllib.request.urlopen(req, context=_context(), timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{url} indirilemedi (HTTP {exc.code}); dosyayı tarayıcıyla indirip {RAW}\\ içine koyun "
                           "(DENGESIZLIK_ONKAYIT_ADIMLAR.md, Adım 2)") from exc


def _local(*patterns):
    for pattern in patterns:
        files = sorted(glob.glob(os.path.join(RAW, pattern)))
        if files:
            return files[0]
    return None


def _download(key, filename):
    """Yerelde yoksa indirir; önce belleğe alır, sonra yazar (yarım dosya kalmasın)."""
    path = os.path.join(RAW, filename)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        data = _get(URLS[key])
        with open(path, "wb") as s:
            s.write(data)
    return path


def _upper(frame):
    frame.columns = [str(c).upper() for c in frame.columns]
    return frame


def _keep(frame, wanted, name):
    present = [c for c in wanted if c in frame.columns]
    missing = [c for c in wanted if c not in frame.columns]
    if missing:
        print(f"  {name}: dosyada olmayan öznitelikler atlandı: {', '.join(missing)}")
    return present


def _from_zip(path, suffixes):
    """Zip içindeki ilk uygun dosyanın baytları ve adı."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(suffixes)]
        if not names:
            raise RuntimeError(f"{os.path.basename(path)} içinde {suffixes} dosyası yok: {z.namelist()[:10]}")
        return z.read(names[0]), names[0]


# ----------------------------------------------------------------------------- NHAMCS 2022 acil servis
NHAMCS_KEEP = ["VMONTH", "VDAYR", "AGE", "RESIDNCE", "SEX", "RACERETH", "ARREMS", "AMBTRANSFER", "PAYTYPER", "TEMPF",
               "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT", "IMMEDR", "PAINSCALE", "SEEN72", "EPISODE", "INJURY72",
               "ETOHAB", "ALZHD", "ASTHMA", "CANCER", "CEBVD", "CKD", "COPD", "CHF", "CAD", "DEPRN", "DIABTYP1",
               "DIABTYP2", "DIABTYP0", "ESRD", "HPE", "EDHIV", "HYPLIPID", "HTN", "OBESITY", "OSA", "OSTPRSIS", "SUBSTAB",
               "NOCHRON", "TOTCHRON", "REGION", "MSA"]


def prep_nhamcs():
    """Hedef: acil servisten bu hastaneye yatış (ADMITHOS = 1). Yalnızca triyaj anında bilinen bilgiler tutulur: ziyaret
    ayı, günü ve saati, yaş, cinsiyet, ırk/etnisite, ikamet, geliş şekli, ödeme, ilk vital bulgular, ağrı, aciliyet
    düzeyi, son 72 saatte başvuru, başvuru nedeni (ilk iki nedenin modül kodu), kronik hastalıklar ve bölge. Bekleme ve
    kalış süresi, tanılar, tetkikler, işlemler, ilaçlar, görülen sağlık çalışanları, triyaj sonrası vitaller ve tüm
    taburculuk değişkenleri okunmaz. Acile ölü gelenler (DOA) ve acilde ölenler (DIEDED) çıkarılır. Negatif kodlar
    (-9 boş, -8 bilinmiyor, -7 uygulanamaz) eksik değerdir."""
    path = _local("ed2022-stata.zip", "ed2022*.dta") or _download("nhamcs", "ed2022-stata.zip")
    if path.lower().endswith(".zip"):
        data, _ = _from_zip(path, (".dta",))
        f = pd.read_stata(io.BytesIO(data), convert_categoricals=False)
    else:
        f = pd.read_stata(path, convert_categoricals=False)
    f = _upper(f)
    if "ADMITHOS" not in f.columns:
        raise RuntimeError("ADMITHOS sütunu yok; hedef adı belgeden seçim kaydına yazılmalı")
    for c in ("DOA", "DIEDED"):
        if c in f.columns:
            f = f[f[c] != 1]
    keep = _keep(f, NHAMCS_KEEP, "nhamcs_acil")
    out = f[keep].apply(pd.to_numeric, errors="coerce")
    out = out.mask(out < 0)
    if "ARRTIME" in f.columns:
        t = pd.to_numeric(f["ARRTIME"], errors="coerce")
        out["GELIS_SAATI"] = (t.where(t >= 0) // 100)
    for i in (1, 2):
        c = f"RFV{i}"
        if c in f.columns:
            code = pd.to_numeric(f[c], errors="coerce")
            out[f"RFV{i}_MODUL"] = np.where(code > 0, "r" + (code // 100).astype("Int64").astype(str), np.nan)
    out["yatis"] = (pd.to_numeric(f["ADMITHOS"], errors="coerce") == 1).astype(int)
    return out.reset_index(drop=True), "yatis", [], "ABD acil servis ziyaretlerinde hastaneye yatış (NHAMCS 2022)"


# ----------------------------------------------------------------------------- Doğum kayıtları 2023 (NVSS)
# Kullanım kılavuzu 2023'teki konumlar (1 tabanlı, uçlar dahil). Yalnızca doğum öncesi bilgiler ve hedef okunur.
NATALITY_FIELDS = {
    "MAGER": (75, 76), "MBSTATE_REC": (84, 84), "RESTATUS": (104, 104), "MRACE6": (107, 107), "MHISP_R": (115, 115),
    "DMAR": (120, 120), "MEDUC": (124, 124), "FAGECOMB": (147, 148), "PRIORLIVE": (171, 172), "PRIORDEAD": (173, 174),
    "PRIORTERM": (175, 176), "TBO_REC": (182, 182), "PRECARE": (224, 225), "WIC": (251, 251), "CIG_0": (253, 254),
    "CIG_1": (255, 256), "M_HT_IN": (280, 281), "BMI": (283, 286), "PWGT_R": (292, 294), "RF_PDIAB": (313, 313),
    "RF_GDIAB": (314, 314), "RF_PHYPE": (315, 315), "RF_GHYPE": (316, 316), "RF_EHYPE": (317, 317),
    "RF_PPTERM": (318, 318), "RF_INFTR": (325, 325), "RF_FEDRG": (326, 326), "RF_ARTEC": (327, 327),
    "RF_CESAR": (331, 331), "RF_CESARN": (332, 333), "IP_GON": (343, 343), "IP_SYPH": (344, 344),
    "IP_CHLAM": (345, 345), "IP_HEPB": (346, 346), "IP_HEPC": (347, 347), "PAY": (435, 435), "DPLURAL": (454, 454),
    "SEX": (475, 475), "OEGEST_COMB": (499, 500), "OEGEST_R3": (503, 503),
}
NATALITY_UNKNOWN = {"MBSTATE_REC": [3], "MHISP_R": [9], "DMAR": [9], "MEDUC": [9], "FAGECOMB": [99], "PRIORLIVE": [99],
                    "PRIORDEAD": [99], "PRIORTERM": [99], "TBO_REC": [9], "PRECARE": [99], "CIG_0": [99], "CIG_1": [99],
                    "M_HT_IN": [99], "BMI": [99.9], "PWGT_R": [999], "RF_CESARN": [99], "PAY": [9], "OEGEST_COMB": [99]}
NATALITY_FLAGS = ["WIC", "RF_PDIAB", "RF_GDIAB", "RF_PHYPE", "RF_GHYPE", "RF_EHYPE", "RF_PPTERM", "RF_INFTR", "RF_FEDRG",
                  "RF_ARTEC", "RF_CESAR", "IP_GON", "IP_SYPH", "IP_CHLAM", "IP_HEPB", "IP_HEPC"]
NATALITY_SAMPLE = 0.06  # 3,6 milyon doğumdan yaklaşık 215.000 kayıtlık sabit rastgele ön örneklem (tohum 2026)


def _natality_lines():
    path = _local("Nat2023*.txt", "nat2023*.txt") or _local("Nat2023us*.zip", "nat2023*.zip") \
        or _download("natality", "Nat2023us.zip")
    if path.lower().endswith(".zip"):
        z = zipfile.ZipFile(path)
        name = next(n for n in z.namelist() if not n.endswith("/"))
        try:
            return io.TextIOWrapper(z.open(name), encoding="latin-1")
        except NotImplementedError as exc:  # Deflate64 (sıkıştırma türü 9)
            raise RuntimeError("Zip Deflate64 ile sıkıştırılmış ve Python açamıyor. Zip'i Windows Gezgini'nde 'Tümünü "
                               f"ayıkla' ya da 7-Zip ile açıp içindeki .txt dosyasını {RAW}\\ içine koyun") from exc
    return open(path, encoding="latin-1")


def prep_natality():
    """Hedef: erken doğum (obstetrik tahminle gebelik haftası < 37). Gebelik haftası bilinmeyenler ve ABD dışında
    yaşayanlar (RESTATUS = 4) çıkarılır. Yalnızca doğum öncesi bilinen bilgiler tutulur: anne yaşı, doğum yeri, ırk,
    Hispanik köken, medeni durum, eğitim, baba yaşı, önceki doğum ve gebelikler, doğum öncesi bakımın başladığı ay,
    WIC, gebelik öncesi ve ilk üç ay sigara, boy, VKİ, gebelik öncesi kilo, risk faktörleri (diyabet, hipertansiyon,
    eklampsi, önceki erken doğum, infertilite tedavisi, önceki sezaryen), gebelikteki enfeksiyonlar, çoğul gebelik,
    bebeğin cinsiyeti ve ödeme kaynağı. Doğum öncesi vizit sayısı, doğumdaki kilo ve kilo alımı, son üç ay sigara ile
    doğum, eylem ve yenidoğan bilgileri gebelik süresine bağlı olduğu için okunmaz. Dosya 3,6 milyon satır olduğundan
    sabit bir rastgele ön örneklem alınır; intake adımı bundan 30.000 satırlık tabakalı örneklem çeker."""
    rng = np.random.default_rng(SAMPLE_SEED)
    rows = []
    with _natality_lines() as stream:
        for line in stream:
            if rng.random() >= NATALITY_SAMPLE:
                continue
            rows.append({k: line[a - 1:b].strip() for k, (a, b) in NATALITY_FIELDS.items()})
    f = pd.DataFrame(rows)
    for c in f.columns:
        if c in NATALITY_FLAGS:
            f[c] = f[c].map({"Y": 1, "N": 0})
        elif c == "SEX":
            f[c] = f[c].map({"M": 1, "F": 0})
        else:
            f[c] = pd.to_numeric(f[c], errors="coerce")
    for c, codes in NATALITY_UNKNOWN.items():
        f.loc[f[c].isin(codes), c] = np.nan
    # Konum denetimi (yalnızca değer aralıkları; hedef ile ilişkiye bakılmaz)
    age_ok = f["MAGER"].between(12, 50).mean()
    known = f["OEGEST_COMB"].notna() & f["OEGEST_R3"].isin([1, 2])
    gest_ok = f.loc[known, "OEGEST_COMB"].between(17, 47).mean()
    agree = ((f.loc[known, "OEGEST_COMB"] < 37) == (f.loc[known, "OEGEST_R3"] == 1)).mean()
    if min(age_ok, gest_ok, agree) < 0.99:
        raise RuntimeError(f"Konum denetimi başarısız (anne yaşı {age_ok:.3f}, gebelik haftası {gest_ok:.3f}, "
                           f"OEGest_R3 uyumu {agree:.3f}); NATALITY_FIELDS konumlarını kılavuzdan doğrulayın")
    f = f[(f["RESTATUS"] != 4) & f["OEGEST_COMB"].notna()].copy()
    f["erken_dogum"] = (f["OEGEST_COMB"] < 37).astype(int)
    f = f.drop(columns=["RESTATUS", "OEGEST_COMB", "OEGEST_R3"])
    return f.reset_index(drop=True), "erken_dogum", [], "ABD doğum kayıtlarında erken doğum (NVSS 2023)"


# ----------------------------------------------------------------------------- NHIS 2023 Sample Adult
NHIS_KEEP = ["AGEP_A", "SEX_A", "HISPALLP_A", "EDUCP_A", "MARITAL_A", "REGION", "URBRRL", "RATCAT_A", "NOTCOV_A",
             "PHSTAT_A", "BMICAT_A", "SMKCIGST_A", "PA18_02R_A", "HYPEV_A", "HYPMED_A", "CHLEV_A", "CHLMED_A", "DIBEV_A",
             "ASEV_A", "COPDEV_A", "CANEV_A", "ARTHEV_A", "KIDWEAKEV_A", "STREV_A", "DEPEV_A", "ANXEV_A"]


def prep_nhis():
    """Hedef: koroner arter hastalığı tanısı (CHDEV_A: 1 evet, 2 hayır; 7, 8, 9 çıkarılır). Öznitelikler demografi,
    gelir, sigorta, genel sağlık, VKİ kategorisi, sigara, fiziksel aktivite ve diğer kronik hastalıklardır. Anjina
    (ANGEV_A), kalp krizi (MIEV_A) ve kalple ilgili diğer sorular koroner hastalığın kendisini içerdiği için okunmaz.
    Eksik değer kodları: tek haneli değişkenlerde 7, 8, 9; iki haneli değişkenlerde 97, 98, 99."""
    path = _local("adult23*.csv") or _local("adult23csv*.zip") or _download("nhis", "adult23csv.zip")
    if path.lower().endswith(".zip"):
        data, _ = _from_zip(path, (".csv",))
        f = pd.read_csv(io.BytesIO(data), low_memory=False)
    else:
        f = pd.read_csv(path, low_memory=False)
    f = _upper(f)
    if "CHDEV_A" not in f.columns:
        raise RuntimeError("CHDEV_A sütunu yok")
    f = f[f["CHDEV_A"].isin([1, 2])].copy()
    keep = _keep(f, NHIS_KEEP, "nhis_kah")
    out = f[keep].apply(pd.to_numeric, errors="coerce")
    for c in keep:
        codes = [97, 98, 99] if out[c].max() >= 90 else [7, 8, 9]
        out.loc[out[c].isin(codes), c] = np.nan
    out["kah"] = (f["CHDEV_A"] == 1).astype(int).to_numpy()
    return out.reset_index(drop=True), "kah", [], "ABD erişkinlerinde koroner arter hastalığı (NHIS 2023)"


# ----------------------------------------------------------------------------- NSDUH 2023
NSDUH_KEEP = ["CATAG6", "IRSEX", "NEWRACE2", "IREDUHIGHST2", "EDUHIGHCAT", "IRMARIT", "INCOME", "IRWRKSTAT", "COUTYP4",
              "IRINSUR4", "HEALTH2", "IRCIGRC", "IRALCRC", "IRMJRC", "IRCOCRC", "IRHERRC", "IRHALLUCREC", "IRMETHAMREC",
              "IRPNRNMREC", "IRTRQNMREC", "IRSTMNMREC", "IRSEDNMREC", "BNGDRKMON", "HVYDRKMON", "CIGDLYMO", "TOBFLAG",
              "MRJFLAG", "ILLFLAG", "ALCFLAG", "PNRNMFLAG"]
NSDUH_MIN_FEATURES = 8


def prep_nsduh():
    """Hedef: erişkinlerde son bir yılda majör depresif dönem (AMDEYR: 1 evet, 2 hayır; ergenler ve eksikler
    çıkarılır). Öznitelikler yalnızca demografi, eğitim, medeni durum, gelir, çalışma, yerleşim, sigorta, genel sağlık
    ve madde kullanımı bilgileridir. Ruh sağlığı modülünün tamamı (depresyon belirtileri, intihar düşüncesi, psikolojik
    sıkıntı ölçeği, ruh sağlığı hizmeti ve tedavisi) hedefi içerdiği ya da hedeften sonra geldiği için okunmaz.
    Dosyada en az 8 öznitelik bulunamazsa betik durur. Negatif ve 85, 94, 97, 98, 99 gibi kodlar eksik değerdir."""
    path = _local("NSDUH_2023*.dta", "nsduh*2023*.dta", "NSDUH_2023*.txt", "NSDUH_2023*.tsv", "nsduh*2023*.tsv",
                  "nsduh*2023*.txt") or _local("nsduh-2023*.zip") or _download("nsduh", "nsduh-2023-tsv.zip")
    source, name = path, path
    if path.lower().endswith(".zip"):
        data, name = _from_zip(path, (".tsv", ".txt", ".tab", ".dta"))
        source = io.BytesIO(data)
    if name.lower().endswith(".dta"):  # Stata sürümü: yalnızca gereken sütunlar okunur (dosya büyük)
        with pd.read_stata(source, iterator=True, convert_categoricals=False) as reader:
            names = list(reader.variable_labels())
        if hasattr(source, "seek"):
            source.seek(0)
        upper = {n.upper(): n for n in names}
        cols = [upper[c] for c in ["AMDEYR"] + NSDUH_KEEP if c in upper]
        f = pd.read_stata(source, columns=cols, convert_categoricals=False)
    else:
        f = pd.read_csv(source, sep="\t", low_memory=False)
    f = _upper(f)
    if "AMDEYR" not in f.columns:
        raise RuntimeError("AMDEYR sütunu yok; hedef adı kod kitabından seçim kaydına yazılmalı")
    f = f[f["AMDEYR"].isin([1, 2])].copy()
    keep = _keep(f, NSDUH_KEEP, "nsduh_depresyon")
    if len(keep) < NSDUH_MIN_FEATURES:
        raise RuntimeError(f"Yalnızca {len(keep)} öznitelik bulundu; ad listesi kod kitabından doğrulanmalı")
    out = f[keep].apply(pd.to_numeric, errors="coerce")
    out = out.mask((out < 0) | out.isin([85, 94, 97, 98, 99, 985, 994, 997, 998, 999]))
    out["depresyon"] = (f["AMDEYR"] == 1).astype(int).to_numpy()
    return out.reset_index(drop=True), "depresyon", [], "ABD erişkinlerinde son bir yılda majör depresif dönem (NSDUH 2023)"


# ----------------------------------------------------------------------------- MEPS 2022
MEPS_KEEP = ["AGE22X", "SEX", "RACETHX", "REGION22", "MARRY31X", "HIDEG", "POVCAT22", "INSCOV22", "RTHLTH31", "MNHLTH31",
             "HIBPDX", "CHDDX", "ANGIDX", "MIDX", "OHRTDX", "STRKDX", "EMPHDX", "CHBRON31", "CHOLDX", "CANCERDX",
             "DIABDX_M18", "ARTHDX", "ASTHDX", "ADLHLP31", "IADLHP31", "WLKLIM31", "ACTLIM31", "COGLIM31"]


def prep_meps():
    """Hedef: 2022 içinde en az bir hastane yatışı (IPDIS22 > 0). 18 yaş ve üzeri, kişi ağırlığı pozitif olanlar.
    Öznitelikler demografi, eğitim, gelir, sigorta, yılın ilk görüşme turunda (31 sonekli) ölçülen genel ve ruhsal
    sağlık ile kısıtlılıklar ve kronik hastalık tanılarıdır. Yatış, acil, ayaktan başvuru ve harcama değişkenleri ile
    yılın sonraki turlarında ölçülen değişkenler okunmaz. Negatif kodlar (-1 uygulanamaz, -7 reddetti, -8 bilinmiyor,
    -15 hesaplanamadı) eksik değerdir."""
    path = _local("h243*.dta") or _local("h243dta*.zip") or _download("meps", "h243dta.zip")
    if path.lower().endswith(".zip"):
        data, _ = _from_zip(path, (".dta",))
        f = pd.read_stata(io.BytesIO(data), convert_categoricals=False)
    else:
        f = pd.read_stata(path, convert_categoricals=False)
    f = _upper(f)
    if "IPDIS22" not in f.columns:
        raise RuntimeError("IPDIS22 sütunu yok")
    if "PERWT22F" in f.columns:
        f = f[f["PERWT22F"] > 0]
    age = "AGE22X" if "AGE22X" in f.columns else "AGE31X"
    f = f[(f[age] >= 18) & (f["IPDIS22"] >= 0)].copy()
    keep = _keep(f, MEPS_KEEP, "meps_yatis")
    out = f[keep].apply(pd.to_numeric, errors="coerce")
    out = out.mask(out < 0)
    out["yatis"] = (f["IPDIS22"] > 0).astype(int).to_numpy()
    return out.reset_index(drop=True), "yatis", [], "ABD erişkinlerinde yıl içinde hastane yatışı (MEPS 2022)"


# ----------------------------------------------------------------------------- VitalDB
VITALDB_KEEP = ["age", "sex", "height", "weight", "bmi", "asa", "emop", "department", "optype", "approach", "position",
                "ane_type", "preop_htn", "preop_dm", "preop_ecg", "preop_pft", "preop_hb", "preop_plt", "preop_pt",
                "preop_aptt", "preop_na", "preop_k", "preop_gluc", "preop_alb", "preop_ast", "preop_alt", "preop_bun",
                "preop_cr", "preop_ph", "preop_hco3", "preop_be", "preop_pao2", "preop_paco2", "preop_sao2", "cormack",
                "airway", "intraop_ebl", "intraop_uo", "intraop_rbc", "intraop_ffp", "intraop_crystalloid",
                "intraop_colloid", "intraop_ppf", "intraop_mdz", "intraop_ftn", "intraop_rocu", "intraop_vecu",
                "intraop_eph", "intraop_phe", "intraop_epi", "intraop_ca"]


def prep_vitaldb():
    """Hedef: ameliyat sonrası yoğun bakıma yatış (los_icu > 0). Öznitelikler ameliyat öncesi bilgiler (demografi, ASA,
    acil ameliyat, bölüm, ameliyat türü ve yaklaşımı, eşlik eden hastalıklar, laboratuvar) ile ameliyat sonunda bilinen
    özetlerdir (anestezi türü, havayolu, kan kaybı, idrar, sıvı ve kan ürünleri, ilaç dozları, ameliyat ve anestezi
    süresi). Kimlik ve zaman sütunları, yatış ve taburculuk, ameliyat sonrası yatış süresi, ölüm, serbest metin tanı ve
    ameliyat adları okunmaz. Hastane içi ölüm (57 olgu, %0.9) en az 100 azınlık ölçütünü karşılamadığı için hedef
    olarak kullanılmaz."""
    path = _local("vitaldb_cases*.csv*", "clinical_data*.csv*", "cases*.csv*")
    if path:
        raw = open(path, "rb").read()
    else:
        raw = _get(URLS["vitaldb"])
        with open(os.path.join(RAW, "vitaldb_cases.csv.gz"), "wb") as s:
            s.write(raw)
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    f = pd.read_csv(io.BytesIO(raw), low_memory=False)
    f.columns = [str(c).strip().lower() for c in f.columns]
    if "los_icu" not in f.columns and "icu_days" in f.columns:  # web API'de aynı alanın adı icu_days
        f = f.rename(columns={"icu_days": "los_icu"})
    if "los_icu" not in f.columns:
        raise RuntimeError(f"Yoğun bakım süresi sütunu yok; 'icu' içeren sütunlar: {[c for c in f.columns if 'icu' in c]}")
    f = f[pd.to_numeric(f["los_icu"], errors="coerce").notna()].copy()
    keep = _keep(f, VITALDB_KEEP, "vitaldb_yb")
    out = f[keep].copy()
    if "age" in out:
        out["age"] = pd.to_numeric(out["age"], errors="coerce")
    for a, b, name in (("opstart", "opend", "ameliyat_dk"), ("anestart", "aneend", "anestezi_dk")):
        if a in f.columns and b in f.columns:
            out[name] = (pd.to_numeric(f[b], errors="coerce") - pd.to_numeric(f[a], errors="coerce")) / 60
    out["yogun_bakim"] = (pd.to_numeric(f["los_icu"], errors="coerce") > 0).astype(int)
    return out.reset_index(drop=True), "yogun_bakim", [], "Cerrahi hastalarında ameliyat sonrası yoğun bakım (VitalDB)"


# ----------------------------------------------------------------------------- MIMIC-IV-ED (yedek-1)
def prep_mimic():
    """Hedef: acil başvurusunu izleyen yatışta hastanede ölüm (admissions.hospital_expire_flag; yatışı olmayan acil
    başvuruları 0). PhysioNet credentialed erişim ve MIMIC-IV-ED ile MIMIC-IV veri kullanım sözleşmeleri gerekir.
    Dosyalar (edstays.csv.gz, triage.csv.gz, patients.csv.gz, admissions.csv.gz) dengesizlik_ham\\mimic\\ altına konur.
    Öznitelikler triyaj anındaki bilgilerdir: yaş, cinsiyet, ırk, geliş şekli, vital bulgular, ağrı, aciliyet düzeyi ve
    şikâyetin ilk sözcüğü. Acil çıkış zamanı, acil sonucu (disposition), tanılar, ilaçlar ve yatış bilgileri okunmaz."""
    folder = os.path.join(RAW, "mimic")
    need = {k: _local(f"mimic/**/{k}.csv*") or next(iter(glob.glob(os.path.join(folder, "**", f"{k}.csv*"),
                                                                    recursive=True)), None)
            for k in ("edstays", "triage", "patients", "admissions")}
    if not all(need.values()):
        raise RuntimeError("MIMIC dosyaları yok (credentialed erişim gerekir; dengesizlik_ham\\mimic\\ altına koyun)")
    ed = pd.read_csv(need["edstays"], usecols=["subject_id", "hadm_id", "stay_id", "gender", "race", "arrival_transport"])
    tri = pd.read_csv(need["triage"])
    pat = pd.read_csv(need["patients"], usecols=["subject_id", "anchor_age"])
    adm = pd.read_csv(need["admissions"], usecols=["hadm_id", "hospital_expire_flag"])
    f = ed.merge(tri, on=["subject_id", "stay_id"], how="inner").merge(pat, on="subject_id", how="left")
    f = f.merge(adm, on="hadm_id", how="left")
    f["olum"] = (f["hospital_expire_flag"] == 1).astype(int)
    f["pain"] = pd.to_numeric(f["pain"], errors="coerce")
    f["sikayet"] = f["chiefcomplaint"].astype(str).str.lower().str.extract(r"([a-z]+)")[0]
    keep = ["anchor_age", "gender", "race", "arrival_transport", "temperature", "heartrate", "resprate", "o2sat", "sbp",
            "dbp", "pain", "acuity", "sikayet", "olum"]
    return f[keep].reset_index(drop=True), "olum", [], "Acil başvurusu sonrası hastanede ölüm (MIMIC-IV-ED)"


CANDIDATES = {  # ad: (hazırlama, rol, kaynak, aile)
    "nhamcs_acil": (prep_nhamcs, "birincil", "NHAMCS 2022 ED (CDC/NCHS)", "nhamcs"),
    "dogum_erken": (prep_natality, "birincil", "NVSS Natality 2023 (CDC/NCHS)", "nvss_natality"),
    "nhis_kah": (prep_nhis, "birincil", "NHIS 2023 Sample Adult (CDC/NCHS)", "nhis"),
    "nsduh_depresyon": (prep_nsduh, "birincil", "NSDUH 2023 PUF (SAMHSA)", "nsduh"),
    "meps_yatis": (prep_meps, "birincil", "MEPS 2022 FYC HC-243 (AHRQ)", "meps"),
    "vitaldb_yb": (prep_vitaldb, "birincil", "VitalDB (Seoul National University Hospital)", "snuh_vitaldb"),
    "mimic_acil": (prep_mimic, "yedek-1", "MIMIC-IV-ED 2.2 + MIMIC-IV (PhysioNet, credentialed)", "mimic_iv"),
}


def main():
    os.makedirs(RAW, exist_ok=True)
    spec, report = {}, []
    for name, (fn, role, source, family) in CANDIDATES.items():
        try:
            frame, target, drop, note = fn()
        except Exception as exc:  # noqa: BLE001
            report.append(f"{name:16s} [{role}] HATA: {type(exc).__name__}: {str(exc)[:220]}")
            continue
        path = os.path.join(RAW, f"{name}.csv")
        frame.to_csv(path, index=False)
        drop = sorted({c for c in drop if c in frame.columns and c != target})
        spec[name] = {"file": path, "target": target, "family": family, "role": role, "drop_columns": drop,
                      "source": source, "notes": f"{note}. Çıkarılan sütunlar: {', '.join(drop) or 'yok'}"}
        report.append(f"{name:16s} [{role}] tamam: {len(frame)} satır, {frame.shape[1]} sütun, hedef '{target}'")
    with open(SPEC, "w", encoding="utf-8") as s:
        json.dump(spec, s, ensure_ascii=False, indent=2)
    print("\n".join(report))
    print(f"\n{len(spec)} aday {SPEC} dosyasına yazıldı. Sonraki adım: python -m benchmark.dengesizlik_onkayit intake")


if __name__ == "__main__":
    main()
