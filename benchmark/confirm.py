"""Doğrulama çalışması: keşifsel maliyet bulgusunun bağımsız klinik veri kümelerinde, önceden kayıtlı
hipotezlerle sınanması.

Adımlar (sırası önemlidir; yeni veri kümelerine 'lock' adımından önce bakılmaz):
  1. lock     Ön kayıt: hipotezler, analiz planı, kodun ve deneyim tabanının SHA-256 parmak izleri.
  2. intake   Aday veri kümelerini tek tip kurallarla hazırlar (validation_datasets.json'dan).
  3. check    Uygunluk denetimi: boyut, sınıf, ana 19 veri kümesi ve OpenML kaynaklarıyla örtüşme.
  4. (koşu)   python -m benchmark.run --data-dir benchmark_data_validation --out-dir validation_results
  5. analyze  Kilidi doğrular, yalnızca kayıtlı testleri (H13-H15) hesaplar, sapmaları raporlar.

Kullanım:
  python -m benchmark.confirm lock
  python -m benchmark.confirm intake --spec validation_datasets.json
  python -m benchmark.confirm check
  python -m benchmark.confirm analyze
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
PREREG_DIR = "preregistration"
DELTA, ALPHA, PERCENT = 0.01, 0.05, 25
HAND = ["LogisticRegression", "RandomForest", "ExtraTrees", "GradientBoosting"]
MIN_ROWS, MAX_ROWS, MIN_CLASS, MIN_DATASETS = 100, 5000, 10, 10
LOCKED_CODE = ["benchmark/confirm.py", "benchmark/meta_eval.py", "benchmark/portfolio.py", "benchmark/analyze.py",
               "benchmark/tables.py", "benchmark/run.py", "eautomllite/meta.py", "eautomllite/data.py",
               "eautomllite/evaluation.py", "eautomllite/models.py", "eautomllite/preprocessing.py",
               "eautomllite/config.py"]

HYPOTHESES = {
    "H13": ("birincil", f"OpenML deneyimine dayalı meta önerisi (4 aday), %{PERCENT} Scout ile, 12 modelli tam veri "
                        f"taramasına δ = {DELTA} sınırında eşdeğerdir (tek yönlü %95 bootstrap üst sınırı ≤ δ ve "
                        "tek yönlü Wilcoxon, kayıp − δ < 0)."),
    "H14": ("birincil", f"Aynı koşulda (%{PERCENT} Scout) meta önerisinin CPU maliyeti, el ile tanımlı portföyün "
                        "(LR, RF, ET, GB) CPU maliyetinden düşüktür (tek yönlü eşleştirilmiş Wilcoxon, log oran < 0)."),
    "H15": ("ikincil", f"Varsayılan ayarlarla %{PERCENT} Scout (12 model), tam veri taramasına δ = {DELTA} sınırında "
                       "eşdeğerdir (ana bulgunun bağımsız verilerde tekrarı; düzeltmesiz α = 0.05)."),
}
PLAN = {
    "delta": DELTA, "alpha": ALPHA, "percent": PERCENT, "unit": "veri kümesi (tohumlar önce veri kümesi içinde ortalanır)",
    "metric": "f1_weighted (dış test)", "multiplicity": "H13 ve H14 Holm ile düzeltilir; H15 ikincildir",
    "meta": "eautomllite.meta.recommend, temel profil, ilk 3 + keşif, kaynak = yalnız OpenML deneyim tabanı",
    "reference": "12 model, %100 tam veri taraması, seçim kuralı ana deneyle aynı",
    "cost": "seçim aşaması CPU (iç CV + ilk 2 modelin final eğitimi; meta öneri süresi dahil)",
    "datasets": f"{MIN_ROWS}-{MAX_ROWS} satır, en küçük sınıf ≥ {MIN_CLASS}, ana 19 veri kümesi ve OpenML kaynaklarıyla "
                f"örtüşmeyen, sızıntı denetiminden geçen açık klinik sınıflandırma görevleri; en az {MIN_DATASETS} veri kümesi",
    "protocol": "benchmark.run varsayılanları: 5 tohum, %80/%20 dış bölme, 5×5 tabakalı CV, Scout %15-%30",
    "reporting": "Sonuç ne olursa olsun raporlanır; ön kayıttan her sapma gerekçesiyle belirtilir.",
    "descriptive": "El ile portföy (%25, %100), meta önerisi %100, CPU/duvar hızlanmaları, veri kümesi bazında tablolar",
}


# --------------------------------------------------------------------------- yardımcılar
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_dir(path, pattern="*.json"):
    files = sorted(glob.glob(os.path.join(path, pattern)))
    digest = hashlib.sha256()
    for f in files:
        digest.update(os.path.basename(f).encode())
        digest.update(sha256_file(f).encode())
    return digest.hexdigest(), len(files)


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def code_hashes():
    root = project_root()
    return {p: sha256_file(os.path.join(root, p)) for p in LOCKED_CODE if os.path.exists(os.path.join(root, p))}


def load_registry(data_dir):
    with open(os.path.join(data_dir, "registry.json"), encoding="utf-8") as stream:
        return json.load(stream)["datasets"]


# --------------------------------------------------------------------------- 1. lock
def lock(args):
    os.makedirs(args.prereg_dir, exist_ok=True)
    path = os.path.join(args.prereg_dir, "kilit.json")
    if os.path.exists(path) and not args.force:
        raise SystemExit(f"{path} zaten var. Ön kayıt bir kez yapılır; değiştirmek bir sapmadır (--force).")
    if os.path.isdir(args.validation_data) and glob.glob(os.path.join(args.validation_data, "*.csv")):
        print("⚠️  Doğrulama veri klasöründe dosyalar var. Ön kayıt yeni verilere bakılmadan yapılmalıdır.")
    sources_hash, n_sources = sha256_dir(args.sources)
    main_registry = load_registry(args.main_data)
    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "hypotheses": HYPOTHESES, "analysis_plan": PLAN, "code_sha256": code_hashes(),
        "sources": {"path": args.sources, "files": n_sources, "sha256": sources_hash},
        "main_datasets": {n: i["family"] for n, i in main_registry.items()},
        "python": sys.version.split()[0],
    }
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    lock_hash = sha256_file(path)
    lines = ["# Ön kayıt: eAutoMLLite doğrulama çalışması", "",
             f"Tarih (UTC): {payload['created_utc']}  ", f"Kilit dosyası SHA-256: `{lock_hash}`", "",
             "## Amaç",
             "Keşifsel olarak gözlenen bulgunun — OpenML deneyimine dayalı meta önerisinin, alt örneklemli taramada tam "
             "veri taramasına eşdeğer doğrulukla en yüksek maliyet tasarrufunu sağlaması — daha önce kullanılmamış klinik "
             "veri kümelerinde sınanması.", "", "## Hipotezler"]
    for key, (kind, text) in HYPOTHESES.items():
        lines.append(f"- **{key}** ({kind}): {text}")
    lines += ["", "## Analiz planı"] + [f"- **{k}:** {v}" for k, v in PLAN.items()]
    lines += ["", "## Dondurulan bileşenler",
              f"- Deneyim tabanı: {n_sources} OpenML kaynak koşusu, SHA-256 `{sources_hash}`",
              f"- Kod dosyaları: {len(payload['code_sha256'])} dosya (kilit.json içinde parmak izleri)",
              f"- Hariç tutulacak ana veri kümeleri: {len(main_registry)} (ve aynı aileden olanlar)", "",
              "## Taahhüt", "Yeni veri kümeleri bu kayıttan sonra seçilecek ve hazırlanacaktır. Sonuçlar, hipotezler "
              "desteklensin ya da desteklenmesin, bu plana göre raporlanacaktır."]
    with open(os.path.join(args.prereg_dir, "on_kayit.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n🔒 {path} ve on_kayit.md oluşturuldu. on_kayit.md metnini OSF'ye yükleyin veya tarihli e-postayla gönderin.")


def verify(args):
    path = os.path.join(args.prereg_dir, "kilit.json")
    if not os.path.exists(path):
        raise SystemExit("Ön kayıt yok: önce 'lock' çalıştırın.")
    with open(path, encoding="utf-8") as stream:
        locked = json.load(stream)
    deviations = []
    current = code_hashes()
    for file, digest in locked["code_sha256"].items():
        if current.get(file) != digest:
            deviations.append(f"Kod değişti: {file}")
    sources_hash, n = sha256_dir(locked["sources"]["path"] if not args.sources else args.sources)
    if sources_hash != locked["sources"]["sha256"]:
        deviations.append(f"Deneyim tabanı değişti ({n} dosya; kayıttaki {locked['sources']['files']})")
    return locked, sha256_file(path), deviations


# --------------------------------------------------------------------------- 2. intake
def intake(args):
    """spec: {ad: {file, target, family, drop_columns?, sep?, source?, citation?, notes?}}"""
    with open(args.spec, encoding="utf-8") as stream:
        spec = json.load(stream)
    os.makedirs(args.validation_data, exist_ok=True)
    registry, report = {}, []
    for name, info in spec.items():
        frame = pd.read_csv(info["file"], sep=info.get("sep", None), engine="python")
        rows0 = len(frame)
        frame = frame.drop(columns=[c for c in info.get("drop_columns", []) if c in frame.columns])
        frame = frame[frame[info["target"]].notna()]
        dup = int(frame.duplicated().sum())
        frame = frame.drop_duplicates().reset_index(drop=True)
        frame.to_csv(os.path.join(args.validation_data, name + ".csv"), index=False)
        registry[name] = {"target": info["target"], "family": info.get("family", name), "grouped": False,
                          "source": info.get("source", ""), "citation": info.get("citation", "")}
        report.append({"dataset": name, "raw_rows": rows0, "rows": len(frame), "duplicates_removed": dup,
                       "dropped_columns": ", ".join(info.get("drop_columns", [])), "notes": info.get("notes", "")})
    with open(os.path.join(args.validation_data, "registry.json"), "w", encoding="utf-8") as stream:
        json.dump({"datasets": registry, "role": "validation_targets"}, stream, ensure_ascii=False, indent=2)
    pd.DataFrame(report).to_csv(os.path.join(args.validation_data, "hazirlik_raporu.csv"), index=False)
    print(pd.DataFrame(report).to_string(index=False))


# --------------------------------------------------------------------------- 3. check
def row_signatures(frame, target):
    numeric = frame.drop(columns=[target], errors="ignore").select_dtypes("number")
    if numeric.shape[1] < 2:
        return set()
    values = np.round(numeric.to_numpy(dtype=float), 3)
    return {tuple(sorted(v[~np.isnan(v)])) for v in values}


def check(args):
    main_registry = load_registry(args.main_data)
    registry = load_registry(args.validation_data)
    openml_names = set()
    if os.path.exists(os.path.join(args.openml_data, "openml_rapor.csv")):
        openml_names = {str(n).lower() for n in pd.read_csv(os.path.join(args.openml_data, "openml_rapor.csv"))["name"]}
    pools = []
    for data_dir, reg in ((args.main_data, main_registry),
                          (args.openml_data, load_registry(args.openml_data) if os.path.exists(os.path.join(args.openml_data, "registry.json")) else {})):
        for n, i in reg.items():
            p = os.path.join(data_dir, n + ".csv")
            if os.path.exists(p):
                pools.append((n, i["target"], p))
    signatures = {}
    for n, target, p in pools:
        signatures[n] = row_signatures(pd.read_csv(p), target)
    main_families = {i["family"] for i in main_registry.values()}
    rows, ok_count = [], 0
    for name, info in registry.items():
        frame = pd.read_csv(os.path.join(args.validation_data, name + ".csv"))
        counts = frame[info["target"]].value_counts()
        problems = []
        if not MIN_ROWS <= len(frame) <= MAX_ROWS:
            problems.append(f"satır sayısı {len(frame)}")
        if len(counts) < 2 or counts.min() < MIN_CLASS:
            problems.append(f"en küçük sınıf {counts.min() if len(counts) else 0}")
        if info["family"] in main_families or name in main_registry:
            problems.append(f"ana veri kümesiyle aynı aile ({info['family']})")
        token = re.sub(r"[^a-z0-9]", "", name.lower())
        if any(token and token in re.sub(r"[^a-z0-9]", "", o) for o in openml_names):
            problems.append("OpenML kaynak adıyla benzer ad")
        own = row_signatures(frame, info["target"])
        worst = ("", 0.0)
        for other, sig in signatures.items():
            if own and sig:
                share = len(own & sig) / len(own)
                if share > worst[1]:
                    worst = (other, share)
        if worst[1] > 0.2:
            problems.append(f"satır örtüşmesi %{100 * worst[1]:.0f} ({worst[0]})")
        ok = not problems
        ok_count += ok
        rows.append({"dataset": name, "rows": len(frame), "classes": len(counts),
                     "min_class": int(counts.min()) if len(counts) else 0,
                     "max_overlap": f"{100 * worst[1]:.0f}% {worst[0]}".strip(), "uygun": "Evet" if ok else "Hayır",
                     "sorunlar": "; ".join(problems)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.validation_data, "uygunluk_denetimi.csv"), index=False)
    print(out.to_string(index=False))
    print(f"\nUygun veri kümesi: {ok_count} (gereken en az {MIN_DATASETS}).")
    if ok_count < MIN_DATASETS:
        print("⚠️  Uygun veri kümesi sayısı ön kayıttaki alt sınırın altında.")


# --------------------------------------------------------------------------- 5. analyze
def analyze(args):
    from .analyze import experiences, load_runs
    from .meta_eval import _candidates
    from .tables import _stage

    locked, lock_hash, deviations = verify(args)
    targets, sources = load_runs(args.targets), load_runs(args.sources or locked["sources"]["path"])
    eligible = set(load_registry(args.validation_data)) if os.path.exists(os.path.join(args.validation_data, "registry.json")) else None
    if os.path.exists(os.path.join(args.validation_data, "uygunluk_denetimi.csv")):
        audit = pd.read_csv(os.path.join(args.validation_data, "uygunluk_denetimi.csv"))
        eligible = set(audit.loc[audit["uygun"] == "Evet", "dataset"])
    if eligible is not None:
        targets = [r for r in targets if r["dataset"] in eligible]
    source_history = list(experiences(sources, 0, "f1_weighted").values())
    rows = []
    for seed in sorted({r["seed"] for r in targets}):
        exp = experiences(targets, seed, "f1_weighted")
        for run in (r for r in targets if r["seed"] == seed):
            target = exp[run["dataset"]]
            models = list(target["scores"])
            _, plan = _candidates(target, source_history, models)
            stages = {100: pd.DataFrame(run["full"]["cv"])}
            entry = run["fractions"].get(str(PERCENT))
            if entry and entry["feasible"]:
                stages[PERCENT] = pd.DataFrame(entry["cv"])
            conditions = {"Tam tarama (12)": (100, models, 0.0), f"Scout %{PERCENT} (12)": (PERCENT, models, 0.0),
                          f"El ile portföy %{PERCENT}": (PERCENT, [m for m in HAND if m in models], 0.0),
                          "El ile portföy %100": (100, [m for m in HAND if m in models], 0.0),
                          f"Meta (OpenML) %{PERCENT}": (PERCENT, plan["chosen"], plan["seconds"]),
                          "Meta (OpenML) %100": (100, plan["chosen"], plan["seconds"])}
            for name, (percent, candidates, extra) in conditions.items():
                if percent not in stages:
                    continue
                result = _stage(stages[percent], candidates, run["test"], "f1_weighted", extra)
                if result:
                    rows.append({"dataset": run["dataset"], "seed": seed, "condition": name, "f1": result["f1"],
                                 "cpu": result["cpu"], "wall": result["wall"], "memory": result["memory"],
                                 "candidates": "|".join(candidates)})
    data = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    data.to_csv(os.path.join(args.out_dir, "dogrulama_kosu.csv"), index=False)
    per = data.groupby(["condition", "dataset"])[["f1", "cpu", "wall", "memory"]].mean().reset_index()
    per.round(4).to_csv(os.path.join(args.out_dir, "dogrulama_veri_kumesi.csv"), index=False)
    wide = per.pivot(index="dataset", columns="condition")
    ref = wide[("f1", "Tam tarama (12)")]
    rng = np.random.default_rng(2026)

    def noninf(condition):
        loss = (ref - wide[("f1", condition)]).dropna().to_numpy()
        means = loss[rng.integers(0, len(loss), (10000, len(loss)))].mean(axis=1)
        p = stats.wilcoxon(loss - DELTA, alternative="less", zero_method="zsplit").pvalue if np.any(loss - DELTA) else np.nan
        return {"n": len(loss), "loss": loss.mean(), "upper": float(np.percentile(means, 95)), "p": p}

    meta_c, hand_c, scout_c = f"Meta (OpenML) %{PERCENT}", f"El ile portföy %{PERCENT}", f"Scout %{PERCENT} (12)"
    h13 = noninf(meta_c)
    ratio = np.log(wide[("cpu", meta_c)] / wide[("cpu", hand_c)]).dropna()
    h14 = {"n": len(ratio), "median_ratio": float(np.exp(ratio.median())),
           "p": stats.wilcoxon(ratio, alternative="less", zero_method="zsplit").pvalue if np.any(ratio) else np.nan}
    p_raw = np.array([h13["p"], h14["p"]])
    order = np.argsort(p_raw)
    holm, running = np.empty(2), 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (2 - i) * p_raw[idx]))
        holm[idx] = running
    h15 = noninf(scout_c)
    verdict13 = h13["upper"] <= DELTA and holm[0] < ALPHA
    verdict14 = holm[1] < ALPHA
    verdict15 = h15["upper"] <= DELTA and h15["p"] < ALPHA
    n_ds = data["dataset"].nunique()
    descr = per.groupby("condition")[["f1", "cpu", "wall", "memory"]].mean()
    ref_cpu = descr.loc["Tam tarama (12)", "cpu"]
    lines = ["# Doğrulama çalışması sonuçları (ön kayıtlı)", "",
             f"Kilit dosyası SHA-256: `{lock_hash}` (ön kayıt: {locked['created_utc']}).",
             f"Hedef veri kümesi: {n_ds}; koşu: {len(targets)}; δ = {DELTA}.", ""]
    if n_ds < MIN_DATASETS:
        deviations.append(f"Uygun veri kümesi sayısı {n_ds} < {MIN_DATASETS} (ön kayıttaki alt sınır)")
    lines += ["## Birincil hipotezler (Holm)",
              f"- **H13** — Meta (OpenML) %{PERCENT} eşdeğerliği: ortalama kayıp {h13['loss']:.4f}, üst sınır "
              f"{h13['upper']:.4f}, p = {h13['p']:.4f}, Holm p = {holm[0]:.4f} → **{'desteklendi' if verdict13 else 'desteklenmedi'}**.",
              f"- **H14** — Meta (OpenML) / el ile portföy CPU oranı (medyan): {h14['median_ratio']:.2f}, p = {h14['p']:.4f}, "
              f"Holm p = {holm[1]:.4f} → **{'desteklendi' if verdict14 else 'desteklenmedi'}**.", "",
              "## İkincil hipotez",
              f"- **H15** — Scout %{PERCENT} (12) eşdeğerliği: ortalama kayıp {h15['loss']:.4f}, üst sınır {h15['upper']:.4f}, "
              f"p = {h15['p']:.4f} → **{'desteklendi' if verdict15 else 'desteklenmedi'}**.", "",
              "## Betimsel özet (veri kümeleri ortalaması)", "",
              "| Koşul | F1 | CPU (s) | Duvar (s) | Bellek (MB) | CPU hızlanması |", "|---|---|---|---|---|---|"]
    for cond, r in descr.iterrows():
        lines.append(f"| {cond} | {r['f1']:.4f} | {r['cpu']:.1f} | {r['wall']:.1f} | {r['memory']:.2f} | {ref_cpu / r['cpu']:.2f}× |")
    lines += ["", "## Ön kayıttan sapmalar"] + ([f"- {d}" for d in deviations] or ["- Yok."])
    with open(os.path.join(args.out_dir, "dogrulama_rapor.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Ön kayıtlı doğrulama çalışması")
    parser.add_argument("command", choices=["lock", "verify", "intake", "check", "analyze"])
    parser.add_argument("--prereg-dir", default=PREREG_DIR)
    parser.add_argument("--main-data", default="benchmark_data")
    parser.add_argument("--openml-data", default="benchmark_data_openml")
    parser.add_argument("--sources", default="openml_results/raw_f1_weighted")
    parser.add_argument("--validation-data", default="benchmark_data_validation")
    parser.add_argument("--targets", default="validation_results/raw_f1_weighted")
    parser.add_argument("--spec", default="validation_datasets.json")
    parser.add_argument("--out-dir", default="validation_analysis")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.command == "verify":
        locked, lock_hash, deviations = verify(args)
        print(f"Kilit {lock_hash}; sapmalar: {deviations or 'yok'}")
        return
    {"lock": lock, "intake": intake, "check": check, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
