import json
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

from test_imbalance import imbalanced

warnings.filterwarnings("ignore")


def test_hypothesis_rules_on_fixed_table():
    from benchmark import dengesizlik_onkayit as o
    rows = []
    for i in range(8):
        base = 0.60 + 0.01 * i
        for variant, condition, macro, weighted, brier in [
            ("Mevcut", o.FULL, base, 0.80, 0.10), ("Eşik", o.FULL, base + 0.03, 0.81, 0.09),
            ("Eşik", o.HAND25, base + 0.028, 0.81, 0.09), ("Eşik", o.HAND100, base + 0.03, 0.81, 0.09)]:
            rows.append({"dataset": f"d{i}", "variant": variant, "condition": condition, "f1_macro": macro,
                         "f1_weighted": weighted, "Brier": brier})
    res = o.hypotheses(pd.DataFrame(rows))
    assert res["H43"]["karar"] == "Desteklendi" and res["H43"]["stat"] > 0.029
    assert res["H44"]["karar"] == "Desteklendi"
    assert res["H45"]["karar"] == "Desteklendi" and res["H45"]["stat"] < 0
    assert res["H46"]["karar"] == "Desteklendi" and res["H47"]["karar"] == "Desteklendi"
    assert res["H48"]["karar"] == "Desteklendi"
    # tutarsız işaret: üstünlük desteklenmez
    flipped = pd.DataFrame(rows)
    flipped.loc[(flipped.variant == "Eşik") & (flipped.dataset == "d0"), "f1_macro"] -= 0.2
    assert o.hypotheses(flipped)["H43"]["karar"] == "Desteklenmedi"


def test_preregistration_pipeline_on_synthetic_data(tmp_path, monkeypatch):
    from benchmark import dengesizlik as d
    from benchmark import dengesizlik_onkayit as o
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(o, "MIN_ROWS", 100)
    monkeypatch.setattr(o, "MIN_MINORITY", 50)
    raw = tmp_path / "ham"
    raw.mkdir()
    spec = {}
    for i, name in enumerate(["aday_a", "aday_b", "aday_c"]):
        frame = imbalanced(n=600, share=0.12, seed=40 + i)
        frame["kimlik"] = np.arange(len(frame))
        frame.to_csv(raw / f"{name}.csv", index=False)
        spec[name] = {"file": str(raw / f"{name}.csv"), "target": "target", "family": name, "role": "birincil",
                      "drop_columns": ["kimlik"], "source": "sentetik", "notes": ""}
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    args = SimpleNamespace(prereg_dir=str(tmp_path / "prereg"), data_dir=str(tmp_path / "veri"), spec=str(tmp_path / "spec.json"),
                           main_data="yok", validation_data="yok", openml_data="yok", big_data="yok", meta_data="yok",
                           sources="yok", big_sources="yok", targets=str(tmp_path / "sonuc"), out_dir=str(tmp_path / "analiz"),
                           force=False)
    o.lock(args)
    locked = json.loads((tmp_path / "prereg" / "kilit.json").read_text(encoding="utf-8"))
    assert set(locked["hypotheses"]) == {"H43", "H44", "H45", "H46", "H47", "H48"}
    assert "eautomllite/imbalance.py" in locked["code_sha256"]
    o.intake(args)
    o.check(args)
    reg = json.loads((tmp_path / "veri" / "registry.json").read_text(encoding="utf-8"))
    assert reg["analysis_set"] == ["aday_a", "aday_b", "aday_c"]
    run_args = SimpleNamespace(data_dirs=[args.data_dir], datasets=None, all_datasets=False, seeds=[0, 1],
                               models=["LogisticRegression", "GaussianNB", "DecisionTree", "GradientBoosting",
                                       "RandomForest", "ExtraTrees"], max_rows=0, test_size=0.2, cv_splits=3,
                               cv_repeats=1, out_dir=args.targets, analysis_dir=str(tmp_path / "x"), verbose=False)
    d.run(run_args)
    o.analyze(args)
    table = pd.read_csv(tmp_path / "analiz" / "hipotezler.csv")
    assert list(table.hipotez) == ["H43", "H44", "H45", "H46", "H47", "H48"]
    report = (tmp_path / "analiz" / "onkayit_rapor.md").read_text(encoding="utf-8")
    assert "Analize giren veri kümesi sayısı 3 < 6" in report  # sapma olarak raporlanır
    assert "Kod değişti" not in report
