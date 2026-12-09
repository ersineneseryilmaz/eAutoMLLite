"""Klinik başarım ölçütleri: duyarlılık, özgüllük, PPV, NPV, PR-AUC, Brier skoru ve kalibrasyon.

Ön kayıtlı çalışmalardaki (TİK4 raporu, Bölüm 4.19 ve 4.20) tanımlarla aynıdır. Ön kayıtlarda kilitlenen
`evaluation.py` değiştirilmeden ayrı modül olarak eklenmiştir.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

CLINICAL_KEYS = ("Sensitivity", "Specificity", "PPV", "NPV", "PR_AUC", "Brier", "Calibration_Slope",
                 "Calibration_In_The_Large", "Positive_Rate")


def positive_class(y, classes, risk_class=None):
    """Pozitif sınıf: tanımlıysa kullanıcının risk sınıfı, değilse en az örnekli sınıf.

    Döner: (sınıf indeksi, sınıf adı, seçim gerekçesi).
    """
    names = [str(c) for c in classes]
    if risk_class is not None and str(risk_class) in names:
        index = names.index(str(risk_class))
        return index, names[index], "risk sınıfı"
    counts = np.bincount(np.asarray(y, dtype=int), minlength=len(names))
    index = int(np.argmin(counts))
    return index, names[index], "azınlık sınıfı"


def clinical_metrics(y_true, y_pred, positive, probability=None):
    """Pozitif sınıf için birine-karşı-diğerleri ölçütler.

    Duyarlılık, özgüllük, PPV ve NPV modelin kendi kararından (ikili sınıfta 0.5 eşiği) hesaplanır. PR-AUC, Brier
    skoru, kalibrasyon eğimi ve büyük ölçekte kalibrasyon farkı pozitif sınıf olasılığını kullanır; model olasılık
    vermiyorsa bu ölçütler boş (NaN) kalır.
    """
    truth = (np.asarray(y_true, dtype=int) == int(positive)).astype(int)
    decision = (np.asarray(y_pred, dtype=int) == int(positive)).astype(int)
    tp = int(((truth == 1) & (decision == 1)).sum())
    fn = int(((truth == 1) & (decision == 0)).sum())
    tn = int(((truth == 0) & (decision == 0)).sum())
    fp = int(((truth == 0) & (decision == 1)).sum())

    def ratio(a, b):
        return float(a / b) if b else float("nan")

    out = {"Sensitivity": ratio(tp, tp + fn), "Specificity": ratio(tn, tn + fp), "PPV": ratio(tp, tp + fp),
           "NPV": ratio(tn, tn + fn), "PR_AUC": float("nan"), "Brier": float("nan"),
           "Calibration_Slope": float("nan"), "Calibration_In_The_Large": float("nan"),
           "Positive_Rate": float(truth.mean()) if len(truth) else float("nan")}
    if probability is None:
        return out
    prob = np.asarray(probability, dtype=float)
    if prob.shape != truth.shape or not np.isfinite(prob).all():
        return out
    out["Brier"] = float(np.mean((prob - truth) ** 2))
    out["Calibration_In_The_Large"] = float(prob.mean() - truth.mean())
    if 0 < truth.sum() < len(truth):
        out["PR_AUC"] = float(average_precision_score(truth, prob))
        clipped = np.clip(prob, 1e-6, 1 - 1e-6)
        logit = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        try:
            out["Calibration_Slope"] = float(LogisticRegression(C=1e6, max_iter=1000).fit(logit, truth).coef_[0, 0])
        except ValueError:
            pass
    return out


def positive_probability(pipe, X, positive):
    """Pozitif sınıf olasılığı; model olasılık vermiyorsa None."""
    try:
        if not hasattr(pipe, "predict_proba"):
            return None
        labels = [int(c) for c in pipe.classes_]
        if int(positive) not in labels:
            return None
        return np.asarray(pipe.predict_proba(X), dtype=float)[:, labels.index(int(positive))]
    except Exception:  # noqa: BLE001 - olasılık yoksa yalnız karar tabanlı ölçütler raporlanır
        return None


def clinical_columns(pipe, X_test, y_test, prediction, positive, prefix="Test_"):
    """Dış test sonuç satırına eklenecek klinik ölçüt sütunları."""
    probability = positive_probability(pipe, X_test, positive)
    return {prefix + k: v for k, v in clinical_metrics(y_test, prediction, positive, probability).items()}


def clinical_table(metrics, positive_label, basis):
    """Arayüz için açıklamalı klinik ölçüt tablosu (seçilen model)."""
    label = str(positive_label)
    rate = metrics.get("Positive_Rate")
    known = rate is not None and rate == rate
    rows = [
        ("Duyarlılık", "Sensitivity", f"Gerçek '{label}' vakalarının yakalanan oranı"),
        ("Özgüllük", "Specificity", f"'{label}' olmayanların doğru ayrılan oranı"),
        ("Kesinlik (PPV)", "PPV", f"'{label}' tahminlerinin doğru çıkan oranı"),
        ("NPV", "NPV", f"'{label}' değil tahminlerinin doğru çıkan oranı"),
        ("PR-AUC", "PR_AUC", "Olasılık sıralamasının pozitif sınıfı öne çıkarma başarısı"
                             + (f"; rastgele model yaklaşık {rate:.3f} alır" if known else "")),
        ("Brier skoru", "Brier", "Olasılık tahminlerinin ortalama kare hatası; 0 en iyidir"),
        ("Kalibrasyon eğimi", "Calibration_Slope", "1 idealdir; 1'den küçükse tahminler fazla uç, büyükse fazla temkinli"),
        ("Kalibrasyon farkı", "Calibration_In_The_Large", "Ortalama tahmin edilen risk − gözlenen oran; 0 idealdir, "
                                                           "pozitifse risk abartılıyor"),
    ]
    records = [{"Ölçüt": name, "Değer": metrics.get(key), "Ne anlatır": text} for name, key, text in rows]
    note = (f"'{label}' ({basis}); testteki oranı " + (f"{rate:.3f}" if known else "bilinmiyor")
            + ". Duyarlılık ve özgüllük modelin kendi kararıyla (ikili sınıfta 0.5 eşiği) hesaplanır; eşik "
              "ayarlanmamıştır.")
    # Tablo tek seferde kurulur: boş değerli satırı sonradan eklemek pandas'ta FutureWarning verir.
    records.append({"Ölçüt": "Pozitif sınıf", "Değer": None, "Ne anlatır": note})
    return pd.DataFrame(records, columns=["Ölçüt", "Değer", "Ne anlatır"])
