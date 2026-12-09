"""Birleşik meta-öğrenme katmanı.

Tek doğruluk kaynağı `meta_experiences` tablosudur: her veri kümesi için
yalnızca dış eğitim bölümünden çıkarılan profil + Scout iç CV skorları.
Öneri, LODO değerlendirmesi ve meta ablation bu kayıtları kullanır.
Önceki sınıflandırıcı/regresör meta-öğrenicileri ile CSV tabloları kaldırıldı;
LODO değerlendirmesi artık doğrudan aktif öneri politikasını ölçer.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from . import config, storage
from .data import PROFILE_VERSION, dataset_profile

DEFAULT_PORTFOLIO = ["LogisticRegression", "RandomForest", "ExtraTrees", "GradientBoosting", "GaussianNB"]


def load_history(owner):
    rows = storage.load_meta_experiences(owner, config.SHARED_META)
    history = []
    for _, row in rows.iterrows():
        try:
            protocol = json.loads(row["protocol_json"])
            if not str(protocol.get("score_source", "")).startswith("inner_cv"):
                continue
            history.append({"key": row["dataset_key"], "name": row["dataset_name"], "family": row["family"],
                            "profile": json.loads(row["profile_json"]), "scores": json.loads(row["scores_json"]),
                            "protocol": protocol})
        except (ValueError, KeyError, TypeError):
            config.logger.warning("Bozuk meta kaydı atlandı: %s", row.get("dataset_name"))
    return history


def record_experience(owner, task, train_idx, cv_table, metric, protocol):
    scores = {}
    for _, row in cv_table.iterrows():
        score = row.get("Selection_Score")
        if score is not None and pd.notna(score) and 0 <= float(score) <= 1:
            scores[str(row["Model"])] = float(score)
    if not scores:
        return "Meta deneyimi kaydedilmedi: başarılı iç CV sonucu yok."
    profile = dataset_profile(task.frame.iloc[train_idx], task.target, task.name, task.key)
    storage.upsert_meta_experience(owner, task.key, task.name, task.family, profile, scores,
                                   {"score_source": f"inner_cv_{metric}", **protocol})
    return f"Meta deneyimi kaydedildi: {len(scores)} modelin iç CV sonucu sonraki veri kümelerinde kullanılacak."


PROFILE_MODES = ("base", "landmark", "both")


def profile_vector(profile, mode="base"):
    """Profil vektörü: temel istatistikler, landmarker skorları veya ikisi birlikte.

    Landmarker modu, `landmarks` alanı olmayan profillerde None döndürür (kaynak atlanır).
    """
    base = list(profile.get("vector", []))
    landmarks = profile.get("landmarks")
    if mode == "base":
        return np.asarray(base, dtype=float)
    if not landmarks:
        return None
    values = [float(landmarks[k]) for k in sorted(landmarks)]
    return np.asarray(values if mode == "landmark" else base + values, dtype=float)


def _eligible_sources(profile, history, pool, exclude_keys=(), exclude_families=(), match_classes=True,
                      profile_mode="base"):
    sources, seen_keys, seen_families, excluded = [], set(), set(), 0
    for item in history:
        previous = item["profile"]
        if previous.get("version") != PROFILE_VERSION or previous.get("scope") != "outer_train_only":
            continue
        if item["key"] in exclude_keys or previous.get("family") in exclude_families:
            excluded += 1
            continue
        class_mismatch = previous.get("n_classes") != profile["n_classes"]
        if match_classes and class_mismatch:
            continue
        scores = {m: float(v) for m, v in item["scores"].items()
                  if m in pool and isinstance(v, (int, float)) and np.isfinite(v) and 0 <= v <= 1}
        if len(scores) < 2 or item["key"] in seen_keys or previous.get("family") in seen_families:
            continue
        vector, target_vector = profile_vector(previous, profile_mode), profile_vector(profile, profile_mode)
        if vector is None or target_vector is None or vector.shape != target_vector.shape \
                or not np.isfinite(vector).all() or not np.isfinite(target_vector).all():
            continue
        distance = float(np.mean(np.abs(vector - target_vector)))
        before, current = set(previous.get("concepts", [])), set(profile["concepts"])
        jaccard = len(before & current) / max(len(before | current), 1)
        sources.append({**item, "scores": scores, "distance": distance, "jaccard": jaccard,
                        # Şema yalnızca eşitlik bozucudur; klinik/kodlama uyumu iddiası değildir.
                        "retrieval_distance": distance + 0.10 * (1 - jaccard) + 0.10 * class_mismatch})
        seen_keys.add(item["key"])
        seen_families.add(previous.get("family"))
    sources.sort(key=lambda s: s["retrieval_distance"])
    return sources, excluded


def _relative_ranks(scores):
    series = pd.Series(scores, dtype=float)
    return (series.rank(method="average") - 1) / max(len(series) - 1, 1)


def rank_models(profile, history, pool, exclude_keys=(), exclude_families=(), match_classes=True,
                profile_mode="base"):
    """Komşu iç CV sıralamaları + (≥5 kaynakta) göreli sıra regresyonu."""
    sources, excluded = _eligible_sources(profile, history, pool, exclude_keys, exclude_families, match_classes,
                                          profile_mode)
    utility_sum, weight_sum, evidence = {}, {}, {}
    for item in sources[:5]:
        weight = 1.0 / (0.1 + item["retrieval_distance"])
        for model, utility in _relative_ranks(item["scores"]).items():
            utility_sum[model] = utility_sum.get(model, 0.0) + weight * float(utility)
            weight_sum[model] = weight_sum.get(model, 0.0) + weight
            evidence[model] = evidence.get(model, 0) + 1
    utilities = {m: utility_sum[m] / weight_sum[m] for m in utility_sum}
    method = "Komşu veri kümelerinin iç CV sıralamaları" if utilities else "Başlangıç portföyü (geçmiş yok)"
    if len(sources) >= 5:
        learned = {}
        for model in pool:
            rows, outcomes = [], []
            for item in sources:
                if model in item["scores"]:
                    rows.append(profile_vector(item["profile"], profile_mode))
                    outcomes.append(float(_relative_ranks(item["scores"])[model]))
            if len(rows) >= 5:
                regressor = RandomForestRegressor(n_estimators=64, max_depth=4, min_samples_leaf=2,
                                                  random_state=config.RANDOM_STATE, n_jobs=1)
                regressor.fit(np.asarray(rows), outcomes)
                learned[model] = float(regressor.predict([profile_vector(profile, profile_mode)])[0])
        if learned:
            # Eşit ağırlıklı karışım açık bir sezgiseldir; kalibre olasılık değildir.
            utilities = {**utilities, **{m: (utilities.get(m, v) + v) / 2 for m, v in learned.items()}}
            method = "Otomatik meta-regresyon + komşu CV sıralamaları"
    default_order = [m for m in DEFAULT_PORTFOLIO if m in pool] + [m for m in pool if m not in DEFAULT_PORTFOLIO]
    ranked = sorted(utilities, key=lambda m: (-utilities[m], default_order.index(m)))
    ordered = ranked + [m for m in default_order if m not in ranked]
    return {"ordered": ordered, "utilities": utilities, "evidence": evidence, "sources": sources,
            "excluded": excluded, "method": method, "default_order": default_order}


def recommend(profile, history, pool, top_k=3, neural_models=(), exclude_keys=(), exclude_families=(),
              match_classes=True, profile_mode="base"):
    started = time.perf_counter()
    pool = list(dict.fromkeys(m for m in pool if m not in neural_models))
    if not pool:
        raise ValueError("Çalıştırılabilir aday model bulunamadı.")
    top_k = min(max(1, int(top_k)), len(pool))
    ranking = rank_models(profile, history, pool, exclude_keys, exclude_families, match_classes, profile_mode)
    chosen = ranking["ordered"][:top_k]
    unselected = [m for m in ranking["default_order"] if m not in chosen]
    # Az gözlenmiş bir algoritmayı keşif adayı olarak ekle (hep aynı varsayılanı değil).
    explorer = min(unselected, key=lambda m: (ranking["evidence"].get(m, 0), ranking["default_order"].index(m))) \
        if unselected else None
    if explorer:
        chosen.append(explorer)
    chosen += [m for m in neural_models if m not in chosen]
    table = pd.DataFrame([{"Model": m, "Öneri_Puanı": ranking["utilities"].get(m),
                           "Komşu_CV_Kaynağı": ranking["evidence"].get(m, 0), "Scout_İçin_Seçildi": m in chosen,
                           "Keşif_Adayı": m == explorer} for m in ranking["ordered"] + list(neural_models)])
    neighbors = pd.DataFrame([{"Veri_Kümesi": s["profile"]["dataset"], "Profil_Uzaklığı": s["distance"],
                               "Kavram_Jaccard": s["jaccard"], "CV_Model_Sayısı": len(s["scores"])}
                              for s in ranking["sources"][:5]])
    elapsed = time.perf_counter() - started
    summary = (f"Yöntem: {ranking['method']}\n"
               f"Kullanılabilir farklı kaynak: {len(ranking['sources'])}; dışlanan aynı kaynak kaydı: "
               f"{ranking['excluded']}.\nScout adayları: {', '.join(chosen)}\n"
               f"Öneri süresi: {elapsed:.3f} s. Öneri puanı sezgiseldir; F1 veya başarı olasılığı değildir.")
    if not ranking["sources"]:
        summary += "\nGeçmiş yok: başlangıç portföyü kullanılıyor; Scout bitince ilk deneyim kaydedilir."
    return {"chosen": chosen, "explorer": explorer, "ordered": ranking["ordered"], "table": table,
            "neighbors": neighbors, "summary": summary, "method": ranking["method"], "seconds": elapsed,
            "n_sources": len(ranking["sources"])}


def plan_for_task(owner, task, train_idx, pool, top_k=3, neural_models=()):
    profile = dataset_profile(task.frame.iloc[train_idx], task.target, task.name, task.key)
    plan = recommend(profile, load_history(owner), pool, top_k, neural_models,
                     exclude_keys={task.key}, exclude_families={task.family})
    plan["profile"] = profile
    plan["summary"] = (f"Aktif meta-öğrenme: {task.name}\nProfil yalnızca dış eğitimdeki {len(train_idx)} "
                       f"satırdan hesaplandı.\n" + plan["summary"])
    return plan


def lodo_evaluation(owner):
    """Her kaynak sırayla dışarıda bırakılır; öneri diğerlerinden üretilir ve gerçek iç CV ile kıyaslanır."""
    history = load_history(owner)
    rows = []
    for i, item in enumerate(history):
        pool = list(item["scores"])
        if len(pool) < 2:
            continue
        others = history[:i] + history[i + 1:]
        ranking = rank_models(item["profile"], others, pool, exclude_keys={item["key"]},
                              exclude_families={item["family"]})
        scores = item["scores"]
        true_best = max(scores, key=scores.get)
        ordered, default = ranking["ordered"], ranking["default_order"]
        rows.append({
            "Veri_Kümesi": item["name"], "Kullanılan_Kaynak": len(ranking["sources"]), "Gerçek_En_İyi": true_best,
            "Meta_Top1": ordered[0], "Hit@1": int(ordered[0] == true_best), "Hit@3": int(true_best in ordered[:3]),
            "Gerçek_En_İyinin_Sırası": ordered.index(true_best) + 1,
            "Meta_Top1_Pişmanlık": scores[true_best] - scores[ordered[0]],
            "Varsayılan_Top1": default[0], "Varsayılan_Top1_Pişmanlık": scores[true_best] - scores[default[0]],
        })
    if not rows:
        return "❌ LODO için en az iki model skoru içeren meta deneyimi gerekli.", pd.DataFrame(), pd.DataFrame()
    detail = pd.DataFrame(rows)
    informed = detail[detail["Kullanılan_Kaynak"] > 0]
    summary = pd.DataFrame([{
        "Değerlendirilen": len(detail), "Komşusu_Olan": len(informed),
        "Hit@1": detail["Hit@1"].mean(), "Hit@3": detail["Hit@3"].mean(),
        "Ort_Sıra": detail["Gerçek_En_İyinin_Sırası"].mean(),
        "Meta_Ort_Pişmanlık": detail["Meta_Top1_Pişmanlık"].mean(),
        "Varsayılan_Ort_Pişmanlık": detail["Varsayılan_Top1_Pişmanlık"].mean(),
    }])
    s = summary.iloc[0]
    text = (f"✅ LODO meta değerlendirmesi: {len(detail)} veri kümesi ({len(informed)} tanesinde komşu vardı).\n"
            f"Hit@1={s['Hit@1']:.3f}, Hit@3={s['Hit@3']:.3f}, gerçek en iyinin ortalama sırası={s['Ort_Sıra']:.2f}\n"
            f"Ortalama pişmanlık (en iyi iç CV − önerilen): meta={s['Meta_Ort_Pişmanlık']:.4f}, "
            f"varsayılan portföy={s['Varsayılan_Ort_Pişmanlık']:.4f}\n"
            "Pişmanlık iç CV skorlarıyla hesaplanır; dış test sonucu değildir.")
    return text, summary, detail


def experiences_table(owner):
    rows = []
    for item in load_history(owner):
        scores = item["scores"]
        best = max(scores, key=scores.get) if scores else None
        rows.append({"Veri_Kümesi": item["name"], "Sınıf": item["profile"].get("n_classes"),
                     "Eğitim_Satırı": item["profile"].get("train_rows"), "Model_Sayısı": len(scores),
                     "En_İyi_İç_CV": best, "Skor": scores.get(best),
                     "Skor_Kaynağı": item["protocol"].get("score_source")})
    return pd.DataFrame(rows)


def import_legacy(owner):
    """Önceki sürümün `active_meta_experiences` kayıtlarını (aynı profil sürümü) içe aktarır."""
    frame = storage.legacy_meta_rows()
    imported = 0
    for _, row in frame.iterrows():
        try:
            profile, protocol = json.loads(row["profile_json"]), json.loads(row["protocol_json"])
            if profile.get("version") != PROFILE_VERSION or protocol.get("score_source") != "inner_cv_weighted_f1":
                continue
            storage.upsert_meta_experience(owner, row["dataset_key"], row["dataset_name"], profile["family"],
                                           profile, json.loads(row["scores_json"]),
                                           {**protocol, "imported_from": "active_meta_experiences"})
            imported += 1
        except (ValueError, KeyError, TypeError):
            continue
    return imported
