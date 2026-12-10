"""Deneyimden öğrenilen aday portföyü (açgözlü, Auto-sklearn 2.0 tarzı).

Kaynak görevlerin her birinde "portföy içindeki en iyi iç CV skoru" ile "tüm modellerin en iyi iç CV
skoru" arasındaki fark (pişmanlık) hesaplanır. Portföye her adımda ortalama pişmanlığı en çok düşüren
model eklenir. Hedef veri kümesi ve aynı ailedekiler portföy öğrenilirken dışarıda tutulur (LODO);
hedef görev hiçbir şekilde kullanılmaz. Eşitlikte modelin ortalama göreli sırası, sonra adı belirler.
"""
import pandas as pd


def source_regret_matrix(sources, pool):
    """Satır = kaynak görev, sütun = model; değer = en iyi skordan fark (eksik skor = görevdeki en kötü fark)."""
    rows = []
    for item in sources:
        scores = pd.Series({m: item["scores"].get(m) for m in pool}, dtype=float)
        if scores.notna().sum() < 2:
            continue
        gap = scores.max() - scores
        rows.append(gap.fillna(gap.max()))
    return pd.DataFrame(rows, columns=pool)


def learn_portfolio(sources, pool, k=4):
    matrix = source_regret_matrix(sources, pool)
    if matrix.empty:
        return list(pool[:k]), []
    ranks = matrix.rank(axis=1).mean()
    chosen, trace = [], []
    for _ in range(min(k, len(pool))):
        best = None
        for model in pool:
            if model in chosen:
                continue
            regret = matrix[chosen + [model]].min(axis=1).mean()
            key = (regret, ranks[model], model)
            if best is None or key < best[0]:
                best = (key, model)
        chosen.append(best[1])
        trace.append({"step": len(chosen), "model": best[1], "mean_source_regret": float(best[0][0])})
    return chosen, trace


def portfolio_for_target(history, target_name, target_family, pool, k=4):
    sources = [h for h in history if h["name"] != target_name and h["family"] != target_family]
    return learn_portfolio(sources, list(pool), k)
