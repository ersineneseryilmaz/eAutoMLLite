"""Hiperparametre optimizasyonu.

- Değerlendirme karıştırılmış StratifiedKFold ile yapılır; baseline ve tüm
  denemeler aynı katları kullanır (adil karşılaştırma).
- Önişleme Pipeline içinde olduğundan her katta yalnızca eğitim bölümüne fit edilir.
- Hatalı denemeler 0 skorla gizlenmez; hata metni sonuçta raporlanır.
"""
import time

import numpy as np

from . import config
from .evaluation import cv_splits, evaluate_models_cv
from .models import get_spec, sample_optuna, sample_random

HPO_METHODS = ["None", "Random Search", "Optuna"]


def cv_score(name, params, X, y, *, splits, metric, seed, context=None, oversample=False):
    table, _ = evaluate_models_cv(X, y, [name], splits=splits, metric=metric, seed=seed, context=context,
                                  oversample=oversample, params={name: params})
    row = table.iloc[0]
    if row["Error"]:
        raise RuntimeError(row["Error"])
    return float(row["Selection_Score"])


def tune(name, X, y, method="Optuna", n_trials=30, timeout=None, *, metric="f1_weighted",
         seed=config.RANDOM_STATE, context=None, oversample=False, n_splits=config.CV_SPLITS):
    spec = get_spec(name)
    splits = cv_splits(y, n_splits, 1, seed)
    kwargs = dict(splits=splits, metric=metric, seed=seed, context=context, oversample=oversample)
    baseline = cv_score(name, {}, X, y, **kwargs)
    best_params, best_score, errors, evaluated = {}, None, [], 0
    timeout = float(timeout) if timeout else None

    if method == "None" or not spec.hpo_space:
        best_score, evaluated = baseline, 1
    elif method == "Random Search":
        rng = np.random.default_rng(seed)
        started = time.time()
        for _ in range(int(n_trials)):
            if timeout and evaluated and time.time() - started >= timeout:
                break
            params = sample_random(spec.hpo_space, rng)
            try:
                score = cv_score(name, params, X, y, **kwargs)
                evaluated += 1
                if best_score is None or score > best_score:
                    best_params, best_score = params, score
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))
    elif method == "Optuna":
        if not config.OPTUNA_AVAILABLE:
            raise RuntimeError("Optuna yüklü değil.")
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            params = sample_optuna(spec.hpo_space, trial)
            trial.set_user_attr("params", params)
            try:
                return cv_score(name, params, X, y, **kwargs)
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))
                raise optuna.TrialPruned() from exc

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=int(n_trials), timeout=timeout, show_progress_bar=False)
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        evaluated = len(completed)
        if completed:
            best_params = dict(study.best_trial.user_attrs.get("params", study.best_params))
            best_score = float(study.best_value)
    else:
        raise ValueError(f"Bilinmeyen HPO yöntemi: {method}")

    return {"model": name, "method": method, "best_params": best_params, "best_score": best_score,
            "baseline_score": baseline,
            "cv_gain": best_score - baseline if best_score is not None else None,
            "evaluated_trials": evaluated, "failed_trials": len(errors),
            "errors": list(dict.fromkeys(errors))[:5], "n_splits": len(splits), "metric": metric}
