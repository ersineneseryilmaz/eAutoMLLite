"""Merkezi yapılandırma: yollar, ortam değişkenleri, sabitler ve günlükleme.

Tüm dosya yolları BASE_DIR altından türetilir; kodun başka hiçbir yerinde
göreli sabit yol ("results/", "models/" ...) kullanılmaz.
"""
import importlib.util
import logging
import os
import platform

BASE_DIR = os.path.abspath(os.getenv("EAUTOML_BASE_DIR", "."))
DATA_ROOT = os.path.join(BASE_DIR, "eautoml_data")
WORKSPACES_DIR = os.path.join(DATA_ROOT, "workspaces")
SHARED_DIR = os.path.join(DATA_ROOT, "shared")
SQLITE_PATH = os.path.join(SHARED_DIR, "eautomllite.sqlite3")
# Önceki tek dosyalı sürümün SQLite deposu (yalnızca eski meta kayıtlarını içe aktarmak için).
LEGACY_SQLITE_PATH = os.path.join(BASE_DIR, "server_store", "eautomllite_runs.sqlite3")

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
RANDOM_STATE = int(os.getenv("EAUTOML_SEED", "42"))
# Meta deneyimleri yalnızca tanımlayıcı + iç CV skoru içerir (hasta satırı içermez);
# varsayılan olarak kullanıcılar arasında paylaşılır. 0 yapılırsa kullanıcıya özel olur.
SHARED_META = os.getenv("EAUTOML_SHARED_META", "1") == "1"
ANON_TTL_HOURS = float(os.getenv("EAUTOML_ANON_TTL_HOURS", "24"))
SHOW_EXPERIMENTAL = os.getenv("EAUTOML_EXPERIMENTAL", "0") == "1"

IS_HF_SPACE = bool(os.getenv("SPACE_ID"))
AUTH_USER = os.getenv("APP_AUTH_USER", "").strip()
AUTH_PASSWORD = os.getenv("APP_AUTH_PASSWORD", "").strip()
ALLOW_ANONYMOUS = os.getenv("ALLOW_ANONYMOUS", "0") == "1"
SERVER_NAME = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0" if IS_HF_SPACE else "127.0.0.1")
SERVER_PORT = int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860")))
CONCURRENCY_LIMIT = int(os.getenv("EAUTOML_CONCURRENCY", "2"))
# XGBoost/LightGBM/CatBoost iş parçacığı sayısı. Zaman karşılaştırmalarında 1 kalmalı; süresi sonuç
# olmayan deneylerde (ör. HPO sıcak başlatma) -1 ile tüm çekirdekler kullanılabilir.
MODEL_THREADS = int(os.getenv("EAUTOML_MODEL_THREADS", "1"))

# Deney protokolü
CV_SPLITS = 5
CV_REPEATS = 5
TIE_EPSILON = 0.005
ONEHOT_MAX_CATEGORIES = 20

SELECTION_METRICS = {
    "F1 (weighted)": "f1_weighted",
    "F1 (macro)": "f1_macro",
    "Balanced accuracy": "balanced_accuracy",
}
DEFAULT_METRIC_LABEL = "F1 (weighted)"


def has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


XGB_AVAILABLE = has_module("xgboost")
LGB_AVAILABLE = has_module("lightgbm")
CAT_AVAILABLE = has_module("catboost")
OPTUNA_AVAILABLE = has_module("optuna")
SHAP_AVAILABLE = has_module("shap")
LIME_AVAILABLE = has_module("lime")
PSUTIL_AVAILABLE = has_module("psutil")
TF_AVAILABLE = has_module("tensorflow")

logger = logging.getLogger("eautomllite")


def setup_logging():
    logging.basicConfig(
        level=os.getenv("EAUTOML_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("optuna", "shap", "matplotlib", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def ensure_dirs():
    for path in (WORKSPACES_DIR, SHARED_DIR):
        os.makedirs(path, exist_ok=True)


def environment_info():
    """Tekrarlanabilirlik için sonuç kayıtlarına eklenen ortam özeti."""
    from importlib import metadata

    packages = ["numpy", "pandas", "scikit-learn", "scipy", "gradio", "sqlalchemy",
                "xgboost", "lightgbm", "catboost", "optuna", "shap", "lime", "tensorflow", "psutil"]
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": RANDOM_STATE,
        "cv_splits": CV_SPLITS,
        "cv_repeats": CV_REPEATS,
        "tie_epsilon": TIE_EPSILON,
        "packages": versions,
    }
