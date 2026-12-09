"""Tek veritabanı katmanı (PostgreSQL/Supabase veya SQLite yedeği).

Önceki sürümdeki iki ayrı motor, iki `init_server_store` tanımı ve CSV tabanlı
günlükler (experiments.csv, ensemble_registry.csv, meta_training_table.csv)
burada dört tabloya indirildi. Şema yalnızca ilk bağlantıda bir kez oluşturulur.
"""
import datetime
import json
import os
import threading
import uuid

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url

from . import config

_ENGINE = None
_READY = False
_LOCK = threading.RLock()

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY, owner TEXT NOT NULL, dataset TEXT, stage TEXT NOT NULL,
        summary_json TEXT NOT NULL, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS improvement_runs (
        run_id TEXT PRIMARY KEY, owner TEXT NOT NULL, dataset TEXT, kind TEXT NOT NULL,
        method TEXT, model TEXT, base_score DOUBLE PRECISION, final_score DOUBLE PRECISION,
        gain DOUBLE PRECISION, details_json TEXT, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS meta_experiences (
        owner TEXT NOT NULL, dataset_key TEXT NOT NULL, dataset_name TEXT NOT NULL,
        family TEXT NOT NULL, profile_json TEXT NOT NULL, scores_json TEXT NOT NULL,
        protocol_json TEXT NOT NULL, updated_at TEXT NOT NULL,
        PRIMARY KEY (owner, dataset_key))""",
    """CREATE TABLE IF NOT EXISTS neural_meta_checkpoints (
        owner TEXT NOT NULL, method TEXT NOT NULL, bundle_json TEXT NOT NULL,
        updated_at TEXT NOT NULL, PRIMARY KEY (owner, method))""",
]


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, datetime.datetime)):
        return value.isoformat()
    return str(value)


def dumps(value):
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def _database_url():
    if config.DATABASE_URL:
        url = config.DATABASE_URL.strip()
        if url.startswith("postgres://"):
            url = "postgresql://" + url[len("postgres://"):]
        if url.startswith("postgresql://"):
            # Sürücü belirtilmemişse kurulu olanı açıkça seç (SQLAlchemy 2.1 varsayılanı psycopg v3).
            if config.has_module("psycopg"):
                url = "postgresql+psycopg://" + url[len("postgresql://"):]
            elif config.has_module("psycopg2"):
                url = "postgresql+psycopg2://" + url[len("postgresql://"):]
            else:
                raise RuntimeError("PostgreSQL sürücüsü yok: requirements.txt'e 'psycopg[binary]' ekleyin.")
        parsed = make_url(url)
        config.logger.info("DATABASE_URL: %s", parsed.render_as_string(hide_password=True))
        host = parsed.host or ""
        if host.startswith("db.") and host.endswith(".supabase.co"):
            raise RuntimeError(
                "DATABASE_URL Supabase doğrudan/dedicated bağlantı adresi (yalnızca IPv6). Supabase → Connect → "
                "Session pooler → Shared Pooler adresini kullanın (sunucu '...pooler.supabase.com').")
        return url, True
    config.ensure_dirs()
    return "sqlite:///" + config.SQLITE_PATH, False


def engine():
    global _ENGINE, _READY
    with _LOCK:
        if _ENGINE is None:
            url, remote = _database_url()
            kwargs = {"pool_pre_ping": True}
            if remote:
                kwargs.update(pool_size=3, max_overflow=2)
            else:
                kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
            _ENGINE = create_engine(url, **kwargs)
        if not _READY:
            with _ENGINE.begin() as connection:
                for statement in SCHEMA:
                    connection.execute(text(statement))
            _READY = True
    return _ENGINE


def execute(sql, params=None):
    with engine().begin() as connection:
        connection.execute(text(sql), params or {})


def query(sql, params=None):
    with engine().connect() as connection:
        return pd.read_sql_query(text(sql), connection, params=params or {})


def test_connection():
    try:
        query("SELECT 1 AS ok")
        mode = "PostgreSQL/Supabase" if config.DATABASE_URL else f"SQLite: {config.SQLITE_PATH}"
        return f"✅ Veritabanı bağlantısı başarılı ({mode})."
    except Exception as exc:  # noqa: BLE001 - kullanıcıya gösterilir
        return f"❌ Veritabanı bağlantı hatası: {exc}"


# ---------------------------------------------------------------------------
# Deney günlükleri
# ---------------------------------------------------------------------------
def log_run(owner, dataset, stage, summary):
    run_id = uuid.uuid4().hex
    execute(
        "INSERT INTO runs (run_id, owner, dataset, stage, summary_json, created_at) "
        "VALUES (:run_id, :owner, :dataset, :stage, :summary, :created_at)",
        {"run_id": run_id, "owner": owner, "dataset": dataset, "stage": stage,
         "summary": dumps(summary), "created_at": utc_now()},
    )
    return run_id


def load_runs(owner, limit=500):
    return query(
        "SELECT created_at, dataset, stage, summary_json FROM runs WHERE owner = :owner "
        "ORDER BY created_at DESC LIMIT :limit",
        {"owner": owner, "limit": int(limit)},
    )


def log_improvement(owner, dataset, kind, method, model, base_score, final_score, details=None):
    def clean(value):
        try:
            value = float(value)
            return value if np.isfinite(value) else None
        except (TypeError, ValueError):
            return None

    base, final = clean(base_score), clean(final_score)
    execute(
        "INSERT INTO improvement_runs (run_id, owner, dataset, kind, method, model, base_score, "
        "final_score, gain, details_json, created_at) VALUES (:run_id, :owner, :dataset, :kind, "
        ":method, :model, :base, :final, :gain, :details, :created_at)",
        {"run_id": uuid.uuid4().hex, "owner": owner, "dataset": dataset, "kind": kind,
         "method": method, "model": model, "base": base, "final": final,
         "gain": final - base if base is not None and final is not None else None,
         "details": dumps(details or {}), "created_at": utc_now()},
    )


def load_improvements(owner):
    return query(
        "SELECT created_at, dataset, kind, method, model, base_score, final_score, gain, details_json "
        "FROM improvement_runs WHERE owner = :owner ORDER BY created_at DESC",
        {"owner": owner},
    )


# ---------------------------------------------------------------------------
# Meta deneyimleri (tek doğruluk kaynağı)
# ---------------------------------------------------------------------------
def upsert_meta_experience(owner, dataset_key, dataset_name, family, profile, scores, protocol):
    record = {"owner": owner, "dataset_key": dataset_key, "dataset_name": dataset_name,
              "family": family, "profile_json": dumps(profile), "scores_json": dumps(scores),
              "protocol_json": dumps(protocol), "updated_at": utc_now()}
    with _LOCK, engine().begin() as connection:
        connection.execute(text("DELETE FROM meta_experiences WHERE owner = :owner AND dataset_key = :dataset_key"),
                           record)
        connection.execute(text(
            "INSERT INTO meta_experiences (owner, dataset_key, dataset_name, family, profile_json, "
            "scores_json, protocol_json, updated_at) VALUES (:owner, :dataset_key, :dataset_name, "
            ":family, :profile_json, :scores_json, :protocol_json, :updated_at)"), record)


def load_meta_experiences(owner, shared=True):
    if shared:
        return query("SELECT * FROM meta_experiences ORDER BY updated_at DESC")
    return query("SELECT * FROM meta_experiences WHERE owner = :owner ORDER BY updated_at DESC",
                 {"owner": owner})


def delete_meta_experiences(owner, dataset_name=None):
    if dataset_name is None:
        execute("DELETE FROM meta_experiences WHERE owner = :owner", {"owner": owner})
    else:
        execute("DELETE FROM meta_experiences WHERE owner = :owner AND dataset_name = :name",
                {"owner": owner, "name": dataset_name})


# ---------------------------------------------------------------------------
# Neural meta başlangıçları
# ---------------------------------------------------------------------------
def save_checkpoint(owner, method, bundle):
    record = {"owner": owner, "method": method, "bundle": dumps(bundle), "updated_at": utc_now()}
    with _LOCK, engine().begin() as connection:
        connection.execute(text("DELETE FROM neural_meta_checkpoints WHERE owner = :owner AND method = :method"),
                           record)
        connection.execute(text("INSERT INTO neural_meta_checkpoints (owner, method, bundle_json, updated_at) "
                                "VALUES (:owner, :method, :bundle, :updated_at)"), record)


def load_checkpoint(owner, method):
    frame = query("SELECT bundle_json FROM neural_meta_checkpoints WHERE owner = :owner AND method = :method",
                  {"owner": owner, "method": method})
    return json.loads(frame.iloc[0, 0]) if len(frame) else None


def delete_owner(owner):
    for table in ("runs", "improvement_runs", "meta_experiences", "neural_meta_checkpoints"):
        execute(f"DELETE FROM {table} WHERE owner = :owner", {"owner": owner})


def legacy_meta_rows():
    """Önceki sürümün `active_meta_experiences` tablosundaki kayıtları okur."""
    frames = []
    sources = [engine()]
    if not config.DATABASE_URL and config.LEGACY_SQLITE_PATH and \
            os.path.exists(config.LEGACY_SQLITE_PATH):
        sources.append(create_engine("sqlite:///" + config.LEGACY_SQLITE_PATH))
    for source in sources:
        try:
            if "active_meta_experiences" not in inspect(source).get_table_names():
                continue
            with source.connect() as connection:
                frames.append(pd.read_sql_query(text("SELECT * FROM active_meta_experiences"), connection))
        except Exception as exc:  # noqa: BLE001
            config.logger.warning("Eski meta tablosu okunamadı: %s", exc)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
