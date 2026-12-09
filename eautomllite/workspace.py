"""Kullanıcıya/oturuma özel çalışma alanı.

Yüklenen veri kümeleri yalnızca sahibinin dizininde tutulur ve başka
kullanıcıların açılır listelerinde görünmez. Anonim oturum dizinleri
EAUTOML_ANON_TTL_HOURS sonunda silinir; kullanıcı kendi verisini arayüzden silebilir.
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import time

import joblib
import pandas as pd

from . import config, storage


def owner_from_request(request):
    username = getattr(request, "username", None) if request is not None else None
    if username:
        return f"user:{username}"
    if not config.IS_HF_SPACE:
        return "local"
    session = getattr(request, "session_hash", None) if request is not None else None
    return f"anon:{session or 'unknown'}"


def safe_name(name, default="dataset"):
    cleaned = re.sub(r"[^\w.-]+", "_", str(name or "").strip(), flags=re.UNICODE).strip("._")
    return cleaned[:80] or default


class Workspace:
    def __init__(self, owner):
        self.owner = owner
        prefix = "anon" if owner.startswith("anon:") else "user"
        digest = hashlib.sha256(owner.encode("utf-8")).hexdigest()[:20]
        self.root = os.path.join(config.WORKSPACES_DIR, f"{prefix}-{digest}")
        self.datasets_dir = os.path.join(self.root, "datasets")
        self.results_dir = os.path.join(self.root, "results")
        self.models_dir = os.path.join(self.root, "models")
        for path in (self.datasets_dir, self.results_dir, self.models_dir):
            os.makedirs(path, exist_ok=True)
        owner_file = os.path.join(self.root, "owner.txt")
        if not os.path.exists(owner_file):
            with open(owner_file, "w", encoding="utf-8") as stream:
                stream.write(owner)
        os.utime(self.root, None)

    @classmethod
    def from_request(cls, request):
        return cls(owner_from_request(request))

    # ----------------------------- veri kümeleri -----------------------------
    def _dataset_paths(self, name):
        name = safe_name(name)
        return os.path.join(self.datasets_dir, name + ".csv"), os.path.join(self.datasets_dir, name + ".json")

    def save_dataset(self, frame, name, target, risk_class=None, report=None):
        name = safe_name(name)
        csv_path, meta_path = self._dataset_paths(name)
        frame.to_csv(csv_path, index=False)
        meta = {"name": name, "target": target, "risk_class": risk_class,
                "report": report or {}, "saved_at": storage.utc_now()}
        with open(meta_path, "w", encoding="utf-8") as stream:
            json.dump(meta, stream, ensure_ascii=False, indent=2, default=str)
        return name

    def list_datasets(self):
        items = []
        for file_name in os.listdir(self.datasets_dir):
            if file_name.endswith(".json"):
                stem = file_name[:-5]
                if os.path.exists(os.path.join(self.datasets_dir, stem + ".csv")):
                    items.append((os.path.getmtime(os.path.join(self.datasets_dir, file_name)), stem))
        return [stem for _, stem in sorted(items, reverse=True)]

    def load_dataset(self, name):
        if not name:
            raise ValueError("Bir veri kümesi seçin.")
        csv_path, meta_path = self._dataset_paths(name)
        if not (os.path.exists(csv_path) and os.path.exists(meta_path)):
            raise ValueError(f"Veri kümesi bulunamadı: {name}")
        with open(meta_path, encoding="utf-8") as stream:
            meta = json.load(stream)
        return pd.read_csv(csv_path), meta

    def delete_dataset(self, name):
        name = safe_name(name)
        removed = 0
        for directory in (self.datasets_dir, self.results_dir, self.models_dir):
            for file_name in os.listdir(directory):
                stem = os.path.splitext(file_name)[0]
                if stem == name or file_name.startswith(name + "__"):
                    os.remove(os.path.join(directory, file_name))
                    removed += 1
        storage.delete_meta_experiences(self.owner, name)
        return removed

    def delete_all(self):
        shutil.rmtree(self.root, ignore_errors=True)
        storage.delete_owner(self.owner)

    # ------------------------------ sonuçlar --------------------------------
    def result_path(self, dataset, suffix, ext="csv"):
        return os.path.join(self.results_dir, f"{safe_name(dataset)}__{safe_name(suffix)}.{ext}")

    def save_table(self, frame, dataset, suffix, run_config=None):
        path = self.result_path(dataset, suffix)
        frame.to_csv(path, index=False)
        sidecar = {"dataset": dataset, "suffix": suffix, "created_at": storage.utc_now(),
                   "config": run_config or {}, "environment": config.environment_info()}
        with open(path[:-4] + ".config.json", "w", encoding="utf-8") as stream:
            json.dump(sidecar, stream, ensure_ascii=False, indent=2, default=str)
        return path

    def list_results(self):
        rows = []
        for file_name in sorted(os.listdir(self.results_dir)):
            path = os.path.join(self.results_dir, file_name)
            rows.append({"Dosya": file_name, "Veri_Kümesi": file_name.split("__", 1)[0],
                         "Boyut_KB": round(os.path.getsize(path) / 1024, 1),
                         "Güncellenme": datetime.datetime.fromtimestamp(os.path.getmtime(path))
                         .isoformat(timespec="seconds")})
        return pd.DataFrame(rows)

    def export_results(self, dataset=None):
        """Sonuç CSV'lerini (ve yapılandırma JSON'larını) tek bir zip dosyasında toplar."""
        import zipfile
        for old in os.listdir(self.root):
            if old.startswith("sonuclar_") and old.endswith(".zip"):
                os.remove(os.path.join(self.root, old))
        prefix = f"{safe_name(dataset)}__" if dataset else ""
        files = [f for f in sorted(os.listdir(self.results_dir)) if f.startswith(prefix)]
        if not files:
            raise ValueError("İndirilecek sonuç dosyası yok; önce bir deney çalıştırın.")
        label = safe_name(dataset) if dataset else "tum"
        path = os.path.join(self.root, f"sonuclar_{label}_{time.strftime('%Y%m%d_%H%M%S')}.zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            for file_name in files:
                archive.write(os.path.join(self.results_dir, file_name), file_name)
        return path

    # ------------------------------ paketler --------------------------------
    def save_package(self, dataset, kind, package):
        stem = f"{safe_name(dataset)}__{safe_name(kind)}"
        path = os.path.join(self.models_dir, stem + ".pkl")
        joblib.dump(package, path)
        return stem, path

    def list_packages(self):
        items = [(os.path.getmtime(os.path.join(self.models_dir, f)), f[:-4])
                 for f in os.listdir(self.models_dir) if f.endswith(".pkl")]
        return [stem for _, stem in sorted(items, reverse=True)]

    def load_package(self, stem):
        if not stem:
            raise ValueError("Bir model paketi seçin.")
        path = os.path.join(self.models_dir, safe_name(stem, default="x") + ".pkl")
        if not os.path.exists(path):
            raise ValueError(f"Model paketi bulunamadı: {stem}")
        # Yalnızca bu çalışma alanında uygulamanın kendi ürettiği paketler yüklenir.
        return joblib.load(path)


def cleanup_anonymous_workspaces(ttl_hours=None):
    ttl = config.ANON_TTL_HOURS if ttl_hours is None else ttl_hours
    if not os.path.isdir(config.WORKSPACES_DIR) or ttl <= 0:
        return 0
    cutoff = time.time() - ttl * 3600
    removed = 0
    for entry in os.listdir(config.WORKSPACES_DIR):
        path = os.path.join(config.WORKSPACES_DIR, entry)
        if entry.startswith("anon-") and os.path.isdir(path) and os.path.getmtime(path) < cutoff:
            owner_file = os.path.join(path, "owner.txt")
            if os.path.exists(owner_file):
                with open(owner_file, encoding="utf-8") as stream:
                    storage.delete_owner(stream.read().strip())
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
    if removed:
        config.logger.info("%d eski anonim çalışma alanı silindi (%s).", removed,
                           datetime.datetime.now().isoformat(timespec="seconds"))
    return removed
