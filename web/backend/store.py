"""Tek dosyalık JSON veri deposu (out/web_data/db.json). Yazmalar atomik (geçici dosya + os.replace) ve kilitli.

Yalnız sunucu süreci yazar; alt süreç işleri sonuçlarını dosyaya bırakır, sunucu onları depoya işler.
"""
from __future__ import annotations

import copy
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from . import config

SCHEMA = 1
COLLECTIONS = ("profiles", "products", "tryons", "wardrobe", "wishlist", "outfits", "diary", "jobs")


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class Store:
    def __init__(self, path: Path = config.DB_PATH):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data: Dict[str, Any] = {}
        self._load()

    # --- yükleme / kaydetme ---
    def _empty(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {c: {} for c in COLLECTIONS}
        d.update(schema=SCHEMA, active_profile=None, seeded=False,
                 settings={"gpu_server_url": "", "use_hd": False, "default_size": "M", "show_rings": True})
        return d

    def _load(self) -> None:
        with self._lock:
            if self.path.exists():
                try:
                    self._data = json.loads(self.path.read_text(encoding="utf-8"))
                except Exception:
                    bad = self.path.with_suffix(f".bozuk_{int(time.time())}.json")
                    self.path.replace(bad)
                    self._data = self._empty()
            else:
                self._data = self._empty()
            base = self._empty()
            for k, v in base.items():
                self._data.setdefault(k, v)
            for k, v in base["settings"].items():
                self._data["settings"].setdefault(k, v)

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=1), encoding="utf-8")
            for i in range(40):     # Windows: başka süreç dosyayı okurken os.replace PermissionError verebilir
                try:
                    os.replace(tmp, self.path)
                    break
                except PermissionError:
                    if i == 39:
                        raise
                    time.sleep(0.05)

    @contextmanager
    def tx(self) -> Iterator[Dict[str, Any]]:
        """Değişiklik bloğu: blok bitince atomik kaydedilir."""
        with self._lock:
            yield self._data
            self.save()

    # --- okuma ---
    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    def get(self, coll: str, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            v = self._data.get(coll, {}).get(key)
            return copy.deepcopy(v) if v is not None else None

    def all(self, coll: str) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data.get(coll, {}))

    def value(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return copy.deepcopy(self._data.get(key, default))

    # --- yazma ---
    def put(self, coll: str, key: str, obj: Dict[str, Any]) -> Dict[str, Any]:
        with self.tx() as d:
            d.setdefault(coll, {})[key] = obj
        return obj

    def patch(self, coll: str, key: str, **fields: Any) -> Optional[Dict[str, Any]]:
        with self.tx() as d:
            cur = d.setdefault(coll, {}).get(key)
            if cur is None:
                return None
            cur.update(fields)
            return copy.deepcopy(cur)

    def delete(self, coll: str, key: str) -> bool:
        with self.tx() as d:
            return d.setdefault(coll, {}).pop(key, None) is not None

    def set_value(self, key: str, value: Any) -> None:
        with self.tx() as d:
            d[key] = value


_STORE: Optional[Store] = None
_STORE_LOCK = threading.Lock()


def get_store() -> Store:
    global _STORE
    with _STORE_LOCK:
        if _STORE is None or _STORE.path != config.DB_PATH:
            _STORE = Store(config.DB_PATH)
        return _STORE


def reset_store_for_tests() -> None:
    global _STORE
    with _STORE_LOCK:
        _STORE = None
