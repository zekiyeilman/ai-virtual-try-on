"""Yerel ürün kataloğu: dataset/defacto/ altındaki kazınmış ürünler (DeFacto, Koton, Trendyol).

6000+ ürün kaydını her açılışta okumamak için özet dizin out/web_data/cache/catalog_index.json'da tutulur;
veri seti klasörü değişince arka planda yenilenir. Fiyat verisi yoktur ve uydurulmaz.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Dict, List, Optional

from . import config
from .names import display_name

INDEX_PATH = config.CACHE_DIR / "catalog_index.json"
_LOCK = threading.Lock()
_INDEX: Optional[dict] = None
_BUILDING = False


def source_of(pid: str) -> str:
    if pid.startswith("koton_"):
        return "Koton"
    if pid.startswith("trendyol_"):
        return "Trendyol"
    return "DeFacto"


def summarize_record(pid: str, rec: dict) -> Optional[dict]:
    imgs = rec.get("images") or {}
    if not imgs:
        return None
    cat = config.category_of(rec.get("garment_type"))
    sub = "pantolon" if "Pantolon" in str(rec.get("garment_type")) else (
        "etek" if "Etek" in str(rec.get("garment_type")) else ("elbise" if cat == "elbise" else "ust"))
    thumb_key = next((k for k in ("duz_on", "on", "olcu_ref", "arka") if k in imgs), None)
    if thumb_key is None:
        return None
    return {
        "id": pid,
        "name": display_name(pid, rec.get("product_name")),
        "raw_name": rec.get("product_name"),
        "category": cat,
        "sub": sub,
        "gender": rec.get("gender") or ("Erkek" if "erkek" in str(rec.get("demografi", "")).lower() else "Kadın"),
        "fit": rec.get("fit_type_app"),
        "stretch": rec.get("fabric_stretch_app"),
        "source": source_of(pid),
        "has_table": bool(rec.get("size_table")),
        "sizes": list((rec.get("size_table") or {}).keys()),
        "images": imgs,
        "thumb": f"ds/{pid}/{imgs[thumb_key]}",
        "model_photo": f"ds/{pid}/{imgs['olcu_ref']}" if "olcu_ref" in imgs else (
            f"ds/{pid}/{imgs['on']}" if "on" in imgs else None),
        "url": rec.get("url"),
    }


def _build() -> dict:
    items = []
    base = config.DATASET_DIR
    if base.exists():
        for name in sorted(os.listdir(base)):
            p = base / name / "ground_truth.json"
            if not p.is_file():
                continue
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            s = summarize_record(name, rec)
            if s:
                items.append(s)
    return {"built_at": time.time(), "dataset_mtime": _dataset_mtime(), "items": items}


def _dataset_mtime() -> float:
    try:
        return config.DATASET_DIR.stat().st_mtime
    except FileNotFoundError:
        return 0.0


def _rebuild_async() -> None:
    global _BUILDING

    def run():
        global _INDEX, _BUILDING
        try:
            idx = _build()
            INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
            INDEX_PATH.write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
            with _LOCK:
                _INDEX = idx
        finally:
            _BUILDING = False

    if not _BUILDING:
        _BUILDING = True
        threading.Thread(target=run, daemon=True).start()


def index(block: bool = False) -> dict:
    """Dizin (yoksa ilk çağrıda kurulur; block=False iken kurulana dek boş döner)."""
    global _INDEX
    with _LOCK:
        if _INDEX is None and INDEX_PATH.exists():
            try:
                _INDEX = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
            except Exception:
                _INDEX = None
    if _INDEX is None:
        if block:
            idx = _build()
            INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
            INDEX_PATH.write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
            with _LOCK:
                _INDEX = idx
        else:
            _rebuild_async()
            return {"items": [], "building": True}
    elif abs(_INDEX.get("dataset_mtime", 0) - _dataset_mtime()) > 1:
        _rebuild_async()
    return _INDEX


def search(q: str = "", category: str = "", gender: str = "", source: str = "", offset: int = 0,
           limit: int = 24) -> Dict[str, object]:
    idx = index()
    items: List[dict] = idx.get("items", [])
    ql = (q or "").strip().lower().replace("i̇", "i")
    out = []
    for it in items:
        if category and it["category"] != category:
            continue
        if gender and it.get("gender") != gender:
            continue
        if source and it["source"].lower() != source.lower():
            continue
        if ql and ql not in it["name"].lower() and ql not in str(it.get("raw_name") or "").lower() \
                and ql not in it["id"].lower():
            continue
        out.append(it)
    return {"total": len(out), "items": out[offset: offset + limit], "building": bool(idx.get("building"))}


def record(pid: str) -> Optional[dict]:
    p = config.DATASET_DIR / pid / "ground_truth.json"
    if not p.is_file():
        p = config.PRODUCTS_DIR / pid / "ground_truth.json"     # bağlantıdan çekilen / kendi ürünlerim
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
