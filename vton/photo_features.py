"""Veri seti ölçeğinde fotoğraf öznitelikleri: ürün başına önbellekli `photo_measure` çıktısı."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, Optional

import cv2
import pandas as pd

from .paths import PROJECT_ROOT
from .photo_measure import MIN_QUALITY, flatlay_mask, flatlay_quality, flatlay_shape, measure_garment_on_model, pick_best

DATASET = PROJECT_ROOT / "dataset" / "defacto"
FEATURES_CSV = PROJECT_ROOT / "out" / "benchmark" / "photo_features.csv"
CACHE_NAME = "photo_measure.json"
CACHE_VERSION = 4
FLAT_VERSION = 2   # 2: GrabCut'lı düz zemin maskesi (açık renkli kıyafetler)
MODEL_IMAGES = ("olcu_ref.jpg", "on.jpg")
FLAT_IMAGES = ("duz_on.jpg", "duz_arka.jpg")


def measure_product(folder: Path, gt: dict, models=None) -> Dict[str, object]:
    from .scraper.defacto import valid_height_cm

    height = valid_height_cm((gt.get("model_gt") or {}).get("height_cm"))
    cands = []
    for name in MODEL_IMAGES:
        p = folder / name
        img = cv2.imread(str(p)) if p.exists() else None
        if img is None:
            continue
        try:
            r = measure_garment_on_model(img, height, gt.get("category") or "upper_body", models=models)
        except Exception as e:  # tek görüntü hatası ürünü düşürmez
            r = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
        r["image"] = name
        cands.append(r)
    best = pick_best(cands)
    return {"version": CACHE_VERSION, "flat_version": FLAT_VERSION, "best": best, "candidates": cands,
            "flatlay": measure_flats(folder)}


def measure_flats(folder: Path) -> Dict[str, Dict[str, float]]:
    """Düz zemin görsellerinin kalite + biçim öznitelikleri (sinir ağı gerektirmez, hızlı)."""
    flats = {}
    for name in FLAT_IMAGES:
        p = folder / name
        img = cv2.imread(str(p)) if p.exists() else None
        if img is not None:
            m = flatlay_mask(img)
            flats[name] = {**flatlay_quality(m), **flatlay_shape(m)}
    return flats


def load_or_measure(folder: Path, gt: dict, force: bool = False, models=None) -> Dict[str, object]:
    cache = folder / CACHE_NAME
    if cache.exists() and not force:
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if data.get("version") == CACHE_VERSION:
                if data.get("flat_version") != FLAT_VERSION:
                    # düz zemin maskesi değişti: yalnız düz zemin yeniden ölçülür (sinir ağı yeniden çalışmaz)
                    data["flatlay"] = measure_flats(folder)
                    data["flat_version"] = FLAT_VERSION
                    cache.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
                return data
        except (OSError, ValueError):
            pass
    data = measure_product(folder, gt, models=models)
    cache.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


def feature_row(pid: str, data: Dict[str, object]) -> Dict[str, object]:
    best = data.get("best") or {}
    row = {"product_id": str(pid), "photo_ok": bool(best)}
    for k, v in best.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            row[f"ph_{k}"] = v
    if best:
        row["ph_scale_from_height"] = best.get("scale_source") == "manken boyu"
    flats = [v for v in (data.get("flatlay") or {}).values() if v.get("quality", 0.0) >= MIN_QUALITY]
    row["flat_quality"] = max((v["quality"] for v in flats), default=None)
    if flats:  # en düzgün serilmiş düz zemin görseli (yamuk/katlanmış olan ölçüye girmez)
        best_flat = max(flats, key=lambda v: v["quality"])
        row.update({k: v for k, v in best_flat.items() if k.startswith("fl_")})
    return row


def build_all(root: Path = DATASET, limit: Optional[int] = None, force: bool = False,
              progress: Optional[Callable[[int, int, str], None]] = None, out_csv: Path = FEATURES_CSV) -> pd.DataFrame:
    from .category_router import get_global_models

    folders = sorted(p.parent for p in Path(root).glob("*/ground_truth.json"))[:limit]
    models = get_global_models()
    rows = []
    for i, folder in enumerate(folders, 1):
        if progress:
            progress(i, len(folders), folder.name)
        gt = json.loads((folder / "ground_truth.json").read_text(encoding="utf-8"))
        rows.append(feature_row(folder.name, load_or_measure(folder, gt, force=force, models=models)))
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return df
