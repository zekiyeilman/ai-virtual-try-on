"""Fizik kuralının sistematik sapma düzeltmesi (öğrenen modelin çalışamadığı durumlar için yedek tahmin).

Fizik tahmini (beden referans vücudu + kalıp bolluğu) bazı gruplarda sabit biçimde sapıyor (ör. elbise göğsü +6 cm).
(kategori, ölçü, kalıp) grubu başına doğrusal düzeltme: düz_ölçü ≈ a × fizik + b. Bir grup YALNIZCA ürün bazlı
5 katlı çapraz doğrulamada ±%5 isabeti artırıyorsa kaydedilir (ör. elbise boyunda düzeltme kötüleştirdiği için
uygulanmaz). 2026-11-22: 5089 üründe tüm gruplara uygulanınca %37,7 → %43,0.

Model dosyası: out/models/physics_calibration.json — {"groups": {"kategori|ölçü|kalıp": [a, b]}, "report": {...}}.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from .paths import PROJECT_ROOT

CALIB_PATH = PROJECT_ROOT / "out" / "models" / "physics_calibration.json"
MIN_ROWS = 30


def _key(category: str, measure: str, fit: str) -> str:
    return f"{category}|{measure}|{fit}"


def _hit5(pred: np.ndarray, gt: np.ndarray) -> float:
    ok = np.isfinite(pred) & np.isfinite(gt)
    return float((np.abs(pred[ok] - gt[ok]) <= 0.05 * gt[ok]).mean() * 100) if ok.any() else 0.0


def fit_calibration(rows: Sequence[Dict[str, object]], n_splits: int = 5, path: Path = CALIB_PATH) -> Dict[str, object]:
    """rows: benchmark karşılaştırma satırları (product_id, category, measure, fit_type, pred_cm, gt_cm).
    Grup başına ürün bazlı CV: düzeltme isabeti artırıyorsa tüm veriyle kurulup kaydedilir."""
    import pandas as pd
    from sklearn.model_selection import GroupKFold

    df = pd.DataFrame(list(rows)).dropna(subset=["pred_cm", "gt_cm"])
    df["fit_type"] = df["fit_type"].fillna("bilinmiyor").astype(str)
    groups: Dict[str, list] = {}
    raw_all = np.full(len(df), np.nan)
    cal_all = np.full(len(df), np.nan)
    df = df.reset_index(drop=True)
    for (cat, meas, fit), g in df.groupby(["category", "measure", "fit_type"]):
        idx = g.index.to_numpy()
        raw = g["pred_cm"].to_numpy(float)
        gt = g["gt_cm"].to_numpy(float)
        raw_all[idx] = raw
        n_prod = g["product_id"].nunique()
        if len(g) < MIN_ROWS or g["pred_cm"].nunique() < 4 or n_prod < n_splits:
            cal_all[idx] = raw
            continue
        oof = np.full(len(g), np.nan)
        for tr, te in GroupKFold(n_splits=n_splits).split(g, groups=g["product_id"].astype(str)):
            a, b = np.polyfit(raw[tr], gt[tr], 1)
            oof[te] = a * raw[te] + b
        if _hit5(oof, gt) > _hit5(raw, gt):       # yalnız CV'de iyileştiriyorsa
            a, b = np.polyfit(raw, gt, 1)
            groups[_key(cat, meas, fit)] = [round(float(a), 5), round(float(b), 4)]
            cal_all[idx] = oof
        else:
            cal_all[idx] = raw
    gt_all = df["gt_cm"].to_numpy(float)
    report = {"n_rows": int(len(df)), "n_groups_used": len(groups),
              "hit5_raw": round(_hit5(raw_all, gt_all), 1), "hit5_calibrated": round(_hit5(cal_all, gt_all), 1),
              "mae_raw": round(float(np.nanmean(np.abs(raw_all - gt_all))), 2),
              "mae_calibrated": round(float(np.nanmean(np.abs(cal_all - gt_all))), 2)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"groups": groups, "report": report}, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


_CACHE: Dict[str, object] = {}


def load_calibration(path: Path = CALIB_PATH) -> Dict[str, list]:
    p = Path(path)
    if not p.exists():
        return {}
    stamp = p.stat().st_mtime
    if _CACHE.get("stamp") != stamp:
        _CACHE.update(stamp=stamp, groups=json.loads(p.read_text(encoding="utf-8")).get("groups", {}))
    return _CACHE["groups"]  # type: ignore[return-value]


def calibrate(category: str, measure: str, fit: str, flat_value: Optional[float],
              groups: Optional[Dict[str, list]] = None) -> Optional[float]:
    """Düz ölçü (cm) için düzeltilmiş fizik tahmini; grup kayıtlı değilse değer olduğu gibi döner."""
    if flat_value is None or not np.isfinite(flat_value):
        return flat_value
    coef = (groups if groups is not None else load_calibration()).get(_key(category, measure, fit))
    return float(coef[0] * flat_value + coef[1]) if coef else flat_value
