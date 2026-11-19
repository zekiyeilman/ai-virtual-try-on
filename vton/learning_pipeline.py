"""Tek çağrıda öğrenme hattı: fotoğraf öznitelikleri (artımlı) → ML düzeltme → Çapa + Kademe → karşılaştırma.

Hedef tanımı (arayüz ve rapor aynı tanımı kullanır):
  Bir ölçü "isabetli" sayılır ⇔ |tahmin − gerçek| ≤ %5 × gerçek. Neden %5: komşu iki beden arasındaki fark
  ölçünün ≈ %5'i (ör. 45 cm düz göğüste +2,35 cm). ±%5 içindeki tahmin doğru bedeni gösterir; dışındaki
  tahmin kullanıcıyı komşu bedene yönlendirebilir. HEDEF: ölçümlerin en az %80'i isabetli (TARGET_HIT5).
  Ürünün ölçü tablosu varsa (DeFacto) tahmine gerek yoktur; tahmin, tablo olmayan ürünler içindir.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, Optional

from .paths import PROJECT_ROOT

TARGET_HIT5 = 80.0
OUT_DIR = PROJECT_ROOT / "out" / "benchmark"
METHODS_JSON = OUT_DIR / "methods.json"
OOF_CSV = OUT_DIR / "anchor_oof.csv"
ML_MODEL_PATH = PROJECT_ROOT / "out" / "models" / "garment_correction.joblib"


def _comparisons():
    import pandas as pd

    p = OUT_DIR / "garment_comparisons.csv"
    return pd.read_csv(p).to_dict("records") if p.exists() else []


def train_all(progress: Optional[Callable[[float, str], None]] = None) -> Dict[str, object]:
    import pandas as pd

    from .anchor_grade import build_frame, evaluate_and_train
    from .fit_learning import train_correction
    from .photo_features import build_all
    from .scraper.defacto import DEFACTO_DATASET_DIR

    say = progress or (lambda f, m: None)
    rows = _comparisons()
    if not rows:
        return {"ok": False, "message": "Önce '② Doğruluğu Hesapla' çalıştırılmalı."}

    say(0.05, "ML düzeltme modeli eğitiliyor…")
    ml = train_correction(rows, ML_MODEL_PATH)

    say(0.15, "Ürün fotoğraflarından ölçüm (yalnız yeni ürünler)…")
    feats = build_all(progress=lambda i, n, pid: say(0.15 + 0.6 * i / max(n, 1), f"Fotoğraf ölçümü {i}/{n}"))
    feats["product_id"] = feats["product_id"].astype(str)
    photo = {r["product_id"]: r for r in feats.to_dict("records")}
    gts = {}
    for f in Path(DEFACTO_DATASET_DIR).glob("*/ground_truth.json"):
        gts[f.parent.name] = json.loads(f.read_text(encoding="utf-8"))

    say(0.8, "Çapa + Kademe modeli (ürün bazlı çapraz doğrulama)…")
    df = build_frame(rows, gts, photo)
    ag = evaluate_and_train(df)
    oof = ag.pop("oof", {})
    # Ürün başına dürüst tahmin (model o ürünü hiç görmeden): arayüzde ürün inceleme tablosu kullanır
    df.assign(anchor_cm=oof.get("photo"))[["product_id", "size_raw", "measure", "gt_cm", "pred_cm", "anchor_cm"]] \
        .round(2).to_csv(OOF_CSV, index=False, encoding="utf-8-sig")

    methods = {
        "target_hit5": TARGET_HIT5,
        "n_products": ag["n_products"], "n_rows": ag["n_rows"],
        "photo_ok_products": int(sum(1 for r in photo.values() if r.get("photo_ok"))),
        "methods": [
            {"key": "physics", "name": "Fizik (eski)", **ag["physics"]},
            {"key": "ml", "name": "ML düzeltme", **(ml.get("after") or {})},
            {"key": "anchor_nophoto", "name": "Çapa + Kademe (fotoğrafsız)", **ag["anchor_grade_nophoto"]},
            {"key": "anchor_photo", "name": "Çapa + Kademe (fotoğraflı)", **ag["anchor_grade_photo"]},
        ],
        "by_measure": {
            "physics": ag["by_measure_physics"],
            "ml": ml.get("by_measure_after") or [],
            "anchor_photo": ag["by_measure_photo"],
        },
        "trained_at": ag["trained_at"],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    METHODS_JSON.write_text(json.dumps(methods, ensure_ascii=False, indent=2), encoding="utf-8")
    say(1.0, "Bitti")
    return {"ok": True, "methods": methods, "ml": ml, "anchor": ag}


def load_methods() -> Dict[str, object]:
    return json.loads(METHODS_JSON.read_text(encoding="utf-8")) if METHODS_JSON.exists() else {}
