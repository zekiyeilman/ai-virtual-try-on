"""Tek çağrıda öğrenme hattı: fotoğraf öznitelikleri (artımlı) → ML düzeltme → Manken Bedeni + Beden Farkı → karşılaştırma.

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


def train_all(progress: Optional[Callable[[float, str], None]] = None,
              use_embeddings: bool = True) -> Dict[str, object]:
    """use_embeddings: DINOv2 görsel gömmeleriyle ek bir Manken Bedeni + Beden Farkı çeşidi de ölçülür (karşılaştırma satırı)."""
    import pandas as pd

    from .anchor_grade import build_frame, evaluate_and_train
    from .fit_learning import train_correction
    from .photo_features import build_all
    from .scraper.defacto import DEFACTO_DATASET_DIR

    say = progress or (lambda f, m: None)
    rows = _comparisons()
    if not rows:
        return {"ok": False, "message": "Önce '② Doğruluğu Hesapla' çalıştırılmalı."}

    say(0.03, "Fizik kuralının sapma düzeltmesi…")
    from .physics_calibration import fit_calibration

    phys_cal = fit_calibration(rows)

    say(0.05, "ML düzeltme modeli eğitiliyor…")
    ml = train_correction(rows, ML_MODEL_PATH)

    say(0.15, "Ürün fotoğraflarından ölçüm (yalnız yeni ürünler)…")
    feats = build_all(progress=lambda i, n, pid: say(0.15 + 0.6 * i / max(n, 1), f"Fotoğraf ölçümü {i}/{n}"))
    feats["product_id"] = feats["product_id"].astype(str)
    photo = {r["product_id"]: r for r in feats.to_dict("records")}
    if use_embeddings:
        from .photo_embed import build_all_embeddings

        say(0.76, "Görsel gömme (DINOv2, yalnız yeni ürünler)…")
        emb = build_all_embeddings(progress=lambda i, n, pid: say(0.76 + 0.03 * i / max(n, 1), f"Görsel gömme {i}/{n}"))
        for r in emb.to_dict("records"):
            photo.setdefault(str(r.pop("product_id")), {}).update(r)
    gts = {}
    for f in Path(DEFACTO_DATASET_DIR).glob("*/ground_truth.json"):
        gts[f.parent.name] = json.loads(f.read_text(encoding="utf-8"))

    say(0.8, "Manken Bedeni + Beden Farkı modeli (kalıp bazlı çapraz doğrulama)…")
    df = build_frame(rows, gts, photo)
    # kalıp bazlı CV: aynı ölçü tablosunu paylaşan ürünler (renk varyantı / ortak kalıp) aynı katta — en sıkı test
    ag = evaluate_and_train(df, group_col="pattern")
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
            {"key": "physics_cal", "name": "Fizik (sapması düzeltilmiş)", "hit5_pct": phys_cal["hit5_calibrated"],
             "mae_cm": phys_cal["mae_calibrated"]},
            {"key": "ml", "name": "ML düzeltme", **(ml.get("after") or {})},
            {"key": "anchor_nophoto", "name": "Manken Bedeni + Beden Farkı (fotoğrafsız)", **ag["anchor_grade_nophoto"]},
            {"key": "anchor_photo", "name": "Manken Bedeni + Beden Farkı (fotoğraflı)", **ag["anchor_grade_photo"]},
        ] + [{"key": f"anchor_{k}", "name": name, **ag[f"anchor_grade_{k}"]}
             for k, name in (("emb", "Manken Bedeni + Beden Farkı (fotoğraflı + görsel gömme)"),
                             ("names", "Manken Bedeni + Beden Farkı (fotoğraflı + ürün adı)"),
                             ("names_knn", "Manken Bedeni + Beden Farkı (fotoğraflı + ürün adı + benzer ürünler)"),
                             ("nophoto_names", "Manken Bedeni + Beden Farkı (fotoğrafsız + ürün adı)"),
                             ("deployed_nophoto", "Uygulamadaki model, fotoğrafsız sorgu (kNN tipik komşu)"))
             if f"anchor_grade_{k}" in ag],
        "by_measure": {
            "physics": ag["by_measure_physics"],
            "ml": ml.get("by_measure_after") or [],
            "anchor_photo": ag["by_measure_photo"],
            **{f"anchor_{k}": ag[f"by_measure_{k}"] for k in ("emb", "names", "names_knn") if f"by_measure_{k}" in ag},
        },
        "trained_at": ag["trained_at"],
        "nophoto_choice": ag.get("nophoto_choice"),
        "cv_group": ag.get("cv_group"),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    METHODS_JSON.write_text(json.dumps(methods, ensure_ascii=False, indent=2), encoding="utf-8")
    say(1.0, "Bitti")
    return {"ok": True, "methods": methods, "ml": ml, "anchor": ag}


def load_methods() -> Dict[str, object]:
    return json.loads(METHODS_JSON.read_text(encoding="utf-8")) if METHODS_JSON.exists() else {}
