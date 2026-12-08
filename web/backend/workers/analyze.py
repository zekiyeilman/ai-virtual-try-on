"""Uyum analizi (alt süreç): motorun gerçek öneri ve bölge özeti kodu, model yüklemeden.

`VTONEngine.__init__` modelleri yüklediği için örnek `object.__new__` ile kurulur ve yalnız öneri/özet için
gereken alanlar atanır (router, ölçü kaynağı). Böylece `recommend_for_product` ve `fit_summary` motorun
kendisiyle aynı sonucu verir; bu kod motoru değiştirmez (adaptör).

    python -m web.backend.workers.analyze <giriş.json> <çıkış.json>
giriş: {"items": [{"product_id", "record", "profile": {height, chest, waist, hips, gender}}]}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

SIZES = ["XS", "S", "M", "L", "XL", "XXL"]


def _engine(gender: str):
    from vton.category_router import CategoryRouter
    from vton.engine import VTONEngine

    eng = object.__new__(VTONEngine)
    eng.router = CategoryRouter(gender)
    eng.last_garment_length_cm = 66.0
    eng.last_model_look = None
    eng.last_design_stretch = 0.0
    return eng


def analyze_one(record: dict, profile: dict, folder: Optional[str] = None) -> Dict[str, object]:
    from vton.category_router import CategoryRouter
    from vton.garment_dims import GarmentDimsResolver

    from ..fit import normalize_rows

    gender = profile.get("gender") or "Kadın"
    um = {k: float(profile[k]) for k in ("height", "chest", "waist", "hips") if profile.get(k)}
    um["gender"] = gender
    gt = record.get("garment_type") or "Üst Giyim (Tişört / Gömlek / Kazak / Ceket)"
    fit = record.get("fit_type_app") or "Regular / Standart Kalıp"
    stretch = record.get("fabric_stretch_app") or "Az Esnek (%2-3 Likra/Süprem)"
    worn = CategoryRouter.normalize_size_label((record.get("model_gt") or {}).get("worn_size") or "M")
    eng = _engine(gender)
    has_rec = bool(record.get("size_table") or record.get("model_gt"))
    res = GarmentDimsResolver(record if has_rec else None, use_ml=has_rec, model_meta=None, ref_photo=None)
    eng.router.garment_dims_resolver = res if res.active else None
    eng.last_dims_resolver = res
    rec = None
    try:
        rec = eng.recommend_for_product(gt, fit, stretch, gender, um, worn, 0.1, "M")
    except Exception as e:  # öneri yoksa standart beden tablosu
        print(f"[analiz] ürüne özgü öneri yok: {e}")
    std = eng.router.recommend_size(um, gender, gt, stretch)[0]
    chart = eng.router.compute_size_chart_comparison(gt, fit, stretch, gender, um, 0.1, model_worn_size=worn)
    by_size = {}
    route = CategoryRouter.resolve_route(gt)
    parts = {"upper_body": ("chest",), "lower_body": ("waist", "hips"),
             "full_body": ("chest", "waist", "hips")}[route.canonical_category]
    names = {"chest": "Göğüs", "waist": "Bel", "hips": "Basen"}
    for s in SIZES:
        rows = eng.fit_summary(s, um, gt, stretch) if res.active else []
        if not rows:   # tablo/öğrenilmiş kaynak yok: fizik tablosundan (motorun beden çizelgesi)
            c = chart.get(s) or {}
            rows = [{"measure": names[p], "used": c.get(f"{p}_3d_cm", 0) / 2.0, "used_src": "fizik tahmini",
                     "body": um.get(p, 0) / 2.0, "ease_cm": c.get(f"{p}_3d_cm", 0) - um.get(p, 0)}
                    for p in parts if c.get(f"{p}_3d_cm") and um.get(p)]
            if c.get("length_cm"):
                rows.append({"measure": "Boy", "used": c["length_cm"], "used_src": "fizik tahmini"})
        by_size[s] = normalize_rows(rows, stretch)
    return {"recommended": rec[0] if rec else std, "product_specific": bool(rec), "standard": std,
            "costs": rec[1] if rec else None, "model_look": getattr(eng, "last_model_look", None),
            "by_size": by_size, "worn": worn, "analyzed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    argv = argv or sys.argv[1:]
    inp, outp = Path(argv[0]), Path(argv[1])
    job = json.loads(inp.read_text(encoding="utf-8"))
    items = job.get("items") or []
    results = {}
    prog = outp.with_suffix(".progress.json")
    for i, it in enumerate(items):
        key = it.get("key") or it["product_id"]
        try:
            results[key] = analyze_one(it["record"], it["profile"])
        except Exception as e:
            import traceback

            traceback.print_exc()
            results[key] = {"error": str(e)}
        prog.write_text(json.dumps({"progress": (i + 1) / max(1, len(items)),
                                    "message": f"Uyum analizi {i + 1}/{len(items)}"}), encoding="utf-8")
    outp.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
