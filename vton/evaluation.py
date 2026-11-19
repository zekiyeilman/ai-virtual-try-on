"""Beden duyarlı VTON matematiği / CV tahminlerinin kazınmış ground truth'a karşı benchmark'ı.

Yalnız CPU, difüzyon yok. Ürün klasörü başına (`dataset/defacto/<id>/ground_truth.json` + `olcu_ref.jpg`):

1. Vücut ölçeği hatası — kör kalibrasyon (IPD + yüz uzunluğu, `MediaPipeAdaptiveCalibrator`, manken boyu
   KULLANILMAZ) → SegFormer silüetinden boy ve göğüs/bel/kalça 2B genişliği → ANSUR Ramanujan tersiyle 3B çevre.
   `model_gt` ile MAE / RMSE / ±%5 geçme oranı.
2. Kıyafet kalıp sapması — `CategoryRouter.compute_size_chart_comparison` ile mankenin giydiği beden + kalıp için
   tahmin edilen düz genişlik (çevre/2) ve boy, `garment_gt` (DeFacto ürün ölçü tablosu) ile karşılaştırılır.
   Kalıp tipi başına kalıntı sapma (bias) ve önerilen bolluk düzeltmesi raporlanır.
3. Isı haritası öz-tutarlılığı — mankenin kendi ölçüleri + giydiği beden `FitHeatmapNode._zones` ile
   değerlendirilir; hiçbir bölge 'Dar / Gergin' (kırmızı) çıkmamalıdır (Tam/Rahat/Bol = sarı/yeşil).
Ek: görsel yön sınıflandırıcısının sitenin kendi açı etiketlerine göre doğruluğu.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

BODY_KEYS = ("height_cm", "chest_cm", "waist_cm", "hip_cm")
GARMENT_KEYS = ("chest_width_cm", "waist_width_cm", "hip_width_cm", "length_cm")
FIT_ORDER = ("Oversize", "Regular", "Slim", "Bodycon")
PASS_TOL = 0.05

# SegFormer (mattmdjaga/segformer_b2_clothes) sınıfları
SEG_BAG, SEG_LEFT_ARM, SEG_RIGHT_ARM = 16, 14, 15

# Isı haritasıyla aynı satır konumları (gövde boyu T = kalça_y - omuz_y)
ROW_SPEC = {"chest_cm": ("sh", 0.26), "waist_cm": ("sh", 0.62), "hip_cm": ("hip", 0.08)}
ANSUR_PART = {"chest_cm": "chest", "waist_cm": "waist", "hip_cm": "hips"}


# ---------------------------------------------------------------------------
# Saf metrik fonksiyonları
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ErrorStats:
    n: int
    mae: float
    rmse: float
    bias: float          # ortalama (tahmin - gerçek)
    pass_rate: float     # |hata| / gerçek <= tolerans oranı

    def as_row(self) -> Dict[str, object]:
        return {"n": self.n, "mae": round(self.mae, 3), "rmse": round(self.rmse, 3),
                "bias": round(self.bias, 3), "pass5_pct": round(100.0 * self.pass_rate, 1)}


def error_stats(pred: Sequence[Optional[float]], true: Sequence[Optional[float]], tol: float = PASS_TOL) -> ErrorStats:
    p = np.array([np.nan if v is None else float(v) for v in pred], dtype=np.float64)
    t = np.array([np.nan if v is None else float(v) for v in true], dtype=np.float64)
    ok = np.isfinite(p) & np.isfinite(t) & (np.abs(t) > 1e-9)
    if not np.any(ok):
        return ErrorStats(0, math.nan, math.nan, math.nan, math.nan)
    e = p[ok] - t[ok]
    return ErrorStats(int(ok.sum()), float(np.abs(e).mean()), float(np.sqrt((e ** 2).mean())),
                      float(e.mean()), float((np.abs(e) / np.abs(t[ok]) <= tol).mean()))


def run_widths_through_center(mask_rows: np.ndarray, center_x: int) -> np.ndarray:
    """(k, w) maske bandında her satır için `center_x`'i içeren kesintisiz koşunun genişliği (px).
    Merkez piksel maskede değilse 0. Tamamen vektörel (satır/piksel döngüsü yok)."""
    k, w = mask_rows.shape
    c = int(np.clip(center_x, 0, w - 1))
    m = mask_rows.astype(bool)
    left = m[:, : c + 1][:, ::-1]           # merkezden sola doğru
    right = m[:, c:]
    n_left = np.where(left.all(axis=1), left.shape[1], np.argmin(left, axis=1))
    n_right = np.where(right.all(axis=1), right.shape[1], np.argmin(right, axis=1))
    width = n_left + n_right - 1
    return np.where(m[:, c], width, 0).astype(np.float32)


def largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    return lab == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))


def canonical_landmarks() -> SimpleNamespace:
    """Gerçek iskelet yoksa ısı haritası bölge satırları için kanonik ayakta duruş (değerler satırdan bağımsız)."""
    ys = np.full(33, 0.5, np.float32)
    ys[[11, 12]], ys[[23, 24]], ys[[25, 26]], ys[[27, 28]] = 0.25, 0.52, 0.72, 0.92
    return SimpleNamespace(landmark=[SimpleNamespace(x=0.5, y=float(y), z=0.0, visibility=1.0) for y in ys])


_SITE_VIEW = (("flat", "flat_lay"), ("detay", "detail"), ("detail", "detail"), ("arka", "back"),
              ("back", "back"), ("yan", "side"), ("side", "side"), ("on", "front"), ("front", "front"))


def site_view_label(perspective: Optional[str]) -> Optional[str]:
    from .scraper.defacto import norm_tr

    t = norm_tr(perspective)
    for key, view in _SITE_VIEW:
        if key in t:
            return view
    return None


# ---------------------------------------------------------------------------
# Tahmin bileşenleri
# ---------------------------------------------------------------------------
class BodyScaleEstimator:
    """Kör kalibrasyon (IPD + yüz) + SegFormer silüeti + ANSUR tersi → manken vücut ölçüleri."""

    def __init__(self, ipd_memory_file: Path):
        from .category_router import get_global_models
        from .models.ansur import Ansur3DTo2DConverter
        from .scraper.calibration import MediaPipeAdaptiveCalibrator

        self.models = get_global_models()
        # Ayrı bellek dosyası: benchmark, uygulamanın öğrendiği IPD düzeltmesini ne okur ne bozar (kör ölçüm).
        self.calibrator = MediaPipeAdaptiveCalibrator(memory_file=str(ipd_memory_file))
        self.calibrator.pose = self.models.pose_detector  # singleton iskelet modeli
        self.ansur = Ansur3DTo2DConverter()

    def estimate(self, image_bgr: np.ndarray, gender: str, demografi: str) -> Dict[str, object]:
        h, w = image_bgr.shape[:2]
        cal = self.calibrator.process_image(image_bgr, ground_truth=None, demografi=demografi)
        cmpp = float(cal.get("cm_per_pixel") or 0.0)
        pose = self.models.detect_pose(image_bgr, is_rgb=False)
        out: Dict[str, object] = {"cm_per_pixel": cmpp or None, "calibration": cal.get("kalibrasyon_stratejisi"),
                                  "landmarks": getattr(pose, "pose_landmarks", None)}
        if cmpp <= 0.0 or out["landmarks"] is None:
            return out
        lm = out["landmarks"].landmark
        vis = np.array([p.visibility for p in lm], np.float32)
        seg = self.models.get_semantic_map(image_bgr)
        person = largest_component((seg > 0) & (seg != SEG_BAG))
        rows = np.flatnonzero(person.any(axis=1))
        feet_visible = float(vis[[27, 28]].mean()) >= 0.5 and rows.size and rows[-1] < h - 3 and rows[0] > 2
        out["height_cm"] = float((rows[-1] - rows[0] + 1) * cmpp) if feet_visible else None

        torso = person & ~np.isin(seg, (SEG_LEFT_ARM, SEG_RIGHT_ARM))
        sh_y = 0.5 * (lm[11].y + lm[12].y) * h
        hip_y = 0.5 * (lm[23].y + lm[24].y) * h
        T = max(hip_y - sh_y, 40.0)
        cx = int(round(0.25 * (lm[11].x + lm[12].x + lm[23].x + lm[24].x) * w))
        band = max(2, int(0.01 * h))
        self.ansur.set_gender(gender)
        for key, (anchor, frac) in ROW_SPEC.items():
            y = int(round((sh_y if anchor == "sh" else hip_y) + frac * T))
            y0, y1 = max(0, y - band), min(h, y + band + 1)
            widths = run_widths_through_center(torso[y0:y1], cx)
            widths = widths[widths > 0]
            if widths.size == 0:
                out[key] = None
                continue
            width_cm = float(np.median(widths)) * cmpp
            out[key] = width_cm / self.ansur.circumference_to_width(1.0, ANSUR_PART[key])
        return out


def predict_garment(gt: dict, router) -> Dict[str, Optional[float]]:
    """Mankenin giydiği beden + kalıp için sistemin kıyafet tahmini (düz genişlik = çevre/2, boy)."""
    from .category_router import CategoryRouter

    mg = gt["model_gt"]
    worn = mg.get("worn_size")
    if not worn:
        return {}
    route = CategoryRouter.resolve_route(gt["garment_type"])
    is_male = gt.get("gender") == "Erkek"
    base_len = route.default_base_length_cm_male if is_male else route.default_base_length_cm_female
    um = {"chest": mg.get("chest_cm"), "waist": mg.get("waist_cm"), "hips": mg.get("hip_cm")}
    chart = router.compute_size_chart_comparison(
        gt["garment_type"], gt["fit_type_app"], gt["fabric_stretch_app"], gt.get("gender", "Kadın"),
        {k: v for k, v in um.items() if v}, 0.1, base_length_cm=base_len,
        model_worn_size=worn, selected_size=worn,
    )[worn]
    return {"chest_width_cm": chart["chest_3d_cm"] / 2.0, "waist_width_cm": chart["waist_3d_cm"] / 2.0,
            "hip_width_cm": chart["hips_3d_cm"] / 2.0, "length_cm": chart["length_cm"]}


def heatmap_self_consistency(gt: dict, router, landmarks, shape: Tuple[int, int], cm_per_px: float,
                             garment_bgra: Optional[np.ndarray]) -> Dict[str, object]:
    """Manken kendi bedenini giyiyor: ısı haritası bölgelerinin hiçbiri 'Dar / Gergin' olmamalı."""
    from .category_router import CategoryRouter
    from .nodes.heatmap import FitHeatmapNode, ease_label

    mg = gt["model_gt"]
    worn = mg.get("worn_size")
    um = {"chest": mg.get("chest_cm"), "waist": mg.get("waist_cm"), "hips": mg.get("hip_cm")}
    if not worn or not all(um.values()):
        return {}
    gender = gt.get("gender", "Kadın")
    garment = garment_bgra if garment_bgra is not None else np.full((64, 64, 4), 255, np.uint8)
    spec = router.compute_asymmetric_drape_scaling(
        garment, 0.0, float(gt["garment_gt"].get("length_cm") or 66.0), max(cm_per_px, 0.02), um,
        gt["garment_type"], gt["fit_type_app"], gt["fabric_stretch_app"], gender=gender, desired_size=worn,
    )
    route = CategoryRouter.resolve_route(gt["garment_type"])
    fit_key = CategoryRouter.fit_key_of(gt["fit_type_app"])
    tol, _ = FitHeatmapNode.get_stretch_tolerance_cm(gt["fabric_stretch_app"])
    lms = landmarks if landmarks is not None else canonical_landmarks()
    zones, _ = FitHeatmapNode._zones(route, lms, shape[0], shape[1], spec.extra_metrics, um, tol, "front")
    status = {nm: (round(float(e), 1), ease_label(float(e), fit_key, nm)) for nm, _, e, _, _ in zones}
    tight = [nm for nm, (_, lbl) in status.items() if lbl.startswith("Dar")]
    rec, _ = router.recommend_size(um, gender, gt["garment_type"], gt["fabric_stretch_app"])
    return {"pass": not tight, "tight_zones": tight, "zones": status, "recommended_size": rec,
            "recommend_matches_worn": rec == worn}


# ---------------------------------------------------------------------------
# Benchmark koşucusu
# ---------------------------------------------------------------------------
def iter_products(root: Path) -> Iterable[Tuple[Path, dict]]:
    for gt_path in sorted(Path(root).glob("*/ground_truth.json")):
        try:
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if gt.get("category") and gt.get("model_gt"):
            yield gt_path.parent, gt


def _read_bgra(path: Path) -> Optional[np.ndarray]:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.exists() else None
    if img is None:
        return None
    return img if img.ndim == 3 and img.shape[2] == 4 else cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)


MEASURE_TR = {"chest_width_cm": "Göğüs (düz)", "waist_width_cm": "Bel (düz)",
              "hip_width_cm": "Basen (düz)", "length_cm": "Boy"}


def garment_size_comparisons(gt: dict, router) -> List[Dict[str, object]]:
    """Ürünün beden tablosundaki HER beden için sistem tahmini vs DeFacto'nun gerçek ölçüsü (uzun format).
    Hem doğruluk oranının hem de ML düzeltme modelinin veri kaynağıdır."""
    from .category_router import CategoryRouter
    from .scraper.defacto import map_measurements, normalize_worn_size

    table = gt.get("size_table") or {}
    if not table or not gt.get("garment_type"):
        return []
    route = CategoryRouter.resolve_route(gt["garment_type"])
    is_male = gt.get("gender") == "Erkek"
    base_len = route.default_base_length_cm_male if is_male else route.default_base_length_cm_female
    mg, gg = gt["model_gt"], gt["garment_gt"]
    um = {k: v for k, v in {"chest": mg.get("chest_cm"), "waist": mg.get("waist_cm"), "hips": mg.get("hip_cm")}.items() if v}
    chart = router.compute_size_chart_comparison(
        gt["garment_type"], gt["fit_type_app"], gt["fabric_stretch_app"], gt.get("gender", "Kadın"), um, 0.1,
        base_length_cm=base_len, model_worn_size=mg.get("worn_size") or "M", selected_size="M")
    sizes = CategoryRouter.STANDARD_SIZE_TABLES["male" if is_male else "female"]
    out: List[Dict[str, object]] = []
    for size_raw, raw in table.items():
        size = normalize_worn_size(size_raw)
        if size not in chart:
            continue
        c = chart[size]
        pred = {"chest_width_cm": c["chest_3d_cm"] / 2.0, "waist_width_cm": c["waist_3d_cm"] / 2.0,
                "hip_width_cm": c["hips_3d_cm"] / 2.0, "length_cm": c["length_cm"]}
        for key, true_v in map_measurements(raw).items():
            if true_v is None or true_v <= 0:
                continue
            p = float(pred[key])
            err = p - float(true_v)
            out.append({
                "product_id": gt.get("product_id"), "product_name": gt.get("product_name"),
                "category": gt["category"], "sub_category": gt.get("sub_category"),
                "fit_type": gg.get("fit_type"), "gender": gt.get("gender"),
                "elastane_pct": float(gg.get("elastane_pct") or 0.0),
                "size_raw": size_raw, "size": size, "size_step": float(sizes[size]["step"]),
                "measure": key, "gt_cm": round(float(true_v), 2), "pred_cm": round(p, 2),
                "err_cm": round(err, 2), "abs_pct": round(abs(err) / float(true_v) * 100.0, 2),
                "hit5": bool(abs(err) <= PASS_TOL * float(true_v)),
            })
    return out


def accuracy_summary(rows: Sequence[Dict[str, object]], pred_key: str = "pred_cm",
                     true_key: str = "gt_cm") -> Dict[str, float]:
    """Doğruluk: ±%5 isabet oranı ve ortalama yüzde doğruluk (100 − MAPE)."""
    p = np.array([float(r[pred_key]) for r in rows if r.get(pred_key) is not None and r.get(true_key)], np.float64)
    t = np.array([float(r[true_key]) for r in rows if r.get(pred_key) is not None and r.get(true_key)], np.float64)
    if p.size == 0:
        return {"n": 0, "hit5_pct": math.nan, "pct_accuracy": math.nan, "mae_cm": math.nan, "bias_cm": math.nan}
    ape = np.abs(p - t) / np.abs(t)
    return {"n": int(p.size), "hit5_pct": round(float((ape <= PASS_TOL).mean() * 100.0), 1),
            "pct_accuracy": round(float(max(0.0, 100.0 - ape.mean() * 100.0)), 1),
            "mae_cm": round(float(np.abs(p - t).mean()), 2), "bias_cm": round(float((p - t).mean()), 2)}


def grouped_accuracy(rows: Sequence[Dict[str, object]], keys: Sequence[str], pred_key: str = "pred_cm") -> List[Dict[str, object]]:
    groups: Dict[Tuple, List[Dict[str, object]]] = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    return [{**dict(zip(keys, g)), **accuracy_summary(sub, pred_key)} for g, sub in sorted(groups.items(), key=lambda kv: str(kv[0]))]


def run_benchmark(root: Path, out_dir: Path, limit: Optional[int] = None, with_body: bool = True,
                  progress=None) -> Dict[str, object]:
    """`with_body=False`: fotoğraf işlemeyi atlar (hızlı, yalnız kıyafet ölçüleri + ısı haritası matematiği).
    `progress(i, n, mesaj)` arayüz ilerleme geri çağrısıdır."""
    from .category_router import CategoryRouter

    out_dir.mkdir(parents=True, exist_ok=True)
    body_est = BodyScaleEstimator(out_dir / "ipd_memory_blind.json") if with_body else None
    rows: List[Dict[str, object]] = []
    garment_rows: List[Dict[str, object]] = []
    view_pairs: List[Tuple[str, str]] = []
    products = list(iter_products(root))[:limit] if limit else list(iter_products(root))

    for i, (pdir, gt) in enumerate(products):
        if progress is not None:
            progress(i, len(products), f"{pdir.name} · {gt.get('product_name') or ''}")
        router = CategoryRouter(gender=gt.get("gender", "Kadın"))
        garment_rows.extend(garment_size_comparisons(gt, router))
        mg, gg = gt["model_gt"], gt["garment_gt"]
        row: Dict[str, object] = {"product_id": gt.get("product_id"), "category": gt["category"],
                                  "sub_category": gt.get("sub_category"), "fit_type": gg.get("fit_type"),
                                  "fit_source": gg.get("fit_source"), "gender": gt.get("gender"),
                                  "worn_size": mg.get("worn_size"), "worn_size_raw": mg.get("worn_size_raw"),
                                  "elastane_pct": gg.get("elastane_pct")}

        ref_path = next((pdir / n for n in ("olcu_ref.jpg", "on.jpg") if (pdir / n).exists()), None)
        img = cv2.imread(str(ref_path)) if ref_path else None
        body: Dict[str, object] = {}
        if img is not None and body_est is not None:
            body = body_est.estimate(img, gt.get("gender", "Kadın"), gt.get("demografi", "kadin"))
        row["ref_image"] = ref_path.name if ref_path else None
        row["cm_per_pixel"] = body.get("cm_per_pixel")
        for k in BODY_KEYS:
            row[f"gt_{k}"] = mg.get(k)
            row[f"pred_{k}"] = None if body.get(k) is None else round(float(body[k]), 2)

        garment = predict_garment(gt, router)
        for k in GARMENT_KEYS:
            row[f"gt_g_{k}"] = gg.get(k)
            row[f"pred_g_{k}"] = None if garment.get(k) is None else round(float(garment[k]), 2)

        shape = img.shape[:2] if img is not None else (1800, 1200)
        hm = heatmap_self_consistency(gt, router, body.get("landmarks"), shape,
                                      float(body.get("cm_per_pixel") or 0.1), _read_bgra(pdir / "duz_on.jpg"))
        row["heatmap_pass"] = hm.get("pass")
        row["heatmap_tight_zones"] = ";".join(hm.get("tight_zones", []))
        row["heatmap_zones"] = json.dumps(hm.get("zones", {}), ensure_ascii=False)
        row["recommended_size"] = hm.get("recommended_size")
        row["recommend_matches_worn"] = hm.get("recommend_matches_worn")
        rows.append(row)

        for r in gt.get("image_routing", []):
            site = site_view_label(r.get("site_perspective"))
            if site and r.get("view"):
                view_pairs.append((site, r["view"]))
        print(f"[Benchmark] {pdir.name}: {gt['category']}/{gg.get('fit_type')} "
              f"boy {row['pred_height_cm']} vs {row['gt_height_cm']} | heatmap "
              f"{'OK' if hm.get('pass') else 'DAR: ' + row['heatmap_tight_zones'] if hm else '-'}")

    summary = summarize(rows, view_pairs)
    summary["garment_accuracy"] = accuracy_summary(garment_rows)
    summary["garment_accuracy_by_measure"] = grouped_accuracy(garment_rows, ("category", "measure"))
    summary["garment_accuracy_by_fit"] = grouped_accuracy(garment_rows, ("category", "fit_type"))
    body_pairs = [{"pred_cm": r.get(f"pred_{k}"), "gt_cm": r.get(f"gt_{k}")} for r in rows for k in BODY_KEYS]
    summary["body_accuracy"] = accuracy_summary(body_pairs)
    summary["with_body"] = with_body
    _write_csv(out_dir / "benchmark_rows.csv", rows)
    _write_csv(out_dir / "garment_comparisons.csv", garment_rows)
    _write_csv(out_dir / "benchmark_summary.csv", summary["table"])
    _write_csv(out_dir / "fit_offset_suggestions.csv", summary["fit_offsets"])
    if progress is not None:
        progress(len(products), len(products), "tamamlandı")
    return {"rows": rows, "garment_rows": garment_rows, **summary}


def summarize(rows: List[Dict[str, object]], view_pairs: List[Tuple[str, str]]) -> Dict[str, object]:
    table: List[Dict[str, object]] = []

    def add(metric: str, measure: str, group_by: str, group: str, subset: List[Dict[str, object]], pk: str, tk: str):
        st = error_stats([r.get(pk) for r in subset], [r.get(tk) for r in subset])
        if st.n:
            table.append({"metric": metric, "measure": measure, "group_by": group_by, "group": group, **st.as_row()})

    groups = {"all": {"all": rows},
              "category": {c: [r for r in rows if r["category"] == c] for c in sorted({r["category"] for r in rows})},
              "fit_type": {f: [r for r in rows if r["fit_type"] == f] for f in FIT_ORDER}}
    for gb, gmap in groups.items():
        for g, subset in gmap.items():
            for k in BODY_KEYS:
                add("body_scale", k, gb, g, subset, f"pred_{k}", f"gt_{k}")
            for k in GARMENT_KEYS:
                add("garment_fit", k, gb, g, subset, f"pred_g_{k}", f"gt_g_{k}")

    # Kalıp tipi başına kalıntı: gerçek - tahmin (düz cm). Çevre bolluğu düzeltmesi = 2 x kalıntı.
    fit_offsets: List[Dict[str, object]] = []
    from .category_router import CategoryRouter

    for cat in sorted({r["category"] for r in rows}):
        for fit in FIT_ORDER:
            subset = [r for r in rows if r["category"] == cat and r["fit_type"] == fit]
            for k in GARMENT_KEYS:
                st = error_stats([r.get(f"pred_g_{k}") for r in subset], [r.get(f"gt_g_{k}") for r in subset])
                if not st.n:
                    continue
                residual = -st.bias
                zone = k.replace("_width_cm", "").replace("_cm", "")
                sub = "pants" if cat == "lower_body" else ("dress" if cat == "full_body" else "top")
                ease = CategoryRouter.get_fit_ease_spec(cat, sub, fit)
                ease_key = {"chest": "chest_ease", "waist": "waist_ease", "hip": "hips_ease", "length": "len_mod"}[zone]
                delta = residual if zone == "length" else 2.0 * residual
                fit_offsets.append({
                    "category": cat, "fit_type": fit, "zone": zone, "n": st.n,
                    "residual_gt_minus_pred_cm": round(residual, 2), "mae_cm": round(st.mae, 2),
                    "current_ease_cm": ease.get(ease_key), "suggested_delta_cm": round(delta, 2),
                    "suggested_ease_cm": round(float(ease.get(ease_key, 0.0)) + delta, 2),
                    "parameter": f"CategoryRouter.get_fit_ease_spec[{cat}/{sub}/{fit.lower()}].{ease_key}",
                })

    hm_rows = [r for r in rows if r.get("heatmap_pass") is not None]
    heatmap = {
        "n": len(hm_rows),
        "pass_rate": (sum(bool(r["heatmap_pass"]) for r in hm_rows) / len(hm_rows)) if hm_rows else math.nan,
        "size_rec_match_rate": (sum(bool(r["recommend_matches_worn"]) for r in hm_rows) / len(hm_rows))
        if hm_rows else math.nan,
        "tight_zone_counts": _count(z for r in hm_rows for z in str(r["heatmap_tight_zones"]).split(";") if z),
    }
    for gb, keyf in (("category", "category"), ("fit_type", "fit_type")):
        for g in sorted({str(r[keyf]) for r in hm_rows}):
            sub = [r for r in hm_rows if str(r[keyf]) == g]
            table.append({"metric": "heatmap_consistency", "measure": "pass", "group_by": gb, "group": g,
                          "n": len(sub), "pass5_pct": round(100.0 * sum(bool(r["heatmap_pass"]) for r in sub) / len(sub), 1)})
    views = {"n": len(view_pairs),
             "accuracy": (sum(a == b for a, b in view_pairs) / len(view_pairs)) if view_pairs else math.nan,
             "confusion": _count(f"{a}->{b}" for a, b in view_pairs)}
    return {"table": table, "fit_offsets": fit_offsets, "heatmap": heatmap, "view_classifier": views}


def _count(items: Iterable[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for it in items:
        out[it] = out.get(it, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def format_console(result: Dict[str, object]) -> str:
    def fmt(v):
        return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else (f"{v:.2f}" if isinstance(v, float) else str(v))

    ga, ba = result.get("garment_accuracy", {}), result.get("body_accuracy", {})
    lines = ["DOĞRULUK ÖZETİ (sistem tahmini vs DeFacto gerçek ölçüsü)",
             f"   Kıyafet ölçüleri (tüm bedenler): n={ga.get('n')}  ±%5 isabet={fmt(ga.get('hit5_pct'))}%  "
             f"ortalama % doğruluk={fmt(ga.get('pct_accuracy'))}%  MAE={fmt(ga.get('mae_cm'))} cm",
             f"   Manken vücut ölçüleri (fotoğraftan): n={ba.get('n')}  ±%5 isabet={fmt(ba.get('hit5_pct'))}%  "
             f"ortalama % doğruluk={fmt(ba.get('pct_accuracy'))}%"]
    for r in result.get("garment_accuracy_by_measure", []):
        lines.append(f"     {r['category']:<11} {MEASURE_TR.get(r['measure'], r['measure']):<12} n={r['n']:<4} "
                     f"±%5={fmt(r['hit5_pct']):>6}%  %doğruluk={fmt(r['pct_accuracy']):>6}%  bias={fmt(r['bias_cm'])} cm")
    hdr = f"{'metrik':<12} {'ölçü':<16} {'grup':<22} {'n':>4} {'MAE':>7} {'RMSE':>7} {'bias':>7} {'±5%':>6}"
    for metric, title in (("body_scale", "1) VÜCUT ÖLÇEĞİ HATASI (cm)"), ("garment_fit", "2) KIYAFET KALIP SAPMASI (cm)")):
        lines += ["", title, hdr, "-" * len(hdr)]
        for r in result["table"]:
            if r["metric"] == metric:
                lines.append(f"{metric[:12]:<12} {r['measure']:<16} {r['group_by'] + ':' + str(r['group']):<22} "
                             f"{r['n']:>4} {fmt(r.get('mae')):>7} {fmt(r.get('rmse')):>7} {fmt(r.get('bias')):>7} "
                             f"{fmt(r.get('pass5_pct')):>6}")
    lines += ["", "   Kalıp bolluğu düzeltme önerileri (gerçek - tahmin):"]
    for r in result["fit_offsets"]:
        lines.append(f"   {r['category']:<11} {r['fit_type']:<9} {r['zone']:<7} n={r['n']:<3} "
                     f"kalıntı={r['residual_gt_minus_pred_cm']:+.2f}cm → {r['parameter']}: "
                     f"{r['current_ease_cm']} → {r['suggested_ease_cm']}")
    hm = result["heatmap"]
    lines += ["", "3) ISI HARİTASI ÖZ-TUTARLILIĞI (manken kendi bedeninde kırmızı bölge olmamalı)",
              f"   n={hm['n']}  geçme={fmt(100 * hm['pass_rate'] if hm['n'] else None)}%  "
              f"beden önerisi=giydiği beden: {fmt(100 * hm['size_rec_match_rate'] if hm['n'] else None)}%  "
              f"dar bölgeler={hm['tight_zone_counts']}"]
    vc = result["view_classifier"]
    lines += ["", f"Görsel yön sınıflandırıcı (site etiketine göre): n={vc['n']} doğruluk="
                  f"{fmt(100 * vc['accuracy'] if vc['n'] else None)}%  karışıklık={vc['confusion']}"]
    return "\n".join(lines)
