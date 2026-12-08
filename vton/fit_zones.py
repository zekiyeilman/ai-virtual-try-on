"""Bölgesel uyum — tek doğruluk kaynağı (web 3B Uyum ekranı + ısı haritası).

Saf fonksiyonlar: model yüklemez, görüntü işlemez. Isı haritası (`nodes/heatmap.py`) aynı ilkelleri
(`effective_ease`, `ease_label`, `zone_waist_body`, renk durakları) kullanır; eşitlik `tests/test_fit_zones.py`'de.

Kurallar:
- Etkin pay = ham pay (kıyafet − vücut); darlıkta kumaş + tasarım esnemesi (`stretch_frac` × vücut) en çok 0'a çeker.
  Tasarım esnemesi: mankenin giydiği bedende kıyafet vücudundan darsa kumaş en az o kadar esner (kanıtlı).
- Bel (alt giyim): ürün adı yüksek bel ise doğal bel; değilse kemerin oturduğu hiza (manken ölçüsünden
  `waistband_rise`, yoksa `NORMAL_RISE`).
- Kaynak: "tablo" (ürün ölçü tablosu, düz ölçü ×2), "≈ tahmin" (kalıp/standart beden ya da çağıranın verdiği
  tahmin), "veri yok" (kullanıcı ölçüsü eksik → etiket uydurulmaz).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

# BGR renk durakları: (bolluk_cm, renk) — ısı haritasıyla ortak
EASE_STOPS: List[Tuple[float, Tuple[int, int, int]]] = [
    (-8.0, (30, 20, 200)),
    (-3.0, (40, 40, 245)),
    (0.0, (20, 150, 255)),
    (3.0, (40, 215, 245)),
    (7.0, (90, 225, 150)),
    (12.0, (70, 200, 60)),
    (22.0, (150, 170, 20)),
]
LOOSE_LIMIT = {"skinny": 6.0, "slim": 10.0, "regular": 16.0, "oversize": 32.0}
HIGH_RISE_WORDS = ("yüksek bel", "yuksek bel", "high waist", "high rise", "yüksek belli")
NORMAL_RISE = 0.3   # manken ölçüsü yokken normal bel kemeri: bel→kalça yolunun ~%30'u
_TAGS = {"Dar / Gergin": "dar", "Tam / Saran": "tam", "Rahat": "rahat", "Bol (kalıba uygun)": "bol",
         "Çok Bol": "bol", "Tasarım genişliği (serbest)": "serbest"}
_PARTS = {"GÖĞÜS": "chest", "BEL": "waist", "KALÇA": "hips"}


def ease_to_bgr(ease_cm) -> np.ndarray:
    """Vektörel bolluk(cm) → BGR renk (N,3) float32."""
    e = np.asarray(ease_cm, dtype=np.float32)
    xs = np.array([s[0] for s in EASE_STOPS], dtype=np.float32)
    cols = np.array([s[1] for s in EASE_STOPS], dtype=np.float32)
    return np.stack([np.interp(e, xs, cols[:, c]) for c in range(3)], axis=-1).astype(np.float32)


def ease_label(ease_cm: float, fit_key: str, zone: str = "") -> str:
    if zone in ("PAÇA", "ETEK UCU"):
        return "Tasarım genişliği (serbest)"
    if ease_cm < -2.0:
        return "Dar / Gergin"
    if ease_cm < 2.0:
        return "Tam / Saran"
    loose_lim = LOOSE_LIMIT.get(fit_key, 16.0)
    if ease_cm <= loose_lim * 0.55:
        return "Rahat"
    if ease_cm <= loose_lim:
        return "Bol (kalıba uygun)"
    return "Çok Bol"


def zone_label(ease_cm: float, fit_key: str, zone: str = "") -> Tuple[str, str]:
    """(kısa etiket: dar/tam/rahat/bol/serbest, ısı haritasındaki metin)."""
    text = ease_label(ease_cm, fit_key, zone)
    return _TAGS[text], text


def effective_ease(garment_cm: float, body_cm: float, stretch_frac: Optional[float], stretch_tol_cm: float = 0.0) -> float:
    """Bolluk artmaz; darlık esneme payıyla (vücut çevresine oranlı) en çok 0'a çekilir."""
    d = float(garment_cm) - float(body_cm)
    if d >= 0:
        return d
    if stretch_frac is not None:
        return min(0.0, d + float(stretch_frac) * float(body_cm))
    return d + 0.5 * float(stretch_tol_cm)


def is_high_rise(product_name: str) -> bool:
    from .hd_mask import tr_lower

    n = tr_lower(product_name or "")
    return any(k in n for k in HIGH_RISE_WORDS)


def waistband_rise(garment_waist_at_worn: Optional[float], model_meta: Optional[dict],
                   fabric_stretch: str = "") -> Optional[float]:
    """Kemerin oturduğu yükseklik (0 = doğal bel, 1 = kalça), mankenin giydiği bedenin kemeri mankene tam
    oturur varsayımıyla. Manken beli/kalçası ya da kemer ölçüsü yoksa None."""
    from .category_router import CategoryRouter

    m = model_meta or {}
    mw, mh = m.get("waist_cm"), m.get("hip_cm")
    if not garment_waist_at_worn or not mw or not mh or mh - mw < 8:
        return None
    g_eff = float(garment_waist_at_worn) - CategoryRouter.stretch_tolerance_cm(fabric_stretch) * 0.5
    return float(np.clip((g_eff - mw) / (mh - mw), 0.0, 1.0))


def zone_waist_body(user_waist: float, user_hip: float, product_name: str, rise: Optional[float]) -> Tuple[float, str]:
    """Alt giyimde BEL bölgesinin vücut çevresi ve dayanağı."""
    if is_high_rise(product_name):
        return float(user_waist), "doğal bel"
    r = NORMAL_RISE if rise is None else float(rise)
    return float(user_waist) + r * (float(user_hip) - float(user_waist)), "kemer hizası"


def sold_sizes(size_table: Optional[dict]) -> Optional[set]:
    """Ürünün sattığı sistem bedenleri (XS–XXL); tablo yoksa None (kısıt yok)."""
    from .scraper.defacto import normalize_worn_size

    if not size_table:
        return None
    out = {normalize_worn_size(k) for k, row in size_table.items() if row}
    return {s for s in out if s} or None


def product_chart(product_record: Optional[dict], category: str, fit_type: str, fabric_stretch: str,
                  gender: str, user: Dict[str, float], use_ml: bool = True, ref_photo: Optional[str] = None):
    """Motorla aynı beden tablosu: XS–XXL için kıyafet 3B çevreleri (ürün tablosu → öğrenilmiş tahmin → fizik).
    Öğrenilmiş model `out/models/*.joblib` (CPU, önbellekli); görüntü modeli yüklemez. → (chart, resolver)."""
    from .category_router import CategoryRouter
    from .garment_dims import GarmentDimsResolver

    rec = product_record or {}
    resolver = GarmentDimsResolver(rec, use_ml=use_ml, ref_photo=ref_photo)
    router = CategoryRouter(gender=gender)
    router.garment_dims_resolver = resolver if resolver.active else None
    worn = (rec.get("model_gt") or {}).get("worn_size")
    chart = router.compute_size_chart_comparison(category, fit_type, fabric_stretch, gender, user, 0.1,
                                                 model_worn_size=CategoryRouter.normalize_size_label(worn or "M"),
                                                 selected_size="M")
    return chart, resolver


def recommend_from_chart(chart: dict, category: str, fit_type: str, fabric_stretch: str, gender: str,
                         user: Dict[str, float], model_meta: Optional[dict], waist_at_worn: Optional[float],
                         standard_size: str, sold: Optional[set] = None,
                         has_table: bool = True) -> Optional[dict]:
    """Ürüne özgü öneri (motor `recommend_for_product` ile web aynı fonksiyonu çağırır).
    Manken bedeni varsa tasarlanan bolluk (kıyafet(manken bedeni) − manken vücudu); yoksa ve tablo varsa kalıbın
    amaçladığı bolluk. Yalnız ürünün sattığı bedenler puanlanır. → {size, costs, look_size, design_stretch,
    rise, basis} ya da None (genel tabloya düşülür)."""
    from .category_router import CategoryRouter
    from .garment_dims import ANCHOR_MEASURES

    meta = model_meta or {}
    route = CategoryRouter.resolve_route(category)
    cat = route.canonical_category
    if sold:
        chart = {s: c for s, c in chart.items() if s in sold or s == CategoryRouter.normalize_size_label(meta.get("worn_size") or "")}
    parts_map = {"chest_3d": "chest", "waist_3d": "waist", "hips_3d": "hips"}
    parts = [parts_map[k] for k in ANCHOR_MEASURES.get(cat, ()) if k in parts_map]
    tol = CategoryRouter.stretch_tolerance_cm(fabric_stretch)
    user_b0 = {k: float(user[k]) for k in ("chest", "waist", "hips") if user and user.get(k)}
    if not meta.get("worn_size"):
        if not has_table:
            return None
        spec = CategoryRouter.get_fit_ease_spec(cat, route.sub_category, fit_type)
        targets = {p: float(spec[f"{p}_ease"]) for p in parts}
        user_b = {k: user_b0[k] for k in parts if k in user_b0}
        rec = CategoryRouter.recommend_by_design_ease(chart, None, {}, user_b, parts, gender, tol,
                                                      standard_size=standard_size, design_targets=targets)
        if not rec:
            return None
        return {"size": rec["size"], "costs": rec["costs"], "look_size": None, "design_stretch": 0.0,
                "rise": None, "basis": "kalıp bolluğu (ürün tablosu)"}
    worn = CategoryRouter.normalize_size_label(meta["worn_size"])
    if worn not in chart:
        return None
    rise = waistband_rise(waist_at_worn, meta, fabric_stretch) if cat == "lower_body" else 0.0
    r0 = 0.0 if rise is None else rise

    def body(src, part):
        w, h = src.get("waist"), src.get("hips")
        if part == "waist" and cat == "lower_body" and w and h:
            return w + r0 * (h - w)
        return src.get(part)

    model_b = {"chest": meta.get("chest_cm"), "waist": meta.get("waist_cm"), "hips": meta.get("hip_cm")}
    ref_b = dict(CategoryRouter.STANDARD_SIZE_TABLES["male" if "erkek" in str(gender).lower() else "female"].get(worn, {}))
    adj = {p: {q: body(src, q) for q in parts} for p, src in (("m", model_b), ("u", user_b0), ("r", ref_b))}
    rec = CategoryRouter.recommend_by_design_ease(chart, worn, adj["m"], adj["u"], parts, gender, tol,
                                                  standard_size=standard_size, ref_body=adj["r"])
    if not rec:
        return None
    # mankende gözlenen negatif bolluk = kumaşın kanıtlı esnemesi (ısı haritası öneriyle çelişmesin)
    design = CategoryRouter.design_stretch_frac(chart[worn], adj["m"], parts)
    return {"size": rec["size"], "costs": rec["costs"], "look_size": rec["look_size"], "design_stretch": design,
            "rise": rise, "basis": "tasarlanan bolluk (manken bedeni)"}


def compute_fit_zones(product_record: Optional[dict], size: str, user: Dict[str, float], category: str,
                      fit_type: str = "", fabric_stretch: str = "", product_name: str = "",
                      gender: str = "Kadın", garment_cm: Optional[Dict[str, float]] = None,
                      use_ml: bool = True, ref_photo: Optional[str] = None) -> dict:
    """Seçilen beden için bölge başına uyum + ürüne özgü öneri (motorla birebir aynı yol).

    product_record: DeFacto/Koton kaydı ({size_table, model_gt{waist_cm, hip_cm, chest_cm, worn_size}}) ya da None.
    user: {"chest", "waist", "hips"} (cm, 3B çevre; waist = doğal bel). category: "upper_body" | "lower_body" |
    "full_body" ya da arayüz adı. use_ml / ref_photo: motorun `use_ml_correction` ve manken fotoğrafı
    (olcu_ref.jpg) — aynı değerler aynı sonucu verir. garment_cm: bölge değerini elle ezmek için (3B çevre).

    Dönüş: {"size", "category", "fit_key", "zones": [ {bolge, vucut_cm, urun_cm, ham_pay, etkin_pay, etiket,
    durum, renk_degeri, renk_hex, kaynak} ], "recommended", "costs", "recommendation_basis", "look_size",
    "design_stretch", "stretch_frac", "waist_basis", "waist_body_cm", "rise", "sold_sizes", "chart"}.
    Sayılar cm, 1 ondalık; veri yoksa None. costs yalnız ürünün sattığı bedenleri içerir.
    """
    from .category_router import CategoryRouter
    from .garment_dims import SOURCE_TABLE

    rec = product_record or {}
    name = product_name or rec.get("product_name") or ""
    route = CategoryRouter.resolve_route(category)
    cat = route.canonical_category
    size = CategoryRouter.normalize_size_label(size)
    fit_key = CategoryRouter.fit_key_of(fit_type)
    meta = dict(rec.get("model_gt") or {})
    um = {k: float(user[k]) for k in ("chest", "waist", "hips") if user and user.get(k)}

    chart, resolver = product_chart(rec, category, fit_type, fabric_stretch, gender, um, use_ml, ref_photo)
    meta = resolver.model_meta or meta
    sold = sold_sizes(resolver.size_table)
    router = CategoryRouter(gender=gender)
    std = router.recommend_size(um, gender, cat, fabric_stretch)[0]
    out = None
    if resolver.active:
        out = recommend_from_chart(chart, category, fit_type, fabric_stretch, gender, um, meta,
                                   resolver.waist_at_worn(route), std, sold=sold, has_table=bool(resolver.size_table))
    if out:
        recommended, costs, basis = out["size"], out["costs"], out["basis"]
        design, rise, look = float(out["design_stretch"]), out["rise"], out["look_size"]
    else:
        recommended, costs = router.recommend_size(um, gender, cat, fabric_stretch)
        basis, design, rise, look = "standart beden tablosu", 0.0, None, None
    stretch = max(CategoryRouter.stretch_capacity_frac(fabric_stretch, name), design)

    waist_body, waist_basis = None, "doğal bel"
    if um.get("waist"):
        waist_body = um["waist"]
        if cat == "lower_body" and um.get("hips"):
            waist_body, waist_basis = zone_waist_body(um["waist"], um["hips"], name, rise)

    row = chart.get(size, {})
    src_of = row.get("dims_source") or {}
    parts_all = ("waist", "hips") if cat == "lower_body" else ("chest", "waist", "hips")
    zones = []
    for zname, p in _PARTS.items():
        if p not in parts_all:
            continue
        g = row.get(f"{p}_3d_cm")
        src = "tablo" if str(src_of.get(f"{p}_3d", "")).startswith(SOURCE_TABLE) else "≈ tahmin"
        if garment_cm and garment_cm.get(p):
            g, src = float(garment_cm[p]), "≈ tahmin"
        b = waist_body if p == "waist" else um.get(p)
        if g is None or b is None:
            zones.append({"bolge": zname, "vucut_cm": None if b is None else round(b, 1),
                          "urun_cm": None if g is None else round(float(g), 1), "ham_pay": None, "etkin_pay": None,
                          "etiket": None, "durum": None, "renk_degeri": None, "renk_hex": None, "kaynak": "veri yok"})
            continue
        g = float(g)
        e = effective_ease(g, b, stretch)
        tag, text = zone_label(e, fit_key, zname)
        bgr = ease_to_bgr(np.array([e]))[0]
        zones.append({"bolge": zname, "vucut_cm": round(b, 1), "urun_cm": round(g, 1), "ham_pay": round(g - b, 1),
                      "etkin_pay": round(e, 1), "etiket": tag, "durum": text, "renk_degeri": round(e, 1),
                      "renk_hex": "#{:02x}{:02x}{:02x}".format(int(bgr[2]), int(bgr[1]), int(bgr[0])),
                      "kaynak": src})

    keep = ("chest_3d_cm", "waist_3d_cm", "hips_3d_cm", "length_cm")
    return {"size": size, "category": cat, "fit_key": fit_key, "zones": zones,
            "recommended": recommended, "costs": costs, "recommendation_basis": basis, "look_size": look,
            "design_stretch": round(design, 4), "stretch_frac": round(float(stretch), 4),
            "waist_basis": waist_basis, "waist_body_cm": None if waist_body is None else round(waist_body, 1),
            "rise": None if rise is None else round(float(rise), 3),
            "sold_sizes": sorted(sold) if sold else None,
            "chart": {s: {k: c.get(k) for k in keep} for s, c in chart.items()}}
