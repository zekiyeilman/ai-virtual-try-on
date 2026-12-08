"""Uyum özeti: motorun bölge satırlarını arayüz biçimine çevirir ve sade Türkçe açıklama üretir.

Eşikler motorun `VTONEngine.fit_summary` kuralıyla aynıdır: çevre farkı < -tolerans → dar; ≤ 6 cm → tam/saran;
≤ 16 cm → rahat; üstü → bol/oversize. Tolerans kumaş esnekliğinden gelir (0 / 3 / 6 / 10 cm).
"""
from __future__ import annotations

from typing import Dict, List, Optional

STATUS_LABEL = {"dar": "Dar", "tam": "Tam oturur", "rahat": "Rahat", "bol": "Bol / oversize"}
ZONE_KEYS = {"Göğüs": "chest", "Bel": "waist", "Basen": "hips", "Boy": "length"}
_ORDER = {"dar": 0, "tam": 1, "rahat": 2, "bol": 3}


def stretch_tolerance_cm(stretch: Optional[str]) -> float:
    """CategoryRouter.stretch_tolerance_cm ile aynı kural (torch yüklememek için kopya)."""
    fs = str(stretch or "").lower()
    if "yüksek" in fs or "10" in fs or "tayt" in fs:
        return 10.0
    if "orta" in fs or "5" in fs or "8" in fs or "triko" in fs:
        return 6.0
    if "az" in fs or "2" in fs or "3" in fs or "süprem" in fs:
        return 3.0
    return 0.0


_SIZE_ALIASES = {"XXS": "XS", "XS": "XS", "32": "XS", "34": "XS", "XS/34": "XS", "24": "XS", "25": "XS", "S": "S", "36": "S",
                 "S/36": "S", "26": "S", "27": "S", "M": "M", "38": "M", "M/38": "M", "28": "M", "29": "M", "L": "L", "40": "L",
                 "L/40": "L", "30": "L", "31": "L", "XL": "XL", "42": "XL", "XL/42": "XL", "XXL": "XXL", "2XL": "XXL",
                 "3XL": "XXL", "44": "XXL", "46": "XXL", "2XL/44": "XXL"}     # CategoryRouter.SIZE_ALIASES kopyası
LETTERS = ["XS", "S", "M", "L", "XL", "XXL"]


def letter_sizes(sizes: List[str]) -> List[str]:
    """Ürün bedenleri (32…46 gibi) analizin harf bedenlerine (XS–XXL) çevrilir; sıra korunur, yineleme atılır."""
    got = {_SIZE_ALIASES.get(str(x).strip().upper(), str(x)) for x in sizes or []}
    out = [x for x in LETTERS if x in got]
    return out or list(sizes or [])


def effective_ease_cm(ease_cm: float, stretch: Optional[str]) -> float:
    """Isı haritasıyla (vton/nodes/heatmap.py → eff) aynı kural: pozitif bolluk olduğu gibi; negatifte kumaş esnekliği
    (toleransın yarısı) darlığı en çok 0'a kadar çeker."""
    if ease_cm >= 0:
        return float(ease_cm)
    return min(0.0, float(ease_cm) + 0.5 * stretch_tolerance_cm(stretch))


def with_effective(by_size: Optional[dict], stretch: Optional[str]) -> Optional[dict]:
    """Analiz satırlarına eff_ease_cm ekler (eski önbellekli analizlerde de)."""
    if not by_size:
        return by_size
    out = {}
    for s, rows in (by_size or {}).items():
        out[s] = [({**r, "eff_ease_cm": round(effective_ease_cm(r["ease_cm"], stretch), 1)} if r.get("ease_cm") is not None else r)
                  for r in rows or []]
    return out


def status_code(ease_cm: float, tol: float) -> str:
    if ease_cm < -tol:
        return "dar"
    if ease_cm <= 6.0:
        return "tam"
    if ease_cm <= 16.0:
        return "rahat"
    return "bol"


def normalize_rows(rows: List[dict], stretch: Optional[str]) -> List[dict]:
    """Motor satırları (düz yarım ölçüler) → çevre cinsinden bölge satırları."""
    tol = stretch_tolerance_cm(stretch)
    out = []
    for r in rows or []:
        zone = str(r.get("measure"))
        key = ZONE_KEYS.get(zone, zone.lower())
        used = r.get("used")
        us = str(r.get("used_src", ""))
        # motor, manken fotoğrafı olmayan tahminleri "(fotoğrafsız: düşük güven)" diye etiketler → arayüzde "≈ yaklaşık"
        src = "tablo" if us.startswith("ürün ölçü tablosu") else "fizik" if us.startswith("fizik") else "yaklasik" if ("fotoğrafsız" in us or "düşük güven" in us) else "tahmin"
        if key == "length":
            out.append({"zone": zone, "key": key, "garment_cm": used, "source": src})
            continue
        if used is None or r.get("body") is None:
            continue
        ease = float(r.get("ease_cm", 2 * (used - r["body"])))
        code = status_code(ease, tol)
        out.append({"zone": zone, "key": key, "garment_cm": round(2 * float(used), 1),
                    "body_cm": round(2 * float(r["body"]), 1), "ease_cm": round(ease, 1),
                    "status": code, "status_label": STATUS_LABEL[code], "source": src})
    return out


def overall(rows: List[dict]) -> Optional[str]:
    codes = [r["status"] for r in rows if r.get("status")]
    if not codes:
        return None
    if "dar" in codes:
        return "dar"
    if all(c == "bol" for c in codes):
        return "bol"
    if "rahat" in codes or "bol" in codes:
        return "rahat"
    return "tam"


def _cm(v: float) -> str:
    return f"{abs(v):.0f}".replace(".", ",")


def _main_ease(rows: Optional[List[dict]]) -> Optional[float]:
    """Bedenin ana bölgesindeki bolluk (cm): ilk ölçülü satır (üstte göğüs, altta bel)."""
    for r in rows or []:
        if "ease_cm" in r:
            return float(r["ease_cm"])
    return None


def _sgn(v: float) -> str:
    return f"{'+' if v >= 0 else '−'}{abs(v):.0f}"


def _why(size, rows, recommended, model_look, ctx) -> Optional[str]:
    """'Neden bu beden?' metni. Üç ayrı sayı karıştırılmasın diye hepsi cm olarak yazılır:
    önerilen bedendeki bolluk (ürünün tasarlanan bolluğu), mankendeki bolluk (fotoğraf) ve mankenle aynı
    bolluğu veren beden (look)."""
    if not recommended:
        return None
    rec_ease = ctx.get("rec_ease")
    out = []
    same = str(recommended).upper() == str(size).upper()
    if same:
        out.append(f"Seçtiğin beden önerimizle aynı ({recommended})" +
                   (f": ürünün tasarlanan bolluğu sende {_sgn(rec_ease)} cm pay verir." if rec_ease is not None else "."))
    else:
        out.append(f"Önerimiz {recommended}" +
                   (f" ({_sgn(rec_ease)} cm pay)" if rec_ease is not None else "") +
                   ": ürünün tasarlanan bolluğu senin ölçülerinde en iyi bu bedende oluşuyor.")
    look = (model_look or {}).get("size")
    worn = (model_look or {}).get("worn")
    if look and worn and str(look).upper() != str(recommended).upper():
        m_ease, l_ease = ctx.get("model_ease"), ctx.get("look_ease")
        t = f"Fotoğraftaki manken {worn} giymiş"
        if m_ease is not None:
            t += f" ve ürün onda {_sgn(m_ease)} cm pay bırakıyor"
        t += f"; sende birebir aynı bolluk için {look}" + (f" ({_sgn(l_ease)} cm pay)" if l_ease is not None else "")
        t += " gerekir. Mankendeki kadar bol bir görünüm istiyorsan onu dene."
        out.append(t)
    return " ".join(out)


def explain(size: str, rows: List[dict], recommended: Optional[str], stretch: Optional[str],
            model_look: Optional[dict] = None, fit_label: Optional[str] = None, ctx: Optional[dict] = None) -> Dict[str, object]:
    """'Bu beden sana nasıl?' kartı: başlık + bölge cümleleri + öneri gerekçesi."""
    code = overall(rows)
    heads = {"dar": f"{size} beden sana dar gelir", "tam": f"{size} beden tam oturur",
             "rahat": f"{size} beden rahat durur", "bol": f"{size} beden bol durur"}
    headline = heads.get(code, f"{size} beden için ölçü bilgisi sınırlı")
    lines: List[str] = []
    tol = stretch_tolerance_cm(stretch)
    for r in rows:
        if r.get("key") == "length" and r.get("garment_cm"):
            lines.append(f"Boy: ürün {r['garment_cm']:.0f} cm.")
            continue
        if "ease_cm" not in r:
            continue
        e = r["ease_cm"]
        if r["status"] == "dar":
            msg = f"{r['zone']}: ürün {r['garment_cm']:.0f} cm, sen {r['body_cm']:.0f} cm — {_cm(e)} cm dar"
            msg += f"; kumaş yaklaşık {tol:.0f} cm esner." if tol else "; kumaş esnemez."
        elif r["status"] == "tam":
            msg = f"{r['zone']}: vücuduna yakın ({'+' if e >= 0 else '−'}{_cm(e)} cm), saran bir oturuş."
        elif r["status"] == "rahat":
            msg = f"{r['zone']}: {_cm(e)} cm pay — rahat hareket alanı."
        else:
            msg = f"{r['zone']}: {_cm(e)} cm pay — bol, dökümlü görünüm."
        lines.append(msg)
    why = _why(size, rows, recommended, model_look, ctx or {})
    return {"size": size, "verdict": code, "headline": headline, "lines": lines, "why": why,
            "fit_label": fit_label}


def summarize(analysis: Optional[dict], size: str, stretch: Optional[str], fit_label: Optional[str] = None) -> dict:
    """Depodaki analiz kaydından (by_size + recommended) seçilen beden için kart."""
    analysis = analysis or {}
    rows = (analysis.get("by_size") or {}).get(size) or []
    rec = analysis.get("recommended")
    by = analysis.get("by_size") or {}
    look = analysis.get("model_look") or {}
    ctx = {"rec_ease": _main_ease(by.get(rec)) if rec else None,
           "look_ease": _main_ease(by.get(look.get("size"))) if look.get("size") else None}
    worn_rows, mchest = by.get(look.get("worn")), look.get("model_chest")
    if worn_rows and mchest:       # manken ölçüsü yalnız göğüs için kayıtlı: üst giyimde mankendeki bolluk
        g = next((r.get("garment_cm") for r in worn_rows if r.get("key") in ("chest", None) and r.get("garment_cm")), None)
        if g:
            ctx["model_ease"] = float(g) - float(mchest)
    card = explain(size, rows, rec, stretch, look or None, fit_label, ctx)
    card["rows"] = rows
    card["recommended"] = rec
    card["standard"] = analysis.get("standard")
    return card


# ---- Tek doğruluk kaynağı: vton.fit_zones (model yüklemez; ısı haritasıyla aynı kural) ----
def table_lengths(record: Optional[dict], size: str) -> Dict[str, Optional[float]]:
    """Ürün ölçü tablosundan seçilen bedenin 'Önden uzunluk' ve 'Kol uzunluğu' değerleri (cm); yoksa None."""
    from vton.garment_dims import pick_table_row
    from vton.scraper.defacto import norm_tr

    out: Dict[str, Optional[float]] = {"length_cm": None, "sleeve_cm": None}
    picked = pick_table_row((record or {}).get("size_table") or {}, size)
    if picked is None:
        return out
    for name, v in picked[1].items():
        n = norm_tr(name)
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if n.startswith("onden uzunluk") and out["length_cm"] is None:
            out["length_cm"] = v
        elif n.startswith("kol uzunlugu") and out["sleeve_cm"] is None:
            out["sleeve_cm"] = v
    return out


def _ref_photo(prod_id: str) -> Optional[str]:
    from . import config

    for root in (config.DATASET_DIR, config.PRODUCTS_DIR):
        for nm in ("olcu_ref.jpg", "on.jpg", "duz_on.jpg"):
            p = root / str(prod_id) / nm
            if p.is_file():
                return str(p)
    return None


_ZONE_CACHE: Dict[tuple, dict] = {}


def zones_for(record: Optional[dict], profile: dict, sizes: List[str], prod_id: Optional[str] = None) -> Dict[str, dict]:
    """Her beden için compute_fit_zones sonucu (+ tablo boyları). Profil ölçüsü yoksa boş."""
    from vton.fit_zones import compute_fit_zones

    rec = record or {}
    user = {k: float(profile[k]) for k in ("chest", "waist", "hips") if profile.get(k)}
    if not user:
        return {}
    out = {}
    ref = _ref_photo(prod_id) if prod_id else None
    for s in sizes:
        ck = _ckey(prod_id, profile, s)
        if prod_id and ck in _ZONE_CACHE:
            out[s] = _ZONE_CACHE[ck]
            continue
        try:
            z = compute_fit_zones(rec, s, user, rec.get("garment_type") or rec.get("category") or "",
                                  fit_type=rec.get("fit_type_app") or "", fabric_stretch=rec.get("fabric_stretch_app") or "",
                                  product_name=rec.get("product_name") or "", gender=profile.get("gender") or "Kadın",
                                  use_ml=True, ref_photo=ref)
        except Exception as e:  # tek beden hatası diğerlerini düşürmesin
            print(f"[zones] {s}: {e}")
            continue
        z.update(table_lengths(rec, s))
        out[s] = z
        if prod_id:
            _ZONE_CACHE[ck] = z
    return out


_BADGE_CACHE: Dict[tuple, Optional[dict]] = {}


def fit_badge(prod_id: str, record: Optional[dict], profile: dict) -> Optional[dict]:
    """Gardırop kartı: önerilen beden + o bedendeki genel uyum (arayüz başlığıyla aynı kural)."""
    key = (prod_id, profile.get("id"), tuple(profile.get(k) for k in ("chest", "waist", "hips")))
    if key in _BADGE_CACHE:
        return _BADGE_CACHE[key]
    out = None
    first = zones_for(record, profile, ["M"], prod_id).get("M")
    if first and first.get("recommended"):
        rec = first["recommended"]
        z = first if rec == "M" else (zones_for(record, profile, [rec], prod_id) or {}).get(rec)
        tags = [r["etiket"] for r in (z or {}).get("zones", []) if r.get("etiket")]
        if tags:
            label = ("dar" if "dar" in tags else "bol" if all(t in ("bol", "serbest") for t in tags)
                     else "rahat" if ("rahat" in tags or "bol" in tags) else "tam")
            out = {"size": rec, "fit": label}
    _BADGE_CACHE[key] = out
    return out


# ---- Arka plan ön hesaplama (ilk çağrı yavaş: ML modelleri yüklenir) ----
import threading
from concurrent.futures import ThreadPoolExecutor

_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zones")
_FG = ThreadPoolExecutor(max_workers=2, thread_name_prefix="zones-fg")
_PENDING: set = set()


def _ckey(prod_id, profile, s):
    return (prod_id, s, profile.get("gender"), tuple(float(profile[k]) if profile.get(k) else None for k in ("chest", "waist", "hips")))


def zones_cached(prod_id: str, profile: dict, sizes: List[str]) -> Optional[Dict[str, dict]]:
    """Önbellekteki sonuç (hepsi hazırsa), yoksa None — hesaplamayı beklemez."""
    got = {s: _ZONE_CACHE.get(_ckey(prod_id, profile, s)) for s in sizes}
    return got if all(got.values()) else None


def schedule(prod_id: str, record: Optional[dict], profile: dict, sizes: List[str], urgent: bool = False) -> None:
    key = (prod_id, profile.get("id"), tuple(sizes), urgent)
    if key in _PENDING:
        return
    _PENDING.add(key)

    def run():
        try:
            zones_for(record, profile, sizes, prod_id)
            fit_badge(prod_id, record, profile)
        except Exception as e:
            print(f"[zones] ön hesaplama {prod_id}: {e}")
        finally:
            _PENDING.discard(key)

    (_FG if urgent else _POOL).submit(run)


def badge_cached(prod_id: str, record: Optional[dict], profile: dict) -> Optional[dict]:
    bk = (prod_id, profile.get("id"), tuple(profile.get(k) for k in ("chest", "waist", "hips")))
    if bk in _BADGE_CACHE:
        return _BADGE_CACHE[bk]
    schedule(prod_id, record, profile, LETTERS)
    return None
