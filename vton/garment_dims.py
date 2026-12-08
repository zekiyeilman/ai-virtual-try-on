"""Kıyafet ölçüsü kaynağı: ürünün gerçek beden tablosu → Manken Bedeni + Beden Farkı → ML düzeltme → fizik tahmini.

`CategoryRouter` her beden için kıyafetin 3B çevrelerini ve boyunu fizik kuralıyla (beden referans vücudu +
kalıp bolluğu) üretir. `GarmentDimsResolver` bu değerleri, elde varsa daha güvenilir bir kaynakla değiştirir:

1. **Ürün ölçü tablosu** (ör. DeFacto ürün sayfası): seçilen bedenin GERÇEK düz ölçüleri (çevre = 2 × düz en).
2. **Manken Bedeni + Beden Farkı** (`anchor_grade`): ürün fotoğrafından ve manken ölçülerinden mankenin bedenindeki ölçü
   (manken bedeninin ölçüsü) tahmin edilir, öğrenilmiş beden farkıyla seçilen bedene taşınır. Manken ölçüsü + fotoğraf
   gerekir (Trendyol / DeFacto ürünleri; elle yüklenen kıyafette yok).
3. **ML düzeltme** (`fit_learning`): fizik tahmini + öğrenilmiş sistematik sapma.
4. **Fizik**: değişiklik yok.

Tabloda olmayan beden/ölçü bir alt kaynağa düşer. Her çağrı `last_breakdown`'a "gerçek tablo / bizim tahminimiz /
fizik" dökümünü yazar; arayüz bunu "DeFacto gerçek ölçü vs bizim ölçümüz" tablosu olarak gösterir.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

from .paths import PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "out" / "models" / "garment_correction.joblib"
ANCHOR_MODEL_PATH = PROJECT_ROOT / "out" / "models" / "anchor_grade.joblib"

# Uygulamanın kumaş esnekliği seçeneklerinin temsilî elastan yüzdesi (ML özniteliği)
_STRETCH_PCT = (("yüksek", 12.0), ("orta", 6.5), ("az", 2.5), ("değil", 0.0))
_FIT_CANON = {"oversize": "Oversize", "regular": "Regular", "slim": "Slim", "skinny": "Bodycon"}
_KEYS = (("chest_width_cm", "chest_3d"), ("waist_width_cm", "waist_3d"), ("hip_width_cm", "hips_3d"))
FLAT_OF = {"chest_3d": "chest_width_cm", "waist_3d": "waist_width_cm", "hips_3d": "hip_width_cm", "length_cm": "length_cm"}
# Kategori başına ürün tablolarında bulunan (modelin öğrendiği) ölçüler
ANCHOR_MEASURES = {"upper_body": ("chest_3d", "length_cm"),
                   "lower_body": ("waist_3d", "hips_3d", "length_cm"),
                   "full_body": ("chest_3d", "waist_3d", "hips_3d", "length_cm")}

SOURCE_TABLE = "ürün ölçü tablosu"
SOURCE_ANCHOR = "Manken Bedeni + Beden Farkı"
SOURCE_ML = "ML düzeltme"
SOURCE_PHYSICS = "fizik tahmini"


def elastane_from_stretch(label: Optional[str]) -> float:
    s = str(label or "").lower()
    for key, pct in _STRETCH_PCT:
        if key in s:
            return pct
    return 2.5


@lru_cache(maxsize=4)
def _load_model(path: str, mtime: float):
    from .fit_learning import GarmentCorrectionModel

    return GarmentCorrectionModel.load(Path(path))


@lru_cache(maxsize=4)
def _load_anchor(path: str, mtime: float):
    from .anchor_grade import AnchorGradeModel

    return AnchorGradeModel.load(Path(path))


def load_correction_model(path: Path = MODEL_PATH):
    """Model dosyası değiştiğinde (yeniden eğitim) otomatik tazelenen önbellekli yükleyici."""
    p = Path(path)
    return _load_model(str(p), p.stat().st_mtime) if p.exists() else None


def load_anchor_model(path: Path = ANCHOR_MODEL_PATH):
    p = Path(path)
    return _load_anchor(str(p), p.stat().st_mtime) if p.exists() else None


@lru_cache(maxsize=8)
def _photo_features(path: str, mtime: float, height_cm: Optional[float], category: str) -> Dict[str, float]:
    import cv2

    from .photo_measure import MIN_QUALITY, measure_garment_on_model

    img = cv2.imread(path)
    if img is None:
        return {}
    r = measure_garment_on_model(img, height_cm, category)
    if not r.get("ok") or r.get("quality", 0) < MIN_QUALITY:
        print(f"[GarmentDims] Referans fotoğraf ölçüme uygun değil (kalite={r.get('quality')}); fotoğrafsız tahmin.")
        return {}
    return {f"ph_{k}": v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


@lru_cache(maxsize=8)
def _flat_features(folder: str, stamp: float) -> Dict[str, float]:
    """Klasördeki düz zemin görsellerinden (kenar σ<15) en düzgün serilmiş olanın biçim öznitelikleri.
    Katlanmış/yamuk görseller (kalite < MIN_QUALITY) ölçüye girmez."""
    import cv2

    from .photo_measure import MIN_QUALITY, flatlay_mask, flatlay_quality, flatlay_shape
    from .scraper.view_classifier import border_sigma

    best: Dict[str, float] = {}
    for name in ("on.jpg", "arka.jpg", "duz_on.jpg", "duz_arka.jpg"):
        p = Path(folder) / name
        img = cv2.imread(str(p)) if p.exists() else None
        if img is None or border_sigma(img) >= 15.0:
            continue
        m = flatlay_mask(img)
        q = flatlay_quality(m)
        if q["quality"] >= MIN_QUALITY and q["quality"] > best.get("flat_quality", 0.0):
            best = {**flatlay_shape(m), "flat_quality": q["quality"]}
    return best


@lru_cache(maxsize=8)
def _product_embedding(folder: str, stamp: float):
    """Ürün klasörünün DINOv2 vektörü (benzer ürün araması için); görsel değişince tazelenir."""
    from .photo_embed import product_vector

    return product_vector(folder)


# Birden çok ürün etiketi aynı sistem bedenine düştüğünde tercih edilen standart etiket (EU kadın / harf)
_PREFERRED_LABEL = {"XS": ("XS", "34"), "S": ("S", "36"), "M": ("M", "38"), "L": ("L", "40"),
                    "XL": ("XL", "42"), "XXL": ("XXL", "2XL", "44")}


def pick_table_row(size_table: Dict[str, Dict[str, float]], size: str):
    """Sistem bedenine (XS–XXL) karşılık gelen ürün satırı. Birden çok etiket aynı bedene düşerse
    (ör. 44 ve 46 → XXL) standart etiket (44), o da yoksa ortadaki seçilir."""
    from .scraper.defacto import normalize_worn_size

    matches = [(raw, row) for raw, row in (size_table or {}).items() if normalize_worn_size(raw) == size and row]
    if not matches:
        return None
    preferred = _PREFERRED_LABEL.get(size, ())
    exact = [m for m in matches if str(m[0]).strip().upper() in preferred]
    return exact[0] if exact else matches[len(matches) // 2]


class GarmentDimsResolver:
    """model_meta: mankenin ölçüleri {height_cm, chest_cm, waist_cm, hip_cm, worn_size} (ürün kaydından ya da
    Trendyol kalibrasyonundan); ref_photo: manken fotoğrafı (olcu_ref.jpg). İkisi de varsa Manken Bedeni + Beden Farkı çalışır."""

    def __init__(self, product_record: Optional[dict] = None, use_ml: bool = True, model_path: Path = MODEL_PATH,
                 model_meta: Optional[dict] = None, ref_photo: Optional[str] = None,
                 anchor_path: Path = ANCHOR_MODEL_PATH):
        rec = product_record or {}
        self.size_table = rec.get("size_table") or {}
        self.product_name = rec.get("product_name")
        self.use_ml = use_ml   # kapalıyken öğrenilmiş hiçbir düzeltme (fizik sapma düzeltmesi dahil) uygulanmaz
        self.model = load_correction_model(model_path) if use_ml else None
        self.anchor = load_anchor_model(anchor_path) if use_ml else None
        meta = dict(model_meta or {})
        mg = rec.get("model_gt") or {}
        for k in ("height_cm", "chest_cm", "waist_cm", "hip_cm"):
            meta.setdefault(k, mg.get(k))
        meta.setdefault("worn_size", mg.get("worn_size"))
        self.model_meta = meta
        self.ref_photo = ref_photo if ref_photo and Path(ref_photo).exists() else None
        self.elastane = (rec.get("garment_gt") or {}).get("elastane_pct")
        self.last_breakdown: Dict[str, Dict[str, Dict[str, object]]] = {}

    @property
    def anchor_ready(self) -> bool:
        m = self.model_meta
        return self.anchor is not None and bool(m.get("worn_size")) and bool(m.get("chest_cm") or m.get("hip_cm"))

    @property
    def active(self) -> bool:
        return bool(self.size_table) or self.model is not None or self.anchor_ready

    def describe(self) -> str:
        parts = []
        if self.size_table:
            parts.append(f"{SOURCE_TABLE} ({self.product_name or 'ürün'}, {len(self.size_table)} beden)")
        if self.anchor_ready:
            rep = getattr(self.anchor, "cv_report", None) or (self.anchor.report or {}).get("anchor_grade_photo", {})
            extra = ", ürün adı + benzer ürünler" if getattr(self.anchor, "uses_embedding", False) else ""
            parts.append(f"{SOURCE_ANCHOR} (CV ±%5 isabet %{rep.get('hit5_pct', '?')}"
                         f"{', fotoğraflı' if self.ref_photo else ''}{extra})")
        if self.model is not None:
            rep = self.model.report or {}
            after = rep.get("after", {})
            parts.append(f"{SOURCE_ML} ({rep.get('n_products', '?')} üründe eğitildi, CV ±%5 isabet %{after.get('hit5_pct', '?')})")
        parts.append(SOURCE_PHYSICS)
        return " → ".join(parts)

    # --- kaynaklar ---
    def _anchor_estimate(self, route, fit: str, gender: str, size_step: float, physics: Dict[str, float],
                         fabric_stretch: str) -> Dict[str, float]:
        from .category_router import CategoryRouter

        cat = route.canonical_category
        keys = ANCHOR_MEASURES.get(cat, ())
        sizes = CategoryRouter.STANDARD_SIZE_TABLES["male" if "erkek" in str(gender).lower() else "female"]
        worn = CategoryRouter.normalize_size_label(self.model_meta.get("worn_size"))
        worn_step = float(sizes.get(worn, {}).get("step", 0.0))
        delta = float(size_step) - worn_step
        slopes = getattr(self.anchor, "phys_slope", {}) or {}
        phys_at_worn = {}
        for k in keys:
            flat = FLAT_OF[k]
            v = physics[k] / 2.0 if k != "length_cm" else physics[k]
            phys_at_worn[flat] = v - float(slopes.get((cat, flat), 0.0)) * delta
        photo = {}
        if self.ref_photo:
            try:
                photo = _photo_features(self.ref_photo, Path(self.ref_photo).stat().st_mtime,
                                        self.model_meta.get("height_cm"), cat)
            except Exception as e:  # fotoğraf ölçümü başarısızsa fotoğrafsız tahmin
                print(f"[GarmentDims] Fotoğraf ölçümü atlandı: {e}")
        embedding = None
        if self.ref_photo:
            folder = Path(self.ref_photo).parent
            stamp = max((p.stat().st_mtime for p in folder.glob("*.jpg")), default=0.0)
            try:
                photo.update(_flat_features(str(folder), stamp))
            except Exception as e:
                print(f"[GarmentDims] Düz zemin biçimi atlandı: {e}")
            if getattr(self.anchor, "uses_embedding", False):
                try:
                    embedding = _product_embedding(str(folder), stamp)
                except Exception as e:  # gömme başarısızsa benzer ürün öznitelikleri boş kalır
                    print(f"[GarmentDims] Görsel gömme atlandı: {e}")
        base = {"category": cat, "sub_category": route.sub_category, "fit_type": fit,
                "gender": "Erkek" if "erkek" in str(gender).lower() else "Kadın",
                "elastane_pct": float(self.elastane if self.elastane is not None else elastane_from_stretch(fabric_stretch)),
                "model_height": self.model_meta.get("height_cm"), "model_chest": self.model_meta.get("chest_cm"),
                "model_waist": self.model_meta.get("waist_cm"), "model_hip": self.model_meta.get("hip_cm")}
        pred = self.anchor.predict(base, photo, phys_at_worn, delta, product_name=self.product_name,
                                   embedding=embedding)
        out = {}
        for k in keys:
            v = pred.get(FLAT_OF[k])
            if v is not None:
                out[k] = 2.0 * v if k != "length_cm" else v
        return out

    def _ml_estimate(self, route, fit: str, gender: str, size: str, size_step: float, physics: Dict[str, float],
                     fabric_stretch: str) -> Dict[str, float]:
        base = {"category": route.canonical_category, "sub_category": route.sub_category, "fit_type": fit,
                "gender": "Erkek" if "erkek" in str(gender).lower() else "Kadın", "size": size,
                "size_step": float(size_step), "elastane_pct": elastane_from_stretch(fabric_stretch)}
        rows, keys = [], []
        for flat_key, circ_key in _KEYS:
            rows.append({**base, "measure": flat_key, "pred_cm": physics[circ_key] / 2.0})
            keys.append(circ_key)
        rows.append({**base, "measure": "length_cm", "pred_cm": physics["length_cm"]})
        keys.append("length_cm")
        return {k: (v * 2.0 if k != "length_cm" else v) for k, v in zip(keys, self.model.correct(rows))}

    def waist_at_worn(self, route) -> Optional[float]:
        """Mankenin giydiği bedendeki kemer ÇEVRESİ (cm): ürün tablosu, yoksa son tahminden beden farkıyla geri taşıma."""
        from .category_router import CategoryRouter
        from .scraper.defacto import map_measurements

        worn = CategoryRouter.normalize_size_label(self.model_meta.get("worn_size")) if self.model_meta.get("worn_size") else None
        if not worn:
            return None
        picked = pick_table_row(self.size_table, worn)
        if picked is not None:
            w = map_measurements(picked[1]).get("waist_width_cm")
            if w:
                return 2.0 * float(w)
        if not self.last_breakdown:
            return None
        size, bd = next(iter(self.last_breakdown.items()))
        est = (bd.get("waist_3d") or {}).get("estimate")
        if est is None:
            return None
        sizes = CategoryRouter.STANDARD_SIZE_TABLES["female"]
        delta = float(sizes.get(size, {}).get("step", 0.0)) - float(sizes.get(worn, {}).get("step", 0.0))
        grade = 0.0
        if self.anchor is not None:
            from .anchor_grade import grade_of

            grade = grade_of(self.anchor.grades, route.canonical_category, "waist_width_cm", "alpha")
        return float(est) - 2.0 * grade * delta

    def resolve(self, route, fit_type: str, fabric_stretch: str, gender: str, size: str, size_step: float,
                physics: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, str]]:
        """physics: {'chest_3d','waist_3d','hips_3d','length_cm'} → (aynı anahtarlarla değerler, anahtar → kaynak)."""
        from .category_router import CategoryRouter
        from .scraper.defacto import map_measurements

        fit = _FIT_CANON[CategoryRouter.fit_key_of(fit_type)]
        out = dict(physics)
        src = {k: SOURCE_PHYSICS for k in physics}
        # Fizik yedek tahmini: grup başına öğrenilmiş sapma düzeltmesi (yalnız CV'de isabeti artıran gruplar).
        # Öğrenen modellere giden `physics` ham kalır (eğitimdeki öznitelikle aynı olsun).
        try:
            from .physics_calibration import calibrate, load_calibration

            groups = load_calibration() if self.use_ml else {}
            if groups:
                for k in ANCHOR_MEASURES.get(route.canonical_category, ()):
                    flat = physics[k] if k == "length_cm" else physics[k] / 2.0
                    cal = calibrate(route.canonical_category, FLAT_OF[k], fit, flat, groups)
                    if cal is not None and cal != flat:
                        out[k] = cal if k == "length_cm" else 2.0 * cal
                        src[k] = SOURCE_PHYSICS + " (sapması düzeltilmiş)"
        except Exception as e:
            print(f"[GarmentDims] Fizik düzeltmesi atlandı: {e}")

        if self.model is not None:
            try:
                for k, v in self._ml_estimate(route, fit, gender, size, size_step, physics, fabric_stretch).items():
                    out[k], src[k] = v, SOURCE_ML
            except Exception as e:
                print(f"[GarmentDims] ML düzeltme atlandı: {e}")
        if self.anchor_ready:
            try:
                # manken fotoğrafı yoksa fotoğraf/gömme öznitelikleri boş, kNN 'tipik komşu': düşük güven etiketi
                lbl = SOURCE_ANCHOR if self.ref_photo else f"{SOURCE_ANCHOR} (fotoğrafsız: düşük güven)"
                for k, v in self._anchor_estimate(route, fit, gender, size_step, physics, fabric_stretch).items():
                    out[k], src[k] = v, lbl
            except Exception as e:
                print(f"[GarmentDims] Manken Bedeni + Beden Farkı atlandı: {e}")
        estimate, est_src = dict(out), dict(src)

        table: Dict[str, float] = {}
        picked = pick_table_row(self.size_table, size)
        if picked is not None:
            raw_label, row = picked
            meas = map_measurements(row)
            for flat_key, circ_key in _KEYS:
                if meas.get(flat_key):
                    table[circ_key] = 2.0 * float(meas[flat_key])
            if meas.get("length_cm"):
                table["length_cm"] = float(meas["length_cm"])
            for k, v in table.items():
                out[k], src[k] = v, f"{SOURCE_TABLE} ({raw_label})"

        self.last_breakdown[size] = {
            k: {"table": table.get(k), "estimate": estimate[k], "estimate_src": est_src[k],
                "physics": physics[k], "used": out[k], "used_src": src[k]}
            for k in physics
        }
        return out, src
