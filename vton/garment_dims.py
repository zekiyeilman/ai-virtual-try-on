"""Kıyafet ölçüsü kaynağı: ürünün gerçek beden tablosu → ML düzeltmeli tahmin → fizik tahmini.

`CategoryRouter` her beden için kıyafetin 3B çevrelerini ve boyunu fizik kuralıyla (beden referans vücudu +
kalıp bolluğu) üretir. `GarmentDimsResolver` bu değerleri, elde varsa daha güvenilir bir kaynakla değiştirir:

1. **Ürün ölçü tablosu** (ör. DeFacto ürün sayfasından): seçilen bedenin GERÇEK düz ölçüleri (çevre = 2 × düz en).
2. **ML düzeltme** (`fit_learning`, DeFacto verisiyle eğitilmiş): fizik tahmini + öğrenilmiş sistematik sapma.
3. **Fizik**: değişiklik yok.

Tabloda olmayan beden/ölçü bir alt kaynağa düşer. Motor `CategoryRouter.garment_dims_resolver` üzerinden kullanır.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

from .paths import PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "out" / "models" / "garment_correction.joblib"

# Uygulamanın kumaş esnekliği seçeneklerinin temsilî elastan yüzdesi (ML özniteliği)
_STRETCH_PCT = (("yüksek", 12.0), ("orta", 6.5), ("az", 2.5), ("değil", 0.0))
_FIT_CANON = {"oversize": "Oversize", "regular": "Regular", "slim": "Slim", "skinny": "Bodycon"}
_KEYS = (("chest_width_cm", "chest_3d"), ("waist_width_cm", "waist_3d"), ("hip_width_cm", "hips_3d"))

SOURCE_TABLE = "ürün ölçü tablosu"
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


def load_correction_model(path: Path = MODEL_PATH):
    """Model dosyası değiştiğinde (yeniden eğitim) otomatik tazelenen önbellekli yükleyici."""
    p = Path(path)
    return _load_model(str(p), p.stat().st_mtime) if p.exists() else None


# Birden çok ürün etiketi aynı sistem bedenine düştüğünde tercih edilen standart etiket (EU kadın / harf)
_PREFERRED_LABEL = {"XS": ("XS", "34"), "S": ("S", "36"), "M": ("M", "38"), "L": ("L", "40"),
                    "XL": ("XL", "42"), "XXL": ("XXL", "2XL", "44")}


def pick_table_row(size_table: Dict[str, Dict[str, float]], size: str) -> Optional[Tuple[str, Dict[str, float]]]:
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
    def __init__(self, product_record: Optional[dict] = None, use_ml: bool = True, model_path: Path = MODEL_PATH):
        self.size_table = (product_record or {}).get("size_table") or {}
        self.product_name = (product_record or {}).get("product_name")
        self.model = load_correction_model(model_path) if use_ml else None

    @property
    def active(self) -> bool:
        return bool(self.size_table) or self.model is not None

    def describe(self) -> str:
        parts = []
        if self.size_table:
            parts.append(f"{SOURCE_TABLE} ({self.product_name or 'ürün'}, {len(self.size_table)} beden)")
        if self.model is not None:
            rep = self.model.report or {}
            after = rep.get("after", {})
            parts.append(f"{SOURCE_ML} ({rep.get('n_products', '?')} üründe eğitildi, CV ±%5 isabet %{after.get('hit5_pct', '?')})")
        parts.append(SOURCE_PHYSICS)
        return " → ".join(parts)

    def resolve(self, route, fit_type: str, fabric_stretch: str, gender: str, size: str, size_step: float,
                physics: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, str]]:
        """physics: {'chest_3d','waist_3d','hips_3d','length_cm'} → (aynı anahtarlarla değerler, anahtar → kaynak)."""
        from .category_router import CategoryRouter
        from .scraper.defacto import map_measurements

        out = dict(physics)
        src = {k: SOURCE_PHYSICS for k in physics}

        if self.model is not None:
            fit = _FIT_CANON[CategoryRouter.fit_key_of(fit_type)]
            base = {"category": route.canonical_category, "sub_category": route.sub_category, "fit_type": fit,
                    "gender": "Erkek" if "erkek" in str(gender).lower() else "Kadın", "size": size,
                    "size_step": float(size_step), "elastane_pct": elastane_from_stretch(fabric_stretch)}
            rows, keys = [], []
            for flat_key, circ_key in _KEYS:
                rows.append({**base, "measure": flat_key, "pred_cm": physics[circ_key] / 2.0})
                keys.append(circ_key)
            rows.append({**base, "measure": "length_cm", "pred_cm": physics["length_cm"]})
            keys.append("length_cm")
            for key, val in zip(keys, self.model.correct(rows)):
                out[key] = val * 2.0 if key != "length_cm" else val
                src[key] = SOURCE_ML

        picked = pick_table_row(self.size_table, size)
        if picked is not None:
            raw_label, row = picked
            meas = map_measurements(row)
            for flat_key, circ_key in _KEYS:
                if meas.get(flat_key):
                    out[circ_key] = 2.0 * float(meas[flat_key])
                    src[circ_key] = f"{SOURCE_TABLE} ({raw_label})"
            if meas.get("length_cm"):
                out["length_cm"] = float(meas["length_cm"])
                src["length_cm"] = f"{SOURCE_TABLE} ({raw_label})"
        return out, src
