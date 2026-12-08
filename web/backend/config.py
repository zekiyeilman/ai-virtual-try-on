"""Yollar ve sabitler. Kişisel fotoğraflar ve üretilen mankenler yalnız out/web_data/ altında tutulur (git dışı)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
FRONTEND_DIST = WEB_DIR / "frontend" / "dist"

DATA_DIR = Path(os.environ.get("KABIN360_DATA", str(ROOT / "out" / "web_data")))
DB_PATH = DATA_DIR / "db.json"
PROFILES_DIR = DATA_DIR / "profiles"
MANNEQUIN_DIR = DATA_DIR / "mannequins"
TRYON_DIR = DATA_DIR / "tryons"
PRODUCTS_DIR = DATA_DIR / "products"
OUTFIT_DIR = DATA_DIR / "outfits"
CACHE_DIR = DATA_DIR / "cache"
JOBS_DIR = DATA_DIR / "jobs"

DATASET_DIR = ROOT / "dataset" / "defacto"
KABIN_TEST_DIR = ROOT / "out" / "kabin_test"
GORUNTU_DIR = ROOT / "goruntu"
GORUNTU_LOCK = Path(os.environ.get("KABIN360_LOCK", str(ROOT / "out" / "goruntu.lock")))
LOCK_STALE_S = 30 * 60          # scripts/kabin_test.py ile aynı kural (mtime)

# Silüet gövdesi + projektif fotoğraf dokusu (eski 3B yol) varsayılan KAPALI; KABIN360_SILHOUETTE=1 ile açılır
SILHOUETTE_3D = os.environ.get("KABIN360_SILHOUETTE", "0") == "1"

PYTHON_EXE = os.environ.get("KABIN360_PYTHON") or sys.executable

SIZES = ["XS", "S", "M", "L", "XL", "XXL"]
VIEWS = ("on", "arka", "yan")            # dosya adlarında Türkçe karakter yok (CLAUDE.md kuralı)
VIEW_LABELS = {"on": "Ön", "arka": "Arka", "yan": "Yan"}

# Uygulamanın (app.py) seçenek metinleri — motor bu metinlerle çağrılır
GARMENT_TYPES = {
    "ust": "Üst Giyim (Tişört / Gömlek / Kazak / Ceket)",
    "alt_pantolon": "Alt Giyim - Pantolon / Jean / Eşofman",
    "alt_etek": "Alt Giyim - Etek / Şort",
    "elbise": "Elbise / Tulum",
}
FIT_TYPES = [
    "Oversize / Rahat Kalıp",
    "Regular / Standart Kalıp",
    "Slim Fit / Dar Kalıp",
    "Skinny / Bodycon (Saran)",
]
STRETCH_TYPES = [
    "Esnek Değil (%0 Dokuma/Kot)",
    "Az Esnek (%2-3 Likra/Süprem)",
    "Orta Esnek (%5-8 Elastan/Triko)",
    "Yüksek Esnek (%10+ Likra/Tayt)",
]


def category_of(garment_type: str | None) -> str:
    """Uygulama kategori metni → arayüz kategorisi: 'ust' | 'alt' | 'elbise'."""
    g = (garment_type or "").lower()
    if "elbise" in g or "tulum" in g:
        return "elbise"
    if "alt giyim" in g or "pantolon" in g or "etek" in g or "şort" in g:
        return "alt"
    return "ust"


def ensure_dirs() -> None:
    for d in (DATA_DIR, PROFILES_DIR, MANNEQUIN_DIR, TRYON_DIR, PRODUCTS_DIR, OUTFIT_DIR, CACHE_DIR, JOBS_DIR):
        d.mkdir(parents=True, exist_ok=True)
