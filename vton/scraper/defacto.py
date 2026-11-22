"""DeFacto ürün kazıyıcı: manken ölçüleri, ürün ölçü tablosu ve yön sınıflandırılmış görseller.

DeFacto ürün sayfası tüm ürün verisini `window.VIEWED_PRODUCT` nesnesinde taşır:
  - FashionModels[]           → manken boy (m) / göğüs / bel / kalça (cm)
  - SampleSizeNameResource    → mankenin giydiği beden
  - ProductDetailSize.ProductDetailSizes[].ProductVariantMatrixMeasurement
                              → beden başına DÜZ SERİLİ ürün ölçüleri (cm): Önden uzunluk, Göğüs, Bel, Basen...
  - ProductDetailPictures[]   → görsel adları (CDN: https://dfcdn.defacto.com.tr/7/<ad>, 1500x2250)
  - "Ürün Bilgileri" listesi  → Kalıp, Ana Kumaş İçeriği, Ürün Grubu, Cinsiyet

Site Akamai bot koruması kullanır; düz HTTP isteği 403 alır. Kazıyıcı gerçek bir Chrome oturumunu
insan hızında (istek arası gecikme + rastgele sapma) kullanır. Erişim engellenirse koruma aşılmaya
çalışılmaz: `DeFactoAccessError` fırlatılır ve tarama durur.

Kişisel veri: manken adları kaydedilmez; yalnız ölçüler saklanır. Çıktı klasörü (dataset/defacto/)
manken fotoğrafları içerdiği için git dışıdır.

Çıktı (ürün başına `dataset/defacto/<urun_index>/`):
  on.jpg, arka.jpg, yan.jpg, olcu_ref.jpg (Trendyol hattıyla aynı adlar), duz_on.jpg, duz_arka.jpg,
  ground_truth.json (category, model_gt, garment_gt, size_table, image_routing ve Trendyol uyumlu `olcumler`).

Kullanım:
  python -m vton.scraper.defacto --category kadin-tisort --limit 20
  python -m vton.scraper.defacto --url https://www.defacto.com.tr/...-3507746
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import requests

from ..paths import DATASET_DIR
from .view_classifier import ViewResult, classify_view

BASE_URL = "https://www.defacto.com.tr"
CDN_URL = "https://dfcdn.defacto.com.tr/7/{name}"
DEFACTO_DATASET_DIR = DATASET_DIR / "defacto"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
)
MAX_IMAGE_HEIGHT = 1800
SKIP_FILE = "_atlananlar.txt"   # kategorisi çözülemeyen / çocuk ürünleri: tekrar açılmaz
KID_DEMOGRAPHICS = ("cocuk", "bebek")
KID_URL_WORDS = {"cocuk", "bebek", "kiz", "genc"}

# Uzun tarama hızı: ürün sayfası istekleri arası en az 4 sn + 0–3 sn rastgele (≈10 sayfa/dk, hızlı gezinen
# bir alışverişçi). Görseller CDN'den paralel iner ve bu süreye gizlenir; her REST_EVERY üründe REST_S sn
# mola. Engellenirse durur (koruma aşılmaz).
DEFAULT_DELAY_S = 4.0
DEFAULT_JITTER_S = 3.0
IMAGE_WORKERS = 4
REST_EVERY = 40
REST_S = (60.0, 120.0)

# Tüm katalog modu (--all): giyim kategorileri (site eski adları yönlendirir, ör. kadin-tisort → kadin-t-shirt)
ALL_CATEGORIES = (
    "kadin-t-shirt", "kadin-gomlek", "kadin-bluz", "kadin-sweatshirt", "kadin-kazak", "kadin-ceket",
    "kadin-elbise", "kadin-tulum", "kadin-jean", "kadin-pantolon", "kadin-etek", "kadin-sort", "kadin-esofman-alti",
    "erkek-t-shirt", "erkek-gomlek", "erkek-sweatshirt", "erkek-kazak", "erkek-ceket",
    "erkek-jean", "erkek-pantolon", "erkek-sort", "erkek-esofman-alti",
)

# Uygulamadaki (app.py) seçenek metinleri — benchmark ve motor bu metinlerle çağrılır
GARMENT_TYPE_BY_ROUTE = {
    ("upper_body", "top"): "Üst Giyim (Tişört / Gömlek / Kazak / Ceket)",
    ("lower_body", "pants"): "Alt Giyim - Pantolon / Jean / Eşofman",
    ("lower_body", "skirt"): "Alt Giyim - Etek / Şort",
    ("full_body", "dress"): "Elbise / Tulum",
}
FIT_TYPE_APP = {
    "Oversize": "Oversize / Rahat Kalıp",
    "Regular": "Regular / Standart Kalıp",
    "Slim": "Slim Fit / Dar Kalıp",
    "Bodycon": "Skinny / Bodycon (Saran)",
}


def valid_height_cm(value) -> Optional[float]:
    """Manken boyu (m veya cm) → cm; 140–210 dışı (site veri hatası, ör. '3') None."""
    try:
        h = float(value)
    except (TypeError, ValueError):
        return None
    h = h * 100.0 if h < 3.0 else h
    return round(h, 1) if 140.0 <= h <= 210.0 else None


def is_kid_url(url: str) -> bool:
    """Ürün yolu çocuk/bebek ürünü gösteriyor mu (sayfa açılmadan)."""
    slug = str(url).split("?")[0].rstrip("/").rsplit("/", 1)[-1].lower()
    return bool(KID_URL_WORDS & set(slug.split("-")))


def product_id_of(url: str) -> Optional[str]:
    """DeFacto ürün URL'sinin sonundaki ürün numarası (veri seti klasör adı)."""
    m = re.search(r"-(\d{6,})(?:[/?#]|$)", str(url))
    return m.group(1) if m else None


class DeFactoAccessError(RuntimeError):
    """Site erişimi engelledi (WAF / 403). Tarama durdurulmalı; koruma aşılmaya çalışılmaz."""


NET_CHECK_URL = "https://www.google.com/generate_204"
NET_WAIT_MAX_S = 3600.0   # internet bu kadar gelmezse tarama durur


def network_up(timeout: float = 5.0) -> bool:
    try:
        return requests.get(NET_CHECK_URL, timeout=timeout).status_code < 400
    except requests.RequestException:
        return False


def wait_for_network(max_wait_s: float = NET_WAIT_MAX_S) -> bool:
    """İnternet kopukken bekler (30 sn aralıkla yoklar). Gelirse True."""
    if network_up():
        return True
    print("[DeFacto] İnternet bağlantısı yok — bekleniyor")
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        time.sleep(30.0)
        if network_up():
            print("[DeFacto] İnternet geri geldi — devam")
            return True
    return False


# ---------------------------------------------------------------------------
# Saf ayrıştırma fonksiyonları (tarayıcı gerektirmez, testlenebilir)
# ---------------------------------------------------------------------------
def norm_tr(text: Optional[str]) -> str:
    """Türkçe büyük/küçük harf ve noktasız ı farkını yok sayan karşılaştırma anahtarı."""
    s = str(text or "")
    s = s.replace("İ", "i").replace("I", "i").replace("ı", "i").lower()
    for a, b in (("ş", "s"), ("ğ", "g"), ("ü", "u"), ("ö", "o"), ("ç", "c"), ("̇", "")):
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip()


_MODEL_TEXT_RE = re.compile(
    r"modelin olculeri\s*(?P<size>.+?)\s*beden\s*-\s*(?P<h>\d+(?:[.,]\d+)?)\s*c?m?\s*-\s*"
    r"(?P<c>\d{2,3})\s*/\s*(?P<w>\d{2,3})\s*/\s*(?P<hip>\d{2,3})"
)


def parse_model_text(text: Optional[str]) -> Dict[str, object]:
    """'Modelin Ölçüleri S Beden - 1,77cm - 78/63/90' → beden, boy (cm), göğüs/bel/kalça (cm)."""
    m = _MODEL_TEXT_RE.search(norm_tr(text))
    if not m:
        return {}
    h = float(m.group("h").replace(",", "."))
    h = h * 100.0 if h < 3.0 else h  # "1,77cm" aslında metre
    raw_size = re.sub(r"\s+", " ", (text or "")[m.start("size"): m.end("size")]).strip()
    return {
        "worn_size_raw": raw_size or None,
        "height_cm": round(h, 1),
        "chest_cm": float(m.group("c")),
        "waist_cm": float(m.group("w")),
        "hip_cm": float(m.group("hip")),
    }


def normalize_worn_size(raw: Optional[str]) -> Optional[str]:
    """DeFacto beden etiketini sistemin XS–XXL etiketine çevirir ('Beden 31 - Boy 32' → bel numarası)."""
    if not raw:
        return None
    from ..category_router import CategoryRouter

    s = str(raw).strip()
    m = re.search(r"beden\s*(\d{2})", norm_tr(s))
    return CategoryRouter.normalize_size_label(m.group(1) if m else s)


_FIT_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Bodycon", ("bodycon", "skinny", "super skinny", "tayt", "saran")),
    ("Slim", ("slim", "fitted", "dar kalip", "carrot")),
    ("Oversize", ("oversize", "loose", "relax", "wide leg", "wide", "baggy", "mom", "balloon",
                  "boyfriend", "palazzo", "bol kesim", "genis paca", "rahat kesim")),
    ("Regular", ("regular", "straight", "standart", "normal kalip", "comfort", "boru paca", "classic")),
)


def parse_fit_type(*candidates: Optional[str]) -> Tuple[str, str]:
    """Kalıp alanı → ürün adı sırasıyla ilk eşleşen kalıp. (kalıp, kaynak) döner; bulunamazsa Regular/default."""
    for src_name, text in zip(("kalip", "urun_adi", "aciklama"), candidates):
        t = norm_tr(text)
        if not t:
            continue
        for fit, keys in _FIT_RULES:
            if any(k in t for k in keys):
                return fit, src_name
    return "Regular", "default"


def parse_elastane_pct(composition: Optional[str]) -> float:
    """'Pamuk 99%,Elastan 1%' → 1.0 (elastan/likra/lycra/spandex toplamı)."""
    t = norm_tr(composition)
    vals = re.findall(r"(?:elastan\w*|likra|lycra|spandex)\s*%?\s*(\d+(?:[.,]\d+)?)\s*%?", t)
    vals += re.findall(r"%\s*(\d+(?:[.,]\d+)?)\s*(?:elastan\w*|likra|lycra|spandex)", t)
    return float(sum(float(v.replace(",", ".")) for v in vals))


def stretch_label(elastane_pct: float) -> str:
    """Elastan yüzdesi → uygulamanın kumaş esnekliği seçeneği."""
    if elastane_pct <= 0.0:
        return "Esnek Değil (%0 Dokuma/Kot)"
    if elastane_pct <= 3.0:
        return "Az Esnek (%2-3 Likra/Süprem)"
    if elastane_pct <= 8.0:
        return "Orta Esnek (%5-8 Elastan/Triko)"
    return "Yüksek Esnek (%10+ Likra/Tayt)"


_FULL_KEYS = ("elbise", "tulum", "salopet")
_UPPER_KEYS = ("tisort", "t-shirt", "gomlek", "bluz", "sweatshirt", "kazak", "hirka", "ceket", "mont",
               "kaban", "yelek", "crop", "atlet", "body", "polo", "trenckot", "hoodie")
_SKIRT_KEYS = ("etek", "sort", "bermuda")
_LOWER_KEYS = ("pantolon", "jean", "esofman alti", "esofman", "tayt", "kot", "jogger")


def parse_category(*texts: Optional[str]) -> Optional[Tuple[str, str]]:
    """Kategori yolu / ürün grubu / ürün adı → (canonical_category, sub_category). İlk anlamlı metin kazanır."""
    for text in texts:
        t = norm_tr(text)
        if not t:
            continue
        if any(k in t for k in _FULL_KEYS):
            return "full_body", "dress"
        if any(k in t for k in _UPPER_KEYS):
            return "upper_body", "top"
        if any(k in t for k in _SKIRT_KEYS):
            return "lower_body", "skirt"
        if any(k in t for k in _LOWER_KEYS):
            return "lower_body", "pants"
    return None


_MEASUREMENT_KEYS = (
    ("length_cm", ("onden uzunluk", "on boy", "boy uzunlugu", "uzunluk")),
    ("chest_width_cm", ("gogus",)),
    ("waist_width_cm", ("bel",)),
    ("hip_width_cm", ("basen", "kalca")),
)


def map_measurements(raw: Dict[str, float]) -> Dict[str, Optional[float]]:
    """DeFacto ölçü adları → şema anahtarları. 'Arkadan bel yüksekliği' gibi yükseklikler bel sayılmaz."""
    out: Dict[str, Optional[float]] = {k: None for k, _ in _MEASUREMENT_KEYS}
    for name, value in raw.items():
        n = norm_tr(name)
        if "yukseklig" in n or "kol" in n or "sirt" in n:
            continue
        for key, prefixes in _MEASUREMENT_KEYS:
            if out[key] is None and any(n.startswith(p) for p in prefixes):
                out[key] = float(value)
                break
    return out


def parse_info_list(items: Iterable[str]) -> Dict[str, str]:
    """'Kalıp : Oversıze' satırlarını {norm_anahtar: değer} sözlüğüne çevirir."""
    info: Dict[str, str] = {}
    for line in items:
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        info[norm_tr(key)] = val.strip(" :")
    return info


def demografi_of(gender_text: Optional[str], category_path: str = "") -> str:
    t = norm_tr(f"{gender_text} {category_path}")
    if "bebek" in t:
        return "bebek"
    if "cocuk" in t or "kiz" in t or "genc" in t:
        return "cocuk"
    if "erkek" in t:
        return "erkek"
    return "kadin"


def build_record(vp: dict, info_items: List[str], url: str) -> Dict[str, object]:
    """`window.VIEWED_PRODUCT` + 'Ürün Bilgileri' listesinden ground_truth.json kaydı üretir."""
    info = parse_info_list(info_items)
    crumbs = [b.get("Name", "") for b in vp.get("Breadcrumbs") or []]
    category_path = " > ".join(crumbs[1:-1])
    last_cat = (vp.get("LastCategory") or {}).get("CategoryName", "")
    cat = parse_category(last_cat, category_path, info.get("urun grubu"), vp.get("ProductName"))

    # Manken: yapılandırılmış alan öncelikli, metin yedek
    text_model = parse_model_text(vp.get("NewModelText") or next(
        (i for i in info_items if "modelin" in norm_tr(i)), ""))
    fm = next((f for f in vp.get("FashionModels") or [] if f.get("Height")), None)
    sample = (vp.get("SampleSizeNameResource") or {}).get("Value") or text_model.get("worn_size_raw")
    if fm:
        h = float(fm["Height"])
        model_gt = {
            "height_cm": valid_height_cm(h) or text_model.get("height_cm"),
            "chest_cm": float(fm.get("Bust") or 0) or None,
            "waist_cm": float(fm.get("Waist") or 0) or None,
            "hip_cm": float(fm.get("Hips") or 0) or None,
        }
    else:
        model_gt = {k: text_model.get(k) for k in ("height_cm", "chest_cm", "waist_cm", "hip_cm")}
    model_gt["worn_size_raw"] = sample
    model_gt["worn_size"] = normalize_worn_size(sample)

    size_table: Dict[str, Dict[str, float]] = {}
    for row in (vp.get("ProductDetailSize") or {}).get("ProductDetailSizes") or []:
        meas = {m["MeasurementName"]: float(m["MeasurementValue"])
                for m in row.get("ProductVariantMatrixMeasurement") or [] if m.get("MeasurementValue") is not None}
        if meas:
            size_table[str(row.get("ProductVariantSizeName"))] = meas

    composition = vp.get("CompositionDescription") or info.get("ana kumas icerigi", "")
    elastane = parse_elastane_pct(composition)
    fit, fit_src = parse_fit_type(info.get("kalip"), vp.get("ProductName"), vp.get("ProductVariantLongDescription"))
    worn_row = size_table.get(str(sample)) if sample else None
    garment_gt = dict(map_measurements(worn_row or {}))
    garment_gt.update({
        "fit_type": fit,
        "fit_type_raw": info.get("kalip"),
        "fit_source": fit_src,
        "elastane_pct": elastane,
        "composition": composition,
        "measured_size_raw": sample if worn_row else None,
    })

    gender_text = vp.get("ProductGender") or info.get("cinsiyet", "")
    canonical, sub = cat if cat else (None, None)
    return {
        "source": "defacto",
        "url": url,
        "product_id": vp.get("ProductVariantIndex"),
        "product_code": vp.get("ProductMainCode"),
        "product_name": vp.get("ProductName"),
        "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "category": canonical,
        "sub_category": sub,
        "category_path": category_path,
        "garment_type": GARMENT_TYPE_BY_ROUTE.get((canonical, sub)),
        "gender": "Erkek" if norm_tr(gender_text).startswith("erkek") else "Kadın",
        "demografi": demografi_of(gender_text, category_path),
        "model_gt": model_gt,
        "garment_gt": garment_gt,
        "fit_type_app": FIT_TYPE_APP[fit],
        "fabric_stretch_app": stretch_label(elastane),
        "size_table": size_table,
        "pictures": [
            {"name": p.get("ProductPictureName"), "order": p.get("ProductPictureOrder"),
             "site_perspective": p.get("PerspectiveName")}
            for p in vp.get("ProductDetailPictures") or [] if p.get("ProductPictureName")
        ],
        # TrendyolOtonomScraper.extract_measurements ile aynı anahtarlar (motor/kalibrasyon uyumu)
        "olcumler": {k: v for k, v in {
            "manken_boy": model_gt.get("height_cm"),
            "manken_gogus": model_gt.get("chest_cm"),
            "manken_bel": model_gt.get("waist_cm"),
            "manken_kalca": model_gt.get("hip_cm"),
            "urun_on_boy": garment_gt.get("length_cm"),
        }.items() if v},
    }


def site_view(perspective: Optional[str]) -> Tuple[Optional[str], Optional[bool]]:
    """DeFacto'nun görsel etiketi (`PerspectiveName`) → (yön, tam_boy).
    yön: front | back | side | flat_front | flat_back | flat | detail | None (etiket yok/bilinmiyor)."""
    if not perspective:
        return None, None
    head = norm_tr(str(perspective)).split("(")[0].strip()
    words = head.split()
    if not words:
        return None, None
    if words[0] == "flat":
        if "on" in words:
            return "flat_front", None
        if "arka" in words:
            return "flat_back", None
        return ("detail", None) if "detay" in words else ("flat", None)
    if "aski" in words:   # site bu etiketi çoğu kez askısız DÜZ ZEMİN görsele veriyor (görsel kontrolü)
        return "hanger", None
    if words[0] == "detay" or "detay" in words:
        return "detail", None
    full = "boy" in words
    if words[0] == "yan":
        return "side", full
    if "arka" in words:
        return "back", full
    if "on" in words:
        return "front", full
    return None, None


def select_views(results: List[Tuple[int, ViewResult]],
                 flat_quality: Optional[Dict[int, float]] = None,
                 site: Optional[Dict[int, Optional[str]]] = None) -> Dict[str, int]:
    """Sınıflandırılmış görseller → dosya adı başına en iyi görselin indeksi (Trendyol hattı adlandırması).

    Yön önce sitenin etiketinden (`site`: indeks → PerspectiveName) alınır; etiket yoksa sınıflandırıcıdan.
    Düz zeminde ön/arka ayrımı yalnız etiketten ya da site sırasından gelir (ilk = ön): kalite puanı yalnız AYNI
    yöndeki görseller arasında seçim yapar, MIN_QUALITY altı (katlanmış/yamuk) hiç seçilmez."""
    site = site or {}
    best: Dict[str, Tuple[float, int]] = {}
    flats: Dict[str, List[int]] = {"flat_front": [], "flat_back": [], "flat": []}
    for idx, vr in results:
        sview, sfull = site_view(site.get(idx))
        if sview == "hanger":   # 'Askı' etiketi: görsel düz zeminse etiketsiz düz zemin say, değilse kullanma
            sview = "flat" if vr.view == "flat_lay" else "detail"
        view = sview or vr.view
        if view == "flat_lay" or view == "flat":
            flats["flat"].append(idx)
            continue
        if view in flats:
            flats[view].append(idx)
            continue
        if view not in ("front", "back", "side"):
            continue
        if vr.view == "flat_lay":   # site manken dediği hâlde görselde insan yok: güvenme
            continue
        name = {"front": "on", "back": "arka", "side": "yan"}[view]
        if name not in best or vr.score > best[name][0]:
            best[name] = (vr.score, idx)
        full = vr.full_body if sfull is None else (sfull and vr.full_body)
        if view == "front" and full and ("olcu_ref" not in best or vr.score > best["olcu_ref"][0]):
            best["olcu_ref"] = (vr.score, idx)
    chosen = {k: v[1] for k, v in best.items()}

    min_q = 0.0
    if flat_quality:
        from ..photo_measure import MIN_QUALITY
        min_q = MIN_QUALITY
    fq = flat_quality or {}

    def pick(cands: List[int]) -> Optional[int]:
        ok = [i for i in cands if fq.get(i, 1.0) >= min_q]
        # puanı ölçülmüş görsel, ölçülmemişin önüne geçer; eşitlikte site sırası (önce gelen)
        return max(ok, key=lambda i: (i in fq, fq.get(i, 1.0), -i)) if ok else None

    # Site birden çok görsele 'Flat Ön' deyip hiç 'Flat Arka' demediyse sonrakiler çoğunlukla gerçek arkadır
    # (görsel kontrolü): site sırasında ilki ön, gerisi arka adayı.
    if not flats["flat_back"] and len(flats["flat_front"]) > 1:
        ordered = sorted(flats["flat_front"])
        flats["flat_front"], flats["flat_back"] = ordered[:1], ordered[1:]
    for name, key in (("duz_on", "flat_front"), ("duz_arka", "flat_back")):
        idx = pick(flats[key])
        if idx is not None:
            chosen[name] = idx
    # Etiketsiz düz zeminler: site sırasıyla boş kalan yuvaya (ön önce gelir); kaliteye göre YER DEĞİŞTİRMEZ
    for idx in sorted(flats["flat"]):
        if fq.get(idx, 1.0) < min_q:
            continue
        for name in ("duz_on", "duz_arka"):
            if name not in chosen:
                chosen[name] = idx
                break
    return chosen


def flat_quality_of(imgs: List[Optional[np.ndarray]], results: List[Tuple[int, ViewResult]],
                    site: Optional[Dict[int, Optional[str]]] = None) -> Dict[int, float]:
    """Düz zemin görsellerinin (sınıflandırıcı ya da site 'Flat' dediyse) serilme kalitesi."""
    from ..photo_measure import flatlay_mask, flatlay_quality

    site = site or {}
    return {i: flatlay_quality(flatlay_mask(imgs[i]))["quality"]
            for i, vr in results
            if imgs[i] is not None and (vr.view == "flat_lay"
                                        or (site_view(site.get(i))[0] or "").startswith("flat"))}


# ---------------------------------------------------------------------------
# Kazıyıcı
# ---------------------------------------------------------------------------
@dataclass
class DeFactoScraper:
    headless: bool = True
    min_delay_s: float = DEFAULT_DELAY_S
    jitter_s: float = DEFAULT_JITTER_S
    out_root: Path = DEFACTO_DATASET_DIR
    _driver: object = field(default=None, init=False, repr=False)
    _http: requests.Session = field(default_factory=requests.Session, init=False, repr=False)
    _last_request: float = field(default=0.0, init=False, repr=False)

    # --- yaşam döngüsü ---
    def __enter__(self) -> "DeFactoScraper":
        return self

    def __exit__(self, *exc) -> None:
        self.kapat()

    @property
    def driver(self):
        if self._driver is None:
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options

            from .trendyol import _yerel_chromedriver_servisi

            opts = Options()
            opts.page_load_strategy = "eager"   # DOM hazır olunca döner; veri (VIEWED_PRODUCT) _open'da beklenir
            if self.headless:
                opts.add_argument("--headless=new")
            for arg in ("--window-size=1366,2000", "--lang=tr-TR", "--no-sandbox", "--disable-dev-shm-usage"):
                opts.add_argument(arg)
            from selenium.common.exceptions import SessionNotCreatedException

            servis = _yerel_chromedriver_servisi()
            try:
                self._driver = (webdriver.Chrome(options=opts, service=servis) if servis
                                else webdriver.Chrome(options=opts))
            except SessionNotCreatedException:
                # Chrome kendini güncelledi, önbellekteki chromedriver eski kaldı: selenium-manager uygununu indirir
                print("[DeFacto] chromedriver sürümü Chrome ile uyuşmuyor — uygun sürüm indiriliyor")
                self._driver = webdriver.Chrome(options=opts)
            self._driver.set_page_load_timeout(60)
        return self._driver

    def kapat(self) -> None:
        if self._driver is not None:
            try:
                self._driver.quit()
            finally:
                self._driver = None

    # --- sayfa erişimi (hız sınırlı) ---
    def _throttle(self) -> None:
        wait = self.min_delay_s + random.uniform(0.0, self.jitter_s) - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _open(self, url: str, ready_js: str) -> None:
        """Sayfayı açar; `ready_js` doğru dönene kadar bekler. Engellenirse bir kez geri çekilip tekrar dener."""
        from selenium.common.exceptions import TimeoutException, WebDriverException

        attempt, net_retries = 0, 0
        while attempt < 2:
            self._throttle()
            try:
                try:
                    self.driver.get(url)
                except TimeoutException:   # yavaş alt kaynak: veri hazır olabilir, aşağıda yoklanır
                    pass
                deadline = time.monotonic() + 20.0
                while time.monotonic() < deadline:
                    if "access denied" in (self.driver.title or "").lower():
                        break
                    if self.driver.execute_script(f"return !!({ready_js});"):
                        return
                    time.sleep(0.5)
            except WebDriverException as e:   # takılan Chrome: kapat, yeni tarayıcıyla bir kez daha dene
                print(f"[DeFacto] Tarayıcı yanıt vermedi ({type(e).__name__}), yeniden başlatılıyor")
                self.kapat()
                if type(e).__name__ == "SessionNotCreatedException":
                    # engelleme değil, kurulum sorunu: boşuna "erişim engellendi" deme
                    raise RuntimeError(f"Chrome/chromedriver başlatılamadı: {str(e)[:200]}") from e
            # İnternet kopukluğu engelleme sayılmaz: bağlantı gelene kadar bekle, denemeyi harcamadan tekrar aç
            if not network_up() and net_retries < 20:
                net_retries += 1
                if not wait_for_network():
                    raise DeFactoAccessError("İnternet bağlantısı 1 saat gelmedi")
                self.kapat()
                continue
            attempt += 1
            if attempt == 1:
                time.sleep(self.min_delay_s * 4)
        raise DeFactoAccessError(f"Sayfa yüklenemedi veya erişim engellendi: {url}")

    def collect_product_urls(self, category_slug: str, limit: Optional[int] = 20, skip_ids: Iterable[str] = (),
                             max_idle_scrolls: int = 3) -> List[str]:
        """Kategori listesinden ürün URL'leri (ör. 'kadin-t-shirt'). Liste sonsuz kaydırmalıdır: sayfa her
        kaydırmada 24 ürün daha yükler. Yeni ürün gelmeyene (`max_idle_scrolls` deneme) ya da `limit`
        (None = tümü) dolana kadar kaydırır. `skip_ids` (veri setinde olanlar) sonuca eklenmez."""
        skip = {str(i) for i in skip_ids}
        # Liste sayfası tam yüklenmeli: sonsuz kaydırma betiği 'complete' öncesi bağlanmamış olabilir
        self._open(f"{BASE_URL}/{category_slug.strip('/')}",
                   "document.readyState === 'complete' && document.querySelector('a[href]')")
        time.sleep(2.0)
        seen: Dict[str, None] = {}
        idle = 0
        while idle < max_idle_scrolls:
            found = re.findall(r'href="(/[a-z0-9\-]+-\d{6,})"', self.driver.page_source)
            before = len(seen)
            for u in found:
                seen.setdefault(BASE_URL + u, None)
            fresh = [u for u in seen if product_id_of(u) not in skip and not is_kid_url(u)]
            if limit is not None and len(fresh) >= limit:
                break
            idle = idle + 1 if len(seen) == before else 0
            self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(1.8 + random.uniform(0.0, 1.2))  # insan hızında kaydırma
        fresh = [u for u in seen if product_id_of(u) not in skip and not is_kid_url(u)]
        print(f"[DeFacto] {category_slug}: listede {len(seen)} ürün, {len(seen) - len(fresh)} zaten veri setinde")
        return fresh if limit is None else fresh[:limit]

    def known_ids(self) -> set:
        """Veri setindeki (ve kategorisi çözülemediği için kalıcı olarak atlanan) ürün numaraları."""
        root = Path(self.out_root)
        ids = {p.parent.name for p in root.glob("*/ground_truth.json")}
        skip_file = root / SKIP_FILE
        if skip_file.exists():
            ids |= {ln.strip() for ln in skip_file.read_text(encoding="utf-8").splitlines() if ln.strip()}
        return ids

    def fetch_product(self, url: str) -> Dict[str, object]:
        self._open(url, "window.VIEWED_PRODUCT")
        vp = self.driver.execute_script("return window.VIEWED_PRODUCT;")
        info = self.driver.execute_script(
            "return Array.from(document.querySelectorAll('#section__productinfo li')).map(e => e.textContent.trim());"
        ) or []
        return build_record(vp, info, url)

    def gorsel_indir(self, img_url: str) -> Optional[np.ndarray]:
        """CDN görselini indirir (CDN düz HTTP'ye açık); en fazla MAX_IMAGE_HEIGHT yüksekliğe küçültür."""
        for attempt in range(3):
            try:
                r = self._http.get(img_url, headers={"User-Agent": USER_AGENT}, timeout=20)
                if r.status_code == 200:
                    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        return None
                    h, w = img.shape[:2]
                    if h > MAX_IMAGE_HEIGHT:
                        s = MAX_IMAGE_HEIGHT / h
                        img = cv2.resize(img, (round(w * s), MAX_IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
                    return img
                if r.status_code in (403, 429):
                    time.sleep(self.min_delay_s * (attempt + 2))
            except requests.RequestException:
                time.sleep(1.0 + attempt)
        return None

    # --- Trendyol uyumlu arayüz ---
    def scrape(self, url: str):
        """TrendyolOtonomScraper.scrape ile aynı dönüş: (olcumler, urun_gorselleri, beden_tablosu, demografi).
        DeFacto beden tablosu VÜCUT aralığı değil ürün ölçüsüdür; bu yüzden beden_tablosu None döner
        (ürün ölçüleri `fetch_product(...)['size_table']` içindedir)."""
        rec = self.fetch_product(url)
        images = [CDN_URL.format(name=p["name"]) for p in rec["pictures"]]
        return rec["olcumler"], images, None, rec["demografi"]

    # --- veri seti ---
    def save_product(self, url: str, overwrite: bool = False) -> Optional[Path]:
        """Ürünü kazır, görselleri sınıflandırır ve `<out_root>/<urun_index>/` altına yazar.
        Ürün zaten veri setindeyse sayfa HİÇ açılmaz (numara URL'nin sonundadır)."""
        pid = product_id_of(url)
        if pid and not overwrite and (Path(self.out_root) / pid / "ground_truth.json").exists():
            print(f"[DeFacto] Zaten var, atlandı: {pid}")
            return Path(self.out_root) / pid
        if is_kid_url(url):
            print(f"[DeFacto] Çocuk ürünü, atlandı: {url}")
            return None
        rec = self.fetch_product(url)
        kid = rec.get("demografi") in KID_DEMOGRAPHICS
        if rec["category"] is None or kid:
            print(f"[DeFacto] {'Çocuk ürünü' if kid else 'Kategori çözülemedi'}, atlandı: {url}")
            if pid:
                Path(self.out_root).mkdir(parents=True, exist_ok=True)
                with open(Path(self.out_root) / SKIP_FILE, "a", encoding="utf-8") as f:
                    f.write(pid + "\n")
            return None
        out_dir = Path(self.out_root) / str(rec["product_id"])
        if (out_dir / "ground_truth.json").exists() and not overwrite:
            print(f"[DeFacto] Zaten var, atlandı: {out_dir.name}")
            return out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        from concurrent.futures import ThreadPoolExecutor

        urls = [CDN_URL.format(name=pic["name"]) for pic in rec["pictures"]]
        with ThreadPoolExecutor(max_workers=IMAGE_WORKERS) as pool:   # statik CDN, ana siteye istek değil
            imgs: List[Optional[np.ndarray]] = list(pool.map(self.gorsel_indir, urls))
        routing, classified = [], []
        for i, (pic, img_url, img) in enumerate(zip(rec["pictures"], urls, imgs)):
            entry = {"url": img_url, "site_perspective": pic["site_perspective"]}
            if img is not None:
                vr = classify_view(img)
                classified.append((i, vr))
                entry.update(vr.to_dict())
            routing.append(entry)

        site = {i: pic.get("site_perspective") for i, pic in enumerate(rec["pictures"])}
        fq = flat_quality_of(imgs, classified, site)
        for i, q in fq.items():
            routing[i]["flat_quality"] = q
        chosen = select_views(classified, fq, site)
        images: Dict[str, str] = {}
        for name, idx in chosen.items():
            cv2.imwrite(str(out_dir / f"{name}.jpg"), imgs[idx], [cv2.IMWRITE_JPEG_QUALITY, 94])
            images[name] = f"{name}.jpg"
            routing[idx]["saved_as"] = f"{name}.jpg"
        rec["images"] = images
        rec["image_routing"] = routing
        (out_dir / "ground_truth.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        mg = rec["model_gt"]
        print(f"[DeFacto] {out_dir.name}: {rec['category']}/{rec['garment_gt']['fit_type']} | "
              f"manken {mg.get('height_cm')}cm {mg.get('chest_cm')}/{mg.get('waist_cm')}/{mg.get('hip_cm')} "
              f"beden={mg.get('worn_size_raw')} | görseller={sorted(images)}")
        return out_dir

    def build_dataset(self, urls: Iterable[str], overwrite: bool = False) -> List[Path]:
        saved: List[Path] = []
        opened = 0
        for url in urls:
            if opened and opened % REST_EVERY == 0:
                rest = random.uniform(*REST_S)
                print(f"[DeFacto] {opened} ürün açıldı — {rest:.0f} sn mola")
                time.sleep(rest)
            pid = product_id_of(url)
            if not is_kid_url(url) and not (pid and not overwrite and
                                            (Path(self.out_root) / pid / "ground_truth.json").exists()):
                opened += 1
            try:
                p = self.save_product(url, overwrite=overwrite)
                if p is not None:
                    saved.append(p)
            except DeFactoAccessError as e:
                print(f"[DeFacto] ERİŞİM ENGELLENDİ — tarama durduruldu: {e}")
                raise
            except Exception as e:  # tek ürünün bozuk verisi taramayı durdurmaz
                print(f"[DeFacto] Ürün atlandı ({type(e).__name__}: {e}): {url}")
        return saved


def defacto_otonom_boru_hatti(url: str) -> Optional[Dict[str, object]]:
    """Sanal Kabin için tek ürün hattı (`vton_otonom_boru_hatti` ile aynı dönüş anahtarları + `product_record`).

    goruntu/ altına Trendyol hattıyla aynı dosyaları yazar: olcu_ref.jpg (tam boy ön manken), on.jpg / arka.jpg
    (düz zemin varsa o — kıyafet ayıklama için en temiz kaynak — yoksa manken), yan.jpg (manken yan).
    Manken ölçüleriyle kalibrasyon belleğini (CALIBRATION_JSON) günceller. `product_record['size_table']`
    motorun seçilen bedenin GERÇEK ölçülerini kullanmasını sağlar."""
    from ..paths import CALIBRATION_JSON, goruntu
    from .calibration import MediaPipeAdaptiveCalibrator

    with DeFactoScraper(min_delay_s=1.0, jitter_s=1.0) as s:
        rec = s.fetch_product(url)
        imgs: List[Optional[np.ndarray]] = []
        classified: List[Tuple[int, ViewResult]] = []
        for i, pic in enumerate(rec["pictures"]):
            img = s.gorsel_indir(CDN_URL.format(name=pic["name"]))
            imgs.append(img)
            if img is not None:
                classified.append((i, classify_view(img)))
    if not classified:
        return None

    site = {i: pic.get("site_perspective") for i, pic in enumerate(rec["pictures"])}
    chosen = select_views(classified, flat_quality_of(imgs, classified, site), site)
    plan = {
        "ref_image_path": ("olcu_ref.jpg", chosen.get("olcu_ref", chosen.get("on"))),
        "on_image_path": ("on.jpg", chosen.get("duz_on", chosen.get("on"))),
        "arka_image_path": ("arka.jpg", chosen.get("duz_arka", chosen.get("arka"))),
        "yan_image_path": ("yan.jpg", chosen.get("yan")),
    }
    out: Dict[str, object] = {}
    for key, (fname, idx) in plan.items():
        path = goruntu(fname)
        if idx is not None and imgs[idx] is not None:
            cv2.imwrite(path, imgs[idx], [cv2.IMWRITE_JPEG_QUALITY, 95])
            out[key] = path
        else:
            out[key] = None
            if fname in ("arka.jpg", "yan.jpg") and Path(path).exists():
                Path(path).unlink()  # önceki ürünün görseli yanlışlıkla kullanılmasın

    if out.get("ref_image_path"):
        try:
            cal = MediaPipeAdaptiveCalibrator().process_image(
                cv2.imread(str(out["ref_image_path"])), ground_truth=rec["olcumler"], demografi=rec["demografi"])
            Path(CALIBRATION_JSON).write_text(json.dumps(cal, indent=4, ensure_ascii=False), encoding="utf-8")
        except Exception as e:  # kalibrasyon hatası ürün verisini geçersiz kılmaz
            print(f"[DeFacto] Kalibrasyon atlandı: {e}")

    out.update({"ground_truth": rec["olcumler"], "beden_tablosu": None, "demografi": rec["demografi"],
                "product_record": rec,
                "views": {name: classified_vr.view for name, idx in chosen.items()
                          for i, classified_vr in classified if i == idx}})
    return out


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="DeFacto ürün + manken ölçüsü veri seti kazıyıcı")
    ap.add_argument("--url", action="append", default=[], help="Ürün URL'si (birden çok verilebilir)")
    ap.add_argument("--category", action="append", default=[], help="Kategori yolu, ör. kadin-t-shirt")
    ap.add_argument("--all", action="store_true", help="Tüm giyim kataloğu (ALL_CATEGORIES)")
    ap.add_argument("--limit", type=int, default=None, help="Kategori başına en fazla YENİ ürün (varsayılan: tümü)")
    ap.add_argument("--out", type=Path, default=DEFACTO_DATASET_DIR)
    ap.add_argument("--delay", type=float, default=DEFAULT_DELAY_S,
                    help="Sayfa istekleri arası en az bekleme (sn; üstüne 0–3 sn rastgele eklenir)")
    ap.add_argument("--visible", action="store_true", help="Görünür Chrome penceresi kullan")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    categories = list(ALL_CATEGORIES) if args.all else list(args.category)
    if not args.url and not categories:
        ap.error("--url, --category veya --all gerekli")

    total = 0
    with DeFactoScraper(headless=not args.visible, min_delay_s=args.delay, out_root=args.out) as s:
        if args.url:
            total += len(s.build_dataset(dict.fromkeys(args.url), overwrite=args.overwrite))
        for cat in categories:  # kategori kategori: uzun taramada ilerleme kaybolmaz
            try:
                urls = s.collect_product_urls(cat, limit=args.limit,
                                              skip_ids=() if args.overwrite else s.known_ids())
                saved = s.build_dataset(urls, overwrite=args.overwrite)
            except DeFactoAccessError as e:   # engel: hiçbir kategoriye devam edilmez
                print(f"[DeFacto] ERİŞİM ENGELLENDİ — tarama durduruldu ({cat}): {e}")
                break
            total += len(saved)
            print(f"[DeFacto] {cat}: {len(saved)} yeni ürün | veri seti: {len(s.known_ids())}")
    print(f"[DeFacto] Toplam {total} ürün kaydedildi → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
