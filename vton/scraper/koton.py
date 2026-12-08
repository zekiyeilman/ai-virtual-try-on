"""Koton ürün kazıyıcı: ürün ölçü tablosu (düz zemin, beden başına), manken ölçüleri ve görseller.

Koton (Akinon altyapısı) ürün sayfası düz HTTP'ye açıktır; tarayıcı gerekmez. Sayfada:
  - <table class="product-size-chart-info__table">  → beden başına DÜZ ZEMİN ölçüleri (cm; en ölçüleri 1/2),
    DeFacto `ProductVariantMatrixMeasurement` ile aynı anlam
  - "Model Bilgileri" / "Modelin Ölçüleri" / "Modelin Bedeni" → manken boy/bel/göğüs/kalça + giydiği beden
    (ürünlerin yaklaşık yarısında)
  - "Ürün Özellikleri" (Kumaş, Silüet, Ürün Tipi / Stil) + açıklamadaki "Fit: ..." satırı → kalıp ve elastan
  - ld+json Product (ad, görseller) ve BreadcrumbList (Kadın > Giyim > Tişört)

Kayıt, DeFacto ile AYNI veri setine (`dataset/defacto/koton_<no>/`) aynı şemayla yazılır: benchmark, ML ve
"Manken Bedeni + Beden Farkı" eğitimi Koton ürünlerini ayrıca bir şey yapmadan kullanır. Ölçü adları DeFacto
sözlüğüne çevrilir (Boy → Önden uzunluk, Kol Boyu → Kol uzunluğu, Ön Ağ → Önden bel yüksekliği...).
Klasör adı `koton_` önekiyle başlar (iki sitenin 7 haneli ürün numaraları çakışabilir).

Nezaket: sayfa istekleri arası en az 2,5 sn + rastgele; 403/429 alınırsa tarama DURUR (koruma aşılmaz).
Kişisel veri: manken adı yoktur, yalnız ölçüler saklanır; klasör manken fotoğrafı içerdiği için git dışıdır.

Kullanım:
  python -m vton.scraper.koton --category kadin-tisort --limit 20
  python -m vton.scraper.koton --all
  python -m vton.scraper.koton --url https://www.koton.com/...-4156027/
"""
from __future__ import annotations

import argparse
import html as html_lib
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

from .defacto import (DEFACTO_DATASET_DIR, FIT_TYPE_APP, GARMENT_TYPE_BY_ROUTE, KID_DEMOGRAPHICS,
                      MAX_IMAGE_HEIGHT, SKIP_FILE, USER_AGENT, demografi_of, flat_quality_of, norm_tr,
                      normalize_worn_size, parse_category, parse_elastane_pct, parse_fit_type, select_views,
                      stretch_label, valid_height_cm)
from .view_classifier import ViewResult, classify_view

BASE_URL = "https://www.koton.com"
PREFIX = "koton_"
DEFAULT_DELAY_S = 6.0         # nazik hız: 2,5 sn ile 280 üründen sonra site erişimi kısıtladı (2026-11-27)
DEFAULT_JITTER_S = 4.0
IMAGE_WORKERS = 4
REST_EVERY = 40
REST_S = (120.0, 240.0)
BLOCK_WAIT_MIN = (30, 60, 120, 240)   # 403/429'da (--wait-on-block) aynı kimlikle bekleyip yeniden deneme (dk)
MAX_PAGES = 400            # büyük kategoriler 60+ sayfa; son sayfadan sonrası boş döner (döngü orada biter)
LIST_PROGRESS_EVERY = 5    # liste çıkarılırken her N sayfada bir ilerleme satırı (panel bunu gösterir)

# Yetişkin giyim kategorileri (site menüsündeki yollar; çocuk/bebek/iç giyim/aksesuar yok)
ALL_CATEGORIES = (
    "kadin-tisort", "kadin-bluz", "kadin-gomlek", "kadin-sweatshirt", "kadin-kazak-suveter", "kadin-hirka",
    "kadin-ceket", "kadin-blazer-ceket", "kadin-elbise", "kadin-kot-elbise", "kadin-pantolon",
    "kadin-kot-pantolon", "kadin-kargo-pantolon", "kadin-etek", "kadin-kot-etek", "kadin-sort",
    "kadin-kot-sort", "kadin-esofman-alti", "kadin-tayt",
    "erkek-tisort", "erkek-polo-tisort", "erkek-gomlek", "erkek-sweatshirt", "erkek-kazak-suveter",
    "erkek-hirka", "erkek-ceket", "erkek-pantolon", "erkek-kot-pantolon", "erkek-kot-sort", "erkek-esofman-alti",
)

# Koton ölçü adı (norm_tr) → DeFacto ölçü adı (map_measurements / benchmark bu adları tanır)
NAME_MAP = {
    "boy": "Önden uzunluk",
    "yan boy": "Önden uzunluk",      # pantolonda dış boy; varsa "Boy"un yerine geçer
    "gogus": "Göğüs",
    "bel": "Bel",
    "basen": "Basen",
    "kalca": "Basen",
    "kol boyu": "Kol uzunluğu",
    "on ag": "Önden bel yüksekliği",
    "arka ag": "Arkadan bel yüksekliği",
}
_PRIORITY = {"yan boy": 2, "boy": 1}

_PID_RE = re.compile(r"-(\d{7})(?:-\d+)?/?$")
_LIST_RE = re.compile(r'href="(/[a-z0-9\-]+-(\d{7})(?:-\d+)?/)"')
_NUM_RE = re.compile(r"^-?\d+(?:[.,]\d+)?$")


class KotonAccessError(RuntimeError):
    """Site isteği reddetti (403/429): tarama durur, koruma aşılmaya çalışılmaz."""


def product_id_of(url: str) -> Optional[str]:
    m = _PID_RE.search(url.split("?")[0])
    return m.group(1) if m else None


def folder_of(pid: str) -> str:
    return f"{PREFIX}{pid}"


def _text(fragment: str) -> str:
    """HTML parçası → düz metin (iki kez kaçışlı açıklama metni de çözülür)."""
    s = html_lib.unescape(html_lib.unescape(fragment or ""))
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"[ \t\r\f\v]+", " ", s).strip()


def _num(s: str) -> Optional[float]:
    s = s.strip()
    return float(s.replace(",", ".")) if _NUM_RE.match(s) else None


def parse_size_table(page: str) -> Dict[str, Dict[str, float]]:
    """Ürün ölçü tablosu → {beden: {DeFacto ölçü adı: cm}}. 0 / boş hücreler atılır, bilinmeyen adlar korunur."""
    m = re.search(r'<table class="product-size-chart-info__table">(.*?)</table>', page, re.S)
    if not m:
        return {}
    tab = m.group(1)
    head = re.search(r"<thead>(.*?)</thead>", tab, re.S)
    sizes = [_text(x) for x in re.findall(r"<th[^>]*>(.*?)</th>", head.group(1) if head else "", re.S)][1:]
    table: Dict[str, Dict[str, float]] = {s: {} for s in sizes if s}
    prio: Dict[Tuple[str, str], int] = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", tab.split("</thead>")[-1], re.S):
        cells = [_text(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if len(cells) < 2:
            continue
        label, vals = cells[0], cells[1:]
        key = norm_tr(label)
        name = NAME_MAP.get(key, label)
        p = _PRIORITY.get(key, 0)
        for size, raw in zip(sizes, vals):
            v = _num(raw)
            if not size or v is None or v <= 0:
                continue
            if name in table[size] and prio.get((size, name), 0) > p:
                continue
            table[size][name] = v
            prio[(size, name)] = p
    return {s: r for s, r in table.items() if r}


def parse_attributes(page: str) -> Dict[str, str]:
    """'Ürün Özellikleri' penceresi + ürün bilgisi listesi → {norm_anahtar: değer} (ilk görülen kazanır)."""
    info: Dict[str, str] = {}
    pats = (r'modal-product-attributes-text"><strong>(.*?)</strong>\s*:(.*?)</div>',
            r'product-info__list-item"><strong>(.*?)</strong>\s*:(.*?)</div>')
    for pat in pats:
        for k, v in re.findall(pat, page, re.S):
            key = norm_tr(_text(k))
            if key and key not in info:
                info[key] = re.sub(r"\s+", " ", _text(v)).strip(" :/")
    return info


def parse_description_fields(page: str) -> Dict[str, str]:
    """Açıklamadaki 'Fit: Slim Fit<br>Kumaş: ...' satırları (sayfada kaçışlı HTML olarak durur)."""
    out: Dict[str, str] = {}
    for line in _text(page).split("\n"):
        for k, v in re.findall(r"(Fit|Kumaş|Kalıp)\s*:\s*([^\n]+)", line):
            out.setdefault(norm_tr(k), v.strip()[:80])
    return out


def parse_model(info: Dict[str, str]) -> Dict[str, object]:
    """Manken ölçüleri + giydiği beden. 'Boy: 176 / Bel: 59 / Göğüs: 79 / Kalça: 88', 'Jean: 27/32 / Modelin Bedeni: S'."""
    text = " / ".join(v for k, v in info.items() if k.startswith(("model",)))
    t = norm_tr(text)
    out: Dict[str, object] = {}
    for key, word in (("height_cm", "boy"), ("waist_cm", "bel"), ("chest_cm", "gogus"), ("hip_cm", "kalca")):
        m = re.search(rf"\b{word}\s*:\s*(\d+(?:[.,]\d+)?)", t)
        if m:
            v = float(m.group(1).replace(",", "."))
            if key == "height_cm":
                v = valid_height_cm(v * 100.0 if v < 3.0 else v)
            out[key] = v
    size = None
    m = re.search(r"modelin bedeni\s*:\s*([a-z0-9/]+)", t)
    if m:
        size = m.group(1)
    elif info.get("modelin bedeni") and ":" not in info["modelin bedeni"]:
        size = info["modelin bedeni"].strip()
    else:
        m = re.search(r"jean\s*:\s*(\d{2}(?:/\d{2})?)", t)
        size = m.group(1) if m else None
    out["worn_size_raw"] = size.upper() if size else None
    return out


def _ld_blocks(page: str) -> List[dict]:
    out = []
    for raw in re.findall(r'<script type="application/ld\+json">(.*?)</script>', page, re.S):
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return out


def build_record(page: str, url: str) -> Dict[str, object]:
    """Koton ürün sayfası HTML'i → DeFacto şemasında ground_truth.json kaydı."""
    lds = _ld_blocks(page)
    prod = next((b for b in lds if b.get("@type") == "Product"), {})
    crumbs_ld = next((b for b in lds if b.get("@type") == "BreadcrumbList"), {})
    crumbs = [str(i.get("name", "")).strip() for i in crumbs_ld.get("itemListElement") or []]
    category_path = " > ".join(crumbs[1:-1])
    name = str(prod.get("name") or (crumbs[-1] if crumbs else "")).strip()
    info = parse_attributes(page)
    desc = parse_description_fields(page)
    cat = parse_category(crumbs[-2] if len(crumbs) >= 2 else "", category_path, name)

    mg = parse_model(info)
    model_gt = {k: mg.get(k) for k in ("height_cm", "chest_cm", "waist_cm", "hip_cm")}
    model_gt["worn_size_raw"] = mg.get("worn_size_raw")
    model_gt["worn_size"] = normalize_worn_size(mg.get("worn_size_raw"))

    size_table = parse_size_table(page)
    composition = info.get("kumas") or info.get("dis") or desc.get("kumas") or ""
    elastane = parse_elastane_pct(composition)
    fit_raw = desc.get("fit") or desc.get("kalip") or info.get("siluet") or info.get("urun tipi / stil")
    fit, fit_src = parse_fit_type(fit_raw, name, " ".join(filter(None, (info.get("siluet"),
                                                                        info.get("urun tipi / stil")))))
    from ..garment_dims import pick_table_row
    from .defacto import map_measurements

    # Manken "S" giymiş, tablo 34–46 olabilir: önce birebir etiket, yoksa ortak beden (36 ↔ S) eşlemesi
    sample = model_gt["worn_size_raw"]
    picked = None
    if sample:
        picked = ((sample, size_table[sample]) if sample in size_table
                  else pick_table_row(size_table, model_gt["worn_size"]) if model_gt["worn_size"] else None)
    garment_gt = dict(map_measurements(picked[1] if picked else {}))
    garment_gt.update({"fit_type": fit, "fit_type_raw": fit_raw, "fit_source": fit_src, "elastane_pct": elastane,
                       "composition": composition, "measured_size_raw": picked[0] if picked else None})

    pid = product_id_of(url) or ""
    code = re.search(r'"base_code"\s*:\s*"([^"]+)"', page)
    gender_text = crumbs[1] if len(crumbs) > 1 else ""
    canonical, sub = cat if cat else (None, None)
    images = prod.get("image") or []
    if isinstance(images, str):
        images = [images]
    return {
        "source": "koton",
        "url": url,
        "product_id": folder_of(pid),
        "product_code": code.group(1) if code else None,
        "product_name": name,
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
        "pictures": [{"name": u.rsplit("/", 1)[-1], "url": u, "order": i + 1, "site_perspective": None}
                     for i, u in enumerate(images)],
        "olcumler": {k: v for k, v in {
            "manken_boy": model_gt.get("height_cm"), "manken_gogus": model_gt.get("chest_cm"),
            "manken_bel": model_gt.get("waist_cm"), "manken_kalca": model_gt.get("hip_cm"),
            "urun_on_boy": garment_gt.get("length_cm"),
        }.items() if v},
    }


def list_product_urls(page: str) -> List[str]:
    """Kategori sayfası → ürün URL'leri (sıra korunur, tekrarsız)."""
    return list(dict.fromkeys(BASE_URL + m.group(1) for m in _LIST_RE.finditer(page)))


# ---------------------------------------------------------------------------
# Kazıyıcı
# ---------------------------------------------------------------------------
@dataclass
class KotonScraper:
    min_delay_s: float = DEFAULT_DELAY_S
    jitter_s: float = DEFAULT_JITTER_S
    out_root: Path = DEFACTO_DATASET_DIR
    _http: requests.Session = field(default_factory=requests.Session, init=False, repr=False)
    _last: float = field(default=0.0, init=False, repr=False)

    def _throttle(self) -> None:
        wait = self.min_delay_s + random.uniform(0.0, self.jitter_s) - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()

    def _get_page(self, url: str) -> Optional[str]:
        """Sayfa isteği (nazik hız). 404 → None; 403/429 → KotonAccessError; ağ kopukluğunda bekleyip yeniden dener."""
        self._throttle()
        for attempt in range(8):
            try:
                r = self._http.get(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "tr-TR,tr;q=0.9"},
                                   timeout=30)
            except requests.RequestException:
                time.sleep(min(60.0, 3.0 * (attempt + 1)))
                continue
            if r.status_code in (403, 429):
                raise KotonAccessError(f"HTTP {r.status_code}: {url}")
            if r.status_code == 404:
                return None
            if r.status_code >= 500:
                time.sleep(5.0 * (attempt + 1))
                continue
            r.encoding = "utf-8"
            return r.text
        raise RuntimeError(f"Sayfa alınamadı (ağ): {url}")

    def gorsel_indir(self, img_url: str) -> Optional[np.ndarray]:
        for attempt in range(3):
            try:
                r = self._http.get(img_url, headers={"User-Agent": USER_AGENT}, timeout=30)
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

    def known_ids(self) -> set:
        """Veri setindeki ve kalıcı olarak atlanan Koton ürünleri (çıplak 7 haneli numara)."""
        root = Path(self.out_root)
        ids = {p.parent.name[len(PREFIX):] for p in root.glob(f"{PREFIX}*/ground_truth.json")}
        skip_file = root / SKIP_FILE
        if skip_file.exists():
            ids |= {ln.strip()[len(PREFIX):] for ln in skip_file.read_text(encoding="utf-8").splitlines()
                    if ln.strip().startswith(PREFIX)}
        return ids

    def collect_product_urls(self, category_slug: str, limit: Optional[int] = 20,
                             skip_ids: Iterable[str] = ()) -> List[str]:
        """Kategori sayfalarını (?page=N) yeni ürün gelmeyene ya da `limit` YENİ ürün dolana kadar gezer."""
        skip = {str(i) for i in skip_ids}
        seen: Dict[str, None] = {}
        for page_no in range(1, MAX_PAGES + 1):
            url = f"{BASE_URL}/{category_slug.strip('/')}/" + (f"?page={page_no}" if page_no > 1 else "")
            page = self._get_page(url)
            if page is None:
                break
            before = len(seen)
            for u in list_product_urls(page):
                seen.setdefault(u, None)
            fresh = [u for u in seen if product_id_of(u) not in skip]
            if len(seen) == before or (limit is not None and len(fresh) >= limit):
                break
            if page_no % LIST_PROGRESS_EVERY == 0:
                print(f"[Koton] {category_slug}: liste taranıyor — sayfa {page_no}, {len(seen)} ürün", flush=True)
        fresh = [u for u in seen if product_id_of(u) not in skip]
        print(f"[Koton] {category_slug}: listede {len(seen)} ürün, {len(seen) - len(fresh)} zaten veri setinde")
        return fresh if limit is None else fresh[:limit]

    def fetch_product(self, url: str) -> Optional[Dict[str, object]]:
        page = self._get_page(url)
        return build_record(page, url) if page else None

    def _skip(self, pid: str) -> None:
        Path(self.out_root).mkdir(parents=True, exist_ok=True)
        with open(Path(self.out_root) / SKIP_FILE, "a", encoding="utf-8") as f:
            f.write(folder_of(pid) + "\n")

    def save_product(self, url: str, overwrite: bool = False) -> Optional[Path]:
        pid = product_id_of(url)
        if not pid:
            print(f"[Koton] Ürün numarası yok, atlandı: {url}")
            return None
        out_dir = Path(self.out_root) / folder_of(pid)
        if (out_dir / "ground_truth.json").exists() and not overwrite:
            return out_dir
        rec = self.fetch_product(url)
        if rec is None:
            self._skip(pid)
            return None
        kid = rec.get("demografi") in KID_DEMOGRAPHICS
        has_model = any(rec["model_gt"].get(k) for k in ("height_cm", "chest_cm", "waist_cm", "hip_cm"))
        if rec["category"] is None or kid or not (rec["size_table"] or has_model):
            why = "çocuk ürünü" if kid else ("kategori çözülemedi" if rec["category"] is None else "ölçü yok")
            print(f"[Koton] {why}, atlandı: {url}")
            self._skip(pid)
            return None
        out_dir.mkdir(parents=True, exist_ok=True)

        from concurrent.futures import ThreadPoolExecutor

        urls = [p["url"] for p in rec["pictures"]]
        with ThreadPoolExecutor(max_workers=IMAGE_WORKERS) as pool:   # statik CDN (ktnimg2.mncdn.com)
            imgs: List[Optional[np.ndarray]] = list(pool.map(self.gorsel_indir, urls))
        routing, classified = [], []
        for i, (img_url, img) in enumerate(zip(urls, imgs)):
            entry = {"url": img_url, "site_perspective": None}
            if img is not None:
                vr: ViewResult = classify_view(img)
                classified.append((i, vr))
                entry.update(vr.to_dict())
            routing.append(entry)
        fq = flat_quality_of(imgs, classified)
        for i, q in fq.items():
            routing[i]["flat_quality"] = q
        chosen = select_views(classified, fq)
        images: Dict[str, str] = {}
        for name, idx in chosen.items():
            cv2.imwrite(str(out_dir / f"{name}.jpg"), imgs[idx], [cv2.IMWRITE_JPEG_QUALITY, 94])
            images[name] = f"{name}.jpg"
            routing[idx]["saved_as"] = f"{name}.jpg"
        rec["images"] = images
        rec["image_routing"] = routing
        (out_dir / "ground_truth.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        mg = rec["model_gt"]
        print(f"[Koton] {out_dir.name}: {rec['category']}/{rec['garment_gt']['fit_type']} | "
              f"manken {mg.get('height_cm')}cm {mg.get('chest_cm')}/{mg.get('waist_cm')}/{mg.get('hip_cm')} "
              f"beden={mg.get('worn_size_raw')} | tablo={len(rec['size_table'])} beden | görseller={sorted(images)}")
        return out_dir

    def build_dataset(self, urls: Iterable[str], overwrite: bool = False) -> List[Path]:
        saved: List[Path] = []
        for n, url in enumerate(urls, 1):
            if n % REST_EVERY == 0:
                rest = random.uniform(*REST_S)
                print(f"[Koton] {n} ürün — {rest:.0f} sn mola")
                time.sleep(rest)
            try:
                p = self.save_product(url, overwrite=overwrite)
                if p is not None:
                    saved.append(p)
            except KotonAccessError:
                raise
            except Exception as e:  # tek ürünün bozuk verisi taramayı durdurmaz
                print(f"[Koton] Ürün atlandı ({type(e).__name__}: {e}): {url}")
        return saved


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Koton ürün ölçü tablosu + manken ölçüsü kazıyıcı (DeFacto veri setine)")
    ap.add_argument("--url", action="append", default=[], help="Ürün URL'si (birden çok verilebilir)")
    ap.add_argument("--category", action="append", default=[], help="Kategori yolu, ör. kadin-tisort")
    ap.add_argument("--all", action="store_true", help="Tüm yetişkin giyim kategorileri (ALL_CATEGORIES)")
    ap.add_argument("--limit", type=int, default=None, help="Kategori başına en fazla YENİ ürün (varsayılan: tümü)")
    ap.add_argument("--out", type=Path, default=DEFACTO_DATASET_DIR)
    ap.add_argument("--delay", type=float, default=DEFAULT_DELAY_S, help="Sayfa istekleri arası en az bekleme (sn)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--wait-on-block", action="store_true",
                    help="403/429'da durmak yerine artan sürelerle (30 dk → 4 sa) bekleyip yeniden dene; "
                         "engel sürerse durur. Kimlik/hız değiştirilmez, engel aşılmaya çalışılmaz")
    args = ap.parse_args(argv)
    categories = list(ALL_CATEGORIES) if args.all else list(args.category)
    if not args.url and not categories:
        ap.error("--url, --category veya --all gerekli")

    s = KotonScraper(min_delay_s=args.delay, out_root=args.out)
    total = 0
    waits = list(BLOCK_WAIT_MIN) if args.wait_on_block else []
    todo = categories[:]
    if args.url:
        todo.insert(0, None)          # None = verilen ürün URL'leri
    while todo:
        cat = todo[0]
        try:
            if cat is None:
                total += len(s.build_dataset(dict.fromkeys(args.url), overwrite=args.overwrite))
            else:
                urls = s.collect_product_urls(cat, limit=args.limit,
                                              skip_ids=() if args.overwrite else s.known_ids())
                saved = s.build_dataset(urls, overwrite=args.overwrite)
                total += len(saved)
                print(f"[Koton] {cat}: {len(saved)} yeni ürün | Koton toplam: {len(s.known_ids())}")
            todo.pop(0)
        except KotonAccessError as e:
            if not waits:
                print(f"[Koton] ERİŞİM ENGELLENDİ — tarama durduruldu: {e}")
                break
            wait = waits.pop(0)
            print(f"[Koton] Site erişimi kısıtladı ({e}) — {wait} dk bekleniyor, sonra aynı yerden "
                  f"devam (kalan deneme: {len(waits)})", flush=True)
            time.sleep(wait * 60)
    print(f"[Koton] Toplam {total} ürün kaydedildi → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
