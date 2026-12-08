"""Görsel yardımcıları: güvenli dosya çözümleme, önbellekli küçük görseller, kıyafet kesiti (cutout), renk paleti."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from . import config

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def resolve_virtual(src: str) -> Optional[Path]:
    """'ds/<ürün>/<dosya>' (veri seti) ya da 'data/<göreli yol>' (out/web_data) → gerçek yol; dışarı kaçış yok."""
    src = (src or "").replace("\\", "/").lstrip("/")
    if src.startswith("ds/"):
        base, rel = config.DATASET_DIR, src[3:]
    elif src.startswith("data/"):
        base, rel = config.DATA_DIR, src[5:]
    else:
        return None
    try:
        p = (base / rel).resolve()
        p.relative_to(base.resolve())
    except Exception:
        return None
    if p.suffix.lower() not in ALLOWED_EXT or not p.is_file():
        return None
    return p


def thumb(path: Path, width: int) -> Path:
    """Genişliği `width` olan WebP (saydamlık korunur); kaynak değişince yenilenir."""
    width = int(np.clip(width, 64, 1600))
    st = path.stat()
    key = hashlib.sha1(f"{path}|{st.st_mtime_ns}|{st.st_size}|{width}".encode()).hexdigest()[:20]
    out = config.CACHE_DIR / "thumbs" / f"{key}.webp"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_WEBP_QUALITY, 86])
    return out


def make_cutout(src_png: Path, dst: Path, max_h: int = 900) -> bool:
    """Ayıklanmış kıyafet PNG'si (RGBA) → saydam kenarları kırpılmış WebP (askı görünümü için)."""
    img = cv2.imread(str(src_png), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        return False
    a = img[:, :, 3]
    ys, xs = np.nonzero(a > 24)
    if ys.size < 50:
        return False
    pad = 6
    y0, y1 = max(0, ys.min() - pad), min(img.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(img.shape[1], xs.max() + pad + 1)
    crop = img[y0:y1, x0:x1]
    if crop.shape[0] > max_h:
        s = max_h / crop.shape[0]
        crop = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max_h), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), crop, [cv2.IMWRITE_WEBP_QUALITY, 90])
    return True


def _hex(bgr) -> str:
    b, g, r = (int(np.clip(v, 0, 255)) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def palette(path: Path, k: int = 3) -> List[str]:
    """Baskın renkler (k-ortalama). Saydam PNG'de alfa, düz zeminde kenar renginden farklı pikseller kullanılır."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return []
    if img.ndim == 3 and img.shape[2] == 4:
        mask = img[:, :, 3] > 200
        img = img[:, :, :3]
    else:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(np.float32)
        bg = np.median(border, axis=0)
        mask = np.linalg.norm(img.astype(np.float32) - bg, axis=2) > 28
        h, w = mask.shape
        inner = np.zeros_like(mask)
        inner[int(h * 0.1):int(h * 0.9), int(w * 0.15):int(w * 0.85)] = True
        mask &= inner
    px = img[mask]
    if px.shape[0] < 50:
        return []
    if px.shape[0] > 20000:
        px = px[np.random.default_rng(0).choice(px.shape[0], 20000, replace=False)]
    data = px.astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    k = min(k, max(1, data.shape[0] // 50))
    _, labels, centers = cv2.kmeans(data, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k)
    order = np.argsort(-counts)
    return [_hex(centers[i]) for i in order if counts[i] > 0.08 * counts.sum()]
