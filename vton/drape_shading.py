"""Ön/arka yerel çizim (gerçek kıyafet fotoğrafının TPS bükmesi) için kumaş dökümü ve arka yaka düzeltmesi.

Düz zemin ürün fotoğrafı ışığı düzdür; vücuda bükülünce karton gibi durur. `drape_shade_map` kıyafet maskesi
üzerinde çarpımsal bir gölge haritası üretir: silüet kenarına doğru yuvarlanma, silindirik gövde, göğüs altından
eteğe artan dikey döküm kıvrımları (kalıba göre genlik), koltuk altı çekme çizgileri; arkada omurga çukuru ve kürek
kemiği ışıkları. `close_back_neckline`: ürün fotoğrafındaki yaka oyuğu (içeriden görünen ön yaka, etiket, askı
kancası) giyilmiş tişörtün düz arka yakası olarak kumaşla doldurulur ve ribana bandı çizilir. Piksel döngüsü yok.
"""
from __future__ import annotations

import cv2
import numpy as np

FOLD_AMP = {"oversize": 0.09, "regular": 0.06, "slim": 0.035, "skinny": 0.015}


def _seg_dist(X, Y, p0, p1):
    v = np.asarray(p1, np.float32) - np.asarray(p0, np.float32)
    L2 = float(v @ v) + 1e-3
    t = np.clip(((X - p0[0]) * v[0] + (Y - p0[1]) * v[1]) / L2, 0.0, 1.0)
    return np.hypot(X - (p0[0] + t * v[0]), Y - (p0[1] + t * v[1])), t


def drape_shade_map(mask: np.ndarray, sh_l_x: float, sh_r_x: float, sh_y: float, torso_h: float,
                    orientation: str = "front", fit_key: str = "regular", seed: int = 11) -> np.ndarray:
    """Kıyafet maskesi (bool) → çarpımsal gölge haritası (maske dışı 1.0)."""
    h, w = mask.shape
    out = np.ones((h, w), np.float32)
    if not mask.any():
        return out
    torso_h = max(float(torso_h), 40.0)
    X = np.arange(w, dtype=np.float32)[None, :]
    Y = np.arange(h, dtype=np.float32)[:, None]
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    shade = 0.82 + 0.18 * (1.0 - np.exp(-dist / (0.045 * torso_h)))
    cx = 0.5 * (sh_l_x + sh_r_x)
    half = max(0.5 * abs(sh_r_x - sh_l_x), 0.25 * torso_h)
    sx = (X - cx) / (1.3 * half)
    shade = shade * (1.0 - 0.08 * np.clip(sx * sx, 0.0, 1.6))

    rows = np.flatnonzero(mask.any(axis=1))
    y_bot = float(rows.max())
    y0 = sh_y + 0.32 * torso_h
    vt = np.clip((Y - y0) / max(y_bot - y0, 1.0), 0.0, 1.0) ** 0.8
    amp = FOLD_AMP.get(fit_key, FOLD_AMP["regular"])
    rng = np.random.default_rng(seed)
    for fx in cx + half * (np.array([-0.95, -0.5, -0.05, 0.45, 0.9]) + rng.uniform(-0.08, 0.08, 5)):
        wav = 0.04 * half * np.sin(Y / torso_h * 3.1 + rng.uniform(0.0, 6.0))
        d = (X - fx - wav) / (0.07 * half)
        shade = shade * (1.0 + amp * rng.uniform(0.7, 1.3) * vt * (np.exp(-d * d) - 0.9 * np.exp(-(d - 1.5) ** 2)))
    for sgn in (-1.0, 1.0):  # koltuk altından içe-aşağı çekme çizgileri
        dd, tt = _seg_dist(X, Y, (cx + sgn * 0.95 * half, sh_y + 0.28 * torso_h),
                           (cx + sgn * 0.35 * half, sh_y + 0.62 * torso_h))
        dd = dd / (0.018 * torso_h)
        shade = shade * (1.0 - 0.5 * amp * (1.0 - tt) * (np.exp(-dd * dd) - 0.7 * np.exp(-(dd - 1.6) ** 2)))
    if orientation == "back":
        band = np.clip((Y - sh_y) / (0.08 * torso_h), 0.0, 1.0) * np.clip((sh_y + 0.68 * torso_h - Y) / (0.1 * torso_h), 0.0, 1.0)
        shade = shade * (1.0 - 0.05 * band * np.exp(-((X - cx) / (0.035 * torso_h)) ** 2))  # omurga çukuru
        for sgn in (-1.0, 1.0):  # kürek kemikleri
            g = np.exp(-(((X - cx - sgn * 0.45 * half) / (0.12 * torso_h)) ** 2
                         + ((Y - sh_y - 0.2 * torso_h) / (0.10 * torso_h)) ** 2))
            shade = shade * (1.0 + 0.04 * g)
    return np.where(mask, shade, 1.0).astype(np.float32)


def close_back_neckline(bgra: np.ndarray, cx: float, sh_y: float, torso_h: float) -> np.ndarray:
    """Arka görünüş: yaka oyuğu ve içindeki açık renkli parçalar (kanca/etiket/iç yaka) kumaşla doldurulur."""
    out = bgra.copy()
    h, w = out.shape[:2]
    a = out[:, :, 3] > 127
    if not a.any():
        return out
    torso_h = max(float(torso_h), 40.0)
    x_l, x_r = int(cx - 0.30 * torso_h), int(cx + 0.30 * torso_h)
    if x_l < 1 or x_r >= w - 1:
        return out
    col_has = a.any(axis=0)
    top = np.where(col_has, np.argmax(a, axis=0), h).astype(np.float32)
    win = max(2, int(0.03 * torso_h))
    y_l = float(np.median(top[max(0, x_l - win):x_l + win]))
    y_r = float(np.median(top[x_r - win:min(w, x_r + win)]))
    if y_l >= h or y_r >= h:
        return out
    X = np.arange(w, dtype=np.float32)[None, :]
    Y = np.arange(h, dtype=np.float32)[:, None]
    t = np.clip((X - x_l) / max(x_r - x_l, 1), 0.0, 1.0)
    y_line = y_l + (y_r - y_l) * t + 0.012 * torso_h * np.sin(np.pi * t)
    span = (X >= x_l) & (X <= x_r)
    zone = span & (Y >= y_line) & (Y <= y_line + 0.16 * torso_h)
    ref = span & a & (Y >= y_line + 0.16 * torso_h) & (Y <= y_line + 0.30 * torso_h)
    if ref.sum() < 20:
        return out
    bgr = out[:, :, :3].astype(np.float32)
    med = np.median(bgr[ref], axis=0)
    lum = bgr.mean(axis=2)
    bad = zone & (~a | (a & (lum > float(med.mean()) + 35.0)))
    if not bad.any():
        return out
    low = np.where(bad.any(axis=0), h - 1 - np.argmax(bad[::-1], axis=0), -1).astype(np.float32)
    fill = zone & (Y <= low[None, :])  # sütunda en alttaki kusura kadar her şey (iç yaka çizgisi dahil)
    rng = np.random.default_rng(3)
    noise = rng.normal(0.0, 1.5, (int(fill.sum()), 1)).astype(np.float32)
    out[fill, :3] = np.clip(med[None, :] + noise, 0, 255).astype(np.uint8)
    out[fill, 3] = 255
    rib = span & (Y >= y_line) & (Y <= y_line + 0.025 * torso_h) & (out[:, :, 3] > 127)
    out[rib, :3] = np.clip(out[rib, :3].astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
    return out
