"""Görünüş fotoğraflarını ortak çerçevede ortografik dokuya çevirir (projektif dokulama için).

Doku pikseli (u, v) → (x ya da z cm, y cm) → kayıt dönüşümünün tersi → kaynak piksel (cv2.remap, vektörel).
Aynı kadrajdaki her görüntü (kullanıcı fotoğrafı, deneme sonucu, ısı haritası) aynı dönüşümle çevrilir;
bu yüzden deneme sonucu dokusu doğrudan manken üzerine oturur. Silüet dışı, en yakın kişi pikseliyle
doldurulur (ağ kenarı arka plana taşarsa gri saçak oluşmasın).
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .registration import ViewReg

TEX_H = 2048


def texture_grid(u_range: Tuple[float, float], y_range: Tuple[float, float], tex_h: int = TEX_H):
    """Doku boyutu ve piksel merkezlerinin cm koordinatları."""
    u0, u1 = u_range
    y0, y1 = y_range
    cpt = (y1 - y0) / float(tex_h)
    tw = max(8, int(round((u1 - u0) / cpt)))
    us = u0 + (np.arange(tw) + 0.5) * (u1 - u0) / tw
    ys = y1 - (np.arange(tex_h) + 0.5) * cpt          # üst satır = en yüksek y
    return us, ys


def warp_maps(reg: ViewReg, img_shape, u_range, y_range, tex_h: int = TEX_H):
    """remap haritaları: doku pikseli → kaynak görüntü pikseli (görüntü analizden farklı çözünürlükte olabilir)."""
    ih, iw = img_shape[:2]
    sx, sy = iw / float(reg.width), ih / float(reg.height)
    us, ys = texture_grid(u_range, y_range, tex_h)
    cols = (reg.cm_to_col(us) * sx).astype(np.float32)
    rows = (reg.cm_to_row(ys) * sy).astype(np.float32)
    map_x = np.ascontiguousarray(np.broadcast_to(cols[None, :], (len(ys), len(us))))
    map_y = np.ascontiguousarray(np.broadcast_to(rows[:, None], (len(ys), len(us))))
    return map_x, map_y


def bleed_fill(img: np.ndarray, mask: np.ndarray, band_px: int = 48) -> np.ndarray:
    """Maske dışındaki pikselleri en yakın maske pikselinin rengiyle doldurur (bant içinde). Vektörel."""
    if mask is None or not mask.any():
        return img
    inv = np.where(mask, 0, 1).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zy, zx = np.nonzero(inv == 0)
    lut_y = np.zeros(labels.max() + 1, np.int32)
    lut_x = np.zeros(labels.max() + 1, np.int32)
    lab_at_zero = labels[zy, zx]
    lut_y[lab_at_zero] = zy
    lut_x[lab_at_zero] = zx
    out = img.copy()
    sel = (inv == 1) & (dist <= band_px)
    ly, lx = lut_y[labels[sel]], lut_x[labels[sel]]
    out[sel] = img[ly, lx]
    return out


ALPHA_FLOOR = 4        # geçersiz piksel tam saydam olmasın (webp RGB'yi korusun; gölgelendirici a² ile ağırlıklar)
ERODE_PX = 7           # kişi kenarındaki ten/duvar karışık halka dokudan atılır (≈0,6 cm)


def warp_view(img: np.ndarray, reg: ViewReg, u_range, y_range, mask: Optional[np.ndarray] = None,
              tex_h: int = TEX_H, band_px: int = 600) -> np.ndarray:
    """Görüntüyü dokuya çevirir; mask (analiz çözünürlüğünde kişi maskesi) verilirse kenarlar doldurulur."""
    map_x, map_y = warp_maps(reg, img.shape, u_range, y_range, tex_h)
    tex = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if mask is not None:
        mx = (map_x * (reg.width / float(img.shape[1]))).astype(np.float32)
        my = (map_y * (reg.height / float(img.shape[0]))).astype(np.float32)
        m = cv2.remap(mask.astype(np.uint8) * 255, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) > 127
        m = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ERODE_PX + 1,) * 2)) > 0
        tex = bleed_fill(tex, m, band_px)
        a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.5)
        alpha = np.clip(a * 255.0, ALPHA_FLOOR, 255).astype(np.uint8)
        return np.dstack([tex, alpha])
    return np.dstack([tex, np.full(tex.shape[:2], 255, np.uint8)])


def warp_mask(mask: np.ndarray, reg: ViewReg, u_range, y_range, tex_h: int = TEX_H) -> np.ndarray:
    map_x, map_y = warp_maps(reg, mask.shape, u_range, y_range, tex_h)
    return cv2.remap(mask.astype(np.uint8) * 255, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def fill_arms(front: np.ndarray, fmask: np.ndarray, back: Optional[np.ndarray], side: Optional[np.ndarray],
              smask: Optional[np.ndarray]) -> None:
    """Dirsek altı kol bölgesini (yerinde) ön fotoğraftaki koldan doldurur.
    Arka doku: ön ve arka doku aynı (x, y) formülüyle okunur → ön kol pikselleri aynen kopyalanır.
    Yan doku: el pikselleri uyluğa sızmasın diye bölge geçersiz (alfa tabanı) kalır, rengi ön koldan satır satır
    ortalama ten rengidir; kolun yanı ön/arka dokudan, başka görünüş yoksa bu tenden boyanır. Hepsi vektörel."""
    fm = cv2.erode(fmask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if back is not None and back.shape == front.shape:
        bm = fm & (back[..., 3] < 128)      # arka fotoğrafta geçerli (ör. kalça) piksel korunur; yalnız boşluk dolar
        back[bm, :3] = front[bm, :3]
        back[bm, 3] = 255
    if side is not None and smask is not None and fm.any():
        cnt = fm.sum(axis=1).astype(np.float64)
        ok = cnt > 3
        if ok.sum() >= 2:
            rows = np.arange(front.shape[0])
            col = np.zeros((front.shape[0], 3), np.float64)
            for c in range(3):
                sums = (front[..., c].astype(np.float64) * fm).sum(axis=1)
                mean = np.where(ok, sums / np.maximum(cnt, 1), 0.0)
                col[:, c] = np.interp(rows, rows[ok], mean[ok])
                col[:, c] = np.convolve(np.pad(col[:, c], 10, mode="edge"), np.ones(21) / 21.0, mode="valid")
            sm = cv2.erode(smask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            yy, xx = np.nonzero(sm)
            side[yy, xx, :3] = col[yy].astype(np.uint8)
            side[yy, xx, 3] = ALPHA_FLOOR      # geçersiz kalır: ağırlığı ancak başka görünüş yoksa devreye girer
