"""Bol bedenin render'da GÖRÜNMESİ: bel boşluğu, kemer taşması, toplanma kıvrımları ve düşme uyarısı.

Difüzyon / TPS kıyafeti vücuda "oturtur": XXL pantolon S bedende de belde tam duruyormuş gibi görünür. Fiziksel
gerçek: kemer çevresi vücudun kemer hizasındaki çevresinden büyükse pantolon ya kalçaya kayar ya da tamamen
düşer. Burada pantolonun bir kemerle belde TUTULDUĞU varsayılır (ayakta duruş) ve fazla çevre görünür kılınır:

1. Kemer bandı vücuttan yanlara taşar: önden görünen ek en ≈ fazla çevre / π (elips yaklaşımı).
2. Kemerin üst kenarı ile karın arasında koyu açıklık (kemerin içi) görünür.
3. Toplanan kumaş kemerin altında dikey kıvrımlar oluşturur (kıvrım sayısı fazla çevreyle artar).

Durum sınıfları (`waist_verdict`): kemer çevresi vücudun kemer hizası çevresinden ve kalçadan büyükse
"düşer", yalnız kemer hizasından büyükse "kalçaya kayar", küçükse "kapanmaz".
"""
from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np

GAP_THRESHOLD_CM = 6.0          # bu kadar fazla çevrenin altı "rahat bel" sayılır, efekt uygulanmaz


def band_body_circumference(waist_cm: float, hip_cm: float, band_y: float, waist_y: float, hip_y: float) -> float:
    """Kemerin oturduğu yükseklikteki vücut çevresi: doğal bel ile kalça arasında doğrusal geçiş.
    Düşük bel pantolonun kemeri kalçaya yakın oturur; bu yüzden doğal belle kıyaslamak bolluğu abartır."""
    t = float(np.clip((band_y - waist_y) / max(hip_y - waist_y, 1.0), 0.0, 1.0))
    return float(waist_cm + t * (hip_cm - waist_cm))


ADJUSTABLE_WAIST_WORDS = ("eşofman", "jogger", "lastikli", "lastik bel", "bağcık", "bağlamalı bel", "büzgülü bel")


def adjustable_waist(product_name: str) -> bool:
    """Lastikli / bağcıklı bel (eşofman, jogger): bel bolluğu toplanır, kemer gerekmez — 'kalçaya kayar' denmez."""
    from .hd_mask import tr_lower

    name = tr_lower(product_name or "")
    return any(k in name for k in ADJUSTABLE_WAIST_WORDS)


def waist_verdict(garment_waist_cm: float, band_body_cm: float, hip_cm: float, stretch_tol_cm: float,
                  adjustable: bool = False) -> Dict[str, object]:
    """adjustable: lastikli/bağcıklı bel — kalçadan geniş değilse bolluk belde toplanır ('ok')."""
    excess = float(garment_waist_cm - band_body_cm)
    if excess < -stretch_tol_cm:
        return {"code": "tight", "excess_cm": excess,
                "text": f"Bel kapanmaz: kemer vücuttan {abs(excess):.0f} cm dar"}
    if garment_waist_cm > hip_cm + 2.0 and excess > GAP_THRESHOLD_CM:
        return {"code": "falls", "excess_cm": excess,
                "text": f"Kemersiz belden DÜŞER: kemer kalçadan {garment_waist_cm - hip_cm:.0f} cm geniş "
                        f"(görselde kemerle tutulduğu varsayıldı)"}
    if excess > GAP_THRESHOLD_CM and adjustable:
        return {"code": "ok", "excess_cm": excess,
                "text": f"Lastikli/bağcıklı bel: {excess:.0f} cm bolluk belde toplanır"}
    if excess > GAP_THRESHOLD_CM:
        return {"code": "slides", "excess_cm": excess,
                "text": f"Bel {excess:.0f} cm bol: kemersiz kalçaya kayar (görselde kemerle tutulduğu varsayıldı)"}
    return {"code": "ok", "excess_cm": excess, "text": "Bel oturuyor"}


def apply_waist_gap(image_bgr: np.ndarray, garment_mask: np.ndarray, excess_cm: float, cm_per_px: float,
                    band_cm: float = 14.0, protect: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Pantolon maskesinin üst kenarından itibaren `band_cm` boyunca kemer taşması + açıklık + kıvrım uygular.
    `protect`: kıyafetin ÖNÜNDE kalan pikseller (kol/el) — üzerlerine kumaş çizilmez.
    Dönüş: {'image': yeni görüntü, 'mask': yeni maske}. excess_cm ≤ eşik ise değişiklik yapılmaz."""
    if excess_cm <= GAP_THRESHOLD_CM:
        return {"image": image_bgr, "mask": garment_mask}
    h, w = garment_mask.shape[:2]
    m = garment_mask > 127
    rows = np.flatnonzero(m.any(axis=1))
    if rows.size < 10:
        return {"image": image_bgr, "mask": garment_mask}
    top = int(rows[0])
    band = int(np.clip(band_cm / cm_per_px, 20, h - top - 1))
    y0, y1 = top, top + band
    sub = m[y0:y1]
    has = sub.any(axis=1)
    L = np.where(has, np.argmax(sub, axis=1), 0).astype(np.float32)
    R = np.where(has, w - 1 - np.argmax(sub[:, ::-1], axis=1), 0).astype(np.float32)
    # satırlar arasında kenarları yumuşat (kemer düz bir bant gibi davranır)
    L = cv2.GaussianBlur(L.reshape(-1, 1), (1, 0), 6).ravel() if band > 12 else L
    R = cv2.GaussianBlur(R.reshape(-1, 1), (1, 0), 6).ravel() if band > 12 else R
    c = 0.5 * (L + R)
    half = np.maximum(0.5 * (R - L), 1.0)

    extra_px = min(excess_cm / np.pi / cm_per_px, 0.45 * float(half.max()) * 2)   # önden görünen ek en
    fall = np.clip(1.0 - np.arange(band) / band, 0, 1) ** 1.6                       # kemerde tam, aşağı söner
    grow = 0.5 * extra_px * fall                                                    # her yana
    scale = half / (half + grow)                                                    # hedef → kaynak x ölçeği

    X = np.tile(np.arange(w, dtype=np.float32), (band, 1))
    map_x = (c[:, None] + (X - c[:, None]) * scale[:, None]).astype(np.float32)
    map_y = np.repeat(np.arange(y0, y1, dtype=np.float32)[:, None], w, axis=1)
    img = image_bgr.copy()
    msk = garment_mask.copy()
    warped = cv2.remap(image_bgr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wmask = cv2.remap(garment_mask, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    new_m = wmask > 127
    if protect is not None:
        new_m &= ~(protect[y0:y1] > 0)
    img[y0:y1][new_m] = warped[new_m]
    msk[y0:y1] = np.maximum(msk[y0:y1], np.where(new_m, 255, 0).astype(np.uint8))

    # toplanma kıvrımları: kemerden aşağı sönen dikey koyu/açık şeritler
    n_folds = int(np.clip(excess_cm / 5.0, 3, 12))
    u = (X - (c[:, None] - half[:, None] - grow[:, None])) / np.maximum(2 * (half + grow), 1)[:, None]
    wave = np.cos(2 * np.pi * n_folds * u)
    depth = 0.45 * np.clip(excess_cm / 30.0, 0.35, 1.0)
    # keskin gölge vadisi + yumuşak tepe (kumaş kıvrımı ışığı)
    valley = (0.5 - 0.5 * wave) ** 1.6
    crest = np.clip(wave, 0, 1) ** 4
    fold_fall = np.clip(1.0 - np.arange(band) / band, 0, 1)[:, None] ** 0.5
    shade = 1.0 - depth * valley * fold_fall + 0.10 * depth * crest * fold_fall
    region = new_m & (u >= 0) & (u <= 1)
    seg = img[y0:y1].astype(np.float32)
    seg = np.where(region[..., None], seg * shade[..., None], seg)

    # kemer açıklığı: üst kenarın hemen altında ortası derin, kenarlara incelen koyu hilal (kemerin içi)
    gap_h = float(np.clip(excess_cm / 12.0 / cm_per_px, 4, band * 0.22))
    yy = np.arange(band, dtype=np.float32)[:, None]
    rel = np.clip(1.0 - ((X - c[0]) / max(half[0] + grow[0], 1)) ** 2, 0, 1)   # 1 ortada, 0 kenarda
    gap = (yy < 2 + gap_h * np.sqrt(rel)) & region
    gap_soft = cv2.GaussianBlur(gap.astype(np.float32), (0, 0), 1.5)
    seg = seg * (1.0 - 0.62 * gap_soft[..., None])
    img[y0:y1] = np.clip(seg, 0, 255).astype(np.uint8)
    return {"image": img, "mask": msk}
