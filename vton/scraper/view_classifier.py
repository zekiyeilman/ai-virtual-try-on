"""Ürün görseli yön sınıflandırıcı: ön / arka / yan / flat-lay / detay.

MediaPipe Pose (GlobalModelRegistry singleton) ile mankenli görselleri yönüne göre ayırır;
iskelet bulunamayan görsellerde kenar çerçevesi standart sapması (sigma_border) ile
düz zemin (flat-lay) ürün fotoğrafını yakın çekim detaydan ayırır.
Saf fonksiyonlar (`classify_landmarks`, `border_sigma`) model gerektirmeden test edilebilir.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import cv2
import numpy as np

# MediaPipe Pose landmark indeksleri
NOSE, L_EYE, R_EYE = 0, 2, 5
L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
L_ELB, R_ELB, L_WRI, R_WRI = 13, 14, 15, 16
L_ANK, R_ANK, L_HEEL, R_HEEL = 27, 28, 29, 30

FLAT_LAY_SIGMA_MAX = 15.0   # kenar çerçevesi std < 15 → düz zemin (spec)
BORDER_PX = 10
SIDE_RATIO_MAX = 0.42       # omuz genişliği / gövde boyu; yan profilde omuzlar üst üste biner
VIS_MIN = 0.5
RAISED_ARM_PENALTY = 15.0   # bilek dirsekten yukarıda (çanta askısı, saç, poz): kol kıyafetin önünü/omzunu kapatır


@dataclass(frozen=True)
class ViewResult:
    view: str                  # "front" | "back" | "side" | "flat_lay" | "detail"
    full_body: bool            # baş + ayak bilekleri görünür (boy ölçümü için gerekli)
    score: float               # aynı yöndeki görseller arasında seçim için kalite skoru
    sigma_border: float
    shoulder_torso_ratio: Optional[float] = None
    face_visibility: Optional[float] = None

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def border_sigma(image_bgr: np.ndarray, border_px: int = BORDER_PX) -> float:
    """Görüntünün dış çerçevesindeki gri ton standart sapması (düz fon ≈ 1-5, kenara değen kumaş > 15)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    b = int(max(1, min(border_px, gray.shape[0] // 4, gray.shape[1] // 4)))
    strips = np.concatenate(
        (gray[:b].ravel(), gray[-b:].ravel(), gray[b:-b, :b].ravel(), gray[b:-b, -b:].ravel())
    ).astype(np.float32)
    return float(strips.std())


def landmarks_to_array(pose_landmarks) -> np.ndarray:
    """MediaPipe NormalizedLandmarkList → (33, 4) dizi: x, y, z, visibility."""
    return np.array([(p.x, p.y, p.z, p.visibility) for p in pose_landmarks.landmark], dtype=np.float32)


def classify_landmarks(lm: np.ndarray, width: int, height: int) -> Optional[ViewResult]:
    """(33, 4) landmark dizisinden yön tahmini. Gövde güvenilir değilse None (insan yok)."""
    vis = lm[:, 3]
    if float(vis[[L_SH, R_SH]].mean()) < VIS_MIN:
        return None
    xs, ys = lm[:, 0] * width, lm[:, 1] * height
    sh_w = abs(float(xs[L_SH] - xs[R_SH]))
    hips_ok = float(vis[[L_HIP, R_HIP]].mean()) >= VIS_MIN
    torso_h = abs(float(ys[[L_HIP, R_HIP]].mean() - ys[[L_SH, R_SH]].mean())) if hips_ok else 0.0
    ratio = sh_w / torso_h if torso_h > 1.0 else None
    face_vis = float(vis[[NOSE, L_EYE, R_EYE]].mean())

    if ratio is not None and ratio < SIDE_RATIO_MAX:
        view = "side"
    elif face_vis >= 0.6 and xs[L_SH] > xs[R_SH]:
        # Önden bakışta kişinin sol omzu görüntünün sağında kalır
        view = "front"
    else:
        view = "back"

    # Arka duruşta yüz görünmez; tam boy = gövde + ayak bilekleri (boy, silüetten ölçülür)
    full_body = bool(float(vis[[L_ANK, R_ANK]].mean()) >= VIS_MIN and hips_ok)
    core_vis = float(vis[[L_SH, R_SH, L_HIP, R_HIP]].mean())
    score = core_vis * 60.0 + (40.0 if full_body else 0.0) + (10.0 * face_vis if view == "front" else 0.0)
    # Kalkık kol kıyafetin omuz/göğüs bölgesini kapatır → ayıklamada doldurma lekesi; kolları aşağıda kare yeğlenir
    for elb, wri in ((L_ELB, L_WRI), (R_ELB, R_WRI)):
        if min(vis[elb], vis[wri]) >= VIS_MIN and ys[wri] < ys[elb]:
            score -= RAISED_ARM_PENALTY
    return ViewResult(view, full_body, round(score, 3), 0.0, ratio, face_vis)


def classify_view(image_bgr: np.ndarray) -> ViewResult:
    """Görseli sınıflandırır. MediaPipe modeli `get_global_models()` singleton'ından gelir."""
    from ..category_router import get_global_models

    h, w = image_bgr.shape[:2]
    sigma = border_sigma(image_bgr)
    res = get_global_models().detect_pose(image_bgr, is_rgb=False)
    if res is not None and res.pose_landmarks is not None:
        vr = classify_landmarks(landmarks_to_array(res.pose_landmarks), w, h)
        if vr is not None:
            return ViewResult(vr.view, vr.full_body, vr.score, sigma, vr.shoulder_torso_ratio, vr.face_visibility)
    view = "flat_lay" if sigma < FLAT_LAY_SIGMA_MAX else "detail"
    return ViewResult(view, False, round(100.0 - sigma, 3), sigma)
