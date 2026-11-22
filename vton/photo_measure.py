"""Ürün fotoğrafından kıyafet ölçümü (manken üzerinde) ve fotoğraf kalite puanı.

Neden: Beden aralıkları (grading) ürünler arasında neredeyse sabittir (göğüs düz eni beden başına ≈ +2,35 cm,
sapma ±0,2 cm). Bir ürünün TEK bir bedeninin ölçüsü bilinirse diğer bedenler ±%5 içinde %95 isabetle bulunur
(DeFacto, 350 ürün). Dolayısıyla asıl bilinmeyen ürünün "çapa" ölçüsüdür ve ürüne özgü tek kanıt fotoğraftır:
manken boyu ürün açıklamasında verildiği için cm/piksel ölçeği kör kalibrasyondan (IPD) çok daha güvenilirdir.

Ölçümler (cm, mankenin giydiği beden):
  - üst giyim: gövde satırlarında görünür en (göğüs → etek ucu), omuz çizgisinden etek ucuna boy
  - alt giyim: kemer eni, basen satırı eni, boy (kemer → paça)
  - elbise: göğüs / bel / basen satırı eni ve boy
Görünür en ≠ düz en; dönüşüm (drape, derinlik) öğrenen modelde (`fit_learning.AnchorGradeModel`) yapılır.

Kalite: yamuk/katlanmış düz zemin ya da yan dönük/kolları gövdeyi kesen manken pozundan ÖLÇÜ ALINMAZ;
`model_photo_quality` ve `flatlay_quality` 0–1 puan verir, `MIN_QUALITY` altı ölçüm reddedilir.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import cv2
import numpy as np

MIN_QUALITY = 0.45
# SegFormer sınıfları
_GARMENT_LABELS = {"upper_body": (4,), "lower_body": (6, 5), "full_body": (7, 4, 5)}
_PERSON_EXCLUDE = (0, 16)  # arka plan, çanta
# Gövde boyu T = kalça_y − omuz_y cinsinden ölçüm satırları
UPPER_ROWS = (0.25, 0.40, 0.55, 0.70, 0.85, 1.00)


def _largest(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    return lab == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))


def _row_extent(mask: np.ndarray, y: int, band: int) -> Optional[float]:
    """Satır bandında kıyafetin soldan sağa toplam yayılımı (px, medyan). Kollar ayrı sınıf olduğundan
    yalnız kıyafet pikselleri sayılır; el/kol kapanması önceden doldurulmuş olmalıdır."""
    h = mask.shape[0]
    rows = mask[max(0, y - band): min(h, y + band + 1)]
    has = rows.any(axis=1)
    if not has.any():
        return None
    first = np.argmax(rows, axis=1)
    last = rows.shape[1] - 1 - np.argmax(rows[:, ::-1], axis=1)
    return float(np.median((last - first + 1)[has]))


def model_photo_quality(lm, w: int, h: int, person: np.ndarray) -> Dict[str, float]:
    """Manken fotoğrafının ölçüme uygunluğu (0–1). Önden, dik, tam boy, omuz/kalça yatay ve kolları gövdeden
    ayrık poz yüksek puan alır. `lm`: MediaPipe 33 nokta."""
    x = np.array([p.x for p in lm]) * w
    y = np.array([p.y for p in lm]) * h
    vis = np.array([p.visibility for p in lm])
    sh_w = abs(x[11] - x[12])
    torso = max(abs(0.5 * (y[23] + y[24]) - 0.5 * (y[11] + y[12])), 1.0)
    frontal = float(np.clip((sh_w / torso - 0.45) / 0.30, 0, 1))          # yan dönük → 0
    sh_tilt = abs(np.degrees(np.arctan2(y[11] - y[12], x[11] - x[12] + 1e-6)))
    sh_tilt = min(sh_tilt, 180 - sh_tilt)
    hip_tilt = abs(np.degrees(np.arctan2(y[23] - y[24], x[23] - x[24] + 1e-6)))
    hip_tilt = min(hip_tilt, 180 - hip_tilt)
    level = float(np.clip(1 - (max(sh_tilt, hip_tilt) - 3) / 12, 0, 1))  # >15° eğik → 0
    mid_sh, mid_hip = 0.5 * (x[11] + x[12]), 0.5 * (x[23] + x[24])
    lean = abs(mid_sh - mid_hip) / torso
    upright = float(np.clip(1 - (lean - 0.05) / 0.25, 0, 1))
    rows = np.flatnonzero(person.any(axis=1))
    full = bool(rows.size and rows[0] > 2 and rows[-1] < h - 3 and vis[[27, 28]].mean() >= 0.5)
    # bilekler gövde çizgisinin içinde mi (kollar kıyafeti kapatıyor)
    hip_l, hip_r = sorted((x[23], x[24]))
    wrists_in = float(np.mean([(hip_l + 0.1 * sh_w) < x[i] < (hip_r - 0.1 * sh_w) for i in (15, 16)]))
    score = (0.35 * frontal + 0.25 * level + 0.20 * upright + 0.20 * (1 - wrists_in)) * (1.0 if full else 0.6)
    return {"quality": round(float(score), 3), "frontal": round(frontal, 3), "level": round(level, 3),
            "upright": round(upright, 3), "full_body": full, "wrists_over_torso": wrists_in}


FLATLAY_MASK_SIDE = 480   # GrabCut bu boyutta çalışır (~0,3 sn/görsel), maske asıl boyuta büyütülür


def _fill_holes(m: np.ndarray) -> np.ndarray:
    m = m.astype(np.uint8)
    filled = m.copy()
    ff = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    cv2.floodFill(filled, ff, (0, 0), 1)
    return (m | (1 - filled)) > 0


def flatlay_mask(image_bgr: np.ndarray, thresh: float = 28.0) -> np.ndarray:
    """Düz zemin fotoğrafında kıyafet maskesi.

    Yalnız 'zeminden renk farkı' eşiği açık renkli kıyafette (krem zemin + krem/beyaz tişört) kıyafeti değil
    yalnız gölge çizgisini buluyordu → düzgün görseller 'yamuk' sayılıp eleniyordu. Şimdi: renk farkı ∪ kenar
    (Canny) çevresi → aday; kenar şeridi kesin zemin; GrabCut renk modelleriyle aday bölgeyi netleştirir."""
    h, w = image_bgr.shape[:2]
    s = min(1.0, FLATLAY_MASK_SIDE / max(h, w))
    small = cv2.resize(image_bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(3, int(0.02 * min(sh, sw)))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    dist = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    edges = cv2.morphologyEx(cv2.Canny(gray, 10, 30), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cand = _fill_holes(_largest((edges > 0) | (dist > thresh)))
    gc = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    gc[cand] = cv2.GC_PR_FGD
    gc[dist > thresh + 12] = cv2.GC_FGD
    gc[:b], gc[-b:], gc[:, :b], gc[:, -b:] = cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD
    if not np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).any():
        return np.zeros((h, w), bool)
    try:
        cv2.grabCut(small, gc, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
                    4, cv2.GC_INIT_WITH_MASK)
        m = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:   # tek renkli/boş görüntü: aday maskeye düş
        m = cand.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = _fill_holes(_largest(m)).astype(np.uint8)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0


FLAT_ROWS = (0.1, 0.3, 0.5, 0.7, 0.9)


def flatlay_shape(mask: np.ndarray) -> Dict[str, float]:
    """Düz zemin kıyafetin ÖLÇEKTEN BAĞIMSIZ biçimi: satır enlerinin boya oranı (yükseklik kesirlerinde) ve
    en geniş satır. Gerçek göğüs/boy, basen/boy oranıyla ilişkilidir (DeFacto: r≈0,3–0,55)."""
    m = mask.astype(bool)
    ys = np.flatnonzero(m.any(axis=1))
    if ys.size < 10:
        return {}
    H = float(ys[-1] - ys[0] + 1)
    rows = m[ys[0]: ys[-1] + 1]
    has = rows.any(axis=1)
    first = np.argmax(rows, axis=1)
    last = rows.shape[1] - 1 - np.argmax(rows[:, ::-1], axis=1)
    width = np.where(has, last - first + 1, 0).astype(np.float32)
    out = {f"fl_w{int(f * 100):02d}": round(float(width[min(int(f * H), len(width) - 1)]) / H, 4) for f in FLAT_ROWS}
    out["fl_wmax"] = round(float(width.max()) / H, 4)
    out["fl_aspect"] = round(float(np.ptp(np.flatnonzero(m.any(axis=0)))) / H, 4)
    return out


def flatlay_quality(mask: np.ndarray) -> Dict[str, float]:
    """Düz zemin (flat-lay) kıyafetin ölçüme uygunluğu (0–1): eğiklik, sol-sağ simetri, doluluk.
    Katlanmış / buruşuk / yamuk serilmiş kıyafet simetrisini ve doluluğunu kaybeder."""
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {"quality": 0.0, "tilt_deg": 90.0, "symmetry": 0.0, "solidity": 0.0}
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1.0)
    ys, xs = np.nonzero(m)
    cov = np.cov(np.stack([xs, ys]).astype(np.float64))
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, int(np.argmax(evals))]
    tilt = abs(np.degrees(np.arctan2(major[0], major[1])))            # dikeyden sapma
    tilt = min(tilt, 180 - tilt)
    x0, x1 = xs.min(), xs.max()
    cx = int(round(xs.mean()))
    crop = m[ys.min(): ys.max() + 1, max(0, 2 * cx - x1): min(m.shape[1], 2 * cx - x0) + 1] > 0
    sym = float((crop & crop[:, ::-1]).sum() / max((crop | crop[:, ::-1]).sum(), 1))
    tilt_s = float(np.clip(1 - (tilt - 3) / 12, 0, 1))
    sol_s = float(np.clip((solidity - 0.55) / 0.30, 0, 1))
    score = 0.45 * sym + 0.30 * tilt_s + 0.25 * sol_s
    return {"quality": round(score, 3), "tilt_deg": round(float(tilt), 2), "symmetry": round(sym, 3),
            "solidity": round(float(solidity), 3)}


def measure_garment_on_model(image_bgr: np.ndarray, model_height_cm: Optional[float], category: str,
                             models=None) -> Dict[str, object]:
    """Manken fotoğrafından kıyafetin görünür ölçüleri (cm). Manken boyu yoksa / tam boy değilse ölçek
    gövde oranından (omuz–kalça ≈ boyun %30,5'i) gelir ve `scale_source` bunu belirtir."""
    from .category_router import get_global_models
    from .nodes.segmentation import occlusion_fill_region

    models = models or get_global_models()
    h, w = image_bgr.shape[:2]
    pose = models.detect_pose(image_bgr, is_rgb=False)
    if getattr(pose, "pose_landmarks", None) is None:
        return {"ok": False, "reason": "iskelet yok"}
    lm = pose.pose_landmarks.landmark
    seg = models.get_semantic_map(image_bgr)
    person = _largest(~np.isin(seg, _PERSON_EXCLUDE))
    q = model_photo_quality(lm, w, h, person)
    out: Dict[str, object] = {"ok": True, **q}

    y = np.array([p.y for p in lm]) * h
    sh_y, hip_y = 0.5 * (y[11] + y[12]), 0.5 * (y[23] + y[24])
    T = max(hip_y - sh_y, 40.0)
    rows = np.flatnonzero(person.any(axis=1))
    if q["full_body"] and model_height_cm:
        cmpp = float(model_height_cm) / float(rows[-1] - rows[0] + 1)
        out["scale_source"] = "manken boyu"
    else:
        cmpp = float(model_height_cm or 170.0) * 0.305 / T
        out["scale_source"] = "gövde oranı"
    out["cm_per_px"] = round(cmpp, 5)

    labels = _GARMENT_LABELS.get(category, (4,))
    g = np.isin(seg, labels)
    # çanta / eşya kıyafetin önünde: kapanan oran kadar kalite düşer (gerçek kenar görünmez)
    bag = seg == 16
    if bag.any() and g.any():
        near = cv2.dilate(g.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        occl = float((bag & near).sum()) / float(g.sum() + 1)
        out["bag_occlusion"] = round(occl, 3)
        out["quality"] = round(float(out["quality"]) * float(np.clip(1 - 2.5 * occl, 0, 1)), 3)
    g |= occlusion_fill_region(seg, g.astype(np.uint8) * 255)
    g = _largest(g) if category != "lower_body" else (g & (cv2.dilate(_largest(g).astype(np.uint8),
                                                                       np.ones((25, 25), np.uint8)) > 0))
    gy = np.flatnonzero(g.any(axis=1))
    if gy.size < 10:
        return {**out, "ok": False, "reason": "kıyafet maskesi yok"}
    band = max(2, int(0.006 * h))
    top, bot = int(gy[0]), int(gy[-1])
    cm = lambda px: None if px is None else round(px * cmpp, 2)

    if category == "upper_body":
        for f in UPPER_ROWS:
            yy = int(sh_y + f * T)
            out[f"w_{int(f * 100):03d}"] = cm(_row_extent(g, yy, band)) if yy < bot else None
        out["hem_w"] = cm(_row_extent(g, int(bot - 0.06 * T), band))
        out["length"] = cm(bot - min(top, sh_y))
        out["below_hip"] = round((bot - hip_y) / T, 3)          # etek ucu kalçanın ne kadar altında (T birimi)
    elif category == "lower_body":
        out["waist_w"] = cm(_row_extent(g, top + 2 * band, band))
        out["hip_w"] = cm(_row_extent(g, int(hip_y + 0.08 * T), band))
        out["thigh_w"] = cm(_row_extent(g, int(hip_y + 0.35 * T), band))
        out["length"] = cm(bot - top)
        out["rise_above_hip"] = round((hip_y - top) / T, 3)      # bel yüksekliği (düşük bel → küçük)
    else:
        out["chest_w"] = cm(_row_extent(g, int(sh_y + 0.26 * T), band))
        out["waist_w"] = cm(_row_extent(g, int(sh_y + 0.62 * T), band))
        out["hip_w"] = cm(_row_extent(g, int(hip_y + 0.08 * T), band))
        out["length"] = cm(bot - min(top, sh_y))
    return out


def pick_best(candidates: Sequence[Dict[str, object]]) -> Optional[Dict[str, object]]:
    """Kalite eşiğini geçen en iyi ölçüm; hiçbiri geçmezse None (yamuk fotoğraftan ölçü alınmaz)."""
    ok = [c for c in candidates if c.get("ok") and c.get("quality", 0) >= MIN_QUALITY]
    return max(ok, key=lambda c: c["quality"]) if ok else None
