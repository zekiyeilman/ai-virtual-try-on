"""Görünüş analizi: SegFormer etiket haritası + MediaPipe iskelet noktaları.

Modeller her zaman projenin tekil kayıt defterinden gelir (`vton.category_router.get_global_models`, CLAUDE.md
kural 1). Bu modül yalnız alt süreçlerde (manken işi) içe aktarılır; sunucu süreci torch yüklemez.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ANALYSIS_MAX_H = 1400       # segmentasyon çözünürlüğü (boy ~0,12 cm/piksel; 0,5 cm vokselden çok daha ince)

# mattmdjaga/segformer_b2_clothes etiketleri
BACKGROUND = 0
HAIR = 2
UPPER = 4
SKIRT = 5
PANTS = 6
DRESS = 7
BELT = 8
SHOES = (9, 10)
FACE = 11
LEGS = (12, 13)
ARMS = (14, 15)
ARM_FIX_VERSION = 1
BAG = 16
GARMENT_LABELS = (UPPER, SKIRT, PANTS, DRESS, BELT, 17)


@dataclass
class ViewAnalysis:
    labels: np.ndarray                  # uint8 (H, W) analiz çözünürlüğünde
    landmarks: Optional[np.ndarray]     # (33, 4): x_px, y_px, z, görünürlük (analiz çözünürlüğünde)
    orig_shape: tuple                   # özgün fotoğraf (h, w)

    @property
    def shape(self):
        return self.labels.shape

    def save(self, path: Path) -> None:
        np.savez_compressed(path, labels=self.labels,
                            landmarks=self.landmarks if self.landmarks is not None else np.zeros((0, 4), np.float32),
                            orig_shape=np.array(self.orig_shape), arm_fix=np.array(ARM_FIX_VERSION))

    @classmethod
    def load(cls, path: Path) -> "ViewAnalysis":
        d = np.load(path)
        lm = d["landmarks"]
        return cls(d["labels"], lm if lm.size else None, tuple(int(v) for v in d["orig_shape"]))


def person_mask(labels: np.ndarray) -> np.ndarray:
    """Kişi = arka plan ve çanta dışı her etiket; en büyük bileşen + ona yakın parçalar (eller), küçük delikler dolu."""
    m = (labels != BACKGROUND) & (labels != BAG)
    return clean_mask(m)


def lower_arm_mask(labels: np.ndarray) -> np.ndarray:
    """Dirsek altı kol + el (kol etiketi satır aralığının alt yarısı), analiz çözünürlüğünde."""
    arm = np.isin(labels, ARMS)
    rows = np.flatnonzero(arm.any(axis=1))
    if rows.size <= 20:
        return np.zeros(labels.shape, bool)
    thr = rows.min() + 0.5 * (rows.max() - rows.min())
    return arm & (np.arange(arm.shape[0])[:, None] > thr)


def texture_mask(labels: np.ndarray, view: str) -> np.ndarray:
    """Dokulamada geçerli piksel maskesi. Yan görünüşte sarkan alt kol (dirsek altı) ve el bacağın önünde durur;
    bu pikseller yan dokudan çıkarılır, yoksa bacak/kalça yüzeyine el dokusu yansır (kol ön/arka dokudan boyanır)."""
    m = person_mask(labels)
    if view in ("yan", "arka"):
        arm = np.isin(labels, ARMS)
        rows = np.flatnonzero(arm.any(axis=1))
        if rows.size > 20:
            thr = rows.min() + 0.5 * (rows.max() - rows.min())
            lower = arm & (np.arange(arm.shape[0])[:, None] > thr)
            if view == "arka":
                # arkadan elin yeri ön fotoğraftakinden farklı: yalnız gövdeye/bacağa binen el pikselleri dokudan çıkar
                body = m & ~arm
                lower &= cv2.dilate(body.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
            lower = cv2.dilate(lower.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            m = m & ~lower
    return m


def clean_mask(m: np.ndarray, keep_frac: float = 0.02) -> np.ndarray:
    m8 = m.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    if n <= 1:
        return m.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = areas >= keep_frac * areas.max()
    out = keep[lab]
    # küçük delikleri doldur (gürültü); kol–gövde arası gibi büyük boşluklar arka plandır, kalır
    holes = (~out).astype(np.uint8)
    hn, hlab, hstats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    if hn > 1:
        small = np.zeros(hn, bool)
        small[1:] = hstats[1:, cv2.CC_STAT_AREA] < 0.0005 * out.size
        # görüntü kenarına değen delik arka plandır
        border = np.unique(np.concatenate([hlab[0], hlab[-1], hlab[:, 0], hlab[:, -1]]))
        small[border] = False
        out = out | small[hlab]
    return out


def repair_arms(small_bgr: np.ndarray, labels: np.ndarray, lm: Optional[np.ndarray]) -> np.ndarray:
    """SegFormer, kalçaya dayanan ön kol ve eli çoğu zaman arka plan sayar (üst kol ile ön kol kopuk görünür).
    İskelet (omuz–dirsek–bilek) boyunca bir kapsül çizilir; kapsül içinde duvar renginden belirgin farklı
    arka plan pikselleri kol etiketine çevrilir. Piksel döngüsü yok (cv2 + numpy)."""
    if lm is None or len(lm) < 17:
        return labels
    out = labels.copy()
    h, w = out.shape
    arm = np.isin(out, ARMS).astype(np.uint8)
    edt = cv2.distanceTransform(arm, cv2.DIST_L2, 3) if arm.any() else np.zeros_like(arm, np.float32)
    lab_img = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    for tag, (si, ei, wi) in ((15, (11, 13, 15)), (14, (12, 14, 16))):
        pts = lm[[si, ei, wi], :2]
        if (lm[[ei, wi], 3] < 0.2).any() or not np.isfinite(pts).all():
            continue
        s_, e_, w_ = pts
        ts = np.linspace(0.25, 0.75, 8)
        samp = [(s_ + t * (e_ - s_)) for t in ts]
        vals = [edt[int(np.clip(p[1], 0, h - 1)), int(np.clip(p[0], 0, w - 1))] for p in samp]
        width = float(np.clip(2.0 * np.median(vals), 0, 140))
        if width < 10:
            width = 0.045 * h * 0.9          # kol etiketi hiç yoksa: boyun yaklaşık %4 boy
        tip = w_ + (w_ - e_) * 0.40   # parmak uçları
        cap = np.zeros((h, w), np.uint8)
        thick = int(round(width * 0.95))
        for a, b in ((s_, e_), (e_, w_), (w_, tip)):
            cv2.line(cap, tuple(int(v) for v in a), tuple(int(v) for v in b), 255, thick, cv2.LINE_AA)
        cap = cap > 127
        ring = cv2.dilate(cap.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(width * 0.6)) > 0
        ring &= ~(cv2.dilate(cap.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0)
        bgm = ring & (out == BACKGROUND)
        if bgm.sum() < 200:
            continue
        bg = np.median(lab_img[bgm], axis=0)
        dist = np.linalg.norm(lab_img - bg, axis=2)
        cand = cap & (out == BACKGROUND) & (dist > 16.0)
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
        out[cand] = tag
    return out


def analyze_image(bgr: np.ndarray) -> ViewAnalysis:
    """Fotoğrafı ~1400 px boya indirip etiket haritası ve iskelet noktalarını çıkarır."""
    from vton.category_router import get_global_models

    h, w = bgr.shape[:2]
    s = min(1.0, ANALYSIS_MAX_H / float(h))
    small = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else bgr
    gm = get_global_models()
    labels = gm.get_semantic_map(small)
    lm = None
    try:
        res = gm.detect_pose(small, is_rgb=False)
        if res is not None and res.pose_landmarks:
            sh, sw = small.shape[:2]
            lm = np.array([[p.x * sw, p.y * sh, p.z, p.visibility] for p in res.pose_landmarks.landmark], np.float32)
    except Exception as e:  # iskelet yoksa silüet yedekleri kullanılır
        print(f"[manken] iskelet bulunamadı: {e}")
    labels = repair_arms(small, labels.astype(np.uint8), lm)
    return ViewAnalysis(labels, lm, (h, w))


def analyze_file(path: Path, cache: Optional[Path] = None) -> ViewAnalysis:
    """Önbellekli analiz: aynı fotoğraf (boyut + değişiklik zamanı) tekrar segmentlenmez."""
    if cache is not None and cache.exists() and cache.stat().st_mtime >= Path(path).stat().st_mtime:
        try:
            va = ViewAnalysis.load(cache)
            if "arm_fix" in np.load(cache).files:
                return va
            # eski önbellek: kol onarımını yeniden segmentlemeden uygula
            bgr0 = cv2.imread(str(path))
            lh, lw = va.labels.shape
            small0 = cv2.resize(bgr0, (lw, lh), interpolation=cv2.INTER_AREA)
            va = ViewAnalysis(repair_arms(small0, va.labels, va.landmarks), va.landmarks, va.orig_shape)
            va.save(cache)
            return va
        except Exception:
            pass
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Fotoğraf okunamadı: {path}")
    va = analyze_image(bgr)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        va.save(cache)
    return va
