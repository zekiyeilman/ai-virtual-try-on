"""Görünüş kaydı (registration): her fotoğrafı ortak metrik çerçeveye taşır.

Ortak çerçeve (santimetre, sağ el kuralı, Y yukarı):
  y = 0 taban (ayakkabı altı), y = H baş üstü (kullanıcı boyu)
  x = ön fotoğrafta görüntünün sağı (+x); 0 = kalça eklemleri ortası
  z = yüzün baktığı yön (+z, ön kamera tarafı); 0 = yan fotoğrafta kalça eklemi

Dikey eşleme parçalı doğrusaldır: baş üstü ve taban boya, omuz/kalça/diz/ayak bileği iskelet noktaları ön
görünüşteki yüksekliklerine oturtulur. Böylece arka ve yan fotoğraflardaki bel/diz satırları önle aynı y'ye düşer.
Arka fotoğraf aynalanır (görüntünün sağı = -x). Yan fotoğrafta yüz sağa bakıyorsa görüntünün sağı = +z.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

KEY_LANDMARKS = {"shoulder": (11, 12), "hip": (23, 24), "knee": (25, 26), "ankle": (27, 28)}
MIN_VIS = 0.3


@dataclass
class ViewReg:
    view: str                     # 'on' | 'arka' | 'yan'
    width: int                    # analiz görüntüsü boyutu (piksel)
    height: int
    px_per_cm: float              # yatay ölçek (dikey ortalama ölçekle aynı)
    x0: float                     # yatay köken sütunu (analiz pikseli)
    flip: bool                    # görüntünün sağı ortak eksenin negatif yönü mü
    knots_row: List[float] = field(default_factory=list)   # artan satırlar
    knots_cm: List[float] = field(default_factory=list)    # karşılık gelen y (azalan)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ViewReg":
        return cls(**d)

    # --- dikey ---
    def row_to_cm(self, rows) -> np.ndarray:
        return _interp_extrap(np.asarray(rows, np.float64), np.asarray(self.knots_row), np.asarray(self.knots_cm))

    def cm_to_row(self, ys) -> np.ndarray:
        kr, kc = np.asarray(self.knots_row)[::-1], np.asarray(self.knots_cm)[::-1]   # kc artan olsun
        return _interp_extrap(np.asarray(ys, np.float64), kc, kr)

    # --- yatay ---
    def col_to_cm(self, cols) -> np.ndarray:
        s = -1.0 if self.flip else 1.0
        return s * (np.asarray(cols, np.float64) - self.x0) / self.px_per_cm

    def cm_to_col(self, xs) -> np.ndarray:
        s = -1.0 if self.flip else 1.0
        return self.x0 + s * np.asarray(xs, np.float64) * self.px_per_cm


def _interp_extrap(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """np.interp + uçlarda doğrusal uzatma (xp artan)."""
    y = np.interp(x, xp, fp)
    if len(xp) >= 2:
        lo, hi = x < xp[0], x > xp[-1]
        if lo.any():
            k = (fp[1] - fp[0]) / max(xp[1] - xp[0], 1e-9)
            y[lo] = fp[0] + (x[lo] - xp[0]) * k
        if hi.any():
            k = (fp[-1] - fp[-2]) / max(xp[-1] - xp[-2], 1e-9)
            y[hi] = fp[-1] + (x[hi] - xp[-1]) * k
    return y


def vertical_extent(mask: np.ndarray):
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        raise ValueError("Fotoğrafta kişi bulunamadı (maske boş).")
    return float(rows[0]), float(rows[-1] + 1)


def landmark_rows(lm: Optional[np.ndarray]) -> Dict[str, float]:
    """İskelet noktalarından anahtar satırlar (sol/sağ ortalaması, görünürlükle ağırlıklı)."""
    out: Dict[str, float] = {}
    if lm is None:
        return out
    for name, idx in KEY_LANDMARKS.items():
        pts = lm[list(idx)]
        w = np.clip(pts[:, 3], 0.0, 1.0)
        if w.max() < MIN_VIS:
            continue
        out[name] = float((pts[:, 1] * (w + 1e-3)).sum() / (w + 1e-3).sum())
    return out


def hip_mid_col(lm: Optional[np.ndarray], mask: np.ndarray, hip_row: Optional[float]) -> float:
    if lm is not None and min(lm[23, 3], lm[24, 3]) > 0.1:
        return float(0.5 * (lm[23, 0] + lm[24, 0]))
    r = int(hip_row) if hip_row is not None else int(0.52 * mask.shape[0])
    band = mask[max(0, r - 5): r + 5]
    cols = np.flatnonzero(band.any(axis=0))
    return float(cols.mean()) if cols.size else mask.shape[1] / 2.0


def side_faces_right(lm: Optional[np.ndarray], mask: np.ndarray) -> bool:
    """Yan fotoğrafta yüz görüntünün sağına mı bakıyor: burun, kulakların önünde mi. Yedek: ayak ucu yönü."""
    if lm is not None:
        nose_x = lm[0, 0]
        ears = lm[[7, 8]]
        ex = float((ears[:, 0] * (ears[:, 3] + 1e-3)).sum() / (ears[:, 3] + 1e-3).sum())
        if abs(nose_x - ex) > 2.0:
            return bool(nose_x > ex)
    # yedek: alt %4'teki (ayakkabı) kütle kalça sütununa göre hangi tarafta
    rows = np.flatnonzero(mask.any(axis=1))
    h0 = rows[-1] - max(3, int(0.04 * (rows[-1] - rows[0])))
    foot = mask[h0: rows[-1] + 1]
    cols = np.flatnonzero(foot.any(axis=0))
    body_cols = np.flatnonzero(mask[int(rows[0] + 0.5 * (rows[-1] - rows[0]))])
    if cols.size == 0 or body_cols.size == 0:
        return True
    return bool(cols.mean() >= body_cols.mean())


def register_views(height_cm: float, masks: Dict[str, np.ndarray],
                   landmarks: Dict[str, Optional[np.ndarray]]) -> Dict[str, ViewReg]:
    """Üç görünüşün kaydı. 'on' ana görünüştür (doğrusal); diğerleri onun anahtar yüksekliklerine oturtulur."""
    H = float(height_cm)
    regs: Dict[str, ViewReg] = {}
    m = masks["on"]
    top, sole = vertical_extent(m)
    ppc = (sole - top) / H
    lr_front = landmark_rows(landmarks.get("on"))
    key_cm = {k: (sole - r) / ppc for k, r in lr_front.items() if top < r < sole}
    regs["on"] = ViewReg("on", m.shape[1], m.shape[0], ppc,
                         hip_mid_col(landmarks.get("on"), m, lr_front.get("hip")), False,
                         [top, sole], [H, 0.0])
    for view in ("arka", "yan"):
        mv = masks.get(view)
        if mv is None:
            continue
        t, s = vertical_extent(mv)
        p = (s - t) / H
        lr = landmark_rows(landmarks.get(view))
        rows, cms = [t], [H]
        for k in ("shoulder", "hip", "knee", "ankle"):
            if k in lr and k in key_cm and t < lr[k] < s:
                rows.append(lr[k])
                cms.append(key_cm[k])
        rows.append(s)
        cms.append(0.0)
        rows, cms = _monotone(rows, cms)
        if view == "arka":
            x0 = hip_mid_col(landmarks.get(view), mv, lr.get("hip"))
            flip = True
        else:
            x0 = hip_mid_col(landmarks.get(view), mv, lr.get("hip"))
            flip = not side_faces_right(landmarks.get(view), mv)
        regs[view] = ViewReg(view, mv.shape[1], mv.shape[0], p, x0, flip, rows, cms)
    return regs


def _monotone(rows: List[float], cms: List[float]):
    """Satırlar artan, y azalan olacak şekilde tutarsız ara noktaları atar (uçlar korunur)."""
    keep_r, keep_c = [rows[0]], [cms[0]]
    for r, c in zip(rows[1:-1], cms[1:-1]):
        if r > keep_r[-1] + 2 and c < keep_c[-1] - 1 and r < rows[-1] - 2 and c > cms[-1] + 1:
            keep_r.append(r)
            keep_c.append(c)
    keep_r.append(rows[-1])
    keep_c.append(cms[-1])
    return keep_r, keep_c


def key_heights(reg: ViewReg, lm: Optional[np.ndarray]) -> Dict[str, float]:
    """Ana görünüşün iskelet yükseklikleri (cm)."""
    return {k: float(reg.row_to_cm([r])[0]) for k, r in landmark_rows(lm).items()}
