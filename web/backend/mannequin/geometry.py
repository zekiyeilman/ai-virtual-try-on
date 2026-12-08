"""Silüetlerden ölçüye oturan gövde geometrisi (saf numpy / scipy / skimage / trimesh).

Yöntem (satır başına kesit):
  1. Ön silüetin her y satırındaki koşuları (run) gövde / bacak / kol olarak ayrılır (SegFormer kol etiketleri
     + konum). Yan silüet aynı satırda gövdenin derinlik aralığını verir (kol pikselleri hariç; at kuyruğu
     gibi kopuk parçalar izleme ile dışarıda kalır).
  2. Her koşu bir süper-elips kesittir: genişlik önden, derinlik yandan; kollar ve bacaklar yaklaşık daireseldir.
  3. Gövde kesitinin üssü (n) ve derinlik çarpanı göğüs / bel / basen satırlarında kullanıcının mezura
     ölçüsüne (çevre) eşitlenir; aradaki satırlara doğrusal yayılır. Böylece manken fotoğraf silüetine VE
     ölçülere birlikte oturur.
  4. Kesitler yaklaşık işaretli uzaklık alanına (cm) çizilir, Gauss ile yumuşatılır, marching cubes ile
     yüzey çıkarılır, Taubin ile düzgünleştirilir.
Python döngüleri yalnız satır/koşu düzeyindedir; piksel ve voksel işlemleri vektöreldir (CLAUDE.md kural 2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .registration import ViewReg

VOXEL_CM = 0.6
MIN_RUN_CM = 0.8
DEFAULT_TORSO_N = 2.35
LEG_N = 2.1
ARM_N = 2.0
HEAD_DEPTH_RATIO = 1.3          # baş derinliği ≤ 1,3 × baş genişliği (saç/at kuyruğu arkadan kırpılır)

_T = np.linspace(0.0, 2.0 * np.pi, 721)


# ---------------------------------------------------------------------------
# Temel yardımcılar
# ---------------------------------------------------------------------------
def row_runs(rows_mask: np.ndarray) -> List[np.ndarray]:
    """(R, W) bool → her satır için [başlangıç, bitiş) sütun çiftleri (k, 2). Vektörel kenar bulma."""
    R, W = rows_mask.shape
    pad = np.zeros((R, W + 2), np.int8)
    pad[:, 1:-1] = rows_mask
    d = np.diff(pad, axis=1)
    rs, cs = np.nonzero(d == 1)
    _, ce = np.nonzero(d == -1)
    out: List[np.ndarray] = [np.zeros((0, 2), np.int64) for _ in range(R)]
    if rs.size == 0:
        return out
    pairs = np.stack([cs, ce], axis=1)
    bounds = np.searchsorted(rs, np.arange(R + 1))
    for r in np.unique(rs):
        out[r] = pairs[bounds[r]:bounds[r + 1]]
    return out


def sample_rows(mask: np.ndarray, reg: ViewReg, ys: np.ndarray) -> np.ndarray:
    """Ortak çerçevedeki y değerlerine düşen görüntü satırları (en yakın komşu). Görüntü dışı → boş."""
    h = mask.shape[0]
    rows = np.round(reg.cm_to_row(ys) - 0.5).astype(np.int64)
    out = np.zeros((len(ys), mask.shape[1]), bool)
    ok = (rows >= 0) & (rows < h)
    out[ok] = mask[rows[ok]]
    return out


def runs_to_cm(runs_px: List[np.ndarray], reg: ViewReg, min_cm: float = MIN_RUN_CM) -> List[np.ndarray]:
    out = []
    for r in runs_px:
        if r.size == 0:
            out.append(np.zeros((0, 2)))
            continue
        a = reg.col_to_cm(r[:, 0])
        b = reg.col_to_cm(r[:, 1])
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        keep = (hi - lo) >= min_cm
        cm = np.stack([lo[keep], hi[keep]], axis=1)
        out.append(cm[np.argsort(cm[:, 0])] if len(cm) else cm)
    return out


def merge_runs(runs: np.ndarray, gap: float) -> np.ndarray:
    if len(runs) <= 1:
        return runs
    merged = [list(runs[0])]
    for a, b in runs[1:]:
        if a - merged[-1][1] <= gap:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return np.array(merged)


def se_perimeter(a, b, n) -> np.ndarray:
    """Süper-elips |x/a|^n + |z/b|^n = 1 çevresi (sayısal). a, b, n yayınlanabilir."""
    a = np.asarray(a, np.float64)[..., None]
    b = np.asarray(b, np.float64)[..., None]
    n = np.asarray(n, np.float64)[..., None]
    c, s = np.cos(_T), np.sin(_T)
    x = a * np.sign(c) * np.abs(c) ** (2.0 / n)
    z = b * np.sign(s) * np.abs(s) ** (2.0 / n)
    return np.hypot(np.diff(x, axis=-1), np.diff(z, axis=-1)).sum(axis=-1)


def solve_shape(a: float, b: float, target: float, n_lo: float = 2.0, n_hi: float = 2.8,
                k_lo: float = 0.55, k_hi: float = 1.7) -> Tuple[float, float]:
    """Çevre = target olacak (n, derinlik çarpanı k). Önce n (kesit köşeliliği) ayarlanır; yetmezse derinlik.
    Genişlik (a) fotoğraftan geldiği için korunur."""
    p_lo, p_hi = float(se_perimeter(a, b, n_lo)), float(se_perimeter(a, b, n_hi))
    if p_lo <= target <= p_hi:
        lo, hi = n_lo, n_hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if se_perimeter(a, b, mid) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi), 1.0
    n = n_lo if target < p_lo else n_hi
    lo, hi = (k_lo, 1.0) if target < p_lo else (1.0, k_hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if se_perimeter(a, b * mid, n) < target:
            lo = mid
        else:
            hi = mid
    return n, 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Kesitler
# ---------------------------------------------------------------------------
@dataclass
class Sections:
    ys: np.ndarray                                  # (Ny,) cm
    prims: List[List[Tuple[float, float, float, float, float, str]]]   # satır başına (cx, cz, a, b, n, tür)
    keys: Dict[str, float] = field(default_factory=dict)               # anahtar yükseklikler (cm)
    calib: Dict[str, dict] = field(default_factory=dict)               # ölçü eşleme raporu
    side_ext: Optional[np.ndarray] = None           # (Ny, 2) gövde derinlik aralığı


def _side_extents(side_runs: List[np.ndarray], ys: np.ndarray, start_y: float) -> np.ndarray:
    """Yan görünüşte gövdenin derinlik aralığı: kalçadan yukarı/aşağı izlenen ana koşu (yakın koşular birleşir)."""
    Ny = len(ys)
    ext = np.full((Ny, 2), np.nan)
    j0 = int(np.clip(np.searchsorted(ys, start_y), 0, Ny - 1))

    def walk(order):
        center = None
        for j in order:
            runs = merge_runs(side_runs[j], gap=2.0)
            if len(runs) == 0:
                continue
            if center is None:
                k = int(np.argmin(np.abs(runs.mean(axis=1))))
            else:
                inside = (runs[:, 0] <= center) & (runs[:, 1] >= center)
                k = int(np.flatnonzero(inside)[0]) if inside.any() else int(
                    np.argmin(np.minimum(np.abs(runs[:, 0] - center), np.abs(runs[:, 1] - center))))
            z0, z1 = runs[k]
            ext[j] = (z0, z1)
            c = 0.5 * (z0 + z1)
            center = c if center is None else 0.6 * c + 0.4 * center

    walk(range(j0, Ny))
    walk(range(j0 - 1, -1, -1))
    return ext


def _fill_nan_rows(ext: np.ndarray, valid_rows: np.ndarray) -> np.ndarray:
    """Önde gövde olup yanda derinliği bulunamayan satırları komşulardan doğrusal doldurur."""
    out = ext.copy()
    good = ~np.isnan(out[:, 0])
    if good.sum() >= 2:
        idx = np.arange(len(out))
        for c in range(2):
            out[~good, c] = np.interp(idx[~good], idx[good], out[good, c])
    out[~valid_rows] = np.nan
    return out


def _leg_x(legs: Optional[Dict[str, list]], y: float) -> Optional[Tuple[float, float]]:
    """İki bacağın (kalça→diz→bilek iskelet zinciri) y satırındaki x konumları."""
    if not legs:
        return None
    out = []
    for side in ("left", "right"):
        chain = legs.get(side)
        if not chain or len(chain) < 2:
            return None
        cy = np.array([p[1] for p in chain])[::-1]       # artan y
        cx = np.array([p[0] for p in chain])[::-1]
        out.append(float(np.interp(y, cy, cx)))
    return out[0], out[1]


def _split_leg_runs(runs: np.ndarray, y: float, legs: Optional[Dict[str, list]]) -> np.ndarray:
    """Önde bacaklar üst üste binip tek koşu olmuşsa iki bacağa böler (iskelet x'lerinin ortasından)."""
    if len(runs) != 1:
        return runs
    x0, x1 = runs[0]
    lx = _leg_x(legs, y)
    if lx is not None:
        lo, hi = min(lx), max(lx)
        if x0 < lo < hi < x1 and hi - lo > 2.0:
            m = 0.5 * (lo + hi)
            return np.array([[x0, m], [m, x1]])
    if x1 - x0 > 18.0:
        m = 0.5 * (x0 + x1)
        return np.array([[x0, m], [m, x1]])
    return runs


def _track_arm_depth(sa: list, n: int) -> np.ndarray:
    """Yan fotoğraftaki kol derinliği (z0, z1) satır başına. Kol sarkarken dirsekten sonra öne gelir ve yan
    fotoğrafta ayrı koşular (sırtta üst kol, önde el) oluşur; hepsinin birleşimini almak merkezi gövdenin
    ortasına atar ve kolu koparır. Bu yüzden koşular omuzdan aşağıya doğru ardışık izlenir (bir önceki
    satırın merkezine en yakın koşu), boş satırlar enterpole edilir ve dikeyde yumuşatılır."""
    out = np.full((n, 2), np.nan)
    prev = None
    for j in range(n - 1, -1, -1):
        r = sa[j]
        if not len(r):
            continue
        if prev is None:
            k = int(np.argmax(r[:, 1] - r[:, 0]))
        else:
            k = int(np.argmin(np.abs(r.mean(axis=1) - prev)))
        out[j] = r[k]
        prev = 0.5 * (r[k, 0] + r[k, 1])
    ok = ~np.isnan(out[:, 0])
    if ok.sum() < 2:
        return out
    idx = np.arange(n)
    lo, hi = idx[ok].min(), idx[ok].max()
    for c in (0, 1):
        out[lo:hi + 1, c] = np.interp(idx[lo:hi + 1], idx[ok], out[ok, c])
        seg = out[lo:hi + 1, c]
        k = 9
        pad = np.pad(seg, k // 2, mode="edge")
        out[lo:hi + 1, c] = np.convolve(pad, np.ones(k) / k, mode="valid")
    return out


def build_sections(height_cm: float, front_body: np.ndarray, front_arm: np.ndarray, side_body: np.ndarray,
                   side_arm: np.ndarray, regs: Dict[str, ViewReg], key_cm: Dict[str, float],
                   measurements: Optional[Dict[str, float]] = None, step: float = VOXEL_CM,
                   shape_override: Optional[Dict[str, list]] = None,
                   legs: Optional[Dict[str, list]] = None) -> Sections:
    """Satır başına kesit ilkelleri. key_cm: ön görünüş iskelet yükseklikleri (shoulder/hip/knee/ankle).
    shape_override: giydirilmiş gövde için gövdenin (n, k) profili aynen kullanılır (ölçü eşlemesi tekrarlanmaz).
    legs: ön görünüşte bacak iskelet zincirleri {'left': [(x,y),...], 'right': [...]} (cm)."""
    H = float(height_cm)
    ys = np.arange(0.0, H + step * 0.5, step)
    rf, rs = regs["on"], regs["yan"]
    fb = runs_to_cm(row_runs(sample_rows(front_body, rf, ys)), rf)
    fa = runs_to_cm(row_runs(sample_rows(front_arm, rf, ys)), rf)
    sb = runs_to_cm(row_runs(sample_rows(side_body, rs, ys)), rs)
    sa = runs_to_cm(row_runs(sample_rows(side_arm, rs, ys)), rs)
    s_all = runs_to_cm(row_runs(sample_rows(side_body | side_arm, rs, ys)), rs)

    y_sh = key_cm.get("shoulder", 0.82 * H)
    y_hj = key_cm.get("hip", 0.52 * H)
    y_ank = key_cm.get("ankle", 0.05 * H)
    D = max(8.0, y_sh - y_hj)

    has_body = np.array([len(r) > 0 for r in fb])
    ext = _fill_nan_rows(_side_extents(sb, ys, y_hj), has_body)
    # Yan fotoğrafta sarkan kol gövdenin bir kenarını (çoğunlukla sırtı) örtebilir: kolla birleşik koşu gövde
    # koşusundan taşıyorsa o kenar görünmüyordur → gerçek kenar iki değerin ortası sayılır. Görünen kenar
    # (göğüs/karın önü) aynen korunur; derinlik ölçüye eşlenirken de ön kenar sabit kalır.
    ext_all = _fill_nan_rows(_side_extents(s_all, ys, y_hj), has_body)
    torso_rows = (ys > y_hj - 0.35 * D) & (ys <= y_sh) & ~np.isnan(ext_all[:, 0]) & ~np.isnan(ext[:, 0])
    back_occ = torso_rows & (ext_all[:, 0] < ext[:, 0] - 0.5)
    front_occ = torso_rows & (ext_all[:, 1] > ext[:, 1] + 0.5)
    ext[back_occ, 0] = 0.5 * (ext[back_occ, 0] + ext_all[back_occ, 0])
    ext[front_occ, 1] = 0.5 * (ext[front_occ, 1] + ext_all[front_occ, 1])

    # baş/boyun: derinlik ≤ oran × genişlik; fazlası arkadan (-z) kırpılır (saç, at kuyruğu)
    for j in np.flatnonzero((ys > y_sh + 2.0) & has_body):
        width = float(fb[j][:, 1].max() - fb[j][:, 0].min())
        z0, z1 = ext[j]
        if not np.isnan(z0) and z1 - z0 > HEAD_DEPTH_RATIO * width:
            ext[j, 0] = z1 - HEAD_DEPTH_RATIO * width

    # ağ (crotch): kalçanın altında gövdenin x≈0 çevresinde ikiye ayrıldığı ilk satır
    crotch = 0.38 * H
    for j in range(int(np.searchsorted(ys, y_hj)), -1, -1):
        runs = fb[j]
        if len(runs) >= 2:
            gaps = np.stack([runs[:-1, 1], runs[1:, 0]], axis=1)
            mid = gaps.mean(axis=1)
            if (np.abs(mid) < 10.0).any():
                crotch = float(ys[j])
                break

    arm_z = _track_arm_depth(sa, len(ys))

    prims: List[List[tuple]] = []
    torso_ab = np.full((len(ys), 4), np.nan)     # (cx, a, cz, b) gövde kesiti — ölçü eşlemesi için
    for j, y in enumerate(ys):
        row: List[tuple] = []
        body = fb[j]
        z0, z1 = ext[j]
        has_side = not np.isnan(z0)
        cz = 0.5 * (z0 + z1) if has_side else 0.0
        hb = 0.5 * (z1 - z0) if has_side else None
        if len(body):
            if y > crotch:
                # x=0'ı içeren (ya da en yakın) koşu gövde; diğerleri (kollar, giysili kol) dairesel
                centers = body.mean(axis=1)
                inside = (body[:, 0] <= 0) & (body[:, 1] >= 0)
                k = int(np.flatnonzero(inside)[0]) if inside.any() else int(np.argmin(np.abs(centers)))
                for i, (x0, x1) in enumerate(body):
                    a = 0.5 * (x1 - x0)
                    if i == k:
                        b = hb if hb is not None else a
                        kind = "head" if y > y_sh + 2.0 else "torso"
                        row.append((0.5 * (x0 + x1), cz, a, b, DEFAULT_TORSO_N if kind == "torso" else 2.0, kind))
                        if kind == "torso":
                            torso_ab[j] = (0.5 * (x0 + x1), a, cz, b)
                    else:
                        row.append((0.5 * (x0 + x1), cz, a, a, ARM_N, "arm"))
            else:
                feet = y < y_ank
                runs = body if feet else _split_leg_runs(body, y, legs)
                for x0, x1 in runs:
                    a = 0.5 * (x1 - x0)
                    if hb is None:
                        b = a
                    elif feet:            # ayak: önden dar, yandan ayakkabı boyu
                        b = hb
                    else:                 # bacak kesiti yaklaşık dairesel (yan aralık iki bacağın birleşimi)
                        b = min(hb, 1.12 * a)
                    row.append((0.5 * (x0 + x1), cz, a, b, LEG_N, "leg"))
        if len(fa[j]):
            for x0, x1 in fa[j]:
                a = 0.5 * (x1 - x0)
                if not np.isnan(arm_z[j, 0]):
                    za0, za1 = arm_z[j]
                    acz, ab = 0.5 * (za0 + za1), float(np.clip(0.5 * (za1 - za0), 0.75 * a, 1.35 * a))
                else:
                    acz, ab = cz, a
                if has_side:
                    # omuzda kol gövdeyle z'de en az 2 cm örtüşsün (yan fotoğrafta kol sırtın gerisinde kalabilir ve
                    # ağ ayrı bir parça olup havada asılı görünür); örtüşme omuzdan aşağı yumuşakça söner
                    w = float(np.clip((y - (y_sh - 14.0)) / 10.0, 0.0, 1.0))
                    gap_back = (z0 + 2.0) - (acz + ab)
                    gap_front = (acz - ab) - (z1 - 2.0)
                    shift = max(gap_back, 0.0) - max(gap_front, 0.0)
                    acz += w * shift
                row.append((0.5 * (x0 + x1), acz, a, ab, ARM_N, "arm"))
        # omuz köprüsü: kol ile gövde arasında boşluk kalırsa ağ ayrı parçalara bölünür (kol havada asılı kalır)
        if y_sh - 7.0 <= y <= y_sh + 1.0:
            torso = [p for p in row if p[5] == "torso"]
            if torso:
                tcx, tcz, ta, tb = torso[0][0], torso[0][1], torso[0][2], torso[0][3]
                for (acx, acz_, aa, ab_, _n, kind) in [p for p in row if p[5] == "arm"]:
                    sgn = 1.0 if acx > tcx else -1.0
                    edge = tcx + sgn * ta
                    cxb = 0.5 * (acx + edge)
                    hw = 0.5 * abs(acx - edge) + 2.5
                    czb = 0.5 * (tcz + acz_)
                    hd = max(ab_, 0.5 * tb) + 0.5 * abs(tcz - acz_) + 0.5
                    row.append((cxb, czb, hw, hd, ARM_N, "arm"))
        prims.append(row)

    secs = Sections(ys=ys, prims=prims, side_ext=ext,
                    keys={"shoulder": y_sh, "hip_joint": y_hj, "crotch": crotch, "ankle": y_ank, "height": H})
    _locate_measure_rows(secs, torso_ab, D)
    if shape_override:
        _apply_shape_profile(secs, shape_override)
    else:
        _calibrate(secs, torso_ab, measurements or {})
    blend_crotch(secs)
    return secs


def _locate_measure_rows(secs: Sections, torso_ab: np.ndarray, D: float) -> None:
    ys = secs.ys
    y_sh, y_hj, crotch = secs.keys["shoulder"], secs.keys["hip_joint"], secs.keys["crotch"]
    ok = ~np.isnan(torso_ab[:, 1])

    def pick(lo, hi, score, fallback):
        sel = ok & (ys >= lo) & (ys <= hi)
        if not sel.any():
            return fallback
        idx = np.flatnonzero(sel)
        return float(ys[idx[int(np.argmax(score[idx]))]])

    depth = np.nan_to_num(torso_ab[:, 3])
    width = np.nan_to_num(torso_ab[:, 1])
    secs.keys["chest"] = pick(y_sh - 0.5 * D, y_sh - 0.15 * D, depth, y_sh - 0.36 * D)
    secs.keys["waist"] = pick(y_hj + 0.25 * D, y_sh - 0.42 * D, -np.where(ok, width, 1e9), y_hj + 0.36 * D)
    # basen: önden en geniş satır (yan derinlik kol/el örtmesine açık, genişlik değil)
    secs.keys["hips"] = pick(max(crotch + 1.0, y_hj - 0.3 * D), y_hj + 0.15 * D, width, y_hj - 0.04 * D)


def _calibrate(secs: Sections, torso_ab: np.ndarray, meas: Dict[str, float]) -> None:
    """Göğüs/bel/basen satırlarında kesit çevresini mezura ölçüsüne eşitler; profil satırlara yayılır."""
    pts = []
    for key in ("hips", "waist", "chest"):
        target = meas.get(key)
        y = secs.keys.get(key)
        if not target or y is None:
            continue
        j = int(np.argmin(np.abs(secs.ys - y)))
        cx, a, cz, b = torso_ab[j]
        if np.isnan(a):
            continue
        before = float(se_perimeter(a, b, DEFAULT_TORSO_N))
        n, k = solve_shape(float(a), float(b), float(target))
        pts.append((float(secs.ys[j]), n, k))
        secs.calib[key] = {"y_cm": round(float(secs.ys[j]), 1), "target_cm": float(target),
                           "photo_only_cm": round(before, 1), "n": round(n, 3), "depth_scale": round(k, 3),
                           "width_cm": round(2 * float(a), 1), "depth_cm": round(2 * float(b), 1)}
    profile = {"y": [p[0] for p in sorted(pts)], "n": [p[1] for p in sorted(pts)], "k": [p[2] for p in sorted(pts)]}
    secs.calib["_profile"] = profile
    _apply_shape_profile(secs, profile)


def _apply_shape_profile(secs: Sections, profile: Dict[str, list]) -> None:
    ys_k, ns, ks = profile.get("y") or [], profile.get("n") or [], profile.get("k") or []
    if not ys_k:
        return
    ys_k, ns, ks = np.asarray(ys_k), np.asarray(ns), np.asarray(ks)
    fade = 8.0      # uçlardan sonra derinlik çarpanı 1'e döner (omuz, ağ)
    crotch = secs.keys.get("crotch", 0.0)
    for j, y in enumerate(secs.ys):
        n_y = float(np.interp(y, ys_k, ns))
        k_y = float(np.interp(y, ys_k, ks))
        if y > ys_k[-1]:
            k_y = 1.0 + (ks[-1] - 1.0) * max(0.0, 1.0 - (y - ys_k[-1]) / fade)
        elif y < ys_k[0]:
            k_y = 1.0 + (ks[0] - 1.0) * max(0.0, 1.0 - (ys_k[0] - y) / (fade + max(0.0, ys_k[0] - crotch)))
        new = []
        for (cx, cz, a, b, n, kind) in secs.prims[j]:
            # derinlik ön kenar (cz + b) sabit tutularak ölçeklenir: fotoğrafta görünen göğüs/karın profili korunur
            if kind == "torso":
                b2 = b * k_y
                new.append((cx, cz + b - b2, a, b2, n_y, kind))
            else:
                new.append((cx, cz, a, b, n, kind))
        secs.prims[j] = new


def blend_crotch(secs: Sections, span: float = 9.0) -> None:
    """Ağın hemen altında bacak kesitlerinin derinliği/merkezi gövdeninkinden bacağınkine yumuşakça geçer
    (aksi halde ağ hizasında şort kenarı gibi bir basamak oluşur)."""
    crotch = secs.keys.get("crotch")
    if crotch is None:
        return
    above = [j for j, y in enumerate(secs.ys) if y > crotch and any(p[5] == "torso" for p in secs.prims[j])]
    if not above:
        return
    jt = min(above, key=lambda j: secs.ys[j])
    t = next(p for p in secs.prims[jt] if p[5] == "torso")
    cz_t, b_t, n_t = t[1], t[3], t[4]
    for j, y in enumerate(secs.ys):
        if not (crotch - span <= y <= crotch):
            continue
        s = float(np.clip((crotch - y) / span, 0.0, 1.0))
        s = s * s * (3 - 2 * s)
        secs.prims[j] = [
            (cx, cz_t * (1 - s) + cz * s, a, b_t * (1 - s) + b * s, n_t * (1 - s) + n * s, kind)
            if kind == "leg" else (cx, cz, a, b, n, kind)
            for (cx, cz, a, b, n, kind) in secs.prims[j]]


def view_visibility(vertices_cm: np.ndarray, vol: "Volume", tol: float = 0.8, ramp: float = 1.6) -> np.ndarray:
    """Köşe başına dört yönden görünürlük (0..1): +x, -x, +z, -z. Hacimde köşenin önünde (o yöne doğru) dolu
    voksel varsa (ör. yandan bakışta gövdenin önündeki kol) o yönün fotoğrafı bu köşeye boyanmaz."""
    occ = vol.field > 0.0
    Ny, Nx, Nz = occ.shape
    st = vol.step
    x_idx = np.arange(Nx, dtype=np.float32)
    z_idx = np.arange(Nz, dtype=np.float32)
    any_x = occ.any(axis=1)                    # (Ny, Nz)
    any_z = occ.any(axis=2)                    # (Ny, Nx)
    xmax = np.where(any_x, Nx - 1 - np.argmax(occ[:, ::-1, :], axis=1), -1).astype(np.float32)
    xmin = np.where(any_x, np.argmax(occ, axis=1), Nx).astype(np.float32)
    zmax = np.where(any_z, Nz - 1 - np.argmax(occ[:, :, ::-1], axis=2), -1).astype(np.float32)
    zmin = np.where(any_z, np.argmax(occ, axis=2), Nz).astype(np.float32)
    del x_idx, z_idx
    v = vertices_cm
    iy = np.clip(np.round((v[:, 1] - vol.origin[1]) / st).astype(int), 0, Ny - 1)
    ix = np.clip(np.round((v[:, 0] - vol.origin[0]) / st).astype(int), 0, Nx - 1)
    iz = np.clip(np.round((v[:, 2] - vol.origin[2]) / st).astype(int), 0, Nz - 1)
    fx = (v[:, 0] - vol.origin[0]) / st
    fz = (v[:, 2] - vol.origin[2]) / st

    def soft(gap_vox):
        gap = gap_vox * st - tol
        return np.clip(1.0 - gap / ramp, 0.0, 1.0)

    vis = np.stack([
        soft(xmax[iy, iz] - fx),          # +x yönünden
        soft(fx - xmin[iy, iz]),          # -x
        soft(zmax[iy, ix] - fz),          # +z (ön)
        soft(fz - zmin[iy, ix]),          # -z (arka)
    ], axis=1)
    return vis.astype(np.float32)


# ---------------------------------------------------------------------------
# Hacim + yüzey
# ---------------------------------------------------------------------------
@dataclass
class Volume:
    field: np.ndarray          # (Ny, Nx, Nz) yaklaşık işaretli uzaklık (cm), içi pozitif
    origin: Tuple[float, float, float]   # (x0, y0, z0) cm
    step: float


def rasterize(secs: Sections, step: float = VOXEL_CM, margin: float = 3.0,
              kinds: Optional[Sequence[str]] = None) -> Volume:
    """kinds verilirse yalnız o türdeki kesitler çizilir (ör. ölçüm için kolsuz gövde)."""
    rows = [[p for p in r if kinds is None or p[5] in kinds] for r in secs.prims]
    K = max((len(r) for r in rows), default=0)
    Ny = len(secs.ys)
    P = np.zeros((Ny, max(K, 1), 5), np.float64)
    valid = np.zeros((Ny, max(K, 1)), bool)
    for j, row in enumerate(rows):
        for k, (cx, cz, a, b, n, _) in enumerate(row):
            P[j, k] = (cx, cz, max(a, 0.3), max(b, 0.3), n)
            valid[j, k] = True
    if not valid.any():
        raise ValueError("Kesit yok: silüet boş.")
    cx, cz, a, b = P[..., 0], P[..., 1], P[..., 2], P[..., 3]
    xmin = float((cx - a)[valid].min()) - margin
    xmax = float((cx + a)[valid].max()) + margin
    zmin = float((cz - b)[valid].min()) - margin
    zmax = float((cz + b)[valid].max()) + margin
    xs = np.arange(xmin, xmax + step, step)
    zs = np.arange(zmin, zmax + step, step)
    pad = 3
    field = np.full((Ny + 2 * pad, len(xs), len(zs)), -4.0, np.float32)
    X = xs[None, :, None]
    Z = zs[None, None, :]
    chunk = max(8, int(4e6 // max(1, len(xs) * len(zs))))
    for j0 in range(0, Ny, chunk):
        j1 = min(Ny, j0 + chunk)
        acc = np.full((j1 - j0, len(xs), len(zs)), -4.0, np.float32)
        for k in range(P.shape[1]):
            v = valid[j0:j1, k]
            if not v.any():
                continue
            p = P[j0:j1, k]
            pcx, pcz, pa, pb, pn = (p[:, i][:, None, None] for i in range(5))
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):   # dolgu/uzak noktalar: zararsız
                r = (np.abs(X - pcx) / pa) ** pn + (np.abs(Z - pcz) / pb) ** pn
                r = r ** (1.0 / pn)
                f = ((1.0 - r) * np.minimum(pa, pb)).astype(np.float32)
            f[~v] = -4.0
            np.maximum(acc, np.clip(f, -4.0, 4.0), out=acc)
        field[pad + j0: pad + j1] = acc
    y0 = float(secs.ys[0]) - pad * step
    return Volume(field, (xmin, y0, zmin), step)


def union(a: Volume, b: Volume) -> Volume:
    """İki hacmin birleşimi (giydirilmiş gövde ⊇ çıplak gövde). b, a'nın ızgarasına yeniden örneklenir."""
    from scipy.ndimage import map_coordinates

    Ny, Nx, Nz = a.field.shape
    jj, ii, kk = np.meshgrid(np.arange(Ny), np.arange(Nx), np.arange(Nz), indexing="ij")
    wy = a.origin[1] + jj * a.step
    wx = a.origin[0] + ii * a.step
    wz = a.origin[2] + kk * a.step
    cy = (wy - b.origin[1]) / b.step
    cx = (wx - b.origin[0]) / b.step
    cz = (wz - b.origin[2]) / b.step
    fb = map_coordinates(b.field, [cy.ravel(), cx.ravel(), cz.ravel()], order=1, cval=-4.0).reshape(a.field.shape)
    return Volume(np.maximum(a.field, fb.astype(np.float32)), a.origin, a.step)


def grow_to(a: Volume, extra: Sections, margin: float = 3.0) -> Volume:
    """Giysi kesitleri gövde ızgarasından taşarsa (geniş etek) ızgarayı büyütür."""
    cx_max = max((cx + aa for r in extra.prims for (cx, cz, aa, bb, n, _) in r), default=0)
    cx_min = min((cx - aa for r in extra.prims for (cx, cz, aa, bb, n, _) in r), default=0)
    cz_max = max((cz + bb for r in extra.prims for (cx, cz, aa, bb, n, _) in r), default=0)
    cz_min = min((cz - bb for r in extra.prims for (cx, cz, aa, bb, n, _) in r), default=0)
    Ny, Nx, Nz = a.field.shape
    x1, z1 = a.origin[0] + (Nx - 1) * a.step, a.origin[2] + (Nz - 1) * a.step
    lo_x = max(0, int(np.ceil((a.origin[0] - (cx_min - margin)) / a.step)))
    hi_x = max(0, int(np.ceil(((cx_max + margin) - x1) / a.step)))
    lo_z = max(0, int(np.ceil((a.origin[2] - (cz_min - margin)) / a.step)))
    hi_z = max(0, int(np.ceil(((cz_max + margin) - z1) / a.step)))
    if not (lo_x or hi_x or lo_z or hi_z):
        return a
    f = np.pad(a.field, ((0, 0), (lo_x, hi_x), (lo_z, hi_z)), constant_values=-4.0)
    return Volume(f, (a.origin[0] - lo_x * a.step, a.origin[1], a.origin[2] - lo_z * a.step), a.step)


def smooth_volume(vol: Volume, sigma_cm: Optional[Sequence[float]] = None) -> Volume:
    """Gauss yumuşatma; y ekseninde daha geniş (satır satır kesitlerin basamaklarını ve geçişleri yumuşatır)."""
    from scipy.ndimage import gaussian_filter

    sig = sigma_cm or SMOOTH_SIGMA_CM
    return Volume(gaussian_filter(vol.field, sigma=[s / vol.step for s in sig]), vol.origin, vol.step)


def extract_mesh(vol: Volume, sigma_cm: Optional[Sequence[float]] = (1.4, 0.55, 0.55), taubin_iters: int = 6):
    """Gauss yumuşatma (sigma_cm None ise hacim zaten yumuşak) → marching cubes → Taubin.
    Dönüş: trimesh.Trimesh (cm, dışa bakan normaller)."""
    import trimesh
    from skimage.measure import marching_cubes

    f = smooth_volume(vol, sigma_cm).field if sigma_cm else vol.field
    verts, faces, _, _ = marching_cubes(f, level=0.0, spacing=(vol.step,) * 3)
    world = np.empty_like(verts)
    world[:, 0] = vol.origin[0] + verts[:, 1]
    world[:, 1] = vol.origin[1] + verts[:, 0]
    world[:, 2] = vol.origin[2] + verts[:, 2]
    mesh = trimesh.Trimesh(world, faces, process=True)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        big = max(len(p.faces) for p in parts)
        mesh = trimesh.util.concatenate([p for p in parts if len(p.faces) >= 0.004 * big])
    if mesh.volume < 0:
        mesh.invert()
    if taubin_iters:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=taubin_iters)
    return mesh


def decimate(mesh, max_faces: int):
    """İsteğe bağlı: fast_simplification kuruluysa yüz sayısını düşürür; değilse olduğu gibi döner."""
    if len(mesh.faces) <= max_faces:
        return mesh
    try:
        return mesh.simplify_quadric_decimation(face_count=max_faces)
    except Exception:
        return mesh


# ---------------------------------------------------------------------------
# Ölçü doğrulama (son ağ üzerinde)
# ---------------------------------------------------------------------------
def section_loop(mesh, y: float, center_xz: Tuple[float, float]) -> Optional[np.ndarray]:
    """y düzleminde gövde kesit halkası (merkeze en yakın kapalı halka), (N, 3) cm."""
    try:
        sec = mesh.section(plane_origin=[0.0, y, 0.0], plane_normal=[0.0, 1.0, 0.0])
    except Exception:
        return None
    if sec is None:
        return None
    best, best_d = None, 1e9
    for loop in sec.discrete:
        if len(loop) < 8:
            continue
        c = loop[:, [0, 2]].mean(axis=0)
        inside = _point_in_poly(np.array(center_xz), loop[:, [0, 2]])
        d = 0.0 if inside else float(np.hypot(*(c - np.array(center_xz))))
        area = _poly_area(loop[:, [0, 2]])
        score = d - 1e-3 * area
        if score < best_d:
            best, best_d = loop, score
    return best


def loop_length(loop: np.ndarray) -> float:
    closed = np.vstack([loop, loop[:1]])
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def _poly_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _point_in_poly(pt: np.ndarray, poly: np.ndarray) -> bool:
    x, y = pt
    xs, ys = poly[:, 0], poly[:, 1]
    xs2, ys2 = np.roll(xs, -1), np.roll(ys, -1)
    cond = (ys > y) != (ys2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xin = (xs2 - xs) * (y - ys) / (ys2 - ys) + xs
    return bool(np.count_nonzero(cond & (x < xin)) % 2 == 1)


def torso_center(secs: Sections, y: float) -> Tuple[float, float]:
    j = int(np.argmin(np.abs(secs.ys - y)))
    for (cx, cz, a, b, n, kind) in secs.prims[j]:
        if kind == "torso":
            return cx, cz
    return 0.0, 0.0


SMOOTH_SIGMA_CM = (1.4, 0.55, 0.55)


def measure_torso(secs: Sections, targets: Dict[str, float]) -> Dict[str, dict]:
    """Mezura gibi: kolsuz gövde alanının (aynı Gauss yumuşatmasıyla) göğüs/bel/basen satırındaki kontur çevresi.
    Halkalar görüntüleyicide ölçü bandı olarak çizilir."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import find_contours

    vol = rasterize(secs, kinds=("torso", "leg", "head"))
    f = gaussian_filter(vol.field, sigma=[s / vol.step for s in SMOOTH_SIGMA_CM])
    out = {}
    for key in ("chest", "waist", "hips"):
        y = secs.keys.get(key)
        if y is None:
            continue
        j = int(round((y - vol.origin[1]) / vol.step))
        if not 0 <= j < f.shape[0]:
            continue
        cx, cz = torso_center(secs, y)
        best, best_score = None, 1e9
        for c in find_contours(f[j], 0.0):
            pts = np.stack([vol.origin[0] + c[:, 0] * vol.step, vol.origin[2] + c[:, 1] * vol.step], axis=1)
            if len(pts) < 8:
                continue
            inside = _point_in_poly(np.array([cx, cz]), pts)
            score = 0.0 if inside else float(np.hypot(*(pts.mean(axis=0) - (cx, cz))))
            if score < best_score:
                best, best_score = pts, score
        if best is None:
            continue
        closed = np.vstack([best, best[:1]])
        length = float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())
        step = max(1, len(best) // 160)
        ring = np.round(best[::step], 2)
        out[key] = {"y_cm": round(float(y), 1), "model_cm": round(length, 1), "target_cm": targets.get(key),
                    "ring": [[float(x), float(z)] for x, z in ring]}
    return out


def measure_mesh(mesh, secs: Sections, targets: Dict[str, float]) -> Dict[str, dict]:
    """Son ağın göğüs/bel/basen çevreleri (mezura ölçüsüyle karşılaştırma) + halkalar (görüntüleyici için)."""
    out = {}
    for key in ("chest", "waist", "hips"):
        y = secs.keys.get(key)
        if y is None:
            continue
        loop = section_loop(mesh, y, torso_center(secs, y))
        if loop is None:
            continue
        step = max(1, len(loop) // 160)
        out[key] = {"y_cm": round(float(y), 1), "model_cm": round(loop_length(loop), 1),
                    "target_cm": targets.get(key),
                    "ring": np.round(loop[::step][:, [0, 2]], 2).tolist()}
    return out
