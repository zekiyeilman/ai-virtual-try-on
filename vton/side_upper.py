"""Yan profil üst giyim (tişört / sweat / gömlek) yerel çizimi — difüzyonsuz mod ve HD (IDM-VTON) maskesi.

Silüet fotoğraftaki vücut konturunu izler: ön kenar göğüs ucundan, arka kenar kürek kemiğinden "çadır" gibi
dökülür (oversize → dik iner, dar kalıp → vücudu izler). Beden bolluğu (`vis_ratio_chest`) derinliğe öne %55,
arkaya %45 eklenir. Kolun örttüğü sırt kenarı ANSUR derinliğiyle (fotoğraftaki görünür derinliğe ölçeklenerek)
tamamlanır. Yakın kol, kolun segmentasyondan ölçülen kalınlığına göre ağzına doğru genişleyen bir tüpe sarılır;
yenin altındaki çıplak kol kıyafetin önünde kalır, saç (at kuyruğu) oyulur.
Gölgelendirme: silindirik gövde, aşağı doğru artan dikey döküm kıvrımları, kolun gövdeye düşürdüğü gölge,
yen / yaka ribanası / etek bandı, kumaş dokusu. Sağa bakan görüntü yatay aynalanıp işlenir. Piksel döngüsü yok.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

HAIR, UPPER, SKIRT, PANTS, DRESS, BELT, SKIN, L_ARM, R_ARM = 2, 4, 5, 6, 7, 8, 11, 14, 15
_TORSO = (UPPER, SKIRT, PANTS, DRESS, BELT)

# kalıp → (ön çadır, arka çadır, kıvrım genliği, yen genişliği / kol kalınlığı, yen boyu / üst kol)
FIT_PARAMS = {
    "oversize": (0.95, 0.85, 0.12, 1.26, 0.66),
    "regular": (0.75, 0.60, 0.08, 1.12, 0.50),
    "slim": (0.35, 0.30, 0.04, 1.07, 0.44),
    "skinny": (0.0, 0.0, 0.010, 1.0, 0.40),
}


def _smooth(v: np.ndarray, k: float) -> np.ndarray:
    k = max(3, int(k) | 1)
    return cv2.GaussianBlur(v.astype(np.float32).reshape(-1, 1), (1, k), k * 0.25).ravel()


def _interp(vals: np.ndarray, valid: np.ndarray, n: int) -> Optional[np.ndarray]:
    ys = np.flatnonzero(valid)
    if ys.size < 3:
        return None
    return np.interp(np.arange(n, dtype=np.float32), ys.astype(np.float32), vals[ys].astype(np.float32))


def _sample(img: np.ndarray, p: np.ndarray) -> float:
    h, w = img.shape[:2]
    return float(img[int(np.clip(p[1], 0, h - 1)), int(np.clip(p[0], 0, w - 1))])


def render_side_upper(plate_bgr: np.ndarray, seg: np.ndarray, pts: Dict[str, np.ndarray], base_bgr,
                      y_hem: float, em: Dict[str, float], fit_key: str = "regular",
                      seed: int = 7) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """pts (piksel): nose, l_sh, r_sh, l_el, r_el, l_wr, r_wr, l_hip, r_hip.
    Dönüş: (giydirilmiş BGR uint8, kıyafet maskesi uint8 0/255) ya da vücut bulunamazsa None."""
    h, w = seg.shape[:2]
    P = {k: np.asarray(v, np.float32).copy() for k, v in pts.items()}
    if P["nose"][0] > 0.5 * (P["l_sh"][0] + P["r_sh"][0]):  # sağa bakıyor → aynala, işle, geri aynala
        Pm = {k: np.array([w - 1 - v[0], v[1]], np.float32) for k, v in P.items()}
        r = render_side_upper(np.ascontiguousarray(plate_bgr[:, ::-1]), np.ascontiguousarray(seg[:, ::-1]), Pm,
                              base_bgr, y_hem, em, fit_key, seed)
        if r is None:
            return None
        return np.ascontiguousarray(r[0][:, ::-1]), np.ascontiguousarray(r[1][:, ::-1])
    return _render_facing_left(plate_bgr, seg, P, np.asarray(base_bgr, np.float32).reshape(3), float(y_hem),
                               em or {}, FIT_PARAMS.get(fit_key, FIT_PARAMS["regular"]), seed)


def _render_facing_left(plate, seg, P, base, y_hem, em, fit, seed):
    h, w = seg.shape[:2]
    alpha_t, beta_t, fold_amp, sleeve_mult, sleeve_ratio = fit
    step = float(em.get("size_step", 0.0))
    rows = np.arange(h, dtype=np.float32)
    X = np.arange(w, dtype=np.float32)[None, :]
    Y = rows[:, None]

    # --- yakın kol ve onun omuz/dirsek noktaları
    n_l, n_r = int((seg == L_ARM).sum()), int((seg == R_ARM).sum())
    near = seg == (L_ARM if n_l >= n_r else R_ARM)
    far = np.isin(seg, (L_ARM, R_ARM)) & ~near
    side = "l"
    if near.any():
        d_out = cv2.distanceTransform((~near).astype(np.uint8), cv2.DIST_L2, 5)
        if _sample(d_out, P["r_el"]) + _sample(d_out, P["r_sh"]) < _sample(d_out, P["l_el"]) + _sample(d_out, P["l_sh"]):
            side = "r"
    S, E = P[f"{side}_sh"], P[f"{side}_el"]
    sh_y = float(S[1])
    hip_y = float(0.5 * (P["l_hip"][1] + P["r_hip"][1]))
    torso_h = max(hip_y - sh_y, 80.0)
    y_hem = float(np.clip(y_hem, sh_y + 0.55 * torso_h, h - 3))
    y_nf = sh_y - 0.02 * torso_h   # ön boyun dibi (juguler çentik)
    y_nb = sh_y - 0.13 * torso_h   # ense dibi (C7)
    y_chest = sh_y + 0.26 * torso_h
    y_waist = sh_y + 0.62 * torso_h

    # --- vücudun ön / arka konturu (satır başına)
    arms = near | far
    body = (np.isin(seg, _TORSO) | (seg == SKIN)) & ~arms
    body[: max(0, int(y_nb))] = False
    has = body.sum(axis=1) > 3
    if has.sum() < 10:
        return None
    f_raw = np.where(has, body.argmax(axis=1), 0).astype(np.float32)
    b_raw = np.where(has, w - 1 - body[:, ::-1].argmax(axis=1), 0).astype(np.float32)
    near_wide = cv2.dilate(near.astype(np.uint8), np.ones((1, 11), np.uint8)) > 0
    occ = has & near_wide[np.arange(h), np.clip(b_raw.astype(int) + 2, 0, w - 1)]  # sırt kenarı kolun altında

    cm_px = float(em.get("user_cm_per_pixel") or 0.0)
    b_valid = has & ~occ
    if cm_px > 0 and em.get("user_chest_depth_cm"):
        dc = float(em["user_chest_depth_cm"]) / cm_px
        dw = float(em.get("user_waist_depth_cm", em["user_chest_depth_cm"])) / cm_px
        dh = float(em.get("user_hips_depth_cm", em["user_chest_depth_cm"])) / cm_px
        dep = np.interp(rows, [y_nf, y_chest, y_waist, hip_y], [0.80 * dc, dc, dw, dh]).astype(np.float32)
        ok = b_valid & (rows > y_chest - 0.1 * torso_h) & (rows < hip_y)
        if ok.sum() > 10:  # kalibrasyon hatasına karşı fotoğraftaki görünür derinliğe ölçekle
            dep *= float(np.clip(np.median((b_raw - f_raw)[ok] / np.maximum(dep[ok], 1.0)), 0.8, 1.25))
        b_raw = np.where(occ, np.maximum(b_raw, f_raw + 0.97 * dep), b_raw)
        b_valid = has
    f = _interp(f_raw, has, h)
    b = _interp(b_raw, b_valid, h)
    if f is None or b is None:
        return None
    k_row = 0.07 * torso_h
    f, b = _smooth(f, k_row), _smooth(b, k_row)

    # --- kıyafet kenarları: bolluk + çadır dökümü
    depth = np.maximum(b - f, 0.15 * torso_h)
    ratio = max(float(em.get("vis_ratio_chest", 1.0 + 0.05 * step)), 1.0)
    extra = np.clip((ratio - 1.0) * depth, 0.0, 0.45 * depth)
    ramp = np.clip((rows - y_nf) / max(y_chest - y_nf, 1.0), 0.0, 1.0)
    min_e = 0.012 * torso_h
    e_f = (0.55 * extra + min_e) * (0.25 + 0.75 * ramp)
    e_b = (0.45 * extra + min_e) * (0.25 + 0.75 * ramp)
    band = (rows >= sh_y) & (rows <= sh_y + 0.5 * torso_h)
    apex = int(np.argmin(np.where(band, f, np.inf)))
    f_tent = np.where(rows <= apex, f, np.minimum(f, f[apex]))
    bband = (rows >= sh_y) & (rows <= sh_y + 0.42 * torso_h)
    blade = int(np.argmax(np.where(bband, b, -np.inf)))
    b_tent = np.where(rows <= blade, b, np.maximum(b, b[blade]))
    g_f = _smooth(alpha_t * f_tent + (1.0 - alpha_t) * f - e_f, 0.05 * torso_h)
    g_b = _smooth(beta_t * b_tent + (1.0 - beta_t) * b + e_b, 0.05 * torso_h)

    # --- üst sınır: ön boyun dibinden enseye eğik yaka, ensenin arkasında omuz üstü
    i_nf, i_nb = int(np.clip(y_nf, 0, h - 1)), int(np.clip(y_nb, 0, h - 1))
    pf_x = float(g_f[i_nf] + 0.01 * torso_h)
    neck_xs = np.flatnonzero((seg[i_nb] == SKIN) | (seg[i_nb] == HAIR))
    neck_xs = neck_xs[neck_xs > pf_x]
    pb_x = float(neck_xs.max()) if neck_xs.size else pf_x + 0.16 * torso_h
    pb_x = float(np.clip(pb_x, pf_x + 0.08 * torso_h, pf_x + 0.26 * torso_h))
    cols = np.arange(w, dtype=np.float32)
    tc = np.clip((cols - pf_x) / max(pb_x - pf_x, 1.0), 0.0, 1.0)
    collar_y = y_nf + (y_nb - y_nf) * tc + 0.015 * torso_h * np.sin(np.pi * tc)
    person = (seg > 0) & (seg != HAIR) & ~((seg == SKIN) & (Y < y_nb))
    lo, hi = max(0, int(y_nb - 0.03 * torso_h)), min(h, int(sh_y + 0.35 * torso_h))
    sub = person[lo:hi]
    top_back = np.where(sub.any(axis=0), sub.argmax(axis=0) + lo, hi).astype(np.float32)
    top_back = np.maximum(top_back - 0.008 * torso_h, y_nb)
    top = _smooth(np.where(cols <= pb_x, collar_y, top_back), 0.03 * torso_h)
    torso = (Y >= top[None, :]) & (Y <= y_hem) & (X >= g_f[:, None]) & (X <= g_b[:, None])
    old_top = cv2.dilate((seg == UPPER).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    torso |= old_top & (Y >= top[None, :]) & (Y <= y_hem)  # eski üst kıyafetten iz kalmaz

    # --- yen: üst kola sarılan, ağzına doğru genişleyen tüp
    v = E - S
    arm_len = max(float(np.hypot(*v)), 0.2 * torso_h)
    u = v / arm_len
    n = np.array([-u[1], u[0]], np.float32)
    aw = 0.075 * torso_h
    if near.any():
        dt_in = cv2.dilate(cv2.distanceTransform(near.astype(np.uint8), cv2.DIST_L2, 5), np.ones((9, 9), np.uint8))
        vals = [_sample(dt_in, S + u * arm_len * t) for t in np.linspace(0.25, 0.7, 10)]
        vals = [x for x in vals if x > 2.0]
        if vals:
            aw = float(np.median(vals))
    aw = float(np.clip(aw, 0.04 * torso_h, 0.14 * torso_h))
    sl = arm_len * sleeve_ratio * (1.0 + 0.05 * step)
    rx, ry = X - S[0], Y - S[1]
    ta = rx * u[0] + ry * u[1]
    pa = rx * n[0] + ry * n[1]
    hw = aw * sleeve_mult * (1.0 + 0.12 * np.clip(ta / sl, 0.0, 1.0)) + 0.01 * torso_h
    hw0 = aw * sleeve_mult + 0.01 * torso_h
    sleeve = ((ta >= 0) & (ta <= sl) & (np.abs(pa) <= hw)) | ((ta < 0) & (ta * ta + pa * pa <= hw0 * hw0))
    k_halo = max(3, int(0.03 * torso_h) | 1)
    body_halo = cv2.dilate(person.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_halo, k_halo))) > 0
    sleeve = np.where(ta < 0.3 * sl, sleeve & body_halo, sleeve)   # yen başı gerçek omuz silüetini izler
    sleeve |= near & (ta <= sl)                                      # yen boyundaki kol (deltoid dahil) örtülür
    sleeve &= Y >= (top[None, :] - 0.03 * torso_h)

    # --- oyma: saç, yenin altındaki çıplak kol, gövdenin önündeki uzak kol
    hair = cv2.morphologyEx((seg == HAIR).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    bare_arm = near & (ta > sl) & ~sleeve
    far_front = far & (X < g_f[:, None] + 0.02 * torso_h)
    carve = hair | bare_arm | far_front
    k_round = max(5, int(0.014 * torso_h) | 1)
    rounded = cv2.GaussianBlur((torso | sleeve).astype(np.float32), (k_round, k_round), k_round * 0.3) > 0.5
    garment = rounded & ~carve
    alpha = cv2.GaussianBlur(garment.astype(np.float32), (5, 5), 1.1)
    alpha = np.where(carve & ~cv2.dilate(garment.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool), 0.0, alpha)

    # --- gölgelendirme
    s = np.clip((X - g_f[:, None]) / np.maximum(g_b - g_f, 1.0)[:, None], 0.0, 1.0)
    shade = 0.72 + 0.34 * np.clip(np.sin(np.pi * s), 0.0, 1.0) ** 0.6 + 0.06 * (0.5 - s)
    rng = np.random.default_rng(seed)
    # dikey döküm kıvrımları (göğüs ucundan aşağı): tepe (ışık) + yanında çukur (gölge) çiftleri
    vt = np.clip((Y - apex) / max(y_hem - apex, 1.0), 0.0, 1.0) ** 0.7
    wav = 0.025 * np.sin(Y / torso_h * 4.0 + 1.3)
    sig = 0.045
    for s_k in np.array([0.16, 0.36, 0.57, 0.80]) + rng.uniform(-0.04, 0.04, 4):
        a_k = fold_amp * rng.uniform(0.7, 1.3)
        d = (s - s_k - wav) / sig
        shade *= 1.0 + a_k * vt * (np.exp(-d * d) - 0.9 * np.exp(-(d - 1.5) ** 2))
    # koltuk altından göğüs ucuna uzanan çekme çizgileri
    pit = S + np.array([-0.04, 0.30], np.float32) * torso_h
    for k, tgt in enumerate((np.array([g_f[apex] + 0.06 * torso_h, apex + 0.04 * torso_h]),
                             np.array([g_f[apex] + 0.10 * torso_h, apex + 0.16 * torso_h]))):
        seg_v = tgt - pit
        L2 = float(seg_v @ seg_v) + 1e-3
        tt = np.clip(((X - pit[0]) * seg_v[0] + (Y - pit[1]) * seg_v[1]) / L2, 0.0, 1.0)
        dd = np.hypot(X - (pit[0] + tt * seg_v[0]), Y - (pit[1] + tt * seg_v[1])) / (0.012 * torso_h)
        shade *= 1.0 - 0.6 * fold_amp * (1.0 - tt) * (np.exp(-dd * dd) - 0.7 * np.exp(-(dd - 1.6) ** 2))
    occluder = (sleeve | bare_arm).astype(np.uint8)
    d_occ = cv2.distanceTransform(1 - occluder, cv2.DIST_L2, 5)
    shade *= 1.0 - 0.20 * np.exp(-d_occ / max(0.03 * torso_h, 1.0))       # kolun gövdeye temas gölgesi
    drop = max(2, int(0.015 * torso_h))
    cast = np.zeros((h, w), np.float32)
    cast[drop:] = sleeve[:-drop]
    cast = cv2.GaussianBlur(cast, (0, 0), 0.02 * torso_h) * (~sleeve)
    shade *= 1.0 - 0.25 * cast                                              # yenin altına düşen gölge
    rib_t = 0.028 * torso_h
    d_top = Y - top[None, :]
    rib = (d_top >= 0) & (d_top < rib_t) & (X <= pb_x + rib_t)
    shade = np.where(rib, shade * (0.86 + 0.04 * np.sin(X * 1.3)), shade)
    hem_b = 0.022 * torso_h
    shade = np.where((Y > y_hem - hem_b) & ~sleeve, shade * 0.91, shade)
    shade = np.where(np.abs(Y - (y_hem - hem_b)) < 1.5, shade * 0.88, shade)

    q = np.clip(pa / np.maximum(hw, 1.0), -1.0, 1.0)
    sl_shade = 0.82 + 0.24 * np.clip(np.cos(q * np.pi / 2), 0.0, 1.0) ** 0.7
    sl_shade = np.where(ta > sl * 0.93, sl_shade * 0.88, sl_shade)        # yen ağzı bandı
    shade = np.where(sleeve, sl_shade, shade)
    armhole = cv2.GaussianBlur(np.abs(cv2.Laplacian(sleeve.astype(np.float32), cv2.CV_32F)), (0, 0), 1.5)
    shade *= 1.0 - 0.35 * np.clip(armhole, 0.0, 0.3) * torso                # kol oyuntusu dikişi

    grain = cv2.GaussianBlur(rng.normal(0.0, 1.6, (h, w)).astype(np.float32), (3, 3), 0)
    heather = cv2.resize(rng.normal(0.0, 0.9, (max(2, h // 4), max(2, w // 4))).astype(np.float32), (w, h),
                         interpolation=cv2.INTER_CUBIC)
    # koyu kumaşta çarpımsal gölge görünmez: parlaklığa ters orantılı mutlak kontrast eklenir
    k_abs = 70.0 * (1.0 - float(np.mean(base)) / 255.0)
    fabric = np.clip(base[None, None, :] * shade[..., None] + ((shade - 1.0) * k_abs + grain + heather)[..., None],
                     0, 255)

    a3 = alpha[..., None]
    out = plate.astype(np.float32)
    sh_drop = max(2, int(0.01 * torso_h))
    hem_sh = np.zeros((h, w), np.float32)
    hem_sh[sh_drop:] = alpha[:-sh_drop]
    hem_sh = np.clip(cv2.GaussianBlur(hem_sh, (0, 0), 0.012 * torso_h) - alpha, 0.0, 1.0) * (~carve) * 0.25
    out *= 1.0 - hem_sh[..., None]
    out = np.clip(out * (1.0 - a3) + fabric * a3, 0, 255).astype(np.uint8)
    return out, np.where(alpha > 0.5, 255, 0).astype(np.uint8)
