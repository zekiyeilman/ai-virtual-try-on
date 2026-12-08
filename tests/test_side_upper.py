"""Yan profil üst giyim yerel çizimi (sentetik silüet, model yüklemez)."""
import numpy as np

from vton.side_upper import render_side_upper

H, W = 900, 600
# sola bakan sentetik kişi: boyun/gövde (11 = deri, 4 = üst kıyafet), yakın kol (14), saç (2)
SH = np.array([330.0, 250.0])
EL = np.array([345.0, 420.0])
WR = np.array([350.0, 560.0])
HIP = np.array([300.0, 560.0])
NOSE = np.array([230.0, 150.0])


def _scene():
    seg = np.zeros((H, W), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    seg[((xx - 290) / 45.0) ** 2 + ((yy - 140) / 70.0) ** 2 < 1] = 11  # baş
    seg[(yy >= 200) & (yy < 250) & (xx > 270) & (xx < 330)] = 11  # boyun
    seg[(yy >= 250) & (yy < 420) & (xx > 235) & (xx < 375)] = 4  # göğüs (eski üst)
    seg[(yy >= 420) & (yy < 470) & (xx > 245) & (xx < 365)] = 11  # çıplak bel
    seg[(yy >= 470) & (yy < 880) & (xx > 245) & (xx < 370)] = 6  # tayt
    arm = (np.abs(xx - (330 + (yy - 250) * 0.07)) < 24) & (yy >= 240) & (yy < 580)
    seg[arm] = 14
    seg[((xx - 330) / 28.0) ** 2 + ((yy - 190) / 90.0) ** 2 < 1] = 2  # at kuyruğu (ensenin arkasında)
    plate = np.full((H, W, 3), 200, np.uint8)
    pts = {"nose": NOSE, "l_sh": SH, "r_sh": SH + [-30, 8], "l_el": EL, "r_el": EL + [-40, 0],
           "l_wr": WR, "r_wr": WR + [-40, 0], "l_hip": HIP, "r_hip": HIP + [-10, 0]}
    em = {"vis_ratio_chest": 1.25, "user_cm_per_pixel": 0.16, "user_chest_depth_cm": 22.0,
          "user_waist_depth_cm": 18.0, "user_hips_depth_cm": 21.0, "size_step": 0.0}
    return plate, seg, pts, em, arm


def _render(fit, ratio=1.25):
    plate, seg, pts, em, arm = _scene()
    em["vis_ratio_chest"] = ratio
    out, mask = render_side_upper(plate, seg, pts, np.array([60.0, 58.0, 57.0]), y_hem=600, em=em, fit_key=fit)
    return out, mask > 0, seg, arm


def test_covers_torso_not_hair_or_face():
    out, m, seg, _ = _render("regular")
    region = np.zeros_like(m)
    region[300:560, 250:360] = True
    assert m[region & (seg != 14)].mean() > 0.97     # gövde göğüsten eteğe örtülü (çıplak kol önde kalır)
    assert not m[seg == 2].any()                     # saç (at kuyruğu) üstte kalır
    assert not m[:200].any()                         # baş/yüz boş
    assert not m[620:].any()                         # etekten aşağısı (tayt) açık


def test_sleeve_wraps_upper_arm_and_forearm_stays_bare():
    _, m, seg, _ = _render("regular")
    arm = seg == 14
    upper = arm & (np.arange(H)[:, None] < 320) & (np.arange(H)[:, None] > 280)
    fore = arm & (np.arange(H)[:, None] > 470)
    assert m[upper].mean() > 0.9
    assert m[fore].mean() < 0.05


def test_oversize_deeper_than_slim_and_size_grows():
    _, m_slim, _, _ = _render("slim", 1.05)
    _, m_over, _, _ = _render("oversize", 1.30)
    rows = slice(440, 590)
    assert m_over[rows].sum() > m_slim[rows].sum() * 1.12
    assert m_over[rows, :240].sum() > m_slim[rows, :240].sum()   # bolluk önde (göğüsten çadır)


def test_shaded_not_flat():
    out, m, _, _ = _render("oversize", 1.3)
    lum = out[..., 1].astype(float)[m]
    assert lum.std() > 3.0                            # düz tek renk plaka değil
    assert abs(np.median(lum) - 58.0) < 12.0          # renk kıyafetin rengi


def test_facing_right_is_mirror():
    plate, seg, pts, em, _ = _scene()
    f = {k: np.array([W - 1 - v[0], v[1]]) for k, v in pts.items()}
    _, ml = render_side_upper(plate, seg, pts, np.array([60.0, 58.0, 57.0]), 600, em, "regular")
    _, mr = render_side_upper(plate[:, ::-1].copy(), seg[:, ::-1].copy(), f, np.array([60.0, 58.0, 57.0]), 600, em,
                              "regular")
    assert np.mean((ml > 0) == (mr[:, ::-1] > 0)) > 0.995
