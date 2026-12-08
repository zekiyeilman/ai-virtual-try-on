"""Ön/arka yerel çizim: döküm gölgesi ve arka yaka oyuğunun kapatılması (sentetik, model yüklemez)."""
import numpy as np

from vton.drape_shading import close_back_neckline, drape_shade_map

H, W = 700, 600
SH_L, SH_R, SH_Y, TORSO_H = 200.0, 400.0, 200.0, 300.0


def _tee_mask():
    m = np.zeros((H, W), bool)
    m[190:560, 170:430] = True           # gövde
    m[195:300, 110:170] = True           # kollar
    m[195:300, 430:490] = True
    return m


def test_shade_rounds_edges_and_keeps_brightness():
    m = _tee_mask()
    s = drape_shade_map(m, SH_L, SH_R, SH_Y, TORSO_H, "front", "regular")
    assert np.all(s[~m] == 1.0)
    assert 0.85 < s[m].mean() < 1.03
    assert s[400, 300] > s[400, 172] + 0.08          # kenar merkezden koyu (yuvarlak gövde)
    assert s[m].std() > 0.03                          # düz plaka değil


def test_back_has_spine_valley_and_blade_highlights():
    m = _tee_mask()
    s = drape_shade_map(m, SH_L, SH_R, SH_Y, TORSO_H, "back", "regular")
    spine = s[260:330, 298:303].mean()
    blades = 0.5 * (s[260:330, 250:255].mean() + s[260:330, 345:350].mean())
    assert blades > spine + 0.01


def test_oversize_folds_stronger_than_slim():
    m = _tee_mask()
    band = (slice(450, 550), slice(200, 400))
    so = drape_shade_map(m, SH_L, SH_R, SH_Y, TORSO_H, "front", "oversize")[band]
    ss = drape_shade_map(m, SH_L, SH_R, SH_Y, TORSO_H, "front", "slim")[band]
    assert np.abs(np.diff(so, axis=1)).mean() > 1.3 * np.abs(np.diff(ss, axis=1)).mean()


def test_back_neck_notch_and_hook_are_filled_with_fabric():
    bgra = np.zeros((H, W, 4), np.uint8)
    m = _tee_mask()
    bgra[m] = (45, 43, 44, 255)
    yy, xx = np.mgrid[0:H, 0:W]
    notch = ((xx - 300) / 70.0) ** 2 + ((yy - 190) / 45.0) ** 2 < 1   # ürün fotoğrafındaki yaka oyuğu
    bgra[notch] = 0
    hook = (np.abs(xx - 300) < 4) & (yy > 190) & (yy < 228)         # askı kancası / etiket (açık renk)
    bgra[hook] = (230, 230, 230, 255)
    out = close_back_neckline(bgra, 300.0, SH_Y, TORSO_H)
    a = out[:, :, 3] > 127
    assert a[200:230, 240:360].all()                                  # oyuk dolu
    lum = out[195:235, 250:350, :3].astype(int).mean(axis=2)
    assert lum.max() < 90                                             # kanca/etiket kalmadı
    assert not a[:180].any()                                          # yaka boynun üstüne taşmaz
