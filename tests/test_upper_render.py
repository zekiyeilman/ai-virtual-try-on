"""Üst giyim yerel çizimi: yaka ve kol önde-kalma kuralları (sentetik, model yüklemez)."""
import numpy as np

from vton.mask_generator import AnatomicalMaskGenerator as AMG


def test_neck_carve_stops_at_front_collar_not_old_neckline():
    # yakası kapalı tişört (delik yok); eski askılı üstün açık dekoltesi "yüz/boyun" olarak tişörtün çok altına iniyor
    g = np.zeros((140, 100), bool)
    g[20:130, 10:90] = True
    neck = np.zeros((140, 100), np.uint8)
    neck[0:70, 38:62] = 255
    out = AMG._limit_to_neck_opening(neck, g, band_bottom=60, tol=2, torso_h=100)
    assert out[27, 50] == 255  # ön yaka oyuğu (~%9 gövde boyu) içinde boyun önde
    assert out[45, 50] == 0  # eski dekolte yeni tişörtün altında kalır
    assert out[35:, :].max() == 0


def test_neck_carve_without_torso_keeps_only_real_opening():
    g = np.zeros((100, 60), bool)
    g[30:90, 5:55] = True
    g[30:40, 25:35] = False  # gerçek yaka deliği
    neck = np.zeros((100, 60), np.uint8)
    neck[0:60, 24:36] = 255
    out = AMG._limit_to_neck_opening(neck, g, band_bottom=60, tol=1)
    assert out[38, 30] == 255 and out[50, 30] == 0


def _shirt_and_arm(arm_left: int):
    g = np.zeros((140, 100), bool)
    g[20:125, 30:71] = True  # gövde
    g[20:46, 10:30] = True  # sol yen
    g[20:46, 71:91] = True  # sağ yen
    seg = np.zeros((140, 100), np.uint8)
    seg[25:115, arm_left:29] = 15  # sol kol, aşağı sarkıyor
    return g, seg


def test_bare_arm_below_sleeve_hem_is_in_front():
    g, seg = _shirt_and_arm(arm_left=12)
    out = AMG._arms_below_sleeve_hem(seg, g, sh_y=20.0, torso_h=100.0, tol=2.0)
    assert out[30:46].max() == 0  # yen kolun önünde
    assert out[60, 20] == 255 and out[100, 20] == 255  # yen ağzının altındaki çıplak kol önde


def test_arm_thicker_than_sleeve_does_not_erase_sleeve():
    # kol yenden kalın (dış kenarı yenin dışına taşıyor) → yen yine de silinmemeli
    g, seg = _shirt_and_arm(arm_left=6)
    out = AMG._arms_below_sleeve_hem(seg, g, sh_y=20.0, torso_h=100.0, tol=2.0)
    assert out[22:46].max() == 0
    assert out[80, 20] == 255
