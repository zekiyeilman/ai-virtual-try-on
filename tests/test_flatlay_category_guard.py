"""Düz zemin alt giyim / elbise fotoğrafı kumaş şablonuna çevrilmemeli (model gerektirmez).

Gerçek vaka (DeFacto A kesim midi etek 3510195, 2026-11-27): SegFormer düz zemin eteği 'etek' etiketlemedi →
'yanlış kategori (tişört)' sanılıp kumaştan dikdörtgen şablon üretildi → CatVTON düz, açılmayan etek çizdi.
"""
import numpy as np

from vton.nodes.segmentation import SegFormerNode


def _mask_from_half_widths(half, h=400, w=400):
    m = np.zeros((h, w), np.uint8)
    rows = np.arange(h)
    m[np.abs(np.arange(w)[None, :] - w // 2) <= half(rows)[:, None]] = 255
    return m


def test_a_line_skirt_flatlay_is_not_treated_as_tshirt():
    skirt = _mask_from_half_widths(lambda r: (70 + r * 0.25).astype(int))
    assert not SegFormerNode.is_wrong_category_flatlay("lower_body", skirt, has_wood_hanger=False)


def test_tshirt_flatlay_for_lower_body_is_detected():
    tee = np.zeros((300, 400), np.uint8)
    tee[40:110, 20:380] = 255          # kollar
    tee[40:290, 110:290] = 255         # gövde
    assert SegFormerNode.is_wrong_category_flatlay("lower_body", tee, has_wood_hanger=False)
    assert not SegFormerNode.is_wrong_category_flatlay("upper_body", tee, has_wood_hanger=False)


def test_long_sleeve_maxi_dress_flatlay_is_not_treated_as_tshirt_even_with_khaki_hue():
    """Gerçek vaka (3494968 haki uzun kollu poplin maxi elbise, 2026-12-02): haki/zeytin rengi üst %25'te 'ahşap
    askı' tonu sayıldı, açık kollar üstü geniş gösterdi → elbise tişört sanıldı, kolları ve üstü kesilip etekten
    şablon üretildi; CatVTON kolsuz/kapişonlu tuhaf elbise çizdi. Uzun (boy/en ≈ 1,9) kıyafet tişört değildir."""
    dress = np.zeros((1200, 620), np.uint8)
    rows = np.arange(1200)
    half = (90 + np.clip(rows - 300, 0, None) * 0.12).astype(int)
    dress[np.abs(np.arange(620)[None, :] - 310) <= half[:, None]] = 255
    dress[60:560, 20:600] &= 0
    dress[60:520, 20:120] = 255                       # açık uzun kollar
    dress[60:520, 500:600] = 255
    dress[60:560, 200:420] = 255                      # gövde üstü
    assert not SegFormerNode.is_wrong_category_flatlay("full_body", dress, has_wood_hanger=True)
