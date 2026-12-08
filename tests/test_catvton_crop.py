"""CatVTON'a maske çevresinden kırpılmış görüntü gönderilir (model gerektirmez).

Tam boy fotoğraf 768×1024'e sığdırılınca tişört çerçevenin ~%25'inde kalıyordu → baskı/yazı bulanık.
"""
import numpy as np

from vton.inference_api import catvton_crop_box


def test_crop_box_contains_mask_with_context_and_is_3x4():
    h, w = 2500, 1700
    mask = np.zeros((h, w), np.uint8)
    mask[700:1400, 600:1100] = 255                 # tişört
    x0, y0, x1, y1 = catvton_crop_box(mask)
    assert x0 <= 600 and x1 >= 1100 and y0 <= 700 and y1 >= 1400      # maske içeride
    assert y0 < 700 - 150                                                # üstte baş bağlamı
    assert abs((x1 - x0) / (y1 - y0) - 0.75) < 0.02                     # 3:4
    assert (x1 - x0) * (y1 - y0) < 0.6 * h * w                           # gerçekten kırpılmış
    assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h


def test_crop_box_full_image_when_mask_is_huge_or_empty():
    h, w = 1000, 800
    assert catvton_crop_box(np.zeros((h, w), np.uint8)) == (0, 0, w, h)
    big = np.full((h, w), 255, np.uint8)
    x0, y0, x1, y1 = catvton_crop_box(big)
    assert (x0, y0) == (0, 0) and (x1, y1) == (w, h)


def test_color_match_applies_to_non_denim_lower_body():
    """Gerçek vaka (3440993 bordo mini etek, 2026-12-01): alt giyimde renk eşleme kapalıydı (kot yeşile
    dönüyordu) → bordo etek kiremit-kahve çizildi. Kot/denim dışındaki alt giyimde açık, kotta kapalı."""
    from vton.inference_api import color_match_applies

    assert color_match_applies("lower_body", "Ultra Yumuşak Pamuklu Standart Fit Modal Mini Etek")
    assert color_match_applies("lower_body", "Regular Fit Pantolon")
    assert not color_match_applies("lower_body", "Mom Fit Yüksek Bel Jean")
    assert not color_match_applies("lower_body", "Denim Mini Etek")
    assert not color_match_applies("lower_body", "Kot Şort")
    assert color_match_applies("upper_body", "Jean Gömlek")     # üst giyimde mevcut davranış
    assert color_match_applies("full_body", "Poplin Elbise")
