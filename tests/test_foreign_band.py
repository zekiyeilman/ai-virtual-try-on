"""Bele bağlı ikinci giysi (kazak/gömlek) ayıklanan üst giyimden kesilir.

Gerçek vaka (3420726 nakışlı tişört, 2026-12-01): mankenin beline bağlı çizgili kazak SegFormer'da üst giyim (4)
etiketlendi, tişörtle birlikte ayıklanıp HD sonuca kopyalandı (önde ve yanda belde kazak).
"""
from types import SimpleNamespace

import numpy as np

from vton.nodes.segmentation import foreign_band_rows

H, W = 1000, 600


def _pose():
    lm = [SimpleNamespace(x=0.5, y=0.5, visibility=1.0) for _ in range(33)]
    for i, (x, y) in {11: (380, 250), 12: (220, 250), 23: (360, 550), 24: (240, 550)}.items():
        lm[i] = SimpleNamespace(x=x / W, y=y / H, visibility=1.0)
    return SimpleNamespace(landmark=lm)


def _tee():
    img = np.full((H, W, 3), 128, np.uint8)
    mask = np.zeros((H, W), np.uint8)
    img[230:700, 200:400] = (235, 238, 240)          # beyaz tişört
    mask[230:700, 200:400] = 255
    return img, mask


def test_striped_tied_sweater_is_cut():
    img, mask = _tee()
    band = np.zeros((120, 260, 3), np.uint8)
    band[:] = (120, 110, 20)                          # petrol rengi
    band[::12] = (235, 238, 240)                      # beyaz çizgiler (tişört paletine uyar)
    band[1::12] = (235, 238, 240)
    img[520:640, 170:430] = band
    mask[520:640, 170:430] = 255
    cut = foreign_band_rows(img, mask, _pose(), W, H)
    assert cut is not None and 500 <= cut <= 560


def test_plain_tee_not_cut():
    img, mask = _tee()
    assert foreign_band_rows(img, mask, _pose(), W, H) is None


def test_central_print_below_waist_not_cut():
    img, mask = _tee()
    img[540:660, 250:350] = (30, 40, 200)            # karında büyük baskı, kenarlara değmiyor
    assert foreign_band_rows(img, mask, _pose(), W, H) is None
