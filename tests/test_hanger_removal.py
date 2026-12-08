"""Düz zemin ürün fotoğrafında ahşap askı silme (model gerektirmez).

Gerçek vaka (Koton bordo tişört koton_4157796, 2026-11-27): bordo kumaşın bir kısmı 'ahşap' ton aralığına
(H 5-35) düştü → üst %25'te yaka ortası silindi, satır sınırı taşınca da ayıklama çöktü (ön görünüş yok).
"""
import numpy as np

from vton.nodes.segmentation import hanger_alpha_cut


def _tee(color_bgr, h=400, w=300, hanger=False):
    img = np.full((h, w, 4), 0, np.uint8)
    img[60:380, 40:260, :3] = color_bgr
    img[60:380, 40:260, 3] = 255
    if hanger:
        img[30:60, 60:240, :3] = (60, 120, 170)       # açık kahve ahşap (BGR)
        img[30:60, 60:240, 3] = 255
    return img


def test_real_wooden_hanger_is_removed_from_white_tee():
    img = _tee((235, 235, 235), hanger=True)
    cut = hanger_alpha_cut(img)
    assert cut[35:55, 80:220].all()          # askı silinir
    assert not cut[150:300].any()            # gövde dokunulmaz


def test_wood_coloured_garment_is_not_cut():
    for color in ((40, 30, 140), (40, 90, 160), (30, 140, 200)):   # bordo, kiremit, hardal (BGR)
        img = _tee(color, h=452)               # 452: üst %25 = 113 satır, eski kodda satır taşması
        assert not hanger_alpha_cut(img).any()


def test_dark_garment_noise_is_not_a_hanger():
    """Koyu antrasit elbisede ~80 çok koyu 'kahve' gürültü pikseli askı sanıldı → sırtta kare delik açıldı."""
    img = _tee((40, 40, 42))
    rng = np.random.default_rng(0)
    ys, xs = rng.integers(60, 110, 80), rng.integers(40, 260, 80)
    img[ys, xs, :3] = (18, 26, 34)             # koyu kahvemsi gürültü (V≈34)
    assert not hanger_alpha_cut(img).any()


def test_dark_brown_lace_highlights_are_not_a_hanger():
    """Gerçek vaka (3483236 koyu kahve dantel etek, 2026-12-01): piksellerin çoğu çok koyu (V<60) olduğu için
    gövde 'ahşap tonlu' sayılmadı; dantelin kahve parlaklıkları askı sanıldı → bel ortasından dikdörtgen kesildi,
    sonuçta belde bulanık yama çıktı."""
    img = _tee((25, 30, 45))                     # çok koyu kahve zemin (V≈45)
    rng = np.random.default_rng(1)
    hl = rng.random((320, 220)) < 0.15           # dantel parlaklıkları her yerde (gövdenin %15i)
    body = img[60:380, 40:260]
    body[hl, :3] = (50, 75, 110)                 # kahve parlaklık (H≈15, V≈110)
    assert not hanger_alpha_cut(img).any()
