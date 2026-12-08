"""Trendyol ürün görsellerinden ön / arka / yan seçimi (model gerektirmez).

Gerçek vaka (Trendyol oversize tişört p-839830316, 2026-11-27): 3 görsel = ön (kol kalkık, çanta askısı),
ön (kollar aşağıda), gerçek ARKA. Eski hat |yaw|>40'ı 'yan' saydı: arka fotoğraf atıldı, hafif dönük ön
fotoğraf 'yan' oldu, arka.jpg yerine ön fotoğraf kopyalandı ve ön baskı sırta basıldı.
"""
import numpy as np

from vton.scraper.pipeline import pick_tryon_views
from vton.scraper.view_classifier import ViewResult, classify_landmarks


def _front(raised_arm: bool = False) -> np.ndarray:
    lm = np.zeros((33, 4), np.float32)
    lm[:, 3] = 0.9
    lm[11, :2], lm[12, :2] = (0.66, 0.33), (0.37, 0.33)          # sol omuz görüntünün sağında → ön
    lm[23, :2], lm[24, :2] = (0.62, 0.68), (0.41, 0.68)
    lm[13, :2], lm[15, :2] = (0.72, 0.56), (0.73, 0.77)          # sol kol aşağıda
    lm[14, :2], lm[16, :2] = (0.28, 0.50), (0.27, 0.65)          # sağ kol aşağıda
    if raised_arm:
        lm[14, :2], lm[16, :2] = (0.25, 0.45), (0.33, 0.37)      # bilek dirsekten yukarıda (çanta askısı tutuyor)
    return lm


def test_raised_arm_front_scores_below_arms_down_front():
    up = classify_landmarks(_front(raised_arm=True), 1200, 1800)
    down = classify_landmarks(_front(), 1200, 1800)
    assert up.view == down.view == "front"
    assert down.score > up.score


def _vr(view, score=70.0, full=False, sigma=70.0):
    return ViewResult(view, full, score, sigma)


def test_real_back_photo_becomes_back_and_no_fake_side():
    chosen = pick_tryon_views([(0, _vr("front", 55.0)), (1, _vr("front", 70.0)), (2, _vr("back", 45.0))])
    assert chosen["on"] == 1          # kolları aşağıda olan ön → kıyafet kaynağı
    assert chosen["arka"] == 2        # gerçek arka fotoğraf kullanılır
    assert "yan" not in chosen        # gerçek yan fotoğrafı yok → uydurulmaz
    assert chosen["olcu_ref"] in (0, 1)


def test_real_side_photo_is_kept():
    chosen = pick_tryon_views([(0, _vr("front")), (1, _vr("side")), (2, _vr("back"))])
    assert (chosen["on"], chosen["arka"], chosen["yan"]) == (0, 2, 1)


def test_flat_lay_is_garment_source_but_model_back_kept_without_flat_back():
    chosen = pick_tryon_views([(0, _vr("front")), (1, _vr("back")), (2, _vr("flat_lay", 98.0, sigma=3.0))])
    assert chosen["on"] == 2          # düz zemin ön, mankenli önden temiz
    assert chosen["arka"] == 1        # düz zemin arka yok → mankenli arka
    assert chosen["olcu_ref"] == 0    # ölçüm referansı mankenli kalır


def test_no_person_at_all_falls_back_to_first_image():
    chosen = pick_tryon_views([(0, _vr("detail", 40.0, sigma=40.0))])
    assert chosen == {"olcu_ref": 0, "on": 0}
