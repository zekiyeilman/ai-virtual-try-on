"""HD (IDM-VTON) kıyafet açıklaması ve yan görünüş baskı temizliği (sentetik, model yüklemez)."""
import cv2
import numpy as np

from vton.inference_api import (
    build_category_diffusion_prompt,
    garment_base_lab,
    garment_color_name,
    garment_has_print,
    strip_garment_print,
)

UPPER = "Üst Giyim (Tişört / Gömlek / Kazak / Ceket)"


def _tee(color_bgr, with_print: bool):
    img = np.full((300, 240, 3), 255, np.uint8)
    fabric = np.zeros((300, 240), bool)
    fabric[20:290, 20:220] = True
    img[fabric] = color_bgr
    if with_print:
        cv2.putText(img, "OPEN", (55, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (200, 225, 235), 5)
    return img, fabric


def test_color_name_follows_garment_not_fixed_dark_grey():
    for bgr, expected in (((45, 43, 44), "charcoal dark grey"), ((245, 245, 245), "white"),
                          ((40, 40, 190), "red"), ((90, 40, 20), "navy blue")):
        img, fab = _tee(bgr, False)
        assert garment_color_name(garment_base_lab(img, fab)) == expected


def test_print_detection_and_prompt():
    plain, fab = _tee((245, 245, 245), False)
    printed, _ = _tee((45, 43, 44), True)
    assert not garment_has_print(plain, fab)
    assert garment_has_print(printed, fab)
    p = build_category_diffusion_prompt(UPPER, "Regular", False, True, "white", False)
    assert "white" in p and "dark grey" not in p and "back view" in p
    assert "print" not in build_category_diffusion_prompt(UPPER, "Regular", True, False, "red", True)


def test_zerogpu_quota_message_parsed():
    from vton.inference_api import hf_quota_wait_seconds

    msg = ("You have exceeded your free ZeroGPU quota (60s requested vs. 82s left). Try again in 21:51:46. "
           "Subscribe to Hugging Face PRO")
    assert hf_quota_wait_seconds(msg) == 21 * 3600 + 51 * 60 + 46
    assert hf_quota_wait_seconds("Try again in 0:05:00") == 300
    assert hf_quota_wait_seconds("Connection reset") is None


def test_strip_print_leaves_plain_fabric():
    img, fab = _tee((45, 43, 44), True)
    out = strip_garment_print(img, fab)
    inner = cv2.erode(fab.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert np.abs(out[inner].astype(int) - np.array([45, 43, 44])).max() < 25
