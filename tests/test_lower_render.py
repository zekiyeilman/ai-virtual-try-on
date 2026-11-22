"""Alt giyim yerel render'ı: kıyafetin kendi bacak biçimi, gerçek doku kapısı ve bel bandı temizliği."""
import numpy as np

from vton.mask_generator import AnatomicalMaskGenerator as A


def _pants_alpha(gh=600, gw=300, waist=200, hem_leg=None, thigh_leg=110, crotch=0.30, gap_dark=False):
    """Düz serili pantolon maskesi: bel → ağ arası tek parça, altında iki bacak (uyluk → paça doğrusal)."""
    hem_leg = hem_leg or thigh_leg
    a = np.zeros((gh, gw), bool)
    lum = np.full((gh, gw), 80.0)
    mid = gw // 2
    yc = int(gh * crotch)
    for y in range(gh):  # test verisi kurulumu (görüntü işleme değil)
        if y < yc:
            half = waist / 2 + (thigh_leg - waist / 2) * (y / yc)
            a[y, int(mid - half): int(mid + half)] = True
        else:
            t = (y - yc) / (gh - yc)
            leg = thigh_leg + (hem_leg - thigh_leg) * t
            gap = 2 + 6 * t
            a[y, int(mid - gap - leg): int(mid - gap)] = True
            a[y, int(mid + gap): int(mid + gap + leg)] = True
    if gap_dark:  # segmentasyonun kıyafete kattığı koyu bacak arası şeridi
        y_apex = int(gh * (crotch - 0.10))
        a[y_apex:yc, mid - 3: mid + 4] = True
        lum[y_apex:yc, mid - 3: mid + 4] = 5.0
    return a, lum


def test_wide_leg_keeps_its_flare_and_skinny_tapers():
    wide = A._source_leg_geometry(*_pants_alpha(hem_leg=140))
    skinny = A._source_leg_geometry(*_pants_alpha(hem_leg=60))
    assert wide is not None and skinny is not None
    assert wide["ratio_hem"] > 1.15
    assert skinny["ratio_hem"] < 0.7
    assert abs(wide["crotch_frac"] - 0.30) < 0.03


def test_dark_gap_between_legs_marks_the_real_crotch():
    geo = A._source_leg_geometry(*_pants_alpha(hem_leg=140, gap_dark=True))
    assert geo is not None
    assert abs(geo["crotch_frac"] - 0.20) < 0.04  # koyu şeridin tepesi, maskenin açıldığı 0.30 değil


def test_occluded_waistband_disables_real_texture():
    a, lum = _pants_alpha(hem_leg=140)
    a[: int(a.shape[0] * 0.25), a.shape[1] // 2 - 20:] = False  # üst giysi belin sağ yarısını kapatıyor
    assert A._source_leg_geometry(a, lum) is None


def test_skirt_without_legs_has_no_leg_geometry():
    a = np.zeros((600, 300), bool)
    a[:, 60:240] = True
    assert A._source_leg_geometry(a, np.full(a.shape, 80.0)) is None


def test_old_waistband_above_new_garment_is_filled_with_skin_not_background():
    h, w = 200, 120
    skin = np.array([120.0, 150.0, 200.0])
    user = np.zeros((h, w, 3)) + np.array([220.0, 225.0, 230.0])  # açık renk duvar
    user[40:, 30:90] = skin                                        # karın derisi
    region = np.zeros((h, w), bool)
    region[100:130, 30:90] = True                                  # eski tayt bel bandı
    user[region] = (20.0, 20.0, 20.0)
    seg = np.zeros((h, w), np.uint8)
    seg[40:, 30:90] = 4
    seg[region] = 6
    out = A._extend_skin_down(user, seg, region, skin)
    inside = out[region].mean(axis=0)
    assert np.linalg.norm(inside - skin) < 12.0


def test_idm_letterbox_keeps_aspect_and_round_trips():
    from vton.inference_api import letterbox_to_idm, unletterbox_from_idm

    person = np.zeros((2528, 1696, 3), np.uint8)
    person[1000:1100, 800:900] = 255  # kare işaret: gerilirse dikdörtgene döner
    boxed, box = letterbox_to_idm(person)
    assert boxed.shape[:2] == (1024, 768)
    ys, xs = np.where(boxed[..., 0] > 127)
    assert abs((xs.max() - xs.min()) - (ys.max() - ys.min())) <= 2  # kare kare kalır
    back = unletterbox_from_idm(boxed, box)
    assert abs(back.shape[1] / back.shape[0] - 1696 / 2528) < 0.01
    mask, _ = letterbox_to_idm(np.full((2528, 1696), 255, np.uint8), is_mask=True)
    assert mask[:, 0].max() == 0 and mask[:, -1].max() == 0  # dolgu maskeye girmez


def test_catvton_cloth_has_no_white_belt_after_hole_fill(tmp_path):
    """Kemeri ayrılmış pantolon kesimi: bel bandındaki şeffaf kemer boşluğu ve tam satır boyu şeffaf çizgi
    kumaşla dolar; beyaz zemine konunca beyaz kemer görünmez."""
    import cv2

    from vton.inference_api import fill_garment_holes

    h, w = 400, 240
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[:, 20:220, :3] = (90, 50, 20)  # koyu denim (BGR)
    rgba[:, 20:220, 3] = 255
    rgba[8:30, 40:200, 3] = 0           # kemer boşluğu (iki yanı kumaş)
    rgba[34, 20:220, 3] = 0             # tam satır şeffaf çizgi
    rgba[200:, 115:125, 3] = 0          # bacak arası gerçek boşluk (bant dışında, açık): dolmamalı
    rgba[399, 115:125, 3] = 0
    src = tmp_path / "pants.png"
    cv2.imwrite(str(src), rgba)
    out = cv2.imread(fill_garment_holes(str(src)), cv2.IMREAD_UNCHANGED)
    assert out[8:35, 40:200, 3].min() == 255          # bel boşlukları doldu
    assert out[8:35, 40:200, :3].mean() < 120         # beyaz değil, kumaş renginde
    assert out[300, 118, 3] == 0                      # bacak arası boşluk korunur


def test_robust_waist_line_ignores_belt_loop_holes():
    w = 200
    top = np.full(w, 10.0)
    top[40:60] = 45.0   # kemer köprüsü deliği: ilk kumaş satırı aşağıda
    top[140:160] = 50.0
    line = A._robust_waist_line(top, np.ones(w, bool))
    assert np.max(np.abs(line - 10.0)) < 3.0
