"""Mankenli ürün fotoğrafından kıyafet tutma noktaları (omuzlar) → TPS (model gerektirmez).

Gerçek vaka (Trendyol p-839830316, 2026-11-27): manken 3/4 dönük, oversize tişört asimetrik dökülüyor; TPS yakayı
kırpılmış kıyafetin tam ortası (gw*0,5), omzu silüetin alt gövde kenarı sanıyordu → kıyafet kullanıcının omzu yerine
boynuna oturdu, render tek omuzlu atlet gibi çıktı. Mankenin gerçek omuz noktaları kıyafetin tutma noktası olmalı.
"""
from types import SimpleNamespace

import numpy as np

from vton.category_router import AsymmetricScaleSpec
from vton.mask_generator import AnatomicalMaskGenerator
from vton.nodes.segmentation import garment_pose_anchors, load_anchors, save_anchors


def _pose(pts, vis=1.0):
    lm = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=vis) for _ in range(33)]
    for i, (x, y) in pts.items():
        lm[i] = SimpleNamespace(x=x, y=y, z=0.0, visibility=vis)
    return SimpleNamespace(landmark=lm)


def test_anchors_are_normalized_to_garment_crop_and_ordered_left_to_right():
    # 1000×1000 foto, kıyafet kırpması x 200..700, y 300..900; kişinin sol omzu görüntünün sağında (ön)
    lm = _pose({11: (0.60, 0.35), 12: (0.30, 0.35)})
    a = garment_pose_anchors(lm, 1000, 1000, (200, 300, 700, 900))
    assert np.allclose(a["shoulders"], [[0.2, 50 / 600], [0.8, 50 / 600]], atol=5e-3)


def test_anchors_rejected_when_shoulders_hidden_or_profile():
    assert garment_pose_anchors(_pose({11: (0.6, 0.35), 12: (0.3, 0.35)}, vis=0.2), 1000, 1000,
                                (200, 300, 700, 900)) is None
    assert garment_pose_anchors(_pose({11: (0.46, 0.35), 12: (0.44, 0.35)}), 1000, 1000,
                                (200, 300, 700, 900)) is None   # yan profil: omuzlar üst üste


def test_anchor_sidecar_roundtrip_and_stale_removal(tmp_path):
    png = str(tmp_path / "g.png")
    save_anchors(png, {"shoulders": [[0.2, 0.1], [0.8, 0.1]]})
    assert load_anchors(png) == {"shoulders": [[0.2, 0.1], [0.8, 0.1]]}
    save_anchors(png, None)                 # yeni kıyafetin noktası yoksa eskisi kalmasın
    assert load_anchors(png) is None


def _spec():
    return AsymmetricScaleSpec(
        canonical_category="upper_body", sub_category="top", scale_x_ratio=1.0, scale_y_ratio=1.0,
        target_width_px=400, target_height_px=500, torso_width_px=300.0, gravity_drop_px=0.0,
        waist_taper_ratio=0.95, hip_flare_ratio=1.0, hem_flare_ratio=1.0, anchor_y_offset_ratio=0.0,
        ansur_2d_width_cm=30.0, ansur_2d_depth_cm=20.0, projected_garment_2d_cm=35.0, effective_ease_cm=5.0,
        fit_type="Oversize / Rahat Kalıp")


def test_tps_uses_model_shoulders_as_garment_anchors():
    user = _pose({11: (0.62, 0.25), 12: (0.38, 0.25), 23: (0.58, 0.55), 24: (0.42, 0.55),
                  25: (0.58, 0.75), 26: (0.42, 0.75), 27: (0.58, 0.95), 28: (0.42, 0.95), 0: (0.5, 0.15)})
    garment = np.zeros((500, 400, 4), np.uint8)
    garment[20:490, 30:390] = 255
    gen = AnatomicalMaskGenerator()
    src0, dst0 = gen.build_tps_control_points(garment, user, (1000, 800), _spec())
    # 3/4 dönük manken: omuzlar kırpmanın %15 ve %55'inde (yaka %35'te, ortada değil)
    anchors = {"shoulders": [[0.15, 0.08], [0.55, 0.08]]}
    src, dst = gen.build_tps_control_points(garment, user, (1000, 800), _spec(), garment_anchors=anchors)
    assert np.isclose(src0[0, 0], 0.50 * 400)                     # eski: yaka kırpmanın tam ortası
    assert np.isclose(src[0, 0], 0.35 * 400)                      # yeni: yaka = mankenin omuzlarının ortası
    # omuz dikişi: mankenin omuz ekleminin dışında, kullanıcıdaki omuz payıyla aynı oranda (simetrik kullanıcı)
    assert src[1, 0] < 0.15 * 400 and src[2, 0] > 0.55 * 400
    assert np.isclose(src[0, 0] - src[1, 0], src[2, 0] - src[0, 0], atol=1.0)
    assert np.allclose(src[3:], src0[3:])                         # kol / gövde kenarı / etek noktaları aynı
    assert np.allclose(dst, dst0)                                 # hedef (kullanıcı/beden) aynı kalır


def test_tps_uses_model_shoulders_on_real_asymmetric_photo_garment():
    """Etek kenarı sola dökülmüş (alt gövde kenarı %8) ama omuzlar %28 / %71: omuz noktası boşluğa düşmemeli."""
    user = _pose({11: (0.62, 0.25), 12: (0.38, 0.25), 23: (0.58, 0.55), 24: (0.42, 0.55),
                  25: (0.58, 0.75), 26: (0.42, 0.75), 27: (0.58, 0.95), 28: (0.42, 0.95), 0: (0.5, 0.15)})
    garment = np.zeros((500, 400, 4), np.uint8)
    garment[20:250, 80:390] = 255      # üst: omuzlar / kollar
    garment[250:490, 30:300] = 255     # alt: sola dökülen gövde
    gen = AnatomicalMaskGenerator()
    src0, _ = gen.build_tps_control_points(garment, user, (1000, 800), _spec())
    src, _ = gen.build_tps_control_points(garment, user, (1000, 800), _spec(),
                                          garment_anchors={"shoulders": [[0.28, 0.08], [0.71, 0.08]]})

    def gap_to_fabric(x, y):   # omuz noktasının o satırdaki en yakın kumaşa uzaklığı (px)
        cols = np.flatnonzero(garment[int(y), :, 3] > 0)
        return float(np.min(np.abs(cols - x)))

    assert gap_to_fabric(*src0[1]) > 40          # eski: sol omuz noktası kumaştan 50 px uzakta boşlukta
    assert gap_to_fabric(*src[1]) <= 0.05 * 400  # yeni: kumaş kenarında (yalnız omuz payı kadar dışarıda)


def test_tps_ignores_anchors_in_side_profile():
    user = _pose({11: (0.52, 0.25), 12: (0.48, 0.25), 23: (0.52, 0.55), 24: (0.48, 0.55),
                  25: (0.52, 0.75), 26: (0.48, 0.75), 27: (0.52, 0.95), 28: (0.48, 0.95), 0: (0.45, 0.15)})
    garment = np.zeros((500, 400, 4), np.uint8)
    garment[20:490, 30:390] = 255
    gen = AnatomicalMaskGenerator()
    a, _ = gen.build_tps_control_points(garment, user, (1000, 800), _spec(), is_side_profile=True)
    b, _ = gen.build_tps_control_points(garment, user, (1000, 800), _spec(), is_side_profile=True,
                                        garment_anchors={"shoulders": [[0.15, 0.08], [0.55, 0.08]]})
    assert np.allclose(a, b)


def test_anchors_include_hips_and_knees_for_length_transfer():
    lm = _pose({11: (0.60, 0.20), 12: (0.30, 0.20), 23: (0.55, 0.50), 24: (0.35, 0.50),
                25: (0.55, 0.75), 26: (0.35, 0.75)})
    a = garment_pose_anchors(lm, 1000, 1000, (200, 450, 700, 650))     # şort kırpması: y 450..650
    assert np.isclose(a["hip_y"], 50 / 201, atol=1e-3)                 # kırpmaya göre normalize
    assert np.isclose(a["knee_y"], 300 / 201, atol=1e-3)


def test_hem_from_model_landmarks_maps_shorts_length_to_user():
    from vton.hd_mask import hem_y_from_anchors

    anchors = {"hip_y": 0.2, "knee_y": 1.6}                 # kıyafet altı (1,0) kalça–diz arasının %57'sinde
    user = _pose({23: (0.55, 0.50), 24: (0.45, 0.50), 25: (0.55, 0.80), 26: (0.45, 0.80)})
    y = hem_y_from_anchors(anchors, user, 1000, 1000)
    assert np.isclose(y, 500 + (0.8 / 1.4) * 300, atol=1.0)  # kullanıcının uyluk ortası
    assert hem_y_from_anchors({}, user, 1000, 1000) is None


def test_no_length_when_garment_runs_out_of_frame():
    lm = _pose({11: (0.60, 0.20), 12: (0.30, 0.20), 23: (0.55, 0.50), 24: (0.35, 0.50),
                25: (0.55, 0.75), 26: (0.35, 0.75)})
    a = garment_pose_anchors(lm, 1000, 1000, (200, 450, 700, 999))     # paça kadrajın altından taşıyor
    assert a is None or "hip_y" not in a


def _arm_seg(upper_cover, fore_cover):
    """Manken: omuz (300,200)/(500,200), dirsek (280,350)/(520,350), bilek (270,500)/(530,500)."""
    seg = np.zeros((700, 800), np.uint8)
    seg[200:520, 320:480] = 4
    for x0, x1 in ((250, 320), (480, 550)):
        seg[200:500, x0:x1] = 14
        seg[200:350, x0:x1] = 4 if upper_cover else 14
        seg[350:500, x0:x1] = 4 if fore_cover else 14
    return seg


ARM_POSE = {11: (500 / 800, 200 / 700), 12: (300 / 800, 200 / 700), 13: (520 / 800, 350 / 700),
            14: (280 / 800, 350 / 700), 15: (530 / 800, 500 / 700), 16: (270 / 800, 500 / 700),
            23: (0.55, 0.75), 24: (0.45, 0.75)}


def test_sleeve_class_from_model_photo():
    from vton.nodes.segmentation import sleeve_class

    lm = _pose(ARM_POSE)
    assert sleeve_class(_arm_seg(False, False), lm, 800, 700) == "none"
    assert sleeve_class(_arm_seg(True, False), lm, 800, 700) == "short"
    assert sleeve_class(_arm_seg(True, True), lm, 800, 700) == "long"


def test_hem_is_capped_near_ankle_for_odd_model_poses():
    """Bacağını kaldırmış mankende kalça–diz oranı şişti → tulum paçası görüntünün altına taştı."""
    from vton.hd_mask import hem_y_from_anchors

    user = _pose({23: (0.55, 0.50), 24: (0.45, 0.50), 25: (0.55, 0.70), 26: (0.45, 0.70),
                  27: (0.55, 0.90), 28: (0.45, 0.90)})
    y = hem_y_from_anchors({"hip_y": 0.355, "knee_y": 0.536}, user, 1000, 1000)
    assert y <= 900 + 0.15 * 200 + 1
