"""CatVTON maskesi (model gerektirmez).

Gerçek vaka (Koton oversize tişört, 2026-11-27): CatVTON'a yerel çizimin birebir silüeti verildi; düz zemin
kalıbının omuz köşeleri omuz çizgisinin üstüne sivri taştı, kollar yatay kanat gibi kaldı → CatVTON maskeyi
tamamen doldurduğu için karton gibi tişört çizdi.
"""
from types import SimpleNamespace

import cv2
import numpy as np

from vton.hd_mask import catvton_upper_mask


def _lm(pts, w, h):
    lm = [SimpleNamespace(x=0.5, y=0.5, visibility=1.0) for _ in range(33)]
    for i, (x, y) in pts.items():
        lm[i] = SimpleNamespace(x=x / w, y=y / h, visibility=1.0)
    return SimpleNamespace(landmark=lm)


H, W = 1000, 600
POSE = _lm({11: (380, 250), 12: (220, 250), 23: (360, 550), 24: (240, 550),
            13: (400, 400), 14: (200, 400), 15: (405, 540), 16: (195, 540)}, W, H)


def _seg():
    seg = np.zeros((H, W), np.uint8)
    seg[120:240, 260:340] = 11          # yüz / boyun
    seg[240:560, 220:380] = 4           # eski tişört (crop)
    seg[430:460, 220:380] = 11          # açık göbek: SegFormer gövde derisini de 'yüz' (11) etiketler
    seg[250:560, 180:220] = 14          # sağ kol (omuzdan bileğe)
    seg[250:560, 380:420] = 15          # sol kol
    seg[520:570, 180:220] = 14          # el
    return seg


def test_spikes_above_shoulders_are_removed_and_body_covered():
    seg = _seg()
    synth = np.zeros((H, W), np.uint8)
    synth[245:600, 170:430] = 255       # yeni (bol) tişört
    synth[150:245, 170:200] = 255       # omuz üstüne sivri köşe (kalıp hatası)
    m = catvton_upper_mask(seg, synth, POSE, W, H)
    assert not m[150:220, 170:200].any()            # sivri köşe yok
    assert m[300:540, 230:370].all()                # gövde (açık göbek dahil) maskede
    assert m[280:380, 185:215].all()                # üst kol (dirsek üstü) maskede: kol doğal çizilsin
    assert not m[130:220, 270:330].any()            # yüz korunur (kıyafete bitişik boyun şeridi hariç)
    assert not m[525:565, 185:215].any()            # el korunur
    assert m[560:595, 200:400].any()                # bol tişörtün eteği (eski tişörtten uzun) maskede


def test_flat_lay_sleeve_wings_far_from_body_are_dropped():
    seg = _seg()
    synth = np.zeros((H, W), np.uint8)
    synth[245:600, 210:390] = 255       # gövde
    synth[250:330, 40:210] = 255        # düz zemin kalıbından yatay açılmış kol 'kanadı' (koldan 140 px uzakta)
    m = catvton_upper_mask(seg, synth, POSE, W, H)
    assert not m[260:320, 40:100].any()             # kanadın uç kısmı yok
    assert m[260:320, 165:215].all()                # kolun çevresi (bol kol payı) maskede


def test_old_garment_neck_band_labelled_as_skin_is_repainted():
    """Eski atletin boyun bandı 'yüz' etiketli kaldı → temiz görüntüde siyah şerit, CatVTON siyah yaka çizdi."""
    seg = _seg()
    seg[226:240, 260:340] = 11           # eski kıyafetin boyun bandı (yanlış 'yüz' etiketi), tişörtün hemen üstü
    synth = np.zeros((H, W), np.uint8)
    synth[245:600, 210:390] = 255
    m = catvton_upper_mask(seg, synth, POSE, W, H)
    assert m[230:240, 270:330].all()                # eski kıyafete bitişik bant maskede
    assert not m[130:200, 270:330].any()            # yüzün kendisi korunur


def _a_line_dress(gh=500, gw=300):
    """Düz zemin A-kesim elbise alfası: üstte 120 px gövde, etekte 280 px'e açılır."""
    a = np.zeros((gh, gw), np.uint8)
    rows = np.arange(gh)
    half = np.where(rows < 200, 60, 60 + (rows - 200) * (80 / 300)).astype(int)
    xs = np.arange(gw)[None, :]
    a[(np.abs(xs - gw // 2) <= half[:, None])] = 255
    return a


def test_dress_mask_keeps_a_line_flare_and_length():
    from vton.hd_mask import catvton_dress_mask

    seg = _seg()
    seg[560:900, 230:290] = 12          # bacaklar
    seg[560:900, 310:370] = 13
    synth = np.zeros((H, W), np.uint8)
    synth[230:820, 210:390] = 255       # yerel motorun dikdörtgen elbise silüeti (boy: 820)
    m = catvton_dress_mask(seg, synth, _a_line_dress(), POSE, W, H)
    rows = lambda y: np.flatnonzero(m[y])  # noqa: E731
    w_waist, w_hem = np.ptp(rows(500)), np.ptp(rows(800))
    assert w_hem > w_waist * 1.3                    # etek açılır (A-kesim), dikdörtgen değil
    assert not m[840:].any()                        # boy: yerel silüetin eteğinde biter
    assert not m[130:220, 270:330].any()            # yüz korunur
    assert m[300:540, 230:370].all()                # gövde maskede


def test_skirt_mask_follows_product_flare_and_keeps_arms_and_top():
    from vton.hd_mask import catvton_skirt_mask

    seg = _seg()
    seg[560:900, 230:290] = 6           # tayt (bacaklar)
    seg[560:900, 310:370] = 6
    synth = np.zeros((H, W), np.uint8)
    synth[540:780, 220:380] = 255       # yerel motorun etek silüeti (bel 540, boy 780)
    skirt = np.zeros((400, 300), np.uint8)
    rows = np.arange(400)
    half = (80 + rows * 0.15).astype(int)                  # A-kesim
    skirt[np.abs(np.arange(300)[None, :] - 150) <= half[:, None]] = 255
    m = catvton_skirt_mask(seg, synth, skirt, POSE, W, H)
    assert np.ptp(np.flatnonzero(m[770])) > 1.15 * np.ptp(np.flatnonzero(m[560]))   # etek açılır
    assert not m[:520].any()                        # üst giyim / gövde dokunulmaz
    assert not m[800:].any()                        # eteğin altı (bacaklar) dokunulmaz
    assert not m[525:565, 185:215].any()            # el korunur


def test_side_view_shoulder_top_skin_is_not_protected_as_face():
    """Yan duruşta omzun üstü 'yüz' etiketli ve omuz noktasının üstünde: korunursa omuz açık (dekolte) çiziliyor."""
    pose = _lm({11: (310, 300), 12: (295, 305), 23: (305, 600), 24: (295, 600), 13: (330, 430), 14: (320, 430),
                15: (330, 560), 16: (320, 560), 0: (250, 160), 9: (255, 200), 10: (262, 200)}, W, H)
    seg = np.zeros((H, W), np.uint8)
    seg[120:300, 230:310] = 11          # baş + boyun (ağız hizasında x 230-310)
    seg[262:330, 310:390] = 11          # omzun üst yüzeyi (boynun arkası): atletin yanında, omuz noktası hizasında
    seg[300:600, 250:320] = 4           # eski dar atlet
    seg[330:600, 320:380] = 4
    seg[262:560, 390:420] = 15          # üst kol omzun üstüne kadar (yan duruş)
    synth = np.zeros((H, W), np.uint8)
    synth[290:640, 240:390] = 255
    m = catvton_upper_mask(seg, synth, pose, W, H)
    assert m[266:276, 378:390].all()                # omuz noktasının üstündeki omuz derisi maskede (omuz kapanır)
    assert not m[130:220, 240:300].any()            # yüz korunur


def test_dress_mask_covers_old_leggings_at_hips():
    """Elbise kalçada vücuttan dar kalınca yanlarda tayt dilimi göründü (CatVTON kenara kırmızı şerit çizdi)."""
    from vton.hd_mask import catvton_dress_mask

    seg = _seg()
    seg[560:900, 200:400] = 6           # geniş kalçalı tayt
    synth = np.zeros((H, W), np.uint8)
    synth[230:820, 210:390] = 255
    narrow = np.zeros((500, 300), np.uint8)
    narrow[:, 110:190] = 255            # dar (düz) elbise kalıbı
    m = catvton_dress_mask(seg, synth, narrow, POSE, W, H)
    assert m[600:800, 205:395].all()                # elbise boyunca tayt maskede (kalıp dar olsa da)
    assert not m[860:].any()                        # eteğin altı korunur


def test_pants_mask_covers_old_lower_garment_keeps_top_and_hands():
    from vton.hd_mask import catvton_pants_mask

    seg = _seg()
    seg[540:960, 225:295] = 6           # eski tayt
    seg[540:960, 305:375] = 6
    synth = np.zeros((H, W), np.uint8)
    synth[530:950, 215:300] = 255       # yeni (bol) pantolon bacakları
    synth[530:950, 300:385] = 255
    synth[530:950, 40:120] = 255        # vücuttan uzak hatalı parça
    m = catvton_pants_mask(seg, synth, POSE, W, H)
    assert m[560:940, 235:285].all() and m[560:940, 315:365].all()   # bacaklar maskede
    assert m[600:900, 215:225].all()                                  # bol paça payı maskede
    assert not m[300:500].any()                                       # üst giyim dokunulmaz
    assert not m[560:900, 40:120].any()                               # uzak parça yok
    assert not m[525:565, 185:215].any()                              # el korunur


def test_side_view_forearm_in_front_of_torso_does_not_split_mask():
    """Yan duruşta ön kol gövdenin önünde: korunursa maske ikiye bölünüyor, CatVTON göğüste çapraz yarık çiziyor."""
    pose = _lm({11: (310, 300), 12: (295, 305), 23: (305, 600), 24: (295, 600), 13: (320, 430), 14: (318, 430),
                15: (330, 600), 16: (328, 600), 0: (250, 160), 9: (255, 200), 10: (262, 200)}, W, H)
    seg = np.zeros((H, W), np.uint8)
    seg[120:290, 240:300] = 11
    seg[300:600, 240:370] = 4           # eski üst giyim
    seg[300:620, 300:330] = 15          # kol gövdenin önünde (yan duruş)
    synth = np.zeros((H, W), np.uint8)
    synth[290:660, 230:380] = 255
    m = catvton_upper_mask(seg, synth, pose, W, H)
    assert m[460:560, 300:330].all()                # ön kol (gövdenin önü) maskede: kıyafet bölünmez
    assert not m[590:612, 310:325].any()            # el korunur


def test_long_sleeve_detection_from_product_name():
    from vton.hd_mask import is_long_sleeve

    for name in ("Pamuklu Regular Fıt Kalın Kumaş Sweatshirt", "Standart Fit Basic Triko Kazak", "Dik Yaka Tweed Ceket",
                 "Oversize Geniş Kalıp Uzun Kollu Gömlek", "Kapüşonlu Hırka", "Şişme Mont", "Blazer Ceket"):
        assert is_long_sleeve(name), name
    for name in ("Pamuklu Kısa Kollu Bisiklet Yaka Oversize Basic Tişört", "Kolsuz Bluz", "Fitted Dokulu Kısa Kollu Gömlek",
                 "Kısa Kollu Sweatshirt", "Kolsuz Triko Kazak"):
        assert not is_long_sleeve(name), name


def test_short_sleeve_dress_keeps_forearm_above_hip_out_of_mask():
    """Arka görünüşte kısa kollu elbise 3/4 kollu çizildi: dirsek–kalça arası ön kol maskedeydi."""
    from vton.hd_mask import catvton_dress_mask

    seg = _seg()
    seg[560:900, 230:370] = 6
    synth = np.zeros((H, W), np.uint8)
    synth[230:820, 210:390] = 255
    m = catvton_dress_mask(seg, synth, _a_line_dress(), POSE, W, H)
    assert not m[430:500, 185:215].any()            # dirsek–kalça arası ön kol: kol hizası, kısa kol çizilsin
    m_long = catvton_dress_mask(seg, synth, _a_line_dress(), POSE, W, H, long_sleeve=True)
    assert m_long[430:500, 185:215].all()           # uzun kollu elbisede ön kol maskede


def test_long_sleeve_protects_only_the_hand_not_the_wrist():
    """Uzun kolda bilek çevresi büyük daireyle korununca manşet ile el arasında çıplak bilek kaldı (kopuk el)."""
    pose = _lm({11: (380, 250), 12: (220, 250), 23: (360, 550), 24: (240, 550), 13: (400, 400), 14: (200, 400),
                15: (405, 540), 16: (195, 540), 17: (400, 585), 19: (408, 590), 21: (412, 570),
                18: (200, 585), 20: (192, 590), 22: (188, 570)}, W, H)
    seg = _seg()
    seg[520:600, 180:220] = 14          # bilek + el
    synth = np.zeros((H, W), np.uint8)
    synth[245:600, 170:430] = 255
    m = catvton_upper_mask(seg, synth, pose, W, H, long_sleeve=True)
    assert m[505:530, 185:215].all()                # bilek (elin üstü) maskede: manşet bileğe kadar çizilir
    assert not m[575:595, 185:210].any()            # el korunur


def test_catvton_person_uses_clean_plate_only_on_old_garment():
    """Temiz görüntü maskenin her yerinde kullanılınca silinen tayt ten rengi kaldı → CatVTON çıplak bacak çizdi."""
    from vton.hd_mask import catvton_person

    seg = _seg()
    seg[560:900, 230:370] = 6                       # tayt
    user = np.full((H, W, 3), 50, np.uint8)
    plate = np.full((H, W, 3), 200, np.uint8)       # silinmiş (ten/arka plan dolgusu)
    sent = np.zeros((H, W), np.uint8)
    sent[230:700, 160:440] = 255
    p = catvton_person(user, plate, sent, seg, "upper_body")
    assert (p[300:420, 240:360] == 200).all()       # eski üst giyim: temiz görüntü
    assert (p[600:690, 240:360] == 50).all()        # tayt (maskede ama eski üst giyim değil): orijinal
    assert (p[800:900] == 50).all()                 # maske dışı: orijinal


def test_pants_mask_is_cut_at_hem_for_shorts():
    from vton.hd_mask import catvton_pants_mask

    seg = _seg()
    seg[540:960, 225:375] = 6
    synth = np.zeros((H, W), np.uint8)
    synth[530:950, 215:385] = 255
    m = catvton_pants_mask(seg, synth, POSE, W, H, hem_y=700)
    assert m[560:690, 240:360].all()
    assert not m[720:].any()


TABLE = {"S": {"Önden uzunluk": 127.0, "Kol uzunluğu": 59.5}, "M": {"Önden uzunluk": 128.0, "Kol uzunluğu": 60.0}}


def test_dress_hem_from_size_table_length():
    """Maxi elbise (127 cm) yerel tahminle midi çiziliyordu: boy ürün tablosundan, kullanıcının cm/px ölçeğiyle."""
    from vton.hd_mask import hem_y_from_table

    # omuz y=250, kalça y=550 → gövde 300 px; ölçek 0.2 cm/px; yaka (HPS) ≈ 250 - 0.08·300 = 226
    y = hem_y_from_table(TABLE, "M", "full_body", POSE, W, H, cm_per_px=0.2)
    assert np.isclose(y, 226 + 128.0 / 0.2, atol=2)
    assert hem_y_from_table(TABLE, "M", "lower_body_pants", POSE, W, H, 0.2) is None   # pantolonda güvenilmez
    assert hem_y_from_table({}, "M", "full_body", POSE, W, H, 0.2) is None
    assert hem_y_from_table(TABLE, "M", "lower_body_skirt", POSE, W, H, 0.2, waist_y=500) == 500 + 128.0 / 0.2


def test_long_sleeve_from_size_table():
    from vton.hd_mask import is_long_sleeve

    assert is_long_sleeve("Polo Yaka A Kesim Maxi Elbise", TABLE, "M")
    assert not is_long_sleeve("Basic Tişört", {"M": {"Kol uzunluğu": 22.0}}, "M")


def test_sleeveless_mask_keeps_upper_arms_out():
    seg = _seg()
    synth = np.zeros((H, W), np.uint8)
    synth[245:600, 170:430] = 255
    m = catvton_upper_mask(seg, synth, POSE, W, H, sleeve="none")
    assert not m[280:380, 185:210].any()            # kolsuz: üst kol korunur (model kol çizmesin)
    assert m[300:540, 230:370].all()


def test_jumpsuit_mask_covers_torso_and_both_legs_to_hem():
    from vton.hd_mask import catvton_jumpsuit_mask

    seg = _seg()
    seg[560:960, 225:295] = 6
    seg[560:960, 305:375] = 6
    synth = np.zeros((H, W), np.uint8)
    synth[230:900, 210:390] = 255
    m = catvton_jumpsuit_mask(seg, synth, POSE, W, H, sleeve="none", hem_y=930)
    assert m[300:540, 230:370].all()                # üst gövde
    assert m[600:920, 235:285].all() and m[600:920, 315:365].all()   # iki bacak
    assert not m[945:].any()                        # paça altı


def test_long_sleeve_keeps_gap_between_arm_and_torso():
    """Uzun kolda kol–gövde arası arka plan maskeye dolunca CatVTON pelerin gibi tek parça çizdi."""
    seg = _seg()
    seg[250:600, 140:180] = 14          # sağ kol gövdeden 40 px ayrık
    seg[250:600, 180:220] = 0           # kol–gövde boşluğu (arka plan)
    seg[250:600, 420:460] = 15
    seg[250:600, 380:420] = 0
    synth = np.zeros((H, W), np.uint8)
    synth[245:600, 130:470] = 255       # yerel silüet kolları ve boşluğu kapsıyor
    m = catvton_upper_mask(seg, synth, POSE, W, H, long_sleeve=True)
    assert not m[420:520, 193:206].any()            # koltuk altının altında boşluk açık kalır
    assert m[420:500, 150:170].all()                # kol (uzun kol çizilecek) maskede
    assert m[300:540, 230:370].all()                # gövde maskede


def test_jumpsuit_keeps_legs_separate_below_crotch():
    """Tulum alt kısmı yerel silüetle tek blok oldu → CatVTON etek çizdi."""
    from vton.hd_mask import catvton_jumpsuit_mask

    seg = _seg()
    seg[560:960, 225:285] = 6
    seg[560:960, 315:375] = 6           # bacaklar arası 30 px boşluk
    synth = np.zeros((H, W), np.uint8)
    synth[230:950, 200:400] = 255       # elbise gibi tek blok
    m = catvton_jumpsuit_mask(seg, synth, POSE, W, H, sleeve="none", hem_y=940)
    assert not m[780:930, 297:303].any()            # dizden aşağı bacaklar ayrı
    assert m[600:920, 235:275].all() and m[600:920, 325:365].all()


def test_long_sleeve_dress_keeps_a_line_skirt():
    """Uzun kollu maxi elbisede kol–gövde boşluğu oyma kuralı A-kesim eteği de oydu → bluz + pantolon çizildi."""
    from vton.hd_mask import catvton_dress_mask

    seg = _seg()
    seg[560:900, 230:290] = 12
    seg[560:900, 310:370] = 13
    synth = np.zeros((H, W), np.uint8)
    synth[230:820, 210:390] = 255
    m = catvton_dress_mask(seg, synth, _a_line_dress(), POSE, W, H, long_sleeve=True)
    assert np.ptp(np.flatnonzero(m[800])) > np.ptp(np.flatnonzero(m[500])) * 1.3   # etek açılır
    assert m[700:800, 295:305].all()                                                  # bacak arası etek


def test_long_sleeve_forearm_margin_does_not_spill_onto_leggings():
    """Yan duruş, uzun kol: ön kol çevresi geniş paylı maskelenince kalçadaki tayta gri parça çizildi."""
    pose = _lm({11: (310, 300), 12: (295, 305), 23: (305, 600), 24: (295, 600), 13: (320, 430), 14: (318, 430),
                15: (330, 640), 16: (328, 640), 0: (250, 160), 9: (255, 200), 10: (262, 200)}, W, H)
    seg = np.zeros((H, W), np.uint8)
    seg[120:290, 240:300] = 11
    seg[300:600, 240:370] = 4           # eski üst giyim kalçada biter
    seg[600:900, 240:370] = 6           # tayt
    seg[300:660, 310:340] = 15          # kol gövdenin önünde, el kalçanın altında
    synth = np.zeros((H, W), np.uint8)
    synth[290:610, 230:380] = 255
    m = catvton_upper_mask(seg, synth, pose, W, H, long_sleeve=True)
    assert not m[622:640, 282:296].any()            # elin yanındaki tayt (kıyafet dışı) maskede değil
    assert m[560:600, 312:338].all()                # ön kolun kendisi (uzun kol) maskede


def test_sleeveless_does_not_punch_holes_where_back_skin_is_labelled_arm():
    """SegFormer sırt derisini 'kol' etiketledi; kolsuz modda tüm kollar korununca sırtta delik/leke çizildi."""
    seg = _seg()
    seg[280:340, 240:280] = 14          # sırtta yanlış 'kol' etiketi (omuzlar arası)
    synth = np.zeros((H, W), np.uint8)
    synth[245:600, 210:390] = 255
    m = catvton_upper_mask(seg, synth, POSE, W, H, sleeve="none")
    assert m[285:335, 245:275].all()                # omuzlar arası: kıyafet
    assert not m[300:380, 185:210].any()            # gerçek kol (omuz dışı) korunur


def test_no_mask_ring_around_protected_hand():
    """Kol etiketi eli de içerir; el dahil kol genişletilip sonra el korununca elin çevresinde halka kaldı
    (CatVTON taytın üzerine gri hare çizdi)."""
    pose = _lm({11: (310, 300), 12: (295, 305), 23: (305, 600), 24: (295, 600), 13: (320, 430), 14: (318, 430),
                15: (325, 600), 16: (323, 600), 17: (322, 650), 19: (328, 655), 21: (334, 635),
                18: (320, 650), 20: (326, 655), 22: (332, 635), 0: (250, 160), 9: (255, 200), 10: (262, 200)}, W, H)
    seg = np.zeros((H, W), np.uint8)
    seg[120:290, 240:300] = 11
    seg[300:560, 240:370] = 4
    seg[560:900, 240:370] = 6
    seg[300:680, 310:340] = 15          # kol + el (el 600-680)
    synth = np.zeros((H, W), np.uint8)
    synth[290:570, 230:380] = 255
    m = catvton_upper_mask(seg, synth, pose, W, H, long_sleeve=True)
    assert not m[650:700, 295:309].any() and not m[650:700, 341:355].any()   # elin yanları (tayt) maskede değil


def test_tiny_arm_torso_gaps_are_not_carved():
    """Bol gömlekte kol–gövde arası küçük arka plan adacıkları oyulunca sırtta açık noktalar kaldı."""
    seg = _seg()
    seg[250:600, 140:180] = 14          # kol gövdeden ayrık
    seg[250:600, 180:220] = 14          # ...ama kol–gövde arası yalnız küçük bir adacıkta açık
    seg[440:470, 180:222] = 0
    synth = np.zeros((H, W), np.uint8)
    synth[245:600, 130:430] = 255
    m = catvton_upper_mask(seg, synth, POSE, W, H, long_sleeve=True)
    assert m[445:465, 192:208].all()


def test_long_sleeve_drops_flat_lay_wings_beyond_arms():
    """Arka görünüş, uzun kol: düz zemin kalıbının yatay kolları omuzda kolun dışına taştı → kabarık kısa kol."""
    seg = _seg()
    synth = np.zeros((H, W), np.uint8)
    synth[245:600, 170:430] = 255
    synth[255:290, 120:170] = 255        # omuz hizasında kolun (180-220) dışına taşan kanatçık
    m = catvton_upper_mask(seg, synth, POSE, W, H, long_sleeve=True)
    assert not m[260:285, 120:160].any()
    assert m[300:500, 185:215].all()      # kolun kendisi (uzun kol) maskede


def test_color_match_does_not_amplify_faint_blotches():
    """Ürün fotoğrafı kıvrımlı/yüksek kontrastlıysa renk eşleme HD'deki hafif lekeleri 1,6 kata kadar büyütüyordu."""
    from vton.inference_api import match_garment_color

    hd = np.full((200, 200, 3), (200, 170, 190), np.uint8)
    hd[50:100, 50:100] = (192, 162, 182)            # hafif leke (ΔL ≈ 3)
    seg = np.zeros((200, 200), np.uint8)
    seg[10:190, 10:190] = 7
    g = np.zeros((200, 200, 4), np.uint8)
    rng = np.random.default_rng(0)
    g[..., :3] = np.clip(rng.normal((200, 170, 190), 25, (200, 200, 3)), 0, 255).astype(np.uint8)   # kıvrımlı ürün
    g[..., 3] = 255
    out = match_garment_color(hd, g, seg, labels=(7,))
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(float)
    lab0 = cv2.cvtColor(hd, cv2.COLOR_BGR2LAB).astype(float)
    d_out = lab[60:90, 60:90, 0].mean() - lab[120:180, 120:180, 0].mean()
    d_in = lab0[60:90, 60:90, 0].mean() - lab0[120:180, 120:180, 0].mean()
    assert abs(d_out) <= abs(d_in) * 1.15 + 0.5


def test_table_hem_is_view_independent_with_user_height():
    """Arka fotoğrafta cm/px ölçeği farklı çıkınca elbise boyu görünüşler arasında değişti (arkada bilek altı)."""
    from vton.hd_mask import hem_y_from_table

    front = _lm({11: (380, 250), 12: (220, 250), 23: (360, 550), 24: (240, 550), 25: (360, 750), 26: (240, 750),
                 27: (360, 950), 28: (240, 950)}, W, H)
    y1 = hem_y_from_table(TABLE, "M", "full_body", front, W, H, cm_per_px=0.20, user_height_cm=164)
    y2 = hem_y_from_table(TABLE, "M", "full_body", front, W, H, cm_per_px=0.15, user_height_cm=164)
    assert abs(y1 - y2) < 1                          # ölçek tahmini boyu değiştirmez
    assert 900 < y1 <= 980                           # 128 cm elbise 164 cm kullanıcıda bilek hizası


def test_wide_leg_flare_widens_outward_keeps_gap():
    from vton.hd_mask import flare_legs

    legs = np.zeros((H, W), bool)
    legs[560:950, 230:285] = True
    legs[560:950, 315:370] = True
    out = flare_legs(legs, POSE, W, H, flare_frac=0.25)
    w_top = np.ptp(np.flatnonzero(out[600]))
    w_hem = np.ptp(np.flatnonzero(out[940]))
    assert w_hem > w_top + 100                       # paçaya doğru açılır
    assert not out[900:940, 290:310].any()           # bacak arası boş (etek değil)
    assert out[legs].all()                           # bacaklar kaybolmaz


def test_wide_leg_keywords():
    from vton.hd_mask import leg_flare_of

    assert leg_flare_of("Boyundan Bağlamalı Geniş Paça Uzun Tulum") > 0.15
    assert leg_flare_of("Crop Wide Leg Yüksek Bel Jean") > 0.15
    assert leg_flare_of("Super Skinny Jeggıng Fit Jean") == 0
    assert 0 < leg_flare_of("İspanyol Paça Pantolon")


def test_jumpsuit_person_keeps_leggings():
    """Tulumda tayt temiz görüntüyle (ten rengi) değiştirilince CatVTON çıplak bacak + diz boyu elbise çizdi."""
    from vton.hd_mask import catvton_person

    seg = _seg()
    seg[560:900, 230:370] = 6
    user = np.full((H, W, 3), 50, np.uint8)
    plate = np.full((H, W, 3), 200, np.uint8)
    sent = np.full((H, W), 255, np.uint8)
    p = catvton_person(user, plate, sent, seg, "jumpsuit")
    assert (p[600:850, 240:360] == 50).all()
    assert (p[300:420, 240:360] == 200).all()


def test_shortfall_flags_dress_ending_above_mask_hem():
    """Gerçek vaka (3488608 maxi elbise, ön): maske bileğe iniyordu, CatVTON elbiseyi baldırda bitirip altına
    tayt çizdi. Kıyafetin bittiği satır maskenin altından belirgin yukarıdaysa yeniden çizim gerekir."""
    from vton.hd_mask import SHORTFALL_MAX, garment_shortfall

    region = np.zeros((H, W), bool)
    region[250:950, 220:380] = True
    seg = np.zeros((H, W), np.uint8)
    seg[250:950, 220:380] = 7
    assert garment_shortfall(seg, region, "full_body") <= SHORTFALL_MAX
    seg[800:950, 220:380] = 6                       # baldırdan aşağısı tayt
    assert garment_shortfall(seg, region, "full_body") > SHORTFALL_MAX


def test_shortfall_ignores_sleeve_ends_and_arms():
    """Uzun kolda maske bileklere iner: yalnız bileklerin kaldığı dar satırlar ve kol/el pikselleri etek ucu
    sayılmaz (ceket önü yanlış alarm veriyordu)."""
    from vton.hd_mask import SHORTFALL_MAX, garment_shortfall

    region = np.zeros((H, W), bool)
    region[250:600, 220:380] = True                 # gövde
    region[250:700, 190:220] = True                 # kollar bileğe kadar
    region[250:700, 380:410] = True
    seg = np.zeros((H, W), np.uint8)
    seg[250:600, 220:380] = 4
    seg[250:620, 190:220] = 4
    seg[620:700, 190:220] = 0                       # bilek altı arka plan
    seg[250:700, 380:410] = 15                      # kol derisi
    assert garment_shortfall(seg, region, "upper_body") <= SHORTFALL_MAX


def test_person_removes_dark_trim_next_to_old_garment():
    """Gerçek vaka (3462303 ceket, arka): atletin yaka biyesi/askı çizgisi SegFormer'da ten (11) etiketli kaldı,
    temiz görüntüde de duruyordu → CatVTON lacivert yaka çizdi. Eski kıyafete bitişik koyu 'ten' şeridi
    maske içindeyse çevre tenden doldurulur; uzaktaki koyu ayrıntı (saç) değişmez."""
    from vton.hd_mask import catvton_person

    seg = np.zeros((H, W), np.uint8)
    seg[200:600, 150:450] = 11                    # sırt derisi
    seg[300:600, 220:380] = 4                     # eski atlet
    user = np.full((H, W, 3), (120, 160, 210), np.uint8)
    user[300:600, 220:380] = (90, 30, 20)         # lacivert atlet
    user[288:300, 220:380] = (90, 30, 20)         # yaka biyesi (ten etiketli)
    user[220:240, 160:200] = (20, 20, 20)         # uzak koyu ayrıntı
    plate = user.copy()
    plate[300:600, 220:380] = (120, 160, 210)     # silinmiş atlet
    sent = np.zeros((H, W), np.uint8)
    sent[250:620, 150:450] = 255
    p = catvton_person(user, plate, sent, seg, "upper_body")
    trim = p[290:298, 230:370].reshape(-1, 3).astype(int)
    assert np.abs(trim - np.array([120, 160, 210])).max(axis=1).mean() < 40   # biye ten rengine döndü
    assert (p[222:238, 162:198] == 20).all()                                  # uzaktaki ayrıntı aynı


def test_skinny_pants_mask_hugs_legs():
    """Gerçek vaka (3213387 skinny jean, arka): yerel TPS (düz zemin skinny jean = çevrenin yarısı genişliğinde)
    bacaktan ~1,5 kat geniş sütun verdi; maske bunu aldı, CatVTON düz kesim bol paça çizdi. Skinny/slim
    kalıpta diz altı silüet kullanıcının bacağına yakın kalır; regular'da bolluk payı korunur."""
    from vton.hd_mask import catvton_pants_mask

    seg = np.zeros((H, W), np.uint8)
    seg[560:950, 240:290] = 6
    seg[560:950, 310:360] = 6
    synth = np.zeros((H, W), np.uint8)
    synth[560:950, 200:400] = 255                    # geniş düz sütun
    pose = _lm({11: (380, 250), 12: (220, 250), 23: (340, 550), 24: (260, 550),
                25: (335, 750), 26: (265, 750), 27: (335, 940), 28: (265, 940)}, W, H)
    tight = catvton_pants_mask(seg, synth, pose, W, H, leg_ease_frac=0.015)
    loose = catvton_pants_mask(seg, synth, pose, W, H)
    row = 800
    assert np.ptp(np.flatnonzero(tight[row])) < 140            # bacaklar (240–360) + küçük pay
    assert np.ptp(np.flatnonzero(loose[row])) > 170            # bolluk payı korunur




def test_dark_gap_between_fingers_joins_mask():
    """Gerçek vaka (3517702 poplin elbise, ön): SegFormer başparmak–işaret arasındaki boşluğu (arkasında siyah
    tayt) el (15) etiketledi; el maske dışı → elbisenin kalçasında siyah leke. El etiketli ama ten olmayan,
    maskeye bitişik küçük parça maskeye katılır; tenin kendisi ve büyük parçalar korunur."""
    from vton.hd_mask import absorb_hand_gaps

    seg = np.zeros((H, W), np.uint8)
    img = np.full((H, W, 3), 200, np.uint8)
    mask = np.zeros((H, W), bool)
    mask[500:800, 250:350] = True
    seg[550:650, 350:400] = 15
    img[550:650, 350:400] = (120, 150, 200)          # ten (BGR)
    img[592:604, 352:364] = (20, 20, 25)             # parmak arası tayt (~144 px; sınır 240)
    out = absorb_hand_gaps(mask, seg, img)
    assert out[592:604, 352:364].all()
    assert not out[555:580, 370:395].any()


def test_upper_mask_cut_at_table_hem_keeps_arms():
    """Gerçek vaka (3260906 crop kazak, 'Önden uzunluk' 45 cm, 2026-12-01): üst giyimde boy tablodan
    kesilmiyordu; maske kazağın altına da indi, model boşluğu beyaz iç atlet gibi doldurdu. Tablo boyunun
    altındaki gövde maskeden çıkar, kollar (uzun kol/ön kol) kalır; maske yalnız kısalır."""
    from vton.hd_mask import catvton_upper_mask

    seg = _seg()
    seg[240:700, 220:380] = 4                         # eski uzun üst
    seg[250:620, 180:215] = 15                        # kollar
    seg[250:620, 385:420] = 14
    synth = np.zeros((H, W), np.uint8)
    synth[240:700, 215:385] = 255
    full = catvton_upper_mask(seg, synth, POSE, W, H, True, sleeve="long")
    cut = catvton_upper_mask(seg, synth, POSE, W, H, True, sleeve="long", hem_y=450.0)
    assert full[600, 300] and not cut[600, 300]       # kazağın altındaki gövde çıktı
    assert cut[400, 300]                              # gövde (boy içinde) kalır
    assert cut[560, 175:225].any() or cut[560, 380:425].any()   # uzun kol kalır
    long_hem = catvton_upper_mask(seg, synth, POSE, W, H, True, sleeve="long", hem_y=950.0)
    assert (long_hem == full).all()                   # tablo maskeden uzunsa değişmez



def test_side_view_skirt_not_forced_wide():
    """Gerçek vaka (3440993 mini etek, yan, 2026-12-01): yandan bel genişliği (vücut derinliği) ürün belinin
    0,35'i iken ölçek boy ölçeğinin 0,8'ine zorlandı → etek 2,3 kat geniş, abajur gibi çizildi. Yan duruşta
    ölçek gerçek bel oranına yakın kalır."""
    from vton.hd_mask import catvton_skirt_mask

    side_pose = _lm({11: (310, 250), 12: (290, 250), 23: (305, 550), 24: (295, 550),
                     25: (305, 750), 26: (295, 750), 27: (305, 940), 28: (295, 940)}, W, H)
    seg = np.zeros((H, W), np.uint8)
    synth = np.zeros((H, W), np.uint8)
    synth[480:700, 255:345] = 255                     # yandan bel derinliği 90 px
    alpha = np.zeros((220, 400), np.uint8)
    pts = np.array([[60, 0], [340, 0], [390, 219], [10, 219]], np.int32)   # A-kesim düz zemin, bel 280 px
    cv2.fillConvexPoly(alpha, pts, 255)
    m = catvton_skirt_mask(seg, synth, alpha, side_pose, W, H)
    widest = max(np.ptp(np.flatnonzero(r)) for r in m if r.any())
    assert widest < 240                               # eski: ~300 px (0,8 × boy ölçeği)


def test_upper_hem_cut_short_sleeve_drops_arm_band():
    """Gerçek vaka (3420726 crop tişört, arka, 2026-12-01): kısa kolda etek ucu altında kollara yakın bant
    korunduğu için model kalça hizasında gri çıkıntılar çizdi. Kol bandı yalnız uzun kolda korunur."""
    from vton.hd_mask import catvton_upper_mask

    seg = _seg()
    seg[240:700, 220:380] = 4
    seg[250:620, 180:215] = 15
    seg[250:620, 385:420] = 14
    synth = np.zeros((H, W), np.uint8)
    synth[240:700, 215:385] = 255
    cut = catvton_upper_mask(seg, synth, POSE, W, H, False, sleeve="short", hem_y=450.0)
    assert not cut[520:700].any()


def test_upper_person_old_garment_gap_is_skin_not_gray():
    """Gerçek vaka (3420726 / 3260906, 2026-12-01): eski crop topun silindiği yer temiz görüntüde gri kutu;
    kıyafet maskeyi doldurmayınca model griyi iç atlet gibi çizdi. Üst giyimde eski kıyafetin yerindeki
    ten olmayan dolgu kullanıcının ten rengine çekilir."""
    from vton.hd_mask import catvton_person

    seg = _seg()
    user = np.full((H, W, 3), 60, np.uint8)
    skin = (120, 150, 200)
    user[seg == 11] = skin
    plate = user.copy()
    plate[240:560, 220:380] = (180, 180, 180)         # gri silme dolgusu
    sent = np.zeros((H, W), np.uint8)
    sent[240:600, 200:400] = 255
    p = catvton_person(user, plate, sent, seg, "upper_body")
    mid = p[350:450, 260:340].reshape(-1, 3).astype(int)
    assert np.abs(mid - np.array(skin)).max(axis=1).mean() < 30


def test_lower_person_plate_is_uniform_gray_no_skin_box():
    """Gerçek vaka (3439647 kumaş pantolon, arka, 2026-12-01): alt giyimde silme dolgusu belde düz ten rengi kutu
    bıraktı; CatVTON maske içini de kullandığı için kutuyu pantolonun üstünde kahverengi deri kemer olarak çizdi.
    Alt giyimde maske içindeki eski kıyafet alanı tek düze nötr gri olur."""
    from vton.hd_mask import catvton_person

    seg = np.zeros((H, W), np.uint8)
    seg[500:950, 220:380] = 6
    user = np.full((H, W, 3), 40, np.uint8)
    plate = np.full((H, W, 3), 190, np.uint8)
    plate[500:600, 220:380] = (110, 140, 200)         # ten rengi kutu
    sent = np.zeros((H, W), np.uint8)
    sent[480:960, 200:400] = 255
    p = catvton_person(user, plate, sent, seg, "lower_body")
    region = p[500:940, 230:370].reshape(-1, 3).astype(int)
    assert np.ptp(region, axis=0).max() <= 2          # tek düze
    assert np.abs(region[0] - region[0].mean()).max() <= 2   # gri (kanallar eşit)


def test_side_flag_from_engine_overrides_pose_guess():
    """Gerçek vaka (3440993, 2026-12-01): kullanıcı yan fotoğrafta tam profil değil (omuzlar 169 px, eşik 152);
    poz kestirimi yan saymadı, ölçek 0,8'e zorlandı → etek yine abajur. Motorun bildiği yan duruş kullanılır."""
    from vton.hd_mask import catvton_skirt_mask

    quarter = _lm({11: (360, 250), 12: (260, 250), 23: (340, 550), 24: (280, 550),
                   25: (335, 750), 26: (285, 750), 27: (335, 940), 28: (285, 940)}, W, H)   # omuz farkı 100 > 75
    seg = np.zeros((H, W), np.uint8)
    synth = np.zeros((H, W), np.uint8)
    synth[480:700, 255:345] = 255
    alpha = np.zeros((220, 400), np.uint8)
    cv2.fillConvexPoly(alpha, np.array([[60, 0], [340, 0], [390, 219], [10, 219]], np.int32), 255)
    widest = lambda m: max(np.ptp(np.flatnonzero(r)) for r in m if r.any())   # noqa: E731
    guessed = catvton_skirt_mask(seg, synth, alpha, quarter, W, H)
    told = catvton_skirt_mask(seg, synth, alpha, quarter, W, H, side=True)
    assert widest(told) < 0.75 * widest(guessed)


def test_lower_person_plate_uses_garment_color_when_given():
    """Gri dolgu belde/kenarda gri şerit bıraktı (kumaş pantolon, mini etek): ürün rengi verilirse maske içindeki
    eski kıyafet alanı o renkle dolar, kıyafetin örtmediği kenar ayrı bir şerit gibi görünmez."""
    from vton.hd_mask import catvton_person

    seg = np.zeros((H, W), np.uint8)
    seg[500:950, 220:380] = 6
    user = np.full((H, W, 3), 40, np.uint8)
    plate = np.full((H, W, 3), 190, np.uint8)
    sent = np.zeros((H, W), np.uint8)
    sent[480:960, 200:400] = 255
    p = catvton_person(user, plate, sent, seg, "lower_body", fill_bgr=(40, 30, 110))
    assert (p[520:930, 240:360] == np.array([40, 30, 110], np.uint8)).all()


def test_lower_mask_drops_stray_old_garment_specks_off_the_garment():
    """Gerçek vaka (u1 arka fotoğrafı, tüm alt giyimler, 2026-12-02): SegFormer dirsek/üst kıyafet kenarında 7 piksel
    'tayt' (6) etiketledi; maske adasıyken genişletilip yuvarlak çıkıntı oldu ve CatVTON belin üstüne leke çizdi.
    Eski kıyafetin yalnız yeni kıyafet silüetine değen parçaları maskeye girer."""
    from vton.hd_mask import catvton_pants_mask, catvton_skirt_mask

    seg = _seg()
    seg[560:900, 230:290] = 6
    seg[560:900, 310:370] = 6
    seg[470:474, 430:434] = 6           # sahte 'tayt' kırıntısı: gövdenin dışında, belin üstünde
    synth = np.zeros((H, W), np.uint8)
    synth[540:780, 220:380] = 255
    skirt = np.zeros((400, 300), np.uint8)
    skirt[:, 60:240] = 255
    sk = catvton_skirt_mask(seg, synth, skirt, POSE, W, H)
    pa = catvton_pants_mask(seg, synth, POSE, W, H)
    for m in (sk, pa):
        assert not m[460:485, 420:445].any()
        assert m[600:700, 240:280].all()


def test_lower_person_fill_stays_on_old_garment():
    """Gerçek vaka (3464284 jogger / 3439647 pantolon, yan, 2026-12-02): ürün rengi dolgu genişletilmiş eski kıyafet
    halkasına da yapıldı; yan görünümde düz siyah alan göbeğin önüne ve bel üstüne taştı, CatVTON bunu bel çantası
    (etek/mom jean'de bel arkasında fiyonk) olarak çizdi. Dolgu yalnız eski kıyafetin üstünde; halka orijinal kalır."""
    from vton.hd_mask import catvton_person

    seg = np.zeros((H, W), np.uint8)
    seg[500:950, 220:380] = 6
    user = np.full((H, W, 3), 200, np.uint8)
    user[500:950, 220:380] = 40
    plate = np.full((H, W, 3), 190, np.uint8)
    sent = np.zeros((H, W), np.uint8)
    sent[440:960, 160:440] = 255
    p = catvton_person(user, plate, sent, seg, "lower_body", fill_bgr=(40, 30, 110))
    assert (p[520:930, 240:360] == np.array([40, 30, 110], np.uint8)).all()
    assert (p[493, 260:340] == 200).all()            # belin 7 px üstü (çıplak bel) orijinal
    assert (p[600:900, 213] == 200).all()            # gövdenin 7 px önü (arka plan) orijinal


def test_upper_mask_hem_is_even_not_scalloped():
    """Gerçek vaka (3464206 sweatshirt, 3528553 kapüşonlu, arka, 2026-12-02): yerel bükülmüş kıyafetin alt kenarı
    dalgalıydı; maskenin alt kenarı tayta inip çıkan kavisler çizdi, CatVTON etek ucunu dalgalı/oyuklu çizdi.
    Gövde ortasında (kalçalar arası) etek ucu düz bir satıra çekilir."""
    from vton.hd_mask import catvton_upper_mask

    seg = _seg()
    seg[560:950, 225:375] = 6                          # tayt
    synth = np.zeros((H, W), np.uint8)
    synth[240:560, 215:385] = 255
    synth[560:640, 300:385] = 255                      # dalgalı alt kenar: sağ yarı 80 px uzun
    m = catvton_upper_mask(seg, synth, POSE, W, H, True, sleeve="long")
    bottoms = [np.flatnonzero(m[:, x]).max() for x in range(250, 351, 10)]
    assert np.ptp(bottoms) <= 9, bottoms


def test_upper_mask_even_hem_keeps_clean_hem_unchanged():
    from vton.hd_mask import catvton_upper_mask

    seg = _seg()
    seg[560:950, 225:375] = 6
    synth = np.zeros((H, W), np.uint8)
    synth[240:600, 215:385] = 255
    a = catvton_upper_mask(seg, synth, POSE, W, H, True, sleeve="long")
    bottoms = [np.flatnonzero(a[:, x]).max() for x in range(250, 351, 10)]
    assert np.ptp(bottoms) <= 2


def test_upper_hem_from_model_photo_when_table_has_no_length():
    """Gerçek vaka (3525367 crop hırka, yan, 2026-12-02): tabloda 'Önden uzunluk' yok; maske taytın üstüne indi,
    model kısa hırkanın altını gri iç atlet bloğuyla doldurdu. Boy, ürünün mankenli fotoğrafındaki omuz→kalça
    oranından (etek ucu kalçada bitiyorsa kullanıcının kalçasında)."""
    from vton.hd_mask import upper_hem_from_anchors

    a = {"shoulders": [[0.2, 0.2], [0.8, 0.2]], "hip_y": 1.0}
    assert abs(upper_hem_from_anchors(a, POSE, W, H) - 550.0) < 2
    crop = {"shoulders": [[0.2, 0.2], [0.8, 0.2]], "hip_y": 1.4}       # kalçanın çok üstünde biten kazak
    assert 400 < upper_hem_from_anchors(crop, POSE, W, H) < 480
    assert upper_hem_from_anchors({"shoulders": [[0.2, 0.2], [0.8, 0.2]]}, POSE, W, H) is None
    assert upper_hem_from_anchors(None, POSE, W, H) is None
    tunic = {"shoulders": [[0.2, 0.1], [0.8, 0.1]], "hip_y": 0.6}       # uzun tunik: kesilecek bir şey yok
    assert upper_hem_from_anchors(tunic, POSE, W, H) is None


def test_upper_hem_from_model_photo_ignores_sleeve_cuffs_below_hem():
    """3525367 HD (2026-12-05): kırpmanın en altı (y=1) aşağı sarkan uzun kol manşetiydi, gövdenin etek ucu
    0,78'deydi → boy kalçaya kondu, maske yine taytın üstüne indi. Etek ucu omuzlar arası orta sütunun altıdır."""
    from vton.hd_mask import upper_hem_from_anchors

    alpha = np.zeros((500, 400), np.uint8)
    alpha[0:390, 80:320] = 255           # gövde: etek ucu y=390 (0,78)
    alpha[40:500, 0:60] = 255            # kollar kırpmanın en altına kadar sarkar
    alpha[40:500, 340:400] = 255
    a = {"shoulders": [[0.2, 0.2], [0.8, 0.2]], "hip_y": 1.0}
    hem = upper_hem_from_anchors(a, POSE, W, H, garment_alpha=alpha)
    assert abs(hem - (250 + (0.78 - 0.2) / 0.8 * 300)) < 6          # ≈ 467, kalçanın (550) belirgin üstü
    assert abs(upper_hem_from_anchors(a, POSE, W, H) - 550.0) < 2   # alfa yoksa eski davranış


def test_long_sleeve_dress_flat_lay_cuffs_do_not_stick_out_beyond_hands():
    """3494968: düz zemin fotoğrafında kollar dışa açık, manşetler kalça hizasında; satır profili manşetleri de
    taşıdı → maskede ellerin dışında yatay çubuk, CatVTON arkada/yanda kabarık manşet çizdi."""
    from vton.hd_mask import catvton_dress_mask

    seg = _seg()
    seg[560:900, 230:290] = 12
    seg[560:900, 310:370] = 13
    synth = np.zeros((H, W), np.uint8)
    synth[230:820, 210:390] = 255
    dress = _a_line_dress()
    dress[265:320, 5:295] = 255          # kalça hizasında dışa açık kol manşetleri (satırın tamamı)
    m = catvton_dress_mask(seg, synth, dress, POSE, W, H, long_sleeve=True)
    assert not m[565:595, 60:150].any() and not m[565:595, 450:540].any()   # ellerin dışında manşet yok
    assert m[700:800, 295:305].all()                                         # etek korunur
    assert np.ptp(np.flatnonzero(m[800])) > np.ptp(np.flatnonzero(m[500])) * 1.3


def _legging_scene():
    seg = _seg()
    seg[560:900, 230:290] = 6           # uzun siyah tayt (iki bacak)
    seg[560:900, 310:370] = 6
    seg[900:940, 230:290] = 9           # ayakkabılar
    seg[900:940, 310:370] = 10
    img = np.full((H, W, 3), 200, np.uint8)
    img[np.isin(seg, (11, 14, 15))] = (120, 150, 200)        # ten (BGR)
    img[seg == 6] = 25                                         # siyah tayt
    img[600:900, 240:250] = 45                                 # taytta parlak şerit (gölge kaynağı)
    return seg, img


def test_short_garment_reveals_legs_legwear_below_hem_joins_mask():
    """3440993 (2026-12-06): mini etek giydirilince kullanıcının uzun taytı eteğin altında kaldı ('tayt üstüne etek').
    Etek ucunun altındaki eski alt giyim (5/6) maskeye girer; ayakkabı girmez."""
    from vton.hd_mask import bare_legs_region

    seg, _ = _legging_scene()
    legs = bare_legs_region(seg, hem_y=650.0, pose_landmarks=POSE, w=W, h=H)
    assert legs[700:890, 235:285].all() and legs[700:890, 315:365].all()
    assert not legs[:640].any()                                # etek ucunun üstü eteğin işi
    assert not legs[905:].any()                                # ayakkabı korunur
    ankle_pose = _lm({11: (380, 250), 12: (220, 250), 23: (360, 550), 24: (240, 550), 27: (260, 895),
                      28: (340, 895), 25: (260, 720), 26: (340, 720)}, W, H)
    assert not bare_legs_region(seg, hem_y=897.0, pose_landmarks=ankle_pose, w=W, h=H).any()   # uzun pantolon


def test_person_legwear_below_hem_becomes_shaded_skin_not_garment_color():
    """Etek ucunun altındaki tayt kişi görselinde ten rengine döner (ürün rengi dolgusu eteği uzatırdı); düz kutu değil,
    taytın parlaklık değişimi gölge olarak kalır."""
    from vton.hd_mask import bare_legs_region, catvton_person

    seg, img = _legging_scene()
    legs = bare_legs_region(seg, hem_y=650.0, pose_landmarks=POSE, w=W, h=H)
    sent = np.zeros((H, W), np.uint8)
    sent[540:660, 220:380] = 255
    sent[legs] = 255
    out = catvton_person(img, img.copy(), sent, seg, "lower_body", fill_bgr=(30, 30, 140), skin_below_y=650.0)
    leg = out[700:880, 260:285].reshape(-1, 3).astype(int)
    assert np.abs(np.median(leg, axis=0) - np.array([120, 150, 200])).max() < 25       # ten tonu
    assert (out[620:640, 260:280] == (30, 30, 140)).all()                                # etek bölgesi ürün rengi
    assert out[700:880, 240:250].mean() > out[700:880, 260:285].mean() + 5               # gölge/ışık korunur


def test_hd_composite_bare_legs_outside_garment_keeps_garment():
    """3440993 HD (2026-12-06): bacak CatVTON maskesine girince model ten bacak değil kıyafet çizdi (kahverengi çorap,
    gri külotlu çorap, yanda çizgili tayt). Bacak maskeye girmez; HD sonrası etek ucunun altındaki tayt yerelde tene
    döner. CatVTON'un çizdiği kıyafet bölgesine dokunulmaz; bacak kenarı ortasından koyu (silindir gölgesi)."""
    from vton.hd_mask import composite_bare_legs

    seg, img = _legging_scene()
    hd = img.copy()
    garment = np.zeros((H, W), bool)
    garment[540:670, 220:380] = True                  # CatVTON'un çizdiği etek (tablodaki uçtan biraz uzun)
    hd[garment] = (30, 30, 140)
    out = composite_bare_legs(hd, img, seg, hem_y=650.0, garment_region=garment)
    assert (out[garment] == (30, 30, 140)).all()                                     # kıyafete dokunulmaz
    leg = out[720:880, 255:265].reshape(-1, 3).astype(int)
    assert np.abs(np.median(leg, axis=0) - np.array([120, 150, 200])).max() < 30     # ten
    assert out[800, 232:236].mean() < out[800, 258:262].mean()                       # kenar ortadan koyu
    assert (out[905:930, 240:280] == img[905:930, 240:280]).all()                    # ayakkabı aynı


def test_hd_composite_bare_legs_absorbs_dark_legging_rim_and_has_no_dark_top_band():
    """3440993 önizleme (2026-12-06): SegFormer tayt etiketi taytın 2–3 px içinde biter → bacak çevresinde koyu tayt
    çizgisi kaldı; etek ucunda yumuşatma tayta karışıp koyu bant çizdi. Etiket dışındaki tayt renkli kenar da tene
    döner (arka plan değil); üst kenarda koyu bant yok."""
    from vton.hd_mask import composite_bare_legs

    seg, img = _legging_scene()
    img[560:900, 226:230] = 25                       # etiketin dışında kalan tayt kenarı
    img[560:900, 370:374] = 25
    hd = img.copy()
    garment = np.zeros((H, W), bool)
    garment[540:650, 220:380] = True
    hd[garment] = (30, 30, 140)
    out = composite_bare_legs(hd, img, seg, hem_y=650.0, garment_region=garment)
    rim = np.concatenate([out[700:880, 226:230], out[700:880, 370:374]]).reshape(-1, 3).astype(int)
    assert np.median(rim.sum(axis=1)) > 3 * 60                      # kenar artık siyah değil
    assert (out[700:880, 200:220] == img[700:880, 200:220]).all()  # arka plan aynı
    top = out[651:656, 240:280].reshape(-1, 3).astype(int)
    assert top.sum(axis=1).min() > 3 * 60                           # etek ucunun hemen altında koyu bant yok


def test_upper_mask_even_hem_reaches_torso_sides_outside_hip_joints():
    """3464206 sweatshirt arka (HD 6 Ara): etek ucu ortada düzeldi ama kalça EKLEMLERİNİN dışındaki gövde kenarı
    (kol ile gövde arası) yukarıda kaldı → CatVTON sol alt köşeyi çapraz kesik, sağda çentik çizdi. Düz satır gövdenin
    iki yan kenarına kadar uzanır; kollar maskeye eklenmez."""
    from vton.hd_mask import catvton_upper_mask

    seg = _seg()
    seg[560:950, 225:375] = 6
    synth = np.zeros((H, W), np.uint8)
    synth[240:600, 215:385] = 255
    synth[515:600, 215:242] = 0                        # sol yan: gövde kenarı yukarıda bitiyor
    synth[540:600, 358:385] = 0                        # sağ yan çentik
    m = catvton_upper_mask(seg, synth, POSE, W, H, True, sleeve="long")
    center = np.flatnonzero(m[:, 300]).max()
    for x in (234, 238, 362, 368):
        assert abs(np.flatnonzero(m[:, x]).max() - center) <= 9, (x, np.flatnonzero(m[:, x]).max(), center)
    import vton.hd_mask as hm
    arms = np.isin(seg, (14, 15))
    orig = hm.even_hem
    try:
        hm.even_hem = lambda mm, *a, **k: mm
        base = catvton_upper_mask(seg, synth, POSE, W, H, True, sleeve="long")
    finally:
        hm.even_hem = orig
    assert not (m & arms & ~base).any()                # düz etek ucu kola/ele maske eklemez


def test_hd_composite_bare_legs_matches_visible_ankle_skin_tone():
    """3440993 HD (6 Ara): ten kollardan alınınca bilekte açıkta kalan gerçek bacak teniyle renk basamağı oluştu.
    Bacakta görünen ten (SegFormer 12/13) yeterliyse bileğe yaklaştıkça dolgu o tene yumuşakça geçer."""
    from vton.hd_mask import composite_bare_legs

    seg, img = _legging_scene()
    seg[880:900, 230:290] = 12                         # bilekte açık ten (tayt bitti)
    seg[880:900, 310:370] = 13
    img[880:900, 230:290] = (90, 120, 175)             # bacak teni koldan koyu
    img[880:900, 310:370] = (90, 120, 175)
    hd = img.copy()
    garment = np.zeros((H, W), bool)
    garment[540:650, 220:380] = True
    out = composite_bare_legs(hd, img, seg, hem_y=650.0, garment_region=garment)
    leg = np.median(out[872:879, 335:345].reshape(-1, 3).astype(int), axis=0)   # bileğin hemen üstü
    assert np.abs(leg - np.array([90, 120, 175])).max() < 15, leg


def test_midi_skirt_mask_ending_above_ankle_still_reveals_legging_band():
    """3210577 midi jean etek (HD 6 Ara): maske bileğin 50 px (görüntünün %2'si) üstünde bitti; 'uzun kalıp' payı
    (%3) yüzünden bacak açılmadı → bilekte siyah tayt bandı kaldı. Etek ucunun altında görünen her tayt şeridi açılır."""
    from vton.hd_mask import bare_legs_region

    seg, _ = _legging_scene()
    legs = bare_legs_region(seg, hem_y=880.0, pose_landmarks=POSE, w=W, h=H)
    assert legs[885:900, 235:285].all() and legs[885:900, 315:365].all()


def test_hd_composite_bare_legs_no_dark_line_under_curved_hem():
    """3210577 çevrimdışı (6 Ara): etek ucu sütuna göre farklı yükseklikte bitince bacak bölgesinin üst kenarı
    yumuşatılıp tayta karıştı → etek ucunun hemen altında koyu çizgi. Kıyafete değen kenar yumuşatılmaz."""
    from vton.hd_mask import composite_bare_legs

    seg, img = _legging_scene()
    hd = img.copy()
    garment = np.zeros((H, W), bool)
    garment[540:650, 220:380] = True
    garment[650:700, 300:380] = True                 # sağ bacakta etek daha uzun (eğimli etek ucu)
    hd[garment] = (200, 200, 200)
    out = composite_bare_legs(hd, img, seg, hem_y=650.0, garment_region=garment)
    under = out[700:703, 315:365].reshape(-1, 3).astype(int)
    assert under.sum(axis=1).min() > 3 * 60, under.sum(axis=1).min()


def test_hd_composite_bare_legs_covers_legging_drawn_inside_hem_band():
    """3210577 HD (6 Ara): CatVTON maskenin alt ~10 satırında taytı sürdürdü (maske dışındaki tayta süreklilik) →
    etek ucunun altında koyu çizgi. Kıyafet bölgesinin alt kenarındaki tayt renkli (ürün renginden uzak) şerit de
    tene döner; ürün tayt rengindeyse (siyah etek) dokunulmaz."""
    from vton.hd_mask import composite_bare_legs

    seg, img = _legging_scene()
    garment = np.zeros((H, W), bool)
    garment[540:660, 220:380] = True
    hd = img.copy()
    hd[garment] = (200, 200, 200)
    hd[652:660, 230:370] = 25                          # maske içindeki son 8 satır: model taytı sürdürmüş
    out = composite_bare_legs(hd, img, seg, hem_y=650.0, garment_region=garment, garment_bgr=(200, 200, 200))
    assert out[653:660, 245:280].reshape(-1, 3).sum(axis=1).min() > 3 * 60
    assert (out[600:640, 240:360] == 200).all()       # eteğin kendisi aynı
    black = composite_bare_legs(hd, img, seg, hem_y=650.0, garment_region=garment, garment_bgr=(25, 25, 25))
    assert (black[652:660, 245:280] == 25).all()       # siyah etek: etek ucu yenmez


def test_hd_composite_bare_legs_continues_skin_catvton_drew_inside_midi_mask():
    """3210577 yan (HD 6 Ara): midi etekte maske baldırı da kapsadı; CatVTON baldırı kendisi ten çizdi (arkadaki bacak
    gölgede, koyu). Maskenin altındaki tayt şeridi tek tonla dolunca gölgedeki bacakta bilekte açık renkli 'çorap bandı'
    oluştu. Dolgu, sütun sütun hemen üstündeki çizilmiş tenden devam eder (dikiş yok); bordo etek ten sayılmaz."""
    from vton.hd_mask import composite_bare_legs

    seg, img = _legging_scene()
    seg[885:900, 230:290] = 12                          # bilekte açık ten
    seg[885:900, 310:370] = 13
    img[885:900, 230:290] = (90, 120, 175)
    img[885:900, 310:370] = (90, 120, 175)
    garment = np.zeros((H, W), bool)
    garment[540:860, 220:380] = True                    # midi etek maskesi baldırı da kapsıyor
    hd = img.copy()
    hd[garment] = (200, 200, 200)
    lit, shade = (125, 155, 210), (70, 95, 150)         # CatVTON'un çizdiği baldır: öndeki açık, arkadaki gölgede
    hd[700:860, 232:288] = lit
    hd[700:860, 312:368] = shade
    out = composite_bare_legs(hd, img, seg, hem_y=700.0, garment_region=garment, garment_bgr=(200, 200, 200))
    for x0, tone in ((252, lit), (332, shade)):
        below = np.median(out[861:864, x0:x0 + 16].reshape(-1, 3).astype(int), axis=0)
        assert np.abs(below - np.array(tone)).max() < 15, (x0, below, tone)
    # gölgedeki çizilmiş ten taytla karıştırılıp etek ucu sızıntısı diye boyanmaz (bandın üst yarısı buydu)
    assert (out[848:860, 315:365] == shade).all()
    # bordo mini etek: kıyafet ten sayılmaz, bacak tonu koldan
    burg = (40, 30, 110)
    g2 = np.zeros((H, W), bool)
    g2[540:650, 220:380] = True
    hd2 = img.copy()
    hd2[g2] = burg
    mini = composite_bare_legs(hd2, img, seg, hem_y=650.0, garment_region=g2, garment_bgr=burg)
    leg = np.median(mini[652:700, 330:350].reshape(-1, 3).astype(int), axis=0)
    assert np.abs(leg - np.array([120, 150, 200])).max() < 30, leg


def test_upper_person_clears_bright_plate_lines():
    """3462303 / 3506498 arka (HD 6 Ara): silme motorunun düz ten kutusunun kenarında açık renkli çizgi kaldı (YCrCb'de
    ten sayıldığı için düzeltilmedi) → CatVTON etek ucunda ten biye, önde göğüste yatay dikiş çizdi. Dolgu ortancasından
    belirgin parlak pikseller de tene döner."""
    from vton.hd_mask import catvton_person

    seg = _seg()
    img = np.full((H, W, 3), 200, np.uint8)
    img[np.isin(seg, (11, 14, 15))] = (95, 135, 190)
    img[240:560, 220:380] = 20                           # eski atlet (siyah)
    plate = img.copy()
    plate[240:560, 220:380] = (110, 150, 205)            # silme motorunun düz ten kutusu
    plate[555:558, 220:380] = (190, 215, 240)            # kutunun alt kenarında açık çizgi
    plate[380:382, 220:380] = (190, 215, 240)            # göğüste yatay dikiş çizgisi
    sent = np.zeros((H, W), np.uint8)
    sent[235:600, 170:430] = 255
    out = catvton_person(img, plate, sent, seg, "upper_body")
    lum = out[250:560, 230:370].astype(float).mean(axis=2)
    assert lum.max() < 1.15 * np.median(lum), (lum.max(), np.median(lum))   # parlak çizgi yok
    assert np.abs(out[300:370, 240:360].astype(int) - (110, 150, 205)).max() <= 3   # dolgunun kendisi aynı


def test_upper_person_fill_edge_blends_into_neighbouring_skin():
    """3260906 crop kazak ön (HD 6 Ara): silme dolgusunun düz ten kutusu omuzdaki gölgeli gerçek tenle sert basamak
    yaptı → CatVTON kutu kenarı ile kol arasını ayrı bir krem panel (yelek gibi) çizdi. Dolgunun kenar bandı komşu
    gerçek tenin rengine yumuşakça geçer; ortası dolgu kalır."""
    from vton.hd_mask import catvton_person

    seg = _seg()
    img = np.full((H, W, 3), 200, np.uint8)
    img[np.isin(seg, (11, 14, 15))] = (80, 115, 170)     # gölgeli kol/omuz teni
    img[240:560, 220:380] = 20                           # eski üst (siyah)
    plate = img.copy()
    plate[240:560, 220:380] = (120, 160, 215)            # silme motorunun düz (açık) ten kutusu
    sent = np.zeros((H, W), np.uint8)
    sent[235:600, 170:430] = 255
    out = catvton_person(img, plate, sent, seg, "upper_body").astype(int)
    step = np.abs(out[300:420, 221] - out[300:420, 218]).max(axis=1)
    assert np.median(step) < 12, np.median(step)                      # kol–dolgu sınırında basamak yok
    assert np.abs(out[300:420, 290:310] - (120, 160, 215)).max() <= 3   # dolgunun ortası aynı


def _touching_legs_scene():
    """Yan görünüm: iki bacak üst üste (tek tayt bölgesi), aralarında koyu ayrım çizgisi; dizde parlaklık; örgü dokusu."""
    seg = _seg()
    seg[560:900, 240:360] = 6
    img = np.full((H, W, 3), 200, np.uint8)
    img[np.isin(seg, (11, 14, 15))] = (120, 150, 200)
    rng = np.random.RandomState(0)
    leg = (30 + rng.normal(0, 8, (340, 120))).clip(0, 255)
    leg[:, 297 - 240:303 - 240] = 8                      # bacaklar arası koyu çizgi
    yy, xx = np.mgrid[560:900, 240:360]
    leg += 25 * np.exp(-(((yy - 730) / 25.0) ** 2 + ((xx - 270) / 18.0) ** 2))   # diz ışığı
    img[560:900, 240:360] = leg.clip(0, 255).astype(np.uint8)[..., None]
    return seg, img


def test_hd_composite_bare_legs_keeps_leg_separation_knee_volume_without_noise():
    """Kullanıcı (6 Ara): etek altındaki bacak düz, tek renk, plastik. Taytın orta frekanslı parlaklığı (diz, baldır,
    iki bacak arası çizgi) tene gölge olarak taşınır; taytın örgü dokusu gürültü olarak taşınmaz."""
    from vton.hd_mask import composite_bare_legs

    seg, img = _touching_legs_scene()
    garment = np.zeros((H, W), bool)
    garment[540:600, 220:380] = True
    hd = img.copy()
    hd[garment] = (200, 200, 200)
    out = composite_bare_legs(hd, img, seg, hem_y=600.0, garment_region=garment).astype(float)
    lum = out.mean(axis=2)
    line = lum[640:860, 298:302].mean()
    beside = np.r_[lum[640:860, 284:290].ravel(), lum[640:860, 310:316].ravel()].mean()
    assert beside - line > 10, (beside, line)                          # bacak ayrımı görünür
    knee = lum[720:740, 262:278].mean()
    calf = lum[800:820, 262:278].mean()
    assert 6 < knee - calf < 45, (knee, calf)                          # diz hacmi var, abartısız
    import cv2
    hf = (lum - cv2.GaussianBlur(lum, (0, 0), 4))[800:830, 320:345]      # yalnız ince frekans (gölge eğimi hariç)
    assert hf.std() < 2.0, hf.std()                                    # örgü dokusu gürültü olmaz


def test_upper_mask_even_hem_flattens_strip_next_to_arms():
    """3528553 kapüşonlu (HD 6 Ara): etek ucu ortada düz ama kolun hemen yanındaki şerit (kol payı bandı) düzlenmedi:
    önde yukarı çentik, arkada aşağı sarkma → CatVTON iki köşede basamak çizdi. Düz satır kolun kendisine kadar
    uzanır; kol/el maskeye eklenmez."""
    from vton.hd_mask import catvton_upper_mask

    seg = _seg()
    seg[560:950, 225:375] = 6
    synth = np.zeros((H, W), np.uint8)
    synth[240:600, 221:379] = 255
    m = catvton_upper_mask(seg, synth, POSE, W, H, True, sleeve="long")
    center = np.flatnonzero(m[:, 300]).max()
    for x in (225, 227, 373, 375):
        assert abs(np.flatnonzero(m[:, x]).max() - center) <= 9, (x, np.flatnonzero(m[:, x]).max(), center)
    import vton.hd_mask as hm
    orig = hm.even_hem
    try:
        hm.even_hem = lambda mm, *a, **k: mm
        base = catvton_upper_mask(seg, synth, POSE, W, H, True, sleeve="long")
    finally:
        hm.even_hem = orig
    assert not (m & np.isin(seg, (14, 15)) & ~base).any()            # düz etek ucu kola/ele maske eklemez
