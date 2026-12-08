"""Mankenli ürün fotoğrafında kıyafet etiketi seçimi (SegFormer etiket haritası, model yok).

Gerçek vaka (Trendyol oversize tişört, 2026-11-26): manken tişörtü elbise gibi giymiş, SegFormer tüm tişörtü
'elbise' (7) etiketledi, 'üst giyim' (4) yalnız birkaç piksel → kıyafet 14×12 piksel ayıklandı → bloklu render.
"""
import numpy as np

from vton.nodes.segmentation import choose_person_garment_labels

UPPER = dict(target=[4], fallback=[4, 7])


def _seg(upper_px=0, dress_px=0, h=400, w=300):
    seg = np.zeros((h, w), np.uint8)
    flat = seg.reshape(-1)
    flat[:dress_px] = 7
    flat[dress_px:dress_px + upper_px] = 4
    return seg


def test_long_tee_labeled_as_dress_uses_dress_region():
    seg = _seg(upper_px=60, dress_px=34000)          # %28 elbise, birkaç piksel üst giyim
    assert set(choose_person_garment_labels(seg, **UPPER)) == {4, 7}


def test_normal_tee_keeps_only_upper_label():
    seg = _seg(upper_px=30000, dress_px=400)         # gerçek üst giyim; küçük yanlış 'elbise' lekesi alınmaz
    assert choose_person_garment_labels(seg, **UPPER) == [4]


def test_empty_target_falls_back():
    seg = _seg(upper_px=0, dress_px=30000)
    assert set(choose_person_garment_labels(seg, **UPPER)) == {4, 7}


def test_hair_over_shoulder_is_filled_as_garment():
    """Omza düşen saç tişörtte çentik açıyordu → kıyafet tek omuzlu ayıklandı, render tek omuzlu atlet çıktı."""
    from vton.nodes.segmentation import GARMENT_OCCLUDER_LABELS, occlusion_fill_region

    seg = np.zeros((200, 160), np.uint8)
    seg[60:190, 20:140] = 4          # tişört
    seg[0:60, 50:110] = 11           # yüz / boyun
    seg[0:110, 25:60] = 2            # saç: başın yanından sol omzun önüne düşüyor
    g = (seg == 4).astype(np.uint8) * 255
    fill = occlusion_fill_region(seg, g, labels=GARMENT_OCCLUDER_LABELS)
    assert fill[65:105, 30:55].all()     # omuzdaki saç çentiği kumaşla doldu
    assert not fill[:58].any()           # kıyafetin üstündeki saç (baş çevresi) alınmadı
    assert not occlusion_fill_region(seg, g).any()   # varsayılan (ölçüm) yalnız kol/el: davranış aynı


def test_dress_target_unchanged():
    seg = _seg(upper_px=2000, dress_px=30000)
    assert choose_person_garment_labels(seg, target=[7], fallback=[7, 4, 5, 6]) == [7]



def test_separate_holes_take_texture_from_their_own_neighbourhood():
    """Saç (omuz) ve el (yan) dolguları birlikte işlenince doku ~1000 satır uzaktan kopyalandı → omuzda lekeli kare.
    Gerçek vaka: Trendyol pembe tişört p-839830316 (2026-11-28)."""
    from vton.nodes.segmentation import fill_from_source

    fabric = np.array((190, 170, 240), np.uint8)
    img = np.empty((400, 200, 3), np.uint8)
    img[:] = fabric
    img[254:294, 20:100] = (40, 40, 40)          # uzakta koyu baskı (eski kod A deliğine bunu kopyalıyordu)
    img[254:294:5, 20:100] = (235, 225, 250)
    hole = np.zeros((400, 200), bool)
    hole[20:60, 30:90] = True                     # A: omuzdaki saç
    hole[200:230, 120:160] = True                 # B: yandaki el
    img[hole] = (60, 50, 40)
    out = fill_from_source(img, hole, ~hole)
    a = out[20:60, 30:90].reshape(-1, 3).astype(float)
    assert np.abs(np.median(a, axis=0) - fabric).max() < 12
    assert a.std(axis=0).max() < 12               # baskı çizgileri / leke yok


def test_hole_texture_never_copies_print_from_next_to_it():
    """Omuz deliğinin hemen altında baskı vardı → baskının yazısı omza kopyalandı."""
    from vton.nodes.segmentation import fill_from_source

    fabric = np.array((190, 170, 240), np.uint8)
    img = np.empty((300, 300, 3), np.uint8)
    img[:] = fabric
    hole = np.zeros((300, 300), bool)
    hole[20:60, 30:90] = True
    img[84:124, 20:200] = (40, 40, 40)           # hemen altında baskı
    img[84:124:5, 20:200] = (235, 225, 250)
    img[hole] = (60, 50, 40)
    out = fill_from_source(img, hole, ~hole)
    a = out[20:60, 30:90].reshape(-1, 3).astype(float)
    assert np.abs(np.median(a, axis=0) - fabric).max() < 12
    assert a.std(axis=0).max() < 12


def test_plain_fill_matches_local_shading_at_hole_border():
    """Doku penceresi yoksa düz dolgu çevresinden açık kalıyordu (yan gölgede leke)."""
    from vton.nodes.segmentation import fill_from_source

    img = np.empty((300, 300, 3), np.uint8)
    img[:] = (190, 170, 240)
    img[:, 200:] = (150, 130, 200)               # yan taraf gölgede (koyu)
    hole = np.zeros((300, 300), bool)
    hole[100:200, 220:280] = True                # gölgedeki delik; üst/alt/yan pencereler kısmen dışarıda
    hole[:, 290:] = True
    src = ~hole
    img[hole] = (60, 50, 40)
    out = fill_from_source(img, hole, src)
    a = out[120:180, 230:270].reshape(-1, 3).astype(float)
    assert np.abs(np.median(a, axis=0) - (150, 130, 200)).max() < 15


def test_back_falls_back_to_front_only_if_front_is_not_much_smaller():
    """Uzun saçlı arka yakın çekim (1000 px) 457 px'lik ön kıyafetle değiştirilince sırt bulanık ve oyuklu çıktı."""
    from vton.nodes.segmentation import prefer_front_for_back

    assert prefer_front_for_back(0.12, back_px=900 * 700, front_px=880 * 690)       # benzer boy: ön kullanılır
    assert not prefer_front_for_back(0.12, back_px=1017 * 797, front_px=457 * 405)  # ön çok küçük: arka kalır
    assert not prefer_front_for_back(0.03, back_px=900 * 700, front_px=880 * 690)   # dolgu az: arka kalır
