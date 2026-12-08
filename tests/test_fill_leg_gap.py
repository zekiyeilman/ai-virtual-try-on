"""Alt giyim delik doldurma: bacak arası (dizde birleşen bacaklar) gerçek boşluktur, kemerdeki açık renk gömlek
parçası ise kıyafet değildir. Gerçek vaka: 3370115 mom jean (2026-12-01) — bacak arası gri blokla, bel üstü
beyaz gömlek + bulanık lekeyle modele gidiyordu; sonuçta soluk bel bandı."""
import cv2
import numpy as np

from vton.inference_api import fill_garment_holes


def _pants(tmp_path, shirt=False):
    h, w = 600, 300
    img = np.zeros((h, w, 4), np.uint8)
    img[:, :, :3] = (140, 90, 40)                    # koyu kot (BGR)
    img[:, :, 3] = 0
    img[0:120, 40:260, 3] = 255                      # bel / kalça
    img[120:600, 40:140, 3] = 255                    # sol bacak
    img[120:600, 160:260, 3] = 255                   # sağ bacak
    img[400:440, 130:170, 3] = 255                   # dizde birleşme → bacak arası kapalı
    if shirt:
        img[0:40, 120:180, :3] = (245, 245, 245)     # kemerde beyaz gömlek eteği
    p = str(tmp_path / "pants.png")
    cv2.imwrite(p, img)
    return p


def test_leg_gap_stays_open(tmp_path):
    out = cv2.imread(fill_garment_holes(_pants(tmp_path)), cv2.IMREAD_UNCHANGED)
    assert (out[200:380, 145:155, 3] == 0).all()


def test_shirt_piece_removed_from_waistband(tmp_path):
    out = cv2.imread(fill_garment_holes(_pants(tmp_path, shirt=True)), cv2.IMREAD_UNCHANGED)
    region = out[0:40, 120:180]
    visible = region[:, :, 3] > 127
    assert not (visible & (region[:, :, :3].astype(int).mean(axis=2) > 160)).any()   # beyaz gömlek görünmez
    assert (out[60:120, 60:240, 3] > 127).all()               # kesim yalnız gömlek eteği kadar; altı sağlam
