"""Manken Bedeni + Beden Farkı mantığı, fotoğraf kalite puanı, bel boşluğu efekti, kapanma doldurma ve scraper yardımcıları."""
import cv2
import numpy as np
import pandas as pd
import pytest

from vton.anchor_grade import grade_of, learn_grades, size_position
from vton.fit_effects import GAP_THRESHOLD_CM, apply_waist_gap, band_body_circumference, waist_verdict
from vton.nodes.segmentation import fill_from_source, occlusion_fill_region
from vton.photo_measure import flatlay_quality, pick_best
from vton.scraper.defacto import product_id_of, valid_height_cm


@pytest.mark.parametrize("label, exp", [
    ("S", ("alpha", 2.0)), ("2XL", ("alpha", 6.0)), ("xl", ("alpha", 5.0)),
    ("36", ("eu", 18.0)), ("44", ("eu", 22.0)),
    ("Beden 31 - Boy 32", ("inch", 31.0)), ("29", ("inch", 29.0)),
])
def test_size_position(label, exp):
    assert size_position(label) == exp


def test_learn_grades_recovers_constant_step():
    rows = []
    for pid in range(5):
        base = 40.0 + pid * 3  # ürünler arası farklı kesim, aynı kademe
        for i, lab in enumerate(("XS", "S", "M", "L", "XL")):
            sysname, pos = size_position(lab)
            rows.append({"product_id": str(pid), "measure": "chest_width_cm", "category": "upper_body",
                         "system": sysname, "pos": pos, "gt_cm": base + 2.5 * i})
    g = learn_grades(pd.DataFrame(rows))
    assert grade_of(g, "upper_body", "chest_width_cm", "alpha") == pytest.approx(2.5)
    assert grade_of(g, "upper_body", "chest_width_cm", "bilinmeyen") == pytest.approx(2.5)  # '*' yedeği


def test_flatlay_quality_prefers_straight_symmetric():
    straight = np.zeros((400, 300), np.uint8)
    cv2.rectangle(straight, (80, 60), (220, 340), 1, -1)
    cv2.rectangle(straight, (40, 60), (260, 120), 1, -1)  # kollar: T şekli
    rot = cv2.warpAffine(straight, cv2.getRotationMatrix2D((150, 200), 25, 1.0), (300, 400))
    folded = straight.copy()
    folded[60:200, 150:260] = 0                              # yarısı katlanmış
    q_s, q_r, q_f = (flatlay_quality(m)["quality"] for m in (straight, rot, folded))
    assert q_s > 0.8 and q_s > q_r and q_s > q_f


def test_pick_best_rejects_low_quality():
    assert pick_best([{"ok": True, "quality": 0.2}]) is None
    assert pick_best([{"ok": True, "quality": 0.5, "i": 1}, {"ok": True, "quality": 0.9, "i": 2}])["i"] == 2


def test_waist_verdict_classes():
    # düşük bel: kemer kalçaya yakın oturur → vücut çevresi bel ile kalça arası
    assert band_body_circumference(64, 94, band_y=150, waist_y=100, hip_y=200) == pytest.approx(79.0)
    assert waist_verdict(110, 79, 94, 3.0)["code"] == "falls"
    assert waist_verdict(90, 79, 94, 3.0)["code"] == "slides"
    assert waist_verdict(80, 79, 94, 3.0)["code"] == "ok"
    assert waist_verdict(70, 79, 94, 3.0)["code"] == "tight"


def test_apply_waist_gap_widens_waistband_only_when_loose():
    img = np.full((300, 200, 3), 200, np.uint8)
    mask = np.zeros((300, 200), np.uint8)
    mask[100:290, 70:130] = 255
    same = apply_waist_gap(img, mask, GAP_THRESHOLD_CM - 1, 0.1)
    assert same["mask"] is mask
    out = apply_waist_gap(img, mask, 30.0, 0.1)
    top_w = int((out["mask"][102] > 0).sum())
    low_w = int((out["mask"][280] > 0).sum())
    assert top_w > 60 + 10 and low_w == 60          # kemer taşar, paça değişmez
    protect = np.zeros_like(mask)
    protect[100:140, 130:200] = 1                    # sağ el önde
    out2 = apply_waist_gap(img, mask, 30.0, 0.1, protect=protect)
    assert not (out2["mask"][102, 131:] > 0).any()


def test_occlusion_fill_closes_hand_notch_not_leg_gap():
    seg = np.zeros((200, 160), np.uint8)
    seg[20:190, 30:70] = 6      # sol bacak
    seg[20:190, 90:130] = 6     # sağ bacak
    seg[20:60, 30:130] = 6      # kalça bölgesi
    seg[20:45, 40:60] = 14      # cebe giren el: kemerde çentik
    g = (np.isin(seg, (6,)) * 255).astype(np.uint8)
    fill = occlusion_fill_region(seg, g)
    assert fill[25:40, 45:55].all()          # çentik doldu
    assert not fill[120:180, 75:85].any()    # bacak arası boş kaldı


def test_fill_from_source_uses_only_fabric_colours():
    img = np.zeros((80, 80, 3), np.uint8)
    img[:] = (200, 120, 60)              # kumaş
    img[30:50, 30:50] = (90, 160, 230)   # ten (el)
    hole = np.zeros((80, 80), bool)
    hole[30:50, 30:50] = True
    out = fill_from_source(img, hole, ~hole)
    assert np.abs(out[hole].astype(int).mean(0) - (200, 120, 60)).max() < 25


def test_product_id_and_height_helpers():
    assert product_id_of("https://www.defacto.com.tr/low-rise-jean-3376831?waw_keyword=x") == "3376831"
    assert product_id_of("https://www.defacto.com.tr/kadin-jean") is None
    assert valid_height_cm(1.77) == 177.0 and valid_height_cm(175) == 175.0
    assert valid_height_cm(3.0) is None and valid_height_cm(None) is None


def test_fit_summary_html_shows_real_vs_estimate_and_warning():
    from vton.ui_fit_summary import fit_summary_html

    rows = [{"measure": "Bel", "real": 40.0, "estimate": 41.0, "estimate_src": "Manken Bedeni + Beden Farkı", "err_cm": 1.0,
             "err_pct": 2.5, "used": 40.0, "body": 32.0, "ease_cm": 16.0, "status": "🟢 Rahat"}]
    out = fit_summary_html(rows, {"code": "falls", "text": "Kemersiz belden DÜŞER"}, "XL", "Jean")
    assert "Ürünün gerçek ölçüsü" in out and "40.0 cm" in out and "+1.0 cm" in out and "DÜŞER" in out


def test_kid_products_are_skipped_by_url():
    from vton.scraper.defacto import is_kid_url
    assert is_kid_url("https://www.defacto.com.tr/kiz-cocuk-basic-t-shirt-1234567")
    assert is_kid_url("https://www.defacto.com.tr/erkek-bebek-body-1234567")
    assert not is_kid_url("https://www.defacto.com.tr/sekiz-cepli-jean-1234567")
    assert not is_kid_url("https://www.defacto.com.tr/low-rise-relaxed-jean-3376831")


def test_crawl_log_parsing_tracks_category_progress():
    from vton.crawl_monitor import START_MARK, parse_log
    log = "\n".join([
        "[DeFacto] eski-kategori: 5 yeni ürün | veri seti: 10",
        f"{START_MARK} 2026-11-20 10:00 ===",
        "[DeFacto] kadin-t-shirt: listede 100 ürün, 20 zaten veri setinde",
        "[DeFacto] 3563180: upper_body/Oversize | manken 177.0cm 78.0/63.0/90.0 beden=M | görseller=['on']",
        "[DeFacto] Çocuk ürünü, atlandı: https://x/kiz-cocuk-1234567",
        "[DeFacto] 40 ürün açıldı — 75 sn mola",
    ])
    st = parse_log(log)
    assert st.current == "kadin-t-shirt" and st.to_open == 80
    assert st.processed == 2 and st.saved_total == 1 and st.resting
    assert st.done_categories == []          # son başlatmadan öncesi sayılmaz
    st2 = parse_log(log + "\n[DeFacto] kadin-t-shirt: 1 yeni ürün | veri seti: 11\n[DeFacto] ERİŞİM ENGELLENDİ — x")
    assert st2.done_categories == ["kadin-t-shirt"] and st2.current is None and st2.blocked


def test_koton_crawl_log_and_dataset_split(tmp_path, monkeypatch):
    """Koton paneli kendi günlüğünü okur; ürün sayısı yalnız koton_ klasörleridir (DeFacto'dan ayrı)."""
    from vton import crawl_monitor as cm
    log = "\n".join([
        f"{cm.START_MARK} 2026-11-25 10:00 ===",
        "[Koton] kadin-pantolon: listede 38 ürün, 8 zaten veri setinde",
        "[Koton] koton_4158104: lower_body/Regular | manken 176.0cm 79.0/59.0/88.0 beden=S | tablo=7 beden | görseller=['on']",
        "[Koton] ölçü yok, atlandı: https://www.koton.com/x-4000001/",
        "[Koton] kadin-pantolon: 1 yeni ürün | Koton toplam: 9",
        "[Koton] erkek-tisort: listede 42 ürün, 0 zaten veri setinde",
    ])
    st = cm.parse_log(log, site="koton")
    assert st.done_categories == ["kadin-pantolon"] and st.current == "erkek-tisort" and st.to_open == 42
    assert st.saved_total == 1 and st.last_products == ["koton_4158104 · lower · Regular"]
    assert cm.parse_log(log).saved_total == 0          # DeFacto paneli Koton satırlarını saymaz
    listing = cm.parse_log(log + "\n[Koton] erkek-gomlek: liste taranıyor — sayfa 10, 460 ürün", site="koton")
    assert listing.current == "erkek-gomlek" and listing.listing == (10, 460)
    assert st.listing is None                           # 'listede N ürün' satırı listeyi bitirir
    for name in ("koton_4158104", "koton_4158105", "3563180"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "ground_truth.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cm, "DEFACTO_DATASET_DIR", tmp_path)
    assert cm.dataset_stats(site="koton")[0] == 2 and cm.dataset_stats()[0] == 1
    assert cm.SITES["koton"].categories and cm.SITES["koton"].module == "vton.scraper.koton"


def test_koton_waiting_on_block_shows_in_panel():
    from vton.crawl_monitor import parse_log

    log = ("=== Tarama başladı 2026-11-28 19:00 ===\n"
           "[Koton] Site erişimi kısıtladı (HTTP 403: https://www.koton.com/kadin-etek/) — 30 dk bekleniyor, "
           "sonra aynı yerden devam (kalan deneme: 3)\n")
    st = parse_log(log, "koton")
    assert st.waiting_block == 30 and not st.blocked


def test_elastic_or_drawstring_waist_does_not_slide():
    """3464284 jogger (HD 2026-12-05): bel +6,3 cm → ısı haritası 'BEL BOL: KALÇAYA KAYAR' dedi; eşofman/jogger
    lastikli + bağcıklı beldir, bolluk toplanır. Kalçadan da genişse yine düşer."""
    from vton.fit_effects import adjustable_waist

    assert adjustable_waist("Standart Fit Modal Jogger Eşofman Altı")
    assert adjustable_waist("BELİ LASTİKLİ Kumaş Pantolon")
    assert not adjustable_waist("Mom Fit Yüksek Bel Jean")
    assert waist_verdict(85.3, 79, 94, 3.0, adjustable=True)["code"] == "ok"
    assert waist_verdict(85.3, 79, 94, 3.0)["code"] == "slides"
    assert waist_verdict(110, 79, 94, 3.0, adjustable=True)["code"] == "falls"
