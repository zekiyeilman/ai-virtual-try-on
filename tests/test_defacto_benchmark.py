"""DeFacto ayrıştırıcıları, görsel yön sınıflandırıcı ve benchmark metrikleri (model/ağ gerektirmez)."""
import math

import numpy as np
import pytest

from vton.evaluation import error_stats, run_widths_through_center, site_view_label
from vton.scraper.defacto import (
    build_record,
    map_measurements,
    normalize_worn_size,
    parse_category,
    parse_elastane_pct,
    parse_fit_type,
    parse_model_text,
    select_views,
    stretch_label,
)
from vton.scraper.view_classifier import ViewResult, border_sigma, classify_landmarks


@pytest.mark.parametrize("text, exp", [
    ("Modelin Ölçüleri S Beden -  1,77cm - 78/63/90", ("S", 177.0, 78.0, 63.0, 90.0)),
    ("Modelin Ölçüleri 36 Beden - 1,74cm - 79/61/88", ("36", 174.0, 79.0, 61.0, 88.0)),
    ("Modelin Ölçüleri Beden 31 - Boy 32 Beden -  1,88cm - 104/76/96", ("Beden 31 - Boy 32", 188.0, 104.0, 76.0, 96.0)),
])
def test_parse_model_text(text, exp):
    r = parse_model_text(text)
    assert (r["worn_size_raw"], r["height_cm"], r["chest_cm"], r["waist_cm"], r["hip_cm"]) == exp


def test_parse_model_text_missing():
    assert parse_model_text("Ana Kumaş İçeriği: Pamuk 100%") == {}


@pytest.mark.parametrize("raw, exp", [("S", "S"), ("36", "S"), ("38", "M"), ("XXL", "XXL"), ("Beden 31 - Boy 32", "L"), (None, None)])
def test_normalize_worn_size(raw, exp):
    assert normalize_worn_size(raw) == exp


@pytest.mark.parametrize("kalip, name, exp", [
    ("Oversıze", "", "Oversize"),           # noktasız ı
    ("Pedro Slım Fıt", "", "Slim"),
    ("Straıght Fıt", "", "Regular"),
    (None, "Skinny Fit Yüksek Bel Jean", "Bodycon"),
    (None, "Wide Leg Pantolon", "Oversize"),
    (None, "Bisiklet Yaka Tişört", "Regular"),
])
def test_parse_fit_type(kalip, name, exp):
    assert parse_fit_type(kalip, name)[0] == exp


def test_parse_fit_type_reports_default_source():
    assert parse_fit_type(None, "Tişört") == ("Regular", "default")


@pytest.mark.parametrize("comp, pct, label", [
    ("Pamuk 100%", 0.0, "Esnek Değil"),
    ("Pamuk 99%,Elastan 1%", 1.0, "Az Esnek"),
    ("Polyester 92%, Elastane 8%", 8.0, "Orta Esnek"),
    ("Poliamid 80%, Likra 20%", 20.0, "Yüksek Esnek"),
])
def test_elastane_and_stretch(comp, pct, label):
    assert parse_elastane_pct(comp) == pct
    assert stretch_label(pct).startswith(label)


@pytest.mark.parametrize("texts, exp", [
    (("Tişört",), ("upper_body", "top")),
    (("Jean",), ("lower_body", "pants")),
    (("Tesettür Elbise",), ("full_body", "dress")),
    (("Mini Etek",), ("lower_body", "skirt")),
    (("", "Kadın > Giyim > Pantolon"), ("lower_body", "pants")),
    (("Çorap",), None),
])
def test_parse_category(texts, exp):
    assert parse_category(*texts) == exp


def test_map_measurements_ignores_rise_and_sleeve():
    m = map_measurements({"Önden uzunluk": 114.0, "Bel": 35.5, "Basen": 48.0,
                          "Önden bel yüksekliği": 31.5, "Kol uzunluğu": 60.0, "Göğüs": 55.0})
    assert m == {"length_cm": 114.0, "chest_width_cm": 55.0, "waist_width_cm": 35.5, "hip_width_cm": 48.0}


def _vp():
    return {
        "ProductVariantIndex": 1, "ProductMainCode": "X", "ProductName": "%100 Pamuk Oversıze Tişört",
        "ProductGender": "Kadın", "Breadcrumbs": [{"Name": "Ana Sayfa"}, {"Name": "Kadın"}, {"Name": "Tişört"}, {"Name": "Ürün"}],
        "LastCategory": {"CategoryName": "Tişört"}, "CompositionDescription": "Pamuk 100%",
        "NewModelText": "Modelin Ölçüleri S Beden -  1,77cm - 78/63/90",
        "SampleSizeNameResource": {"Value": "S"},
        "FashionModels": [{"Bust": 78, "Waist": 63, "Hips": 90, "Height": 1.77, "FirstName": "Gizli"}],
        "ProductDetailSize": {"ProductDetailSizes": [
            {"ProductVariantSizeName": "S", "ProductVariantMatrixMeasurement": [
                {"MeasurementName": "Önden uzunluk", "MeasurementValue": 66.0},
                {"MeasurementName": "Göğüs", "MeasurementValue": 55.0}]},
            {"ProductVariantSizeName": "M", "ProductVariantMatrixMeasurement": [
                {"MeasurementName": "Göğüs", "MeasurementValue": 57.0}]}]},
        "ProductDetailPictures": [{"ProductPictureName": "a.jpg", "ProductPictureOrder": 1, "PerspectiveName": "Ön Boy (Front Full-Body)"}],
    }


def test_build_record_schema_and_privacy():
    rec = build_record(_vp(), ["Kalıp : Oversıze", "Cinsiyet : Kadın"], "https://example/1")
    assert rec["category"] == "upper_body" and rec["garment_type"].startswith("Üst Giyim")
    assert rec["model_gt"] == {"height_cm": 177.0, "chest_cm": 78.0, "waist_cm": 63.0, "hip_cm": 90.0,
                               "worn_size_raw": "S", "worn_size": "S"}
    g = rec["garment_gt"]
    assert (g["length_cm"], g["chest_width_cm"], g["fit_type"], g["elastane_pct"]) == (66.0, 55.0, "Oversize", 0.0)
    assert rec["olcumler"] == {"manken_boy": 177.0, "manken_gogus": 78.0, "manken_bel": 63.0,
                               "manken_kalca": 90.0, "urun_on_boy": 66.0}
    assert "Gizli" not in str(rec)  # manken adı kaydedilmez


def test_border_sigma_flat_vs_textured():
    flat = np.full((200, 150, 3), 240, np.uint8)
    flat[60:140, 40:110] = 30
    noisy = np.random.default_rng(0).integers(0, 255, (200, 150, 3), dtype=np.uint8)
    assert border_sigma(flat) < 1.0 < 15.0 < border_sigma(noisy)


def _pose(sh_dx: float, face_vis: float, ankles: float = 0.9) -> np.ndarray:
    lm = np.zeros((33, 4), np.float32)
    lm[:, 3] = 0.9
    lm[[0, 2, 5], 3] = face_vis
    lm[[27, 28], 3] = ankles
    lm[11, :2], lm[12, :2] = (0.5 + sh_dx, 0.25), (0.5 - sh_dx, 0.25)
    lm[23, :2], lm[24, :2] = (0.5 + sh_dx * 0.7, 0.55), (0.5 - sh_dx * 0.7, 0.55)
    return lm


@pytest.mark.parametrize("lm, exp_view, exp_full", [
    (_pose(0.12, 0.95), "front", True),
    (_pose(-0.12, 0.10), "back", True),
    (_pose(0.02, 0.80), "side", True),
    (_pose(0.12, 0.95, ankles=0.1), "front", False),
])
def test_classify_landmarks(lm, exp_view, exp_full):
    r = classify_landmarks(lm, 1000, 1500)
    assert (r.view, r.full_body) == (exp_view, exp_full)


def test_classify_landmarks_no_person():
    lm = _pose(0.12, 0.9)
    lm[[11, 12], 3] = 0.1
    assert classify_landmarks(lm, 1000, 1500) is None


def test_select_views_prefers_full_body_front_for_reference():
    res = [(0, ViewResult("front", False, 70.0, 3.0)), (1, ViewResult("front", True, 95.0, 3.0)),
           (2, ViewResult("back", True, 80.0, 3.0)), (3, ViewResult("flat_lay", False, 98.0, 2.0)),
           (4, ViewResult("detail", False, 60.0, 40.0))]
    assert select_views(res) == {"on": 1, "olcu_ref": 1, "arka": 2, "duz_on": 3}


def test_flat_front_back_follow_site_label_not_quality():
    """Hata (3523909): arka düz zemin daha yüksek kalite puanı alınca 'ön' diye kaydediliyordu."""
    flat = ViewResult("flat_lay", False, 98.0, 2.0)
    res = [(0, flat), (1, flat)]
    site = {0: "Flat Ön (Flat Front)", 1: "Flat Arka (Flat Back)"}
    assert select_views(res, {0: 0.6, 1: 0.9}, site) == {"duz_on": 0, "duz_arka": 1}
    # etiketsizde site sırası korunur (ilk = ön), kalite sırayı değiştirmez
    assert select_views(res, {0: 0.6, 1: 0.9}) == {"duz_on": 0, "duz_arka": 1}
    # katlanmış/yamuk (MIN_QUALITY altı) ön seçilmez; arka yerinde kalır
    assert select_views(res, {0: 0.1, 1: 0.9}, site) == {"duz_arka": 1}


def test_site_label_overrides_classifier_for_model_views():
    res = [(0, ViewResult("side", True, 90.0, 3.0)),    # site: üst ön crop → ön (yan değil)
           (1, ViewResult("front", True, 80.0, 3.0)),   # site: arka boy → arka
           (2, ViewResult("front", True, 95.0, 3.0)),   # site: ön boy → ölçüm referansı
           (3, ViewResult("front", False, 99.0, 3.0))]  # site: detay → kullanılmaz
    site = {0: "Üst Ön Crop (Upper Front Crop)", 1: "Arka Boy (Back Full-Body)",
            2: "Ön Boy (Front Full-Body)", 3: "Detay (Detail / Close-up)"}
    assert select_views(res, None, site) == {"on": 2, "arka": 1, "olcu_ref": 2}


def test_site_view_parsing():
    from vton.scraper.defacto import site_view
    assert site_view("Flat Ön (Flat Front)") == ("flat_front", None)
    assert site_view("Flat Arka (Flat Back)") == ("flat_back", None)
    assert site_view("Üst Arka Crop (Upper Back Crop)") == ("back", False)
    assert site_view("Ön Boy (Front Full-Body)") == ("front", True)
    assert site_view("Yan Boy (Side Full Body)") == ("side", True)
    assert site_view("Askı Çekimi (Hanger View)")[0] == "hanger"
    assert site_view("Flat Detay (Flat Detail)")[0] == "detail"
    assert site_view(None) == (None, None)


def test_site_label_quirks_from_visual_audit():
    flat = ViewResult("flat_lay", False, 98.0, 2.0)
    # iki 'Flat Ön', hiç 'Flat Arka' yok → ilki ön, ikincisi arka
    assert select_views([(0, flat), (1, flat)], {0: 0.9, 1: 0.9},
                        {0: "Flat Ön (Flat Front)", 1: "Flat Ön (Flat Front)"}) == {"duz_on": 0, "duz_arka": 1}
    # 'Askı' etiketli ama görselde düz zemin → kullanılır; mankenli görsele 'Askı' denmişse kullanılmaz
    assert select_views([(0, flat), (1, flat)], {0: 0.9, 1: 0.9},
                        {0: "Flat Ön (Flat Front)", 1: "Askı Çekimi (Hanger View)"}) == {"duz_on": 0, "duz_arka": 1}
    assert select_views([(0, ViewResult("front", True, 90.0, 3.0))], None,
                        {0: "Askı Çekimi (Hanger View)"}) == {}


def test_run_widths_through_center():
    m = np.zeros((3, 20), bool)
    m[0, 5:15] = True          # merkezden geçen koşu: 10
    m[1, 0:3] = True           # kol: merkezde değil → 0
    m[1, 8:12] = True          # 4
    m[2, 12:18] = True         # merkez (10) boş → 0
    assert run_widths_through_center(m, 10).tolist() == [10.0, 4.0, 0.0]


def test_error_stats():
    st = error_stats([101.0, 95.0, None], [100.0, 100.0, 90.0])
    assert st.n == 2 and st.mae == pytest.approx(3.0) and st.bias == pytest.approx(-2.0)
    assert st.rmse == pytest.approx(math.sqrt((1 + 25) / 2)) and st.pass_rate == pytest.approx(1.0)
    assert error_stats([None], [1.0]).n == 0


@pytest.mark.parametrize("p, exp", [("Ön Boy (Front Full-Body)", "front"), ("Arka Boy (Back Full-Body)", "back"),
                                    ("Yan Boy (Side Full Body)", "side"), ("Flat Ön (Flat Front)", "flat_lay"),
                                    ("Detay (Detail / Close-up)", "detail")])
def test_site_view_label(p, exp):
    assert site_view_label(p) == exp


# --- Doğruluk oranı, tüm beden karşılaştırması ve ML düzeltme ---
from vton.evaluation import accuracy_summary, garment_size_comparisons  # noqa: E402


def test_accuracy_summary():
    rows = [{"pred_cm": 102.0, "gt_cm": 100.0}, {"pred_cm": 90.0, "gt_cm": 100.0}, {"pred_cm": None, "gt_cm": 50.0}]
    a = accuracy_summary(rows)
    assert a["n"] == 2 and a["hit5_pct"] == 50.0 and a["pct_accuracy"] == 94.0 and a["mae_cm"] == 6.0


def test_garment_size_comparisons_covers_every_size():
    from vton.category_router import CategoryRouter

    rec = build_record(_vp(), ["Kalıp : Oversıze"], "https://example/1")
    rows = garment_size_comparisons(rec, CategoryRouter())
    assert {(r["size_raw"], r["measure"]) for r in rows} == {("S", "length_cm"), ("S", "chest_width_cm"), ("M", "chest_width_cm")}
    s_chest = next(r for r in rows if r["size_raw"] == "S" and r["measure"] == "chest_width_cm")
    m_chest = next(r for r in rows if r["size_raw"] == "M" and r["measure"] == "chest_width_cm")
    assert m_chest["pred_cm"] > s_chest["pred_cm"]            # büyük beden → büyük tahmin
    assert s_chest["err_cm"] == pytest.approx(s_chest["pred_cm"] - 55.0, abs=0.01)


def _synthetic_rows(n_products: int, bias: float = 6.0):
    rows = []
    for p in range(n_products):
        for step, size in ((-1.0, "S"), (0.0, "M"), (1.0, "L")):
            for measure in ("chest_width_cm", "length_cm"):
                true_v = 50.0 + 2.0 * step + (15.0 if measure == "length_cm" else 0.0) + (p % 3)
                pred = true_v + (bias if measure == "chest_width_cm" else -bias / 2)  # sistematik sapma
                rows.append({"product_id": p, "category": "upper_body", "sub_category": "top", "fit_type": "Oversize",
                             "gender": "Kadın", "measure": measure, "size": size, "size_step": step,
                             "elastane_pct": 0.0, "gt_cm": true_v, "pred_cm": pred})
    return rows


def test_train_correction_refuses_small_data(tmp_path):
    from vton.fit_learning import train_correction

    rep = train_correction(_synthetic_rows(3), tmp_path / "m.joblib")
    assert rep["ok"] is False and "Yetersiz veri" in rep["message"]
    assert not (tmp_path / "m.joblib").exists()


def test_train_correction_learns_systematic_bias(tmp_path):
    from vton.fit_learning import GarmentCorrectionModel, train_correction

    rows = _synthetic_rows(10)
    rep = train_correction(rows, tmp_path / "m.joblib")
    assert rep["ok"] and rep["after"]["mae_cm"] < rep["before"]["mae_cm"] / 3
    assert rep["after"]["hit5_pct"] > rep["before"]["hit5_pct"]
    model = GarmentCorrectionModel.load(tmp_path / "m.joblib")
    corrected = model.correct(rows[:2])
    assert all(abs(c - r["gt_cm"]) < 1.5 for c, r in zip(corrected, rows[:2]))


def test_html_table_escapes_and_colors():
    import pandas as pd

    from vton.ui_benchmark import html_table

    out = html_table(pd.DataFrame([{"Ölçü": "<b>x</b>", "±%5 isabet (%)": 85.0}]))
    assert "&lt;b&gt;" in out and "acc-good" in out
    assert "Veri yok" in html_table(pd.DataFrame())


# --- Kıyafet ölçü kaynağı (ürün tablosu → ML → fizik) ---
def test_pick_table_row_prefers_standard_label():
    from vton.garment_dims import pick_table_row

    table = {"32": {"Bel": 36}, "34": {"Bel": 38}, "44": {"Bel": 49}, "46": {"Bel": 52}, "S": {}}
    assert pick_table_row(table, "XS")[0] == "34"
    assert pick_table_row(table, "XXL")[0] == "44"
    assert pick_table_row(table, "S") is None      # boş satır kullanılmaz
    assert pick_table_row(table, "M") is None


def test_resolver_uses_product_table_then_falls_back():
    from vton.category_router import CategoryRouter
    from vton.garment_dims import GarmentDimsResolver

    rec = {"product_name": "Jean", "size_table": {"36": {"Bel": 40.0, "Basen": 50.5, "Önden uzunluk": 105.5}}}
    route = CategoryRouter.resolve_route("Alt Giyim - Pantolon / Jean / Eşofman")
    physics = {"chest_3d": 90.0, "waist_3d": 70.0, "hips_3d": 99.0, "length_cm": 102.0}
    r = GarmentDimsResolver(rec, use_ml=False)
    dims, src = r.resolve(route, "Oversize / Rahat Kalıp", "Esnek Değil", "Kadın", "S", -1.0, physics)
    assert (dims["waist_3d"], dims["hips_3d"], dims["length_cm"]) == (80.0, 101.0, 105.5)
    assert dims["chest_3d"] == 90.0 and src["chest_3d"] == "fizik tahmini"
    assert src["hips_3d"].startswith("ürün ölçü tablosu")
    dims_m, _ = r.resolve(route, "Oversize", "", "Kadın", "M", 0.0, physics)   # tabloda yok → fizik
    assert dims_m == physics


def test_router_applies_resolver_to_size_chart_and_scale():
    import numpy as np

    from vton.category_router import CategoryRouter
    from vton.garment_dims import GarmentDimsResolver

    gt_type = "Alt Giyim - Pantolon / Jean / Eşofman"
    router = CategoryRouter()
    base = router.compute_size_chart_comparison(gt_type, "Oversize", "", "Kadın", {}, 0.1, 102.0, "S", "S")
    router.garment_dims_resolver = GarmentDimsResolver({"size_table": {"36": {"Basen": 50.5}}}, use_ml=False)
    chart = router.compute_size_chart_comparison(gt_type, "Oversize", "", "Kadın", {}, 0.1, 102.0, "S", "S")
    assert chart["S"]["hips_3d_cm"] == 101.0 != base["S"]["hips_3d_cm"]
    assert chart["M"]["hips_3d_cm"] == base["M"]["hips_3d_cm"]
    spec = router.compute_asymmetric_drape_scaling(np.full((32, 32, 4), 255, np.uint8), 0.0, 102.0, 0.1, {},
                                                   gt_type, "Oversize", "", desired_size="S")
    assert spec.extra_metrics["garment_hips_3d_cm"] == 101.0 and "hips_3d" in spec.dims_source
