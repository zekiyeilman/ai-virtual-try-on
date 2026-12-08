"""
Beden / kalıp fiziği ve ısı haritası regresyon testleri.

Hızlı testler (model yüklemez):  pytest tests -q
Entegrasyon testleri (SegFormer + MediaPipe, ~1 dk):  VTON_SLOW_TESTS=1 pytest tests -q
"""
import os

import numpy as np
import pytest

from vton.category_router import CategoryRouter
from vton.nodes.heatmap import ease_to_bgr

SIZES = ["XS", "S", "M", "L", "XL", "XXL"]
U1 = {"height": 164.0, "chest": 92.0, "waist": 60.0, "hips": 89.0}  # ince bel kadın
U2 = {"height": 170.0, "chest": 100.0, "waist": 84.0, "hips": 114.0}  # kıvrımlı kadın
UPPER = "Üst Giyim (Tişört / Gömlek / Kazak / Ceket)"
PANTS = "Alt Giyim - Pantolon / Jean / Eşofman"
FITS = ["Oversize / Rahat Kalıp", "Regular / Standart Kalıp", "Slim Fit / Dar Kalıp", "Skinny / Bodycon (Saran)"]


def _spec(size, fit, cat=UPPER, user=U1):
    router = CategoryRouter()
    garment = np.zeros((400, 300, 4), np.uint8)
    garment[40:360, 30:270, 3] = 255
    return router.compute_asymmetric_drape_scaling(
        garment_bgra=garment,
        garment_cm_width=50.0,
        garment_length_cm=66.0,
        user_cm_per_pixel=0.08,
        user_measurements=user,
        category_or_garment_type=cat,
        fit_type=fit,
        fabric_stretch="Az Esnek (%2-3 Likra/Süprem)",
        desired_size=size,
    )


def test_fit_classification_standart_is_not_slim():
    # "stanDARt" eskiden "dar" alt-dizgisi yüzünden Slim sayılıyordu
    assert CategoryRouter.fit_key_of("Regular / Standart Kalıp") == "regular"
    assert CategoryRouter.get_fit_ease_spec("upper_body", "top", "Regular / Standart Kalıp")["chest_ease"] == 10.0
    assert CategoryRouter.fit_key_of("Slim Fit / Dar Kalıp") == "slim"
    assert CategoryRouter.fit_key_of("Skinny / Bodycon (Saran)") == "skinny"
    assert CategoryRouter.fit_key_of("Oversize / Rahat Kalıp") == "oversize"


@pytest.mark.parametrize("fit", FITS)
def test_upper_size_grading_is_monotonic_and_not_saturated(fit):
    widths = [_spec(s, fit).target_width_px for s in SIZES]
    assert all(a < b for a, b in zip(widths, widths[1:])), widths
    chest = [_spec(s, fit).extra_metrics["vis_ratio_chest"] for s in SIZES]
    assert all(a <= b for a, b in zip(chest, chest[1:])), chest
    # Bol kalıpta M -> XXL arası görünür genişlik en az %10 artmalı (eski sürüm ~%2.6 idi)
    if fit.startswith("Oversize"):
        m, xxl = chest[2], chest[5]
        assert xxl / m > 1.10, (m, xxl)


def test_lower_body_ratios_do_not_saturate_between_m_and_xxl():
    # Eski sürüm kalça/uyluk çarpanını 1.22'de kırpıyordu → M ve XXL özdeşti
    m = _spec("M", FITS[0], PANTS).extra_metrics
    xxl = _spec("XXL", FITS[0], PANTS).extra_metrics
    for key in ("vis_ratio_hips", "vis_ratio_thigh", "vis_ratio_knee"):
        assert xxl[key] > m[key] * 1.05, (key, m[key], xxl[key])


def test_slim_pants_narrower_than_oversize():
    slim = _spec("M", FITS[2], PANTS).extra_metrics
    over = _spec("M", FITS[0], PANTS).extra_metrics
    for key in ("vis_ratio_thigh", "vis_ratio_knee", "vis_ratio_hem"):
        assert slim[key] < over[key], key


def test_visible_ratio_never_below_body():
    # Kıyafet vücuttan dar olsa bile silüet vücuttan içeri giremez (kumaş gerilir)
    assert CategoryRouter.visible_width_ratio(20.0, 30.0) == 1.0
    assert CategoryRouter.visible_width_ratio(45.0, 30.0) == pytest.approx(1.5)


def test_size_recommendation():
    r = CategoryRouter()
    assert r.recommend_size(U1, "Kadın", UPPER, "Az Esnek")[0] == "M"
    assert r.recommend_size(U2, "Kadın", PANTS, "Esnek Değil")[0] == "XXL"
    assert r.recommend_size(U2, "Kadın", UPPER, "Esnek Değil")[0] in ("L", "XL")


def _chest_chart(chest_by_size):
    return {s: {"chest_3d_cm": c} for s, c in chest_by_size.items()}


def test_product_recommendation_ignores_model_sizing_up():
    # Oversize tişört (2026-11-23 Trendyol): manken göğsü 80 (XS gövdesi) ama M giymiş → görünüm için büyük beden.
    # 92 göğüslü kullanıcıya tasarım bolluğu M'de zaten var (+21 cm); XL "mankendeki görünüm"dür, öneri değil.
    chart = _chest_chart({"XS": 104.0, "S": 108.4, "M": 113.0, "L": 116.8, "XL": 124.8, "XXL": 129.9})
    rec = CategoryRouter.recommend_by_design_ease(
        chart, worn="M", model_body={"chest": 80.0}, user_body={"chest": 92.0}, parts=("chest",),
        gender="Kadın", stretch_tol_cm=3.0, standard_size="M")
    assert rec["size"] == "M"
    assert rec["look_size"] == "XL"


def test_product_recommendation_follows_small_cut():
    # Ürün dar kesimliyse (aynı etiket daha küçük) bir beden büyük önerilir; manken bedenine uygun gövdeli.
    chart = _chest_chart({"S": 92.0, "M": 96.0, "L": 100.5, "XL": 105.0})
    rec = CategoryRouter.recommend_by_design_ease(
        chart, worn="M", model_body={"chest": 89.0}, user_body={"chest": 92.0}, parts=("chest",),
        gender="Kadın", stretch_tol_cm=0.0, standard_size="M")
    assert rec["size"] == "L"


def test_product_recommendation_without_worn_size_uses_fit_intent():
    # Gerçek vaka (3488608 bodycon maxi elbise, 2026-12-01): manken bedeni yazmıyor → öneri genel tabloya düşüp
    # M diyordu; M'de göğüs −14, kalça −12 cm (hepsi kırmızı). Kalıbın amaçladığı bolluk (bodycon ≈ vücut)
    # hedeflenip ürünün kendi tablosu puanlanır → kalça/göğüs oturan XL.
    chart = {s: {"chest_3d_cm": 2 * c, "waist_3d_cm": 2 * w, "hips_3d_cm": 2 * h} for s, (c, w, h) in {
        "XS": (35.0, 31.5, 38.0), "S": (37.0, 33.5, 40.0), "M": (39.0, 35.5, 42.0),
        "L": (41.5, 38.0, 44.5), "XL": (44.5, 41.0, 47.5)}.items()}
    rec = CategoryRouter.recommend_by_design_ease(
        chart, worn=None, model_body={}, user_body={"chest": 92.0, "waist": 60.0, "hips": 96.0},
        parts=("chest", "waist", "hips"), gender="Kadın", stretch_tol_cm=3.0, standard_size="M",
        design_targets={"chest": -2.0, "waist": -2.0, "hips": 0.0})
    assert rec["size"] == "XL"
    assert rec["look_size"] is None


def test_heatmap_colors_red_tight_green_loose():
    tight, fit, loose = ease_to_bgr(np.array([-6.0, 1.0, 14.0]))
    assert tight[2] > 200 and tight[1] < 80  # BGR: kırmızı baskın
    assert fit[2] > 200 and fit[1] > 150  # sarı/turuncu
    assert loose[1] > 180 and loose[2] < 120  # yeşil baskın


@pytest.mark.skipif(os.environ.get("VTON_SLOW_TESTS") != "1", reason="VTON_SLOW_TESTS=1 ile çalışır (modeller yüklenir)")
def test_integration_body_contour_invariant_and_garment_grows(tmp_path):
    import cv2

    from vton.engine import VTONEngine
    from vton.paths import goruntu

    # sabit (depoda izlenen) tişört: temp_garment_extracted_* uygulamanın her denemesinde üzerine yazılır
    user, garment = goruntu("user_on.jpg"), goruntu("ayiklanmis_on.png")
    if not (os.path.exists(user) and os.path.exists(garment)):
        pytest.skip("Test görselleri yok")
    eng = VTONEngine()
    body, area = {}, {}
    for sz in ("XS", "M", "XXL"):
        out = str(tmp_path / f"r_{sz}.jpg")
        eng.run(user, garment, goruntu("on.jpg"), out, user_measurements=U1, desired_size=sz, use_ai_render=False)
        body[sz] = eng.node_03.last_heatmap_stats["zones"]["GÖĞÜS"]["body_px"]
        m = cv2.imread(out.replace(".jpg", "_mask.png"), cv2.IMREAD_UNCHANGED)
        area[sz] = int(np.count_nonzero(m[..., 3] if m.ndim == 3 else m))
    # Gerçek vücut silüeti bedenden bağımsız (±%3)
    assert max(body.values()) - min(body.values()) <= 0.03 * max(body.values()), body
    # Kıyafet alanı beden büyüdükçe artar
    assert area["XS"] < area["M"] < area["XXL"], area


def test_knit_stretch_capacity_from_name_and_fabric():
    """Örme (süprem/modal/ribana) kumaş elastansız da enine esner; dokuma (gömlek/jean) esnemez."""
    cap = CategoryRouter.stretch_capacity_frac
    knit = cap("Az Esnek (%2-3 Likra/Süprem)", "Bodycon Vücudu Saran Kısa Kollu Maxı Elbise")
    woven = cap("Az Esnek (%2-3 Likra/Süprem)", "Manşetli Klasik Yaka Uzun Kollu Gömlek")
    assert knit >= 0.07 and woven <= 0.04
    assert cap("Esnek Değil (%0 Dokuma)", "Keten Karışımlı Şort") == 0.0
    assert cap("Yüksek Esneklik (%10+ Likra)", "Tayt") > knit


def test_heatmap_knit_negative_ease_within_stretch_is_fitted_not_tight():
    """Gerçek vaka (3488608 bodycon, 2026-12-01): −9 cm göğüs örme elastanlı kumaşta 'saran'dır, kırmızı
    'Dar/Gergin' değil; aynı fark dokuma gömlekte darlıktır. Esneme bolluğu ARTIRMAZ (en çok 0'a çeker)."""
    from types import SimpleNamespace

    from vton.nodes.heatmap import FitHeatmapNode

    lm = [SimpleNamespace(x=0.5, y=0.5, visibility=1.0) for _ in range(33)]
    for i, (x, y) in {11: (0.6, 0.25), 12: (0.4, 0.25), 23: (0.58, 0.5), 24: (0.42, 0.5),
                      25: (0.57, 0.7), 26: (0.43, 0.7), 27: (0.57, 0.9), 28: (0.43, 0.9)}.items():
        lm[i] = SimpleNamespace(x=x, y=y, visibility=1.0)
    route = CategoryRouter.resolve_route("Elbise / Tulum")
    um = {"chest": 92.0, "waist": 70.0, "hips": 96.0}
    em = {"garment_chest_3d_cm": 83.0, "garment_waist_3d_cm": 72.0, "garment_hips_3d_cm": 95.0}
    z = lambda f: {n: e for n, _, e, *_ in FitHeatmapNode._zones(  # noqa: E731
        route, SimpleNamespace(landmark=lm), 1000, 600, em, um, 3.0, "front", stretch_frac=f)[0]}
    knit, woven = z(0.08), z(0.0)
    assert -2.0 <= knit["GÖĞÜS"] <= 0.0
    assert woven["GÖĞÜS"] < -8.0
    assert knit["BEL"] == woven["BEL"] == 2.0       # bol bölge esnemeden etkilenmez


def test_design_stretch_from_mannequin_negative_ease():
    """Gerçek vaka (3213387 skinny jean, 2026-12-02): manken kalçası 90 iken giydiği beden 74 cm (−%18); kumaş
    bu kadar esnediği kanıtlı. Isı haritası yalnız etiketteki 'az esnek'e bakıp −11 cm'i kırmızı 'dar' gösterirken
    öneri XS diyordu (çelişki). Mankendeki negatif bolluk esneme payının alt sınırıdır (en çok %25)."""
    f = CategoryRouter.design_stretch_frac
    assert abs(f({"hips_3d_cm": 74.0, "waist_3d_cm": 60.0}, {"hips": 90.0, "waist": 60.0}, ("waist", "hips"))
               - 16.0 / 90.0) < 1e-6
    assert f({"chest_3d_cm": 104.0}, {"chest": 84.0}, ("chest",)) == 0.0          # bol giyim: kanıt yok
    assert f({"hips_3d_cm": 50.0}, {"hips": 90.0}, ("hips",)) == 0.25              # tavan
    assert f({}, {"hips": 90.0}, ("hips",)) == 0.0
