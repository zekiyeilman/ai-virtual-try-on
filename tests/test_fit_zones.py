"""Tek doğruluk kaynağı: web 3B Uyum ekranı ve ısı haritası aynı bölge etiketlerini göstermeli (vton.fit_zones)."""
from types import SimpleNamespace

import pytest

from vton.fit_zones import compute_fit_zones, effective_ease, zone_label

U1 = {"chest": 92.0, "waist": 60.0, "hips": 89.0, "height": 164.0}

# 3213387 Skinny Fit Yüksek Bel Jean (düz ölçü; ×2 = çevre). Manken 38 (M) giyiyor, kalçası 87 > kıyafet 78.
SKINNY = {
    "product_name": "Skinny Fit Yüksek Bel Jean",
    "model_gt": {"height_cm": 172.0, "chest_cm": 83.0, "waist_cm": 58.0, "hip_cm": 87.0, "worn_size": "M"},
    "garment_gt": {"elastane_pct": 1.0},
    "size_table": {"34": {"Bel": 31.5, "Basen": 35.0}, "36": {"Bel": 33.5, "Basen": 37.0},
                   "38": {"Bel": 35.5, "Basen": 39.0}, "40": {"Bel": 37.5, "Basen": 41.0},
                   "42": {"Bel": 39.5, "Basen": 43.0}},
}
MOM = {
    "product_name": "Comfort Mom Yüksek Bel Jean",
    "model_gt": {"height_cm": 172.0, "chest_cm": 83.0, "waist_cm": 58.0, "hip_cm": 87.0, "worn_size": "M"},
    "size_table": {"34": {"Bel": 34.0, "Basen": 44.5}, "36": {"Bel": 36.0, "Basen": 46.5},
                   "38": {"Bel": 38.0, "Basen": 48.5}, "40": {"Bel": 40.0, "Basen": 50.5}},
}
TEE = {
    "product_name": "Oversize Kısa Kollu Tişört",
    "model_gt": {"height_cm": 176.0, "chest_cm": 84.0, "waist_cm": 61.0, "hip_cm": 90.0, "worn_size": "S"},
    "size_table": {"S": {"Göğüs": 53.0, "Önden uzunluk": 68.0}, "M": {"Göğüs": 56.0, "Önden uzunluk": 70.0},
                   "L": {"Göğüs": 59.0, "Önden uzunluk": 72.0}},
}


def _zone(res, name):
    return next(z for z in res["zones"] if z["bolge"] == name)


def test_skinny_jean_hip_is_snug_thanks_to_proven_stretch_and_high_rise_waist_is_natural():
    r = compute_fit_zones(SKINNY, "M", U1, "lower_body", fit_type="Bodycon", fabric_stretch="Az Esnek (%2-3 Likra)",
                          product_name=SKINNY["product_name"])
    hip = _zone(r, "KALÇA")
    assert (hip["urun_cm"], hip["vucut_cm"], hip["ham_pay"]) == (78.0, 89.0, -11.0)
    assert hip["etiket"] == "tam" and hip["kaynak"] == "tablo"
    assert r["design_stretch"] == pytest.approx((87 - 78) / 87, abs=1e-3)
    waist = _zone(r, "BEL")
    assert r["waist_basis"] == "doğal bel" and waist["vucut_cm"] == 60.0 and waist["ham_pay"] == 11.0
    assert r["recommended"] in ("XS", "S", "M")


def test_tshirt_m_chest_plus_20_is_loose():
    r = compute_fit_zones(TEE, "M", U1, "upper_body", fit_type="Regular", product_name=TEE["product_name"])
    chest = _zone(r, "GÖĞÜS")
    assert chest["ham_pay"] == 20.0 and chest["etiket"] in ("bol", "rahat") and chest["kaynak"] == "tablo"
    assert _zone(r, "BEL")["kaynak"] == "≈ tahmin"   # tişört tablosunda bel yok → kalıp tahmini


def test_mom_jean_hip_relaxed_and_waist_loose_at_natural_waist():
    r = compute_fit_zones(MOM, "M", U1, "lower_body", fit_type="Mom Fit", product_name=MOM["product_name"])
    hip, waist = _zone(r, "KALÇA"), _zone(r, "BEL")
    assert hip["ham_pay"] == 8.0 and hip["etiket"] == "rahat"
    assert waist["vucut_cm"] == 60.0 and waist["ham_pay"] == 16.0 and waist["etiket"] == "bol"
    assert r["design_stretch"] == 0.0


def test_mid_rise_waist_measured_at_band_height():
    rec = dict(SKINNY, product_name="Skinny Fit Normal Bel Jean")
    r = compute_fit_zones(rec, "M", U1, "lower_body", fit_type="Bodycon", fabric_stretch="Az Esnek (%2-3 Likra)",
                          product_name=rec["product_name"])
    assert r["waist_basis"] == "kemer hizası" and 60.0 < _zone(r, "BEL")["vucut_cm"] < 89.0


def test_missing_user_measure_is_reported_not_invented():
    r = compute_fit_zones(SKINNY, "M", {"waist": 60.0}, "lower_body", fit_type="Bodycon",
                          product_name=SKINNY["product_name"])
    hip = _zone(r, "KALÇA")
    assert hip["kaynak"] == "veri yok" and hip["etiket"] is None and hip["etkin_pay"] is None


def test_heatmap_zones_give_same_labels_as_fit_zones():
    """Isı haritası (FitHeatmapNode._zones) aynı ürün ölçüleri + esneme + bel hizasıyla aynı etiketleri vermeli."""
    from vton.nodes.heatmap import FitHeatmapNode, ease_label
    from vton.category_router import CategoryRouter

    for rec, cat, fit, size in ((SKINNY, "lower_body", "Bodycon", "M"), (MOM, "lower_body", "Mom Fit", "M"),
                                (TEE, "upper_body", "Regular", "M")):
        r = compute_fit_zones(rec, size, U1, cat, fit_type=fit, fabric_stretch="Az Esnek (%2-3 Likra)",
                              product_name=rec["product_name"])
        g = {z["bolge"]: z["urun_cm"] for z in r["zones"]}
        em = {"garment_chest_3d_cm": g.get("GÖĞÜS", 0.0), "garment_waist_3d_cm": g["BEL"],
              "garment_hips_3d_cm": g["KALÇA"], "user_cm_per_pixel": 0.2}
        lm = SimpleNamespace(landmark=[SimpleNamespace(x=0.5, y=y) for y in
                                       [0.1] * 11 + [0.3, 0.3] + [0.4] * 10 + [0.55, 0.55, 0.75, 0.75, 0.95, 0.95]])
        route = CategoryRouter.resolve_route(cat)
        zones, _ = FitHeatmapNode._zones(route, lm, 1000, 600, em, U1, 3.0, "front",
                                         waist_body_cm=r["waist_body_cm"], stretch_frac=r["stretch_frac"])
        hm = {nm: (round(e, 1), ease_label(e, CategoryRouter.fit_key_of(fit), nm)) for nm, _, e, *_ in zones}
        for z in r["zones"]:
            assert hm[z["bolge"]] == (z["etkin_pay"], z["durum"]), (rec["product_name"], z)


def test_effective_ease_and_label_primitives():
    assert effective_ease(78, 89, 0.103) == pytest.approx(-1.833, abs=1e-2)
    assert effective_ease(80, 70, 0.1) == 10.0
    assert zone_label(-1.8, "skinny", "KALÇA") == ("tam", "Tam / Saran")
    assert zone_label(-5.0, "regular", "BEL")[0] == "dar"


# 3517702 benzeri: elbise tablosunda kalça yok (öğrenilmiş/fizik tahmini doldurur); 3511187 benzeri: tabloda XS yok,
# manken bedeni yok (kalıp bolluğu yolu).
DRESS = {
    "product_name": "Poplin Midi Elbise",
    "model_gt": {"height_cm": 175.0, "chest_cm": 82.0, "waist_cm": 62.0, "hip_cm": 87.0, "worn_size": "S"},
    "size_table": {"36": {"Göğüs": 45.0, "Bel": 35.5}, "38": {"Göğüs": 47.0, "Bel": 37.5},
                   "40": {"Göğüs": 49.5, "Bel": 40.0}, "42": {"Göğüs": 52.5, "Bel": 43.0}},
}
FLARE = {
    "product_name": "Crop Flare Fit Orta Bel Jean",
    "model_gt": {"chest_cm": 83.0, "waist_cm": 63.0, "hip_cm": 88.0, "worn_size": None},
    "size_table": {"36": {"Bel": 35.5, "Basen": 42.0}, "38": {"Bel": 37.5, "Basen": 44.0},
                   "40": {"Bel": 39.5, "Basen": 46.0}, "42": {"Bel": 41.5, "Basen": 48.0},
                   "46": {"Bel": 47.5, "Basen": 54.0}},
}


def _engine_recommendation(rec, cat, fit, stretch):
    from vton.category_router import CategoryRouter
    from vton.engine import VTONEngine
    from vton.garment_dims import GarmentDimsResolver

    e = VTONEngine.__new__(VTONEngine)
    e.router = CategoryRouter(gender="Kadın")
    r = GarmentDimsResolver(rec, use_ml=False)
    e.router.garment_dims_resolver = r if r.active else None
    e.last_dims_resolver = r
    worn = (rec.get("model_gt") or {}).get("worn_size") or "M"
    return e.recommend_for_product(cat, fit, stretch, "Kadın", U1, worn, 0.1, "M")


@pytest.mark.parametrize("rec,cat,fit", [(DRESS, "full_body", "Oversize"), (FLARE, "lower_body", "Regular"),
                                         (SKINNY, "lower_body", "Bodycon"), (MOM, "lower_body", "Mom Fit")])
def test_fit_zones_recommendation_equals_engine(rec, cat, fit):
    """Web (compute_fit_zones) ile motor (recommend_for_product) aynı girdide aynı öneriyi vermeli (2026-12-06:
    poplin elbise web L / motor M — tabloda olmayan kalça; flare jean web XL / motor XS — satılmayan beden)."""
    stretch = "Az Esnek (%2-3 Likra)"
    eng = _engine_recommendation(rec, cat, fit, stretch)
    fz = compute_fit_zones(rec, "M", U1, cat, fit_type=fit, fabric_stretch=stretch, use_ml=False)
    assert eng is not None and (fz["recommended"], fz["costs"]) == eng


def test_recommendation_only_among_sizes_the_product_sells():
    """3511187: tabloda 34/XS yok; motor XS'in tahmini ölçüsüyle (kalça L'den büyük, saçma) XS önerdi."""
    fz = compute_fit_zones(FLARE, "M", U1, "lower_body", fit_type="Regular", use_ml=False)
    assert "XS" not in fz["costs"] and fz["recommended"] in ("S", "M", "L", "XL", "XXL")


def test_zone_uses_same_garment_value_as_engine_chart_when_table_lacks_it():
    fz = compute_fit_zones(DRESS, "M", U1, "full_body", fit_type="Oversize", use_ml=False)
    hip = next(z for z in fz["zones"] if z["bolge"] == "KALÇA")
    assert hip["kaynak"] == "≈ tahmin" and hip["urun_cm"] == fz["chart"]["M"]["hips_3d_cm"]
