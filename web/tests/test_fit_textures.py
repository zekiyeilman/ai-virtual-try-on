import numpy as np

from web.backend import fit
from web.backend.mannequin.registration import ViewReg
from web.backend.mannequin.segment import texture_mask
from web.backend.mannequin.textures import ERODE_PX, warp_view


def _analysis():
    row = lambda g, b: [{"zone": "Göğüs", "key": "chest", "garment_cm": g, "body_cm": b, "ease_cm": g - b,  # noqa: E731
                         "status": "bol"}]
    by = {"S": row(108, 92), "M": row(112, 92), "XL": row(124, 92)}
    return {"recommended": "M", "by_size": by, "model_look": {"size": "XL", "worn": "S", "model_chest": 78.0}}


def test_why_is_consistent_and_numeric():
    w = fit.summarize(_analysis(), "M", None)["why"]
    assert "+20 cm" in w                      # önerilen bedendeki pay
    assert "S giymiş" in w and "+30 cm" in w  # mankendeki pay = 108 - 78
    assert "XL (+32 cm" in w                  # mankenle aynı bolluğu veren beden
    assert "önerimizle aynı" in w


def test_why_when_other_size_selected():
    w = fit.summarize(_analysis(), "S", None)["why"]
    assert w.startswith("Önerimiz M (+20 cm pay)")


def test_warp_view_alpha_erodes_edge():
    reg = ViewReg("on", 100, 200, 1.0, 50.0, False, [0.0, 199.0], [199.0, 0.0])
    img = np.full((200, 100, 3), 120, np.uint8)
    mask = np.zeros((200, 100), bool)
    mask[:, 30:70] = True
    tex = warp_view(img, reg, (-50.0, 50.0), (0.0, 199.0), mask, tex_h=200, band_px=50)
    assert tex.shape[2] == 4
    a = tex[..., 3]
    assert a[100, 50] == 255 and a[100, 5] < 20
    edge = np.flatnonzero(a[100] > 127)
    assert edge.min() >= 30 + ERODE_PX - 3       # kenar içeri aşındı


def test_texture_mask_drops_lower_arm_in_side_view():
    lab = np.zeros((200, 100), np.uint8)
    lab[20:180, 40:60] = 6          # gövde/pantolon
    lab[40:160, 60:70] = 14         # kol (yanda)
    m = texture_mask(lab, "yan")
    assert m[50, 65] and not m[150, 65]


def test_photoless_estimate_marked_approximate():
    from web.backend import fit

    rows = [{"measure": "Göğüs", "used": 50.0, "body": 45.0, "used_src": "Manken Bedeni + Beden Farkı (fotoğrafsız: düşük güven)"},
            {"measure": "Bel", "used": 48.0, "body": 40.0, "used_src": "ürün ölçü tablosu"}]
    out = {r["zone"]: r["source"] for r in fit.normalize_rows(rows, None)}
    assert out == {"Göğüs": "yaklasik", "Bel": "tablo"}


def test_effective_ease_matches_heatmap_rule():
    from web.backend import fit

    assert fit.effective_ease_cm(12.0, "Az Esnek (%2-3 Likra/Süprem)") == 12.0          # pozitif bolluk aynen
    assert fit.effective_ease_cm(-19.0, "Az Esnek (%2-3 Likra/Süprem)") == -17.5       # esneklik payı toleransın yarısı
    assert fit.effective_ease_cm(-1.0, "Yüksek Esnek (Tayt/Likralı)") == 0.0            # darlığı en çok 0'a çeker
    out = fit.with_effective({"M": [{"key": "chest", "ease_cm": -4.0}, {"key": "length", "garment_cm": 60}]}, None)
    assert out["M"][0]["eff_ease_cm"] == -4.0 and "eff_ease_cm" not in out["M"][1]


def test_zones_for_uses_single_source():
    """3B Uyum/panel verisi vton.fit_zones'tan gelir: skinny jean 3213387 M → kalça tam/saran, bel çok bol, öneri XS."""
    from web.backend import catalog, fit

    rec = catalog.record("3213387")
    if not rec:
        return
    z = fit.zones_for(rec, {"chest": 92, "waist": 60, "hips": 89}, ["M"])["M"]
    by = {r["bolge"]: r["durum"] for r in z["zones"]}
    assert by == {"BEL": "Çok Bol", "KALÇA": "Tam / Saran"} and z["recommended"] == "XS"
