"""Manken Bedeni + Beden Farkı ek öznitelikleri: ürün adı kelimeleri ve benzer ürün (kNN) — sızıntı yok."""
import numpy as np
import pandas as pd

from vton.anchor_grade import knn_features, name_flags


def test_name_flags_fold_turkish_letters():
    f = name_flags("Wıde Leg Yüksek Bel Geniş Paça Jean")
    assert f["kw_wide"] == 1.0 and f["kw_high_rise"] == 1.0
    assert f["kw_skinny"] == 0.0
    assert name_flags(None)["kw_wide"] == 0.0
    assert name_flags("Kısa Kollu Tişört")["kw_short_sleeve"] == 1.0


def test_knn_feature_never_uses_the_product_itself():
    """A ile B'nin görüntüsü aynı, C ve D farklı. A'nın komşu özniteliği B'nin ölçüsünü vermeli, kendi ölçüsünü
    (gerçek değer) asla içermemeli."""
    pids = ["A", "B", "C", "D"]
    gt = {"A": 50.0, "B": 60.0, "C": 80.0, "D": 90.0}
    rows = pd.DataFrame({
        "product_id": pids, "category": "upper_body", "measure": "chest_width_cm", "system": "alpha",
        "delta": 0.0, "gt_cm": [gt[p] for p in pids], "phys_anchor": 55.0,
    })
    E = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    feat = knn_features(rows, rows, grades={}, emb_pids=pids, E=E, k=1)
    assert feat[0, 0] == 60.0                  # A → B
    assert feat[1, 0] == 50.0                  # B → A
    assert not np.any(feat[:, 0] == np.array([gt[p] for p in pids]))  # hiçbir ürün kendi ölçüsünü görmez


def test_missing_embedding_uses_typical_neighbour_not_nan():
    """Kök neden (2026-12-05): manken fotoğrafı (olcu_ref) yokken ürün gömmesi de yok → kNN öznitelikleri NaN.
    Model eğitimde kNN'i hiç eksik görmedi; üst giyim göğsü tablo 76–118 iken 142–152 cm tahmin edildi.
    Gömme yoksa kNN öznitelikleri aynı (kategori, ölçü) grubunun tipik komşusuyla (eğitim medyanı) doldurulur."""
    from vton.anchor_grade import KNN_FEATURES, AnchorGradeModel

    rng = np.random.default_rng(0)
    pids = [f"p{i}" for i in range(12)]
    E = rng.normal(size=(12, 8)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    pm = pd.DataFrame({"category": "upper_body", "measure": "chest_width_cm", "product_id": pids,
                       "anchor_obs": np.linspace(45, 56, 12), "resid": np.linspace(-2, 2, 12)})
    seen = {}

    class Pipe:
        def predict(self, X):
            seen["X"] = X.copy()
            return np.full(len(X), 50.0)

    m = AnchorGradeModel({"pipeline": Pipe(), "grades": {}, "extra": KNN_FEATURES,
                          "knn": {"pids": pids, "E": E, "pm": pm}})
    base = {"category": "upper_body", "sub_category": "tshirt", "fit_type": "regular", "gender": "Kadın",
            "elastane_pct": 0.0, "model_height": 176, "model_chest": 84, "model_waist": 62, "model_hip": 90}
    m.predict(base, {}, {"chest_width_cm": 50.0}, 0.0, embedding=None)
    knn = seen["X"][KNN_FEATURES].to_numpy(float)
    assert np.isfinite(knn).all()
    assert 45 <= knn[0, 0] <= 56                      # tipik komşu çapası, eğitim aralığında


def test_anchor_source_without_model_photo_is_marked_low_confidence(monkeypatch):
    """Manken fotoğrafı yokken tahmin tipik komşuyla yapılır, fotoğraflıdan belirgin kötü (±%5 isabet %54 → %31):
    kaynak etiketi bunu söyler ki arayüz düşük güvenli değeri tablo değeri gibi göstermesin."""
    import vton.garment_dims as gd
    from vton.category_router import CategoryRouter

    class Stub:
        def predict(self, base, photo, measures, delta, **kw):
            return {m: 50.0 for m in measures}

    rec = {"model_gt": {"worn_size": "M", "chest_cm": 84, "waist_cm": 62, "hip_cm": 90, "height_cm": 176}}
    R = gd.GarmentDimsResolver(rec, use_ml=False)
    R.anchor = Stub()
    phys = {"chest_3d": 100.0, "waist_3d": 84.0, "hips_3d": 104.0, "length_cm": 66.0}
    out, src = R.resolve(CategoryRouter.resolve_route("Üst Giyim"), "Regular", "%2-3 Az Esnek", "Kadın", "M", 0.0,
                         phys)
    assert src["chest_3d"].startswith(gd.SOURCE_ANCHOR) and "fotoğrafsız" in src["chest_3d"]


def test_no_photo_and_no_embedding_uses_dedicated_nophoto_pipeline_when_saved():
    """Fotoğrafsız + gömmesiz sorguda, CV'de daha iyi çıkıp kaydedildiyse ayrı fotoğrafsız model kullanılır;
    fotoğraf ya da gömme varsa ana model."""
    from vton.anchor_grade import AnchorGradeModel

    class Pipe:
        def __init__(self, v):
            self.v = v

        def predict(self, X):
            return np.full(len(X), self.v)

    base = {"category": "upper_body", "sub_category": "tshirt", "fit_type": "regular", "gender": "Kadın",
            "elastane_pct": 0.0, "model_height": 176, "model_chest": 84, "model_waist": 62, "model_hip": 90}
    m = AnchorGradeModel({"pipeline": Pipe(50.0), "grades": {}, "extra": [],
                          "nophoto": {"pipeline": Pipe(40.0), "extra": []}})
    assert m.predict(base, {}, {"chest_width_cm": 50.0}, 0.0)["chest_width_cm"] == 40.0
    assert m.predict(base, {"ph_chest_cm": 48.0}, {"chest_width_cm": 50.0}, 0.0)["chest_width_cm"] == 50.0
    assert AnchorGradeModel({"pipeline": Pipe(50.0), "grades": {}}).predict(
        base, {}, {"chest_width_cm": 50.0}, 0.0)["chest_width_cm"] == 50.0


def test_choose_nophoto_reads_cv_report_keys():
    """2026-12-05 eğitimi: seçim yanlış anahtarlara baktı ('deployed_nophoto'), CV'de %62,7 > %50,0 olmasına rağmen
    fotoğrafsız model kaydedilmedi. Rapor anahtarları 'anchor_grade_<çeşit>'."""
    from vton.anchor_grade import choose_nophoto

    rep = {"anchor_grade_nophoto_names": {"hit5_pct": 62.7}, "anchor_grade_deployed_nophoto": {"hit5_pct": 50.0}}
    assert choose_nophoto(rep) == "nophoto_names"
    rep["anchor_grade_deployed_nophoto"]["hit5_pct"] = 70.0
    assert choose_nophoto(rep) == "deployed_nophoto"
    assert choose_nophoto({}) is None


def test_numeric_sizes_of_one_product_share_one_system():
    """Hata analizi (2026-12-05): inç jean 28/30/32/34'te 28–30 'inch', 32+ 'eu' sayıldı → manken 28 giyerken 32/34'ün
    beden farkı NaN, çapraz sistem satırları %14 isabet (2458 satır, ~3,3 puan kayıp). Ürünün sayısal bedenlerinde
    inç varsa hepsi inç (konum = sayı); manken bedeni de aynı sisteme çekilir."""
    from vton.anchor_grade import harmonize_numeric_systems

    df = pd.DataFrame({"product_id": ["j"] * 4 + ["e"] * 2,
                       "size_raw": ["28", "30", "32", "34", "36", "38"],
                       "system": ["inch", "inch", "eu", "eu", "eu", "eu"],
                       "pos": [28.0, 30.0, 16.0, 17.0, 18.0, 19.0],
                       "worn_system": ["inch"] * 4 + ["eu"] * 2, "worn_pos": [28.0] * 4 + [18.0] * 2})
    out = harmonize_numeric_systems(df)
    j = out[out["product_id"] == "j"]
    assert (j["system"] == "inch").all() and j["pos"].tolist() == [28.0, 30.0, 32.0, 34.0]
    e = out[out["product_id"] == "e"]
    assert (e["system"] == "eu").all() and e["pos"].tolist() == [18.0, 19.0]     # saf EU ürün değişmez
    df2 = df[df["product_id"] == "j"].assign(worn_system="eu", worn_pos=16.0)   # manken '32' (eu sanıldı)
    w = harmonize_numeric_systems(df2)
    assert (w["worn_system"] == "inch").all() and (w["worn_pos"] == 32.0).all()


def test_per_category_model_routes_rows_by_category():
    """Tur 3 (2026-12-05): kategori başına ayrı çapa modeli CV'de %68,3 → %69,2. Sarmalayıcı satırı kendi kategorisinin
    modeline yollar; görülmemiş kategori en büyük kategorinin modeline düşer."""
    from vton.anchor_grade import CategoryModel

    class Pipe:
        def __init__(self, v):
            self.v = v

        def predict(self, X):
            return np.full(len(X), self.v)

    m = CategoryModel({"upper_body": Pipe(1.0), "lower_body": Pipe(2.0)}, fallback="upper_body")
    X = pd.DataFrame({"category": ["lower_body", "upper_body", "full_body", "lower_body"], "x": [0, 0, 0, 0]})
    assert m.predict(X).tolist() == [2.0, 1.0, 1.0, 2.0]
