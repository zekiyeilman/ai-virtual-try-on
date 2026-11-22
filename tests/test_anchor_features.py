"""Çapa + Kademe ek öznitelikleri: ürün adı kelimeleri ve benzer ürün (kNN) — sızıntı yok."""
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
