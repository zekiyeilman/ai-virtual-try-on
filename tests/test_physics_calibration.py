"""Fizik sapma düzeltmesi: yalnız CV'de isabeti artıran gruplar kaydedilir ve uygulanır."""
import numpy as np

from vton.physics_calibration import calibrate, fit_calibration


def _rows(category, measure, fit, bias, n_prod=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_prod):
        true = 45.0 + rng.normal(0, 2.0)
        for s in range(3):
            gt = true + 2.0 * s
            rows.append({"product_id": f"{category}{fit}{p}", "category": category, "measure": measure,
                         "fit_type": fit, "gt_cm": gt, "pred_cm": gt + bias + rng.normal(0, 0.4)})
    return rows


def test_biased_group_is_corrected_unbiased_group_is_left_alone(tmp_path):
    rows = _rows("full_body", "chest_width_cm", "Regular", bias=6.0) + \
        _rows("upper_body", "chest_width_cm", "Regular", bias=0.0, seed=1)
    path = tmp_path / "cal.json"
    rep = fit_calibration(rows, path=path)
    import json

    groups = json.loads(path.read_text(encoding="utf-8"))["groups"]
    assert "full_body|chest_width_cm|Regular" in groups          # +6 cm sapma: düzeltme isabeti artırır
    assert "upper_body|chest_width_cm|Regular" not in groups     # sapmasız: dokunulmaz
    assert rep["hit5_calibrated"] > rep["hit5_raw"]
    fixed = calibrate("full_body", "chest_width_cm", "Regular", 51.0, groups)
    assert abs(fixed - 45.0) < 1.0
    assert calibrate("upper_body", "chest_width_cm", "Regular", 51.0, groups) == 51.0
