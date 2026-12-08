import numpy as np

from web.backend.mannequin.geometry import row_runs, se_perimeter, solve_shape
from web.backend.mannequin.registration import ViewReg


def test_row_runs():
    m = np.zeros((3, 10), bool)
    m[0, 2:5] = True
    m[0, 7:9] = True
    m[2, :] = True
    r = row_runs(m)
    assert r[0].tolist() == [[2, 5], [7, 9]]
    assert len(r[1]) == 0
    assert r[2].tolist() == [[0, 10]]


def test_se_perimeter_matches_ramanujan():
    a, b = 18.0, 11.0
    h = ((a - b) / (a + b)) ** 2
    ram = np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))
    assert abs(float(se_perimeter(a, b, 2.0)) - ram) < 0.05


def test_solve_shape_hits_target():
    for target in (86.0, 92.0, 100.0):
        n, k = solve_shape(17.0, 10.0, target)
        assert abs(float(se_perimeter(17.0, 10.0 * k, n)) - target) < 0.05


def test_registration_roundtrip_and_mirror():
    for flip in (False, True):
        r = ViewReg("on", 800, 1200, 7.0, 400.0, flip, [100.0, 600.0, 1100.0], [170.0, 90.0, 5.0])
        xs = np.array([-20.0, 0.0, 13.5])
        assert np.allclose(r.col_to_cm(r.cm_to_col(xs)), xs)
        ys = np.array([10.0, 80.0, 160.0])
        assert np.allclose(r.row_to_cm(r.cm_to_row(ys)), ys)
    a = ViewReg("on", 800, 1200, 7.0, 400.0, False, [0, 1], [2, 1])
    b = ViewReg("arka", 800, 1200, 7.0, 400.0, True, [0, 1], [2, 1])
    assert np.allclose(a.col_to_cm([500]), -b.col_to_cm([500]))
