"""goruntu/ paylaşılan çalışma alanı kilidi: web arayüzünün deneme işi ile kabin_test aynı anda çalışınca
ürün görselleri birbirini eziyordu (2026-12-02). Aynı anda tek iş; çökmüş işten kalan eski kilit yok sayılır."""
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import kabin_test  # noqa: E402


def test_lock_acquired_and_released(tmp_path):
    p = str(tmp_path / "goruntu.lock")
    with kabin_test.goruntu_lock(p):
        assert os.path.exists(p)
    assert not os.path.exists(p)


def test_lock_waits_then_times_out_when_held(tmp_path):
    p = str(tmp_path / "goruntu.lock")
    open(p, "w").close()                     # başka bir iş tutuyor (taze)
    with pytest.raises(TimeoutError):
        with kabin_test.goruntu_lock(p, wait_s=0.2, poll_s=0.05):
            pass
    assert os.path.exists(p)                 # başkasının kilidi silinmez


def test_stale_lock_is_ignored(tmp_path):
    p = str(tmp_path / "goruntu.lock")
    open(p, "w").close()
    old = time.time() - kabin_test.LOCK_STALE_S - 10
    os.utime(p, (old, old))
    with kabin_test.goruntu_lock(p, wait_s=1, poll_s=0.05):
        assert os.path.exists(p)
    assert not os.path.exists(p)
