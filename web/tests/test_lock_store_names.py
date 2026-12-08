import json
import os
import time
from pathlib import Path

import pytest

from web.backend import lock
from web.backend.names import clean_name


def test_lock_acquire_release(tmp_path):
    p = tmp_path / "l.lock"
    with lock.goruntu_lock(p, wait_s=1):
        assert json.loads(p.read_text())["pid"] == os.getpid()
        assert lock.try_acquire(p) is False
    assert not p.exists()


def test_lock_stale_is_taken_over(tmp_path):
    p = tmp_path / "l.lock"
    p.write_text(json.dumps({"pid": 1, "owner": "x", "t": 0}))
    old = time.time() - 3600
    os.utime(p, (old, old))
    with lock.goruntu_lock(p, wait_s=2, poll_s=0.1, stale_s=1800):
        assert json.loads(p.read_text())["pid"] == os.getpid()


def test_lock_not_release_foreign(tmp_path):
    p = tmp_path / "l.lock"
    p.write_text(json.dumps({"pid": 4242424, "owner": "x", "t": time.time()}))
    lock.release(p)
    assert p.exists()


def test_lock_timeout(tmp_path):
    p = tmp_path / "l.lock"
    p.write_text(json.dumps({"pid": 4242424, "owner": "x", "t": time.time()}))
    with pytest.raises(lock.LockTimeout):
        with lock.goruntu_lock(p, wait_s=0.3, poll_s=0.1):
            pass


def test_store_atomic_roundtrip(env):
    from web.backend.store import get_store, reset_store_for_tests
    st = get_store()
    st.put("profiles", "a", {"id": "a"})
    reset_store_for_tests()
    assert get_store().get("profiles", "a") == {"id": "a"}
    assert not list(Path(st.path).parent.glob("*.tmp*"))


def test_clean_name_fixes_dotless_i():
    assert "ı" not in clean_name("Slım Fıt Dar Paça Şort") or "Slim" in clean_name("Slım Fıt Dar Paça Şort")
