"""goruntu/ paylaşılan çalışma alanı kilidi — scripts/kabin_test.py ile aynı sözleşme.

out/goruntu.lock atomik (O_EXCL) oluşturulur, içine {"pid", "owner", "t"} yazılır; değişiklik zamanı
LOCK_STALE_S'den eski kilit çökmüş işten kalmıştır ve yok sayılır. Uzun HD işlerinde kilit eskimiş sanılmasın
diye tutan taraf dosyanın zamanını düzenli tazeler (heartbeat). Yalnız kendi kilidimizi sileriz.
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Iterator, Optional

from . import config

OWNER = "kabin360-web"


class LockTimeout(TimeoutError):
    pass


def read_lock(path: Path = None) -> Optional[dict]:
    path = Path(path or config.GORUNTU_LOCK)
    try:
        info = json.loads(path.read_text(encoding="utf-8") or "{}")
    except FileNotFoundError:
        return None
    except Exception:
        info = {}
    try:
        info["age_s"] = round(time.time() - path.stat().st_mtime, 1)
    except FileNotFoundError:
        return None
    return info


def is_stale(path: Path, stale_s: float) -> bool:
    try:
        return time.time() - path.stat().st_mtime > stale_s
    except FileNotFoundError:
        return False


def try_acquire(path: Path, owner: str = OWNER, purpose: str = "") -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    try:
        os.write(fd, json.dumps({"pid": os.getpid(), "owner": owner, "t": time.time(), "purpose": purpose}).encode())
    finally:
        os.close(fd)
    return True


def release(path: Path) -> None:
    """Yalnız bu sürecin kilidi silinir."""
    info = read_lock(path)
    if info is not None and info.get("pid") not in (None, os.getpid()):
        return
    try:
        os.remove(str(path))
    except FileNotFoundError:
        pass


@contextlib.contextmanager
def goruntu_lock(path: Optional[Path] = None, wait_s: float = 4 * 3600, poll_s: float = 3.0,
                 stale_s: float = None, purpose: str = "", on_wait: Optional[Callable[[dict], None]] = None,
                 heartbeat_s: float = 60.0) -> Iterator[None]:
    path = Path(path or config.GORUNTU_LOCK)
    stale_s = config.LOCK_STALE_S if stale_s is None else stale_s
    t0 = time.time()
    while True:
        if try_acquire(path, purpose=purpose):
            break
        if is_stale(path, stale_s):
            try:
                os.remove(str(path))
            except FileNotFoundError:
                pass
            continue
        if time.time() - t0 > wait_s:
            raise LockTimeout(f"goruntu/ kilidi {wait_s:.0f} sn içinde boşalmadı: {path}")
        if on_wait is not None:
            on_wait(read_lock(path) or {})
        time.sleep(poll_s)
    stop = threading.Event()

    def beat():
        while not stop.wait(heartbeat_s):
            try:
                os.utime(str(path), None)
            except FileNotFoundError:
                return

    th = threading.Thread(target=beat, daemon=True)
    th.start()
    try:
        yield
    finally:
        stop.set()
        release(path)
