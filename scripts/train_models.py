"""Modelleri arayüzden bağımsız eğitir (VS Code / arayüz kapansa da devam eder).

    python scripts/train_models.py

İlerleme: out/train_models.log (her satır zaman damgalı). Bitince methods.json yazılır.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

LOG = ROOT / "out" / "train_models.log"
LOG.parent.mkdir(parents=True, exist_ok=True)


def say(frac: float, msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} [{frac * 100:5.1f}%] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> int:
    from vton.learning_pipeline import train_all

    say(0.0, "=== Eğitim başladı ===")
    t0 = time.time()
    try:
        train_all(progress=say)
    except Exception as e:  # noqa: BLE001 — hata günlüğe yazılır, süreç sessizce ölmez
        import traceback

        say(0.0, f"HATA: {e}")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        return 1
    say(1.0, f"=== Eğitim bitti ({(time.time() - t0) / 60:.1f} dk) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
