"""DeFacto veri setindeki her ürün için fotoğraftan kıyafet ölçümü (çapa özniteliği) çıkarır.

Ürün başına `dataset/defacto/<id>/photo_measure.json` önbelleği yazar (yalnız eksik/eski sürüm ürünler işlenir),
sonra tümünü `out/benchmark/photo_features.csv` dosyasında birleştirir.

    python scripts/build_photo_features.py [--limit N] [--force]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vton.photo_features import build_all  # noqa: E402


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="Önbelleği yok say, yeniden ölç")
    args = ap.parse_args()
    df = build_all(limit=args.limit, force=args.force, progress=lambda i, n, pid: print(f"[{i}/{n}] {pid}", flush=True))
    print(f"{len(df)} ürün → out/benchmark/photo_features.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
