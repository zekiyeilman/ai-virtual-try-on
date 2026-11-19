"""Beden duyarlı VTON benchmark'ı (yalnız CPU): kazınmış DeFacto ground truth'una karşı.

Önce veri seti:   python -m vton.scraper.defacto --category kadin-tisort --category kadin-pantolon --limit 20
Sonra benchmark:  python evaluate_benchmark.py [--root dataset/defacto] [--out out/benchmark] [--limit N]

Çıktılar (--out): benchmark_rows.csv (ürün başına), benchmark_summary.csv (MAE/RMSE/bias/±%5 —
kategori ve kalıp tipine göre), fit_offset_suggestions.csv (kalıp bolluğu düzeltme önerileri), summary.json.
Ayrıntı: vton/evaluation.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from vton.evaluation import format_console, run_benchmark
from vton.paths import PROJECT_ROOT
from vton.scraper.defacto import DEFACTO_DATASET_DIR


def _json_safe(obj):
    """NaN → null (geçerli JSON)."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DEFACTO_DATASET_DIR, help="ground_truth.json içeren ürün klasörleri")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "out" / "benchmark")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-body", action="store_true", help="Fotoğraftan vücut ölçeğini atla (hızlı)")
    args = ap.parse_args()

    if not any(Path(args.root).glob("*/ground_truth.json")):
        print(f"Veri seti bulunamadı: {args.root}\nÖnce: python -m vton.scraper.defacto --category kadin-tisort")
        return 1
    result = run_benchmark(args.root, args.out, limit=args.limit, with_body=not args.no_body)
    print(format_console(result))
    clean = _json_safe({k: v for k, v in result.items() if k not in ("rows", "garment_rows")})
    (args.out / "summary.json").write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nCSV/JSON çıktıları: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
