"""Bağlantıdan ürün çekme işçisi (alt süreç).

DeFacto: ürün numarası veri setinde varsa yerelden, ağsız ve kilitsiz içe aktarılır. Yoksa ve Trendyol
bağlantısıysa kilit altında projenin kazıyıcısı çağrılır (gerçek ağ çekişi geliştirmede denenmedi).
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

from .. import catalog, config, media
from ..lock import goruntu_lock
from ..names import slug_title
from ..store import now_iso


def _prog(path: str):
    def w(p, msg, waiting=False):
        Path(path).write_text(json.dumps({"progress": p, "message": msg, "waiting": waiting}, ensure_ascii=False),
                              encoding="utf-8")
    return w


def local_product(pid: str):
    rec = catalog.record(pid)
    s = catalog.summarize_record(pid, rec) if rec else None
    if s is None:
        return None
    s.update({"analysis": {}, "added_at": now_iso(), "image_root": f"ds/{pid}", "cutout": None,
              "colors": [], "size_table": rec.get("size_table") or {}, "worn_size": None,
              "model": {}, "composition": None, "garment_type": rec.get("garment_type")})
    return s


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    argv = argv or sys.argv[1:]
    job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    outp, prog = Path(argv[1]), _prog(argv[2])
    url = job["url"]
    res: dict = {}
    code = 0
    try:
        prog(0.05, "Bağlantı çözümleniyor")
        m = re.search(r"-(\d{6,})(?:\?|$|/)", url) or re.search(r"-p-(\d{6,})", url)
        pid = m.group(1) if m else None
        prod = local_product(pid) if pid and "defacto" in url.lower() else None
        if prod is None and "koton" in url.lower():
            km = re.search(r"-(\d{6,})", url)
            prod = local_product(f"koton_{km.group(1)}") if km else None
        if prod is not None:
            prog(0.6, "Veri setinde bulundu, yerelden içe aktarılıyor")
            th = media.resolve_virtual(prod["thumb"])
            if th:
                prod["colors"] = media.palette(th)
            res = {"product": prod, "source": "yerel veri seti"}
        elif "trendyol" in url.lower() or "defacto" in url.lower():
            from vton.paths import goruntu

            with goruntu_lock(purpose="kabin360 bağlantıdan çekme",
                              on_wait=lambda i: prog(0.05, "Sırada: paylaşılan klasör başka bir işte", True)):
                prog(0.2, "Ürün sayfası çekiliyor")
                if "defacto" in url.lower():
                    from vton.scraper.defacto import defacto_otonom_boru_hatti as run
                else:
                    from vton.scraper.pipeline import vton_otonom_boru_hatti as run
                try:
                    out = run(url)
                except Exception as e:  # noqa: BLE001
                    if type(e).__name__ == "DeFactoAccessError" or "engellen" in str(e).lower() or "403" in str(e):
                        raise RuntimeError("Site şu an erişimi kısıtlıyor; daha sonra tekrar dene.") from e
                    raise
                if not out:
                    raise RuntimeError("Ürün sayfasından görsel alınamadı; bağlantıyı kontrol et ya da daha sonra tekrar dene.")
                pid = pid or re.sub(r"\W+", "_", slug_title(url))[:40]
                d = config.PRODUCTS_DIR / pid
                d.mkdir(parents=True, exist_ok=True)
                images = {}
                for k, f in (("olcu_ref", "olcu_ref.jpg"), ("on", "on.jpg"), ("arka", "arka.jpg"), ("yan", "yan.jpg")):
                    if Path(goruntu(f)).exists():
                        shutil.copyfile(goruntu(f), d / f)
                        images[k] = f
                # DeFacto hattı sözlük döndürür (`product_record`), Trendyol hattı (…, kayıt) demeti
                rec = out.get("product_record") if isinstance(out, dict) else (
                    out[1] if isinstance(out, tuple) and len(out) > 1 and isinstance(out[1], dict) else {})
                rec = dict(rec or {})
                rec["images"] = images
                gt = rec.get("garment_type") or config.GARMENT_TYPES["ust"]
                cat = config.category_of(gt)
                table = rec.get("size_table") or {}
                prod = {"id": pid, "source": "Trendyol" if "trendyol" in url.lower() else "DeFacto",
                        "name": rec.get("product_name") or slug_title(url), "raw_name": rec.get("product_name"),
                        "category": cat,
                        "sub": "pantolon" if "Pantolon" in str(gt) else ("etek" if "Etek" in str(gt) else ("elbise" if cat == "elbise" else "ust")),
                        "garment_type": gt, "fit": rec.get("fit_type_app") or config.FIT_TYPES[1],
                        "stretch": rec.get("fabric_stretch_app") or config.STRETCH_TYPES[1],
                        "gender": rec.get("gender") or "", "url": url, "image_root": f"data/products/{pid}", "images": images,
                        "thumb": f"data/products/{pid}/{images.get('on', 'on.jpg')}",
                        "model_photo": f"data/products/{pid}/{images['olcu_ref']}" if "olcu_ref" in images else None,
                        "cutout": None, "colors": [], "has_table": bool(table),
                        "sizes": list(table.keys()) or config.SIZES, "size_table": table, "analysis": {},
                        "added_at": now_iso()}
                (d / "ground_truth.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                res = {"product": prod, "source": "ağ"}
        else:
            raise RuntimeError("Desteklenen mağazalar: DeFacto, Trendyol, Koton")
        prog(1.0, "Ürün eklendi")
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        res, code = {"error": str(e)}, 1
    outp.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
