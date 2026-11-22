"""Veri setindeki görsel yön etiketlerini site etiketine göre onarır (2026-11-20 hatası).

Hata: düz zemin görselleri kalite puanına göre sıralanıp ilki 'duz_on' sayılıyordu; arka daha düzgün
serilmişse ön/arka ters kaydediliyordu. Manken görsellerinde de sınıflandırıcı (özellikle 'yan') yanılıyordu.

Her ürün için `image_routing` içindeki kayıtlı sınıflandırma + site etiketiyle `select_views` yeniden
çalıştırılır. Seçim değişmişse yalnız o ürünün görselleri CDN'den (statik görsel sunucusu, ana site değil)
yeniden indirilir, eski adlar silinir, `ground_truth.json` güncellenir ve `photo_measure.json` önbelleği
silinir (bir sonraki '③ Modelleri Eğit' yeniden ölçer).

    python scripts/repair_view_labels.py            # deneme: ne değişeceğini yazar
    python scripts/repair_view_labels.py --apply    # uygular
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from vton.scraper.defacto import DEFACTO_DATASET_DIR, DeFactoScraper, select_views  # noqa: E402
from vton.scraper.view_classifier import ViewResult  # noqa: E402

VIEW_NAMES = ("on", "arka", "yan", "olcu_ref", "duz_on", "duz_arka")
_VR_FIELDS = ("view", "full_body", "score", "sigma_border", "shoulder_torso_ratio", "face_visibility")


def rescore_flats(rec: dict, s: DeFactoScraper, cache: dict) -> int:
    """Eski (yalnız renk eşiği) maskeyle düşük puan almış ya da hiç puanlanmamış düz zemin görsellerini CDN'den
    indirip yeni maskeyle yeniden puanlar; `image_routing[i]['flat_quality']` güncellenir."""
    from vton.photo_measure import MIN_QUALITY, flatlay_mask, flatlay_quality
    from vton.scraper.defacto import site_view

    n = 0
    for i, e in enumerate(rec.get("image_routing") or []):
        is_flat = e.get("view") == "flat_lay" or (site_view(e.get("site_perspective"))[0] or "").startswith("flat")
        if not is_flat or (e.get("flat_quality") is not None and e["flat_quality"] >= MIN_QUALITY):
            continue
        img = cache.get(e["url"])
        if img is None:
            img = s.gorsel_indir(e["url"])
            time.sleep(0.1)
            cache[e["url"]] = img
        if img is not None:
            e["flat_quality"] = round(float(flatlay_quality(flatlay_mask(img))["quality"]), 3)
            n += 1
    return n


def plan_for(rec: dict):
    """(eski {ad: idx}, yeni {ad: idx}) — kayıtlı sınıflandırmadan yeniden seçim."""
    routing = rec.get("image_routing") or []
    results, fq, site = [], {}, {}
    for i, e in enumerate(routing):
        site[i] = e.get("site_perspective")
        if "view" in e:
            results.append((i, ViewResult(**{k: e.get(k) for k in _VR_FIELDS})))
        if e.get("flat_quality") is not None:
            fq[i] = e["flat_quality"]
    old = {}
    for i, e in enumerate(routing):
        sa = e.get("saved_as")
        if sa:
            old[sa[:-4]] = i
    # saved_as tek ad tutar (ör. on + olcu_ref aynı görselse sonuncusu); eskiyi diskteki dosyalarla tamamla
    new = select_views(results, fq or None, site)
    return old, new


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--root", type=Path, default=DEFACTO_DATASET_DIR)
    args = ap.parse_args(argv)

    s = DeFactoScraper()   # yalnız CDN indirici (gorsel_indir) kullanılır; tarayıcı açılmaz
    img_cache: dict = {}
    changed, total, rescored = [], 0, 0
    for gt_path in sorted(Path(args.root).glob("*/ground_truth.json")):
        rec = json.loads(gt_path.read_text(encoding="utf-8"))
        if not rec.get("image_routing"):
            continue
        total += 1
        old, _ = plan_for(rec)
        rescored += rescore_flats(rec, s, img_cache)
        _, new = plan_for(rec)
        on_disk = {n for n in VIEW_NAMES if (gt_path.parent / f"{n}.jpg").exists()}
        # olcu_ref ile on aynı görselse saved_as yalnız birini tutar: diskteki adı eski seçime ekle
        if "olcu_ref" in on_disk and "on" in on_disk and "on" not in old and "olcu_ref" in old:
            old["on"] = old["olcu_ref"]
        diffs = {n: (old.get(n), new.get(n)) for n in VIEW_NAMES if old.get(n) != new.get(n)}
        if diffs:
            changed.append((gt_path.parent, rec, new, diffs))

    by_name = {}
    for _, _, _, diffs in changed:
        for n in diffs:
            by_name[n] = by_name.get(n, 0) + 1
    print(f"{total} ürün incelendi, {rescored} düz zemin görseli yeni maskeyle yeniden puanlandı, "
          f"{len(changed)} üründe seçim değişiyor. Ad başına: {by_name}")
    for pdir, _, _, diffs in changed[:15]:
        print(f"  {pdir.name}: " + ", ".join(f"{n} {a}→{b}" for n, (a, b) in diffs.items()))
    if not args.apply:
        print("Deneme modu: hiçbir dosya değişmedi. Uygulamak için --apply.")
        return 0

    done = 0
    for pdir, rec, new, diffs in changed:
        routing = rec["image_routing"]
        imgs = {}
        for name, idx in new.items():
            if idx not in imgs:
                url = routing[idx]["url"]
                imgs[idx] = img_cache[url] if img_cache.get(url) is not None else s.gorsel_indir(url)
                time.sleep(0.1)
        if any(img is None for img in imgs.values()):
            print(f"  {pdir.name}: görsel indirilemedi, atlandı")
            continue
        for n in VIEW_NAMES:
            f = pdir / f"{n}.jpg"
            if n not in new and f.exists():
                f.unlink()
        for e in routing:
            e.pop("saved_as", None)
        images = {}
        for name, idx in new.items():
            cv2.imwrite(str(pdir / f"{name}.jpg"), imgs[idx], [cv2.IMWRITE_JPEG_QUALITY, 94])
            images[name] = f"{name}.jpg"
            routing[idx]["saved_as"] = f"{name}.jpg"
        rec["images"] = images
        rec["view_labels_repaired"] = "2026-11-20"
        (pdir / "ground_truth.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        cache = pdir / "photo_measure.json"
        if cache.exists():
            cache.unlink()
        done += 1
    print(f"{done} ürün onarıldı.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
