"""İlk açılış verisi: Kullanıcı 1 (ve varsa Kullanıcı 2) profili, kabin_test HD sonuçlarından 'Denediklerim',
örnek istek listesi, kombinler ve kombin günlüğü. Ağır işler (manken, uyum analizi, giydirilmiş gövdeler)
iş kuyruğuna bırakılır. Fiyat verisi yoktur; uydurulmaz."""
from __future__ import annotations

import json
import os
import re
import shutil
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import cv2

from . import catalog, config, media
from .names import display_name
from .store import Store, now_iso

USER1 = {"id": "u1", "name": "Kullanıcı 1", "subtitle": "İnce bel kadın manken", "gender": "Kadın",
         "height": 164.0, "chest": 92.0, "waist": 60.0, "hips": 89.0,
         "source_photos": {"on": "user_on.jpg", "arka": "user_arka.jpg", "yan": "user_yan.jpg"}}
USER2 = {"id": "u2", "name": "Kullanıcı 2", "subtitle": "Kıvrımlı kadın manken", "gender": "Kadın",
         "height": 170.0, "chest": 100.0, "waist": 84.0, "hips": 114.0,
         "source_photos": {"on": "user2_on.png", "arka": "user2_arka.png", "yan": "user2_yan.png"}}

OWNED = ("koton_4157796", "3212501", "3506498", "3295667", "3517702")

OUTFITS = [
    ("o_haftasonu", "Hafta Sonu Rahatlığı", [("koton_4157796", "M"), ("3340762", "M")], ["Günlük", "Hafta sonu"],
     "Bol tişört ve geniş paça: rahat ama dengeli bir silüet."),
    ("o_ofis", "Ofis Günü", [("3506498", "M"), ("3439647", "M")], ["İş"],
     "Klasik yaka gömlek, düz kesim pantolonla sade ve derli toplu."),
    ("o_aksam", "Akşam Yemeği", [("3517702", "M")], ["Davet", "Akşam"],
     "Poplin midi elbise; tek parça, hazırlığı en kısa kombin."),
    ("o_sehir", "Şehir Turu", [("3420726", "M"), ("3510195", "M")], ["Günlük", "Gezi"],
     "Nakışlı tişört ve A kesim etek: yürümeye uygun, hareketli."),
    ("o_kis", "Kış Katmanı", [("3295667", "M"), ("3212501", "M")], ["Günlük", "Kış"],
     "Triko kazak ve mom jean; soğuk günlerin temel ikilisi."),
]

DIARY = [  # (gün farkı bugüne göre, kombin, not, etiketler)
    (-14, "o_ofis", "Sunum günü — gömlek gün boyu rahattı.", ["İş"]),
    (-11, "o_haftasonu", "Pazar kahvaltısı.", ["Hafta sonu"]),
    (-8, "o_kis", "Soğuk ve rüzgârlı bir gün.", ["Kış"]),
    (-5, "o_sehir", "Müze gezisi, bütün gün yürüdük.", ["Gezi"]),
    (-3, "o_aksam", "Doğum günü yemeği.", ["Davet"]),
    (-1, "o_ofis", "Haftanın ilk toplantısı.", ["İş"]),
    (0, "o_kis", "Bugünün kombini.", ["Günlük"]),
    (3, "o_aksam", "Arkadaş buluşması (planlandı).", ["Davet"]),
    (10, "o_haftasonu", "Hafta sonu kaçamağı (planlandı).", ["Hafta sonu"]),
]


def _copy_photo(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in (".jpg", ".jpeg"):
        shutil.copyfile(src, dst)
    else:
        img = cv2.imread(str(src))
        if img is None:
            return False
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return True


def seed_profile(spec: dict) -> Optional[dict]:
    photos = {}
    for v, fname in spec["source_photos"].items():
        dst = config.PROFILES_DIR / spec["id"] / f"{v}.jpg"
        if dst.exists() or _copy_photo(config.GORUNTU_DIR / fname, dst):
            photos[v] = f"profiles/{spec['id']}/{v}.jpg"
    if "on" not in photos:
        return None
    p = {k: v for k, v in spec.items() if k != "source_photos"}
    p.update(photos=photos, created_at=now_iso(), mannequin={"status": "none"}, seeded=True)
    return p


def product_from_record(pid: str, rec: dict, source: Optional[str] = None) -> dict:
    s = catalog.summarize_record(pid, rec) or {}
    mg = rec.get("model_gt") or {}
    return {
        "id": pid,
        "source": source or catalog.source_of(pid),
        "name": display_name(pid, rec.get("product_name")),
        "raw_name": rec.get("product_name"),
        "category": config.category_of(rec.get("garment_type")),
        "sub": s.get("sub"),
        "garment_type": rec.get("garment_type"),
        "fit": rec.get("fit_type_app"),
        "stretch": rec.get("fabric_stretch_app"),
        "gender": s.get("gender") or rec.get("gender") or "Kadın",
        "url": rec.get("url"),
        "image_root": f"ds/{pid}",
        "images": rec.get("images") or {},
        "thumb": s.get("thumb"),
        "model_photo": s.get("model_photo"),
        "cutout": None,
        "colors": [],
        "has_table": bool(rec.get("size_table")),
        "sizes": list((rec.get("size_table") or {}).keys()),
        "size_table": rec.get("size_table") or {},
        "worn_size": mg.get("worn_size"),
        "model": {k: mg.get(k) for k in ("height_cm", "chest_cm", "waist_cm", "hip_cm")},
        "composition": (rec.get("garment_gt") or {}).get("composition"),
        "analysis": {},
        "added_at": now_iso(),
    }


def seed_tryons(d: dict, profile_id: str = "u1") -> List[str]:
    """out/kabin_test/<ürün>_<kullanıcı>_<beden>_files klasörlerinden tamamlanmış (3 görünüş) denemeler."""
    added = []
    tag = "u1" if profile_id == "u1" else "u2"
    if not config.KABIN_TEST_DIR.exists():
        return added
    for folder in sorted(config.KABIN_TEST_DIR.glob(f"*_{tag}_*_files")):
        m = re.match(rf"(.+)_{tag}_([A-Z]+)_files$", folder.name)
        if not m:
            continue
        pid, size = m.group(1), m.group(2)
        results = {v: folder / f"temp_result_{v}.jpg" for v in config.VIEWS}
        if not all(p.exists() for p in results.values()):
            continue
        rec = catalog.record(pid)
        if rec is None:
            continue
        tid = f"{pid}_{profile_id}_{size}"
        tdir = config.TRYON_DIR / tid
        tdir.mkdir(parents=True, exist_ok=True)
        files = {"result": {}, "heat": {}}
        for v in config.VIEWS:
            dst = tdir / f"result_{v}.jpg"
            if not dst.exists():
                shutil.copyfile(results[v], dst)
            files["result"][v] = dst.name
            hm = folder / f"temp_result_{v}_heatmap.jpg"
            if hm.exists():
                hd = tdir / f"heat_{v}.jpg"
                if not hd.exists():
                    shutil.copyfile(hm, hd)
                files["heat"][v] = hd.name
        prod = d["products"].get(pid) or product_from_record(pid, rec)
        cut_src = folder / "temp_garment_extracted_on.png"
        cut_dst = config.PRODUCTS_DIR / pid / "cutout.webp"
        if not prod.get("cutout") and cut_src.exists() and media.make_cutout(cut_src, cut_dst):
            prod["cutout"] = f"data/products/{pid}/cutout.webp"
            prod["colors"] = media.palette(cut_dst)
        d["products"][pid] = prod
        d["tryons"][tid] = {
            "id": tid, "product_id": pid, "profile_id": profile_id, "size": size, "fit": prod.get("fit"),
            "source": "seed", "render": "HD (CatVTON)", "dir": f"tryons/{tid}", "files": files,
            "views": list(config.VIEWS), "created_at": _mtime_iso(results["on"]), "scene": {},
        }
        w = d["wardrobe"].setdefault(pid, {"owned": False, "added_at": now_iso(), "note": ""})
        w["tried"] = True
        added.append(tid)
    return added


def _mtime_iso(p: Path) -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime))


def pick_wishlist(exclude: set, per_cat: int = 2) -> List[str]:
    """Denenmemiş, düz zemin görseli olan kadın ürünlerinden her kategoriden birkaç tane (yeniden eskiye)."""
    picked: Dict[str, List[str]] = {"ust": [], "alt": [], "elbise": []}
    base = config.DATASET_DIR
    if not base.exists():
        return []
    for name in sorted(os.listdir(base), reverse=True):
        if all(len(v) >= per_cat for v in picked.values()):
            break
        if name in exclude:
            continue
        p = base / name / "ground_truth.json"
        if not p.is_file() or not (base / name / "duz_on.jpg").exists():
            continue
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(rec.get("gender") or "Kadın") != "Kadın" or not rec.get("size_table"):
            continue
        cat = config.category_of(rec.get("garment_type"))
        if len(picked[cat]) < per_cat:
            picked[cat].append(name)
    return [x for v in picked.values() for x in v]


def seed(store: Store, today: Optional[date] = None) -> dict:
    """Depo boşsa örnek veriyi kurar. Dönüş: kuyruğa alınacak işlerin özeti."""
    today = today or date.today()
    with store.tx() as d:
        if d.get("seeded"):
            return {"seeded": False}
        for spec in (USER1, USER2):
            if spec["id"] not in d["profiles"]:
                p = seed_profile(spec)
                if p:
                    d["profiles"][spec["id"]] = p
        d["active_profile"] = d.get("active_profile") or ("u1" if "u1" in d["profiles"] else None)
        tids = seed_tryons(d, "u1")
        for pid in OWNED:
            if pid in d["wardrobe"]:
                d["wardrobe"][pid]["owned"] = True
        tried = {t["product_id"] for t in d["tryons"].values()}
        for pid in pick_wishlist(tried):
            rec = catalog.record(pid)
            if rec is None:
                continue
            prod = product_from_record(pid, rec)
            thumb = media.resolve_virtual(prod["thumb"]) if prod.get("thumb") else None
            if thumb:
                prod["colors"] = media.palette(thumb)
            d["products"][pid] = prod
            d["wishlist"][pid] = {"added_at": now_iso(), "note": ""}
        for oid, name, items, tags, note in OUTFITS:
            if all(any(t["product_id"] == pid and t["size"] == sz for t in d["tryons"].values()) for pid, sz in items):
                d["outfits"][oid] = {"id": oid, "name": name, "profile_id": "u1", "tags": tags, "note": note,
                                     "items": [{"product_id": pid, "size": sz} for pid, sz in items],
                                     "created_at": now_iso(), "scene": {}}
        for delta, oid, note, tags in DIARY:
            if oid not in d["outfits"]:
                continue
            day = (today + timedelta(days=delta)).isoformat()
            d["diary"][day] = {"date": day, "outfit_id": oid, "note": note, "tags": tags,
                               "planned": delta > 0, "created_at": now_iso()}
        d["seeded"] = True
    return {"seeded": True, "tryons": tids}
