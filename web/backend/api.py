"""REST arayüzü. Tüm metinler Türkçe; ağır işler jobs.py kuyruğuna gider."""
from __future__ import annotations

import re
import shutil
import time
from datetime import date
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import catalog, config, fit, jobs, media, scenes
from .lock import read_lock
from .store import get_store, new_id, now_iso

router = APIRouter(prefix="/api")


def _st():
    return get_store()


def _need(coll: str, key: str, what: str) -> dict:
    v = _st().get(coll, key)
    if v is None:
        raise HTTPException(404, f"{what} bulunamadı")
    return v


def _profile_public(p: dict) -> dict:
    p = dict(p)
    p["has_photos"] = {v: v in (p.get("photos") or {}) for v in config.VIEWS}
    return p


def _product_card(p: dict, profile_id: Optional[str] = None) -> dict:
    a = (p.get("analysis") or {}).get(profile_id or "") or {}
    st = _st()
    return {"id": p["id"], "name": p["name"], "source": p.get("source"), "category": p.get("category"),
            "sub": p.get("sub"), "fit": p.get("fit"), "stretch": p.get("stretch"), "gender": p.get("gender"),
            "thumb": p.get("thumb"), "cutout": p.get("cutout"), "colors": p.get("colors") or [],
            "sizes": p.get("sizes") or [], "url": p.get("url"), "recommended": a.get("recommended"),
            "in_wardrobe": st.get("wardrobe", p["id"]) is not None,
            "owned": bool((st.get("wardrobe", p["id"]) or {}).get("owned")),
            "in_wishlist": st.get("wishlist", p["id"]) is not None,
            "tried_sizes": sorted({t["size"] for t in st.all("tryons").values()
                                   if t["product_id"] == p["id"] and t["profile_id"] == (profile_id or t["profile_id"])})}


def active_profile_id() -> Optional[str]:
    st = _st()
    a = st.value("active_profile")
    if a and st.get("profiles", a):
        return a
    ps = list(st.all("profiles"))
    return ps[0] if ps else None


# --- durum -------------------------------------------------------------------------------------
@router.get("/health")
def health():
    return {"ok": True, "app": "Kabin360"}


@router.get("/state")
def state():
    st = _st()
    snap = st.snapshot()
    js = sorted(snap.get("jobs", {}).values(), key=lambda j: j["created_at"], reverse=True)[:12]
    return {
        "profiles": [_profile_public(p) for p in snap.get("profiles", {}).values()],
        "active_profile": active_profile_id(),
        "settings": snap.get("settings", {}),
        "counts": {"wardrobe": len(snap.get("wardrobe", {})), "wishlist": len(snap.get("wishlist", {})),
                   "outfits": len(snap.get("outfits", {})), "tryons": len(snap.get("tryons", {})),
                   "diary": len(snap.get("diary", {}))},
        "lock": read_lock(),
        "jobs": [{k: j[k] for k in ("id", "kind", "label", "status", "progress", "message", "created_at")}
                 for j in js],
        "catalog_building": bool(catalog.index().get("building")),
        "options": {"sizes": config.SIZES, "garment_types": config.GARMENT_TYPES, "fit_types": config.FIT_TYPES,
                    "stretch_types": config.STRETCH_TYPES},
    }


# --- profiller -------------------------------------------------------------------------------
class ProfileIn(BaseModel):
    name: Optional[str] = None
    subtitle: Optional[str] = None
    gender: Optional[str] = None
    height: Optional[float] = None
    chest: Optional[float] = None
    waist: Optional[float] = None
    hips: Optional[float] = None


@router.get("/profiles")
def profiles():
    return [_profile_public(p) for p in _st().all("profiles").values()]


@router.post("/profiles")
def create_profile(body: ProfileIn):
    pid = new_id("p")
    p = {"id": pid, "name": body.name or "Yeni profil", "subtitle": body.subtitle or "", "gender": body.gender or "Kadın",
         "height": body.height or 165.0, "chest": body.chest or 90.0, "waist": body.waist or 70.0,
         "hips": body.hips or 95.0, "photos": {}, "created_at": now_iso(), "mannequin": {"status": "none"}}
    _st().put("profiles", pid, p)
    return _profile_public(p)


@router.patch("/profiles/{pid}")
def patch_profile(pid: str, body: ProfileIn):
    _need("profiles", pid, "Profil")
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    p = _st().patch("profiles", pid, **fields)
    return _profile_public(p)


@router.post("/profiles/{pid}/activate")
def activate(pid: str):
    _need("profiles", pid, "Profil")
    _st().set_value("active_profile", pid)
    return {"active_profile": pid}


@router.post("/profiles/{pid}/photos/{view}")
async def upload_photo(pid: str, view: str, file: UploadFile = File(...)):
    if view not in config.VIEWS:
        raise HTTPException(400, "Görünüş on, arka ya da yan olmalı")
    p = _need("profiles", pid, "Profil")
    raw = np.frombuffer(await file.read(), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Görsel okunamadı")
    h, w = img.shape[:2]
    if max(h, w) > 3000:
        s = 3000 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    dst = config.PROFILES_DIR / pid / f"{view}.jpg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
    photos = dict(p.get("photos") or {})
    photos[view] = f"profiles/{pid}/{view}.jpg"
    m = dict(p.get("mannequin") or {})
    if m.get("status") == "ready":
        m["status"] = "stale"
    _st().patch("profiles", pid, photos=photos, mannequin=m)
    return _profile_public(_st().get("profiles", pid))


@router.post("/profiles/{pid}/mannequin")
def make_mannequin(pid: str):
    p = _need("profiles", pid, "Profil")
    if len(p.get("photos") or {}) < 3:
        raise HTTPException(400, "Önce ön, arka ve yan fotoğrafları yükleyin")
    j = jobs.active("mannequin", "profile_id", pid) or jobs.submit(
        "mannequin", {"profile_id": pid}, f"3B manken: {p['name']}")
    return j


@router.get("/profiles/{pid}/mannequin")
def mannequin_info(pid: str):
    p = _need("profiles", pid, "Profil")
    d = scenes.ready_mannequin(p)
    meta = scenes.read_meta(d) if d else None
    if not meta:
        return {"status": (p.get("mannequin") or {}).get("status", "none")}
    return {"status": "ready", "version": d.name, "stale": d.name != scenes.current_signature(p),
            "pipeline": meta.get("pipeline"), "faces": meta.get("faces"), "seconds": meta.get("seconds"),
            "generated_at": meta.get("generated_at"),
            "measurements": {k: {kk: v.get(kk) for kk in ("model_cm", "target_cm", "photo_only_cm", "y_cm")}
                             for k, v in (meta.get("measurements") or {}).items()},
            "calibration": {k: {"target_cm": v.get("target_cm"), "photo_only_cm": v.get("photo_only_cm")}
                            for k, v in (meta.get("calibration") or {}).items()}}


# --- sahne ------------------------------------------------------------------------------------
@router.get("/scene")
def scene(profile: Optional[str] = None, tryon: Optional[str] = None, product: Optional[str] = None,
          size: Optional[str] = None):
    pid = profile or active_profile_id()
    prof = _need("profiles", pid or "", "Profil")
    st = _st()
    t = st.get("tryons", tryon) if tryon else None
    if t is None and product:
        cands = [x for x in st.all("tryons").values() if x["product_id"] == product and x["profile_id"] == pid]
        if size:
            cands = [x for x in cands if x["size"] == size] or cands
        t = sorted(cands, key=lambda x: x["created_at"], reverse=True)[0] if cands else None
    if t is None:
        return {**scenes.body_scene(prof), "tryon": None}
    out = scenes.tryon_scene(t, prof)
    out["tryon"] = {"id": t["id"], "product_id": t["product_id"], "size": t["size"], "render": t.get("render")}
    return out


# --- katalog / ürün -----------------------------------------------------------------------------
@router.get("/catalog")
def catalog_list(q: str = "", category: str = "", gender: str = "", source: str = "", offset: int = 0,
                 limit: int = 48):
    return catalog.search(q, category, gender, source, offset, min(limit, 120))


@router.get("/products")
def products(ids: str = ""):
    st = _st()
    pid = active_profile_id()
    want = [i for i in ids.split(",") if i]
    prods = st.all("products")
    prof = st.get("profiles", pid or "") or {}
    out = []
    for i in (want or prods):
        if i not in prods:
            continue
        c = _product_card(prods[i], pid)
        if prof:
            _with_badge(c, prof)
        out.append(c)
    return out


@router.get("/products/{prod}")
def product(prod: str, profile: Optional[str] = None, size: Optional[str] = None):
    st = _st()
    p = st.get("products", prod)
    if p is None:
        rec = catalog.record(prod)
        s = catalog.summarize_record(prod, rec) if rec else None
        if s is None:
            raise HTTPException(404, "Ürün bulunamadı")
        p = {**s, "analysis": {}}
    pid = profile or active_profile_id()
    a = (p.get("analysis") or {}).get(pid or "")
    if a and a.get("by_size"):
        a = {**a, "by_size": fit.with_effective(a["by_size"], p.get("stretch"))}
    sizes = fit.letter_sizes(p.get("sizes") or config.SIZES)
    cards = {s: fit.summarize(a, s, p.get("stretch"), p.get("fit")) for s in sizes} if a else {}
    card = _product_card(p, pid) if st.get("products", prod) else {"id": prod, "name": p.get("name")}
    prof = st.get("profiles", pid or "") or {}
    zones, pending = {}, False
    if prof:
        zones = fit.zones_cached(prod, prof, sizes)
        if zones is None:
            fit.schedule(prod, _record_for(prod), prof, sizes, urgent=True)
            zones, pending = {}, True
    return {**card, "sizes": sizes, "zones": zones, "zones_pending": pending, "images": p.get("images"), "image_root": p.get("image_root"), "model": p.get("model"),
            "worn_size": p.get("worn_size"), "composition": p.get("composition"), "has_table": p.get("has_table"),
            "analysis": a, "cards": cards, "model_photo": p.get("model_photo"),
            "tryons": [{"id": t["id"], "size": t["size"], "render": t.get("render")}
                       for t in st.all("tryons").values() if t["product_id"] == prod and t["profile_id"] == pid]}


@router.post("/products/{prod}/save")
def save_product(prod: str):
    """Katalogdaki ürünü kendi ürünlerime ekler (analiz kuyruğa girer)."""
    if _st().get("products", prod) is None:
        rec = catalog.record(prod)
        s = catalog.summarize_record(prod, rec) if rec else None
        if s is None:
            raise HTTPException(404, "Ürün bulunamadı")
        _st().put("products", prod, {**s, "analysis": {}, "added_at": now_iso()})
        jobs.enqueue_missing_analysis(active_profile_id() or "u1")
    return {"ok": True}


@router.post("/products/upload")
async def upload_product(file: UploadFile = File(...), name: str = Form("Kendi kıyafetim"),
                         garment_type: str = Form(config.GARMENT_TYPES["ust"]),
                         fit_type: str = Form(config.FIT_TYPES[1]), stretch: str = Form(config.STRETCH_TYPES[1])):
    raw = np.frombuffer(await file.read(), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Görsel okunamadı")
    pid = new_id("own")
    d = config.PRODUCTS_DIR / pid
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "on.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cat = config.category_of(garment_type)
    prod = {"id": pid, "source": "Kendi yüklemem", "name": name, "category": cat, "garment_type": garment_type,
            "fit": fit_type, "stretch": stretch, "gender": "", "url": None, "image_root": f"data/products/{pid}",
            "images": {"on": "on.jpg"}, "thumb": f"data/products/{pid}/on.jpg", "cutout": None,
            "colors": media.palette(d / "on.jpg"), "has_table": False, "sizes": config.SIZES, "size_table": {},
            "analysis": {}, "added_at": now_iso(), "uploaded": True}
    _st().put("products", pid, prod)
    _st().put("wardrobe", pid, {"owned": True, "added_at": now_iso(), "note": "", "tried": False})
    return _product_card(prod, active_profile_id())


class FetchIn(BaseModel):
    url: str


@router.post("/products/fetch")
def fetch_product(body: FetchIn):
    url = body.url.strip()
    if not re.match(r"^https?://", url):
        raise HTTPException(400, "Geçerli bir bağlantı yapıştırın")
    return jobs.submit("fetch", {"url": url}, "Bağlantıdan ürün çekme")


# --- denemeler -------------------------------------------------------------------------------
class TryonIn(BaseModel):
    product_id: str
    profile_id: Optional[str] = None
    size: str = "M"
    hd: bool = False


@router.get("/tryons")
def tryons(profile: Optional[str] = None):
    pid = profile or active_profile_id()
    return [{k: t.get(k) for k in ("id", "product_id", "profile_id", "size", "render", "created_at")}
            for t in _st().all("tryons").values() if t["profile_id"] == pid]


@router.post("/tryons")
def create_tryon(body: TryonIn):
    pid = body.profile_id or active_profile_id()
    prof = _need("profiles", pid or "", "Profil")
    prod = _st().get("products", body.product_id)
    if prod is None:
        save_product(body.product_id)
        prod = _need("products", body.product_id, "Ürün")
    gpu = (_st().value("settings") or {}).get("gpu_server_url", "") if body.hd else ""
    return jobs.submit("tryon", {"product_id": body.product_id, "profile_id": prof["id"], "size": body.size,
                                 "hd": bool(body.hd and gpu), "gpu_url": gpu},
                       f"Deneme: {prod['name']} ({body.size})")


# --- gardırop / istek listesi ---------------------------------------------------------------
class WardrobeIn(BaseModel):
    owned: Optional[bool] = None
    note: Optional[str] = None


def _record_for(pid: str) -> dict:
    """Ürün kaydı; tablosu/kaydı olmayan (yüklenen) ürünlerde depodaki alanlardan asgari kayıt."""
    rec = catalog.record(pid)
    if rec:
        return rec
    p = _st().get("products", pid) or {}
    return {"garment_type": p.get("garment_type") or config.GARMENT_TYPES["ust"], "fit_type_app": p.get("fit"),
            "fabric_stretch_app": p.get("stretch"), "product_name": p.get("name")}


def _with_badge(card: dict, prof: dict) -> dict:
    try:
        card["fit_badge"] = fit.badge_cached(card["id"], _record_for(card["id"]), prof) if prof else None
    except Exception:
        card["fit_badge"] = None
    return card


def _list_coll(coll: str):
    st = _st()
    pid = active_profile_id()
    prof = st.get("profiles", pid or "") or {}
    prods = st.all("products")
    out = []
    for k, v in st.all(coll).items():
        if k in prods:
            out.append({**_with_badge(_product_card(prods[k], pid), prof), "entry": v})
    return sorted(out, key=lambda x: x["entry"].get("added_at", ""), reverse=True)


@router.get("/wardrobe")
def wardrobe():
    return _list_coll("wardrobe")


@router.put("/wardrobe/{prod}")
def wardrobe_put(prod: str, body: WardrobeIn = WardrobeIn()):
    if _st().get("products", prod) is None:
        save_product(prod)
    cur = _st().get("wardrobe", prod) or {"owned": False, "added_at": now_iso(), "note": "", "tried": False}
    if body.owned is not None:
        cur["owned"] = body.owned
    if body.note is not None:
        cur["note"] = body.note
    _st().put("wardrobe", prod, cur)
    return cur


@router.delete("/wardrobe/{prod}")
def wardrobe_del(prod: str):
    return {"ok": _st().delete("wardrobe", prod)}


@router.get("/wishlist")
def wishlist():
    return _list_coll("wishlist")


@router.put("/wishlist/{prod}")
def wishlist_put(prod: str, body: WardrobeIn = WardrobeIn()):
    if _st().get("products", prod) is None:
        save_product(prod)
    cur = _st().get("wishlist", prod) or {"added_at": now_iso(), "note": ""}
    if body.note is not None:
        cur["note"] = body.note
    _st().put("wishlist", prod, cur)
    return cur


@router.delete("/wishlist/{prod}")
def wishlist_del(prod: str):
    return {"ok": _st().delete("wishlist", prod)}


# --- kombinler -----------------------------------------------------------------------------
class OutfitItem(BaseModel):
    product_id: str
    size: str = "M"


class OutfitIn(BaseModel):
    name: Optional[str] = None
    items: Optional[List[OutfitItem]] = None
    tags: Optional[List[str]] = None
    note: Optional[str] = None
    profile_id: Optional[str] = None


def _outfit_public(o: dict) -> dict:
    st = _st()
    prods = st.all("products")
    tr = st.all("tryons")
    items, cover = [], None
    for it in o.get("items", []):
        p = prods.get(it["product_id"])
        if not p:
            continue
        t = next((x for x in tr.values() if x["product_id"] == it["product_id"] and x["size"] == it["size"]
                  and x["profile_id"] == o.get("profile_id")), None) or \
            next((x for x in tr.values() if x["product_id"] == it["product_id"]
                  and x["profile_id"] == o.get("profile_id")), None)
        items.append({**it, "name": p["name"], "thumb": p.get("thumb"), "cutout": p.get("cutout"),
                      "category": p.get("category"), "tryon_id": t["id"] if t else None})
        if t and cover is None:
            cover = f"data/{t['dir']}/{t['files']['result']['on']}"
    return {**o, "items": items, "cover": cover}


@router.get("/outfits")
def outfits():
    return [_outfit_public(o) for o in sorted(_st().all("outfits").values(), key=lambda x: x["created_at"], reverse=True)]


@router.post("/outfits")
def outfit_create(body: OutfitIn):
    oid = new_id("o")
    o = {"id": oid, "name": body.name or "Yeni kombin", "profile_id": body.profile_id or active_profile_id(),
         "tags": body.tags or [], "note": body.note or "",
         "items": [i.model_dump() for i in (body.items or [])], "created_at": now_iso(), "scene": {}}
    _st().put("outfits", oid, o)
    return _outfit_public(o)


@router.patch("/outfits/{oid}")
def outfit_patch(oid: str, body: OutfitIn):
    _need("outfits", oid, "Kombin")
    f = {k: v for k, v in body.model_dump().items() if v is not None and k != "profile_id"}
    if "items" in f:
        f["items"] = [dict(i) for i in f["items"]]
    return _outfit_public(_st().patch("outfits", oid, **f))


@router.delete("/outfits/{oid}")
def outfit_del(oid: str):
    return {"ok": _st().delete("outfits", oid)}


@router.get("/outfits/{oid}/scene")
def outfit_scene(oid: str):
    """Kombinin 3B sahnesi: şimdilik en üst parçanın denemesi (katman birleştirme KT5)."""
    o = _need("outfits", oid, "Kombin")
    prof = _need("profiles", o.get("profile_id") or active_profile_id() or "", "Profil")
    pub = _outfit_public(o)
    tid = next((i["tryon_id"] for i in pub["items"] if i["tryon_id"]), None)
    if not tid:
        return {**scenes.body_scene(prof), "tryon": None}
    return {**scenes.tryon_scene(_need("tryons", tid, "Deneme"), prof), "tryon": {"id": tid}}


# --- günlük --------------------------------------------------------------------------------
class DiaryIn(BaseModel):
    outfit_id: Optional[str] = None
    note: str = ""
    tags: List[str] = []


@router.get("/diary")
def diary(month: str = Query(default="")):
    month = month or date.today().strftime("%Y-%m")
    out = []
    oc = {o["id"]: _outfit_public(o) for o in _st().all("outfits").values()}
    for k, v in sorted(_st().all("diary").items()):
        if k.startswith(month):
            o = oc.get(v.get("outfit_id") or "")
            v = {**v, "planned": date.fromisoformat(k) > date.today()}
            out.append({**v, "outfit_name": o["name"] if o else None, "cover": o["cover"] if o else None})
    return {"month": month, "entries": out, "today": date.today().isoformat()}


@router.put("/diary/{day}")
def diary_put(day: str, body: DiaryIn):
    try:
        d = date.fromisoformat(day)
    except ValueError:
        raise HTTPException(400, "Tarih YYYY-AA-GG olmalı")
    e = {"date": day, "outfit_id": body.outfit_id, "note": body.note, "tags": body.tags,
         "planned": d > date.today(), "created_at": now_iso()}
    _st().put("diary", day, e)
    return e


@router.delete("/diary/{day}")
def diary_del(day: str):
    return {"ok": _st().delete("diary", day)}


# --- işler / ayarlar / görseller ----------------------------------------------------------
@router.get("/jobs")
def job_list():
    return sorted(_st().all("jobs").values(), key=lambda j: j["created_at"], reverse=True)[:40]


@router.get("/jobs/{jid}")
def job_get(jid: str):
    return _need("jobs", jid, "İş")


class SettingsIn(BaseModel):
    gpu_server_url: Optional[str] = None


@router.get("/settings")
def settings_get():
    return _st().value("settings") or {}


@router.patch("/settings")
def settings_patch(body: SettingsIn):
    cur = dict(_st().value("settings") or {})
    cur.update({k: v for k, v in body.model_dump().items() if v is not None})
    _st().set_value("settings", cur)
    return cur


@router.get("/img")
def img(src: str, w: int = 400):
    p = media.resolve_virtual(src)
    if p is None or not p.exists():
        raise HTTPException(404, "Görsel yok")
    if p.suffix.lower() == ".webp" or w <= 0:
        return FileResponse(p)
    return FileResponse(media.thumb(p, max(60, min(w, 1600))), headers={"Cache-Control": "max-age=86400"})
