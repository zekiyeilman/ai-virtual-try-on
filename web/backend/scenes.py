"""3B sahne: görüntüleyicinin ihtiyacı olan ağ + dokular (gövde / deneme / kombin).

Deneme sonuçları kullanıcının fotoğrafıyla birebir aynı kadrajda olduğu için mankenin kayıt dönüşümüyle doğrudan
dokuya çevrilir. Giydirilmiş gövde (etek kloşu, geniş paça) ayrı iş olarak üretilir; hazır değilse çıplak
gövde + deneme dokusu gösterilir. Kombin: alt parçanın sonucu taban, üst parça kendi giysi maskesiyle üstüne.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from . import config
from .mannequin.build import heatmap_overlay, profile_signature, tryon_textures
from .mannequin.segment import ViewAnalysis, lower_arm_mask, texture_mask

UPPER_LABELS = (4, 17)          # üst giyim, atkı
LOWER_LABELS = (5, 6, 8)        # etek, pantolon, kemer
DRESS_LABELS = (7,)


def data_url(path: Path) -> str:
    rel = Path(path).resolve().relative_to(config.DATA_DIR.resolve()).as_posix()
    return f"/media/{rel}"


def profile_photos_abs(profile: dict) -> Dict[str, str]:
    return {v: str(config.DATA_DIR / p) for v, p in (profile.get("photos") or {}).items()}


def current_signature(profile: dict) -> str:
    return profile_signature(profile_photos_abs(profile), float(profile.get("height") or 0),
                             {k: profile.get(k) for k in ("chest", "waist", "hips")})


def mannequin_dir(profile_id: str, sig: str) -> Path:
    return config.MANNEQUIN_DIR / profile_id / sig


def read_meta(d: Path) -> Optional[dict]:
    p = d / "meta.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def ready_mannequin(profile: dict) -> Optional[Path]:
    """Profilin hazır mankeni: güncel imza varsa o, yoksa son başarılı sürüm (eski olduğu belirtilir)."""
    m = profile.get("mannequin") or {}
    for sig in (current_signature(profile), m.get("version")):
        if sig:
            d = mannequin_dir(profile["id"], sig)
            if (d / "body.glb").exists() and (d / "meta.json").exists():
                return d
    return None


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except FileNotFoundError:
        return 0.0


def template_scene(d: Path, meta: dict) -> Optional[dict]:
    """Şablon manken (MPFB): GLB + kendi ölçü halkaları + silüet gövdesine hizalama kayması (x, z — metre)."""
    tj, tg = d / "template.json", d / "template.glb"
    if not tj.exists() or not tg.exists():
        return None
    try:
        t = json.loads(tj.read_text(encoding="utf-8"))
    except Exception:
        return None
    sil = meta.get("measurements") or {}
    dx, dz, n = 0.0, 0.0, 0
    for k, r in (t.get("rings") or {}).items():
        pts = (sil.get(k) or {}).get("ring")
        if not pts:
            continue
        c = np.asarray(pts, dtype=float).mean(axis=0) / 100.0           # silüet halkası [x, z] merkezi (m)
        dx += c[0] - r["center"][0]
        dz += c[1] - r["center"][1]
        n += 1
    off = [round(dx / n, 4), round(dz / n, 4)] if n else [0.0, 0.0]
    return {
        "url": data_url(tg) + f"?v={int(_mtime(tg))}",
        "offset": off,
        "height_m": t["height_cm"] / 100.0,
        "rings": {k: {"y": r["y_cm"] / 100.0, "cm": r["model_cm"], "target": r.get("target_cm"),
                      "pts": [[x / 100.0, z / 100.0] for x, z in r["ring"]]}
                  for k, r in (t.get("rings") or {}).items()},
    }


def body_scene(profile: dict) -> dict:
    d = ready_mannequin(profile)
    if d is None:
        return {"status": (profile.get("mannequin") or {}).get("status", "none"), "kind": "body"}
    meta = read_meta(d) or {}
    out = {
        "status": "ready",
        "kind": "body",
        "version": d.name,
        "stale": d.name != current_signature(profile),
        "side_camera": meta.get("side_camera", "-x"),
        "height_m": (meta.get("height_cm") or 170) / 100.0,
        "shoulder_m": ((meta.get("keys_cm") or {}).get("shoulder") or 0) / 100.0,
        "template": template_scene(d, meta),
        "originals": {v: data_url(config.DATA_DIR / p) for v, p in (profile.get("photos") or {}).items()
                      if (config.DATA_DIR / p).exists()},
    }
    if config.SILHOUETTE_3D:      # eski yol: silüet gövdesi + projektif fotoğraf dokusu (bayrakla açılır)
        out.update({
            "mesh_url": data_url(d / "body.glb") + f"?v={int(_mtime(d / 'body.glb'))}",
            "body_url": data_url(d / "body.glb") + f"?v={int(_mtime(d / 'body.glb'))}",
            "textures": {v: data_url(d / name) for v, name in (meta.get("textures") or {}).items()},
            "rects": meta.get("rects_m"),
            "rings": {k: {"y": v["y_cm"] / 100.0, "cm": v["model_cm"], "target": v.get("target_cm"),
                          "pts": [[x / 100.0, z / 100.0] for x, z in v["ring"]]}
                      for k, v in (meta.get("measurements") or {}).items()},
            "pipeline": meta.get("pipeline"),
            "faces": meta.get("faces"),
        })
    return out


def _tryon_paths(tryon: dict, kind: str) -> Dict[str, Path]:
    base = config.DATA_DIR / tryon["dir"]
    return {v: base / name for v, name in ((tryon.get("files") or {}).get(kind) or {}).items()}


def seg_masks(tryon: dict) -> Dict[str, np.ndarray]:
    """Deneme sonucunun etiket haritaları (giydirilmiş gövde işi üretir) — yoksa boş."""
    out = {}
    base = config.DATA_DIR / tryon["dir"]
    for v in config.VIEWS:
        p = base / f"seg_{v}.npz"
        if p.exists():
            try:
                out[v] = ViewAnalysis.load(p).labels
            except Exception:
                pass
    return out


def ensure_tryon_textures(tryon: dict, body_dir: Path) -> Path:
    """Deneme sonucu + ısı haritası dokuları (bu manken sürümünün çerçevesinde)."""
    out = config.DATA_DIR / tryon["dir"] / f"m_{body_dir.name}"
    results = _tryon_paths(tryon, "result")
    heats = _tryon_paths(tryon, "heat")
    newest = max([_mtime(p) for p in list(results.values()) + list(heats.values())] + [_mtime(body_dir / "meta.json")])
    labels = seg_masks(tryon)
    meta = read_meta(body_dir) or {}
    regs = meta.get("regs") or {}
    masks, arms = {}, {}
    for v, lab in labels.items():
        r = regs.get(v)
        if r is None:
            continue
        if lab.shape != (r["height"], r["width"]):
            lab = cv2.resize(lab, (r["width"], r["height"]), interpolation=cv2.INTER_NEAREST)
        masks[v] = texture_mask(lab, v)
        arms[v] = lower_arm_mask(lab)
    seg_stamp = max([_mtime(config.DATA_DIR / tryon["dir"] / f"seg_{v}.npz") for v in config.VIEWS] + [0])
    need = [v for v in results if _mtime(out / f"tex_{v}.webp") < max(newest, seg_stamp)]
    if need:
        tryon_textures(body_dir, out, {v: results[v] for v in need}, "tex", masks=masks or None, arms=arms or None)
    hneed = [v for v in heats if _mtime(out / f"heat_{v}.webp") < max(newest, seg_stamp)]
    if hneed:
        imgs = {}
        for v in hneed:
            ref = cv2.imread(str(results.get(v))) if results.get(v) else None
            w = ref.shape[1] if ref is not None else None
            img = heatmap_overlay(str(heats[v]), w) if w else None
            if img is not None:
                imgs[v] = img
        if imgs:
            tryon_textures(body_dir, out, imgs, "heat", masks=masks or None, arms=arms or None)
    return out


def garment_profile(tryon: dict, meta: dict) -> List[dict]:
    """Şablon manken için giysi bölgeleri: giydirilmiş sonucun ön görünüş etiketlerinden (üst/pantolon/etek/elbise)
    ortanca renk + dikey sınırlar (m, mankenle aynı y ekseni) + kol boyu. Ürün yoksa boş liste."""
    from .mannequin.registration import ViewReg
    from .mannequin.segment import ARMS

    labels = seg_masks(tryon).get("on")
    res_p = _tryon_paths(tryon, "result").get("on")
    reg = (meta.get("regs") or {}).get("on")
    img = cv2.imread(str(res_p)) if res_p else None
    if labels is None or img is None or reg is None:
        return []
    reg = ViewReg.from_dict(reg)
    if labels.shape != (reg.height, reg.width):
        labels = cv2.resize(labels, (reg.width, reg.height), interpolation=cv2.INTER_NEAREST)
    img = cv2.resize(img, (reg.width, reg.height), interpolation=cv2.INTER_AREA)
    H = float(meta.get("height_cm") or 170.0)

    def y_of(row: float) -> float:
        return float(reg.row_to_cm([row])[0]) / 100.0

    arms = np.isin(labels, ARMS)
    arm_rows = np.flatnonzero(arms.sum(axis=1) > 3)
    out = []
    for kind, ids in (("pants", (6, 8)), ("skirt", (5,)), ("dress", (7,)), ("upper", UPPER_LABELS)):
        m = np.isin(labels, ids)
        if m.sum() < 1500:
            continue
        rows = np.flatnonzero(m.sum(axis=1) > 3)
        if len(rows) < 20:
            continue
        r0, r1 = float(rows[0]), float(rows[-1])
        core = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        px = img[core] if core.sum() > 200 else img[m]
        rgb = (np.median(px, axis=0)[::-1] / 255.0).round(3).tolist()           # BGR → RGB
        top, hem = y_of(r0), y_of(r1)
        if kind in ("upper", "dress"):
            # gövde etek ucu: ortadaki sütunlarda son satır (uzun kol/şalın kol ucu etek sanılmasın)
            cols = np.flatnonzero(m.any(axis=0))
            cc, w = float(np.median(np.nonzero(m)[1])), float(cols[-1] - cols[0])
            lo, hi = int(max(0, cc - 0.12 * w)), int(min(m.shape[1], cc + 0.12 * w))
            cr = np.flatnonzero(m[:, lo:hi].sum(axis=1) > 2)
            if len(cr):
                hem = y_of(float(cr[-1]))
            # kol: çıplak kol etiketlerinin başladığı satır = kol ucu; çıplak kol yoksa bileğe kadar
            sleeve = 0.46 * H / 100.0
            if len(arm_rows):
                below = arm_rows[arm_rows > r0 + 0.02 * (r1 - r0)]
                sleeve = y_of(float(below[0])) if len(below) else sleeve
            if sleeve > top - 0.07:
                sleeve = top + 1.0            # kolsuz
        else:
            sleeve = top + 1.0
        out.append({"kind": kind, "color": rgb, "top": round(top, 3), "hem": round(hem, 3), "sleeve": round(sleeve, 3)})
    up = next((g for g in out if g["kind"] == "upper"), None)
    if up is not None:
        for g in out:
            if g["kind"] in ("pants", "skirt"):       # alt giysinin üstü üst giysinin altında kalır: boşluk bırakma
                g["top"] = round(max(g["top"], up["hem"] + 0.05), 3)
    return out


def tryon_scene(tryon: dict, profile: dict) -> dict:
    scene = body_scene(profile)
    if scene.get("status") != "ready":
        return scene
    body_dir = mannequin_dir(profile["id"], scene["version"])
    scene["kind"] = "tryon"
    base = config.DATA_DIR / tryon["dir"]
    scene["results"] = {v: data_url(p) + f"?v={int(_mtime(p))}" for v, p in _tryon_paths(tryon, "result").items() if p.exists()}
    scene["heats"] = {v: data_url(p) + f"?v={int(_mtime(p))}" for v, p in _tryon_paths(tryon, "heat").items() if p.exists()}
    if config.SILHOUETTE_3D:
        out = ensure_tryon_textures(tryon, body_dir)
        scene["textures"] = {v: data_url(out / f"tex_{v}.webp") + f"?v={int(_mtime(out / f'tex_{v}.webp'))}"
                             for v in config.VIEWS if (out / f"tex_{v}.webp").exists()}
        scene["heat_textures"] = {v: data_url(out / f"heat_{v}.webp") + f"?v={int(_mtime(out / f'heat_{v}.webp'))}"
                                  for v in config.VIEWS if (out / f"heat_{v}.webp").exists()}
        dressed = out / "dressed.glb"
        scene["dressed"] = dressed.exists()
        if dressed.exists():
            scene["mesh_url"] = data_url(dressed) + f"?v={int(_mtime(dressed))}"
        scene["body_textures"] = body_scene(profile).get("textures")
    return scene


# ---------------------------------------------------------------------------
# Kombin: iki denemenin aynı kadrajda birleştirilmesi
# ---------------------------------------------------------------------------
def _garment_mask(labels: np.ndarray, category: str, shape) -> np.ndarray:
    want = {"ust": UPPER_LABELS, "alt": LOWER_LABELS, "elbise": DRESS_LABELS + UPPER_LABELS + LOWER_LABELS}[category]
    m = np.isin(labels, want).astype(np.uint8) * 255
    if m.shape != tuple(shape[:2]):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (0, 0), 2.5)
    return (m.astype(np.float32) / 255.0)[..., None]


def composite_outfit(layers: List[dict], out_dir: Path) -> Dict[str, Path]:
    """layers: [{'tryon':…, 'category': 'alt'|'ust'|'elbise'}] alttan üste. Üst katman kendi giysi maskesiyle
    alt katmanın sonucu üzerine yapıştırılır (tişört bele taşar, pantolonun kemeri altta kalır)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for v in config.VIEWS:
        base = None
        for layer in layers:
            p = _tryon_paths(layer["tryon"], "result").get(v)
            img = cv2.imread(str(p)) if p else None
            if img is None:
                continue
            if base is None:
                base = img.astype(np.float32)
                continue
            labels = seg_masks(layer["tryon"]).get(v)
            if labels is None:
                continue
            if img.shape != base.shape:
                img = cv2.resize(img, (base.shape[1], base.shape[0]))
            a = _garment_mask(labels, layer["category"], base.shape)
            base = a * img.astype(np.float32) + (1.0 - a) * base
        if base is not None:
            dst = out_dir / f"composite_{v}.jpg"
            cv2.imwrite(str(dst), np.clip(base, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
            out[v] = dst
    return out


def composite_labels(layers: List[dict]) -> Dict[str, ViewAnalysis]:
    """Kombinin giydirilmiş silüeti için birleşik etiket haritası (alt katman + üst katmanın giysi etiketleri)."""
    res = {}
    for v in config.VIEWS:
        lab = None
        for layer in layers:
            l2 = seg_masks(layer["tryon"]).get(v)
            if l2 is None:
                continue
            if lab is None:
                lab = l2.copy()
                continue
            if l2.shape != lab.shape:
                l2 = cv2.resize(l2, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_NEAREST)
            want = {"ust": UPPER_LABELS, "alt": LOWER_LABELS, "elbise": DRESS_LABELS}[layer["category"]]
            sel = np.isin(l2, want)
            lab[sel] = l2[sel]
            lab[(l2 != 0) & (lab == 0)] = l2[(l2 != 0) & (lab == 0)]
        if lab is not None:
            res[v] = ViewAnalysis(lab, None, lab.shape)
    return res
