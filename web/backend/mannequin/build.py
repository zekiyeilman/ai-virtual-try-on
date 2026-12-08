"""Manken üretimi: profil gövdesi (fotoğraflar + ölçüler) ve deneme başına giydirilmiş gövde.

Çıktı sözleşmesi (Blender yolu ve Python yedek yolu aynı):
  <klasör>/body.glb         tek ağ, metre, Y yukarı, +Z yüz yönü, köken kalça ekseni / taban
  <klasör>/tex_on.webp|tex_arka.webp|tex_yan.webp (BGRA: alfa = geçerli piksel)   ortografik dokular (arka aynalanmış, yan +z sağda)
  <klasör>/meta.json        dokuların dikdörtgenleri (metre), ölçü doğrulaması, halkalar, kayıt dönüşümleri
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import cv2
import numpy as np

from . import geometry as G
from .registration import ViewReg, key_heights, register_views
from .segment import ARMS, ViewAnalysis, analyze_file, lower_arm_mask, person_mask, texture_mask
from .textures import TEX_H, fill_arms, warp_mask, warp_view

VIEW_KEYS = ("on", "arka", "yan")
MAX_FACES = 150_000
TEX_MARGIN_X = 14.0     # giysi gövdeden taşabilir (etek, geniş paça): doku dikdörtgeni gövdeden geniş
TEX_MARGIN_Z = 12.0

Progress = Callable[[float, str], None]


def _noop(_p: float, _m: str) -> None:
    pass


def profile_signature(photos: Dict[str, str], height: float, meas: Dict[str, float]) -> str:
    """Fotoğraflar (boyut + zaman) ve ölçüler değişince değişen kısa imza (önbellek anahtarı)."""
    h = hashlib.sha1()
    for v in VIEW_KEYS:
        p = Path(photos.get(v) or "")
        st = p.stat() if p.exists() else None
        h.update(f"{v}:{p.name}:{st.st_size if st else 0}:{int(st.st_mtime) if st else 0};".encode())
    h.update(json.dumps({"h": height, **{k: meas.get(k) for k in ("chest", "waist", "hips")}}, sort_keys=True).encode())
    h.update(b"geom-v3")
    return h.hexdigest()[:12]


def _split_masks(va: ViewAnalysis):
    m = person_mask(va.labels)
    arm = m & np.isin(va.labels, ARMS)
    return m, m & ~arm, arm


def leg_chains(reg: ViewReg, lm: Optional[np.ndarray]) -> Optional[Dict[str, list]]:
    """Ön görünüş bacak iskelet zincirleri (cm): kalça → diz → ayak bileği."""
    if lm is None:
        return None
    out = {}
    for side, idx in (("left", (23, 25, 27)), ("right", (24, 26, 28))):
        pts = lm[list(idx)]
        if pts[:, 3].min() < 0.2:
            return None
        xs = reg.col_to_cm(pts[:, 0])
        ys = reg.row_to_cm(pts[:, 1])
        out[side] = [(round(float(x), 2), round(float(y), 2)) for x, y in zip(xs, ys)]
    return out


def _geometry(height_cm, parts, regs, keys, measurements, legs, refine: bool = True):
    """Kesitler → hacim → ağ; ölçü varsa son ağ çevresi hedeften sapıyorsa hedef bir kez düzeltilir."""
    targets = {k: measurements.get(k) for k in ("chest", "waist", "hips") if measurements.get(k)}
    secs = G.build_sections(height_cm, parts["on"][1], parts["on"][2], parts["yan"][1], parts["yan"][2], regs,
                            keys, targets, legs=legs)
    meas = G.measure_torso(secs, targets)
    if refine and targets:
        adj, need = dict(targets), False
        for k, t in targets.items():
            got = (meas.get(k) or {}).get("model_cm")
            if got and abs(got - t) > 0.3:
                adj[k] = t + (t - got)       # yumuşatmanın kesiti küçültmesini telafi et
                need = True
        if need:
            secs = G.build_sections(height_cm, parts["on"][1], parts["on"][2], parts["yan"][1], parts["yan"][2],
                                    regs, keys, adj, legs=legs)
            for k, t in targets.items():       # rapor gerçek hedefi göstersin
                if k in secs.calib:
                    secs.calib[k]["target_cm"] = t
            meas = G.measure_torso(secs, targets)
    svol = G.smooth_volume(G.rasterize(secs))
    mesh = G.extract_mesh(svol, sigma_cm=None)
    return secs, mesh, meas, svol


def _texture_rects(secs: G.Sections, height: float) -> Dict[str, list]:
    xs, zs = [], []
    for row in secs.prims:
        for (cx, cz, a, b, n, _) in row:
            xs += [cx - a, cx + a]
            zs += [cz - b, cz + b]
    x0, x1 = min(xs) - TEX_MARGIN_X, max(xs) + TEX_MARGIN_X
    z0, z1 = min(zs) - TEX_MARGIN_Z, max(zs) + TEX_MARGIN_Z
    y0, y1 = -1.0, height + 2.0
    return {"front": [x0, y0, x1, y1], "side": [z0, y0, z1, y1]}


def _write_textures(out_dir: Path, prefix: str, images: Dict[str, np.ndarray], regs: Dict[str, ViewReg],
                    masks: Dict[str, Optional[np.ndarray]], rects: Dict[str, list], quality: int = 88,
                    arms: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, str]:
    """arms: görünüş → dirsek altı kol maskesi (analiz çözünürlüğünde). Yan/arka dokuda bu bölge ön fotoğraftaki
    koldan doldurulur (fill_arms); böylece el pikselleri kalçaya/uyluğa taşınmadan kol ayrıntılı kalır."""
    texs = {}
    for v in VIEW_KEYS:
        img = images.get(v)
        if img is None or v not in regs:
            continue
        r = rects["side"] if v == "yan" else rects["front"]
        texs[v] = warp_view(img, regs[v], (r[0], r[2]), (r[1], r[3]), masks.get(v), TEX_H)
    front = texs.get("on")
    if front is None and (out_dir / f"{prefix}_on.webp").exists():
        front = cv2.imread(str(out_dir / f"{prefix}_on.webp"), cv2.IMREAD_UNCHANGED)
    if arms and front is not None and "on" in arms and "on" in regs:
        fr = rects["front"]
        fmask = warp_mask(arms["on"], regs["on"], (fr[0], fr[2]), (fr[1], fr[3]), TEX_H) > 127
        smask = None
        if "yan" in texs and "yan" in arms:
            sr = rects["side"]
            smask = warp_mask(arms["yan"], regs["yan"], (sr[0], sr[2]), (sr[1], sr[3]), TEX_H) > 127
        fill_arms(front, fmask, texs.get("arka"), texs.get("yan"), smask)
    names = {}
    for v, tex in texs.items():
        name = f"{prefix}_{v}.webp"
        cv2.imwrite(str(out_dir / name), tex, [cv2.IMWRITE_WEBP_QUALITY, 92])
        names[v] = name
    return names


def export_glb(mesh, path: Path, vis: Optional[np.ndarray] = None) -> None:
    """cm ağı → metre GLB. vis (N, 4) verilirse COLOR_0 olarak yazılır: R=+x, G=-x, B=+z, A=-z görünürlüğü."""
    import trimesh

    m = mesh.copy()
    m.apply_scale(0.01)            # cm → metre
    if vis is not None:
        m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.clip(vis * 255.0 + 0.5, 0, 255).astype(np.uint8))
    else:
        m.visual = trimesh.visual.ColorVisuals(m)
    _ = m.vertex_normals
    scene = trimesh.Scene(m)
    data = trimesh.exchange.gltf.export_glb(scene, include_normals=True)
    path.write_bytes(data)


def postprocess_mesh(mesh, out_dir: Path, stem: str, use_blender: bool, progress: Progress = _noop):
    """<stem>_raw.glb yazılır; Blender varsa <stem>.glb + <stem>.blend Blender'da üretilir, yoksa ham ağ kopyalanır.
    Dönüş: (yol adı 'blender' | 'python', not)."""
    raw = out_dir / f"{stem}_raw.glb"
    final = out_dir / f"{stem}.glb"
    export_glb(mesh, raw)
    if use_blender:
        from .blender_runner import find_blender, remesh_with_blender

        exe = find_blender()
        if exe:
            progress(0.8, "Blender ile yeniden örgüleniyor")
            ok, note = remesh_with_blender(exe, raw, final, MAX_FACES, blend=out_dir / f"{stem}.blend")
            if ok:
                return "blender", note
            print(f"[manken] Blender başarısız, Python yedek yolu: {note}")
            final.write_bytes(raw.read_bytes())
            return "python", note
    final.write_bytes(raw.read_bytes())
    return "python", None


def finalize_glb(glb: Path, vol: G.Volume) -> "object":
    """Son ağı (Blender ya da Python) okuyup görünürlük köşe renklerini ekleyerek yeniden yazar."""
    import trimesh

    m = trimesh.load(str(glb), force="mesh")
    m.apply_scale(100.0)
    vis = G.view_visibility(np.asarray(m.vertices), vol)
    export_glb(m, glb, vis)
    return m


def build_body(out_dir: Path, photos: Dict[str, str], height_cm: float, measurements: Dict[str, float],
               progress: Progress = _noop, analysis_cache: Optional[Path] = None,
               use_blender: bool = True) -> dict:
    """Profil gövdesi. photos: {'on','arka','yan'} → dosya yolu (ön ve yan zorunlu)."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = analysis_cache or (out_dir / "analysis")
    if not photos.get("on") or not photos.get("yan"):
        raise ValueError("Manken için en az ön ve yan fotoğraf gerekli.")
    progress(0.05, "Fotoğraflar analiz ediliyor (kişi maskesi + iskelet)")
    analyses: Dict[str, ViewAnalysis] = {}
    for i, v in enumerate(VIEW_KEYS):
        if photos.get(v):
            analyses[v] = analyze_file(Path(photos[v]), cache / f"{v}.npz")
            progress(0.08 + 0.12 * (i + 1), f"{v} görünüşü analiz edildi")
    masks, bodies, arms = {}, {}, {}
    for v, va in analyses.items():
        masks[v], bodies[v], arms[v] = _split_masks(va)
    progress(0.45, "Görünüşler ortak ölçüye kaydediliyor")
    regs = register_views(height_cm, masks, {v: va.landmarks for v, va in analyses.items()})
    keys = key_heights(regs["on"], analyses["on"].landmarks)
    legs = leg_chains(regs["on"], analyses["on"].landmarks)
    progress(0.55, "Kesitler ölçülere oturtuluyor")
    parts = {v: (masks[v], bodies[v], arms[v]) for v in masks}
    secs, mesh, meas, svol = _geometry(height_cm, parts, regs, keys, measurements, legs)
    progress(0.7, "Yüzey çıkarıldı")
    mesh = G.decimate(mesh, MAX_FACES)
    final = out_dir / "body.glb"
    pipeline, blender_note = postprocess_mesh(mesh, out_dir, "body", use_blender, progress)
    mesh = finalize_glb(final, svol)
    progress(0.88, "Dokular hazırlanıyor")
    rects = _texture_rects(secs, height_cm)
    images = {v: cv2.imread(str(photos[v])) for v in analyses}
    tex = _write_textures(out_dir, "tex", images, regs, {v: texture_mask(analyses[v].labels, v) for v in analyses}, rects,
                           arms={v: lower_arm_mask(analyses[v].labels) for v in analyses})
    meta = {
        "version": 3,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
        "pipeline": pipeline,
        "blender_note": blender_note,
        "blend_file": "body.blend" if (out_dir / "body.blend").exists() else None,
        "height_cm": float(height_cm),
        "faces": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "bounds_cm": np.round(mesh.bounds, 2).tolist(),
        "rects_m": {k: [round(v / 100.0, 5) for v in r] for k, r in rects.items()},
        "textures": tex,
        "side_camera": "+x" if regs["yan"].flip else "-x",
        "keys_cm": {k: round(float(v), 1) for k, v in secs.keys.items()},
        "calibration": {k: v for k, v in secs.calib.items() if not k.startswith("_")},
        "shape_profile": secs.calib.get("_profile"),
        "legs_cm": legs,
        "measurements": meas,
        "regs": {v: r.to_dict() for v, r in regs.items()},
        "views": sorted(analyses),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    progress(0.95, "Şablon manken (Blender + MPFB)")
    try:
        from .template import ensure_template

        ensure_template(out_dir)
    except Exception:
        pass                       # şablon isteğe bağlı; silüet gövdesi yine çalışır
    progress(1.0, "Manken hazır")
    return meta


# ---------------------------------------------------------------------------
# Deneme sonuçları: dokular + giydirilmiş gövde
# ---------------------------------------------------------------------------
def tryon_textures(body_dir: Path, out_dir: Path, images: Dict[str, Optional[str]], prefix: str,
                   masks: Optional[Dict[str, np.ndarray]] = None, arms: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, str]:
    """Aynı kadrajdaki görüntüleri (deneme sonucu / ısı haritası kırpımı) gövdenin dokusu çerçevesine çevirir."""
    meta = json.loads((body_dir / "meta.json").read_text(encoding="utf-8"))
    regs = {v: ViewReg.from_dict(d) for v, d in meta["regs"].items()}
    rects = {k: [v * 100.0 for v in r] for k, r in meta["rects_m"].items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = {}
    for v in VIEW_KEYS:
        p = images.get(v)
        if p is None:
            continue
        img = cv2.imread(str(p)) if isinstance(p, (str, Path)) else p
        if img is None:
            continue
        imgs[v] = img
    if masks is None:
        masks = {}
        for v in imgs:
            cache = body_dir / "analysis" / f"{v}.npz"
            if cache.exists():
                lab = ViewAnalysis.load(cache).labels
                masks[v] = texture_mask(lab, v)
                arms = dict(arms or {}, **{v: lower_arm_mask(lab)})
    return _write_textures(out_dir, prefix, imgs, regs, masks, rects, arms=arms)


def heatmap_overlay(path: str, photo_w: int) -> Optional[np.ndarray]:
    """Isı haritası görüntüsü = [fotoğraf boyutlu kaplama | kesit paneli]; sol kısım kırpılır."""
    img = cv2.imread(str(path))
    if img is None:
        return None
    return img[:, :photo_w].copy() if img.shape[1] > photo_w else img


def dressed_masks(result_paths: Dict[str, str], cache_dir: Path) -> Dict[str, ViewAnalysis]:
    """Deneme sonucu görüntülerinin etiket haritaları (giysi silüeti) — önbellekli."""
    out = {}
    for v, p in result_paths.items():
        if p and Path(p).exists():
            out[v] = analyze_file(Path(p), cache_dir / f"seg_{v}.npz")
    return out


def build_dressed(body_dir: Path, out_dir: Path, result_paths: Dict[str, str], height_cm: float,
                  progress: Progress = _noop, analyses: Optional[Dict[str, ViewAnalysis]] = None,
                  use_blender: bool = True) -> dict:
    """Giydirilmiş gövde: deneme sonuçlarının silüetleri (etek kloşu, geniş paça, bol tişört) + gövde birleşimi.
    Kayıt dönüşümleri ve kesit profili gövdeden alınır (aynı kadraj)."""
    meta = json.loads((body_dir / "meta.json").read_text(encoding="utf-8"))
    regs = {v: ViewReg.from_dict(d) for v, d in meta["regs"].items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    progress(0.1, "Deneme görüntüleri segmentleniyor")
    analyses = analyses or dressed_masks(result_paths, out_dir)
    if "on" not in analyses or "yan" not in analyses:
        raise ValueError("Giydirilmiş gövde için ön ve yan deneme sonucu gerekli.")
    body_an = {v: ViewAnalysis.load(body_dir / "analysis" / f"{v}.npz") for v in ("on", "yan")}
    parts = {}
    for v in ("on", "yan"):
        lab = analyses[v].labels
        if lab.shape != body_an[v].labels.shape:
            lab = cv2.resize(lab, body_an[v].labels.shape[::-1], interpolation=cv2.INTER_NEAREST)
        m = person_mask(lab)
        arm = m & np.isin(lab, ARMS)
        parts[v] = (m, m & ~arm, arm)
    keys = _meta_keys(meta)
    progress(0.5, "Giysi kesitleri")
    secs = G.build_sections(height_cm, parts["on"][1], parts["on"][2], parts["yan"][1], parts["yan"][2], regs,
                            keys, shape_override=meta.get("shape_profile"), legs=meta.get("legs_cm"))
    vol_d = G.rasterize(secs)
    body_vol = _body_volume(body_dir, height_cm, meta, regs)
    if body_vol is not None:
        body_vol = G.grow_to(body_vol, secs)
        vol = G.union(body_vol, vol_d)
    else:
        vol = vol_d
    progress(0.7, "Yüzey çıkarılıyor")
    svol = G.smooth_volume(vol)
    mesh = G.decimate(G.extract_mesh(svol, sigma_cm=None), MAX_FACES)
    pipeline, note = postprocess_mesh(mesh, out_dir, "dressed", use_blender, progress)
    mesh = finalize_glb(out_dir / "dressed.glb", svol)
    dmasks = {}
    for v, va in analyses.items():
        if v not in regs:
            continue
        lab = va.labels
        shape = (regs[v].height, regs[v].width)
        if lab.shape != shape:
            lab = cv2.resize(lab, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        dmasks[v] = texture_mask(lab, v)
    info = {"faces": int(len(mesh.faces)), "bounds_cm": np.round(mesh.bounds, 2).tolist(), "pipeline": pipeline,
            "masks": dmasks}
    progress(1.0, "Giydirilmiş gövde hazır")
    return info


def _body_volume(body_dir: Path, height_cm: float, meta: dict, regs: Dict[str, ViewReg]) -> Optional[G.Volume]:
    """Gövdenin hacmini (analiz önbelleğinden) yeniden kurar — birleşim için."""
    try:
        an = {v: ViewAnalysis.load(body_dir / "analysis" / f"{v}.npz") for v in ("on", "yan")}
    except Exception:
        return None
    parts = {v: _split_masks(an[v]) for v in an}
    secs = G.build_sections(height_cm, parts["on"][1], parts["on"][2], parts["yan"][1], parts["yan"][2], regs,
                            _meta_keys(meta), shape_override=meta.get("shape_profile"), legs=meta.get("legs_cm"))
    return G.rasterize(secs)


def _meta_keys(meta: dict) -> Dict[str, float]:
    k = meta.get("keys_cm") or {}
    keys = {"shoulder": k.get("shoulder"), "hip": k.get("hip_joint"), "ankle": k.get("ankle")}
    return {a: b for a, b in keys.items() if b is not None}
