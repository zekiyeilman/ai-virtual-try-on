"""Kabin360 komut satırı (alt süreç işleri de bunu çağırır).

    python -m web.backend.cli seed                          # örnek veriyi kur (sunucu kapalıyken)
    python -m web.backend.cli mannequin --profile u1 --update-store
    python -m web.backend.cli dressed --tryon 3517702_u1_M --update-store
    python -m web.backend.cli dressed-all --profile u1 --update-store

Sunucunun iş kuyruğu bu komutları --update-store OLMADAN çalıştırır (depoyu yalnız sunucu yazar) ve sonucu
--out-json dosyasından okur. Segmentasyon CPU'da çalışır (CUDA_VISIBLE_DEVICES=-1), paylaşılan GPU'ya dokunmaz.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from . import config  # noqa: E402


def _progress_writer(path: Optional[str]) -> Callable[[float, str], None]:
    def write(p: float, msg: str) -> None:
        print(f"[{p:4.0%}] {msg}", flush=True)
        if path:
            try:
                Path(path).write_text(json.dumps({"progress": float(p), "message": msg}, ensure_ascii=False),
                                      encoding="utf-8")
            except OSError:
                pass
    return write


def cmd_seed(_a) -> dict:
    from .seed import seed
    from .store import get_store

    config.ensure_dirs()
    return seed(get_store())


def cmd_mannequin(a) -> dict:
    from .mannequin.build import build_body
    from .scenes import current_signature, mannequin_dir, profile_photos_abs
    from .store import get_store

    st = get_store()
    prof = st.get("profiles", a.profile)
    if prof is None:
        raise SystemExit(f"profil yok: {a.profile}")
    sig = current_signature(prof)
    out = mannequin_dir(prof["id"], sig)
    meas = {k: float(prof[k]) for k in ("chest", "waist", "hips") if prof.get(k)}
    meta = build_body(out, profile_photos_abs(prof), float(prof["height"]), meas,
                      progress=_progress_writer(a.progress), use_blender=not a.no_blender)
    res = {"profile_id": prof["id"], "version": sig, "pipeline": meta["pipeline"], "faces": meta["faces"],
           "seconds": meta["seconds"], "measurements": {k: {kk: vv for kk, vv in v.items() if kk != "ring"}
                                                        for k, v in meta["measurements"].items()}}
    if a.update_store:
        st.patch("profiles", prof["id"], mannequin={"status": "ready", "version": sig, "pipeline": meta["pipeline"],
                                                     "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return res


def build_dressed_for(tryon: dict, profile: dict, progress=None, use_blender: bool = True) -> dict:
    """Bir deneme için: sonuç görüntülerinin segmentasyonu (önbellek: seg_<görünüş>.npz) + giydirilmiş gövde +
    bu manken sürümündeki dokular."""
    from .mannequin.build import build_dressed, dressed_masks
    from .scenes import ensure_tryon_textures, ready_mannequin

    progress = progress or (lambda p, m: None)
    body_dir = ready_mannequin(profile)
    if body_dir is None:
        raise RuntimeError("Önce profilin 3B mankeni üretilmeli.")
    tdir = config.DATA_DIR / tryon["dir"]
    results = {v: str(tdir / n) for v, n in (tryon.get("files") or {}).get("result", {}).items()}
    progress(0.05, "Deneme görüntüleri segmentleniyor")
    an = dressed_masks(results, tdir)            # tdir/seg_<v>.npz
    out = tdir / f"m_{body_dir.name}"
    info = build_dressed(body_dir, out, results, float(profile["height"]),
                         progress=lambda p, m: progress(0.3 + 0.6 * p, m), analyses=an, use_blender=use_blender)
    progress(0.92, "Dokular hazırlanıyor")
    ensure_tryon_textures(tryon, body_dir)
    progress(1.0, "Giydirilmiş manken hazır")
    return {"tryon_id": tryon["id"], "version": body_dir.name, "faces": info["faces"], "pipeline": info["pipeline"]}


def cmd_dressed(a) -> dict:
    from .store import get_store

    st = get_store()
    t = st.get("tryons", a.tryon)
    if t is None:
        raise SystemExit(f"deneme yok: {a.tryon}")
    prof = st.get("profiles", t["profile_id"])
    res = build_dressed_for(t, prof, _progress_writer(a.progress), use_blender=not a.no_blender)
    if a.update_store:
        scene = dict(t.get("scene") or {})
        scene[res["version"]] = {"dressed": True, "pipeline": res["pipeline"]}
        st.patch("tryons", t["id"], scene=scene)
    return res


def cmd_dressed_all(a) -> dict:
    from .scenes import ready_mannequin
    from .store import get_store

    st = get_store()
    prof = st.get("profiles", a.profile)
    body = ready_mannequin(prof)
    if body is None:
        raise SystemExit("önce manken üretin")
    done, failed = [], []
    tryons = [t for t in st.all("tryons").values() if t["profile_id"] == a.profile]
    for i, t in enumerate(tryons):
        if (config.DATA_DIR / t["dir"] / f"m_{body.name}" / "dressed.glb").exists() and not a.force:
            continue
        try:
            print(f"== {i + 1}/{len(tryons)} {t['id']}", flush=True)
            res = build_dressed_for(t, prof, use_blender=not a.no_blender)
            done.append(res["tryon_id"])
            if a.update_store:
                scene = dict((st.get("tryons", t["id"]) or {}).get("scene") or {})
                scene[res["version"]] = {"dressed": True, "pipeline": res["pipeline"]}
                st.patch("tryons", t["id"], scene=scene)
        except Exception as e:
            traceback.print_exc()
            failed.append({"id": t["id"], "error": str(e)})
        _progress_writer(a.progress)((i + 1) / max(1, len(tryons)), f"{i + 1}/{len(tryons)} deneme")
    return {"done": done, "failed": failed}


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m web.backend.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("seed", "mannequin", "dressed", "dressed-all"):
        p = sub.add_parser(name)
        p.add_argument("--progress", default=None)
        p.add_argument("--out-json", default=None)
        p.add_argument("--update-store", action="store_true")
        p.add_argument("--no-blender", action="store_true")
        p.add_argument("--force", action="store_true")
        if name in ("mannequin", "dressed-all"):
            p.add_argument("--profile", default="u1")
        if name == "dressed":
            p.add_argument("--tryon", required=True)
    a = ap.parse_args(argv)
    fn = {"seed": cmd_seed, "mannequin": cmd_mannequin, "dressed": cmd_dressed, "dressed-all": cmd_dressed_all}[a.cmd]
    try:
        res = fn(a)
        ok = True
    except SystemExit:
        raise
    except Exception as e:
        traceback.print_exc()
        res, ok = {"error": str(e)}, False
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False)[:2000])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
