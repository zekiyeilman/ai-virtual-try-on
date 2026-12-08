"""Şablon (mağaza) mankeni: MPFB 2 + Blender ile profil ölçüsüne uyan, pürüzsüz taş-bej gövde.

MPFB (GPL-3.0) yalnız araç olarak, ayrı bir Blender kullanıcı klasöründe çalışır; depoya eklenmez. Araç klasörü:
KABIN360_MPFB ortam değişkeni ya da <depo>/out/tools/mpfb (içinde bl_user/ = MPFB eklentisi + CC0 varlıklar).
Kurulu değilse şablon yoktur ve görüntüleyici yalnız silüet gövdesini kullanır (hata değil).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Optional

from .. import config
from .blender_runner import find_blender

SCRIPT = Path(__file__).resolve().parents[1] / "blender" / "template_mannequin.py"
VERSION = 10          # betik/halka sözleşmesi değişince artır → şablonlar yeniden üretilir


def mpfb_root() -> Path:
    return Path(os.environ.get("KABIN360_MPFB") or (config.ROOT / "out" / "tools" / "mpfb"))


def mpfb_ready() -> bool:
    return (mpfb_root() / "bl_user").is_dir() and find_blender() is not None


def _inputs(meta: dict) -> Optional[dict]:
    ms = meta.get("measurements") or {}
    if not ms:
        return None
    tg = {k: float(v.get("target_cm") or v["model_cm"]) for k, v in ms.items()}
    lv = {k: float(v["y_cm"]) for k, v in ms.items()}
    return {"height_cm": float(meta["height_cm"]), "targets": tg, "levels_cm": lv, "arm_deg": 12.0, "v": VERSION}


def env() -> dict:
    e = dict(os.environ)
    e["BLENDER_USER_RESOURCES"] = str(mpfb_root() / "bl_user")
    e["PYTHONIOENCODING"] = "utf-8"
    return e


def show_command(body_dir: Path) -> str:
    exe = find_blender() or "blender"
    return (f'set BLENDER_USER_RESOURCES={mpfb_root() / "bl_user"}&& "{exe}" --factory-startup -P "{SCRIPT}" -- '
            f'--params "{body_dir / "template_in.json"}" --show --blend "{body_dir / "template_izleme.blend"}"')


def ensure_template(body_dir: Path, timeout: int = 600) -> Optional[dict]:
    """body_dir/template.glb|json|blend üretir (girdi aynıysa atlar). Dönüş: template.json içeriği ya da None."""
    meta_p = body_dir / "meta.json"
    if not meta_p.exists() or not mpfb_ready():
        return None
    inp = _inputs(json.loads(meta_p.read_text(encoding="utf-8")))
    if inp is None:
        return None
    out_json = body_dir / "template.json"
    if out_json.exists() and (body_dir / "template.glb").exists():
        try:
            old = json.loads(out_json.read_text(encoding="utf-8"))
            if old.get("inputs") == inp:
                return old
        except Exception:
            pass
    params = body_dir / "template_in.json"
    params.write_text(json.dumps(inp), encoding="utf-8")
    cmd = [find_blender(), "-b", "--factory-startup", "-P", str(SCRIPT), "--", "--params", str(params),
           "--out", str(body_dir / "template.glb"), "--blend", str(body_dir / "template.blend")]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env(),
                           timeout=timeout)
    except Exception:
        return None
    if r.returncode != 0 or not (body_dir / "template.glb").exists():
        return None
    try:
        rep = json.loads(out_json.read_text(encoding="utf-8"))
    except Exception:
        return None
    rep["inputs"] = inp
    out_json.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    return rep
