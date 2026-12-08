"""Blender bulunursa manken ağının son işlemi (voxel remesh + yumuşatma + seyreltme + glTF) Blender'da yapılır.

Arama sırası: BLENDER_EXE ortam değişkeni → PATH → Windows standart kurulum klasörleri. Bulunamazsa Python
yedek yolu (marching cubes + Taubin) kullanılır; iki yol da aynı GLB sözleşmesini üretir.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple

SCRIPT = Path(__file__).resolve().parents[1] / "blender" / "remesh_glb.py"
_STD_DIRS = (r"C:\Program Files\Blender Foundation", r"C:\Program Files (x86)\Blender Foundation",
             r"C:\Program Files (x86)\Steam\steamapps\common\Blender")


def find_blender() -> Optional[str]:
    env = os.environ.get("BLENDER_EXE")
    if env and Path(env).is_file():
        return env
    w = shutil.which("blender")
    if w:
        return w
    for base in _STD_DIRS:
        b = Path(base)
        if not b.exists():
            continue
        direct = b / "blender.exe"
        if direct.is_file():
            return str(direct)
        cands = sorted(b.glob("Blender*/blender.exe"), reverse=True)   # en yeni sürüm önce
        if cands:
            return str(cands[0])
    return None


def blender_version(exe: str) -> Optional[str]:
    try:
        r = subprocess.run([exe, "-b", "--version"], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=60)
        first = (r.stdout or "").strip().splitlines()
        return first[0] if first else None
    except Exception:
        return None


def show_command(exe: str, src: Path, blend_out: Path) -> str:
    """Kullanıcının Blender penceresinde adımları izleyeceği komut (uygulama pencereyi kendisi açmaz)."""
    return (f'"{exe}" --factory-startup -P "{SCRIPT}" -- --in "{src}" --show --blend "{blend_out}"')


def remesh_with_blender(exe: str, src: Path, dst: Path, max_faces: int, voxel_m: float = 0.006,
                        smooth_iters: int = 4, timeout: int = 600,
                        blend: Optional[Path] = None) -> Tuple[bool, str]:
    cmd = [exe, "-b", "--factory-startup", "-P", str(SCRIPT), "--",
           "--in", str(src), "--out", str(dst), "--faces", str(int(max_faces)),
           "--voxel", f"{voxel_m:.5f}", "--smooth", str(int(smooth_iters))]
    if blend is not None:
        cmd += ["--blend", str(blend)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except Exception as e:
        return False, f"Blender çalıştırılamadı: {e}"
    ok = r.returncode == 0 and dst.exists() and dst.stat().st_size > 1000
    tail = "\n".join(((r.stdout or "") + (r.stderr or "")).strip().splitlines()[-6:])
    return ok, tail
