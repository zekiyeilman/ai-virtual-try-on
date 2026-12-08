"""Görsel gömme (DINOv2): ürün fotoğrafından öğrenilmiş öznitelik — geometrik ölçümün yakalamadığı kesim, kumaş,
kalıp bilgisi için. Manken Bedeni + Beden Farkı modeline PCA ile indirgenmiş olarak eklenir (`anchor_grade.EMB_PREFIXES`).

- Model: facebook/dinov2-small (Apache-2.0, ticari kullanıma açık), 384 boyutlu CLS gömmesi.
- Ürün başına iki gömme: düz zemin (`duz_on.jpg`, `ef_*`) ve manken fotoğrafı (`olcu_ref.jpg` ya da `on.jpg`,
  `em_*`). Görsel yoksa o grup NaN kalır (model eğitiminde ortalama ile doldurulur).
- Önbellek: ürün klasöründe `dino_embed.npz` (EMBED_VERSION değişince yeniden hesaplanır).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from .paths import PROJECT_ROOT

EMBED_MODEL = "facebook/dinov2-small"
EMBED_DIM = 384
EMBED_VERSION = 1
CACHE_NAME = "dino_embed.npz"
FLAT_IMAGES = ("duz_on.jpg",)
MODEL_IMAGES = ("olcu_ref.jpg", "on.jpg")
DATASET = PROJECT_ROOT / "dataset" / "defacto"
BATCH = 32

_MODEL = None


def _load():
    global _MODEL
    if _MODEL is None:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if dev == "cuda" else torch.float32
        proc = AutoImageProcessor.from_pretrained(EMBED_MODEL)
        model = AutoModel.from_pretrained(EMBED_MODEL, dtype=dtype).to(dev).eval()
        _MODEL = (proc, model, dev, dtype)
    return _MODEL


def embed_images(images_rgb: List[np.ndarray]) -> np.ndarray:
    """RGB görseller → (n, 384) L2-normalize CLS gömmeleri."""
    import torch

    proc, model, dev, dtype = _load()
    out = []
    for i in range(0, len(images_rgb), BATCH):
        batch = proc(images=images_rgb[i:i + BATCH], return_tensors="pt")
        with torch.no_grad():
            o = model(pixel_values=batch["pixel_values"].to(dev, dtype))
        v = o.pooler_output.float().cpu().numpy()
        out.append(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6))
    return np.concatenate(out) if out else np.zeros((0, EMBED_DIM), np.float32)


def combine(flat: Optional[np.ndarray], model: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Ürün vektörü: [düz zemin ‖ manken], eksik parça 0, L2 normalize (anchor_grade._product_embeddings ile aynı)."""
    if flat is None and model is None:
        return None
    z = np.zeros(EMBED_DIM, np.float32)
    v = np.concatenate([np.nan_to_num(flat if flat is not None else z), np.nan_to_num(model if model is not None else z)])
    return (v / max(float(np.linalg.norm(v)), 1e-6)).astype(np.float32)


def product_vector(folder: str) -> Optional[np.ndarray]:
    """Uygulama anı: kazınan ürün klasöründen (goruntu/) ürün vektörü. Düz zemin: duz_on.jpg ya da düz zemin
    olan on.jpg (kenar σ<15); manken: olcu_ref.jpg ya da manken fotoğrafı olan on.jpg. Görsel yoksa None."""
    from .scraper.view_classifier import border_sigma

    f = Path(folder)
    flat_img = _first_image(f, ("duz_on.jpg",))
    model_img = _first_image(f, ("olcu_ref.jpg",))
    on = _first_image(f, ("on.jpg",))
    if on is not None:
        is_flat = border_sigma(cv2.cvtColor(on, cv2.COLOR_RGB2BGR)) < 15.0
        if is_flat and flat_img is None:
            flat_img = on
        elif not is_flat and model_img is None:
            model_img = on
    imgs = [x for x in (flat_img, model_img) if x is not None]
    if not imgs:
        return None
    vecs = list(embed_images(imgs))
    flat_v = vecs.pop(0) if flat_img is not None else None
    model_v = vecs.pop(0) if model_img is not None else None
    return combine(flat_v, model_v)


def _first_image(folder: Path, names) -> Optional[np.ndarray]:
    for n in names:
        p = folder / n
        img = cv2.imread(str(p)) if p.exists() else None
        if img is not None:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return None


def _read_cache(folder: Path) -> Optional[Dict[str, np.ndarray]]:
    p = folder / CACHE_NAME
    if not p.exists():
        return None
    try:
        d = np.load(p)
        if int(d["version"]) != EMBED_VERSION:
            return None
        return {"flat": d["flat"], "model": d["model"]}
    except (OSError, ValueError, KeyError):
        return None


def build_all_embeddings(root: Path = DATASET, progress: Optional[Callable[[int, int, str], None]] = None):
    """Tüm ürünler için gömmeler (önbellekli, eksikler toplu GPU geçişiyle) → DataFrame(product_id, ef_*, em_*)."""
    import pandas as pd

    folders = sorted(p.parent for p in Path(root).glob("*/ground_truth.json"))
    todo = [f for f in folders if _read_cache(f) is None]
    for start in range(0, len(todo), BATCH * 4):
        chunk = todo[start:start + BATCH * 4]
        imgs, slots = [], []  # slots: (klasör, 'flat'|'model')
        for f in chunk:
            for kind, names in (("flat", FLAT_IMAGES), ("model", MODEL_IMAGES)):
                img = _first_image(f, names)
                if img is not None:
                    imgs.append(img)
                    slots.append((f, kind))
        vecs = embed_images(imgs)
        got: Dict[Path, Dict[str, np.ndarray]] = {}
        for (f, kind), v in zip(slots, vecs):
            got.setdefault(f, {})[kind] = v.astype(np.float32)
        nan = np.full(EMBED_DIM, np.nan, np.float32)
        for f in chunk:
            g = got.get(f, {})
            np.savez(f / CACHE_NAME, version=EMBED_VERSION, flat=g.get("flat", nan), model=g.get("model", nan))
        if progress:
            progress(min(start + len(chunk), len(todo)), len(todo), chunk[-1].name)

    rows = []
    for f in folders:
        c = _read_cache(f)
        if c is None:
            continue
        r = {"product_id": f.name}
        r.update({f"ef_{i:03d}": float(x) for i, x in enumerate(c["flat"])})
        r.update({f"em_{i:03d}": float(x) for i, x in enumerate(c["model"])})
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":  # elle: python -m vton.photo_embed
    df = build_all_embeddings(progress=lambda i, n, pid: print(f"{i}/{n} {pid}", flush=True))
    print(json.dumps({"urun": len(df), "duz_zemin_var": int(df["ef_000"].notna().sum()),
                      "manken_var": int(df["em_000"].notna().sum())}, ensure_ascii=False))
