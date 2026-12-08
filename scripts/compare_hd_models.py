"""HD model karşılaştırması: aynı kişi + ürün için Yerel motor / CatVTON / MV-VTON yan yana.

Kaggle sunucusu (`colab/kaggle_vton_server.ipynb`) açıkken çalıştırılır; fotoğraflar senin bilgisayarından
sunucuya yalnız render için gider (Kaggle'a elle yükleme gerekmez).

    python scripts/compare_hd_models.py --server https://xxxx.gradio.live
    python scripts/compare_hd_models.py --server URL --user u2 --views yan arka --size L

Ürün: goruntu/on.jpg, arka.jpg (son kazınan ürün). Çıktı: out/hd_compare/<kullanıcı>_<görünüş>_{catvton,mvvton}.jpg
ve karşılaştırma tablosu out/hd_compare/<kullanıcı>_karsilastirma.jpg (Orijinal | Yerel | CatVTON | MV-VTON).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from size_sweep import FITS, USERS  # noqa: E402
from vton.engine import VTONEngine  # noqa: E402
from vton.inference_api import is_catvton_server, render_with_catvton  # noqa: E402
from vton.mvvton_client import is_mvvton_server, render_with_mvvton  # noqa: E402
from vton.nodes.segmentation import SegFormerNode  # noqa: E402
from vton.paths import goruntu  # noqa: E402

GT = "Üst Giyim (Tişört / Gömlek / Kazak / Ceket)"
ORIENT = {"on": "front", "yan": "side", "arka": "back"}
OUT = os.path.join(ROOT, "out", "hd_compare")


def paste_back(eng: VTONEngine, local_bgr: np.ndarray, hd_path: str, dmask: np.ndarray) -> bool:
    """Uygulamadaki gibi: yalnız kıyafet bölgesi (+ kenar payı) HD çıktıdan alınır."""
    hd = cv2.imread(hd_path)
    if hd is None:
        return False
    grow = cv2.dilate(dmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    cv2.imwrite(hd_path, eng._composite_diffusion_into_original(local_bgr, hd, grow, 13),
                [int(cv2.IMWRITE_JPEG_QUALITY), 97])
    return True


def labeled_crop(img, box, label, h=560):
    y0, y1, x0, x1 = box
    if img is None:
        img = np.full((y1, x1, 3), 230, np.uint8)
        label += " (yok)"
    c = img[y0:y1, x0:x1]
    c = cv2.resize(c, (int(c.shape[1] * h / c.shape[0]), h))
    cv2.rectangle(c, (0, 0), (c.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(c, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="Kaggle defterinin verdiği https://....gradio.live adresi")
    ap.add_argument("--user", default="u1", choices=sorted(USERS))
    ap.add_argument("--views", nargs="+", default=["on", "yan", "arka"], choices=list(ORIENT))
    ap.add_argument("--size", default="M")
    ap.add_argument("--fit", default="oversize", choices=sorted(FITS))
    ap.add_argument("--steps", type=int, default=50)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)

    has_cat, has_mv = is_catvton_server(a.server), is_mvvton_server(a.server)
    print(f"Sunucu: CatVTON={'var' if has_cat else 'YOK'}  MV-VTON={'var' if has_mv else 'YOK'}")
    if not (has_cat or has_mv):
        sys.exit("Sunucuya ulaşılamadı ya da uç nokta yok: Kaggle defterinin son hücresi çalışıyor mu?")

    eng, seg = VTONEngine(), SegFormerNode()
    u = USERS[a.user]
    rows = []
    for v in a.views:
        t0 = time.time()
        g_crop, _ = seg.process_image(goruntu(f"{v}.jpg") if os.path.exists(goruntu(f"{v}.jpg")) else goruntu("on.jpg"),
                                      garment_type=GT)
        g_path = os.path.join(OUT, f"garment_{v}.png")
        cv2.imwrite(g_path, g_crop)
        if v == "on":
            cv2.imwrite(goruntu("temp_garment_extracted_on.png"), g_crop)  # yan çizim ön rengi buradan alır
        person = goruntu(u["image"].format(a=v))
        base = os.path.join(OUT, f"{a.user}_{v}.jpg")
        eng.run(user_image_path=person, garment_image_path=g_path, original_on_jpg_path=goruntu(f"{v}.jpg"),
                output_name=base, user_measurements={**u["meas"], "gender": "Kadın"}, desired_size=a.size,
                model_worn_size="M", garment_type=GT, use_ai_render=False, colab_url="", fit_type=FITS[a.fit],
                fabric_stretch="Az Esnek (%2-3 Likra/Süprem)", gender="Kadın", scraped_garment=True)
        local = cv2.imread(base)
        dinit, dmask_p = base.replace(".jpg", "_dinit.jpg"), base.replace(".jpg", "_dmask.png")
        dmask = cv2.imread(dmask_p, cv2.IMREAD_GRAYSCALE)

        cat_p = base.replace(".jpg", "_catvton.jpg")
        if has_cat:
            t = time.time()
            if render_with_catvton(dinit, g_path, dmask_p, cat_p, a.server) and paste_back(eng, local, cat_p, dmask):
                print(f"  {v}: CatVTON {time.time() - t:.0f} sn")
        mv_p = base.replace(".jpg", "_mvvton.jpg")
        if has_mv:
            t = time.time()
            back = goruntu("arka.jpg") if os.path.exists(goruntu("arka.jpg")) else None
            if render_with_mvvton(person, dinit, dmask_p, goruntu("on.jpg"), back, mv_p, a.server,
                                  orientation=ORIENT[v], garment_type=GT, steps=a.steps) \
                    and paste_back(eng, local, mv_p, dmask):
                print(f"  {v}: MV-VTON {time.time() - t:.0f} sn")

        ys, xs = np.where(dmask > 0)
        pad = int(0.08 * local.shape[0])
        box = (max(0, ys.min() - pad), min(local.shape[0], ys.max() + pad),
               max(0, xs.min() - pad), min(local.shape[1], xs.max() + pad))
        tiles = [labeled_crop(cv2.imread(person), box, f"{v}: Orijinal"), labeled_crop(local, box, "Yerel motor"),
                 labeled_crop(cv2.imread(cat_p) if os.path.exists(cat_p) else None, box, "CatVTON"),
                 labeled_crop(cv2.imread(mv_p) if os.path.exists(mv_p) else None, box, "MV-VTON")]
        rows.append(np.hstack(tiles))
        print(f"{v}: bitti ({time.time() - t0:.0f} sn)")

    width = max(r.shape[1] for r in rows)
    sheet = np.vstack([cv2.copyMakeBorder(r, 0, 8, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                       for r in rows])
    out = os.path.join(OUT, f"{a.user}_karsilastirma.jpg")
    cv2.imwrite(out, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print("Karşılaştırma:", out)


if __name__ == "__main__":
    main()
