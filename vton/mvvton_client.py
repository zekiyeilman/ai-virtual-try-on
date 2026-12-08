"""MV-VTON istemcisi: girdi paketini hazırlar ve Kaggle sunucusunun `/mvvton_tryon` uç noktasını çağırır.

MV-VTON (Wang ve ark., çok açılı MVG verisiyle eğitilmiş) yan/arka görünüşte kıyafetin ön ve arka ürün
fotoğrafını birlikte kullanır. Beklediği girdiler (sunucu: `colab/kaggle/mvvton_worker.py`):
  - kişi fotoğrafı, kıyafeti kabaca yerleştirilmiş kişi (`inpaint` = bizim yerel çizimimiz, eğitimdeki
    `warp_feat` karşılığı), maske (beyaz = yeniden çiz), kişinin OpenPose iskeleti,
  - ön ve arka ürün fotoğrafından (mankende giyili) yalnız kıyafet pikselleri + kıyafet maskesi + mankenin
    iskeleti.
İskeletler MediaPipe noktalarından OpenPose COCO-18 biçiminde (renkli elips uzuvlar, siyah zemin) çizilir.
Tüm görseller en-boy korunarak aynı 768×1024 çerçeveye sığdırılır (`letterbox_to_idm`); sunucu 512×512'ye
indirir. Lisans: MV-VTON CC BY-NC-SA 4.0 (ticari olmayan kullanım).
"""
from __future__ import annotations

import os
import tempfile
import zipfile
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

MVVTON_API_NAME = "/mvvton_tryon"
MVVTON_STEPS = 50
MVVTON_SEED = 23
MV_FILES = ("person.png", "inpaint.png", "mask.png", "skel_p.png", "cloth_f.png", "cloth_mask_f.png",
            "skel_cf.png", "cloth_b.png", "cloth_mask_b.png", "skel_cb.png")
ORDER = {"front": "1", "side": "2", "back": "3"}
CLOTH_BG = (255, 255, 255)  # kıyafet dışı zemin (BGR)

# OpenPose COCO-18 ← MediaPipe Pose (33) indeksleri; 1 (boyun) = omuz ortası
_COCO_FROM_MP = {0: 0, 2: 12, 3: 14, 4: 16, 5: 11, 6: 13, 7: 15, 8: 24, 9: 26, 10: 28, 11: 23, 12: 25,
                 13: 27, 14: 5, 15: 2, 16: 8, 17: 7}
# pytorch-openpose `draw_bodypose` (1 tabanlı uzuv çiftleri, ilk 17 uzuv çizilir) ve RGB renkleri
LIMB_SEQ = [(2, 3), (2, 6), (3, 4), (4, 5), (6, 7), (7, 8), (2, 9), (9, 10), (10, 11), (2, 12), (12, 13),
            (13, 14), (2, 1), (1, 15), (15, 17), (1, 16), (16, 18)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
          (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
          (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]
_ENDPOINTS: Dict[str, set] = {}


def coco18_from_mediapipe(landmarks, w: int, h: int, vis_thr: float = 0.3) -> np.ndarray:
    """MediaPipe noktaları → (18, 2) piksel; görünmeyen/eksik nokta NaN (OpenPose gibi çizilmez)."""
    kp = np.full((18, 2), np.nan, np.float32)
    if landmarks is None:
        return kp
    lm = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
    xy = np.array([[p.x * w, p.y * h] for p in lm], np.float32)
    vis = np.array([getattr(p, "visibility", 1.0) for p in lm], np.float32)
    for c, m in _COCO_FROM_MP.items():
        if vis[m] >= vis_thr:
            kp[c] = xy[m]
    if vis[11] >= vis_thr and vis[12] >= vis_thr:
        kp[1] = 0.5 * (xy[11] + xy[12])
    return kp


def draw_openpose(kp: np.ndarray, w: int, h: int) -> np.ndarray:
    """OpenPose gövde iskeleti (RGB, siyah zemin). Kalınlık çerçeve genişliğiyle ölçeklenir."""
    canvas = np.zeros((h, w, 3), np.uint8)
    stick = max(2, int(round(0.012 * w)))
    rad = max(2, int(round(0.006 * w)))
    for i in range(18):
        if np.all(np.isfinite(kp[i])):
            cv2.circle(canvas, (int(kp[i, 0]), int(kp[i, 1])), rad, COLORS[i], thickness=-1)
    for i, (a, b) in enumerate(LIMB_SEQ):
        pa, pb = kp[a - 1], kp[b - 1]
        if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))):
            continue
        mx, my = (pa + pb) / 2.0
        length = float(np.hypot(*(pa - pb)))
        angle = float(np.degrees(np.arctan2(pa[1] - pb[1], pa[0] - pb[0])))
        poly = cv2.ellipse2Poly((int(mx), int(my)), (max(1, int(length / 2)), stick), int(angle), 0, 360, 1)
        cur = canvas.copy()
        cv2.fillConvexPoly(cur, poly, COLORS[i])
        canvas = cv2.addWeighted(canvas, 0.4, cur, 0.6, 0)
    return canvas


def pose_keypoints(bgr: np.ndarray) -> np.ndarray:
    """MediaPipe ile OpenPose COCO-18 noktaları (kişi yoksa hepsi NaN)."""
    from .category_router import get_global_models

    h, w = bgr.shape[:2]
    res = get_global_models().detect_pose(bgr)
    return coco18_from_mediapipe(getattr(res, "pose_landmarks", None), w, h)


def synthetic_worn_keypoints(mask: np.ndarray, view: str = "front") -> np.ndarray:
    """Askı/düz zemin kıyafetinde manken yok: kıyafeti giymiş hayali bir kişinin iskeleti (COCO-18).

    Gövde genişliği kıyafetin %60 yüksekliğindeki eninden, omuz genişliği bundan; baş, kollar ve bacaklar
    insan oranlarıyla (omuz genişliğine göre) yerleştirilir. Ön görünüşte kişinin sağı görüntünün solundadır;
    arka görünüşte taraflar ters ve yüz noktaları (burun, gözler) görünmez."""
    kp = np.full((18, 2), np.nan, np.float32)
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) < 10:
        return kp
    y0, y1 = float(rows[0]), float(rows[-1])
    yr = int(y0 + 0.6 * (y1 - y0))
    xs = np.flatnonzero(mask[yr])
    if len(xs) < 4:
        return kp
    cx, tw = 0.5 * (xs[0] + xs[-1]), float(xs[-1] - xs[0])
    sw = 0.9 * tw                         # omuz genişliği (bol kıyafette gövdeden biraz dar)
    sh_y = y0 + 0.06 * (y1 - y0)
    s = 1.0 if view != "back" else -1.0   # kişinin sağı: önde görüntü solu, arkada görüntü sağı
    r = lambda dx: cx - s * dx            # noqa: E731  kişinin sağ tarafı
    l_ = lambda dx: cx + s * dx           # noqa: E731
    hip_y = sh_y + 1.35 * sw
    pts = {1: (cx, sh_y), 2: (r(sw / 2), sh_y), 5: (l_(sw / 2), sh_y),
           3: (r(0.55 * sw), sh_y + 0.75 * sw), 6: (l_(0.55 * sw), sh_y + 0.75 * sw),
           4: (r(0.6 * sw), sh_y + 1.45 * sw), 7: (l_(0.6 * sw), sh_y + 1.45 * sw),
           8: (r(0.3 * sw), hip_y), 11: (l_(0.3 * sw), hip_y),
           9: (r(0.3 * sw), hip_y + 1.1 * sw), 12: (l_(0.3 * sw), hip_y + 1.1 * sw),
           10: (r(0.3 * sw), hip_y + 2.2 * sw), 13: (l_(0.3 * sw), hip_y + 2.2 * sw),
           16: (r(0.22 * sw), sh_y - 0.6 * sw), 17: (l_(0.22 * sw), sh_y - 0.6 * sw)}
    if view != "back":
        pts.update({0: (cx, sh_y - 0.55 * sw), 14: (r(0.1 * sw), sh_y - 0.65 * sw),
                    15: (l_(0.1 * sw), sh_y - 0.65 * sw)})
    for i, (x, y) in pts.items():
        kp[i] = (x, y)
    return kp


_SEG_NODE = None


def garment_mask(bgr: np.ndarray, garment_type: Optional[str]) -> np.ndarray:
    """Ürün fotoğrafında kıyafet maskesi (uygulamadaki ayıklayıcı: mankende SegFormer, askıda U2Net)."""
    global _SEG_NODE
    from .nodes.segmentation import SegFormerNode

    if _SEG_NODE is None:
        _SEG_NODE = SegFormerNode()
    fd, tmp = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        cv2.imwrite(tmp, bgr)
        _, full = _SEG_NODE.process_image(tmp, garment_type=garment_type or "Üst Giyim")
    finally:
        os.remove(tmp)
    if full is None or full.shape[:2] != bgr.shape[:2]:
        return np.zeros(bgr.shape[:2], bool)
    return full > 127


def _png(path: str, img: np.ndarray) -> None:
    if not cv2.imwrite(path, img):
        raise IOError(f"Yazılamadı: {path}")


def build_bundle(person_bgr: np.ndarray, inpaint_bgr: np.ndarray, mask: np.ndarray, front_bgr: np.ndarray,
                 back_bgr: Optional[np.ndarray], garment_type: Optional[str], zip_path: str,
                 pose_fn=pose_keypoints, garment_mask_fn=garment_mask) -> Tuple[int, int, int, int]:
    """Girdi paketini (MV_FILES) yazar. Dönüş: kişi çerçevesinin içerik kutusu (sonucu geri kırpmak için).

    Ürün fotoğrafında manken yoksa (askı/düz zemin) iskelet kıyafet şeklinden türetilir."""
    from .inference_api import letterbox_to_idm

    if inpaint_bgr.shape[:2] != person_bgr.shape[:2]:
        inpaint_bgr = cv2.resize(inpaint_bgr, (person_bgr.shape[1], person_bgr.shape[0]),
                                 interpolation=cv2.INTER_AREA)
    if mask.shape[:2] != person_bgr.shape[:2]:
        mask = cv2.resize(mask, (person_bgr.shape[1], person_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    p_lb, box = letterbox_to_idm(person_bgr)
    i_lb, _ = letterbox_to_idm(inpaint_bgr)
    m_lb, _ = letterbox_to_idm(np.where(mask > 127, 255, 0).astype(np.uint8), is_mask=True)
    H, W = p_lb.shape[:2]
    skel = lambda kp: cv2.cvtColor(draw_openpose(kp, W, H), cv2.COLOR_RGB2BGR)  # noqa: E731
    files = {"person.png": p_lb, "inpaint.png": i_lb, "mask.png": m_lb, "skel_p.png": skel(pose_fn(p_lb))}
    has_back = back_bgr is not None
    for k, src in (("f", front_bgr), ("b", back_bgr if has_back else front_bgr)):
        lb, _ = letterbox_to_idm(src)
        gm = garment_mask_fn(lb, garment_type)
        cloth = np.where(gm[..., None], lb, np.array(CLOTH_BG, np.uint8)[None, None, :]).astype(np.uint8)
        files[f"cloth_{k}.png"] = cloth
        files[f"cloth_mask_{k}.png"] = gm.astype(np.uint8) * 255
        kp = pose_fn(lb)
        if not np.all(np.isfinite(kp[[2, 5]])):  # manken yok → kıyafetten hayali giyen
            kp = synthetic_worn_keypoints(gm, "back" if (k == "b" and has_back) else "front")
        files[f"skel_c{k}.png"] = skel(kp)
    tmp = tempfile.mkdtemp(prefix="mvbundle_")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in MV_FILES:
            p = os.path.join(tmp, name)
            _png(p, files[name])
            z.write(p, arcname=name)
    return box


def server_endpoints(url: str) -> set:
    """Gradio sunucusunun adlandırılmış uç noktaları (önbellekli; bağlanılamazsa boş küme)."""
    url = (url or "").strip()
    if not url:
        return set()
    if url not in _ENDPOINTS:
        try:
            from gradio_client import Client

            from .inference_api import with_net_retry

            api = with_net_retry(lambda: Client(url, verbose=False).view_api(print_info=False, return_format="dict"),
                                 what="MV-VTON uç noktaları")
            _ENDPOINTS[url] = set((api or {}).get("named_endpoints", {}).keys())
        except Exception as e:
            print(f"[MV-VTON] Sunucu uç noktaları alınamadı ({e})")
            return set()
    return _ENDPOINTS[url]


def is_mvvton_server(url: str) -> bool:
    return MVVTON_API_NAME in server_endpoints(url)


def render_with_mvvton(person_img_path: str, inpaint_img_path: str, mask_img_path: str,
                       front_photo_path: str, back_photo_path: Optional[str], output_path: str, server_url: str,
                       orientation: str = "side", garment_type: Optional[str] = None,
                       steps: int = MVVTON_STEPS, seed: int = MVVTON_SEED) -> bool:
    """MV-VTON ile maske içini yeniden çizer; çıktı kişi fotoğrafı boyutunda `output_path`'e yazılır."""
    from .inference_api import unletterbox_from_idm

    person = cv2.imread(person_img_path)
    inpaint = cv2.imread(inpaint_img_path)
    mask = cv2.imread(mask_img_path, cv2.IMREAD_GRAYSCALE)
    front = cv2.imread(front_photo_path) if front_photo_path else None
    back = cv2.imread(back_photo_path) if back_photo_path and os.path.exists(back_photo_path) else None
    if person is None or inpaint is None or mask is None or front is None:
        print("[MV-VTON] Kişi, yerel çizim, maske ya da ön ürün fotoğrafı okunamadı.")
        return False
    zip_path = os.path.splitext(output_path)[0] + "_mv_inputs.zip"
    try:
        from gradio_client import Client, handle_file

        box = build_bundle(person, inpaint, mask, front, back, garment_type, zip_path)
        print(f"[MV-VTON] Render servisine bağlanılıyor: {server_url}")
        result = Client(server_url.strip(), verbose=False).predict(
            handle_file(zip_path), ORDER.get(orientation, "2"), int(steps), int(seed),
            api_name=MVVTON_API_NAME)
        res = cv2.imread(result[0] if isinstance(result, (list, tuple)) else result)
        if res is None:
            print("[MV-VTON] Sunucu çıktısı okunamadı.")
            return False
        res = cv2.resize(res, (768, 1024), interpolation=cv2.INTER_CUBIC)  # 512×512 → 3:4 çerçeve
        h, w = person.shape[:2]
        res = cv2.resize(unletterbox_from_idm(res, box), (w, h), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(output_path, res, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
        print(f"[SUCCESS] MV-VTON render tamamlandı -> {output_path}")
        return True
    except Exception as e:
        print(f"[ERROR] MV-VTON API hatası: {e}")
        return False
