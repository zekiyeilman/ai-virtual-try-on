"""
Hybrid IDM-VTON Diffusion Inference API & VRAM-Safe Colab Pipeline Loader.

Resolves:
- Directive 1 (Vectorization): 100% vectorized NumPy & OpenCV matrix post-processing
  (zero Python 'for' loops over image rows/columns).
- Directive 2 (Dynamic Category Routing): Category-aware prompt generation and
  post-processing for 'upper_body', 'lower_body' (pants/skirts), and 'full_body' (dresses).
- Directive 6 (IDM-VTON VRAM Safety): Loads Colab diffusers pipeline components strictly with
  `torch_dtype=torch.float16`, `device_map='cuda'`, and `low_cpu_mem_usage=True`.
"""

from __future__ import annotations

import gc
import os
import shutil
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

from .category_router import CategoryRouter, get_global_models

# ---------------------------------------------------------------------------
# Stable IDM-VTON `/tryon` sampling parameters (same values for every category so the
# upper-body realism is never affected by the orientation/mask logic).
# ---------------------------------------------------------------------------
IDM_DENOISE_STEPS = 30       # IDM-VTON reference default: best quality/latency trade-off on a T4
IDM_SEED = 42                # fixed seed -> reproducible, stable results
IDM_USE_AUTO_CROP = False    # we pass our own mask + full frame, never the crop/resize shortcut
IDM_TARGET_WIDTH = 768
IDM_TARGET_HEIGHT = 1024


def letterbox_to_idm(img: np.ndarray, is_mask: bool = False):
    """Görseli en-boy oranını koruyarak 768×1024'e sığdırır, kalan kenarı doldurur.

    Doğrudan 768×1024'e germek kişiyi yatayda ~%12 genişletir (1696×2528 → 3:4): difüzyon kıyafeti şişmiş
    bir bedene çizer. Kişi fotoğrafı kenar piksel tekrarıyla (stüdyo duvarı sürer), maske 0 ile doldurulur.
    Dönüş: (768×1024 görsel, (x0, y0, w, h) içerik kutusu)."""
    h, w = img.shape[:2]
    s = min(IDM_TARGET_WIDTH / w, IDM_TARGET_HEIGHT / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA)
    x0, y0 = (IDM_TARGET_WIDTH - nw) // 2, (IDM_TARGET_HEIGHT - nh) // 2
    border = cv2.BORDER_CONSTANT if is_mask else cv2.BORDER_REPLICATE
    out = cv2.copyMakeBorder(small, y0, IDM_TARGET_HEIGHT - nh - y0, x0, IDM_TARGET_WIDTH - nw - x0, border, value=0)
    return out, (x0, y0, nw, nh)


def unletterbox_from_idm(result: np.ndarray, box) -> np.ndarray:
    """`letterbox_to_idm` kutusunu difüzyon çıktısından geri kırpar (çıktı başka çözünürlükteyse ölçeklenir)."""
    x0, y0, nw, nh = box
    rh, rw = result.shape[:2]
    sx, sy = rw / float(IDM_TARGET_WIDTH), rh / float(IDM_TARGET_HEIGHT)
    xa, ya = int(round(x0 * sx)), int(round(y0 * sy))
    xb, yb = min(rw, int(round((x0 + nw) * sx))), min(rh, int(round((y0 + nh) * sy)))
    return result[ya:yb, xa:xb]


# ---------------------------------------------------------------------------
# Directive 6: Colab T4 GPU VRAM-Safe IDM-VTON Diffusers Pipeline Loader
# ---------------------------------------------------------------------------
def load_idm_vton_pipeline_vram_safe(
    base_path: str = "/content/model_weights",
    tryon_pipeline_cls=None,
    unet_cls=None,
    unet_encoder_cls=None,
):
    """
    Directive 6: Load the IDM-VTON diffusers pipeline on Google Colab (T4 16GB GPU)
    strictly with `torch_dtype=torch.float16`, `device_map='cuda'`, and
    `low_cpu_mem_usage=True` to eliminate CPU RAM OOM crashes and PCIe bottlenecks.
    """
    from diffusers import AutoencoderKL, DDPMScheduler
    from transformers import (
        AutoTokenizer,
        CLIPImageProcessor,
        CLIPTextModel,
        CLIPTextModelWithProjection,
        CLIPVisionModelWithProjection,
    )

    common_kwargs = {
        "torch_dtype": torch.float16,
        "device_map": "cuda",
        "low_cpu_mem_usage": True,
    }

    vae = AutoencoderKL.from_pretrained(base_path, subfolder="vae", **common_kwargs)
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        base_path, subfolder="image_encoder", **common_kwargs
    )
    text_encoder_one = CLIPTextModel.from_pretrained(
        base_path, subfolder="text_encoder", **common_kwargs
    )
    text_encoder_two = CLIPTextModelWithProjection.from_pretrained(
        base_path, subfolder="text_encoder_2", **common_kwargs
    )

    tokenizer_one = AutoTokenizer.from_pretrained(base_path, subfolder="tokenizer", use_fast=False)
    tokenizer_two = AutoTokenizer.from_pretrained(base_path, subfolder="tokenizer_2", use_fast=False)
    noise_scheduler = DDPMScheduler.from_pretrained(base_path, subfolder="scheduler")

    unet = None
    if unet_cls is not None:
        unet = unet_cls.from_pretrained(base_path, subfolder="unet", **common_kwargs)

    unet_encoder = None
    if unet_encoder_cls is not None:
        unet_encoder = unet_encoder_cls.from_pretrained(
            base_path, subfolder="unet_encoder", **common_kwargs
        )

    if tryon_pipeline_cls is None:
        raise ValueError("tryon_pipeline_cls (TryonPipeline) must be provided when instantiating IDM-VTON.")

    pipe = tryon_pipeline_cls.from_pretrained(
        base_path,
        unet=unet,
        vae=vae,
        feature_extractor=CLIPImageProcessor(),
        text_encoder=text_encoder_one,
        text_encoder_2=text_encoder_two,
        tokenizer=tokenizer_one,
        tokenizer_2=tokenizer_two,
        scheduler=noise_scheduler,
        image_encoder=image_encoder,
        torch_dtype=torch.float16,
        device_map="cuda",
        low_cpu_mem_usage=True,
    )
    if unet_encoder is not None:
        pipe.unet_encoder = unet_encoder.to("cuda")

    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return pipe


# ---------------------------------------------------------------------------
# Studio Garment Preparation & Vectorized HD Print Restoration
# ---------------------------------------------------------------------------
def _garment_pixels(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(BGR, kumaş maskesi): RGBA ise alfa, değilse beyaz stüdyo zemininden ayrışan pikseller."""
    if img.ndim == 3 and img.shape[2] == 4:
        return img[:, :, :3], img[:, :, 3] > 200
    bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return bgr, np.max(255 - bgr, axis=2) > 22


def garment_print_mask(bgr: np.ndarray, fabric: np.ndarray) -> np.ndarray:
    """Kumaşın ana renginden belirgin ayrışan pikseller (baskı/logo/yazı). Kıvrım gölgesi L'de yarım ağırlıklıdır."""
    inner = cv2.erode(fabric.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if not np.any(inner):
        return np.zeros(fabric.shape, bool)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    med = np.median(lab[inner], axis=0)
    d = lab - med
    d[:, :, 0] *= 0.5
    return (np.linalg.norm(d, axis=2) > 22.0) & inner


def _garment_base_pixels(bgr: np.ndarray, fabric: np.ndarray) -> Optional[np.ndarray]:
    """Kumaşın baskı hariç pikselleri (N×3, OpenCV 8-bit Lab)."""
    base = fabric & ~cv2.dilate(garment_print_mask(bgr, fabric).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if np.count_nonzero(base) < 300:
        base = fabric
    if np.count_nonzero(base) < 300:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)[base]


def garment_base_lab(bgr: np.ndarray, fabric: np.ndarray) -> Optional[np.ndarray]:
    """Kumaşın baskı hariç ortanca rengi (OpenCV 8-bit Lab)."""
    px = _garment_base_pixels(bgr, fabric)
    return None if px is None else np.median(px, axis=0)


def _robust_sd(v: np.ndarray) -> float:
    p10, p90 = np.percentile(v, [10, 90])
    return max(float(p90 - p10) / 2.56, 1.0)


def garment_has_print(bgr: np.ndarray, fabric: np.ndarray) -> bool:
    n = np.count_nonzero(fabric)
    return bool(n > 0 and np.count_nonzero(garment_print_mask(bgr, fabric)) > 0.015 * n)


def garment_color_name(lab8: Optional[np.ndarray]) -> str:
    """Difüzyon metni için kaba İngilizce renk adı (8-bit Lab ortancasından)."""
    if lab8 is None:
        return ""
    L = float(lab8[0]) * 100.0 / 255.0
    a, b = float(lab8[1]) - 128.0, float(lab8[2]) - 128.0
    chroma = float(np.hypot(a, b))
    if chroma < 9.0:
        for lim, name in ((14, "black"), (42, "charcoal dark grey"), (62, "grey"), (84, "light grey")):
            if L < lim:
                return name
        return "white"
    hue = float(np.degrees(np.arctan2(b, a))) % 360.0
    if hue < 20 or hue >= 345:
        return "pink" if L > 62 else "burgundy red"
    if hue < 50:
        return "pink" if L > 72 else ("burgundy" if L < 32 else "red")
    if hue < 75:
        if L < 45:
            return "brown"
        return "beige" if chroma < 28 else "orange"
    if hue < 105:
        if L < 55:
            return "olive khaki"
        return "cream beige" if chroma < 30 else "yellow"
    if hue < 170:
        return "dark green" if L < 40 else "green"
    if hue < 230:
        return "teal"
    if hue < 300:
        return "navy blue" if L < 35 else ("light blue" if L > 70 else "blue")
    return "lilac" if L > 65 else "purple"


def strip_garment_print(bgr: np.ndarray, fabric: np.ndarray) -> np.ndarray:
    """Baskıyı kumaşla doldurur (yan görünüş: ön baskı profilde görünmez, difüzyon onu yana yamuk basmasın)."""
    pm = garment_print_mask(bgr, fabric)
    if not np.any(pm):
        return bgr
    # baskının ince çizgileri arası da kapanır (koyu-üstü-koyu çizgi kalıntısı leke bırakmasın)
    k = max(15, int(0.04 * max(bgr.shape[:2]))) | 1
    pm = cv2.morphologyEx(pm.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    pm = cv2.dilate(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    pm[~fabric] = 0
    return cv2.inpaint(bgr, pm, 15, cv2.INPAINT_TELEA)


DENIM_WORDS = ("jean", "denim", "kot ", "kot şort", "kot etek", "kot pantolon", "jeggıng", "jegging")


def color_match_applies(canonical_category: str, product_name: str = "") -> bool:
    """HD sonucun ürün rengine çekilmesi: üst giyim/elbisede her zaman; alt giyimde kot dışında (yıkamalı kotta
    ortanca renk eşleme dokuyu düzleştirip yeşile çekiyordu; düz renkli etek/kumaş pantolonda bordo kahveye
    kayıyordu)."""
    if canonical_category in ("upper_body", "full_body"):
        return True
    if canonical_category != "lower_body":
        return False
    n = " " + str(product_name or "").replace("İ", "i").replace("I", "ı").lower() + " "
    return not any(k in n for k in DENIM_WORDS)


def match_garment_color(hd_bgr: np.ndarray, garment_img: np.ndarray, seg: Optional[np.ndarray] = None,
                        labels=(4,), region: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Difüzyonun kıyafet tonunu ürün fotoğrafının rengine çeker (IDM-VTON koyu kumaşı kimi zaman açar, kimi zaman
    siyaha çeker). L ortanca + yayılım eşlenir (kıvrım kontrastı ürünle aynı kalır), a/b farkla düzeltilir;
    yalnız HD'deki üst giyim (SegFormer 4) pikselleri.
    """
    g_bgr, fabric = _garment_pixels(garment_img)
    prod_px = _garment_base_pixels(g_bgr, fabric)
    if prod_px is None:
        return hd_bgr
    prod = np.median(prod_px, axis=0)
    if seg is None:
        seg = get_global_models().get_semantic_map(hd_bgr)
    gm = np.isin(seg, labels)
    if region is not None:   # yalnız yeniden çizilen alan (etekte maske dışındaki siyah tayt da 6 etiketliydi → pembe)
        gm &= (region > 0) if region.shape[:2] == gm.shape else cv2.resize(
            (region > 0).astype(np.uint8), (gm.shape[1], gm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    gm = cv2.erode(gm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if np.count_nonzero(gm) < 2000:
        return hd_bgr
    lab = cv2.cvtColor(hd_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hd_px = lab[gm]
    hd_med = np.median(hd_px, axis=0)
    # düz serili ürün fotoğrafında kıvrım az: vücuttaki kıvrımlar en çok %15 yumuşatılır
    # üst sınır 1,1: ürün fotoğrafının kıvrım/gölge kontrastı HD'ye taşınırken hafif lekeleri de büyütüyordu
    sd_ratio = float(np.clip(_robust_sd(prod_px[:, 0]) / _robust_sd(hd_px[:, 0]), 0.85, 1.1))
    d_ab = np.clip(prod[1:] - hd_med[1:], -20.0, 20.0)
    if abs(prod[0] - hd_med[0]) < 2.0 and abs(sd_ratio - 1.0) < 0.05 and float(np.abs(d_ab).max()) < 2.0:
        return hd_bgr
    alpha = cv2.GaussianBlur(gm.astype(np.float32), (0, 0), 2.0)[..., None]
    target = lab.copy()
    target[:, :, 0] = (lab[:, :, 0] - hd_med[0]) * sd_ratio + prod[0]
    target[:, :, 1:] += d_ab
    out = lab * (1.0 - alpha) + target * alpha
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def prepare_studio_garment_image(garment_img_path: str, is_side_profile: bool = False) -> str:
    """
    Place RGBA/BGR extracted garment onto a 768x1024 (3:4) pure white studio canvas
    expected by IDM-VTON while preserving aspect ratio. Yan görünüşte ön kıyafet baskısız gönderilir.
    """
    source_path = garment_img_path
    if is_side_profile and garment_img_path:
        g_dir = os.path.dirname(garment_img_path)
        # yalnız bu çalıştırmada ayıklanan ön kıyafet (eski ürünün kalıntısı / askılı ham fotoğraf değil)
        for cand in ["temp_garment_extracted_on.png"]:
            cand_path = os.path.join(g_dir, cand)
            if os.path.exists(cand_path):
                source_path = cand_path
                break

    img = cv2.imread(source_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return garment_img_path

    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        bgr = img[:, :, :3]
        if is_side_profile:
            bgr = strip_garment_print(bgr, alpha > 200)
        a_f = (alpha.astype(np.float32) / 255.0)[:, :, None]
        white_bg = np.full_like(bgr, 255)
        comp = (a_f * bgr + (1.0 - a_f) * white_bg).astype(np.uint8)
    else:
        comp = img[:, :, :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if is_side_profile:
            comp = strip_garment_print(comp, _garment_pixels(comp)[1])

    target_w, target_h = 768, 1024
    canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
    gh, gw = comp.shape[:2]
    scale = min((target_w * 0.86) / max(gw, 1), (target_h * 0.86) / max(gh, 1))
    nw, nh = max(1, int(gw * scale)), max(1, int(gh * scale))
    resized = cv2.resize(comp, (nw, nh), interpolation=cv2.INTER_AREA)

    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized

    studio_path = os.path.join(os.path.dirname(garment_img_path), "temp_studio_garment.jpg")
    cv2.imwrite(studio_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return studio_path


def restore_garment_print(
    hd_bgr: np.ndarray, garment_bgra: np.ndarray, landmarks, h: int, w: int, garment_mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    100% vectorized restoration of high-frequency chest graphic prints blurred by
    VAE decoding during diffusion inference.

    `garment_mask` (HD'deki üst giyim maskesi) verilirse silme yalnız kumaşta yapılır ve arama alanı tişörtün
    gerçek genişliğine açılır: dönük (3/4) duruşta difüzyonun yana kaydırdığı bozuk baskı da silinir, yeni baskı
    onun yerine konur (iki baskı üst üste binmez).
    """
    if garment_bgra is None or landmarks is None:
        return hd_bgr

    if garment_bgra.ndim == 3 and garment_bgra.shape[2] == 4:
        alpha = garment_bgra[:, :, 3]
        ys, xs = np.where(alpha > 128)
        if len(ys) == 0:
            return hd_bgr
        cropped_g = garment_bgra[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    else:
        cropped_g = cv2.cvtColor(garment_bgra, cv2.COLOR_BGR2BGRA)
        diff_w = np.max(255 - garment_bgra, axis=2)
        cropped_g[:, :, 3] = np.where(diff_w > 22, 255, 0).astype(np.uint8)
        ys, xs = np.where(cropped_g[:, :, 3] > 128)
        if len(ys) > 0:
            cropped_g = cropped_g[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    g_h, g_w = cropped_g.shape[:2]
    ry1, ry2 = int(g_h * 0.19), int(g_h * 0.62)
    rx1, rx2 = int(g_w * 0.27), int(g_w * 0.73)
    roi_bgra = cropped_g[ry1:ry2, rx1:rx2]
    if roi_bgra.size == 0:
        return hd_bgr

    roi_bgr = roi_bgra[:, :, :3].astype(np.float32)
    roi_a = cv2.erode((roi_bgra[:, :, 3] > 210).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if not np.any(roi_a):
        return hd_bgr

    med_bgr = np.median(roi_bgr[roi_a], axis=0)
    prelim_print = (np.linalg.norm(roi_bgr - med_bgr, axis=2) > 28) & roi_a
    prelim_dilated = cv2.dilate(prelim_print.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

    bg_est = roi_bgr.copy()
    bg_est[prelim_dilated | (~roi_a)] = med_bgr
    local_flat_bg = cv2.GaussianBlur(bg_est, (71, 71), 0)

    diff_vec = roi_bgr - local_flat_bg
    signed_lum_diff = np.mean(diff_vec, axis=2)
    max_ch_diff = np.max(np.abs(diff_vec), axis=2)

    if np.mean(med_bgr) < 135.0:
        raw_strength = np.clip((np.maximum(signed_lum_diff, np.max(diff_vec, axis=2) * 0.85) - 10.0) / 32.0, 0.0, 1.0)
    else:
        raw_strength = np.clip((np.maximum(-signed_lum_diff, max_ch_diff * 0.85) - 14.0) / 32.0, 0.0, 1.0)

    raw_strength[~roi_a] = 0.0
    if np.sum(raw_strength > 0.25) < (roi_bgr.shape[0] * roi_bgr.shape[1] * 0.012):
        return hd_bgr

    print_alpha = cv2.GaussianBlur(raw_strength, (3, 3), 0)

    lm = landmarks.landmark
    l_sh = np.array([lm[11].x * w, lm[11].y * h], dtype=np.float32)
    r_sh = np.array([lm[12].x * w, lm[12].y * h], dtype=np.float32)

    sh_w = float(np.linalg.norm(l_sh - r_sh))
    mid_x = (l_sh[0] + r_sh[0]) * 0.5
    mid_y = (l_sh[1] + r_sh[1]) * 0.5

    dx = abs(l_sh[0] - r_sh[0])
    dy = (l_sh[1] - r_sh[1]) if l_sh[0] > r_sh[0] else (r_sh[1] - l_sh[1])
    angle_deg = float(-np.degrees(np.arctan2(dy, max(dx, 1.0))) * 0.5)

    chest_y1 = max(0, int(mid_y + sh_w * 0.02))
    chest_y2 = min(h, int(mid_y + sh_w * 1.25))
    chest_x1 = max(0, int(mid_x - sh_w * 0.50))
    chest_x2 = min(w, int(mid_x + sh_w * 0.50))

    use_mask = garment_mask is not None and garment_mask.shape[:2] == (h, w) and np.count_nonzero(garment_mask) > 2000
    fabric_full = None
    widened = False
    if use_mask:
        # kesin kumaş (kol/arka plan kenarı hariç); difüzyon baskıyı yana kaydırdıysa (3/4 duruş) arama alanı
        # tişörtün genişliğine açılır, yoksa omuz ortasındaki dar göğüs kutusu kalır (yen gölgesi silinmesin)
        fabric_full = cv2.erode((garment_mask > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        band = fabric_full[chest_y1:chest_y2]
        band_cols = np.where(band.any(axis=0))[0]
        if band_cols.size:
            wx1 = max(0, int(max(band_cols.min(), mid_x - sh_w)))
            wx2 = min(w, int(min(band_cols.max() + 1, mid_x + sh_w)))
            wide_f = hd_bgr[chest_y1:chest_y2, wx1:wx2].astype(np.float32)
            wide_fab = band[:, wx1:wx2]
            if np.count_nonzero(wide_fab) > 500:
                wd = np.linalg.norm(wide_f - np.median(wide_f[wide_fab], axis=0), axis=2)
                xs_p = np.where((wd > 28) & wide_fab)[1]
                if xs_p.size > 100 and abs(wx1 + float(np.median(xs_p)) - mid_x) > 0.2 * sh_w:
                    chest_x1, chest_x2, widened = wx1, wx2, True

    out = hd_bgr.copy()
    chest_roi = out[chest_y1:chest_y2, chest_x1:chest_x2].copy()
    if chest_roi.size == 0:
        return hd_bgr

    chest_f = chest_roi.astype(np.float32)
    on_fabric = np.ones(chest_roi.shape[:2], bool)
    if widened:  # normal ön duruşta eski (dar kutu, maskesiz) davranış birebir korunur
        on_fabric = fabric_full[chest_y1:chest_y2, chest_x1:chest_x2].copy()
        if np.count_nonzero(on_fabric) < 500:
            on_fabric[:] = True
    chest_med = np.median(chest_f[on_fabric], axis=0)
    chest_diff = np.linalg.norm(chest_f - chest_med, axis=2)
    erase_mask = np.where((chest_diff > 16) & on_fabric, 255, 0).astype(np.uint8)
    erase_mask = cv2.dilate(erase_mask, np.ones((15, 15), np.uint8))
    erase_mask[~on_fabric] = 0

    ys_e, xs_e = np.where((chest_diff > 28) & on_fabric)
    diff_cy = (chest_y1 + float(np.median(ys_e))) if len(ys_e) > 100 else None
    diff_cx = (chest_x1 + float(np.median(xs_e))) if len(ys_e) > 100 else None

    # doldurma komşu pikselden beslenir: kumaş dışı (ten/saç) kumaş rengine sabitlenir, içeri ten lekesi taşınmaz
    inpaint_src = chest_roi.copy()
    inpaint_src[~on_fabric] = np.clip(chest_med, 0, 255).astype(np.uint8)
    inpainted_chest = cv2.inpaint(inpaint_src, erase_mask, 9, cv2.INPAINT_TELEA)
    # yumuşatma yalnız kumaş pikselleriyle (normalize bulanıklık): ten/arka plan kumaşa karışmasın
    fab_f = on_fabric.astype(np.float32)
    smooth_chest = cv2.GaussianBlur(inpainted_chest.astype(np.float32) * fab_f[..., None], (35, 35), 0) / np.maximum(
        cv2.GaussianBlur(fab_f, (35, 35), 0), 1e-3)[..., None]
    rng = np.random.default_rng(42)
    grain = rng.normal(0.0, 1.4, (chest_roi.shape[0], chest_roi.shape[1])).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (3, 3), 0)[:, :, None]
    clean_chest_fabric = np.clip(smooth_chest + grain, 0, 255)

    ch_h, ch_w = chest_roi.shape[:2]
    feather = np.ones((ch_h, ch_w), dtype=np.float32)
    f_pad = int(min(ch_h, ch_w) * 0.14)
    if f_pad > 0:
        ramp = np.linspace(0.0, 1.0, f_pad, dtype=np.float32)
        feather[:f_pad, :] *= ramp[:, None]
        feather[-f_pad:, :] *= ramp[::-1, None]
        feather[:, :f_pad] *= ramp[None, :]
        feather[:, -f_pad:] *= ramp[None, ::-1]

    erase_w = cv2.GaussianBlur((erase_mask > 0).astype(np.float32), (29, 29), 0) * feather * on_fabric
    cleaned_chest = (erase_w[:, :, None] * clean_chest_fabric + (1.0 - erase_w[:, :, None]) * chest_f).astype(np.uint8)
    out[chest_y1:chest_y2, chest_x1:chest_x2] = cleaned_chest

    scale_x = (sh_w * 1.95) / float(g_w)
    scale_y = scale_x
    y_collar = mid_y - sh_w * 0.19

    ys_p, _ = np.where(raw_strength > 0.3)
    src_print_cy = float(np.median(ys_p)) if len(ys_p) > 0 else (roi_bgr.shape[0] / 2.0)

    anat_cy = y_collar + (ry1 + src_print_cy) * scale_y
    target_print_cy = (
        (0.55 * diff_cy + 0.45 * anat_cy)
        if (diff_cy is not None and abs(diff_cy - anat_cy) < sh_w * 0.35)
        else anat_cy
    )
    if diff_cx is not None and widened and abs(diff_cx - mid_x) < sh_w * 0.6:
        dst_cx = 0.8 * diff_cx + 0.2 * mid_x  # dönük gövdede baskı difüzyonun koyduğu yerde
    elif diff_cx is not None and abs(diff_cx - mid_x) < sh_w * 0.2:
        dst_cx = 0.5 * diff_cx + 0.5 * mid_x
    else:
        dst_cx = mid_x
    dst_cy = target_print_cy + ((roi_bgr.shape[0] / 2.0) - src_print_cy) * scale_y

    ph, pw = roi_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle_deg, scale_x)
    M[0, 2] += dst_cx - pw / 2.0
    M[1, 2] += dst_cy - ph / 2.0

    warped_src = cv2.warpAffine(roi_bgr, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    warped_bg = cv2.warpAffine(local_flat_bg, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    warped_print_alpha = cv2.warpAffine(print_alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    box_mask = np.ones((ph, pw), dtype=np.float32)
    b_pad = int(min(ph, pw) * 0.10)
    if b_pad > 0:
        b_ramp = np.linspace(0.0, 1.0, b_pad, dtype=np.float32)
        box_mask[:b_pad, :] *= b_ramp[:, None]
        box_mask[-b_pad:, :] *= b_ramp[::-1, None]
        box_mask[:, :b_pad] *= b_ramp[None, :]
        box_mask[:, -b_pad:] *= b_ramp[None, ::-1]
    warped_box_mask = cv2.warpAffine(box_mask, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    ys_w, xs_w = np.where(warped_box_mask > 0.01)
    if len(ys_w) == 0:
        return out

    wy1, wy2 = ys_w.min(), ys_w.max()
    wx1, wx2 = xs_w.min(), xs_w.max()

    base_fabric = out[wy1 : wy2 + 1, wx1 : wx2 + 1].astype(np.float32)
    smooth_base = cv2.GaussianBlur(base_fabric, (25, 25), 0)
    fabric_lum = np.mean(smooth_base, axis=2, keepdims=True)
    med_lum = max(float(np.mean(chest_med)), 1.0)
    shading_mod = np.clip(fabric_lum / med_lum, 0.78, 1.18)

    w_src_crop = warped_src[wy1 : wy2 + 1, wx1 : wx2 + 1]
    w_bg_crop = warped_bg[wy1 : wy2 + 1, wx1 : wx2 + 1]
    w_pa_crop = (warped_print_alpha[wy1 : wy2 + 1, wx1 : wx2 + 1] * warped_box_mask[wy1 : wy2 + 1, wx1 : wx2 + 1])[:, :, None]

    warped_diff = w_src_crop - w_bg_crop
    target_print_pixel = np.clip(base_fabric + warped_diff * shading_mod * 1.05, 0, 255)

    final_roi = np.clip(w_pa_crop * target_print_pixel + (1.0 - w_pa_crop) * base_fabric, 0, 255).astype(np.uint8)
    out[wy1 : wy2 + 1, wx1 : wx2 + 1] = final_roi
    return out


def restore_side_garment_print(
    hd_f: np.ndarray,
    front_garment_bgra: np.ndarray,
    uh: int,
    uw: int,
    shirt_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    100% vectorized cylindrical foreshortening projection of the front chest graphic
    onto the side-profile view (zero Python for-loops).
    """
    if front_garment_bgra is None:
        return hd_f

    if front_garment_bgra.ndim == 3 and front_garment_bgra.shape[2] == 4:
        ga = front_garment_bgra[:, :, 3]
        ys_g, xs_g = np.where(ga > 128)
        if len(ys_g) == 0:
            return hd_f
        gc = front_garment_bgra[ys_g.min() : ys_g.max() + 1, xs_g.min() : xs_g.max() + 1, :3].astype(np.float32)
    else:
        gc = front_garment_bgra[:, :, :3].astype(np.float32)

    gh, gw = gc.shape[:2]
    py1_g, py2_g = int(gh * 0.21), int(gh * 0.54)
    px1_g, px2_g = int(gw * 0.29), int(gw * 0.71)
    p_src = gc[py1_g:py2_g, px1_g:px2_g]
    if p_src.size == 0:
        return hd_f

    ph_g, pw_g = p_src.shape[:2]
    chest_med = np.median(p_src, axis=(0, 1))
    p_bg = cv2.morphologyEx(p_src, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
    p_bg = cv2.GaussianBlur(p_bg, (51, 51), 0)
    p_bg = 0.65 * p_bg + 0.35 * chest_med[None, None, :]
    p_diff = np.maximum(0.0, p_src - p_bg)
    p_diff_lum = np.max(np.abs(p_src - p_bg), axis=2)

    p_alpha = np.clip((p_diff_lum - 8.0) / 24.0, 0.0, 1.0)
    if np.sum(p_alpha > 0.15) < 40:
        return hd_f
    p_alpha = cv2.GaussianBlur(p_alpha, (3, 3), 0)

    # Vectorized border feathering (Zero Python for-loops)
    f_px = max(1, min(28, ph_g // 5, pw_g // 5))
    dist_y = np.minimum(np.arange(ph_g, dtype=np.float32), np.arange(ph_g - 1, -1, -1, dtype=np.float32))
    dist_x = np.minimum(np.arange(pw_g, dtype=np.float32), np.arange(pw_g - 1, -1, -1, dtype=np.float32))
    wy_f = np.clip(dist_y / float(f_px), 0.0, 1.0) ** 1.5
    wx_f = np.clip(dist_x / float(f_px), 0.0, 1.0) ** 1.5
    b_mask = np.minimum(wy_f[:, None], wx_f[None, :])
    p_alpha *= b_mask

    ty1, ty2 = int(uh * 0.285), int(uh * 0.445)
    if shirt_mask is not None and shirt_mask.shape[:2] == (uh, uw):
        band_mask = shirt_mask[ty1:ty2, :] > 0.5
        if np.any(band_mask):
            xs_band = np.where(band_mask)[1]
            left_edge = int(np.percentile(xs_band, 3))
            span_w = max(24, int((np.percentile(xs_band, 95) - left_edge) * 0.38))
            tx1 = max(0, left_edge + 3)
            tx2 = min(uw, tx1 + span_w)
        else:
            tx1, tx2 = int(uw * 0.410), int(uw * 0.496)
    else:
        tx1, tx2 = int(uw * 0.410), int(uw * 0.496)

    th, tw = ty2 - ty1, tx2 - tx1
    if th <= 10 or tw <= 10:
        return hd_f

    grid_y, grid_x = np.meshgrid(np.linspace(0.0, 1.0, th), np.linspace(0.0, 1.0, tw), indexing="ij")
    u_map = np.power(grid_x, 0.82) * (pw_g - 1)
    v_curve = -0.028 * (1.0 - grid_x) ** 1.5
    v_map = np.clip(grid_y + v_curve, 0.0, 1.0) * (ph_g - 1)

    warped_diff = cv2.remap(
        p_diff, u_map.astype(np.float32), v_map.astype(np.float32), cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )
    warped_alpha = cv2.remap(
        p_alpha, u_map.astype(np.float32), v_map.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )

    out_f = hd_f.copy()
    shirt_roi = out_f[ty1:ty2, tx1:tx2]
    shirt_lum = np.mean(shirt_roi, axis=2)
    if shirt_mask is not None and shirt_mask.shape[:2] == (uh, uw):
        inside_shirt = cv2.erode((shirt_mask[ty1:ty2, tx1:tx2] > 0.5).astype(np.uint8), np.ones((5, 7), np.uint8)).astype(np.float32)
    else:
        inside_shirt = cv2.erode((shirt_lum < 125.0).astype(np.uint8), np.ones((5, 7), np.uint8)).astype(np.float32)
    if np.sum(inside_shirt > 0.5) < 60:
        return hd_f
    inside_shirt = cv2.GaussianBlur(inside_shirt, (5, 5), 0)

    smooth_sh = cv2.GaussianBlur(shirt_roi, (25, 25), 0)
    sh_mod = np.clip(
        np.mean(smooth_sh, axis=2, keepdims=True) / max(1.0, float(np.median(shirt_lum[inside_shirt > 0.5]))),
        0.78,
        1.18,
    )
    final_alpha = (warped_alpha * inside_shirt)[:, :, None]
    out_f[ty1:ty2, tx1:tx2] = np.clip(shirt_roi + final_alpha * warped_diff * sh_mod * 1.05, 0, 255)
    return out_f


def postprocess_hd_render(
    person_img_path: str,
    garment_img_path: str,
    hd_output_path: str,
    mask_img_path: Optional[str] = None,
    is_side_profile: bool = False,
    is_back_view: bool = False,
    landmarks=None,
    garment_type: str = "Üst Giyim",
) -> None:
    """
    HD render son işleme: difüzyon çıktısını özgün çözünürlüğe getirir, üst giyimde kumaş tonunu ürün
    rengine eşler ve ön görünüşte baskıyı geri yükler (yan görünüşe baskısız kıyafet gönderilir).
    """
    user_bgr = cv2.imread(person_img_path)
    hd_bgr = cv2.imread(hd_output_path)
    if user_bgr is None or hd_bgr is None:
        return

    uh, uw = user_bgr.shape[:2]
    if hd_bgr.shape[:2] != (uh, uw):
        hd_bgr = cv2.resize(hd_bgr, (uw, uh), interpolation=cv2.INTER_LANCZOS4)

    route = CategoryRouter.resolve_route(garment_type)

    if landmarks is None:
        res = get_global_models().detect_pose(user_bgr, is_rgb=False)
        landmarks = res.pose_landmarks

    if route.canonical_category != "upper_body":
        cv2.imwrite(hd_output_path, hd_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        return

    garment_img = cv2.imread(garment_img_path, cv2.IMREAD_UNCHANGED) if garment_img_path and os.path.exists(garment_img_path) else None
    if garment_img is not None:
        # önce ton ürüne çekilir, baskı onarımı düzeltilmiş kumaşın üzerine yapılır
        seg = get_global_models().get_semantic_map(hd_bgr)
        hd_bgr = match_garment_color(hd_bgr, garment_img, seg)
        if not is_side_profile and not is_back_view:
            hd_bgr = restore_garment_print(hd_bgr, garment_img, landmarks, uh, uw, garment_mask=(seg == 4))

    cv2.imwrite(hd_output_path, hd_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def build_category_diffusion_prompt(
    garment_type: str = "Üst Giyim",
    fit_type: str = "Oversize / Rahat Kalıp",
    is_side_profile: bool = False,
    is_back_view: bool = False,
    color_name: str = "",
    has_print: Optional[bool] = None,
) -> str:
    """Build category-specific natural language description for IDM-VTON (renk/baskı kıyafet görselinden)."""
    route = CategoryRouter.resolve_route(garment_type)
    fit_low = str(fit_type).lower()
    if "oversize" in fit_low or "rahat" in fit_low:
        fit_en = "oversized relaxed fit"
    elif "slim" in fit_low or "dar kal" in fit_low:
        fit_en = "slim fitted"
    elif "bodycon" in fit_low or "skinny" in fit_low:
        fit_en = "bodycon skin-tight"
    else:
        fit_en = "regular classic fit"

    view_suffix = (
        ", side profile view" if is_side_profile else (", back view" if is_back_view else ", front view")
    )

    if route.canonical_category == "lower_body":
        if route.sub_category == "skirt":
            return f"A {fit_en} skirt with natural fabric drape{view_suffix}"
        return f"A pair of {fit_en} trousers pants with natural leg drape{view_suffix}"

    if route.canonical_category == "full_body":
        return f"A {fit_en} full-body dress with natural waist and skirt drape{view_suffix}"

    col = f"{color_name} " if color_name else ""
    if is_side_profile:
        return f"A plain solid {col}{fit_en} t-shirt, side profile view"
    if is_back_view:
        if has_print:
            return f"A {col}{fit_en} t-shirt with back graphic print, back view"
        return f"A plain solid {col}{fit_en} t-shirt, back view"
    if has_print is False:
        return f"A plain solid {col}{fit_en} t-shirt"
    return f"A {col}{fit_en} t-shirt with front graphic print"


_HF_SPACE_COOLDOWN_UNTIL: float = 0.0
_HF_QUOTA_RESET_AT: float = 0.0  # ZeroGPU günlük kotası bitince Space'in bildirdiği yenilenme anı


def hf_quota_wait_seconds(message: str) -> Optional[float]:
    """ZeroGPU kota hatasındaki 'Try again in H:MM:SS' süresi (sn); başka hata ise None."""
    import re

    m = re.search(r"try again in\s+(\d+):(\d{1,2}):(\d{1,2})", str(message), re.IGNORECASE)
    if not m:
        return None
    hh, mm, ss = (int(g) for g in m.groups())
    return float(hh * 3600 + mm * 60 + ss)


def hf_quota_note() -> str:
    """Kota bitmişse arayüz için kısa açıklama, değilse boş metin."""
    import time

    left = _HF_QUOTA_RESET_AT - time.time()
    if left <= 0:
        return ""
    return (f"Hugging Face ücretsiz ZeroGPU günlük kotası doldu (~{int(left // 3600)} sa {int(left % 3600 // 60)} dk "
            "sonra yenilenir; ücretsiz hesap günde ~3 görünüş çizer)")


def render_with_idm_vton(
    person_img_path: str,
    garment_img_path: str,
    output_path: str,
    mask_img_path: Optional[str] = None,
    garment_desc: str = "An oversized t-shirt with short sleeves",
    colab_url: str = "",
    is_side_profile: bool = False,
    is_back_view: bool = False,
    landmarks=None,
    garment_type: str = "Üst Giyim",
    fit_type: str = "Oversize / Rahat Kalıp",
    init_person_img_path: Optional[str] = None,
) -> bool:
    """
    Hybrid client inference entry point that sends the user image, studio-prepared
    garment, and anti-aliased category-conditional agnostic mask to the remote
    Google Colab T4 IDM-VTON server (or HuggingFace Space fallback).

    `init_person_img_path` (optional): image actually fed to the diffusion `TryonPipeline` as the
    person. Lower/full-body garments pass the pre-warped (bipedal TPS) composite here so the
    diffusion pass relights/fuses it; `person_img_path` stays the untouched original for post-processing.
    """
    import time

    global _HF_SPACE_COOLDOWN_UNTIL, _HF_QUOTA_RESET_AT
    is_custom_colab = bool(colab_url and colab_url.strip() != "")
    if not is_custom_colab and time.time() < _HF_SPACE_COOLDOWN_UNTIL:
        print("[API] Hugging Face ZeroGPU kotası/zaman aşımı nedeniyle aktif bekleme süresi (cooldown) içinde, hızlı motora geçiliyor.")
        return False

    print("\n" + "=" * 50)
    print("[API] Yüksek Çözünürlüklü (HD) IDM-VTON Render Katmanı Başlatılıyor...")
    print("=" * 50)

    req_timeout = 180.0 if is_custom_colab else 45.0
    try:
        import ssl

        ssl._create_default_https_context = ssl._create_unverified_context
        import httpx

        original_init = httpx.Client.__init__

        def patched_init(self, *args, **kwargs):
            kwargs["verify"] = False
            kwargs["timeout"] = httpx.Timeout(req_timeout, connect=12.0)
            original_init(self, *args, **kwargs)

        httpx.Client.__init__ = patched_init

        original_async_init = httpx.AsyncClient.__init__

        def patched_async_init(self, *args, **kwargs):
            kwargs["verify"] = False
            kwargs["timeout"] = httpx.Timeout(req_timeout, connect=12.0)
            original_async_init(self, *args, **kwargs)

        httpx.AsyncClient.__init__ = patched_async_init
    except Exception:
        pass

    try:
        from gradio_client import Client, handle_file
    except ImportError:
        print("[ERROR] gradio_client kütüphanesi bulunamadı! Lütfen 'pip install gradio_client' çalıştırın.")
        return False

    try:
        hf_token = os.environ.get("HF_TOKEN")
        if colab_url and colab_url.strip() != "":
            target_endpoint = colab_url.strip()
            print(f"[API] Render servisine bağlanılıyor: {target_endpoint}")
            client = Client(target_endpoint, ssl_verify=False, token=hf_token)
        else:
            target_space = os.environ.get("HF_SPACE", "yisol/IDM-VTON")
            print(f"[API] Varsayılan Hugging Face Space bağlanılıyor: {target_space}")
            client = Client(target_space, ssl_verify=False, token=hf_token)

        studio_garment_path = prepare_studio_garment_image(garment_img_path, is_side_profile=is_side_profile)
        color_name, has_print = "", None
        g_img = cv2.imread(garment_img_path, cv2.IMREAD_UNCHANGED)
        if g_img is not None:
            g_bgr, g_fab = _garment_pixels(g_img)
            color_name = garment_color_name(garment_base_lab(g_bgr, g_fab))
            has_print = garment_has_print(g_bgr, g_fab)
        garment_desc = build_category_diffusion_prompt(
            garment_type=garment_type,
            fit_type=fit_type,
            is_side_profile=is_side_profile,
            is_back_view=is_back_view,
            color_name=color_name,
            has_print=has_print,
        )
        print(f"[API] Kıyafet açıklaması: {garment_desc}")

        diffusion_person = (
            init_person_img_path
            if (init_person_img_path and os.path.exists(init_person_img_path))
            else person_img_path
        )

        # Pre-resize person and mask to IDM-VTON native 768x1024 (3-channel RGB) to prevent
        # Gradio ImageEditor 1-channel errors and HTTP payload disconnects on large 4MP+ images.
        upload_person_path = diffusion_person
        upload_mask_path = mask_img_path
        lb_box = None  # en-boy korunarak sığdırıldıysa içerik kutusu (dönüşte kırpılır)
        try:
            p_bgr = cv2.imread(diffusion_person)
            if p_bgr is not None:
                p_768, lb_box = letterbox_to_idm(p_bgr)
                upload_person_path = output_path.replace(".jpg", "_api_person_768.jpg")
                cv2.imwrite(upload_person_path, p_768, [int(cv2.IMWRITE_JPEG_QUALITY), 94])

            if mask_img_path and os.path.exists(mask_img_path):
                m_raw = cv2.imread(mask_img_path, cv2.IMREAD_UNCHANGED)
                if m_raw is not None:
                    if m_raw.ndim == 3:
                        m_gray = m_raw[:, :, 0]
                    else:
                        m_gray = m_raw
                    m_768, _ = letterbox_to_idm(m_gray, is_mask=True)
                    m_bgr = cv2.cvtColor(np.where(m_768 > 127, 255, 0).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                    upload_mask_path = output_path.replace(".jpg", "_api_mask_768.png")
                    cv2.imwrite(upload_mask_path, m_bgr)
        except Exception:
            pass

        layers = [handle_file(upload_mask_path)] if (upload_mask_path and os.path.exists(upload_mask_path)) else []
        is_checked = False if layers else True

        result = client.predict(
            dict({"background": handle_file(upload_person_path), "layers": layers, "composite": None}),
            handle_file(studio_garment_path),
            garment_desc,
            is_checked,
            IDM_USE_AUTO_CROP,
            IDM_DENOISE_STEPS,
            IDM_SEED,
            api_name="/tryon",
        )

        result_img_path = result[0] if isinstance(result, (list, tuple)) else result
        shutil.copy(result_img_path, output_path)
        if lb_box is not None:
            res_bgr = cv2.imread(output_path)
            if res_bgr is not None:
                cv2.imwrite(output_path, unletterbox_from_idm(res_bgr, lb_box), [int(cv2.IMWRITE_JPEG_QUALITY), 97])
        postprocess_hd_render(
            person_img_path=person_img_path,
            garment_img_path=garment_img_path,
            hd_output_path=output_path,
            mask_img_path=mask_img_path,
            is_side_profile=is_side_profile,
            is_back_view=is_back_view,
            landmarks=landmarks,
            garment_type=garment_type,
        )
        print(f"[SUCCESS] Fotogerçekçi HD Render Başarıyla Tamamlandı -> {output_path}")
        return True

    except Exception as e:
        if not is_custom_colab:
            wait = hf_quota_wait_seconds(str(e))
            if wait is not None:  # günlük kota bitti: yenilenene kadar HF'yi hiç deneme (her açıda ~1 dk kaybı)
                _HF_QUOTA_RESET_AT = time.time() + wait
            _HF_SPACE_COOLDOWN_UNTIL = time.time() + (wait if wait is not None else 180.0)
        print(f"\n[ERROR] IDM-VTON API Hatası: {e}")
        return False


# ---------------------------------------------------------------------------
# CatVTON (alt giyim / elbise / üst giyim) — colab/kaggle_vton_server.ipynb sunucusu
# ---------------------------------------------------------------------------
CATVTON_API_NAME = "/catvton_tryon"
CATVTON_STEPS = 50       # CatVTON demo varsayılanı
CATVTON_GUIDANCE = 2.5   # CatVTON demo varsayılanı (CFG doygunlukla ilişkili)
CATVTON_SEED = 42
_SERVER_KIND_CACHE: Dict[str, bool] = {}


_NET_MARKERS = ("getaddrinfo", "11001", "timed out", "timeout", "connecterror", "connection", "handshake",
                "temporarily", "name resolution", "remoteprotocol", "readerror", "502", "503", "504")


def _is_transient_net_error(e: BaseException) -> bool:
    import socket

    if isinstance(e, (socket.gaierror, TimeoutError, ConnectionError)):
        return True
    text = f"{type(e).__name__} {e}".lower()
    return any(m in text for m in _NET_MARKERS)


def with_net_retry(fn, what: str = "sunucu", tries: int = 7, base_wait_s: float = 3.0, max_wait_s: float = 60.0):
    """Geçici ağ hatalarında (bu bilgisayarda DNS ara ara çözemiyor, ev interneti anlık kopuyor) fn'i katlanarak artan
    beklemeyle yeniden dener (3, 6, 12, 24, 48, 60 sn ≈ 2,5 dk): kısa kopmada HD görünüm yerel motora düşmesin.
    Ağ dışı hatalar hemen yükseltilir."""
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:
            if attempt == tries - 1 or not _is_transient_net_error(e):
                raise
            wait = min(base_wait_s * (2 ** attempt), max_wait_s)
            print(f"[Ağ] {what}: geçici bağlantı hatası ({e}); {wait:.0f} sn sonra yeniden ({attempt + 2}/{tries})")
            time.sleep(wait)


def is_catvton_server(url: str) -> bool:
    """URL'deki Gradio sunucusu CatVTON uç noktasını (`/catvton_tryon`) sunuyor mu? (önbellekli; bağlanılamazsa
    sonuç önbelleğe yazılmaz)"""
    url = (url or "").strip()
    if not url:
        return False
    if url not in _SERVER_KIND_CACHE:
        try:
            from gradio_client import Client

            api = with_net_retry(lambda: Client(url, verbose=False).view_api(print_info=False, return_format="dict"),
                                 what="sunucu türü")
            _SERVER_KIND_CACHE[url] = CATVTON_API_NAME in (api or {}).get("named_endpoints", {})
        except Exception as e:  # bağlanamayan sunucu IDM yoluna bırakılır (orada da hata yönetimi var)
            print(f"[CatVTON] Sunucu türü belirlenemedi ({e})")
            return False
    return _SERVER_KIND_CACHE[url]


SHIRT_EDGE_FRAC = 0.04     # gömlek parçası kıyafetin üst kenarından bu kadar (boy oranı) içeride başlamalı
SHIRT_CUT_ROW = 0.25       # satırın bu oranından fazlası gömlekse satır kesilir (doldurulmaz)
SHIRT_CUT_MAX = 0.08       # kesim en çok kıyafet boyunun bu oranı kadar
LEG_GAP_MIN_Y = 0.30       # kıyafet boyuna oran: bunun altındaki büyük kapalı boşluk bacak arasıdır
LEG_GAP_MIN_AREA = 0.004   # kumaş alanına oran


def fill_garment_holes(garment_img_path: str) -> str:
    """Alt giyim kesimindeki boşlukları (kemer, kemer köprüsü, etiket, el) çevredeki kumaşla doldurur.

    SegFormer kemeri kıyafetten ayırınca bel bandında şeffaf boşluk kalır; beyaz zemine konan görselde bu
    boşluk beyaz bir kemer gibi görünür ve difüzyon modeli onu sadakatle çizer. Doldurulan boşluklar:
    (1) kumaşın tamamen çevrelediği delikler, (2) üst bantta aynı satırda iki yanında kumaş olan ve bel
    çizgisinin altında kalan boşluklar. Yalnız alt giyimde çağrılır (tişört yakası gerçek bir boşluktur).
    Dönüş: doldurulmuş RGBA PNG yolu (boşluk yoksa giriş yolu)."""
    from .mask_generator import AnatomicalMaskGenerator as AMG

    img = cv2.imread(garment_img_path, cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        return garment_img_path
    h, w = img.shape[:2]
    fabric = img[:, :, 3] > 127
    if not np.any(fabric):
        return garment_img_path
    # bel üstünde kumaştan çok parlak parça (koyu kotun üstünde açık renk gömlek eteği): kıyafet değil; saydam
    # bırakılırsa beyaz zeminde soluk bel bandı çiziliyordu → delik sayılıp kot dokusuyla doldurulur
    shirt = np.zeros_like(fabric)
    shirt_cut = False
    lum0 = img[:, :, :3].astype(np.float32).mean(axis=2)
    fab_lum0 = float(np.median(lum0[fabric]))
    if fab_lum0 < 150.0:
        top = np.zeros_like(fabric)
        top[: int(h * 0.18)] = True
        shirt = fabric & top & (lum0 > fab_lum0 + 80.0)
        if shirt.any():
            shirt = cv2.dilate(shirt.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & top & fabric
            # yalnız üst kenara bağlı parlak parça gömlektir (yıkamalı kotun açık bölgeleri üst kenara değmez)
            f_rows = np.flatnonzero(fabric.any(axis=1))
            edge_y = int(f_rows[0] + SHIRT_EDGE_FRAC * (f_rows[-1] - f_rows[0] + 1))
            n_s, cc_s, _, _ = cv2.connectedComponentsWithStats(shirt.astype(np.uint8), connectivity=8)
            touching = np.unique(cc_s[:edge_y][shirt[:edge_y]])
            shirt = np.isin(cc_s, touching[touching > 0])
            # gömlek bel bandının büyük kısmını kapatıyorsa dolgu bulanık gri/koyu kemer bırakıyordu: o satırlar
            # kesilir (silüeti maske belirler, model kemeri temiz kottan tamamlar)
            row_w = np.maximum(fabric.sum(axis=1), 1)
            wide = np.flatnonzero(shirt.sum(axis=1) > SHIRT_CUT_ROW * row_w)
            if wide.size:
                # en çok kıyafet boyunun %8'i (gömlek eteği); cepteki eller/yıkama açıklığı yoke'u kestirmesin
                cut = int(min(wide.max() + 3, f_rows[0] + SHIRT_CUT_MAX * (f_rows[-1] - f_rows[0] + 1)))
                img = img.copy()
                img[:cut, :, 3] = 0
                fabric = img[:, :, 3] > 127
                shirt[:cut] = False
                shirt_cut = True
                print(f"[Kıyafet] Bel bandını kapatan açık renkli parça kesildi (üst {cut} satır).")
    # (1) kapalı delikler: dışarıdan erişilemeyen boş pikseller
    inv = (~fabric).astype(np.uint8)
    ff = np.pad(inv, 1, constant_values=1)
    cv2.floodFill(ff, None, (0, 0), 2)
    holes = (ff[1:-1, 1:-1] == 1)
    # iki bacak dizde birbirine değince bacak arası dışarıdan kapalı kalıyor: kemer deliği değil gerçek boşluk.
    # Üst %30'un altındaki büyük kapalı boşluklar doldurulmaz (model bacakları birleşik çiziyordu).
    n_cc, cc, st, cen = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    for i in range(1, n_cc):
        if cen[i][1] > LEG_GAP_MIN_Y * h and st[i, cv2.CC_STAT_AREA] > LEG_GAP_MIN_AREA * fabric.sum():
            holes[cc == i] = False
    holes |= shirt
    # (2) üst bant: bel çizgisinin altında, satırda iki yanı kumaş olan boşluk
    band = int(h * 0.18)
    cols_ok = fabric.sum(axis=0) > 10
    if np.count_nonzero(cols_ok) > 10:
        top_line = AMG._robust_waist_line(np.argmax(fabric, axis=0).astype(np.float32), cols_ok)
        rows = np.arange(h, dtype=np.float32)[:, None]
        below_line = (rows >= top_line[None, :]) & (rows < band)
        # kemer kenarındaki yarı saydam / beyaz zemin bulaşmış pikseller de boşluk sayılır (koyu kumaşta)
        lum = img[:, :, :3].astype(np.float32).mean(axis=2)
        fab_lum = float(np.median(lum[fabric]))
        bright = (lum > fab_lum + 80.0) if fab_lum < 150.0 else np.zeros_like(fabric)
        partial = (img[:, :, 3] > 0) & (img[:, :, 3] < 250)
        solid = fabric.copy()
        for _ in range(3):  # her turda doldurulan alan kumaş sayılır: iç içe boşluklar da kapanır
            kum_l = np.maximum.accumulate(solid, axis=1)
            kum_r = np.maximum.accumulate(solid[:, ::-1], axis=1)[:, ::-1]
            kum_u = np.maximum.accumulate(solid, axis=0)
            kum_d = np.maximum.accumulate(solid[::-1], axis=0)[::-1]
            in_band = ((kum_l & kum_r) | (kum_u & kum_d)) & below_line
            top_holes = in_band & (~fabric | bright | partial)
            top_holes = cv2.dilate(top_holes.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & in_band
            if not np.any(top_holes & ~holes):
                break
            holes |= top_holes
            solid = fabric | holes
    if not np.any(holes) and not shirt_cut:
        return garment_img_path
    from .nodes.segmentation import fill_from_source

    # kumaş dokusuyla doldurma (TELEA bel bandında bulanık gri leke bırakıyordu → sonuçta soluk kemer)
    keep = fabric & ~holes
    filled = fill_from_source(img[:, :, :3], holes, keep)
    out = np.dstack([np.where(keep[..., None], img[:, :, :3], filled), np.where(fabric | holes, 255, 0).astype(np.uint8)])
    path = os.path.splitext(garment_img_path)[0] + "_filled.png"
    cv2.imwrite(path, out)
    return path


CROP_MARGIN = 0.18      # maske kutusuna her yönden eklenen pay (kutu boyuna oran)
CROP_HEAD = 0.45        # üstte baş/omuz bağlamı (CatVTON'un eğitim karelerine benzesin)


def catvton_crop_box(mask: np.ndarray):
    """Maskenin çevresinden 3:4 kırpma kutusu (x0, y0, x1, y1). Kıyafet 768×1024 karede büyük yer kaplar →
    baskı/doku daha net. Görüntü sınırını aşarsa kutu kaydırılır; sığmazsa tüm görüntü."""
    h, w = mask.shape[:2]
    ys, xs = np.nonzero(mask > 127)
    if ys.size == 0:
        return 0, 0, w, h
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bh = by1 - by0
    y0 = by0 - CROP_HEAD * bh
    y1 = by1 + CROP_MARGIN * bh
    cx = 0.5 * (bx0 + bx1)
    ch = y1 - y0
    cw = max(ch * 0.75, (bx1 - bx0) * (1 + 2 * CROP_MARGIN))
    ch = cw / 0.75
    if cw >= w or ch >= h:
        return 0, 0, w, h
    x0 = int(round(np.clip(cx - cw / 2, 0, w - cw)))
    y0 = int(round(np.clip(y0, 0, h - ch)))
    return x0, y0, x0 + int(round(cw)), y0 + int(round(ch))


def render_with_catvton(
    person_img_path: str,
    garment_img_path: str,
    mask_img_path: str,
    output_path: str,
    server_url: str,
    fill_holes: bool = False,
    crop: bool = False,
    seed: int = None,
) -> bool:
    """CatVTON ile maske içini yeniden çizer; çıktı kişi fotoğrafının boyutunda `output_path`'e yazılır.

    Maske bizim beden/kalıp duyarlı silüetimizdir (beyaz = yeniden çizilecek alan): CatVTON kıyafeti bu
    sınırın içine giydirir, böylece beden farkı korunur. Kişi görseli olarak eski kıyafeti silinmiş başlangıç
    görüntüsü (`_dinit`) verilir. En-boy oranı korunarak 768×1024'e sığdırılır, dönüşte kırpılır."""
    try:
        from gradio_client import Client, handle_file
    except ImportError:
        print("[ERROR] gradio_client kütüphanesi bulunamadı.")
        return False
    person = cv2.imread(person_img_path)
    mask = cv2.imread(mask_img_path, cv2.IMREAD_GRAYSCALE)
    if person is None or mask is None:
        print("[CatVTON] Kişi ya da maske görseli okunamadı.")
        return False
    full_person = person
    if mask.shape[:2] != person.shape[:2]:
        mask = cv2.resize(mask, (person.shape[1], person.shape[0]), interpolation=cv2.INTER_NEAREST)
    # maskenin çevresi kırpılır: kıyafet 768×1024 karede büyük yer kaplar (baskı/doku netleşir)
    # (yalnız üst giyimde: alt giyimde kırpma bel bandını/cepleri bozdu)
    cx0, cy0, cx1, cy1 = catvton_crop_box(mask) if crop else (0, 0, person.shape[1], person.shape[0])
    person, mask = person[cy0:cy1, cx0:cx1], mask[cy0:cy1, cx0:cx1]
    h, w = person.shape[:2]
    p_768, box = letterbox_to_idm(person)
    m_768, _ = letterbox_to_idm(np.where(mask > 127, 255, 0).astype(np.uint8), is_mask=True)
    base = os.path.splitext(output_path)[0]
    p_path, m_path = base + "_cat_person.jpg", base + "_cat_mask.png"
    cv2.imwrite(p_path, p_768, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    cv2.imwrite(m_path, m_768)
    cloth_src = fill_garment_holes(garment_img_path) if fill_holes else garment_img_path
    cloth_path = prepare_studio_garment_image(cloth_src)

    try:
        print(f"[CatVTON] Render servisine bağlanılıyor: {server_url}")
        result = with_net_retry(lambda: Client(server_url.strip(), verbose=False).predict(
            handle_file(p_path), handle_file(cloth_path), handle_file(m_path),
            CATVTON_STEPS, CATVTON_GUIDANCE, CATVTON_SEED if seed is None else int(seed),
            api_name=CATVTON_API_NAME,
        ), what="CatVTON render")
        res_path = result[0] if isinstance(result, (list, tuple)) else result
        res = cv2.imread(res_path)
        if res is None:
            print("[CatVTON] Sunucu çıktısı okunamadı.")
            return False
        res = cv2.resize(unletterbox_from_idm(res, box), (w, h), interpolation=cv2.INTER_LANCZOS4)
        full = full_person.copy()
        full[cy0:cy1, cx0:cx1] = res
        cv2.imwrite(output_path, full, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
        print(f"[SUCCESS] CatVTON render tamamlandı -> {output_path}")
        return True
    except Exception as e:
        print(f"[ERROR] CatVTON API hatası: {e}")
        return False
