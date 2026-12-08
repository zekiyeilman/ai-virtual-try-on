"""
Node-01: Semantic Garment & Flat-Lay Segmentation (Global Singleton & Category-Routed).

Resolves:
- Directive 1 (Latency Optimization): Uses globally initialized SegFormer, U2Net (rembg),
  and MediaPipe Pose from `GlobalModelRegistry` mapped to CUDA, with 100% vectorized
  NumPy masking (`np.isin`, `np.where`) and zero Python pixel loops.
- Directive 2 (Dynamic Category Routing): Routes 'upper_body', 'lower_body' (pants/skirt),
  and 'full_body' (dress) directly via `CategoryRouter`.
"""

import os
import cv2
import numpy as np
import rembg
from PIL import Image

from ..category_router import CategoryRouter, get_global_models

# SegFormer (mattmdjaga/segformer_b2_clothes) — kıyafetin ÖNÜNDE kalabilen vücut parçaları
OCCLUDER_LABELS = (14, 15)          # sol / sağ kol (el dahil)
HAIR_LABEL = 2
# Kıyafet AYIKLARKEN omza / göğse düşen saç da kapatıcıdır (yoksa kıyafet tek omuzlu ayıklanır)
GARMENT_OCCLUDER_LABELS = OCCLUDER_LABELS + (HAIR_LABEL,)
OCCLUSION_BANDS = 14                # dışbükey zarfın hesaplandığı yatay şerit sayısı


def occlusion_fill_region(pred_seg: np.ndarray, garment_mask: np.ndarray, n_bands: int = OCCLUSION_BANDS,
                          labels=OCCLUDER_LABELS) -> np.ndarray:
    """Kıyafetin önündeki el/kol piksellerinden kıyafete ait olması gerekenler (bool maske).

    Kıyafet satırları `n_bands` yatay şeride bölünür; her şeritte kıyafetin dışbükey zarfı içinde kalan kol/el
    pikselleri kapanmış kıyafettir (ör. cebe sokulmuş el kemerde çentik açar). Şerit bazlı zarf, iki bacak
    arasını veya gövde yanında sarkan kolları doldurmaz: o bölgeler ya arka plan/bacaktır ya da zarfın dışında
    kalır. Parmak kenarlarındaki ince boşluklar için kol maskesi hafifçe genişletilir."""
    g = garment_mask > 0
    rows = np.flatnonzero(g.any(axis=1))
    if rows.size < 8:
        return np.zeros_like(g)
    occ = np.isin(pred_seg, labels)
    if not occ.any():
        return np.zeros_like(g)
    occ = cv2.dilate(occ.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    hull = np.zeros(g.shape, np.uint8)
    edges = np.linspace(rows[0], rows[-1] + 1, n_bands + 1).astype(int)
    for y0, y1 in zip(edges[:-1], edges[1:]):  # şerit döngüsü (≤14), piksel döngüsü değil
        ys, xs = np.nonzero(g[y0:y1])
        if xs.size < 3:
            continue
        pts = np.stack([xs, ys + y0], axis=1).astype(np.int32)
        band = np.zeros_like(hull)
        cv2.fillConvexPoly(band, cv2.convexHull(pts), 1)
        band[:y0], band[y1:] = 0, 0
        hull |= band
    return (hull > 0) & occ & ~g


def fill_from_source(image_bgr: np.ndarray, hole: np.ndarray, source: np.ndarray) -> np.ndarray:
    """`hole` piksellerini YALNIZ `source` piksellerinden (kumaş) doldurur.

    1) Çok ölçekli normalize konvolüsyon: kaynak dışındaki her piksele kumaşın yerel rengi (taban). `cv2.inpaint`
       deliğin sınırındaki ten/arka plan rengini de çektiği için kullanılmaz.
    2) Doku: deliğin hemen altındaki gerçek kumaş (aynı doku yönü) Poisson karışımıyla (`seamlessClone`)
       tabana yerleştirilir; sınırdaki renk/ışık farkı erir, kot damarı gibi doku korunur."""
    base = image_bgr.astype(np.float32)
    src = source.astype(np.float32)
    weighted = base * src[..., None]
    todo = ~source
    for sigma in (3, 7, 15, 31, 63, 127):
        if not todo.any():
            break
        den = cv2.GaussianBlur(src, (0, 0), sigma)
        num = cv2.GaussianBlur(weighted, (0, 0), sigma)
        ok = todo & (den > 0.05)
        base[ok] = num[ok] / den[ok, None]
        todo &= ~ok
    base = np.clip(base, 0, 255).astype(np.uint8)
    out = image_bgr.copy()
    out[hole] = base[hole]

    # Doku her ayrı delik için KENDİ yakınından (hemen altı, yoksa üstü) alınır; birden çok delik birlikte işlenince
    # kaydırma tüm deliklerin toplam yüksekliği kadar oluyor, doku çok uzaktan (etek kenarı, baskı) gelip leke
    # bırakıyordu. Kaydırılan pencere büyük ölçüde kumaş değilse doku kopyalanmaz (düz taban kalır).
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
    H, W = image_bgr.shape[:2]
    pad = 2
    dst = cv2.copyMakeBorder(base, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    for i in range(1, n_lab):  # delik (bileşen) döngüsü, piksel döngüsü değil
        x, y, w, h = stats[i, :4]
        comp = lab == i
        # deliğin çevresindeki gerçek kumaş: doku penceresi buna benzemeli (baskı/kenar/gölge çizgisi kopyalanmasın)
        ring = (cv2.dilate(comp.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0) & ~comp & source  # gölge payının dışı
        ring_med = np.median(image_bgr[ring].astype(np.float32), axis=0) if ring.sum() > 20 else None
        cm = comp[y:y + h, x:x + w]
        patch = None
        for dy, dx in ((h + 24, 0), (-(h + 24), 0), (0, w + 24), (0, -(w + 24))):
            y0, x0 = y + dy, x + dx
            if y0 < 0 or x0 < 0 or y0 + h > H or x0 + w > W:
                continue
            if source[y0:y0 + h, x0:x0 + w][cm].mean() < 0.9:
                continue
            win = image_bgr[y0:y0 + h, x0:x0 + w][cm].astype(np.float32)
            if ring_med is not None and np.mean(np.linalg.norm(win - ring_med, axis=1) > 30) > 0.03:
                continue  # pencerede baskı / farklı ton var
            patch = np.roll(np.where(source[..., None], image_bgr, base), (-dy, -dx), axis=(0, 1))
            break
        if patch is None:
            patch = base   # dokusuz: Poisson, düz tabanı deliğin kenarındaki gerçek kumaş tonuna oturtur
        pat = cv2.copyMakeBorder(patch, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        m = cv2.copyMakeBorder(comp.astype(np.uint8) * 255, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        try:
            blended = cv2.seamlessClone(pat, dst, m, (x + pad + w // 2, y + pad + h // 2), cv2.NORMAL_CLONE)
            out[comp] = blended[pad:-pad, pad:-pad][comp]
        except cv2.error:
            pass  # dokusuz taban dolgu yeterli
    return out


FOREIGN_PALETTE_K = 6        # kıyafetin göğüs–bel bandından çıkarılan renk paleti
FOREIGN_LAB_DIST = 22.0      # bu Lab uzaklığından uzak piksel paletten değil
FOREIGN_ROW_FRAC = 0.3       # pencerenin bu oranı paletten değilse 'yabancı' bant (düz tişört ~0,03)
FOREIGN_EDGE_FRAC = 0.3      # yabancı bant silüetin kenarlarına da uzanmalı (karın baskısı kenara değmez)
FOREIGN_CUT_MARGIN = 0.008  # kesim, bulunan satırın bu kadar (görüntü boyuna oran) üstünden
FOREIGN_BAND_FRAC = 0.03     # pencere yüksekliği (görüntü boyuna oran)


def foreign_band_rows(image_bgr: np.ndarray, mask: np.ndarray, pose_landmarks, img_w: int, img_h: int):
    """Mankenli fotoğrafta üst giyimin bel altında BAŞKA bir giysi (bele bağlı kazak/gömlek) başladığı satır.
    SegFormer bele bağlı kazağı da üst giyim (4) etiketliyor; ayıklanan tişörte yapışıp sonuca kopyalanıyordu.
    Göğüs–bel bandının renk paletine uymayan, silüetin iki kenarına da uzanan ardışık bant aranır. Yoksa None."""
    if pose_landmarks is None or not np.any(mask):
        return None
    lm = pose_landmarks.landmark
    sh_y = min(lm[11].y, lm[12].y) * img_h
    hip_y = 0.5 * (lm[23].y + lm[24].y) * img_h
    torso = hip_y - sh_y
    if torso < 20:
        return None
    m = mask > 0
    ref_rows = np.zeros(img_h, bool)
    ref_rows[int(sh_y + 0.15 * torso):int(sh_y + 0.6 * torso)] = True
    ref = m & ref_rows[:, None]
    if ref.sum() < 200:
        return None
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    samples = lab[ref]
    if len(samples) > 20000:
        samples = samples[np.random.default_rng(0).choice(len(samples), 20000, replace=False)]
    k = min(FOREIGN_PALETTE_K, len(samples))
    cv2.setRNGSeed(0)   # belirlenimci palet (aynı fotoğraf hep aynı sonucu versin)
    _, _, centers = cv2.kmeans(samples, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                               2, cv2.KMEANS_PP_CENTERS)
    y0 = int(sh_y + 0.6 * torso)
    below = m.copy()
    below[:y0] = False
    ys, xs = np.nonzero(below)
    if ys.size == 0:
        return None
    d = np.min(np.linalg.norm(lab[ys, xs][:, None, :] - centers[None, :, :], axis=2), axis=1)
    off = np.zeros_like(m)
    off[ys, xs] = d > FOREIGN_LAB_DIST
    # satırlar pencere içinde toplanır: çizgili kazağın beyaz çizgileri tişört paletine uyar, tek satır yetmez
    win = max(3, int(FOREIGN_BAND_FRAC * img_h))
    box = np.ones(win, np.float32)
    n = np.convolve(below.sum(axis=1).astype(np.float32), box, mode="valid")
    frac = np.convolve(off.sum(axis=1).astype(np.float32), box, mode="valid") / np.maximum(n, 1)
    # kenar: her satırda silüetin sol/sağ uçlarından içeri %10 genişlik (karın baskısı kenara değmez)
    left = np.argmax(below, axis=1)
    right = img_w - 1 - np.argmax(below[:, ::-1], axis=1)
    width = np.maximum(right - left, 1)
    xs_all = np.arange(img_w)[None, :]
    edge = below & ((xs_all <= (left + 0.1 * width)[:, None]) | (xs_all >= (right - 0.1 * width)[:, None]))
    ne = np.convolve(edge.sum(axis=1).astype(np.float32), box, mode="valid")
    efrac = np.convolve((edge & off).sum(axis=1).astype(np.float32), box, mode="valid") / np.maximum(ne, 1)
    hits = np.flatnonzero((n >= 0.5 * win) & (frac > FOREIGN_ROW_FRAC) & (efrac > FOREIGN_EDGE_FRAC))
    if not hits.size:
        return None
    # pencere içinde yabancı oranın eşiği aştığı ilk satır (pencere ortası kazağın düğümünü tişörtte bırakıyordu)
    rows_n = below.sum(axis=1).astype(np.float32)
    row_frac = np.where(rows_n > 0, off.sum(axis=1) / np.maximum(rows_n, 1), 0.0)
    seg_rows = row_frac[hits[0]:hits[0] + win]
    first = np.flatnonzero(seg_rows > FOREIGN_ROW_FRAC)
    # beyaz çizgiler oranı düşürdüğü için düğüm birkaç satır önce başlar: küçük pay yukarı
    return int(max(0, hits[0] + (first[0] if first.size else win // 2) - FOREIGN_CUT_MARGIN * img_h))


def skin_like(image_bgr: np.ndarray) -> np.ndarray:
    """YCrCb ten aralığı (Chai & Ngan). Yalnız kol/el yakınında kullanılır; bej kumaşı yanlış silmesin."""
    ycc = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycc[..., 1], ycc[..., 2]
    return (cr >= 135) & (cr <= 180) & (cb >= 85) & (cb <= 135)


ANCHOR_VIS_MIN = 0.5
ANCHOR_MIN_SPAN = 0.15      # omuzlar kırpma genişliğinin %15'inden yakınsa yan profil: tutma noktası verilmez


def garment_pose_anchors(pose_landmarks, img_w: int, img_h: int, bbox) -> "dict | None":
    """Mankenin omuz noktaları (görüntüde soldan sağa) ve kalça/diz yüksekliği, kırpılmış kıyafete göre normalize.

    `bbox` = (x0, y0, x1, y1) kırpma (x1/y1 dahil). Normalize olduğu için motorun yeniden boyutlandırma / alfa
    kırpmasından etkilenmez. Omuz görünmüyorsa ya da yan profilse None (TPS silüet tahmine döner)."""
    if pose_landmarks is None:
        return None
    lm = pose_landmarks.landmark
    x0, y0, x1, y1 = bbox
    cw, ch = float(max(1, x1 - x0 + 1)), float(max(1, y1 - y0 + 1))
    out = {}
    if min(lm[11].visibility, lm[12].visibility) >= ANCHOR_VIS_MIN:
        pts = sorted([[(lm[i].x * img_w - x0) / cw, (lm[i].y * img_h - y0) / ch] for i in (11, 12)])
        if pts[1][0] - pts[0][0] >= ANCHOR_MIN_SPAN:
            out["shoulders"] = [[round(float(v), 4) for v in q] for q in pts]
    # kalça / diz yüksekliği (kırpmaya göre): kıyafetin boyu mankenin bacağına oranlanıp kullanıcıya taşınır
    # kıyafet kadrajın altına değiyorsa gerçek boyu bilinmez (paça/etek kadrajdan taşmış)
    if y1 < img_h - 3 and min(lm[i].visibility for i in (23, 24, 25, 26)) >= ANCHOR_VIS_MIN:
        hip = (0.5 * (lm[23].y + lm[24].y) * img_h - y0) / ch
        knee = (0.5 * (lm[25].y + lm[26].y) * img_h - y0) / ch
        if knee - hip > 0.05:
            out["hip_y"], out["knee_y"] = round(float(hip), 4), round(float(knee), 4)
    return out or None


SLEEVE_NONE_MAX = 0.3      # üst kolun kumaşla kaplı oranı bundan azsa kolsuz
SLEEVE_LONG_MIN = 0.6      # ön kolun kumaşla kaplı oranı bundan çoksa uzun kol


def sleeve_class(seg: np.ndarray, pose_landmarks, img_w: int, img_h: int, garment_labels=(4, 7)):
    """Mankenli ürün fotoğrafından kol türü: 'none' (kolsuz) | 'short' | 'long' | None (kollar görünmüyor).
    Üst kolun (omuz→dirsek %45) ve ön kolun (dirsek→bilek %50) çevresindeki kumaş / (kumaş + ten) oranından."""
    if pose_landmarks is None:
        return None
    lm = pose_landmarks.landmark
    g = np.isin(seg, garment_labels)
    a = np.isin(seg, OCCLUDER_LABELS)
    up, fore = [], []
    for sh, el, wr in ((11, 13, 15), (12, 14, 16)):
        if min(lm[i].visibility for i in (sh, el, wr)) < ANCHOR_VIS_MIN:
            continue
        P = [np.array((lm[i].x * img_w, lm[i].y * img_h)) for i in (sh, el, wr)]
        r = max(4, int(0.25 * np.linalg.norm(P[1] - P[0])))
        for (p0, p1, t), acc in (((P[0], P[1], 0.45), up), ((P[1], P[2], 0.5), fore)):
            c = p0 + t * (p1 - p0)
            disk = np.zeros(seg.shape, np.uint8)
            cv2.circle(disk, (int(c[0]), int(c[1])), r, 1, -1)
            d = disk > 0
            ng, na = int((g & d).sum()), int((a & d).sum())
            if ng + na > 20:
                acc.append(ng / (ng + na))
    if not up:
        return None
    if np.mean(up) < SLEEVE_NONE_MAX:
        return "none"
    if fore and np.mean(fore) > SLEEVE_LONG_MIN:
        return "long"
    return "short"


BACK_FILL_MAX = 0.08       # arka kıyafetin bu orandan fazlası saç/kolla kapalıysa (dolgu) ön kıyafet yedeği düşünülür
FRONT_MIN_AREA = 0.6       # ...ama ön kıyafet arka kıyafetin bu alan oranından küçükse (tam boy çekim) yedek kullanılmaz


def prefer_front_for_back(fill_frac: float, back_px: int, front_px: int) -> bool:
    """Arka ürün fotoğrafı yerine (baskısı silinmiş) ön kıyafet kullanılsın mı."""
    return fill_frac > BACK_FILL_MAX and front_px >= FRONT_MIN_AREA * max(1, back_px)


def anchors_path(garment_png: str) -> str:
    return os.path.splitext(garment_png)[0] + "_anchors.json"


def save_anchors(garment_png: str, anchors) -> None:
    """Kıyafet PNG'sinin yanına tutma noktaları; None ise eski dosya silinir (önceki ürüne ait kalmasın)."""
    import json

    p = anchors_path(garment_png)
    if anchors:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(anchors, f)
    elif os.path.exists(p):
        os.remove(p)


def load_anchors(garment_png: str):
    import json

    try:
        with open(anchors_path(garment_png), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


HANGER_MIN_FRAC = 0.01     # askı, üst %25'teki kıyafet alanının en az %1'i kadar ahşap piksel olmalı
WOOD_GARMENT_FRAC = 0.25   # kıyafet gövdesinin bu kadarı 'ahşap' tonundaysa (bordo/kahve/hardal) askı renkle aranmaz


def _wood_like(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2HSV)
    # ahşap orta-açık tonludur; çok koyu piksellerin tonu gürültüdür (koyu kumaşta 'kahve' sanılıyordu)
    return (hsv[..., 0] >= 5) & (hsv[..., 0] <= 35) & (hsv[..., 1] >= 30) & (hsv[..., 2] >= 60)


def hanger_alpha_cut(rgba: np.ndarray) -> np.ndarray:
    """Düz zemin (rembg) görselinde silinecek ahşap askı pikselleri (bool, görüntü boyutunda).

    Askı üst %25'te ahşap tonlu piksellerdir; askı kancası için orta şerit de silinir. Kıyafet gövdesinin kendisi
    ahşap tonundaysa (bordo, kiremit, kahve, hardal) renk ayırt edici değildir: hiçbir şey silinmez (yoksa yaka
    ortası silinip kıyafet levha gibi çıkıyordu)."""
    h, w = rgba.shape[:2]
    cut = np.zeros((h, w), bool)
    top_h = int(h * 0.25)
    alpha = rgba[:, :, 3] > 20
    body = alpha[int(h * 0.40):int(h * 0.80)]
    if body.sum() > 50:
        body_bgr = rgba[int(h * 0.40):int(h * 0.80), :, :3]
        wood_body = _wood_like(body_bgr)
        frac = float(wood_body[body].mean())
        # koyu kumaşta (kahve dantel) piksellerin çoğu V<60: oran yalnız koyu OLMAYAN gövde piksellerinde ölçülür
        lit = body & (cv2.cvtColor(np.ascontiguousarray(body_bgr), cv2.COLOR_BGR2HSV)[..., 2] >= 60)
        lit_frac = float(wood_body[lit].mean()) if lit.sum() > 50 else 0.0
        if frac > WOOD_GARMENT_FRAC or lit_frac > WOOD_GARMENT_FRAC:
            return cut
    is_wood = _wood_like(rgba[:top_h, :, :3]) & alpha[:top_h]
    if is_wood.sum() <= max(25, HANGER_MIN_FRAC * alpha[:top_h].sum()):
        return cut
    ys = np.nonzero(is_wood)[0]
    max_y = min(top_h, int(np.percentile(ys, 95)) + 8)
    cut[:max_y] = is_wood[:max_y]
    mid_x = w // 2
    cut[:max_y, max(0, mid_x - int(w * 0.08)):mid_x + int(w * 0.08)] = True
    return cut


MIN_TARGET_FRAC = 0.01     # hedef etiket görüntünün %1'inden azsa "bulunamadı" sayılır
DOMINANT_RATIO = 4.0        # yedek etiket hedefin en az bu katıysa kıyafetin asıl bölgesi odur


def choose_person_garment_labels(pred_seg: np.ndarray, target, fallback) -> list:
    """Mankenli fotoğrafta ayıklanacak SegFormer etiketleri.

    Uzun / oversize tişört elbise gibi giyilince SegFormer onu 'elbise' (7) etiketler, 'üst giyim' (4) birkaç
    piksel kalır; yalnız hedef etiket alınırsa kıyafet birkaç piksellik bir leke olarak ayıklanır. Hedef etiket
    küçükse ve yedek etiketlerin ek alanı onu açıkça aşıyorsa yedek etiketler de alınır. Gerçek üst giyimin
    yanındaki küçük yanlış 'elbise' lekeleri alınmaz."""
    target = list(target)
    total = float(pred_seg.size)
    t_px = int(np.isin(pred_seg, target).sum())
    extra = [c for c in fallback if c not in target]
    e_px = int(np.isin(pred_seg, extra).sum()) if extra else 0
    if e_px and (t_px < MIN_TARGET_FRAC * total or e_px > DOMINANT_RATIO * t_px):
        return target + extra
    return target


OCC_HALO_PX = 11   # kol/el çevresinde yeniden boyanan kıyafet halkası (ten hâlesi)


def fill_occluded_garment(image_bgr: np.ndarray, pred_seg: np.ndarray, mask: np.ndarray):
    """Kapanmış kıyafet bölgesini maskeye katar ve altındaki el/kol/saç görüntüsünü çevredeki kumaştan doldurur."""
    ell = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fill = occlusion_fill_region(pred_seg, mask, labels=GARMENT_OCCLUDER_LABELS)
    if not fill.any():
        return image_bgr, mask, 0.0
    g = mask > 0
    # kol/ele/saça bitişik kıyafet pikselleri (parmak kenarı, saç teli, ten hâlesi) yeniden boyanır, maskede kalır
    occ_near = cv2.dilate(np.isin(pred_seg, GARMENT_OCCLUDER_LABELS).astype(np.uint8), ell(OCC_HALO_PX)) > 0
    occ = np.isin(pred_seg, OCCLUDER_LABELS).astype(np.uint8)
    # SegFormer'ın kıyafet sandığı parmak uçları: kola 45 px'ten yakın ten renkli kıyafet pikselleri
    fingers = g & skin_like(image_bgr) & (cv2.dilate(occ, ell(91)) > 0)
    fingers = cv2.dilate(fingers.astype(np.uint8), ell(7)) > 0
    hole = fill | ((occ_near | fingers) & g)
    shadow_ring = cv2.dilate(hole.astype(np.uint8), ell(31)) > 0   # elin kumaşa düşen gölgesi kaynak olmasın
    source = g & ~shadow_ring
    filled = fill_from_source(image_bgr, hole, source if source.sum() > 500 else g & ~hole)
    print(f"[Node-01] Kıyafet önündeki el/kol/saç kapanması dolduruldu ({int(fill.sum())} px).")
    new_mask = np.where(fill, 255, mask).astype(np.uint8)
    # yeniden boyanan oran: büyükse (ör. örgülü saç sırtı kaplıyor) ayıklanan kıyafet güvenilmez
    return filled, new_mask, float(hole.sum()) / float(max(1, int((new_mask > 0).sum())))


TSHIRT_MAX_ASPECT = 1.6   # düz zemin tişört/gömlek boy/en oranı bunun altında (maxi elbise ~1,9)


class SegFormerNode:
    def __init__(self, model_id: str = "mattmdjaga/segformer_b2_clothes"):
        models = get_global_models()
        self.processor = models.segformer_processor
        self.model = models.segformer_model
        self.device = models.device
        self.mp_pose = models.mp_pose
        self.pose = models.pose_detector
        self.rembg_session = models.u2net_session
        self.garment_class_map = {
            "Üst Giyim": [4],
            "Üst Giyim (Tişört / Gömlek / Kazak / Ceket)": [4],
            "Alt Giyim": [5, 6],
            "Alt Giyim - Pantolon": [6, 5],
            "Alt Giyim - Pantolon / Jean / Eşofman": [6, 5],
            "Alt Giyim - Etek": [5, 6],
            "Alt Giyim - Etek / Şort": [5, 6],
            "Elbise": [7, 4, 5],
            "Elbise / Tulum": [7, 4, 5, 6],
            "upper_body": [4],
            "lower_body": [5, 6],
            "full_body": [7],
        }

    def resolve_target_classes(self, garment_type: str):
        if garment_type in self.garment_class_map:
            return self.garment_class_map[garment_type]
        return CategoryRouter.get_segformer_target_labels(garment_type, include_fallback=False)

    @staticmethod
    def is_wrong_category_flatlay(category: str, binary_mask: np.ndarray, has_wood_hanger: bool = False) -> bool:
        """Alt giyim / elbise seçili ama düz zemin görseldeki kıyafet tişört biçiminde mi."""
        return category in ("lower_body", "full_body") and SegFormerNode._is_tshirt_flatlay_mask(
            None, binary_mask, has_wood_hanger)

    def _is_tshirt_flatlay_mask(self, binary_mask: np.ndarray, has_wood_hanger: bool = False) -> bool:
        """Detect whether a flat-lay foreground mask has T-shirt/shirt geometry (wide top sleeves, single bottom hem)."""
        ys, xs = np.where(binary_mask > 127)
        if len(ys) < 100:
            return False
        y0, y1 = int(np.min(ys)), int(np.max(ys))
        x0, x1 = int(np.min(xs)), int(np.max(xs))
        bh = max(1, y1 - y0)
        bw = max(1, x1 - x0)
        crop = binary_mask[y0:y1 + 1, x0:x1 + 1] > 127

        # Measure width in upper sleeve zone (20%-45%) vs lower torso zone (65%-90%)
        u_slice = crop[int(bh * 0.20):max(int(bh * 0.20) + 1, int(bh * 0.45)), :]
        l_slice = crop[int(bh * 0.65):max(int(bh * 0.65) + 1, int(bh * 0.90)), :]
        u_widths = np.sum(u_slice, axis=1)
        l_widths = np.sum(l_slice, axis=1)
        u_w = float(np.percentile(u_widths, 90)) if len(u_widths) > 0 else float(bw)
        l_w = float(np.percentile(l_widths, 75)) if len(l_widths) > 0 else float(bw)

        # Check if lower region has a central split between two pant legs
        mid_x = bw // 2
        band_w = max(2, int(bw * 0.08))
        lower_center = crop[int(bh * 0.60):int(bh * 0.92), max(0, mid_x - band_w):min(bw, mid_x + band_w)]
        has_crotch_split = float(np.mean(lower_center)) < 0.35 if lower_center.size > 0 else False

        if has_crotch_split:
            return False
        # askılı tişört: üst biraz geniş yeter; ama uzun kıyafet (maxi elbise, boy/en ≥ 1,6) tişört değildir —
        # haki/zeytin kumaş üst %25'te 'ahşap' tonu sayılıyor, açık uzun kollar da üstü genişletiyordu
        if has_wood_hanger and (u_w >= l_w * 1.05) and (bh / float(bw) < TSHIRT_MAX_ASPECT):
            return True
        if (u_w >= l_w * 1.18) and (bh / float(bw) < 1.35):
            return True
        return False

    def _synthesize_template_from_fabric(self, rgba_crop: np.ndarray, route_key: str) -> tuple[np.ndarray, np.ndarray]:
        """
        When an upper-body flat-lay (e.g. T-shirt) is inadvertently passed for a skirt/pants/dress target,
        extract its clean central torso fabric (stripping out sleeves) and shape it into an anatomical
        category template so sleeves are never warped onto legs.
        """
        h, w = rgba_crop.shape[:2]
        # Take clean central fabric swatch (30%..85% height, 28%..72% width)
        y0, y1 = int(h * 0.28), int(h * 0.88)
        x0, x1 = int(w * 0.28), int(w * 0.72)
        swatch = rgba_crop[y0:y1, x0:x1].copy()
        if swatch.size == 0 or np.sum(swatch[:, :, 3] > 30) < 100:
            swatch = rgba_crop.copy()

        out_h, out_w = 700, 460
        tex_bgr = cv2.resize(swatch[:, :, :3], (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        mask = np.zeros((out_h, out_w), dtype=np.uint8)

        yy = np.arange(out_h, dtype=np.float32)
        t = yy / float(max(1, out_h - 1))
        xx = np.arange(out_w, dtype=np.float32)[None, :]

        if route_key == "lower_body_pants":
            # Waistband -> Hips -> Crotch split (t=0.28) -> Left & Right pant legs
            half_w = np.interp(t, [0.0, 0.22, 0.28, 1.0], [out_w * 0.34, out_w * 0.42, out_w * 0.43, out_w * 0.44])
            mid = out_w * 0.5
            in_outer = (xx >= (mid - half_w)[:, None]) & (xx <= (mid + half_w)[:, None])
            # Crotch gap below t = 0.28
            gap_half = np.where(t < 0.28, 0.0, np.interp(t, [0.28, 0.45, 1.0], [2.0, out_w * 0.06, out_w * 0.09]))
            in_gap = (t[:, None] >= 0.28) & (xx > (mid - gap_half)[:, None]) & (xx < (mid + gap_half)[:, None])
            valid = in_outer & (~in_gap)
            mask = np.where(valid, 255, 0).astype(np.uint8)
        elif route_key == "lower_body_skirt":
            # A-line skirt silhouette
            half_w = np.interp(t, [0.0, 0.25, 1.0], [out_w * 0.30, out_w * 0.38, out_w * 0.46])
            mid = out_w * 0.5
            valid = (xx >= (mid - half_w)[:, None]) & (xx <= (mid + half_w)[:, None])
            mask = np.where(valid, 255, 0).astype(np.uint8)
        else:
            # Full-body dress silhouette
            half_w = np.interp(t, [0.0, 0.18, 0.38, 0.65, 1.0], [out_w * 0.36, out_w * 0.34, out_w * 0.29, out_w * 0.40, out_w * 0.46])
            mid = out_w * 0.5
            valid = (xx >= (mid - half_w)[:, None]) & (xx <= (mid + half_w)[:, None])
            mask = np.where(valid, 255, 0).astype(np.uint8)

        mask = cv2.GaussianBlur(mask, (5, 5), 1.2)
        out_rgba = cv2.cvtColor(tex_bgr, cv2.COLOR_BGR2BGRA)
        out_rgba[:, :, 3] = mask
        return out_rgba, mask

    def process_image(self, image_path: str, garment_type: str = "Üst Giyim"):
        """
        Segment only the target garment category from `image_path` using globally loaded
        MediaPipe + SegFormer + U2Net, with automatic category verification and
        stripped anatomy (never including shoes, bare legs, bare arms, or T-shirt sleeves on pants).
        """
        print(f"[Node-01] SegFormer Görüntü Analizi Başladı: {image_path} (Hedef: {garment_type})")
        self.last_anchors = None   # mankenli fotoğrafta omuz tutma noktaları (garment_pose_anchors)
        self.last_fill_frac = 0.0  # kıyafetin el/kol/saç dolgusuyla yeniden boyanan oranı

        image = Image.open(image_path).convert("RGB")
        image_rgb = np.array(image)
        image_cv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        h_img, w_img = image_cv.shape[:2]
        total_px = float(max(1, h_img * w_img))

        models = get_global_models()
        route = CategoryRouter.get_route(garment_type)
        target_classes = self.resolve_target_classes(garment_type)
        pred_seg = models.get_semantic_map(image_cv)

        pose_results = models.detect_pose(image_rgb, is_rgb=True)
        has_pose = pose_results.pose_landmarks is not None

        # Detect wooden hanger in upper 25% of flat-lay image
        top_h_chk = int(h_img * 0.25)
        hsv_top = cv2.cvtColor(image_cv[:top_h_chk, :, :3], cv2.COLOR_BGR2HSV)
        is_wood_top = (hsv_top[:, :, 0] >= 5) & (hsv_top[:, :, 0] <= 35) & (hsv_top[:, :, 1] >= 35)
        has_wood_hanger_top = int(np.sum(is_wood_top)) > int(total_px * 0.002)

        # Detect human anatomy classes (face, shoes, bare legs) for cropped e-commerce photos
        anatomy_px = int(np.sum(np.isin(pred_seg, [9, 10, 11, 12, 13])))
        has_upper_px = int(np.sum(pred_seg == 4)) > int(total_px * 0.02)
        has_lower_px = int(np.sum(np.isin(pred_seg, [5, 6]))) > int(total_px * 0.02)
        is_person = has_pose or (
            not has_wood_hanger_top
            and ((anatomy_px > int(total_px * 0.015)) or (has_upper_px and has_lower_px))
        )

        # Check for category mismatch when user selects lower_body (Pants/Skirt) but default `on.jpg` is a flat-lay T-shirt
        target_seg_px = int(np.sum(np.isin(pred_seg, target_classes)))
        used_ref_fallback = False
        if route.category == "lower_body" and target_seg_px < int(total_px * 0.005):
            # Check if olcu_ref.jpg in the same directory has an on-model photo wearing the target lower_body category
            ref_candidate = os.path.join(os.path.dirname(os.path.abspath(image_path)), "olcu_ref.jpg")
            base_name = os.path.basename(image_path).lower()
            if (
                route.key == "lower_body_pants"
                and os.path.exists(ref_candidate)
                and base_name in ("on.jpg", "arka.jpg", "yan.jpg")
            ):
                ref_img = cv2.imread(ref_candidate)
                if ref_img is not None:
                    ref_seg = models.get_semantic_map(ref_img)
                    ref_pants_px = int(np.sum(np.isin(ref_seg, [6, 5])))
                    if ref_pants_px > int(ref_img.shape[0] * ref_img.shape[1] * 0.02):
                        print(f"[Node-01] '{base_name}' içinde alt giyim bulunamadı; '{ref_candidate}' içindeki gerçek pantolon segmenti kullanılıyor.")
                        image_cv = ref_img
                        pred_seg = ref_seg
                        h_img, w_img = image_cv.shape[:2]
                        total_px = float(max(1, h_img * w_img))
                        target_seg_px = ref_pants_px
                        is_person = True
                        used_ref_fallback = True

        if not is_person:
            print("[Node-01] Manken bulunamadı (Flat-Lay). Global U2Net ile tüm obje ayıklanıyor...")
            rgba_image = rembg.remove(image_cv, session=self.rembg_session)
            rgba_image = np.array(rgba_image, copy=True)

            # Ahşap askı silme (üst %25); kıyafetin kendisi ahşap tonundaysa renkle silme yapılmaz
            cut = hanger_alpha_cut(rgba_image)
            has_wood_hanger = bool(cut.any()) or has_wood_hanger_top
            rgba_image[:, :, 3] = np.where(cut, 0, rgba_image[:, :, 3])

            # Strip any residual human anatomy/shoes if SegFormer spotted any
            non_garment = np.isin(pred_seg, [1, 2, 3, 9, 10, 11, 12, 13, 14, 15, 16])
            rgba_image[:, :, 3] = np.where(non_garment, 0, rgba_image[:, :, 3])

            y_indices, x_indices = np.where(rgba_image[:, :, 3] > 20)
            if len(y_indices) > 0:
                y_min, y_max = np.min(y_indices), np.max(y_indices)
                x_min, x_max = np.min(x_indices), np.max(x_indices)
                cropped_garment = rgba_image[y_min : y_max + 1, x_min : x_max + 1]
                binary_mask = np.where(rgba_image[:, :, 3] > 20, 255, 0).astype(np.uint8)

                # Guard against warping T-shirt sleeves onto legs/skirts when a T-shirt flat-lay is loaded
                # Yalnız kıyafetin BİÇİMİ tişörtse (kollu): SegFormer düz zemin fotoğrafta eteği/pantolonu çoğu zaman
                # etiketleyemez, etiket yokluğu tek başına "yanlış kategori" sayılmaz (etek kumaş şablonuna dönüyordu)
                if self.is_wrong_category_flatlay(route.category, binary_mask, has_wood_hanger):
                    print(f"[Node-01] UYARI: Üst giyim (T-shirt) flat-lay görseli '{route.key}' kategorisiyle seçildi. Kollar kesilerek kategori şablonu oluşturuluyor...")
                    return self._synthesize_template_from_fabric(cropped_garment, route.key)

                return cropped_garment, binary_mask
            return None, None

        print("[Node-01] Manken algılandı. Global SegFormer ile kategoriye duyarlı segmentasyon yapılıyor...")
        # Strictly exclude non-garment anatomy & footwear classes [1,2,3,9,10,11,12,13,14,15,16]
        labels = choose_person_garment_labels(
            pred_seg, target_classes, CategoryRouter.get_segformer_target_labels(garment_type, include_fallback=True))
        if labels != list(target_classes):
            print(f"[Node-01] Hedef etiket {list(target_classes)} çok küçük; kıyafet bölgesi {labels} etiketleriyle "
                  "alınıyor (ör. elbise gibi giyilmiş uzun/oversize tişört).")
        mask = np.where(np.isin(pred_seg, labels), 255, 0).astype(np.uint8)
        cut_y = None
        if np.any(mask) and route.category == "upper_body" and has_pose:
            # bele bağlı ikinci giysi (kazak/gömlek) de 4 etiketli: ayıklanan kıyafete yapışıp sonuca kopyalanıyordu
            cut_y = foreign_band_rows(image_cv, mask, pose_results.pose_landmarks, w_img, h_img)
            if cut_y is not None:
                print(f"[Node-01] Belde başka bir giysi algılandı (satır {cut_y}); altı kıyafetten çıkarıldı.")
                mask[cut_y:] = 0
        if np.any(mask):
            # Cebe sokulmuş el / kıyafetin önündeki kol: kemerde çentik ve delik bırakmasın
            image_cv, mask, self.last_fill_frac = fill_occluded_garment(image_cv, pred_seg, mask)
            if cut_y is not None:
                mask[cut_y:] = 0   # kol/el dolgusu kesilen kazak satırlarını geri eklemesin

        if not np.any(mask):
            fallback_classes = CategoryRouter.get_segformer_target_labels(garment_type, include_fallback=True)
            mask = np.where(np.isin(pred_seg, fallback_classes), 255, 0).astype(np.uint8)
        if not np.any(mask):
            mask = np.where(np.isin(pred_seg, [4, 5, 6, 7]), 255, 0).astype(np.uint8)
        if not np.any(mask):
            print(f"[Node-01] UYARI: {garment_type} bulunamadı! SegFormer başarısız.")
            return None, None

        # Remove disconnected small noise components while keeping both pant legs if separated
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_area = int(np.max(areas))
            keep_ids = np.where(areas >= max(64, int(max_area * 0.12)))[0] + 1
            mask = np.where(np.isin(labels, keep_ids), 255, 0).astype(np.uint8)

        # Anti-alias extracted garment alpha edges (Directive 5)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask_smooth = cv2.GaussianBlur(mask, (5, 5), 1.2)

        rgba_image = cv2.cvtColor(image_cv, cv2.COLOR_BGR2BGRA)
        rgba_image[:, :, 3] = mask_smooth

        y_indices, x_indices = np.where(mask_smooth > 10)
        y_min, y_max = np.min(y_indices), np.max(y_indices)
        x_min, x_max = np.min(x_indices), np.max(x_indices)
        cropped_garment = rgba_image[y_min : y_max + 1, x_min : x_max + 1]
        if has_pose and not used_ref_fallback:
            self.last_anchors = garment_pose_anchors(pose_results.pose_landmarks, w_img, h_img,
                                                     (x_min, y_min, x_max, y_max))
            sl = sleeve_class(pred_seg, pose_results.pose_landmarks, w_img, h_img)
            if sl:
                self.last_anchors = dict(self.last_anchors or {}, sleeve=sl)

        if (
            route.category in ("lower_body", "full_body")
            and not used_ref_fallback
            and target_seg_px < int(total_px * 0.005)
        ):
            print(f"[Node-01] UYARI: Görselde '{route.key}' bulunamadı (sadece üst giyim mevcut). Kumaş dokusundan '{route.key}' şablonu oluşturuluyor...")
            return self._synthesize_template_from_fabric(cropped_garment, route.key)

        return cropped_garment, mask


if __name__ == "__main__":
    from vton.paths import goruntu

    node = SegFormerNode()
    if os.path.exists(goruntu("temp_garment.jpg")):
        result, _ = node.process_image(goruntu("temp_garment.jpg"), "Üst Giyim")
        if result is not None:
            cv2.imwrite(goruntu("test_segformer_output.png"), result)
            print("[TEST] Çıktı goruntu/test_segformer_output.png olarak kaydedildi.")
