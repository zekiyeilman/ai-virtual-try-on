"""HD difüzyon (CatVTON) için maske.

CatVTON maskenin (beyaz) içini kıyafetle tamamen yeniden çizer: maske kıyafetin silüetini belirler. Yerel TPS
çiziminin birebir silüeti (düz zemin kalıbının omuz köşeleri, yatay kollar) verilirse sonuç karton gibi olur.
Burada maske kullanıcının gerçek gövdesinden kurulur (eski üst giyim + omuz–dirsek arası kol), beden/kalıp
genişliği için yerel silüetle birleştirilir; omuz çizgisi üstüne taşan köşeler ve ince sivri uçlar atılır.
Yüz, saç ve eller (ön kol, kısa kollu kıyafette) maske dışında kalır: model onları değiştirmez.
"""
from __future__ import annotations

import cv2
import numpy as np

UPPER, DRESS, HAIR, HAT, FACE = 4, 7, 2, 1, 11
ARMS = (14, 15)
SIDE_SH_RATIO = 0.25 # omuzlar arası yatay uzaklık / gövde boyu bundan küçükse yan duruş
EASE_FRAC = 0.12     # silüetin vücuttan en fazla uzaklığı (gövde boyuna oran): oversize bolluğu sığar, kanat sığmaz


LONG_SLEEVE_WORDS = ("uzun kol", "sweatshirt", "kazak", "triko", "ceket", "blazer", "hırka", "hirka", "mont",
                     "kaban", "kapüşon", "kapuson", "trençkot", "parka", "polar")
SHORT_SLEEVE_WORDS = ("kısa kol", "kisa kol", "kolsuz", "askılı", "yarım kol", "crop kol")


LONG_SLEEVE_MIN_CM = 40.0   # ürün tablosunda kol uzunluğu bundan uzunsa uzun kol (kısa kol ≈ 15–25 cm)


def _table_row(size_table, size):
    if not size_table:
        return None
    from .garment_dims import pick_table_row
    from .category_router import CategoryRouter

    hit = pick_table_row(size_table, CategoryRouter.normalize_size_label(size) or size)
    if hit:
        return hit[1]
    return next(iter(size_table.values()), None)   # beden eşleşmezse boy/kol yine de ürüne aittir


def is_long_sleeve(product_name: str, size_table=None, size: str = "M") -> bool:
    """Uzun kol: ürün tablosundaki kol uzunluğu, yoksa ürün adı (sweatshirt/kazak/ceket adında 'uzun kol' yazmasa
    da uzun kolludur). Uzun kollu kıyafette ön kol maskeye girer (korunursa model kısa kol çizer)."""
    row = _table_row(size_table, size) or {}
    if row.get("Kol uzunluğu"):
        return float(row["Kol uzunluğu"]) >= LONG_SLEEVE_MIN_CM
    n = tr_lower(product_name)
    if any(w in n for w in SHORT_SLEEVE_WORDS):
        return False
    return any(w in n for w in LONG_SLEEVE_WORDS)


HPS_TO_ANKLE = 0.79     # boyun-omuz noktası → ayak bileği / boy (antropometri: omuz ≈ 0,82·H, bilek ≈ 0,04·H)
WAIST_TO_ANKLE = 0.57   # bel → ayak bileği / boy


def hem_y_from_table(size_table, size: str, route_key: str, pose_landmarks, w: int, h: int, cm_per_px: float,
                     waist_y: float = None, user_height_cm: float = None):
    """Elbise/etek etek ucu (piksel y): ürün tablosundaki 'Önden uzunluk' kullanıcının cm/px ölçeğiyle.
    Elbisede yaka (omuz noktasının biraz üstü), etekte bel çizgisinden ölçülür. Pantolon tablosundaki boy
    ürünler arasında tutarsız (crop jean tam boydan uzun çıkıyordu): pantolonda None."""
    row = _table_row(size_table, size) or {}
    length = row.get("Önden uzunluk")
    if not length:
        return None
    lm = pose_landmarks.landmark
    ankle_y = 0.5 * (lm[27].y + lm[28].y) * h
    if user_height_cm and min(lm[27].visibility, lm[28].visibility) >= 0.3:
        # görünüşten bağımsız: boy, kullanıcının başlangıç→bilek uzunluğuna oranlanır (fotoğrafın cm/px tahmini
        # arka görünüşte yüz olmadığı için farklı çıkıyor, etek boyu görünüşler arasında değişiyordu)
        if route_key in ("full_body", "upper_body"):   # üst giyim boyu da yakadan (omuz noktası)
            sh_y = min(lm[11].y, lm[12].y) * h
            hip_y = 0.5 * (lm[23].y + lm[24].y) * h
            start, span_cm = sh_y - 0.08 * max(hip_y - sh_y, 60.0), HPS_TO_ANKLE * float(user_height_cm)
        elif route_key == "lower_body_skirt" and waist_y is not None:
            start, span_cm = waist_y, WAIST_TO_ANKLE * float(user_height_cm)
        else:
            return None
        if ankle_y > start:
            return cap_hem_at_ankle(start + float(length) / span_cm * (ankle_y - start), pose_landmarks, h)
    if not cm_per_px or cm_per_px <= 0:
        return None
    if route_key in ("full_body", "upper_body"):
        lm = pose_landmarks.landmark
        sh_y = min(lm[11].y, lm[12].y) * h
        hip_y = 0.5 * (lm[23].y + lm[24].y) * h
        start = sh_y - 0.08 * max(hip_y - sh_y, 60.0)
    elif route_key == "lower_body_skirt" and waist_y is not None:
        start = waist_y
    else:
        return None
    return cap_hem_at_ankle(float(start + float(length) / cm_per_px), pose_landmarks, h)


def _disk(r: float) -> np.ndarray:
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


HAND_POINTS = ((15, 17, 19, 21), (16, 18, 20, 22))   # bilek, serçe, işaret, başparmak (MediaPipe Pose)


def hand_region(pose_landmarks, w: int, h: int, torso_h: float) -> np.ndarray:
    """Eller (bool): el noktalarının (serçe/işaret/başparmak) merkezinde küçük daire, bileğin ötesi.
    Bilek çevresinde büyük daire uzun kolda manşet ile el arasında çıplak bilek bırakıyordu."""
    lm = pose_landmarks.landmark
    out = np.zeros((h, w), np.uint8)
    for wrist, *fingers in HAND_POINTS:
        wx, wy = lm[wrist].x * w, lm[wrist].y * h
        pts = [(lm[i].x * w, lm[i].y * h) for i in fingers if getattr(lm[i], "visibility", 1.0) >= 0.3]
        hx, hy = np.mean(pts, axis=0) if pts else (wx, wy)
        if pts and 0.01 * torso_h < np.hypot(hx - wx, hy - wy) < 0.25 * torso_h:   # güvenilir el noktaları
            # el merkezi bileğin biraz ötesinde; yarıçap bilek–parmak uzaklığı kadar (bileği aşmaz)
            r = max(float(np.hypot(hx - wx, hy - wy)) * 1.15, 0.035 * torso_h)
            cx, cy = wx + (hx - wx) * 1.15, wy + (hy - wy) * 1.15
        else:
            r, cx, cy = 0.10 * torso_h, wx, wy
        cv2.circle(out, (int(cx), int(cy)), int(r), 1, -1)
    return out > 0


def _attached(part: np.ndarray, anchor: np.ndarray, r: float) -> np.ndarray:
    """part'ın yalnız anchor'a (r px genişletilmiş) değen bileşenleri. SegFormer dirsek/üst kıyafet kenarında tek tük
    'tayt' pikseli etiketliyor; maskede ada kalınca genişletilip yuvarlak çıkıntı oluyor, CatVTON oraya leke çiziyordu."""
    n, cc = cv2.connectedComponents(part.astype(np.uint8), connectivity=8)
    if n <= 1:
        return part
    near = cv2.dilate(anchor.astype(np.uint8), _disk(r)) > 0
    keep = np.zeros(n, bool)
    keep[np.unique(cc[near & (cc > 0)])] = True
    keep[0] = False
    return keep[cc]


def _fill_holes(m: np.ndarray) -> np.ndarray:
    u8 = m.astype(np.uint8) * 255
    cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(u8)
    cv2.drawContours(out, cnts, -1, 255, -1)
    return out > 0


UPPER_HEM_SLACK = 0.02     # tablo boyuna gövde boyunun bu oranı kadar pay (ölçü/poz farkı)
UPPER_HEM_ARM_FRAC = 0.05  # etek ucu altında kollara bu kadar yakın maske korunur (uzun kol, ön kol)


HEM_EVEN_PCT = 75         # gövde ortasındaki sütunların alt kenar yüzdeliği: düz etek ucu satırı
HEM_EVEN_TOL = 0.03       # alt kenar inişi-çıkışı bundan (gövde boyuna oran) küçükse dokunulmaz
HEM_ARM_TIGHT = 0.01      # düz etek ucu kolun bu kadar yakınına (gövde boyuna oran) kadar uzanır


def even_hem(m: np.ndarray, seg: np.ndarray, pose_landmarks, w: int, h: int) -> np.ndarray:
    """Üst giyimde gövdenin etek ucu düz satıra çekilir. Yerel bükülmüş kıyafetin alt kenarı dalgalı olabiliyor;
    maske tayta inip çıkan kavislerle bitince CatVTON etek ucunu oyuklu çiziyordu (sweatshirt arka).
    Yalnız kalçalar arasındaki gövde sütunlarının sürekli maske şeridi; kollar ve yan duruş dokunulmaz."""
    lm = pose_landmarks.landmark
    sh_y = min(lm[11].y, lm[12].y) * h
    hip_y = 0.5 * (lm[23].y + lm[24].y) * h
    T = max(hip_y - sh_y, 60.0)
    x0, x1 = sorted((lm[23].x * w, lm[24].x * w))
    if x1 - x0 < 0.15 * T:          # yan duruş: kalçalar üst üste
        return m
    y_lo = int(np.clip(hip_y - 0.45 * T, 0, h - 1))
    arms_near = cv2.dilate(np.isin(seg, ARMS).astype(np.uint8), _disk(0.03 * T)) > 0
    body = m & ~arms_near
    cols = np.arange(int(max(0, x0)), int(min(w, x1 + 1)))
    ok = body[y_lo, cols]
    if ok.sum() < 0.6 * cols.size:
        return m
    sub = body[y_lo:, cols]
    bottom = y_lo + sub.shape[0] - 1 - np.argmax(sub[::-1], axis=0)
    # gövde şeridi kalça eklemlerinden geniştir: y_lo satırında kalça ortasını içeren kesintisiz maske koşusu
    # (kol ile gövde arasındaki yan kenarlar da düz satıra iner — 3464206 arka sol alt köşe). Koşu kolun KENDİSİNE
    # kadar (dar pay): kol payı bandında kalan şerit önde çentik, arkada sarkma çizdiriyordu (3528553)
    arms_tight = cv2.dilate(np.isin(seg, ARMS).astype(np.uint8), _disk(HEM_ARM_TIGHT * T)) > 0
    body_t = m & ~arms_tight
    row = body_t[y_lo]
    xc = int(np.clip(0.5 * (x0 + x1), 0, w - 1))
    if row[xc]:
        zl = np.flatnonzero(~row[:xc])
        zr = np.flatnonzero(~row[xc:])
        run = np.arange(zl[-1] + 1 if zl.size else 0, xc + zr[0] if zr.size else w)
        sub_r = body_t[y_lo:, run]
        bottom_r = y_lo + sub_r.shape[0] - 1 - np.argmax(sub_r[::-1], axis=0)
    else:
        run, bottom_r = cols[ok], bottom[ok]
    if np.ptp(bottom_r) <= HEM_EVEN_TOL * T:
        return m
    hem = int(np.percentile(bottom[ok], HEM_EVEN_PCT))
    cc = run
    out = m.copy()
    fill = np.zeros_like(m)
    fill[y_lo:hem + 1, cc[0]:cc[-1] + 1] = True
    out |= fill & ~arms_tight
    cut = np.zeros_like(m)
    cut[hem + 1:, cc[0]:cc[-1] + 1] = True
    return out & ~(cut & ~arms_tight)


def catvton_upper_mask(seg: np.ndarray, synth_mask: np.ndarray, pose_landmarks, w: int, h: int,
                       long_sleeve: bool = False, sleeve: str = None, hem_y: float = None) -> np.ndarray:
    """Üst giyim CatVTON maskesi (bool, h×w). `sleeve`='none' kolsuz (kollar korunur).
    hem_y: ürün tablosundaki boy (hem_y_from_table): altındaki GÖVDE maskeden çıkar (crop kazağın altına model
    beyaz iç atlet çiziyordu); kollar kalır. Maske yalnız kısalır."""
    m = _body_garment_mask(seg, synth_mask > 127, pose_landmarks, w, h, long_sleeve or sleeve == "long",
                           sleeveless=(sleeve == "none"))
    m = even_hem(m, seg, pose_landmarks, w, h)
    if hem_y is None:
        return m
    lm = pose_landmarks.landmark
    torso_h = max(0.5 * (lm[23].y + lm[24].y) * h - min(lm[11].y, lm[12].y) * h, 60.0)
    cut_y = int(hem_y + UPPER_HEM_SLACK * torso_h)
    if cut_y >= h - 1 or not m[cut_y + 1:].any():
        return m
    below = np.zeros_like(m)
    below[cut_y + 1:] = True
    if not (long_sleeve or sleeve == "long"):
        return m & ~below          # kısa kolda etek ucu altında kol bandı yok (kalçada gri çıkıntı çiziliyordu)
    arms_near = cv2.dilate(np.isin(seg, ARMS).astype(np.uint8), _disk(UPPER_HEM_ARM_FRAC * torso_h)) > 0
    return m & ~(below & ~arms_near)


def _body_garment_mask(seg: np.ndarray, synth: np.ndarray, pose_landmarks, w: int, h: int, long_sleeve: bool,
                       free_below_y: float = None, keep_forearms: bool = True,
                       sleeveless: bool = False) -> np.ndarray:
    """Ortak çekirdek: `synth` (bool silüet) vücuda bolluk payı kadar yakın tutulur (`free_below_y` altı serbest:
    elbise eteği bacaklardan uzağa açılabilir), eski kıyafet + üst kol eklenir, yüz/saç/el korunur."""
    lm = pose_landmarks.landmark
    xy = lambda i: (lm[i].x * w, lm[i].y * h)  # noqa: E731
    sh_y = min(xy(11)[1], xy(12)[1])
    hip_y = 0.5 * (xy(23)[1] + xy(24)[1])
    torso_h = max(hip_y - sh_y, 60.0)
    elbow_y = max(xy(13)[1], xy(14)[1])

    synth = synth.copy()
    synth[: max(0, int(sh_y - 0.05 * torso_h))] = False            # omuz çizgisi üstüne taşan köşeler
    synth = cv2.morphologyEx(synth.astype(np.uint8), cv2.MORPH_OPEN, _disk(0.06 * torso_h)) > 0  # sivri uçlar

    arms = np.isin(seg, ARMS)
    # Düz zemin kalıbının yatay açılmış kolları vücuttan uzağa taşar: silüet vücuda bolluk payı kadar yakın kalır
    neck_cut = int(max(0, sh_y - 0.08 * torso_h))
    body = np.isin(seg, (UPPER, DRESS, 5, 6, 8) + ARMS)
    skin = seg == FACE
    skin[:neck_cut] = False
    body |= skin
    dist = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)
    near = dist < EASE_FRAC * torso_h
    if long_sleeve:
        # uzun kolda kolun biçimi kullanıcının kolundan gelir: silüet kolun dışına yalnız dar payla taşabilir
        # (düz zemin kalıbının yatay kolları omuzda kanatçık bırakıp kabarık kısa kol çizdiriyordu)
        torso_only = np.isin(seg, (UPPER, DRESS, 5, 6, 8)) | skin
        d_t = cv2.distanceTransform((~torso_only).astype(np.uint8), cv2.DIST_L2, 5)
        d_a = cv2.distanceTransform((~arms).astype(np.uint8), cv2.DIST_L2, 5)
        near &= (d_t < EASE_FRAC * torso_h) | (d_a < 0.04 * torso_h)
    if free_below_y is not None:
        near[int(max(0, free_below_y)):] = True
    synth &= near
    # el, kol etiketinin içindedir: genişletmeden önce çıkarılır (yoksa korunan elin çevresinde maske halkası kalır)
    hands = hand_region(pose_landmarks, w, h, torso_h) & arms
    upper_arm = arms & ~(cv2.dilate(hands.astype(np.uint8), _disk(0.02 * torso_h)) > 0)
    if not long_sleeve:
        upper_arm[int(elbow_y + 0.05 * torso_h):] = False
    # kol ağzı payı yalnız omuz–dirsek arasında geniş; ön kolda dar (manşet kola oturur, kıyafet dışındaki
    # tayta/arka plana taşıp modele gri parça çizdirmesin)
    rows_ = np.arange(h)[:, None]
    elbow_cut = elbow_y + 0.05 * torso_h
    upper_arm = ((cv2.dilate((upper_arm & (rows_ <= elbow_cut)).astype(np.uint8), _disk(0.05 * torso_h)) > 0)
                 | (cv2.dilate((upper_arm & (rows_ > elbow_cut)).astype(np.uint8), _disk(0.012 * torso_h)) > 0))
    if sleeveless:
        upper_arm[:] = False
    # eski kıyafetin kenarı (boyun bandı vb.) çoğu zaman ten/yüz etiketli kalır: birkaç piksel genişletilir
    old = cv2.dilate(np.isin(seg, (UPPER, DRESS)).astype(np.uint8), _disk(0.05 * torso_h)) > 0
    m = old | synth | upper_arm
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, _disk(0.05 * torso_h)) > 0
    m = _fill_holes(m)
    m = cv2.dilate(m.astype(np.uint8), _disk(0.015 * torso_h)) > 0

    # SegFormer açık gövde derisini (göbek, sırt) de 'yüz' (11) etiketler: yüz yalnız boyun çizgisinin üstünde korunur
    neck_y = int(max(0, sh_y - 0.08 * torso_h))
    face = np.isin(seg, (FACE, HAT))
    face[neck_y:] = False
    sh_dx = abs(xy(11)[0] - xy(12)[0])
    if sh_dx < SIDE_SH_RATIO * torso_h:
        # yan duruş: omzun üst yüzeyi de 'yüz' etiketli ve omuz noktasının üstünde kalır → yalnız baş/boyun sütunu
        mouth_y = int(np.clip(0.5 * (xy(9)[1] + xy(10)[1]), 0, h - 1))
        cols = np.flatnonzero(np.isin(seg[mouth_y], (FACE,)))
        if cols.size:
            pad = 0.04 * torso_h
            xs = np.arange(w)[None, :]
            face &= (xs >= cols[0] - pad) & (xs <= cols[-1] + pad)
    near_old = cv2.dilate(np.isin(seg, (UPPER, DRESS)).astype(np.uint8), _disk(0.05 * torso_h)) > 0
    face &= ~near_old
    protect = face | (seg == HAIR)
    is_side = abs(xy(11)[0] - xy(12)[0]) < SIDE_SH_RATIO * torso_h
    if long_sleeve and not is_side:
        # uzun kolda kol maskede: kol–gövde arası arka plan dolarsa CatVTON pelerin gibi tek parça çizer → oyulur
        torso = np.isin(seg, (UPPER, DRESS)) | skin
        d_torso = cv2.distanceTransform((~torso).astype(np.uint8), cv2.DIST_L2, 5)
        d_arm = cv2.distanceTransform((~arms).astype(np.uint8), cv2.DIST_L2, 5)
        gap = (seg == 0) & (d_torso > 0.04 * torso_h) & (d_arm > 0.03 * torso_h)
        gap[: int(sh_y + 0.30 * torso_h)] = False
        if free_below_y is not None:
            gap[int(max(0, free_below_y)):] = False   # elbise eteği (A-kesim) bacaklardan uzağa açılır: oyulmaz
        # yalnız gerçek (büyük) kol–gövde aralıkları oyulur; küçük adacıklar bol kumaşın altında kalır
        n_g, lab_g, st_g, _ = cv2.connectedComponentsWithStats(gap.astype(np.uint8), connectivity=8)
        big = np.zeros(n_g, bool)
        big[1:] = st_g[1:, cv2.CC_STAT_AREA] >= (0.08 * torso_h) ** 2
        gap = big[lab_g]
        m &= ~gap
    # yan duruşta ön kol gövdenin önündedir: korunursa maske ikiye bölünür (CatVTON yarık çizer) → kol maskeye girer
    if not long_sleeve and not is_side:
        forearm = arms & (np.arange(h)[:, None] > elbow_y + 0.05 * torso_h)      # ön kol + el
        if not keep_forearms and free_below_y is not None:
            # elbise: ön kolun etek bölgesine düşen kısmı maskede (eteğe yarık açılmasın), kol hizası korunur
            forearm[int(max(0, free_below_y)):] = False
        if keep_forearms or free_below_y is not None:
            protect |= forearm
    protect |= hand_region(pose_landmarks, w, h, torso_h) & arms             # eller her zaman
    if sleeveless:
        # kolsuz: omuz eklemlerinin dışındaki kol korunur (model kol çizmesin). Omuzlar arası 'kol' etiketi çoğu
        # zaman sırt/göğüs derisidir (SegFormer): korunursa kıyafette delik açılır
        sx0, sx1 = sorted((xy(11)[0], xy(12)[0]))
        cols = np.arange(w)[None, :]
        protect |= arms & ((cols < sx0) | (cols > sx1) | (np.arange(h)[:, None] > elbow_y))
    return m & ~protect


SCALE_FLOOR_FRONT = 0.8    # silüet ölçeği ≥ bu × boy ölçeği (önden)
SCALE_FLOOR_SIDE = 0.55    # yandan bel 'genişliği' vücut derinliğidir: 0,8'e zorlamak eteği abajur yapıyordu


def _scale_floor(pose_landmarks, w: int, h: int, side: bool = None) -> float:
    """side: motorun bildiği duruş (gövde analizi); None ise omuz aralığından kestirilir (yarı profil kaçabiliyor)."""
    if side is not None:
        return SCALE_FLOOR_SIDE if side else SCALE_FLOOR_FRONT
    lm = pose_landmarks.landmark
    torso_h = max(0.5 * (lm[23].y + lm[24].y) * h - min(lm[11].y, lm[12].y) * h, 60.0)
    side = abs(lm[11].x - lm[12].x) * w < SIDE_SH_RATIO * torso_h
    return SCALE_FLOOR_SIDE if side else SCALE_FLOOR_FRONT


def transfer_silhouette(garment_alpha: np.ndarray, top_y: float, bot_y: float, cx_top: float, cx_bot: float,
                        scale: float, w: int, h: int) -> np.ndarray:
    """Ürün fotoğrafındaki kıyafetin satır satır genişlik profilini kullanıcıya taşır (A-kesim açılma, boy).

    Kıyafetin üst kenarı `top_y`'ye, eteği `bot_y`'ye eşlenir; her satırdaki sol/sağ kenar kıyafetin orta
    ekseninden `scale` ile ölçeklenip gövde ekseninin (`cx_top`→`cx_bot` doğrusal) etrafına konur."""
    a = garment_alpha > 127
    rows = np.flatnonzero(a.any(axis=1))
    out = np.zeros((h, w), bool)
    if rows.size < 4 or bot_y <= top_y:
        return out
    a = a[rows[0]:rows[-1] + 1]
    gh, gw = a.shape
    has = a.any(axis=1)
    left = np.argmax(a, axis=1).astype(np.float32)
    right = (gw - 1 - np.argmax(a[:, ::-1], axis=1)).astype(np.float32)
    gcx = float(np.median(0.5 * (left[has] + right[has])))
    ys = np.arange(h, dtype=np.float32)
    t = (ys - top_y) / float(bot_y - top_y)
    valid = (t >= 0) & (t <= 1)
    gi = np.clip(np.round(t * (gh - 1)).astype(int), 0, gh - 1)
    cx = cx_top + (cx_bot - cx_top) * np.clip(t, 0, 1)
    lo = (left[gi] - gcx) * scale + cx
    hi = (right[gi] - gcx) * scale + cx
    xs = np.arange(w, dtype=np.float32)[None, :]
    return (valid & has[gi])[:, None] & (xs >= lo[:, None]) & (xs <= hi[:, None])


CUFF_EXT = 0.10   # kol zarfı elin altına bu kadar (gövde boyuna oran) uzatılır: düz zemin manşeti el hizasını aşar
CUFF_PAD = 0.03   # zarfın dışına izin verilen pay (gövde boyuna oran)


def clip_cuffs_beyond_arms(sil: np.ndarray, seg: np.ndarray, y0: float, torso_h: float) -> np.ndarray:
    """Uzun kollu elbise: kalçanın altında kolların (eller dahil) bulunduğu satırlarda silüet kol + vücut zarfının
    dışına taşamaz. Düz zemin fotoğrafında dışa açık kolların manşetleri satır profiliyle kalça hizasına geliyor,
    maskede ellerin dışında yatay çubuk → CatVTON kabarık manşet çiziyordu (3494968)."""
    h, w = sil.shape
    y0 = int(max(0, y0))
    arms = np.isin(seg, ARMS)
    arm_rows = np.flatnonzero(arms[y0:].any(axis=1)) + y0
    if arm_rows.size == 0:
        return sil
    y1 = int(min(h, arm_rows[-1] + CUFF_EXT * torso_h + 1))
    env = (arms | np.isin(seg, (UPPER, DRESS, FACE, 5, 6, 8, 12, 13)))[y0:y1]
    has = arms[y0:y1].any(axis=1) & env.any(axis=1)
    left = np.argmax(env, axis=1)
    right = w - 1 - np.argmax(env[:, ::-1], axis=1)
    idx = np.where(has, np.arange(has.size), -1)
    idx = np.maximum.accumulate(idx)                 # kol bitince son kol satırının zarfı sürer
    first = int(np.argmax(has))
    idx[idx < 0] = first                             # kalça ile ilk kol satırı arası: ilk kol satırı
    pad = CUFF_PAD * torso_h
    xs = np.arange(w)[None, :]
    inside = (xs >= left[idx][:, None] - pad) & (xs <= right[idx][:, None] + pad)
    out = sil.copy()
    out[y0:y1] &= inside
    return out


def catvton_dress_mask(seg: np.ndarray, synth_mask: np.ndarray, garment_alpha: np.ndarray, pose_landmarks,
                       w: int, h: int, long_sleeve: bool = False, hem_y: float = None,
                       sleeve: str = None, side: bool = None) -> np.ndarray:
    """Elbise CatVTON maskesi: boy ve genişlik yerel (beden duyarlı) silüetten, satır profili (A-kesim) üründen."""
    lm = pose_landmarks.landmark
    xy = lambda i: np.array((lm[i].x * w, lm[i].y * h))  # noqa: E731
    sh_mid, hip_mid = 0.5 * (xy(11) + xy(12)), 0.5 * (xy(23) + xy(24))
    torso_h = max(float(hip_mid[1] - sh_mid[1]), 60.0)
    synth = synth_mask > 127
    rows = np.flatnonzero(synth.any(axis=1))
    if rows.size < 4:
        return catvton_upper_mask(seg, synth_mask, pose_landmarks, w, h, long_sleeve)
    top_y = max(float(rows[0]), float(sh_mid[1]) - 0.15 * torso_h)
    bot_y = float(rows[-1]) if hem_y is None else float(np.clip(hem_y, hip_mid[1] + 0.2 * torso_h, h - 1))
    # ölçek: ürünün göğüs genişliği → yerel silüetin göğüs genişliği (beden); boy ölçeğinden çok sapmasın
    a = garment_alpha > 127
    g_rows = np.flatnonzero(a.any(axis=1))
    gh = g_rows[-1] - g_rows[0] + 1
    len_scale = (bot_y - top_y) / float(gh)
    chest_y = float(sh_mid[1]) + 0.30 * torso_h
    t_c = (chest_y - top_y) / (bot_y - top_y)
    g_row = a[g_rows[0] + int(np.clip(t_c, 0, 1) * (gh - 1))]
    s_row = synth[int(np.clip(chest_y, 0, h - 1))]
    scale = len_scale
    if g_row.any() and s_row.any():
        scale = float(np.clip(np.ptp(np.flatnonzero(s_row)) / max(np.ptp(np.flatnonzero(g_row)), 1),
                              _scale_floor(pose_landmarks, w, h, side) * len_scale, 1.3 * len_scale))
    sil = transfer_silhouette(garment_alpha, top_y, bot_y, float(sh_mid[0]), float(hip_mid[0]), scale, w, h)
    if long_sleeve or sleeve == "long":
        sil = clip_cuffs_beyond_arms(sil, seg, float(hip_mid[1]), torso_h)
    # elbise boyunca kalan eski alt giyim / bacak: elbise vücuttan dar olamaz (yanlarda tayt dilimi kalıyordu)
    lower_old = np.isin(seg, (5, 6, 8, 12, 13))
    lower_old[: int(hip_mid[1] - 0.2 * torso_h)] = False
    lower_old[int(bot_y) + 1:] = False
    sil |= lower_old
    # ön kol elbisenin önünde/yanında: korunursa eteğin içinden kol boyunca kanal kesilir (yarık gibi çizilir);
    # CatVTON'un kendi tam boy maskesi gibi kol maskeye katılır, yalnız eller korunur
    return _body_garment_mask(seg, sil, pose_landmarks, w, h, long_sleeve or sleeve == "long",
                              free_below_y=float(hip_mid[1]), keep_forearms=False, sleeveless=(sleeve == "none"))


def catvton_skirt_mask(seg: np.ndarray, synth_mask: np.ndarray, garment_alpha: np.ndarray, pose_landmarks,
                       w: int, h: int, hem_y: float = None, side: bool = None) -> np.ndarray:
    """Etek CatVTON maskesi: bel ve boy yerel (beden duyarlı) silüetten, satır profili (A-kesim) üründen.
    Üst giyim, kollar/eller ve eteğin altındaki bacaklar maske dışında (orijinal fotoğraf kalır)."""
    lm = pose_landmarks.landmark
    xy = lambda i: np.array((lm[i].x * w, lm[i].y * h))  # noqa: E731
    sh_mid, hip_mid = 0.5 * (xy(11) + xy(12)), 0.5 * (xy(23) + xy(24))
    torso_h = max(float(hip_mid[1] - sh_mid[1]), 60.0)
    synth = synth_mask > 127
    rows = np.flatnonzero(synth.any(axis=1))
    out = np.zeros((h, w), bool)
    if rows.size < 4:
        return out
    top_y, bot_y = float(rows[0]), float(rows[-1])
    if hem_y is not None:   # ürünün mankenli fotoğrafındaki boy (yerel tahmin midi eteği diz hizasında bırakıyordu)
        bot_y = float(np.clip(hem_y, top_y + 0.2 * torso_h, h - 1))
    a = garment_alpha > 127
    g_rows = np.flatnonzero(a.any(axis=1))
    if g_rows.size < 4:
        return synth
    gh = g_rows[-1] - g_rows[0] + 1
    len_scale = (bot_y - top_y) / float(gh)
    top_g, top_s = a[g_rows[0] + int(0.05 * gh)], synth[int(top_y + 0.05 * (bot_y - top_y))]
    scale = len_scale
    if top_g.any() and top_s.any():     # bel genişliği → beden
        scale = float(np.clip(np.ptp(np.flatnonzero(top_s)) / max(np.ptp(np.flatnonzero(top_g)), 1),
                              _scale_floor(pose_landmarks, w, h, side) * len_scale, 1.3 * len_scale))
    knee = 0.5 * (xy(25) + xy(26))
    cx_bot = float(hip_mid[0] + (knee[0] - hip_mid[0]) * np.clip((bot_y - hip_mid[1]) /
                                                                 max(knee[1] - hip_mid[1], 1.0), 0, 1.5))
    m = transfer_silhouette(garment_alpha, top_y, bot_y, float(hip_mid[0]), cx_bot, scale, w, h)
    # eski alt giyimin bel bandı eteğin üstünde kalmasın: maske eski bel kenarına kadar (en çok 0,15 gövde) uzar
    old = np.isin(seg, (5, 6, 8))
    old[: int(max(0, top_y - 0.15 * torso_h))] = False
    old[int(bot_y) + 1:] = False
    old = _attached(old, m, 0.02 * torso_h)
    m = cv2.morphologyEx((m | old).astype(np.uint8), cv2.MORPH_CLOSE, _disk(0.04 * torso_h)) > 0
    return m & ~np.isin(seg, ARMS + (UPPER, HAIR))


LEG_EASE_START = 0.15                                   # ağ hizası (kalça + gövde boyu × oran)
LEG_EASE_BY_FIT = {"skinny": 0.015, "slim": 0.035}      # diz altı bacak payı; regular/oversize: EASE_FRAC


def catvton_pants_mask(seg: np.ndarray, synth_mask: np.ndarray, pose_landmarks, w: int, h: int,
                       hem_y: float = None, leg_flare: float = 0.0, leg_ease_frac: float = None) -> np.ndarray:
    """Pantolon CatVTON maskesi: eski alt giyim + vücuda bolluk payı kadar yakın beden silüeti (bol paça).
    Üst giyim, kollar/eller ve saç maske dışında (orijinal fotoğraf kalır).
    leg_ease_frac: ağ altında bacağa eklenebilecek en çok pay (gövde boyuna oran); skinny/slim kalıpta küçük
    (yerel TPS düz zemin genişliğini taşıyıp bacaktan ~1,5 kat geniş sütun veriyordu), yoksa EASE_FRAC."""
    lm = pose_landmarks.landmark
    sh_y = min(lm[11].y, lm[12].y) * h
    hip_y = 0.5 * (lm[23].y + lm[24].y) * h
    torso_h = max(hip_y - sh_y, 60.0)
    old = np.isin(seg, (5, 6, 8))
    body = old | np.isin(seg, (12, 13))
    dist = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)
    ease = np.full(h, EASE_FRAC * torso_h, np.float32)
    if leg_ease_frac is not None:
        ease[int(min(h, hip_y + LEG_EASE_START * torso_h)):] = leg_ease_frac * torso_h
    synth = (synth_mask > 127) & (dist < ease[:, None])
    synth[: int(max(0, hip_y - 0.35 * torso_h))] = False
    old = _attached(old, synth | np.isin(seg, (12, 13)), 0.02 * torso_h)
    close = _disk((0.03 if leg_ease_frac is None else min(0.03, max(leg_ease_frac, 0.01))) * torso_h)
    m = cv2.morphologyEx((old | synth).astype(np.uint8), cv2.MORPH_CLOSE, close) > 0
    m = flare_legs(m, pose_landmarks, w, h, leg_flare, hem_y)
    if hem_y is not None:       # şort / kapri: ürünün boyu (mankenin bacağına oranla) — altında tayt/bacak kalır
        m[int(max(0, hem_y)) + 1:] = False
    return m & ~np.isin(seg, ARMS + (UPPER, DRESS, HAIR, 9, 10))


UPPER_ANCHOR_MAX_FRAC = 1.15   # mankende etek ucu omuz→kalça boyunun bundan ötesindeyse (tunik) kesilmez


def upper_hem_from_anchors(anchors, pose_landmarks, w: int, h: int, garment_alpha: np.ndarray = None):
    """Üst giyim etek ucu (piksel y), tabloda boy yokken: ürünün mankenli fotoğrafında kıyafetin alt kenarı
    omuz→kalça ekseninde nerede ise kullanıcıda da oraya. Kısa hırkada maske taytın üstüne iniyor, model boşluğu
    gri iç atlet bloğuyla dolduruyordu. Alt kenar: `garment_alpha` (aynı kırpma) verilirse omuzlar arası orta
    sütunun altı (uzun kol manşeti etek ucunun altına sarkabilir), yoksa kırpmanın altı (y=1).
    Mankenli fotoğraf yoksa ya da kıyafet uzunsa None."""
    a = anchors or {}
    sh = a.get("shoulders")
    if not sh or "hip_y" not in a:
        return None
    sh_g = float(np.mean([p[1] for p in sh]))
    span = float(a["hip_y"]) - sh_g
    if span < 0.2:
        return None
    bottom = 1.0
    if garment_alpha is not None and garment_alpha.size:
        ga = garment_alpha > 127
        gh, gw = ga.shape
        xs = sorted(float(p[0]) for p in sh)
        mid, half = 0.5 * (xs[0] + xs[1]), 0.25 * (xs[1] - xs[0])
        cols = ga[:, int(max(0, (mid - half) * gw)): int(min(gw, (mid + half) * gw)) + 1]
        has = cols.any(axis=0)
        if has.any():
            last = gh - 1 - np.argmax(cols[::-1, has], axis=0)
            bottom = float(np.median(last) + 1) / gh
    frac = (bottom - sh_g) / span
    if frac > UPPER_ANCHOR_MAX_FRAC:
        return None
    lm = pose_landmarks.landmark
    sh_u = 0.5 * (lm[11].y + lm[12].y) * h
    hip_u = 0.5 * (lm[23].y + lm[24].y) * h
    return float(sh_u + frac * (hip_u - sh_u))


def hem_y_from_anchors(anchors, pose_landmarks, w: int, h: int):
    """Kıyafetin alt kenarı (kırpmada y=1) mankenin kalça→diz ekseninde nerede ise kullanıcıda da oraya
    (piksel y). Mankenli ürün fotoğrafı yoksa (düz zemin) None."""
    a = anchors or {}
    if "hip_y" not in a or "knee_y" not in a:
        return None
    ratio = (1.0 - float(a["hip_y"])) / max(float(a["knee_y"]) - float(a["hip_y"]), 1e-3)
    lm = pose_landmarks.landmark
    hip = 0.5 * (lm[23].y + lm[24].y) * h
    knee = 0.5 * (lm[25].y + lm[26].y) * h
    return cap_hem_at_ankle(float(hip + ratio * (knee - hip)), pose_landmarks, h)


def cap_hem_at_ankle(hem_y: float, pose_landmarks, h: int) -> float:
    """Etek ucu bilek hizasının biraz altını geçmez (yerde sürünen elbise nadir; manken pozu oranı şişirebilir)."""
    lm = pose_landmarks.landmark
    knee = 0.5 * (lm[25].y + lm[26].y) * h
    ankle = 0.5 * (lm[27].y + lm[28].y) * h
    if ankle > knee:
        hem_y = min(hem_y, ankle + 0.15 * (ankle - knee))
    return hem_y


OLD_LABELS = {"upper_body": (UPPER, DRESS), "lower_body": (5, 6, 8), "full_body": (UPPER, 5, 6, DRESS, 8),
              # tulum: bacaklardaki eski alt giyim koyu kalsın (ten rengi dolgu modele çıplak bacak çizdiriyordu)
              "jumpsuit": (UPPER, DRESS)}


LEGWEAR = (5, 6)          # kullanıcının kendi etek / pantolon-tayt etiketi
LEG_HEM_OVERLAP = 0.005   # etek ucunun bu kadar (görüntü boyuna oran) üstünden başlar: dikiş boşluğu kalmasın
LEG_LONG_MARGIN = 0.005   # etek ucunun altında bundan (görüntü boyuna oran) ince tayt şeridi kalırsa açılmaz (gürültü); midi etekte bilek bandı açılır
SKIN_SHADE = (0.75, 1.25)


def bare_legs_region(seg: np.ndarray, hem_y, pose_landmarks, w: int, h: int) -> np.ndarray:
    """Kısa etek / şort / elbise: etek ucunun ALTINDA kalan kullanıcının kendi tayt/pantolonu (ayakkabı hariç).
    Maskeye eklenir, kişi görselinde ten rengine döner → model çıplak bacak çizer (3440993: mini etek altında uzun
    siyah tayt kalıyordu). Ürün eski alt giyim kadar uzunsa (pantolon) boş."""
    out = np.zeros((h, w), bool)
    if hem_y is None:
        return out
    wear = np.isin(seg, LEGWEAR)
    rows = np.flatnonzero(wear.any(axis=1))
    if rows.size == 0 or hem_y >= rows[-1] - LEG_LONG_MARGIN * h:
        return out
    out[int(max(0, hem_y - LEG_HEM_OVERLAP * h)):] = True
    return out & wear


def catvton_person(user_bgr: np.ndarray, plate_bgr: np.ndarray, sent_mask: np.ndarray, seg: np.ndarray,
                   category: str, fill_bgr=None, skin_below_y=None) -> np.ndarray:
    """CatVTON'a giden kişi görseli: maske içindeki ESKİ KIYAFET pikselleri temiz görüntüden (maske kenarında
    kalan eski kıyafet parçası yeni kıyafetin yakası/şeridi gibi sürdürülmesin), geri kalan her yer orijinal
    fotoğraftan (silme dolgusu, örn. ten boyanmış tayt, model tarafından çıplak bacak diye sürdürülmesin)."""
    h, w = seg.shape[:2]
    old = np.isin(seg, OLD_LABELS.get(category, (UPPER, DRESS))).astype(np.uint8)
    old = cv2.dilate(old, _disk(0.01 * max(h, w))) > 0
    use = old & (sent_mask > 0)
    out = user_bgr.copy()
    out[use] = plate_bgr[use]
    if category == "upper_body":
        out = _soften_fill_edge(_skin_tone_gap(out, user_bgr, seg, use), user_bgr, seg, use)
    elif category == "lower_body":
        # silme dolgusunun belde bıraktığı düz ten kutusu kahverengi deri kemer gibi çiziliyordu; gri de belde/kenarda
        # gri şerit bıraktı → ürünün baskın rengi (verilmezse tek düze gri). Dolgu yalnız eski kıyafetin üstünde
        # (kenar yumuşatma payıyla): genişletilmiş halkadaki düz renk yan görünümde göbeğin önüne / bel üstüne taşıp
        # bel çantası, fiyonk gibi çiziliyordu; halka orijinal fotoğraf kalır.
        tight = cv2.dilate(np.isin(seg, OLD_LABELS["lower_body"]).astype(np.uint8),
                           _disk(LOWER_FILL_EDGE * max(h, w))) > 0
        ring = use & ~tight
        out[ring] = user_bgr[ring]
        out[use & tight] = LOWER_PLATE_GRAY if fill_bgr is None else np.asarray(fill_bgr, np.uint8)
    if skin_below_y is not None:
        out = _bare_leg_fill(out, user_bgr, seg, bare_legs_region(seg, skin_below_y, None, w, h) & (sent_mask > 0))
    return _clear_dark_trim(out, seg, old, sent_mask > 0)


LEG_CYL_EDGE = 0.80      # bacak kenarının parlaklığı (orta = 1): silindir gölgesi (asıl hacim taytın parlaklığından)
LEG_CENTER_GAIN = 1.06   # bacak ortası kol teninden biraz parlak (kenar gölgesi ortalamayı düşürür)
LEG_FEATHER = 0.0015     # kenar yumuşatma (görüntü boyuna oran)
LEG_RIM_GROW = 0.012     # etiket dışında kalan tayt kenarı bu kadar içine alınır
LEG_RIM_LAB = 65.0       # taytın ortanca rengine LAB uzaklığı bu kadar yakınsa tayttır
LEG_SHADE_SIGMA = 0.003  # taytın parlaklığı bu ölçekte yumuşatılır: örgü dokusu gider, diz/baldır/bacak arası kalır
LEG_SHADE_GAIN = 0.45    # taytın (p95-p5) yayılımına oranla parlaklık farkı → ten parlaklığı
LEG_SHADE_CLIP = (0.6, 0.4)   # (gölge, ışık): parlak tayt ışığı tende yağlı görünmesin
LEG_SHADOW_WARM = 6.0    # gölgede LAB a artışı (en koyu gölgede)
LEG_GRAIN = 0.10         # fotoğrafın ince dokusu (çok az: tayt örgüsü gürültü olmasın)
LEG_SKIN_MIN_PX = 800    # bacakta görünen ten bu kadar pikselse ton ondan
LEG_SKIN_WEIGHT = 0.35
LEG_GARMENT_SEP = 25.0   # ürün rengi taytınkinden bu kadar (LAB) uzaksa etek ucundaki tayt sızıntısı temizlenir
LEG_HEM_BLEED = 0.008    # kıyafet bölgesinin bacağa değen bu kalınlıktaki şeridi (görüntü boyuna oran)
LEG_ANKLE_BLEND = 0.03   # bilekteki gerçek tene bu mesafede (görüntü boyuna oran) yumuşak geçiş
LEG_SEAM_BAND = 0.006    # üstteki çizilmiş ten bu kalınlıkta örneklenir (görüntü boyuna oran)
LEG_SEAM_LAB = 60.0      # kol tenine bu LAB uzaklığından yakın HD pikseli ten sayılır (gölgeli ten dahil)
LEG_SEAM_FADE = 0.02     # üst tenle eşleşme aşağı doğru bu ölçekte söner


def composite_bare_legs(hd_bgr: np.ndarray, user_bgr: np.ndarray, seg: np.ndarray, hem_y,
                        garment_region: np.ndarray, garment_bgr=None) -> np.ndarray:
    """HD sonrası çıplak bacak: etek ucunun altında, CatVTON'un çizdiği kıyafet bölgesinin DIŞINDA kalan kendi
    tayt/pantolonu → ten. CatVTON bacağı maskede kıyafet gibi çiziyordu (çorap/tayt).
    Bölge: SegFormer alt giyim etiketi + etiketin dışında kalan tayt renkli kenar (LAB, ten/tayt karışımı dahil).
    Ten: kolların LAB ortancası; L = silindir gölgesi (kenar koyu) × taytın büyük ölçekli aydınlığı + ince doku.
    Kenar yumuşak; üst kenar (etek ucu) sert — tayta karışıp koyu bant çizmesin."""
    from .nodes.segmentation import skin_like

    h, w = seg.shape[:2]
    legs0 = bare_legs_region(seg, hem_y, None, w, h) & ~garment_region
    if not legs0.any():
        return hd_bgr
    lab_u = cv2.cvtColor(user_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    sk = np.isin(seg, ARMS) & skin_like(user_bgr)
    if sk.sum() < 500:
        sk = np.isin(seg, (FACE, 12, 13) + ARMS) & skin_like(user_bgr)
    if sk.sum() < 200:
        return hd_bgr
    base = np.median(lab_u[sk], axis=0)
    leg_sk = np.isin(seg, (12, 13)) & skin_like(user_bgr)
    if leg_sk.sum() >= LEG_SKIN_MIN_PX:   # açıkta kalan bacak teni (bilek) varsa ton oradan: renk basamağı olmasın
        base = LEG_SKIN_WEIGHT * np.median(lab_u[leg_sk], axis=0) + (1 - LEG_SKIN_WEIGHT) * base
    wear_med = np.median(lab_u[legs0], axis=0)
    d_wear = np.linalg.norm(lab_u - wear_med, axis=2)
    d_skin = np.linalg.norm(lab_u - base, axis=2)
    top = int(np.flatnonzero(legs0.any(axis=1))[0])
    k = max(3, int(LEG_RIM_GROW * h)) | 1
    grow = cv2.dilate(legs0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    grow &= ((d_wear < LEG_RIM_LAB) | (d_wear < d_skin)) & ~garment_region
    grow[:top] = False
    legs = cv2.morphologyEx((legs0 | grow).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    legs |= legs0
    if garment_bgr is not None:
        # CatVTON maskenin alt kenarında dışarıdaki taytı sürdürebiliyor: kıyafet bölgesinin bacağa değen şeridinde
        # HD'de tayt renginde (ürün renginden uzak) pikseller de tene döner. Ürün tayt rengindeyse dokunulmaz.
        g_lab = cv2.cvtColor(np.uint8([[list(garment_bgr)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
        if np.linalg.norm(g_lab - wear_med) > LEG_GARMENT_SEP:
            lab_h = cv2.cvtColor(hd_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            k2 = 2 * max(2, int(LEG_HEM_BLEED * h)) + 1   # yukarı LEG_HEM_BLEED kadar
            near = (cv2.dilate(legs.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (3, k2))) > 0)
            bleed = near & garment_region & (np.linalg.norm(lab_h - wear_med, axis=2)
                                             < np.linalg.norm(lab_h - g_lab, axis=2))
            legs |= bleed
            top = min(top, int(np.flatnonzero(legs.any(axis=1))[0]))
    d = cv2.distanceTransform(legs.astype(np.uint8), cv2.DIST_L2, 5)
    rmax = cv2.dilate(d, np.ones((1, int(0.08 * w) | 1), np.float32))   # bacak başına satır içi en kalın nokta
    t = np.clip(d / np.maximum(rmax, 1.0), 0, 1)
    cyl = LEG_CYL_EDGE + (1 - LEG_CYL_EDGE) * np.sin(0.5 * np.pi * t) ** 0.6
    L = lab_u[..., 0]
    m = legs.astype(np.float32)
    # taytın orta frekanslı parlaklığı (diz, baldır, iki bacak arası çizgi) tene gölge olarak taşınır; örgü dokusu
    # (ince frekans) taşınmaz. Kontrast taytın kendi yayılımına göre ölçeklenir, tavanlı (parlak tayt yağlı ten olmasın)
    sm = max(1.0, LEG_SHADE_SIGMA * h)
    Lm = cv2.GaussianBlur(L * m, (0, 0), sm) / np.maximum(cv2.GaussianBlur(m, (0, 0), sm), 1e-3)
    p5, med, p95 = np.percentile(Lm[legs], (5, 50, 95))
    x = np.clip((Lm - med) / max(float(p95 - p5), 35.0), -LEG_SHADE_CLIP[0], LEG_SHADE_CLIP[1])
    grain = (L - cv2.GaussianBlur(L, (0, 0), 1.5)) * LEG_GRAIN
    out_l = base[0] * LEG_CENTER_GAIN * cyl * (1 + LEG_SHADE_GAIN * x) + grain
    out_a = base[1] + LEG_SHADOW_WARM * np.maximum(-x, 0)   # gölgede ten hafif sıcak/kırmızı (deri altı saçılma)
    out_b = np.full_like(out_l, base[2])
    if leg_sk.sum() >= LEG_SKIN_MIN_PX:   # bileğe yaklaştıkça gerçek bilek tenine (gölgesiyle) yumuşak geçiş
        ank = np.median(lab_u[leg_sk], axis=0)
        d_ank = cv2.distanceTransform((~leg_sk).astype(np.uint8), cv2.DIST_L2, 5)
        wa = np.clip(1.0 - d_ank / max(LEG_ANKLE_BLEND * h, 1.0), 0, 1) ** 1.5
        ank_l = ank[0] * (0.5 + 0.5 * cyl / max(float(cyl.max()), 1e-3)) + grain
        out_l = out_l * (1 - wa) + ank_l * wa
        out_a = out_a * (1 - wa) + ank[1] * wa
        out_b = out_b * (1 - wa) + ank[2] * wa
    lab = _match_drawn_seam(np.dstack([out_l, out_a, out_b]), hd_bgr, legs, garment_region, base, garment_bgr, h)
    skin = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

    alpha = np.clip(2.0 * cv2.GaussianBlur(m, (0, 0), max(LEG_FEATHER * h, 0.8)), 0, 1)
    band = np.zeros_like(legs)
    band[top: top + max(3, int(4 * LEG_FEATHER * h))] = True
    alpha = np.where(legs & band, 1.0, alpha * legs)[..., None]
    out = hd_bgr.astype(np.float32) * (1 - alpha) + skin * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _match_drawn_seam(lab: np.ndarray, hd_bgr: np.ndarray, legs: np.ndarray, garment_region: np.ndarray,
                      base: np.ndarray, garment_bgr, h: int) -> np.ndarray:
    """Midi etek / elbise: maske baldırı kapsayınca CatVTON baldırı kendisi ten çizer (gölgedeki bacak koyu). Dolgu
    sütun sütun hemen üstündeki çizilmiş tenden başlar, aşağı doğru kendi tonuna söner: bilekte 'çorap bandı' olmasın
    (3210577 yan). Ten sayılan piksel: kol tenine yakın ve ürün renginden çok tene yakın (bordo etek ten değil)."""
    k = max(3, int(LEG_SEAM_BAND * h))
    lab_h = cv2.cvtColor(hd_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    d_base = np.linalg.norm(lab_h - base, axis=2)
    skinish = d_base < LEG_SEAM_LAB
    if garment_bgr is not None:
        g_lab = cv2.cvtColor(np.uint8([[list(garment_bgr)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
        skinish &= d_base < np.linalg.norm(lab_h - g_lab, axis=2)
    near = cv2.dilate(legs.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * k + 1))) > 0
    strip = near & garment_region & ~legs & skinish
    cnt = strip.sum(axis=0).astype(np.float32)
    if (cnt >= 3).sum() < 5:
        return lab
    first = legs.argmax(axis=0)
    rows = np.arange(legs.shape[0])[:, None]
    head = legs & (rows < first[None, :] + k)
    hcnt = head.sum(axis=0).astype(np.float32)
    valid = ((cnt >= 3) & (hcnt >= 1)).astype(np.float32)
    col_hd = (lab_h * strip[..., None]).sum(axis=0) / np.maximum(cnt, 1)[:, None]
    col_sk = (lab * head[..., None]).sum(axis=0) / np.maximum(hcnt, 1)[:, None]
    delta = (col_hd - col_sk) * valid[:, None]
    sig = max(1.0, 0.5 * k)   # komşu sütunlarla yumuşat (geçerli sütun ağırlıklı)
    num = cv2.GaussianBlur(delta[None], (0, 0), sig)[0]
    den = cv2.GaussianBlur(valid[None], (0, 0), sig)[0]
    delta = np.where(den[:, None] > 0.2, num / np.maximum(den, 1e-3)[:, None], 0.0)
    wgt = np.exp(-np.maximum(rows - first[None, :], 0) / max(LEG_SEAM_FADE * h, 1.0)) * legs
    return lab + delta[None] * wgt[..., None]


def _bare_leg_fill(img: np.ndarray, user_bgr: np.ndarray, seg: np.ndarray, legs: np.ndarray) -> np.ndarray:
    """Etek ucunun altındaki tayt → kullanıcının ten tonu × taytın göreli parlaklığı (gölge korunur, düz kutu değil)."""
    from .nodes.segmentation import skin_like

    if not legs.any():
        return img
    skin_px = np.isin(seg, (FACE, 12, 13) + ARMS) & skin_like(user_bgr)
    if skin_px.sum() < 200:
        return img
    tone = np.median(user_bgr[skin_px].astype(np.float32), axis=0)
    lum = cv2.cvtColor(user_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    shade = np.clip(lum[legs] / max(float(np.median(lum[legs])), 1.0), *SKIN_SHADE)[:, None]
    out = img.copy()
    out[legs] = np.clip(tone[None, :] * shade, 0, 255).astype(np.uint8)
    return out


PLATE_LINE_GAIN = 1.15     # dolgu ortancasından bu oranda parlak piksel = kutu kenarı çizgisi
FILL_EDGE_BLEND = 0.012    # dolgu kutusunun kenar bandı (görüntü boyuna oran): komşu gerçek tene yumuşak geçiş


def _soften_fill_edge(img: np.ndarray, user_bgr: np.ndarray, seg: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Düz ten dolgusu ile komşu gerçek ten (omuz, kol, boyun) arasındaki sert basamak CatVTON'a ayrı bir panel /
    yelek çizdiriyordu (3260906). Dolgunun kenar bandı komşu tenin yerel rengine (normalize bulanıklık) doğru söner."""
    from .nodes.segmentation import skin_like

    if not use.any():
        return img
    band = max(3.0, FILL_EDGE_BLEND * max(seg.shape[:2]))
    # gerçek ten: dolguyla değişmemiş, ten renkli yüz/kol pikseli (eski kıyafet maskesinin genişletme payı dahil)
    same = np.abs(img.astype(np.int16) - user_bgr.astype(np.int16)).sum(axis=2) < 12
    nb = same & skin_like(user_bgr) & np.isin(seg, (FACE,) + ARMS)
    fill = use & ~same
    if nb.sum() < 50 or not fill.any():
        return img
    m = nb.astype(np.float32)
    num = cv2.GaussianBlur(user_bgr.astype(np.float32) * m[..., None], (0, 0), band)
    den = cv2.GaussianBlur(m, (0, 0), band)
    est = num / np.maximum(den, 1e-3)[..., None]
    d = cv2.distanceTransform((~nb).astype(np.uint8), cv2.DIST_L2, 5)
    wgt = (np.clip(1.0 - d / band, 0, 1) * (den > 0.02) * fill)[..., None]
    return np.clip(img.astype(np.float32) * (1 - wgt) + est * wgt, 0, 255).astype(np.uint8)


def _skin_tone_gap(img: np.ndarray, user_bgr: np.ndarray, seg: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Üst giyimde eski kıyafetin silindiği yerdeki TEN OLMAYAN dolgu (silme motorunun gri kutuları) kullanıcının
    ten rengine çekilir: kıyafet maskeyi doldurmayınca model griyi iç atlet gibi çiziyordu (crop tişört/kazak).
    Dolgu düz ten tonudur + temiz görüntünün aydınlık değişimi (gölge korunur)."""
    from .nodes.segmentation import skin_like

    skin_px = np.isin(seg, (FACE,) + ARMS) & skin_like(user_bgr)
    if skin_px.sum() < 200:
        return img
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # dolgu kutusunun kenarındaki açık renkli çizgi ten sayılsa da CatVTON'a biye çizdiriyordu (3462303 etek ucu)
    gap = use & (~skin_like(img) | (lum > PLATE_LINE_GAIN * float(np.median(lum[use])) if use.any() else False))
    if not gap.any():
        return img
    tone = np.median(user_bgr[skin_px].astype(np.float32), axis=0)
    shade = np.clip(lum[gap] / max(float(np.median(lum[gap])), 1.0), 0.8, 1.15)[:, None]
    out = img.copy()
    out[gap] = np.clip(tone[None, :] * shade, 0, 255).astype(np.uint8)
    return out


LOWER_PLATE_GRAY = 190     # alt giyimde maske içindeki eski kıyafet alanı (silme dolgusunun gri tonu)
LOWER_FILL_EDGE = 0.003    # alt giyim dolgusunun eski kıyafetten taşabileceği kenar payı (görüntü boyuna oran)
TRIM_RING_FRAC = 0.02      # eski kıyafetin çevresinde biye/askı aranan bant (görüntü boyuna oran)
TRIM_DARK_RATIO = 0.6      # ten ortancasının bu oranından koyu 'ten' pikseli = kıyafet biyesi


def _clear_dark_trim(img: np.ndarray, seg: np.ndarray, old: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Eski kıyafete bitişik, SegFormer'ın ten (yüz/kol) etiketlediği KOYU şerit (yaka biyesi, askı) maske içinde
    kalırsa model onu yeni kıyafetin yakası gibi sürdürüyor (lacivert yaka). Bu pikseller çevre tenden doldurulur."""
    h, w = seg.shape[:2]
    skin = np.isin(seg, (FACE, 14, 15))
    if not skin.any() or not old.any():
        return img
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ring = cv2.dilate(old.astype(np.uint8), _disk(TRIM_RING_FRAC * max(h, w))) > 0
    trim = ring & inside & skin & (lum < TRIM_DARK_RATIO * float(np.median(lum[skin])))
    if not trim.any():
        return img
    trim = cv2.dilate(trim.astype(np.uint8), _disk(0.002 * max(h, w)))
    return cv2.inpaint(img, trim, max(3, int(0.004 * max(h, w))), cv2.INPAINT_TELEA)


def catvton_jumpsuit_mask(seg: np.ndarray, synth_mask: np.ndarray, pose_landmarks, w: int, h: int,
                          long_sleeve: bool = False, sleeve: str = None, hem_y: float = None,
                          leg_flare: float = 0.0) -> np.ndarray:
    """Tulum: üst gövde (üst giyim maskesi) + iki bacak (pantolon maskesi, paça boyu `hem_y`).
    Elbise maskesi tulumu etek gibi çiziyordu."""
    lm = pose_landmarks.landmark
    hip_y = 0.5 * (lm[23].y + lm[24].y) * h
    synth = synth_mask > 127
    top_synth = synth.copy()
    top_synth[int(hip_y):] = False
    top = _body_garment_mask(seg, top_synth, pose_landmarks, w, h, long_sleeve or sleeve == "long",
                             sleeveless=(sleeve == "none"))
    # alt kısım: kullanıcının kendi bacakları (eski alt giyim / çıplak bacak) bolluk payıyla — yerel (elbise gibi
    # tek blok) silüet bacak arasını doldurup etek çizdiriyordu
    torso_h = max(hip_y - min(lm[11].y, lm[12].y) * h, 60.0)
    legs = np.isin(seg, (5, 6, 8, 12, 13, UPPER, DRESS))
    legs[: int(max(0, hip_y - 0.25 * torso_h))] = False
    bottom = cv2.dilate(legs.astype(np.uint8), _disk(0.03 * torso_h)) > 0
    bottom = flare_legs(bottom, pose_landmarks, w, h, leg_flare, hem_y)
    if hem_y is not None:
        bottom[int(max(0, hem_y)) + 1:] = False
    return (top | bottom) & ~np.isin(seg, ARMS + (HAIR, 9, 10)) | (top & np.isin(seg, ARMS))


def resolve_sleeve(product_name: str, size_table=None, size: str = "M", anchors=None):
    """Kol türü: ürün tablosu (kol uzunluğu) → mankenli ürün fotoğrafı (SegFormer kol kaplama) → ürün adı.
    'none' | 'short' | 'long' | None (bilinmiyor: kısa kol gibi davranılır)."""
    row = _table_row(size_table, size) or {}
    if row.get("Kol uzunluğu"):
        return "long" if float(row["Kol uzunluğu"]) >= LONG_SLEEVE_MIN_CM else "short"
    if (anchors or {}).get("sleeve") in ("none", "short", "long"):
        return anchors["sleeve"]
    n = (product_name or "").lower()
    if "kolsuz" in n or "askılı" in n:
        return "none"
    return "long" if is_long_sleeve(product_name) else None


WIDE_LEG_WORDS = (("palazzo", 0.30), ("geniş paça", 0.25), ("genis paca", 0.25), ("wide leg", 0.25),
                  ("bol paça", 0.20), ("ispanyol", 0.18), ("flare", 0.18), ("bootcut", 0.10), ("boot cut", 0.10))


def leg_flare_of(product_name: str) -> float:
    """Paça açılması (gövde boyuna oran; paça hizasında her bacağın dışına eklenen genişlik), ürün adından."""
    n = tr_lower(product_name)
    return max([f for word, f in WIDE_LEG_WORDS if word in n], default=0.0)


def tr_lower(text: str) -> str:
    """Türkçe küçük harf ('İ'.lower() Python'da 'i̇' olur, 'I' → 'ı' olmalı)."""
    return (text or "").replace("İ", "i").replace("I", "ı").lower()


def flare_legs(legs: np.ndarray, pose_landmarks, w: int, h: int, flare_frac: float,
               hem_y: float = None) -> np.ndarray:
    """Her bacağın DIŞ kenarını ağdan paçaya doğru doğrusal açar (geniş paça). İç kenarlar (bacak arası)
    değişmez: maske etek gibi birleşmez. Satır bazlı vektörel (piksel döngüsü yok)."""
    if flare_frac <= 0 or not legs.any():
        return legs
    lm = pose_landmarks.landmark
    hip = np.array((0.5 * (lm[23].x + lm[24].x) * w, 0.5 * (lm[23].y + lm[24].y) * h))
    ank = np.array((0.5 * (lm[27].x + lm[28].x) * w, 0.5 * (lm[27].y + lm[28].y) * h))
    sh_y = min(lm[11].y, lm[12].y) * h
    torso_h = max(hip[1] - sh_y, 60.0)
    crotch = hip[1] + 0.15 * torso_h
    rows_any = np.flatnonzero(legs.any(axis=1))
    bottom = float(hem_y) if hem_y is not None else float(rows_any[-1])
    ys = np.arange(h, dtype=np.float32)
    t = np.clip((ys - crotch) / max(bottom - crotch, 1.0), 0.0, 1.0)
    add = flare_frac * torso_h * t
    mid = hip[0] + (ank[0] - hip[0]) * np.clip((ys - hip[1]) / max(ank[1] - hip[1], 1.0), 0, 1)
    xs = np.arange(w, dtype=np.float32)[None, :]
    out = legs.copy()
    for side in (0, 1):   # iki bacak döngüsü
        part = legs & ((xs < mid[:, None]) if side == 0 else (xs >= mid[:, None]))
        has = part.any(axis=1)
        lo = np.argmax(part, axis=1).astype(np.float32)
        hi = (w - 1 - np.argmax(part[:, ::-1], axis=1)).astype(np.float32)
        if side == 0:
            new = (xs >= (lo - add)[:, None]) & (xs <= hi[:, None])
        else:
            new = (xs >= lo[:, None]) & (xs <= (hi + add)[:, None])
        new &= (has & (ys > crotch))[:, None]
        out |= new
    return out


# Render sonrası doluluk denetimi: CatVTON maskeyi her zaman doldurmuyor (elbiseyi baldırda bitirip altına tayt
# çizebiliyor). Sonuç SegFormer'la etiketlenir; kıyafetin bittiği satır maskenin altından belirgin yukarıdaysa
# başka tohumla yeniden çizilir. Renkten bağımsız (koyu kahve elbise / siyah tayt ayrılır).
FILL_LABELS = {"upper_body": (UPPER, DRESS), "full_body": (DRESS, UPPER, 5), "jumpsuit": (DRESS, UPPER, 5, 6),
               "lower_body_skirt": (5, DRESS), "lower_body": (6, 5)}
FILL_ROW_MIN = 0.5        # satırın kıyafet sayılması için maske içi kıyafet oranı
SHORTFALL_MAX = 0.08      # maske boyunun bu kadarından fazlası boş kaldıysa yeniden çiz
ROW_MIN_WIDTH = 0.25      # yalnız bilekler/el kalan dar satırlar (uzun kol ucu) etek ucu sayılmaz


def garment_shortfall(render_seg: np.ndarray, region: np.ndarray, kind: str) -> float:
    """Kıyafetin maskenin altına ulaşamayan kısmı (maske boyuna oran; 0 = tam dolu). Kol/el pikselleri sayılmaz;
    en geniş satırın %25'inden dar satırlar (yalnız kol ucu/bilek) yok sayılır."""
    m = (region > 0) if region.dtype != bool else region
    m = m & ~np.isin(render_seg, (14, 15))
    rows = np.flatnonzero(m.sum(axis=1) >= ROW_MIN_WIDTH * max(1, int(m.sum(axis=1).max())))
    if rows.size < 2:
        return 0.0
    n = m.sum(axis=1).astype(np.float32)
    g = (m & np.isin(render_seg, FILL_LABELS.get(kind, (UPPER, DRESS)))).sum(axis=1)
    full = np.flatnonzero((g >= FILL_ROW_MIN * np.maximum(n, 1)) & (n > 0))
    if full.size == 0:
        return 1.0
    return float(max(0, rows[-1] - full[-1]) / max(1, rows[-1] - rows[0]))


HAND_GAP_MAX_FRAC = 0.0004   # görüntü alanına oran: parmak arası boşluk; daha büyük ten dışı el parçası korunur


def absorb_hand_gaps(mask: np.ndarray, seg: np.ndarray, user_bgr: np.ndarray) -> np.ndarray:
    """SegFormer parmak arası boşluğu da el (14/15) etiketliyor; el maske dışında kalınca arkasındaki eski kıyafet
    (siyah tayt) yeni kıyafetin üstünde leke olarak görünüyordu. El etiketli, ten olmayan, maskeye bitişik KÜÇÜK
    parçalar maskeye katılır."""
    from .nodes.segmentation import skin_like

    h, w = seg.shape[:2]
    m = mask > 0 if mask.dtype != bool else mask
    near = cv2.dilate(m.astype(np.uint8), _disk(0.01 * max(h, w))) > 0
    gap = (np.isin(seg, ARMS) & ~skin_like(user_bgr)).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(gap, connectivity=8)
    if n <= 1:
        return m
    touching = np.zeros(n, bool)
    touching[np.unique(cc[near & (cc > 0)])] = True
    ok = touching & (st[:, cv2.CC_STAT_AREA] <= HAND_GAP_MAX_FRAC * h * w)
    ok[0] = False
    return m | ok[cc]
