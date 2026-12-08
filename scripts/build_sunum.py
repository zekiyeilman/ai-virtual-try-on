"""out/sunum/: hocaya gösterilecek en iyi HD sonuçlar + beden karşılaştırması + ısı haritaları + index.html."""
import os, shutil
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = os.path.join(ROOT, "out", "kabin_test")
OUT = os.path.join(ROOT, "out", "sunum")
os.makedirs(OUT, exist_ok=True)

SEL = [  # (kategori, id, kısa ad)
    ("Üst giyim", "3420726", "Nakışlı fitted tişört"),
    ("Üst giyim", "trendyol_839830316", "Baskılı oversize tişört (Trendyol)"),
    ("Üst giyim", "koton_4157796", "Oversize tişört (Koton)"),
    ("Üst giyim", "3506498", "Manşetli klasik yaka gömlek"),
    ("Üst giyim", "3464206", "Basic sweatshirt"),
    ("Üst giyim", "3423730", "V yaka viskon bluz"),
    ("Üst giyim", "3295667", "Uzun kollu üst"),
    ("Üst giyim", "3525367", "Fermuarlı kısa hırka"),
    ("Alt giyim", "3213387", "Skinny yüksek bel jean"),
    ("Alt giyim", "3511187", "Crop flare jean"),
    ("Alt giyim", "3340762", "Wide leg jean"),
    ("Alt giyim", "3212501", "Gri jean"),
    ("Alt giyim", "3370115", "Mom fit yüksek bel jean"),
    ("Alt giyim", "3483236", "A kesim dantelli midi etek"),
    ("Alt giyim", "3510195", "A kesim midi etek"),
    ("Alt giyim", "3511371", "Pileli maxi etek"),
    ("Alt giyim", "3440993", "Modal mini etek (tayt yerine çıplak bacak)"),
    ("Alt giyim", "3374174", "Katlamalı paça jean şort (çıplak bacak)"),
    ("Alt giyim", "3489849", "Keten karışımlı şort (çıplak bacak)"),
    ("Elbise / tulum", "3517702", "Poplin midi elbise"),
    ("Elbise / tulum", "3488608", "Bodycon maxi elbise"),
    ("Elbise / tulum", "3531912", "Kısa kollu kloş elbise"),
    ("Elbise / tulum", "3494968", "Uzun kollu poplin maxi elbise"),
    ("Elbise / tulum", "3528612", "Uzun kollu midi elbise"),
    ("Elbise / tulum", "3334505", "Boyundan bağlamalı geniş paça tulum"),
    ("Elbise / tulum", "3405085", "Modal tulum"),
]


def font(sz):
    for f in ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, sz)
    return ImageFont.load_default()


def label(img_bgr, text, sz=34):
    im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, sz + 16], fill=(20, 20, 20))
    d.text((12, 6), text, font=font(sz), fill=(255, 255, 255))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


items = []
for i, (cat, pid, name) in enumerate(SEL, 1):
    src = os.path.join(K, f"{pid}_u1_M.jpg")
    if not os.path.exists(src):
        print("yok", pid); continue
    fn = f"{i:02d}_{pid}.jpg"
    shutil.copy(src, os.path.join(OUT, fn))
    items.append((cat, pid, name, fn))

# beden karşılaştırması: aynı ürün XS / M / XXL (ön görünüm)
tiles = []
for sz in ("XS", "M", "XXL"):
    p = os.path.join(K, f"koton_4157796_u1_{sz}.jpg")
    a = cv2.imread(p)
    if a is None:
        continue
    h, w = a.shape[:2]
    tile = a[h // 2:, : w // 3]
    tiles.append(label(tile, f"Beden {sz}"))
if tiles:
    H = min(t.shape[0] for t in tiles)
    cv2.imwrite(os.path.join(OUT, "beden_karsilastirma_XS_M_XXL.jpg"), np.hstack([t[:H] for t in tiles]),
                [cv2.IMWRITE_JPEG_QUALITY, 92])

# ısı haritaları (güncel kodla üretilmiş)
heat = []
HEAT = (  # açıklamalar ısı haritası görselindeki değerlerden (2026-12-05 kontrolü)
    ("3420726", "Fitted tişört — seçilen M: göğüs 20 cm dar (kırmızı) → önerilen L"),
    ("3517702", "Poplin midi elbise — seçilen M: göğüs/bel rahat (sarı-yeşil) → önerilen M"),
    ("3511371", "Pileli maxi etek — seçilen M: bel 5,5 cm bol → önerilen XS"),
    ("3334505", "Geniş paça tulum (oversize) — seçilen M: tasarım bolluğu (yeşil) → önerilen M"),
    ("3213387", "Skinny jean — kalça −11 cm 'saran' (mankende kanıtlı esneme); M mankendekinden bol → önerilen XS"),
    ("3464284", "Lastikli bel jogger — bel +6 cm belde toplanır (düşme uyarısı yok) → önerilen XS"),
)
for pid, nm in HEAT:
    p = os.path.join(K, f"{pid}_u1_M_files", "temp_result_on_heatmap.jpg")
    if os.path.exists(p):
        fn = f"isi_haritasi_{pid}.jpg"
        shutil.copy(p, os.path.join(OUT, fn))
        heat.append((nm, fn))

html = ["<!doctype html><html lang='tr'><head><meta charset='utf-8'><title>VTON HD Sonuçları</title>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<style>body{font-family:system-ui,Segoe UI,sans-serif;margin:0;padding:24px;background:#f6f5f2;color:#1d1d1d}"
        "h1{margin:0 0 4px}h2{margin:36px 0 12px;border-bottom:2px solid #ddd;padding-bottom:6px}"
        ".card{background:#fff;border-radius:10px;padding:12px;margin:14px 0;box-shadow:0 1px 3px #0002}"
        ".card img{width:100%;height:auto;border-radius:6px}.cap{font-weight:600;margin:4px 0 8px}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}"
        "p.note{color:#555;max-width:900px}</style></head><body>",
        "<h1>Beden ve Kalıp Duyarlı Sanal Kabin — HD Sonuçlar</h1>",
        "<p class='note'>Her kartın üst satırı e-ticaret ürün fotoğrafları, alt satırı aynı kullanıcı üzerinde ön / arka / yan "
        "giydirme sonucudur (beden M). HD render: CatVTON (Kaggle T4), maskeler beden/kalıp/ölçü tablosuna göre "
        "sistemimizce üretilir.</p>"]
if tiles:
    html += ["<h2>Beden farkı: aynı ürün XS / M / XXL</h2><div class='card'>",
             "<img src='beden_karsilastirma_XS_M_XXL.jpg' alt='Beden karşılaştırması'></div>"]
cur = None
for cat, pid, name, fn in items:
    if cat != cur:
        if cur is not None:
            html.append("</div>")
        html.append(f"<h2>{cat}</h2><div>")
        cur = cat
    html.append(f"<div class='card'><div class='cap'>{name}</div><img loading='lazy' src='{fn}' alt='{name}'></div>")
html.append("</div>")
if heat:
    html.append("<h2>Biyomekanik uyum / ısı haritası</h2><div class='grid'>")
    for nm, fn in heat:
        html.append(f"<div class='card'><div class='cap'>{nm}</div><img loading='lazy' src='{fn}' alt='{nm}'></div>")
    html.append("</div>")
html.append("</body></html>")
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write("\n".join(html))
print(len(items), "ürün,", len(tiles), "beden,", len(heat), "ısı haritası ->", OUT)
