"""Ürün adları: kazınan adlardaki noktasız-ı bozulmalarını onarır ("Slım Fıt" → "Slim Fit"); seçili ürünlere kısa ad."""
from __future__ import annotations

import re

# Örnek gardırobun (kabin_test sonuçları) kısa adları — ürün adından türetildi
CURATED = {
    "3420726": "Nakışlı Fitted Tişört",
    "koton_4157796": "Oversize Basic Tişört",
    "koton_4158518": "Taşlı Regular Tişört",
    "3506498": "Manşetli Klasik Yaka Gömlek",
    "3462303": "Cepli Gömlek Ceket",
    "3260906": "Slim Fit Kazak",
    "3295667": "Basic Triko Kazak",
    "3211319": "Desenli Uzun Kollu Bluz",
    "3332094": "Fitted Dokulu Gömlek",
    "3363186": "Oversize Uzun Kollu Gömlek",
    "3458245": "Kalın Kumaş Sweatshirt",
    "3477756": "Fermuarlı Modal Sweatshirt",
    "3213387": "Skinny Yüksek Bel Jean",
    "3511187": "Crop Flare Jean",
    "3340762": "Crop Wide Leg Jean",
    "3212501": "Comfort Mom Jean",
    "3370115": "Mom Fit Jean",
    "3439647": "Regular Fit Pantolon",
    "3483236": "A Kesim Dantelli Midi Etek",
    "3510195": "A Kesim Midi Etek",
    "3440993": "Modal Mini Etek",
    "3106207": "Slim Fit Şort",
    "3106595": "Oversize Sporcu Şort",
    "3489849": "Keten Karışımlı Şort",
    "3517702": "Poplin Midi Elbise",
    "3488608": "Bodycon Maxi Elbise",
    "3528612": "Polo Yaka Maxi Elbise",
    "3526363": "A Kesim Midi Elbise",
    "3531232": "Çiçek Desenli Mini Elbise",
    "3334505": "Geniş Paça Tulum",
    "3405085": "Modal Tulum",
    "3484627": "Kolsuz Modal Mini Tulum",
}

_FIX = {
    "fıt": "fit", "fıtted": "fitted", "slım": "slim", "mıdı": "midi", "maxı": "maxi", "mını": "mini",
    "oversıze": "oversize", "skınny": "skinny", "dısney": "disney", "mıckey": "mickey", "mınnıe": "minnie",
    "denım": "denim", "basıc": "basic", "relaxed": "relaxed", "tıe": "tie", "dıe": "die", "lınen": "linen",
    "jıgger": "jigger", "jogger": "jogger", "wıde": "wide", "strıpe": "stripe", "prınt": "print",
    "regulär": "regular", "ultımate": "ultimate", "ıconic": "iconic", "lıne": "line", "vıntage": "vintage",
    "chıno": "chino", "polo": "polo", "cargo": "cargo", "carrot": "carrot", "straıght": "straight",
    "relax": "relax", "boyfrıend": "boyfriend", "paperbag": "paperbag", "ballon": "balon",
}
_WORD = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşüÂâÎîÛû]+")


def _fix_token(m: re.Match) -> str:
    w = m.group(0)
    low = w.replace("İ", "i").replace("I", "ı").lower()
    fixed = _FIX.get(low)
    if fixed is None:
        return w
    if w.isupper() and len(w) > 1:
        return fixed.upper()
    return fixed[:1].upper() + fixed[1:] if w[:1].isupper() else fixed


def clean_name(raw: str | None) -> str:
    s = re.sub(r"\s+", " ", str(raw or "")).strip()
    return _WORD.sub(_fix_token, s)


def display_name(product_id: str, raw: str | None) -> str:
    return CURATED.get(str(product_id)) or clean_name(raw) or "Ürün"


def slug_title(url: str) -> str:
    """Trendyol bağlantısı ürün adı içermez gibi durumlarda URL yolundan okunur bir ad üretir."""
    path = re.sub(r"[?#].*$", "", str(url)).rstrip("/").rsplit("/", 1)[-1]
    path = re.sub(r"-p-\d+$", "", path)
    words = [w for w in path.split("-") if w and not re.fullmatch(r"[a-z]*\d+[a-z0-9]*", w)]
    return " ".join(w.capitalize() for w in words[:9]) or "Bağlantıdan ürün"
