import re
import json
import html as htmllib
import os
import cv2
import numpy as np
import mediapipe as mp
import requests
import time
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service


def _yerel_chromedriver_servisi():
    """selenium-manager ağda takılabildiği için cache'teki chromedriver'ı doğrudan kullanır."""
    import glob
    adaylar = glob.glob(os.path.expanduser(r"~/.cache/selenium/chromedriver/*/*/chromedriver*"))
    if not adaylar:
        return None
    def _ver(p):
        try:
            return tuple(int(x) for x in os.path.basename(os.path.dirname(p)).split("."))
        except ValueError:
            return (0,)
    return Service(executable_path=max(adaylar, key=_ver))

import sys

# Windows PowerShell üzerinde Emoji (Unicode) hatalarını kalıcı olarak çözen kod
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8')

import logging

logging.getLogger('selenium.webdriver.common.service').setLevel(logging.FATAL)


# ============================================================================
# 1. BÖLÜM: OTONOM CHROME SCRAPER (SNIPER MODU)
# ============================================================================

from ..paths import BEDEN_TABLOSU_JSON


HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/158.0 Safari/537.36", "Accept-Language": "tr-TR,tr;q=0.9"}
DESC_WAIT_S = 10.0       # görünmez tarayıcıda açıklamanın (manken ölçüsü) yüklenmesi için en fazla bekleme
IMAGE_WORKERS = 4        # statik CDN (cdn.dsmcdn.com), ana siteye istek değil
_MANKEN_RE = re.compile(r"(?i)(manken|mankenin|modelin|model\s*(?:ölçü|bilgi|boy|beden))")


class TrendyolOtonomScraper:
    """Trendyol / Trendyol Milla ürün kazıyıcısı (DeFacto kazıyıcısıyla aynı düzen).

    1. Hızlı yol (~0,3 sn, tarayıcısız): sayfa HTML'i düz HTTP ile alınır; ürün adı, görseller (SEO ld+json),
       özellikler (Kalıp, Materyal, Model Boyu / Model Bedeni) ve cinsiyet buradan okunur.
    2. Yedek yol: manken ölçüsü HTML'de yoksa görünmez (headless) Chrome sayfayı açar ve açıklama yüklenene
       kadar en fazla DESC_WAIT_S saniye bekler. Görünür pencere açılmaz (istenirse VTON_VISIBLE=1).
    Erişim engellenirse (captcha / 403) durur; aşmaya çalışmaz.
    """

    def __init__(self, headless: bool = True):
        self.headless = headless and not os.environ.get("VTON_VISIBLE")
        self._driver = None
        self._http = requests.Session()
        self._http.headers.update(HTTP_HEADERS)
        self.last_product: dict = {}   # ad, marka, özellikler, manken bedeni (arayüz / ölçü kaynağı için)

    @property
    def driver(self):
        """Görünmez Chrome yalnız gerektiğinde açılır (DeFactoScraper.driver ile aynı ayarlar)."""
        if self._driver is None:
            from selenium.common.exceptions import SessionNotCreatedException

            opts = Options()
            opts.page_load_strategy = "eager"
            if self.headless:
                opts.add_argument("--headless=new")
            for arg in ("--window-size=1366,2000", "--lang=tr-TR", "--no-sandbox", "--disable-dev-shm-usage",
                        f"--user-agent={HTTP_HEADERS['User-Agent']}"):
                opts.add_argument(arg)
            for binary in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"):
                if os.path.exists(binary):   # Colab / Linux
                    opts.binary_location = binary
                    break
            servis = _yerel_chromedriver_servisi()
            try:
                self._driver = webdriver.Chrome(options=opts, service=servis) if servis else webdriver.Chrome(options=opts)
            except SessionNotCreatedException:
                print("[Trendyol] chromedriver sürümü Chrome ile uyuşmuyor — uygun sürüm indiriliyor")
                self._driver = webdriver.Chrome(options=opts)
            self._driver.set_page_load_timeout(45)
        return self._driver

    def kapat(self):
        if self._driver is not None:
            try:
                self._driver.quit()
            except Exception:
                pass
            finally:
                self._driver = None

    def extract_measurements(self, text):
        olcumler = {}

        # Çok daha esnek ve güçlü Keskin Nişancı Regex
        patterns = {
            'manken_boy': r'Boy(?:uzunluğu)?[\s:]*(\d[.,]\d{2}|\d{3})\s*(?:cm)?',
            'manken_kilo': r'Kilo[\s:]*(\d{2,3})\s*(?:kg)?',
            'manken_gogus': r'Göğüs[\s:]*(\d{2,3})\s*(?:cm)?',
            'manken_bel': r'Bel[\s:]*(\d{2,3})\s*(?:cm)?',
            'manken_kalca': r'Kalça[\s:]*(\d{2,3})\s*(?:cm)?',
            'urun_on_boy': r'[ÖoO]n\s*Boyu?[\s:]*(\d{2,3}(?:[.,]\d+)?)\s*(?:cm)?',
            'manken_ic_bacak': r'İç\s*Bacak[\s:]*(\d{2,3}(?:[.,]\d+)?)\s*(?:cm)?'
        }

        validasyon = {
            'manken_boy': (140.0, 205.0),
            'manken_kilo': (30.0, 150.0),
            'manken_gogus': (60.0, 135.0),
            'manken_bel': (50.0, 115.0),
            'manken_kalca': (70.0, 145.0),
            'urun_on_boy': (25.0, 160.0),
            'manken_ic_bacak': (50.0, 110.0)
        }

        # Sadece "Manken / Model" bağlamındaki metni tara. Aksi halde müşteri
        # yorumlarındaki "Boy 158 cm Kilo 45 kg" gibi veriler manken ölçüsü sanılıyor.
        baglam_regex = r'(manken|mankenin|modelin|model\s*(?:ölçü|bilgi|üzerinde|boy))'
        pencereler = [text[m.start(): m.start() + 250]
                      for m in re.finditer(baglam_regex, text, re.IGNORECASE)]
        if not pencereler:
            return olcumler
        text = " \n ".join(pencereler)

        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                val_str = match.group(1).replace(',', '.')
                try:
                    val = float(val_str)
                    # "1.89" gibi metre cinsinden girildiyse cm'ye çevir
                    if key == 'manken_boy' and val < 3.0:
                        val *= 100
                    
                    if validasyon[key][0] <= val <= validasyon[key][1]:
                        olcumler[key] = val
                except ValueError:
                    continue
        return olcumler

    def _kategori_ve_marka_belirle(self, url, tam_metin):
        marka = "bilinmeyen_marka"
        if "trendyolmilla" in url.lower():
            marka = "trendyolmilla"
        
        url_lower = url.lower()
        
        # Demografi (Yaş ve Cinsiyet) Tespiti
        demografi = "kadin" # Varsayılan
        if "erkek-cocuk" in url_lower or "kiz-cocuk" in url_lower or "-cocuk-" in url_lower or "çocuk" in url_lower:
            demografi = "cocuk"
        elif "-bebek-" in url_lower or "bebek" in url_lower:
            demografi = "bebek"
        elif "erkek" in url_lower and "kadin" not in url_lower:
            demografi = "erkek"
            
        kategori = "diger"
        if any(k in url_lower for k in ["t-shirt", "tshirt", "elbise", "bluz", "sweatshirt", "gomlek", "gömlek", "kazak"]):
            kategori = "ust_giyim"
        elif any(k in url_lower for k in ["pantolon", "jean", "etek", "sort", "şort", "esofman"]):
            kategori = "alt_giyim"
            
        return marka, kategori, demografi

    def _sayfadan_beden_tablosu_ogren(self):
        try:
            # 1. Beden tablosu butonunu bul ve tıkla
            butonlar = self.driver.find_elements(By.XPATH, "//*[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZÖÇŞİĞÜ', 'abcdefghijklmnopqrstuvwxyzöçşiğü'), 'beden tablosu') or contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZÖÇŞİĞÜ', 'abcdefghijklmnopqrstuvwxyzöçşiğü'), 'ölçü tablosu')]")
            tiklandi = False
            for btn in butonlar:
                if btn.is_displayed():
                    self.driver.execute_script("arguments[0].click();", btn)
                    tiklandi = True
                    time.sleep(2)
                    break
            
            if not tiklandi:
                return None
                
            # 2. Modal içerisindeki tabloyu veya grid'i bul
            modal_text = ""
            modallar = self.driver.find_elements(By.CSS_SELECTOR, "[class*='modal'], [class*='popup'], [class*='size'], [role='dialog']")
            for modal in modallar:
                if modal.is_displayed() and "Göğüs" in modal.text:
                    modal_text = modal.text
                    break
                    
            if not modal_text:
                return None
                
            # 3. Metni Satır Satır Analiz Et (Dinamik Regex)
            lines = modal_text.split('\n')
            yeni_tablo = {
                "sutunlar": ["Beden", "Göğüs (cm)", "Bel (cm)", "Basen (cm)"],
                "veriler": []
            }
            
            for line in lines:
                araliklar = re.findall(r'(\d+)\s*-\s*(\d+)', line)
                if len(araliklar) >= 3: 
                    kelimeler = line.split()
                    beden_isim = kelimeler[0]
                    if len(kelimeler) > 1 and kelimeler[1].isdigit():
                        beden_isim += f"/{kelimeler[1]}"
                        
                    yeni_tablo["veriler"].append({
                        "beden": beden_isim,
                        "gogus": [int(araliklar[0][0]), int(araliklar[0][1])],
                        "bel": [int(araliklar[1][0]), int(araliklar[1][1])],
                        "basen": [int(araliklar[2][0]), int(araliklar[2][1])]
                    })
                    
            if len(yeni_tablo["veriler"]) > 0:
                try:
                    close_btns = self.driver.find_elements(By.CSS_SELECTOR, "[class*='close']")
                    for cb in close_btns:
                        if cb.is_displayed():
                            self.driver.execute_script("arguments[0].click();", cb)
                            break
                except: pass
                return yeni_tablo
                
            return None
        except Exception as e:
            print(f"[ERROR] Sayfadan tablo öğrenme hatası: {e}")
            return None

    def extract_beden_tablosu(self, tam_metin, url):
        """JSON'da varsa getirir, yoksa sayfadan öğrenip JSON'a kaydeder."""
        marka, kategori, demografi = self._kategori_ve_marka_belirle(url, tam_metin)
        
        try:
            with open(BEDEN_TABLOSU_JSON, "r", encoding="utf-8") as f:
                tablolar = json.load(f)
        except Exception:
            tablolar = {}
        
        mevcut_tablo = tablolar.get(marka, {}).get(demografi, {}).get(kategori, {}).get("tablo")
        if mevcut_tablo:
            return mevcut_tablo
            
        if self._driver is None:   # tablo için ayrıca tarayıcı açılmaz (Trendyol tablosu çoğunlukla görsel)
            print(f"[INFO] {marka} - {demografi} - {kategori} için kayıtlı beden tablosu yok.")
            return None
        print(f"[WARN] {marka} - {demografi} - {kategori} için beden tablosu JSON'da yok. Sayfadan öğreniliyor...")
        yeni_tablo = self._sayfadan_beden_tablosu_ogren()
        
        if yeni_tablo:
            if marka not in tablolar:
                tablolar[marka] = {}
            if demografi not in tablolar[marka]:
                tablolar[marka][demografi] = {}
            if kategori not in tablolar[marka][demografi]:
                tablolar[marka][demografi][kategori] = {}
            
            tablolar[marka][demografi][kategori]["tablo"] = yeni_tablo
            
            try:
                with open(BEDEN_TABLOSU_JSON, "w", encoding="utf-8") as f:
                    json.dump(tablolar, f, ensure_ascii=False, indent=4)
                print(f"[OK] Yeni beden tablosu başarıyla öğrenildi ve JSON'a kaydedildi! ({marka}/{demografi}/{kategori})")
            except Exception as e:
                print(f"[ERROR] JSON'a yazma hatası: {e}")
                
            return yeni_tablo
            
        return None

    # --- hızlı yol: düz HTTP ---
    def _fetch_html(self, url):
        try:
            r = self._http.get(url, timeout=20)
        except requests.RequestException as e:
            print(f"[Trendyol] Sayfa alınamadı: {e}")
            return None
        low = r.text[:20000].lower()
        if r.status_code != 200 or "captcha" in low or "access denied" in low:
            print(f"[Trendyol] Sayfa erişimi engellendi ya da başarısız (HTTP {r.status_code}); aşılmaya çalışılmaz.")
            return None
        return r.text

    @staticmethod
    def _ld_product(html):
        for m in re.finditer(r'<script type="application/ld\+json"[^>]*>(.*?)</script>', html, re.S):
            try:
                d = json.loads(m.group(1))
            except ValueError:
                continue
            for item in (d if isinstance(d, list) else [d]):
                if isinstance(item, dict) and item.get("@type") == "Product":
                    return item
        return {}

    @staticmethod
    def _ld_images(product):
        img = product.get("image")
        urls = []
        if isinstance(img, dict):
            img = img.get("contentUrl") or img.get("url")
        for x in (img if isinstance(img, list) else [img]):
            u = x.get("url") if isinstance(x, dict) else x
            if u and str(u).startswith("http") and u not in urls:
                urls.append(re.sub(r"mnresize/\d+/\d+", "mnresize/1200/1800", u))
        return urls

    @staticmethod
    def _ld_attributes(product):
        out = {}
        for p in product.get("additionalProperty") or []:
            if isinstance(p, dict) and p.get("name"):
                out[str(p["name"]).strip()] = str(p.get("unitText") or p.get("value") or "").strip()
        return out

    @staticmethod
    def _attr_measurements(attrs):
        """'Model Boyu' = '1.76' / '176 cm' → manken_boy; 'Model Bedeni' → beden etiketi."""
        olc = {}
        for k, v in attrs.items():
            kl = k.lower()
            if "model" in kl and "boy" in kl:
                m = re.search(r"(\d[.,]\d{2}|\d{3})", v)
                if m:
                    val = float(m.group(1).replace(",", "."))
                    val = val * 100 if val < 3 else val
                    if 140 <= val <= 205:
                        olc["manken_boy"] = val
        return olc

    # --- yedek yol: görünmez tarayıcıda açıklama ---
    def _page_text_headless(self, url):
        try:
            try:
                self.driver.get(url)
            except Exception:   # yavaş alt kaynak: DOM hazır olabilir
                pass
            deadline = time.monotonic() + DESC_WAIT_S
            scrolled = False
            text = ""
            while time.monotonic() < deadline:
                text = self.driver.execute_script("return document.body ? document.body.innerText : '';") or ""
                if _MANKEN_RE.search(text):
                    break
                if not scrolled and time.monotonic() > deadline - DESC_WAIT_S / 2:
                    self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight * 0.6);")
                    scrolled = True
                time.sleep(0.5)
            return text
        except Exception as e:
            print(f"[Trendyol] Görünmez tarayıcı hatası: {e}")
            return ""

    def scrape(self, url):
        """Dönüş (eski arayüzle aynı): (manken ölçüleri, görsel URL'leri, beden tablosu, demografi)."""
        t0 = time.time()
        print(f"\n[WEB] [Trendyol] Ürün sayfası okunuyor: {url}")
        html = self._fetch_html(url) or ""
        product = self._ld_product(html) if html else {}
        attrs = self._ld_attributes(product)
        gorseller = self._ld_images(product)
        text = htmllib.unescape(re.sub(r"<[^>]+>", " ", html)) if html else ""
        olcumler = {**self.extract_measurements(text), **self._attr_measurements(attrs)}
        kaynak = "HTTP"

        if not any(k in olcumler for k in ("manken_gogus", "manken_bel", "manken_kalca")):
            page = self._page_text_headless(url)
            if page:
                kaynak = "HTTP + görünmez tarayıcı"
                olcumler = {**self.extract_measurements(page), **olcumler}
                text = text + "\n" + page
            if not gorseller and self._driver is not None:
                try:
                    srcs = self._driver.execute_script(
                        "return Array.from(document.images).map(i => i.currentSrc || i.src)"
                        ".filter(s => s && s.includes('cdn.dsmcdn.com') && s.includes('/prod/'));") or []
                    for s in srcs:
                        s = re.sub(r"mnresize/\d+/\d+", "mnresize/1200/1800", s)
                        if s not in gorseller:
                            gorseller.append(s)
                    gorseller = gorseller[:8]
                except Exception:
                    pass

        gender = ((product.get("audience") or {}).get("suggestedGender") or "").lower()
        marka, _, demografi = self._kategori_ve_marka_belirle(url, text)
        if gender in ("female", "male") and demografi not in ("cocuk", "bebek"):
            demografi = "kadin" if gender == "female" else "erkek"
        model_bedeni = next((v for k, v in attrs.items() if "model" in k.lower() and "beden" in k.lower()), None)
        self.last_product = {"product_name": product.get("name"), "brand": (product.get("brand") or {}).get("name"),
                             "attributes": attrs, "worn_size_raw": model_bedeni, "fit_raw": attrs.get("Kalıp"),
                             "material": attrs.get("Materyal Bileşeni") or attrs.get("Materyal")}
        beden_tablosu = self.extract_beden_tablosu(text, url)
        print(f"[Trendyol] {len(gorseller)} görsel, manken ölçüsü: {olcumler or 'yok'} "
              f"({kaynak}, {time.time() - t0:.1f} sn)")
        return olcumler, gorseller, beden_tablosu, demografi

    def gorsel_indir(self, img_url):
        """Statik CDN'den görsel (tarayıcı açılmaz). Başarısızsa iki kez daha dener."""
        for attempt in range(3):
            try:
                res = self._http.get(img_url, timeout=15)
                if res.status_code == 200:
                    img = cv2.imdecode(np.frombuffer(res.content, np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        return img
            except requests.RequestException as e:
                print(f"[WARN] (Deneme {attempt + 1}) görsel indirilemedi: {e}")
            time.sleep(0.5 * (attempt + 1))
        return None

    def gorselleri_indir(self, urls):
        """Görselleri paralel indirir (sıra korunur)."""
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=IMAGE_WORKERS) as pool:
            return list(pool.map(self.gorsel_indir, urls))


# ============================================================================
# 2. BÖLÜM: MEDIAPIPE KALİBRATÖRÜ (KADEME 1: GERÇEK VERİ, KADEME 2: OMUZ/GÖZ)
# ============================================================================

