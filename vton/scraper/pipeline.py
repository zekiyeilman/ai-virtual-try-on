import re
import json
import os
import cv2
import numpy as np
import mediapipe as mp
import requests
import time
import subprocess
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By

import sys
from typing import Dict, List, Optional, Tuple

# Windows PowerShell üzerinde Emoji (Unicode) hatalarını kalıcı olarak çözen kod
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8')

import logging

logging.getLogger('selenium.webdriver.common.service').setLevel(logging.FATAL)


# ============================================================================
# 1. BÖLÜM: OTONOM CHROME SCRAPER (SNIPER MODU)
# ============================================================================

from .trendyol import TrendyolOtonomScraper
from .calibration import MediaPipeAdaptiveCalibrator
from .defacto import flat_quality_of, select_views
from .view_classifier import ViewResult, classify_view
from ..paths import goruntu, CALIBRATION_JSON

REF_PATH = goruntu("olcu_ref.jpg")
ON_PATH = goruntu("on.jpg")
ARKA_PATH = goruntu("arka.jpg")
YAN_PATH = goruntu("yan.jpg")

VIEW_TR = {"front": "ÖN", "back": "ARKA", "side": "YAN", "flat_lay": "DÜZ ZEMİN", "detail": "DETAY"}


def pick_tryon_views(classified: List[Tuple[int, ViewResult]],
                     flat_quality: Optional[Dict[int, float]] = None) -> Dict[str, int]:
    """Sınıflandırılmış görseller → {'olcu_ref', 'on', 'arka', 'yan'}: görsel indeksi.

    Yalnız GERÇEKTEN bulunan yönler döner (yan/arka fotoğrafı yoksa anahtar yok; uydurulmaz).
    Kıyafet kaynağı: düz zemin ön/arka varsa o (temiz), yoksa mankenli; ölçüm referansı hep mankenli ön."""
    if not classified:
        return {}
    sel = select_views(classified, flat_quality)
    out: Dict[str, int] = {}
    model_front = sel.get("on")
    out["olcu_ref"] = sel.get("olcu_ref", model_front if model_front is not None else classified[0][0])
    out["on"] = sel.get("duz_on", model_front if model_front is not None else out["olcu_ref"])
    if "duz_arka" in sel or "arka" in sel:
        out["arka"] = sel.get("duz_arka", sel.get("arka"))
    if "yan" in sel:
        out["yan"] = sel["yan"]
    return out


def vton_otonom_boru_hatti(urun_url):
    print("=" * 65)
    print("[START] VTON TAM OTONOM VERİ & GÖRSEL İŞLEME BORU HATTI")
    print("=" * 65)

    scraper = TrendyolOtonomScraper()

    try:
        ground_truth, gorseller, beden_tablosu, demografi = scraper.scrape(urun_url)

        print("\n--- [INFO] KAZINAN GROUND TRUTH BİLGİLERİ ---")
        print(f"Demografi Tespiti: {demografi.upper()}")
        if ground_truth:
            for k, v in ground_truth.items():
                print(f"[OK] {k.upper()}: {v} cm")
        else:
            print("[WARN] Ürün açıklamasında anatomik ölçü bulunamadı.")
            
        if beden_tablosu:
            print(f"\n--- 📊 STATİK BEDEN TABLOSU (Hedef: {demografi}) ---")
            print(f"{' | '.join(beden_tablosu['sutunlar'])}")
            for satir in beden_tablosu['veriler']:
                print(f"{satir['beden']:<7} | {satir['gogus'][0]}-{satir['gogus'][1]}       | {satir['bel'][0]}-{satir['bel'][1]}     | {satir['basen'][0]}-{satir['basen'][1]}")

        if not gorseller:
            print("[ERROR] Bu ürüne ait görsel bulunamadı.")
        else:
            print(f"\n[IMG] Sadece bu ürüne ait olan orjinal {len(gorseller)} adet görsel bulundu.")
            
            calibrator = MediaPipeAdaptiveCalibrator()

            # Yön seçimi DeFacto/Koton ile aynı sınıflandırıcıdan (classify_view + select_views): eski yaw eşiği
            # (|yaw|>40 → yan) gerçek arka fotoğrafları (yaw≈150-180) 'yan' sayıp atıyordu.
            print("[INFO] Görseller yönlerine göre sınıflandırılıyor (ön / arka / yan / düz zemin)...")
            indirilen = scraper.gorselleri_indir(gorseller[:8])   # ilk 8 görsel paralel indirilir
            classified = []
            for i, temp_img in enumerate(indirilen):
                if temp_img is None:
                    continue
                vr = classify_view(temp_img)
                classified.append((i, vr))
                print(f"  -> Görsel {i + 1}: {VIEW_TR.get(vr.view, vr.view)} (skor {vr.score:.0f}"
                      f"{', tam boy' if vr.full_body else ''})")
            chosen = pick_tryon_views(classified, flat_quality_of(indirilen, classified)) if classified else {}

            def _img(name):
                return indirilen[chosen[name]] if name in chosen else None

            manken_resmi_ref = _img("olcu_ref")
            manken_resmi_on = _img("on")
            en_uygun_gorsel_arka = _img("arka")
            en_uygun_gorsel_yan = _img("yan")
            print(f"[SUCCESS] Otonom Sınıflandırma Tamamlandı! Ön: görsel {chosen.get('on', -1) + 1} | "
                  f"Arka: {'görsel %d' % (chosen['arka'] + 1) if 'arka' in chosen else 'YOK'} | "
                  f"Yan: {'görsel %d' % (chosen['yan'] + 1) if 'yan' in chosen else 'YOK'}")

            for path, img, label in ((REF_PATH, manken_resmi_ref, "Ölçüm referansı"), (ON_PATH, manken_resmi_on, "ÖN"),
                                     (ARKA_PATH, en_uygun_gorsel_arka, "ARKA"), (YAN_PATH, en_uygun_gorsel_yan, "YAN")):
                if img is not None:
                    cv2.imwrite(path, img)
                    print(f"[SAVE] {label} görseli '{os.path.basename(path)}' olarak kaydedildi.")
                elif path in (ARKA_PATH, YAN_PATH) and os.path.exists(path):
                    os.remove(path)   # önceki ürünün arka/yan fotoğrafı bu ürüne karışmasın

            if manken_resmi_ref is not None:
                print("\n--- [CALC] MEDİAPİPE PERSPEKTİF & KALİBRASYON ANALİZİ ---")
                try:
                    analiz_sonucu = calibrator.process_image(manken_resmi_ref, ground_truth=ground_truth, demografi=demografi)
                    print(json.dumps(analiz_sonucu, indent=4, ensure_ascii=True))
                    
                    # Kalibrasyon verisini motor için kaydet
                    with open(CALIBRATION_JSON, "w", encoding="utf-8") as f:
                        json.dump(analiz_sonucu, f, indent=4, ensure_ascii=False)
                except Exception as e:
                    import traceback
                    print("MEDİAPİPE VEYA JSON CRASH:", e)
                    traceback.print_exc()

            # Yeni Eklenen: Arayüze veri döndürmek için
            return {
                "ground_truth": ground_truth,
                "beden_tablosu": beden_tablosu,
                "demografi": demografi,
                "ref_image_path": REF_PATH if manken_resmi_ref is not None else None,
                "on_image_path": ON_PATH if manken_resmi_on is not None else None,
                "arka_image_path": ARKA_PATH if en_uygun_gorsel_arka is not None else None,
                "yan_image_path": YAN_PATH if en_uygun_gorsel_yan is not None else None
            }
    except Exception as ex:
        print("[ERROR] Boru hattı çalışırken hata:", ex)
        return None
    finally:
        scraper.kapat()
        print("=" * 65)


if __name__ == "__main__":
    HEDEF_URL = "https://www.trendyol-milla.com/trendyolmilla/antrasit-100-pamuk-oversize-genis-kalip-baskili-orme-t-shirt-twoss25ts00148-p-896485014"
    vton_otonom_boru_hatti(HEDEF_URL)