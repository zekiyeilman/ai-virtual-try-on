"""Sanal Kabin uçtan uca görsel testi: veri setindeki ürünler × kullanıcı (ön/arka/yan), uygulamanın gerçek akışı.

Ürün klasöründeki görseller (dataset/defacto/<id>/) uygulamanın kazıyıcı hattıyla aynı kuralla goruntu/ altına
yazılır (on = düz zemin ön varsa o, yoksa manken; arka = düz zemin arka / manken arka; yan = manken yan), sonra
`app.islem_baslat` çağrılır. Çıktı: out/kabin_test/<ürün>_<kullanıcı>_<beden>.jpg (ürün görselleri | sonuçlar).

    python scripts/kabin_test.py --server https://xxxx.gradio.live koton_4049093 3212501
    python scripts/kabin_test.py --server URL --user u2 --size L 3106207
    python scripts/kabin_test.py --local 3212501          # HD'siz (yerel motor)
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vton.paths import goruntu  # noqa: E402

DATASET = os.path.join(ROOT, "dataset", "defacto")
OUT = os.path.join(ROOT, "out", "kabin_test")
USERS = {
    "u1": (("user_on.jpg", "user_arka.jpg", "user_yan.jpg"), (164, 92, 60, 89)),
    "u2": (("user2_on.png", "user2_arka.png", "user2_yan.png"), (170, 100, 84, 114)),
}


def stage_product(pid: str) -> dict:
    """Ürün görsellerini goruntu/ altına uygulamanın beklediği adlarla yazar; ürün kaydını döndürür."""
    d = os.path.join(DATASET, pid)
    rec = json.load(open(os.path.join(d, "ground_truth.json"), encoding="utf-8"))
    imgs = rec.get("images") or {}
    plan = {"olcu_ref.jpg": ("olcu_ref", "on", "duz_on"), "on.jpg": ("duz_on", "on"),
            "arka.jpg": ("duz_arka", "arka"), "yan.jpg": ("yan",)}
    for fname, keys in plan.items():
        src = next((os.path.join(d, imgs[k]) for k in keys if k in imgs), None)
        dst = goruntu(fname)
        if src and os.path.exists(src):
            shutil.copyfile(src, dst)
        elif fname in ("arka.jpg", "yan.jpg") and os.path.exists(dst):
            os.remove(dst)
    return rec


def _rgb(path):
    im = cv2.imread(path)
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _tile(img_bgr, label, h=640):
    if img_bgr is None:
        img_bgr = np.full((h, h * 2 // 3, 3), 220, np.uint8)
        label += " (yok)"
    t = cv2.resize(img_bgr, (max(1, int(img_bgr.shape[1] * h / img_bgr.shape[0])), h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(t, (0, 0), (t.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(t, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return t


GORUNTU_LOCK = os.path.join(ROOT, "out", "goruntu.lock")
LOCK_STALE_S = 30 * 60      # bundan eski kilit çökmüş bir işten kalmıştır


@contextlib.contextmanager
def goruntu_lock(path: str = GORUNTU_LOCK, wait_s: float = 4 * 3600, poll_s: float = 5.0):
    """goruntu/ klasörü paylaşılan çalışma alanıdır (ürün görselleri buraya kopyalanır, sonuçlar buraya yazılır).
    Web arayüzünün deneme işi ile bu test aynı anda çalışırsa birbirinin dosyalarını ezer: aynı anda tek iş.
    Kilit dosyası atomik oluşturulur (O_EXCL); LOCK_STALE_S'den eski kilit yok sayılır."""
    t0, told = time.time(), False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps({"pid": os.getpid(), "owner": "kabin_test", "t": time.time()}).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(path) > LOCK_STALE_S:
                    os.remove(path)
                    continue
            except FileNotFoundError:
                continue
            if time.time() - t0 > wait_s:
                raise TimeoutError(f"goruntu/ kilidi {wait_s:.0f} sn içinde boşalmadı: {path}")
            if not told:
                print("[kabin_test] goruntu/ başka bir işte (web arayüzü?); kilidin boşalması bekleniyor...")
                told = True
            time.sleep(poll_s)
    try:
        yield
    finally:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def run(pid: str, user: str, size: str, server: str, use_ai: bool, replay: bool = False) -> str:
    with goruntu_lock():
        if not replay:
            return _run(pid, user, size, server, use_ai)
        # GPU yok: kayıtlı HD render'larla yalnız ısı haritası + öneri yeniden üretilir; montaj/ara dosyalar korunur
        os.environ["VTON_HD_REPLAY_DIR"] = os.path.join(OUT, f"{pid}_{user}_{size}_files")
        try:
            return _run(pid, user, size, server or "replay", True, replay=True)
        finally:
            os.environ.pop("VTON_HD_REPLAY_DIR", None)


def _run(pid: str, user: str, size: str, server: str, use_ai: bool, replay: bool = False) -> str:
    import app
    from vton.category_router import CategoryRouter

    rec = stage_product(pid)
    (fu, fa, fy), (hgt, ch, wa, hp) = USERS[user]
    mg = rec.get("model_gt") or {}
    worn = CategoryRouter.normalize_size_label(mg.get("worn_size") or mg.get("worn_size_raw") or "M") or "M"
    gt = rec.get("garment_type") or app.GARMENT_CATEGORIES[0]
    fit = rec.get("fit_type_app") or app.FIT_TYPES[0]
    stretch = rec.get("fabric_stretch_app") or app.STRETCH_TYPES[1]
    t0 = time.time()
    res, heat, _summary, msg = app.islem_baslat(
        _rgb(goruntu(fu)), _rgb(goruntu(fa)), _rgb(goruntu(fy)), _rgb(goruntu("on.jpg")),
        hgt, ch, wa, hp, "Kadın", gt, fit, stretch, worn, size, use_ai, server if use_ai else "",
        product_record=rec, use_ml_correction=True, progress=lambda *a, **k: None)
    dt = time.time() - t0
    status = [ln.split(":", 1)[1].strip() for ln in msg.splitlines() if "Render Durumu" in ln]
    if replay:
        files = os.path.join(OUT, f"{pid}_{user}_{size}_files")
        for a in ("on", "arka", "yan"):
            src = goruntu(f"temp_result_{a}_heatmap.jpg")
            if os.path.exists(src):
                shutil.copy2(src, files)
        print(f"[kabin_test] {pid} | yalnız ısı haritası (kayıtlı HD) | {dt:.0f} sn | {status}")
        for ln in msg.splitlines():
            if "Önerilen" in ln or "öneri" in ln.lower():
                print("  ", ln.strip())
        return files
    row1 = [_tile(cv2.imread(goruntu(n)), f"urun {n[:-4]}") for n in ("on.jpg", "arka.jpg", "yan.jpg")]
    row2 = [_tile(cv2.imread(goruntu(f"temp_result_{a}.jpg")), f"sonuc {a}") for a in ("on", "arka", "yan")]
    w = max(sum(t.shape[1] for t in row1), sum(t.shape[1] for t in row2))
    pad = lambda r: cv2.copyMakeBorder(np.hstack(r), 0, 0, 0, w - sum(t.shape[1] for t in r),  # noqa: E731
                                       cv2.BORDER_CONSTANT, value=(255, 255, 255))
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"{pid}_{user}_{size}.jpg")
    cv2.imwrite(out, np.vstack([pad(row1), pad(row2)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    files = os.path.join(OUT, f"{pid}_{user}_{size}_files")   # ara dosyalar (maske, temiz görüntü, HD çıktı)
    os.makedirs(files, exist_ok=True)
    import glob
    for f in glob.glob(goruntu("temp_result_*")) + glob.glob(goruntu("temp_garment_extracted_*")):
        shutil.copy2(f, files)
    print(f"[kabin_test] {pid} | {rec.get('product_name')} | {gt} | {fit} | {dt:.0f} sn | {status}\n  -> {out}")
    for ln in msg.splitlines():
        if "fotoğrafı yok" in ln or "Hata" in ln:
            print("  ", ln)
    return out


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("products", nargs="+")
    ap.add_argument("--server", default="")
    ap.add_argument("--user", default="u1", choices=sorted(USERS))
    ap.add_argument("--size", default="M")
    ap.add_argument("--local", action="store_true", help="HD render kapalı")
    ap.add_argument("--replay-hd", action="store_true",
                    help="GPU yok: <ürün>_files içindeki kayıtlı HD ile yalnız ısı haritalarını yeniden üret")
    a = ap.parse_args(argv)
    for pid in a.products:
        run(pid, a.user, a.size, a.server, use_ai=not a.local and bool(a.server), replay=a.replay_hd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
