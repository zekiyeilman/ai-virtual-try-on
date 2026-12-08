"""Deneme işçisi (alt süreç): gerçek VTON hattını (app.islem_baslat) kilit altında çalıştırır.

    python -m web.backend.workers.tryon <giriş.json> <çıkış.json> <ilerleme.json>

KABIN360_FAKE_TRYON=1: kilit alınır ama motor çalışmaz; aynı ürünün (yoksa aynı kategorinin) tohum sonucu
kopyalanır — testler ve geliştirme için. Gerçek mod yalnız `hd=false` ile yerel çalışır; GPU adresi verilmişse
HD render istenir (bu aracın geliştirmesinde hiç denenmedi).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

from .. import config
from ..lock import goruntu_lock
from ..store import Store, now_iso

VIEWS = config.VIEWS


def _progress(path: str):
    def w(p: float, msg: str, waiting: bool = False) -> None:
        try:
            Path(path).write_text(json.dumps({"progress": float(p), "message": msg, "waiting": waiting},
                                             ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    return w


def _store() -> Store:
    return Store(config.DB_PATH)


def _record(db: dict, pid: str):
    from .. import catalog
    prod = db["products"].get(pid) or {}
    rec = catalog.record(pid)
    return prod, rec


def _new_tryon(job: dict, prod: dict) -> dict:
    tid = f"{job['product_id']}_{job['profile_id']}_{job['size']}"
    return {"id": tid, "product_id": job["product_id"], "profile_id": job["profile_id"], "size": job["size"],
            "fit": prod.get("fit"), "source": "kabin360", "render": "HD (CatVTON)" if job.get("hd") else "Yerel (TPS)",
            "dir": f"tryons/{tid}", "files": {"result": {v: f"result_{v}.jpg" for v in VIEWS},
                                             "heat": {v: f"heat_{v}.jpg" for v in VIEWS}},
            "views": list(VIEWS), "created_at": now_iso(), "scene": {}}


def run_fake(job: dict, db: dict, prog) -> dict:
    prod = db["products"][job["product_id"]]
    cands = [t for t in db["tryons"].values() if t["product_id"] == job["product_id"] and t["profile_id"] == job["profile_id"]]
    if not cands:
        cands = [t for t in db["tryons"].values() if t["profile_id"] == job["profile_id"]
                 and (db["products"].get(t["product_id"]) or {}).get("category") == prod.get("category")]
    if not cands:
        raise RuntimeError("Sahte koşucu için tohum sonuç yok")
    src = cands[0]
    t = _new_tryon(job, prod)
    dst = config.DATA_DIR / t["dir"]
    dst.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        time.sleep(float(os.environ.get("KABIN360_FAKE_DELAY", "0.2")))
        prog(0.2 + 0.2 * i, f"Sahte deneme {i + 1}/4")
    for kind in ("result", "heat"):
        for v in VIEWS:
            shutil.copyfile(config.DATA_DIR / src["dir"] / src["files"][kind][v], dst / t["files"][kind][v])
    return t


def run_real(job: dict, db: dict, prog) -> dict:
    import cv2

    from vton.paths import goruntu

    prod, rec = _record(db, job["product_id"])
    prof = db["profiles"][job["profile_id"]]
    imgs = (rec or {}).get("images") or {}
    pid = job["product_id"]
    root = config.DATASET_DIR / pid if (config.DATASET_DIR / pid).exists() else config.PRODUCTS_DIR / pid
    plan = {"olcu_ref.jpg": ("olcu_ref", "on", "duz_on"), "on.jpg": ("duz_on", "on"),
            "arka.jpg": ("duz_arka", "arka"), "yan.jpg": ("yan",)}
    for fname, keys in plan.items():
        src = next((root / imgs[k] for k in keys if k in imgs and (root / imgs[k]).exists()), None)
        dst = Path(goruntu(fname))
        if src is not None:
            shutil.copyfile(src, dst)
        elif fname in ("arka.jpg", "yan.jpg") and dst.exists():
            dst.unlink()
    if not imgs and (root / "on.jpg").exists():      # kendi yüklenen kıyafet
        for fname in ("olcu_ref.jpg", "on.jpg"):
            shutil.copyfile(root / "on.jpg", goruntu(fname))
        for fname in ("arka.jpg", "yan.jpg"):
            if Path(goruntu(fname)).exists():
                Path(goruntu(fname)).unlink()
    prog(0.1, "Model ve motor yükleniyor")
    import app  # noqa: E402  (Gradio arayüzünü kurar, modelleri yükler: yalnız bu işçide)

    def rgb(p):
        im = cv2.imread(str(p))
        return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    ph = {v: rgb(config.DATA_DIR / prof["photos"][v]) for v in VIEWS}
    garment_type = (rec or {}).get("garment_type") or prod.get("garment_type") or config.GARMENT_TYPES["ust"]
    fit = (rec or {}).get("fit_type_app") or prod.get("fit") or config.FIT_TYPES[1]
    stretch = (rec or {}).get("fabric_stretch_app") or prod.get("stretch") or config.STRETCH_TYPES[1]
    worn = ((rec or {}).get("model_gt") or {}).get("worn_size") or prod.get("worn_size") or "M"
    use_ai = bool(job.get("hd") and job.get("gpu_url"))

    def cb(frac=None, desc=None, **_k):
        prog(0.15 + 0.75 * float(frac or 0), str(desc or "Giydiriliyor"))

    prog(0.15, "Giydiriliyor")
    app.islem_baslat(ph["on"], ph["arka"], ph["yan"], rgb(goruntu("on.jpg")), prof["height"], prof["chest"],
                     prof["waist"], prof["hips"], prof.get("gender") or "Kadın", garment_type, fit, stretch, worn,
                     job["size"], use_ai, job.get("gpu_url") if use_ai else "", product_record=rec,
                     use_ml_correction=True, progress=cb)
    t = _new_tryon(job, prod)
    dst = config.DATA_DIR / t["dir"]
    dst.mkdir(parents=True, exist_ok=True)
    for v in VIEWS:
        for src_name, key in ((f"temp_result_{v}.jpg", "result"), (f"temp_result_{v}_heatmap.jpg", "heat")):
            p = Path(goruntu(src_name))
            if p.exists():
                shutil.copyfile(p, dst / t["files"][key][v])
    t["views"] = [v for v in VIEWS if (dst / t["files"]["result"][v]).exists()]
    return t


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    argv = argv or sys.argv[1:]
    job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    outp, prog = Path(argv[1]), _progress(argv[2])
    db = _store().snapshot()
    res: dict = {}
    try:
        prog(0.02, "Sırada: paylaşılan klasör kontrol ediliyor", True)
        with goruntu_lock(purpose=f"kabin360 deneme {job['product_id']}",
                          on_wait=lambda info: prog(0.02, "Sırada: paylaşılan klasör başka bir işte", True)):
            prog(0.05, "Başladı")
            fn = run_fake if os.environ.get("KABIN360_FAKE_TRYON") == "1" else run_real
            tryon = fn(job, db, prog)
        analysis = None
        try:
            from .analyze import analyze_one
            _prod, rec = _record(db, job["product_id"])
            if rec:
                p = db["profiles"][job["profile_id"]]
                analysis = analyze_one(rec, {k: p.get(k) for k in ("height", "chest", "waist", "hips", "gender")})
        except Exception as e:  # noqa: BLE001
            print("analiz atlandı:", e)
        res = {"tryon": tryon, "analysis": analysis}
        code = 0
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        res, code = {"error": str(e)}, 1
    outp.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
