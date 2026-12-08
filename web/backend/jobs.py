"""İş kuyruğu: ağır işler alt süreçte çalışır (sunucu torch yüklemez).

İki kuyruk: "lock" (deneme, bağlantıdan çekme: paylaşılan goruntu/ klasörünü kullanır) ve "cpu" (manken,
giydirilmiş gövde, uyum analizi). İş kaydı depoda `jobs` altında tutulur; günlük `jobs/<id>/log.txt`.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config
from .store import get_store, new_id, now_iso

_QUEUES: Dict[str, "queue.Queue[str]"] = {"lock": queue.Queue(), "cpu": queue.Queue()}
_THREADS: List[threading.Thread] = []
_STARTED = False
_PROCS: Dict[str, subprocess.Popen] = {}
LOCK_KINDS = {"tryon", "fetch"}


def _job_dir(jid: str) -> Path:
    d = config.JOBS_DIR / jid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _patch(jid: str, **f: Any) -> None:
    get_store().patch("jobs", jid, **f)


def submit(kind: str, params: Optional[dict] = None, label: str = "") -> dict:
    """İşi kaydeder ve kuyruğa koyar."""
    st = get_store()
    jid = new_id("j")
    job = {"id": jid, "kind": kind, "label": label or kind, "status": "queued", "progress": 0.0, "message": "Sırada",
           "params": params or {}, "result": None, "created_at": now_iso(), "started_at": None, "finished_at": None}
    st.put("jobs", jid, job)
    _QUEUES["lock" if kind in LOCK_KINDS else "cpu"].put(jid)
    start()
    return job


def active(kind: str, key: str, value: Any) -> Optional[dict]:
    """Aynı parametreli, bitmemiş iş var mı (çift kuyruğa girmesin)."""
    for j in get_store().all("jobs").values():
        if j["kind"] == kind and j["status"] in ("queued", "waiting_lock", "running") \
                and (j.get("params") or {}).get(key) == value:
            return j
    return None


# --- komut kurma ---------------------------------------------------------------------------------
def _command(job: dict, jd: Path) -> List[str]:
    k, p = job["kind"], job["params"]
    py = config.PYTHON_EXE
    prog, out = str(jd / "progress.json"), str(jd / "result.json")
    if k == "mannequin":
        return [py, "-m", "web.backend.cli", "mannequin", "--profile", p["profile_id"], "--progress", prog,
                "--out-json", out]
    if k == "dressed":
        return [py, "-m", "web.backend.cli", "dressed", "--tryon", p["tryon_id"], "--progress", prog,
                "--out-json", out]
    if k == "analyze":
        inp = jd / "input.json"
        inp.write_text(json.dumps({"items": p["items"]}, ensure_ascii=False), encoding="utf-8")
        return [py, "-m", "web.backend.workers.analyze", str(inp), out]
    if k == "tryon":
        inp = jd / "input.json"
        inp.write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
        return [py, "-m", "web.backend.workers.tryon", str(inp), out, prog]
    if k == "fetch":
        inp = jd / "input.json"
        inp.write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
        return [py, "-m", "web.backend.workers.fetch", str(inp), out, prog]
    raise ValueError(f"bilinmeyen iş türü: {k}")


def _read_json(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _run(jid: str) -> None:
    st = get_store()
    job = st.get("jobs", jid)
    if job is None:
        return
    jd = _job_dir(jid)
    _patch(jid, status="running", started_at=now_iso(), message="Başladı")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if job["kind"] not in LOCK_KINDS:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    try:
        cmd = _command(job, jd)
        with open(jd / "log.txt", "w", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, cwd=str(config.ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            _PROCS[jid] = proc
            while proc.poll() is None:
                pr = _read_json(jd / "progress.json") or _read_json(jd / "result.progress.json")
                if pr:
                    _patch(jid, progress=float(pr.get("progress", 0)), message=pr.get("message", ""),
                           status="waiting_lock" if pr.get("waiting") else "running")
                time.sleep(0.5)
        _PROCS.pop(jid, None)
        result = _read_json(jd / "result.json")
        if proc.returncode != 0 or (isinstance(result, dict) and result.get("error") and job["kind"] != "analyze"):
            err = (result or {}).get("error") if isinstance(result, dict) else None
            _patch(jid, status="error", message=err or "İş başarısız oldu (günlüğe bakın)",
                   finished_at=now_iso())
            return
        _apply(job, result)
        _patch(jid, status="done", progress=1.0, message="Tamamlandı", result=_small(result),
               finished_at=now_iso())
    except Exception as e:  # noqa: BLE001
        _patch(jid, status="error", message=str(e), finished_at=now_iso())


def _small(r: Any) -> Any:
    s = json.dumps(r, ensure_ascii=False) if r is not None else ""
    return r if len(s) < 4000 else {"boyut": len(s)}


def _apply(job: dict, result: Any) -> None:
    """Alt süreç sonucunu depoya işler (depoyu yalnız sunucu yazar)."""
    st = get_store()
    k, p = job["kind"], job["params"]
    if k == "mannequin" and isinstance(result, dict):
        st.patch("profiles", result["profile_id"], mannequin={"status": "ready", "version": result["version"],
                                                               "pipeline": result["pipeline"],
                                                               "updated_at": now_iso()})
        # giydirilmiş gövdeler yeni mankene göre yeniden kurulacak
        for t in st.all("tryons").values():
            if t["profile_id"] == result["profile_id"]:
                enqueue_dressed(t["id"])
    elif k == "dressed" and isinstance(result, dict):
        t = st.get("tryons", result["tryon_id"])
        if t is not None:
            scene = dict(t.get("scene") or {})
            scene[result["version"]] = {"dressed": True, "pipeline": result["pipeline"]}
            st.patch("tryons", t["id"], scene=scene)
    elif k == "analyze" and isinstance(result, dict):
        prof = p.get("profile_id", "u1")
        with st.tx() as d:
            for pid, res in result.items():
                prod = d.get("products", {}).get(pid)
                if prod is not None and "error" not in res:
                    prod.setdefault("analysis", {})[prof] = res
    elif k == "tryon" and isinstance(result, dict):
        tryon = result["tryon"]
        with st.tx() as d:
            d.setdefault("tryons", {})[tryon["id"]] = tryon
            if result.get("analysis") and tryon["product_id"] in d.get("products", {}):
                d["products"][tryon["product_id"]].setdefault("analysis", {})[tryon["profile_id"]] = result["analysis"]
            d.setdefault("wardrobe", {}).setdefault(tryon["product_id"], {"owned": False, "added_at": now_iso(),
                                                                          "note": "", "tried": True})
        enqueue_dressed(tryon["id"])
    elif k == "fetch" and isinstance(result, dict):
        prod = result["product"]
        st.put("products", prod["id"], {**(st.get("products", prod["id"]) or {}), **prod})
        if st.get("wardrobe", prod["id"]) is None:       # kataloğa ve gardıroba düşsün
            st.put("wardrobe", prod["id"], {"owned": False, "added_at": now_iso(), "note": "", "tried": False})
        pr = (st.value("active_profile") or "u1")
        enqueue_missing_analysis(pr)


def enqueue_dressed(tryon_id: str) -> Optional[dict]:
    if not config.SILHOUETTE_3D:
        return None          # giydirilmiş 3B gövde yalnız eski silüet yolunda gerekir
    st = get_store()
    t = st.get("tryons", tryon_id)
    prof = st.get("profiles", t["profile_id"]) if t else None
    if not t or not prof or (prof.get("mannequin") or {}).get("status") != "ready":
        return None
    if active("dressed", "tryon_id", tryon_id):
        return None
    return submit("dressed", {"tryon_id": tryon_id}, f"Giydirilmiş gövde: {tryon_id}")


def enqueue_missing_analysis(profile_id: str) -> Optional[dict]:
    from . import catalog

    st = get_store()
    prof = st.get("profiles", profile_id)
    if not prof or active("analyze", "profile_id", profile_id):
        return None
    items = []
    for pid, prod in st.all("products").items():
        if prod.get("analysis", {}).get(profile_id) or not prod.get("has_table"):
            continue
        rec = catalog.record(pid)
        if rec:
            items.append({"product_id": pid, "record": rec,
                          "profile": {k: prof.get(k) for k in ("height", "chest", "waist", "hips", "gender")}})
    if not items:
        return None
    return submit("analyze", {"profile_id": profile_id, "items": items}, "Uyum analizi")


# --- iş parçacıkları ---------------------------------------------------------------------------------
def _worker(name: str) -> None:
    q = _QUEUES[name]
    while True:
        jid = q.get()
        try:
            _run(jid)
        except Exception:  # noqa: BLE001
            pass


def start() -> None:
    global _STARTED
    if _STARTED:
        return
    _STARTED = True
    for n in _QUEUES:
        t = threading.Thread(target=_worker, args=(n,), daemon=True, name=f"jobs-{n}")
        t.start()
        _THREADS.append(t)


def recover() -> None:
    """Açılışta yarım kalmış işleri hataya çevirir."""
    st = get_store()
    with st.tx() as d:
        for j in d.get("jobs", {}).values():
            if j["status"] in ("queued", "waiting_lock", "running"):
                j.update(status="error", message="Sunucu yeniden başladı", finished_at=now_iso())


def startup_jobs() -> None:
    """Tohum yoksa kur; mankeni olmayan profiller için manken işi (tembel: yalnız eksikse)."""
    st = get_store()
    for pid, prof in st.all("profiles").items():
        m = prof.get("mannequin") or {}
        if m.get("status") != "ready" and len(prof.get("photos") or {}) == 3 and not active("mannequin", "profile_id", pid):
            submit("mannequin", {"profile_id": pid}, f"3B manken: {prof['name']}")
    for pid in st.all("profiles"):
        enqueue_missing_analysis(pid)
    from .scenes import ready_mannequin

    for t in st.all("tryons").values():
        prof = st.get("profiles", t["profile_id"])
        body = ready_mannequin(prof) if prof else None
        if body is not None and not (config.DATA_DIR / t["dir"] / f"m_{body.name}" / "dressed.glb").exists():
            enqueue_dressed(t["id"])
    ensure_templates_async()
    precompute_fit_async()


def ensure_templates_async() -> None:
    """Hazır mankenlerden şablonu olmayanlar için arka planda Blender+MPFB şablonu (kuruluysa)."""
    import threading

    from .mannequin.template import ensure_template, mpfb_ready
    from .scenes import ready_mannequin

    if not mpfb_ready():
        return
    st = get_store()
    dirs = [d for d in (ready_mannequin(p) for p in st.all("profiles").values()) if d is not None]

    def run() -> None:
        for d in dirs:
            try:
                ensure_template(d)
            except Exception:
                pass

    threading.Thread(target=run, name="kabin360-sablon", daemon=True).start()


def precompute_fit_async() -> None:
    """Açılışta gardırop/istek listesi ürünlerinin uyum bölgelerini arka planda hesapla (profil başına)."""
    from . import catalog, fit

    st = get_store()
    ids = list(dict.fromkeys(list(st.all("wardrobe")) + list(st.all("wishlist"))))
    for prof in st.all("profiles").values():
        for pid in ids:
            rec = catalog.record(pid) or {"garment_type": (st.get("products", pid) or {}).get("garment_type")}
            if rec:
                fit.schedule(pid, rec, prof, fit.LETTERS)
