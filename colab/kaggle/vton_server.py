"""Kaggle GPU sunucusu: CatVTON (`/catvton_tryon`) + MV-VTON (`/mvvton_tryon`) tek Gradio uygulamasında.

CatVTON ana süreçte çalışır (fonksiyonu deftere tanımlanır, `build_app`'e verilir). MV-VTON eski bağımlılıklar
istediği için `mvvton_worker.py` ayrı süreçte yaşar; `MVVTONWorker` onu bir kez başlatır, işleri satır bazlı
JSON ile gönderir (aynı anda tek iş). İstemci MV-VTON girdilerini tek bir zip olarak yollar
(`vton/mvvton_client.py`), sunucu sonuç PNG'sini döndürür.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile

MV_FILES = ("person.png", "inpaint.png", "mask.png", "skel_p.png", "cloth_f.png", "cloth_mask_f.png",
            "skel_cf.png", "cloth_b.png", "cloth_mask_b.png", "skel_cb.png")
WORKER_ENV = {"USE_FLAX": "0", "USE_TF": "0", "USE_TORCH": "1"}


class MVVTONWorker:
    def __init__(self, repo: str, deps: str, stubs: str, ckpt: str, device: str = "cuda",
                 log_path: str | None = None, worker_script: str | None = None, ready_timeout: float = 1800,
                 half: bool = False):
        self.repo, self.ckpt, self.device, self.half = repo, ckpt, device, half
        self.script = worker_script or os.path.join(os.path.dirname(os.path.abspath(__file__)), "mvvton_worker.py")
        self.env = dict(os.environ)
        self.env["PYTHONPATH"] = os.pathsep.join([deps, stubs, repo])
        self.env["PYTHONIOENCODING"] = "utf-8"
        # Kaggle'da yeni JAX/TF kurulu: diffusers 0.20 / transformers 4.40 onları bulunca eski Flax/TF koduna
        # girip çöküyor (jax.random.KeyArray kaldırıldı). MV-VTON yalnız PyTorch kullanır.
        self.env.update(WORKER_ENV)
        self.log_path = log_path or os.path.join(tempfile.gettempdir(), "mvvton_worker.log")
        self.lock = threading.Lock()
        self.lines: "queue.Queue[str]" = queue.Queue()
        self.proc = None
        self._start(ready_timeout)

    def _start(self, ready_timeout: float) -> None:
        log = open(self.log_path, "a", encoding="utf-8")
        cmd = [sys.executable, "-u", self.script, "--ckpt", self.ckpt, "--device", self.device]
        if self.half:
            cmd.append("--half")
        self.proc = subprocess.Popen(cmd, cwd=self.repo, env=self.env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", bufsize=1)
        threading.Thread(target=self._pump, daemon=True).start()
        msg = self._next(ready_timeout)
        if not msg.get("ready"):
            raise RuntimeError(f"MV-VTON işçisi başlamadı; günlük: {self.log_path}")

    def _pump(self) -> None:
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put("")  # süreç kapandı

    def _next(self, timeout: float) -> dict:
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("MV-VTON işçisi zamanında yanıt vermedi") from None
        if not line:
            raise RuntimeError(f"MV-VTON işçisi kapandı; günlük: {self.log_path}")
        return json.loads(line)

    def run(self, job_dir: str, order: str = "1", steps: int = 50, seed: int = 23, timeout: float = 900) -> str:
        job = {"dir": job_dir, "order": str(order), "steps": int(steps), "seed": int(seed)}
        with self.lock:
            self.proc.stdin.write(json.dumps(job) + "\n")
            self.proc.stdin.flush()
            msg = self._next(timeout)
        if not msg.get("ok"):
            raise RuntimeError(msg.get("error", "MV-VTON hatası"))
        return msg["out"]

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)


def unpack_bundle(bundle_path: str) -> str:
    """İstemcinin zip'ini geçici klasöre açar; eksik dosya varsa açık hata verir (yol kaçışı engellenir)."""
    d = tempfile.mkdtemp(prefix="mvjob_")
    with zipfile.ZipFile(bundle_path) as z:
        names = set(z.namelist())
        missing = [f for f in MV_FILES if f not in names]
        if missing:
            shutil.rmtree(d, ignore_errors=True)
            raise ValueError(f"Paket eksik: {missing}")
        for f in MV_FILES:
            with z.open(f) as src, open(os.path.join(d, f), "wb") as dst:
                shutil.copyfileobj(src, dst)
    return d


def make_mvvton_fn(worker: MVVTONWorker):
    def mvvton_tryon(bundle_path, order, steps, seed):
        d = unpack_bundle(bundle_path)
        out = worker.run(d, str(order), int(steps), int(seed))
        final = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
        shutil.copyfile(out, final)
        shutil.rmtree(d, ignore_errors=True)
        return final

    return mvvton_tryon


def build_app(catvton_fn=None, mvvton_fn=None, mv_error: str = ""):
    """mv_error: MV-VTON kurulum/başlatma hatası; sayfada gösterilir (istemci /config üzerinden okuyabilsin)."""
    import gradio as gr

    with gr.Blocks(title="VTON GPU sunucusu") as demo:
        gr.Markdown("### VTON GPU sunucusu — VTON uygulaması bu adrese bağlanır")
        if mvvton_fn is None and mv_error:
            gr.Markdown("**MV-VTON kapalı — hata:**\n```\n" + mv_error[-6000:].replace("`", "'") + "\n```")
        if catvton_fn is not None:
            gr.Markdown("**CatVTON** (maske: beyaz = giydirilecek alan)")
            with gr.Row():
                p = gr.Image(type="filepath", format="png", label="Kişi")
                c = gr.Image(type="filepath", format="png", label="Kıyafet")
                m = gr.Image(type="filepath", format="png", label="Maske")
            with gr.Row():
                steps = gr.Number(50, label="Adım", precision=0)
                cfg = gr.Number(2.5, label="CFG")
                seed = gr.Number(42, label="Seed", precision=0)
            out = gr.Image(type="filepath", format="png", label="Sonuç")
            gr.Button("CatVTON ile giydir").click(catvton_fn, [p, c, m, steps, cfg, seed], out,
                                                  api_name="catvton_tryon")
        if mvvton_fn is not None:
            gr.Markdown("**MV-VTON** (yan/arka görünüş; girdi paketi uygulama tarafından hazırlanır)")
            with gr.Row():
                bundle = gr.File(type="filepath", label="Girdi paketi (.zip)")
                order = gr.Textbox("2", label="Görünüş (1 ön, 2 yan, 3 arka)")
                msteps = gr.Number(50, label="Adım", precision=0)
                mseed = gr.Number(23, label="Seed", precision=0)
            mout = gr.Image(type="filepath", format="png", label="Sonuç")
            gr.Button("MV-VTON ile giydir").click(mvvton_fn, [bundle, order, msteps, mseed], mout,
                                                  api_name="mvvton_tryon")
    return demo
