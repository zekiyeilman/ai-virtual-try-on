"""colab/kaggle_vton_server.ipynb defterini üretir (CatVTON + MV-VTON, Kaggle ücretsiz GPU).

Tek kaynak bu klasördeki .py dosyalarıdır; defter onları `%%writefile` hücreleriyle gömer. Değişiklikten sonra:
    python colab/kaggle/build_notebook.py
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "kaggle_vton_server.ipynb")
EMBED = ("mvvton_setup.py", "mvvton_worker.py", "vton_server.py")

INTRO = """# VTON GPU sunucusu — Kaggle (CatVTON + MV-VTON)

Bu defter, VTON uygulamasının **HD render** adımı için Kaggle'ın ücretsiz GPU'sunda iki model açar:
- **CatVTON** — ön görünüş, üst/alt giyim, elbise (mevcut bağlantı, uygulama bunu zaten kullanıyor)
- **MV-VTON** — çok açılı (yan/arka) veriyle eğitilmiş; kıyafetin **ön ve arka** ürün fotoğrafını birlikte kullanır (üst giyim)

**Bir kerelik hazırlık**
1. Kaggle hesabında **Settings → Phone verification** (GPU ve internet için şart).
2. *Create → New Notebook*, sonra **File → Import Notebook** ile bu dosyayı yükle.
3. Sağ panel **Session options**: *Accelerator* = **GPU T4 x2** (yoksa tek GPU da olur), *Internet* = **On**.
4. Defteri **Private** bırak.

**Her kullanımda**
1. **Run All**. İlk hücreler ~10-15 dk sürer (modeller Kaggle'ın sunucusuna iner, senin internetinden değil).
2. Son hücre (TÜNEL) `SUNUCU ADRESİ: https://....trycloudflare.com` (olmazsa `http://bore.pub:...`) yazar — kopyala.
   Adres çalışmazsa yalnız TÜNEL hücresini yeniden çalıştır (modeller yeniden yüklenmez). Çıktıdaki
   `127.0.0.1` bağlantısına tıklama: o Kaggle'ın kendi makinesi, tarayıcın engeller.
3. Bilgisayarında karşılaştırma: `python scripts/compare_hd_models.py --server <adres>` → `out/hd_compare/`.
   Uygulamada: **Colab / GPU sunucu adresi** alanına yapıştır, *HD AI Render*'ı aç.
4. **İşin bitince sağ üstten "Stop Session"** — oturum açık kaldıkça haftalık GPU kotan (≈30 saat) azalır.

> ⚖️ **Lisans:** CatVTON ve MV-VTON kodu ve ağırlıkları **CC BY-NC-SA 4.0** — yalnız ticari olmayan kullanım (tez/TÜBİTAK uygun, ticari ürün değil).
>
> MV-VTON ağırlığı (`mvg.ckpt`) yazarların Google Drive bağlantısından iner. Drive "kota doldu" derse: dosyayı bir kez indirip Kaggle'da *Add Input → Upload → Dataset* ile ekle; defter `/kaggle/input` altında bulursa onu kullanır. MV-VTON kurulamazsa sunucu yalnız CatVTON ile açılır."""

GPU_CELL = """import os
# İsteğe bağlı: Add-ons → Secrets → HF_TOKEN eklenirse Hugging Face indirmeleri hızlanır (yoksa uyarı verir, çalışır)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN gizli anahtardan alındı.")
except Exception:
    print("HF_TOKEN yok — indirmeler yine çalışır.")
import torch
n_gpu = torch.cuda.device_count()
assert n_gpu > 0, "GPU yok: sağ panelde Accelerator = GPU T4 x2 seçin (telefon doğrulaması gerekir)."
for i in range(n_gpu):
    print(f"GPU {i}:", torch.cuda.get_device_name(i))
CAT_DEV = "cuda:0"
MV_DEV = "cuda:1" if n_gpu > 1 else "cuda:0"
MV_HALF = n_gpu < 2   # tek GPU'da iki model sığsın diye MV-VTON fp16
print("CatVTON →", CAT_DEV, "| MV-VTON →", MV_DEV, "(fp16)" if MV_HALF else "(fp32)")"""

PIP_CELL = """# Gradio sürümü yerel VTON istemcisiyle aynı tutulur (API uyumu)
!pip install -q "gradio==6.15.1" diffusers accelerate transformers peft huggingface_hub gdown"""

MV_SETUP_CELL = """# MV-VTON: depo + uyumluluk yamaları + eski kütüphaneler (ayrı klasörde) + ağırlık (~birkaç GB, Kaggle'a iner)
import contextlib, io, traceback
import mvvton_setup
MV_OK, MV_ERR = False, ""
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        MV_REPO, MV_DEPS, MV_STUBS, MV_CKPT = mvvton_setup.main(["--root", "/tmp/mvvton"])
    MV_OK = bool(MV_CKPT)
except Exception as e:
    MV_ERR = buf.getvalue()[-4000:] + "\\n" + traceback.format_exc()
    print("MV-VTON kurulamadı, sunucu yalnız CatVTON ile açılacak:", e)
print(buf.getvalue()[-3000:])
print("MV-VTON hazır mı:", MV_OK)"""

CAT_CODE_CELL = """# CatVTON kodu: yalnız maskeli SD1.5 yolu için gereken 4 dosya (DensePose / detectron2 gerekmez)
import os, sys
from huggingface_hub import hf_hub_download, snapshot_download

SRC = "/tmp/catvton"
for f in ["utils.py", "model/pipeline.py", "model/attn_processor.py", "model/utils.py"]:
    hf_hub_download("zhengchong/CatVTON", f, repo_type="space", local_dir=SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)
CKPT = snapshot_download("zhengchong/CatVTON", allow_patterns=["mix-48k-1024/attention/*"])
print("Kod:", SRC, "| Ağırlık:", CKPT)"""

CAT_PIPE_CELL = """# Pipeline: T4 bf16 desteklemez → fp16. Güvenlik filtresi kapalı (normal kıyafet sonuçlarını da engelleyebiliyor).
from model.pipeline import CatVTONPipeline

pipeline = CatVTONPipeline(
    base_ckpt="booksforcharlie/stable-diffusion-inpainting",
    attn_ckpt=CKPT,
    attn_ckpt_version="mix",
    weight_dtype=torch.float16,
    use_tf32=True,
    skip_safety_check=True,
    device=CAT_DEV,
)
print("CatVTON hazır. GPU bellek:", round(torch.cuda.memory_allocated(CAT_DEV) / 1e9, 2), "GB")"""

CAT_FN_CELL = """# VTON istemcisi '/catvton_tryon' uç noktasını çağırır (istemci: vton/inference_api.render_with_catvton)
import tempfile
import numpy as np
from PIL import Image
from diffusers.image_processor import VaeImageProcessor
from utils import resize_and_crop, resize_and_padding

W, H = 768, 1024
mask_processor = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True)


def catvton_tryon(person_path, cloth_path, mask_path, steps, guidance, seed):
    person = resize_and_crop(Image.open(person_path).convert("RGB"), (W, H))
    cloth = resize_and_padding(Image.open(cloth_path).convert("RGB"), (W, H))
    m = np.array(Image.open(mask_path).convert("L"))
    mask = resize_and_crop(Image.fromarray(np.where(m > 127, 255, 0).astype(np.uint8)), (W, H))
    mask = mask_processor.blur(mask, blur_factor=9)
    gen = torch.Generator(device=CAT_DEV).manual_seed(int(seed)) if int(seed) >= 0 else None
    out = pipeline(image=person, condition_image=cloth, mask=mask,
                   num_inference_steps=int(steps), guidance_scale=float(guidance), generator=gen)[0]
    path = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
    out.save(path)
    return path"""

SERVE_CELL = """# Sunucu: modeller yüklendikten sonra yerelde açılır; hücre biter, sunucu oturum boyunca çalışır.
# Dış adres bir SONRAKİ hücrede açılır (adres koparsa yalnız o hücreyi yeniden çalıştır).
from vton_server import MVVTONWorker, build_app, make_mvvton_fn

import os
mv_fn = None
if MV_OK:
    try:
        mv = MVVTONWorker(MV_REPO, MV_DEPS, MV_STUBS, MV_CKPT, device=MV_DEV, half=MV_HALF,
                          log_path="/kaggle/working/mvvton_worker.log")
        mv_fn = make_mvvton_fn(mv)
        print("MV-VTON işçisi hazır.")
    except Exception as e:
        print("MV-VTON başlatılamadı (günlük: /kaggle/working/mvvton_worker.log):", e)
        log = "/kaggle/working/mvvton_worker.log"
        MV_ERR = f"{type(e).__name__}: {e}\\n" + (open(log, errors="replace").read()[-5000:] if os.path.exists(log) else "")

try:
    demo.close()   # hücre yeniden çalıştırılırsa eski sunucu kapanır
except NameError:
    pass
demo = build_app(catvton_fn=catvton_tryon, mvvton_fn=mv_fn, mv_error=MV_ERR)
# share=True KULLANILMAZ: gradio.live yanıt vermeyince launch() sonsuza dek bekliyordu (2026-12-02)
demo.queue().launch(share=False, prevent_thread_lock=True)
print("Sunucu yerelde hazır, port:", demo.server_port, "→ şimdi sonraki hücreyi (TÜNEL) çalıştır.")"""

TUNNEL_CELL = """# TÜNEL: sunucuya dışarıdan erişim adresi. Adres çalışmazsa yalnız bu hücreyi yeniden çalıştır.
# 1) Cloudflare hesapsız tüneli (https). 429 (çok istek) gelirse bekleyip toplam 3 kez dener.
# 2) Olmazsa bore.pub (http, şifresiz: kişisel fotoğrafla kullanmayın).
import os, re, subprocess, tarfile, time, urllib.request

def _cloudflare(port, tries=3):
    cf = "/kaggle/working/cloudflared"
    if not os.path.exists(cf):
        urllib.request.urlretrieve(
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", cf)
        os.chmod(cf, 0o755)
    for i in range(tries):
        subprocess.run("pkill -f 'cloudflared tunnel'", shell=True)
        # Kaggle UDP'yi (QUIC) engelliyor: TCP üzerinden http2; hücre durdurulsa da tünel kapanmasın
        p = subprocess.Popen([cf, "tunnel", "--no-autoupdate", "--protocol", "http2", "--url",
                              f"http://127.0.0.1:{port}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, start_new_session=True)
        t0, log = time.time(), []
        while time.time() - t0 < 90:
            line = p.stdout.readline()
            if not line:
                if p.poll() is not None:
                    break
                continue
            log.append(line.rstrip())
            m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", line)
            if m:
                return m.group(0)
            if "429" in line:
                break
        p.kill()
        print(f"Cloudflare tüneli açılamadı (deneme {i + 1}/{tries}):", log[-1] if log else "çıktı yok")
        if i < tries - 1:
            time.sleep(60 * (i + 1))
    return None

def _bore(port):
    exe = "/kaggle/working/bore"
    if not os.path.exists(exe):
        urllib.request.urlretrieve("https://github.com/ekzhang/bore/releases/download/v0.6.0/"
                                   "bore-v0.6.0-x86_64-unknown-linux-musl.tar.gz", "/kaggle/working/bore.tgz")
        tarfile.open("/kaggle/working/bore.tgz").extractall("/kaggle/working")
        os.chmod(exe, 0o755)
    subprocess.run("pkill -f 'bore local'", shell=True)
    p = subprocess.Popen([exe, "local", str(port), "--to", "bore.pub"], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 60:
        line = p.stdout.readline()
        if not line:
            if p.poll() is not None:
                break
            continue
        m = re.search(r"bore\\.pub:(\\d+)", line)
        if m:
            return "http://bore.pub:" + m.group(1)
    print("bore tüneli de açılamadı.")
    return None

url = _cloudflare(demo.server_port) or _bore(demo.server_port)
print("=" * 70)
print("SUNUCU ADRESİ (uygulamadaki 'GPU sunucu adresi' alanına yapıştır):", url or "ALINAMADI")
print("=" * 70)"""

KEEPALIVE_CELL = """# GECE MODU: yalnız "Save Version → Save & Run All" (arka plan çalıştırma) ile etkinleşir.
# Etkileşimli oturumda hiçbir şey yapmaz. Arka planda tarayıcı gerekmez, "orada mısın?" sorusu çıkmaz;
# Kaggle sınırı ~12 saattir ve GPU kotasından düşer. Adres değişirse günlüğe yenisi yazılır.
import os, time, urllib.request
if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Batch":
    t0, LIMIT_S = time.time(), 11.5 * 3600
    while time.time() - t0 < LIMIT_S:
        ok = False
        try:
            ok = bool(url) and urllib.request.urlopen(url.rstrip("/") + "/config", timeout=30).status == 200
        except Exception:
            ok = False
        if not ok:
            url = _cloudflare(demo.server_port) or _bore(demo.server_port)
        print(time.strftime("%H:%M"), "SUNUCU ADRESİ:", url or "ALINAMADI", flush=True)
        time.sleep(600)
else:
    print("Etkileşimli oturum: gece modu kapalı (arka planda çalıştırmak için Save Version → Save & Run All).")"""


def _cell(kind: str, src: str) -> dict:
    lines = src.split("\n")
    source = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
    c = {"cell_type": kind, "metadata": {}, "source": source}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


def build() -> dict:
    cells = [_cell("markdown", INTRO), _cell("code", GPU_CELL), _cell("code", PIP_CELL)]
    for name in EMBED:
        with open(os.path.join(HERE, name), encoding="utf-8") as f:
            cells.append(_cell("code", f"%%writefile {name}\n" + f.read().rstrip("\n")))
    cells += [_cell("code", MV_SETUP_CELL), _cell("code", CAT_CODE_CELL), _cell("code", CAT_PIPE_CELL),
              _cell("code", CAT_FN_CELL), _cell("code", SERVE_CELL), _cell("code", TUNNEL_CELL),
              _cell("code", KEEPALIVE_CELL)]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"},
                                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                                    "isGpuEnabled": True}},
            "nbformat": 4, "nbformat_minor": 4}


if __name__ == "__main__":
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(build(), f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("Yazıldı:", OUT)
