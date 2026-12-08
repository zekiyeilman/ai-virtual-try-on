"""MV-VTON kurulumu: depo (sabit commit) + uyumluluk yamaları + eski bağımlılıklar (ayrı klasörde) + ağırlık.

MV-VTON 2024 kodu Python 3.8 / diffusers 0.20 / pytorch-lightning 1.4 içindir. Ana ortamı (CatVTON, Gradio)
bozmamak için eski paketler `--target <root>/deps` klasörüne kurulur; MV-VTON ayrı bir süreçte
(`mvvton_worker.py`) PYTHONPATH=deps:stubs:repo ile çalışır. Çıkarımda kullanılmayan ağır bağımlılıklar
(pytorch-lightning, taming, openai-clip, kornia) küçük taklit modüllerle (stubs) karşılanır. Yamalar:
  - Paint-by-Example UNet ve CLIP-L görüntü kodlayıcı yalnız yapılandırmadan kurulur (ağırlıklar mvg.ckpt
    içindedir; ~5 GB'lık ek indirme yok; eksik çıkarsa işçi gerçek ağırlıkları yükler),
  - VGG (yalnız eğitim kaybında kullanılır) dosyası yoksa atlanır,
  - DDIM örnekleyicideki sabit "cuda" model cihazına bağlanır (CPU duman testi için).

Kullanım: python mvvton_setup.py --root /tmp/mvvton [--skip-ckpt] [--ckpt-path yol]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys

REPO_URL = "https://github.com/hywang2002/MV-VTON.git"
REPO_COMMIT = "0c364fc332dff2765d8bb212235deb45f8f326f9"
MVG_CKPT_GDRIVE_ID = "1J91PoT8A9yqHWNxkgRe6ZCnDEhN-H9O6"  # README: mvg.ckpt (Google Drive)
# numpy sabitlenmez (sistemdeki kullanılır; Kaggle Python 3.13). transformers bağımlılıksız kurulur: tokenizers
# 0.19'un Python 3.13 tekerleği yok (derleme Rust ister) ve MV-VTON yalnız CLIP görüntü kodlayıcısını kullanır.
OLD_DEPS = ["diffusers==0.20.2", "huggingface_hub==0.25.2", "omegaconf==2.3.0", "einops==0.6.1", "safetensors",
            "regex", "tqdm", "requests", "pyyaml", "filelock", "importlib_metadata", "packaging"]
NO_DEPS = ["transformers==4.40.2"]
# transformers 4.40 içe aktarılırken tokenizers<0.20 ister; sistemdeki (yeni) tokenizers kullanılır, üst sınır
# kaldırılır (diffusers 0.20 hızlı tokenizer modülünü içe aktarır ama MV-VTON hiç çağırmaz).
TOKENIZERS_PIN = ('"tokenizers": "tokenizers>=0.19,<0.20"', '"tokenizers": "tokenizers>=0.19"')

STUBS = {
    "clip/__init__.py": '"""openai-clip taklidi: MV-VTON çıkarımda kullanmaz (yalnız import)."""\n',
    "kornia/__init__.py": '"""kornia taklidi: MV-VTON çıkarımda kullanmaz (yalnız import)."""\n',
    "taming/__init__.py": "",
    "taming/modules/__init__.py": "",
    "taming/modules/vqvae/__init__.py": "",
    "taming/modules/vqvae/quantize.py": (
        "import torch.nn as nn\n\n\nclass VectorQuantizer(nn.Module):\n"
        "    \"\"\"VQ taklidi: MV-VTON AutoencoderKL kullanır, VQ yolu çağrılmaz.\"\"\"\n"),
    "pytorch_lightning/__init__.py": (
        '"""pytorch-lightning taklidi: çıkarım için LightningModule = nn.Module (+ device, log)."""\n'
        "import torch\nimport torch.nn as nn\n\nfrom . import utilities  # noqa: F401\n\n\n"
        "class LightningModule(nn.Module):\n"
        "    def __init__(self, *args, **kwargs):\n        super().__init__()\n\n"
        "    @property\n    def device(self):\n"
        "        for p in self.parameters():\n            return p.device\n"
        "        return torch.device('cpu')\n\n"
        "    def log(self, *args, **kwargs):\n        pass\n\n"
        "    def log_dict(self, *args, **kwargs):\n        pass\n\n"
        "    def save_hyperparameters(self, *args, **kwargs):\n        pass\n"),
    "pytorch_lightning/utilities/__init__.py": (
        "from .distributed import rank_zero_only  # noqa: F401\n"),
    "pytorch_lightning/utilities/distributed.py": "def rank_zero_only(fn):\n    return fn\n",
}

# (dosya, düzenli ifade, yerine) — her yama tam bir kez uygulanmalı; yeniden çalıştırmada atlanır
PATCHES = [
    ("ldm/models/diffusion/ddpm.py",
     r'UNet2DConditionModel\.from_pretrained\(\s*"[^"]*Paint-by-Example",\s*subfolder="unet"\)',
     'UNet2DConditionModel.from_config(UNet2DConditionModel.load_config('
     '"Fantasy-Studio/Paint-by-Example", subfolder="unet"))'),
    ("ldm/models/diffusion/ddpm.py",
     r'self\.vgg\.load_state_dict\(torch\.load\("models/vgg/vgg19_conv\.pth", map_location="cpu"\)\)',
     'self.vgg.load_state_dict(torch.load("models/vgg/vgg19_conv.pth", map_location="cpu")) '
     'if __import__("os").path.exists("models/vgg/vgg19_conv.pth") else None'),
    ("ldm/modules/encoders/modules.py",
     r"CLIPVisionModel\.from_pretrained\('[^']*clip-vit-large-patch14/?'\)",
     'CLIPVisionModel(__import__("transformers").CLIPVisionConfig.from_pretrained('
     '"openai/clip-vit-large-patch14"))'),
    ("ldm/models/diffusion/ddim.py",
     r'if attr\.device != torch\.device\("cuda"\):\s*\n\s*attr = attr\.to\(torch\.device\("cuda"\)\)',
     'if attr.device != self.model.betas.device:\n                attr = attr.to(self.model.betas.device)'),
]


def run(cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    if r.returncode != 0:
        print(r.stdout[-4000:], flush=True)  # hata ayrıntısı defter çıktısında görünsün
        raise subprocess.CalledProcessError(r.returncode, cmd)
    if r.stdout.strip():
        print(r.stdout[-1500:], flush=True)


def clone_repo(root: str) -> str:
    repo = os.path.join(root, "MV-VTON")
    if not os.path.isdir(os.path.join(repo, ".git")):
        run(["git", "clone", "-q", REPO_URL, repo])
    run(["git", "-C", repo, "checkout", "-q", REPO_COMMIT])
    return repo


def apply_patches(repo: str) -> None:
    for rel, pattern, repl in PATCHES:
        path = os.path.join(repo, rel)
        with open(path, encoding="utf-8") as f:
            src = f.read()
        if repl in src:
            continue  # daha önce yamalanmış
        new, n = re.subn(pattern, lambda _m: repl, src)
        if n != 1:
            raise RuntimeError(f"Yama uygulanamadı ({n} eşleşme): {rel} :: {pattern}")
        with open(path, "w", encoding="utf-8") as f:
            f.write(new)
        print("yama:", rel)


def write_stubs(root: str) -> str:
    stub_dir = os.path.join(root, "stubs")
    for rel, body in STUBS.items():
        path = os.path.join(stub_dir, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
    return stub_dir


def install_old_deps(root: str) -> str:
    deps = os.path.join(root, "deps")
    marker = os.path.join(deps, ".ok")
    if not os.path.exists(marker):
        pip = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--target", deps]
        run(pip + OLD_DEPS)
        run(pip + ["--no-deps"] + NO_DEPS)
        table = os.path.join(deps, "transformers", "dependency_versions_table.py")
        with open(table, encoding="utf-8") as f:
            src = f.read()
        if TOKENIZERS_PIN[0] not in src:
            raise RuntimeError("transformers sürüm tablosu beklenen biçimde değil")
        with open(table, "w", encoding="utf-8") as f:
            f.write(src.replace(*TOKENIZERS_PIN))
        open(marker, "w").close()
    return deps


def _magic(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read(4)


def normalize_ckpt(path: str, min_mb: float = 50.0) -> str:
    """İnen dosya .ckpt adında gzip / tar.gz / zip arşivi olabilir (Kaggle'da `\\x1f` = gzip görüldü): açılır ve
    içindeki ağırlık dosyası `path`e yazılır. PyTorch dosyası (zip 'PK' ya da pickle 0x80) olduğu gibi kalır.
    Drive kota/uyarı sayfası (HTML) inmişse açık hata verilir."""
    import gzip
    import shutil
    import tarfile
    import zipfile

    for _ in range(3):   # iç içe arşiv (tar.gz içinde .ckpt) için birkaç tur
        head = _magic(path)
        size_mb = os.path.getsize(path) / 1e6
        print(f"ckpt: {size_mb:.0f} MB, ilk baytlar {head!r}", flush=True)
        if head[:1] == b"\x80":
            return path                                    # eski PyTorch (pickle) biçimi
        if head[:1] in (b"<", b"{") or size_mb < min_mb:
            raise RuntimeError("İnen dosya ağırlık değil (Drive kota/uyarı sayfası olabilir). mvg.ckpt'i elle indirip "
                               "Kaggle'a veri seti olarak ekleyin (/kaggle/input altında aranır).")
        tmp = path + ".acilan"
        if head[:2] == b"\x1f\x8b":
            if tarfile.is_tarfile(path):
                with tarfile.open(path, "r:*") as t:
                    m = max((m for m in t.getmembers() if m.isfile()), key=lambda m: m.size)
                    print("tar.gz içinden çıkarılıyor:", m.name, flush=True)
                    with t.extractfile(m) as src, open(tmp, "wb") as dst:
                        shutil.copyfileobj(src, dst, 16 << 20)
            else:
                with gzip.open(path, "rb") as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, 16 << 20)
        elif head[:2] == b"PK":
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
                if any(n.endswith("data.pkl") for n in names):
                    return path                            # yeni PyTorch biçimi (zip) — olduğu gibi yüklenir
                big = max(z.infolist(), key=lambda i: i.file_size)
                print("zip içinden çıkarılıyor:", big.filename, flush=True)
                with z.open(big) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, 16 << 20)
        else:
            return path
        os.replace(tmp, path)
    return path


def fetch_ckpt(root: str, ckpt_path: str | None) -> str:
    if ckpt_path and os.path.exists(ckpt_path):
        return normalize_ckpt(ckpt_path)
    found = glob.glob("/kaggle/input/**/mvg.ckpt", recursive=True)  # Kaggle veri seti olarak eklendiyse
    if found:
        return found[0]
    dst = os.path.join(root, "checkpoints", "mvg.ckpt")
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        run([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        run([sys.executable, "-m", "gdown", MVG_CKPT_GDRIVE_ID, "-O", dst])
    return normalize_ckpt(dst)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/mvvton")
    ap.add_argument("--skip-ckpt", action="store_true")
    ap.add_argument("--ckpt-path", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.root, exist_ok=True)
    repo = clone_repo(a.root)
    apply_patches(repo)
    stubs = write_stubs(a.root)
    deps = install_old_deps(a.root)
    ckpt = "" if a.skip_ckpt else fetch_ckpt(a.root, a.ckpt_path)
    print(f"MVVTON_REPO={repo}\nMVVTON_DEPS={deps}\nMVVTON_STUBS={stubs}\nMVVTON_CKPT={ckpt}")
    return repo, deps, stubs, ckpt


if __name__ == "__main__":
    main()
