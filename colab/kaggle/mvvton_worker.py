"""MV-VTON çıkarım işçisi: ayrı süreçte, eski bağımlılık ortamında (PYTHONPATH=deps:stubs:repo) çalışır.

Protokol (satır bazlı JSON): başlangıçta stdout'a {"ready": true}; her stdin satırı bir iş
{"dir": klasör, "order": "1"|"2"|"3", "steps": 50, "seed": 23} → {"ok": true, "out": yol, "sec": s} ya da
{"ok": false, "error": "..."}. Kütüphane çıktıları stderr'e yönlendirilir (protokol bozulmasın).

İş klasöründeki dosyalar (istemci `vton/mvvton_client.py` hazırlar, hepsi aynı 3:4 çerçevede):
  person.png, inpaint.png (kıyafeti kabaca yerleştirilmiş kişi = warp_feat), mask.png (beyaz = yeniden çiz),
  skel_p.png, cloth_f.png, cloth_mask_f.png, skel_cf.png, cloth_b.png, cloth_mask_b.png, skel_cb.png
Akış, depo `test.py` (MVG, unpaired) ile birebirdir: 512×512 giriş, t=999'da bir kez yerel ControlNet
(ön + arka kıyafet), DDIM, maske dışı orijinal piksellerle birleştirme. Sonuç: <dir>/result.png (512×512).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import pickle
import types

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

PROTO = sys.stdout  # protokol kanalı; main() kütüphane print'lerini stderr'e yönlendirir
S = 512
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_norm = T.Compose([T.ToTensor(), T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


def send(obj) -> None:
    PROTO.write(json.dumps(obj) + "\n")
    PROTO.flush()


def _fix_missing(model, missing) -> None:
    """mvg.ckpt'te olmayan ön-eğitimli parçalar (beklenmez) gerçek ağırlıklarla doldurulur."""
    if any(k.startswith("cond_stage_model.transformer.") for k in missing):
        from transformers import CLIPVisionModel

        print("CLIP görüntü kodlayıcı ağırlıkları indiriliyor (ckpt'te yok)")
        model.cond_stage_model.transformer.load_state_dict(
            CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14").state_dict())
    if any(k.startswith("local_controlnet.") for k in missing):
        from diffusers import UNet2DConditionModel
        from ldm.models.local_controlnet import ControlNetModel

        print("Paint-by-Example UNet indiriliyor (ckpt'te yerel ControlNet yok)")
        unet = UNet2DConditionModel.from_pretrained("Fantasy-Studio/Paint-by-Example", subfolder="unet")
        model.local_controlnet.load_state_dict(ControlNetModel.from_unet(unet).state_dict(), strict=False)


HALF_PARTS = ("model", "local_controlnet", "cond_stage_model", "first_stage_model", "pose_model")


class _Placeholder:
    """Kayıt dosyasındaki bilinmeyen sınıflar (ör. pytorch-lightning geri çağrıları) için zararsız yer tutucu."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _LenientUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return _Placeholder


_lenient_pickle = types.ModuleType("lenient_pickle")
_lenient_pickle.Unpickler = _LenientUnpickler
_lenient_pickle.load = pickle.load
_lenient_pickle.__name__ = "pickle"


def load_checkpoint(path: str) -> dict:
    """PL 1.4 kaydı: pytorch-lightning taklit olduğundan içindeki PL sınıf başvuruları yer tutucuya çevrilir."""
    sd = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_lenient_pickle)
    return sd.get("state_dict", sd)


def load_model(config_path: str, ckpt: str, device: torch.device, half: bool = False):
    from omegaconf import OmegaConf
    from ldm.util import instantiate_from_config

    config = OmegaConf.load(config_path)
    model = instantiate_from_config(config.model)
    if ckpt:
        sd = load_checkpoint(ckpt)
        sd = sd.get("state_dict", sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if len(missing) > 0.5 * len(model.state_dict()):
            raise RuntimeError(f"ckpt bu modele uymuyor: {len(missing)} eksik anahtar")
        crit = [k for k in missing if not k.startswith("vgg.")]
        print(f"ckpt yüklendi: {len(missing)} eksik ({len(crit)} kritik), {len(unexpected)} fazla anahtar")
        if crit:
            print("kritik eksik örnekleri:", crit[:12])
            _fix_missing(model, crit)
    else:
        print("UYARI: ckpt yok — rastgele ağırlık (yalnız duman testi)")
    if hasattr(model, "vgg"):
        del model.vgg  # yalnız eğitim kaybı; ~80 MB GPU belleği
    if half:  # tek GPU'da CatVTON ile paylaşım: büyük ağlar fp16, difüzyon tabloları (betas…) fp32 kalır
        for name in HALF_PARTS:
            getattr(model, name).half()
    return model.to(device).eval()


def _img(path: str) -> Image.Image:
    return Image.open(path).convert("RGB").resize((S, S), Image.BICUBIC)


def _mask01(path: str, nearest: bool = False) -> np.ndarray:
    m = Image.open(path).convert("L").resize((S, S), Image.NEAREST if nearest else Image.BILINEAR)
    return np.asarray(m, dtype=np.float32) / 255.0


def _ref_crop(cloth: torch.Tensor, cm: np.ndarray, factor: float = 0.15) -> torch.Tensor:
    """Depodaki `mask2bbox` (rastgele 0.1–0.2 yerine sabit 0.15 genişletme) → 224×224 CLIP girdisi."""
    ys, xs = np.where(cm >= 0.5)
    if len(ys) == 0:
        crop = cloth
    else:
        up, down, left, right = ys.max(), ys.min(), xs.min(), xs.max()
        cy, cx = (up + down) // 2, (left + right) // 2
        up = int(min(up * (1 + factor) - cy * factor + 1, S))
        down = int(max(down * (1 + factor) - cy * factor, 0))
        left = int(max(left * (1 + factor) - cx * factor, 0))
        right = int(min(right * (1 + factor) - cx * factor + 1, S))
        crop = cloth[:, down:up, left:right]
    crop = T.Resize((224, 224), antialias=True)((crop + 1.0) / 2.0)
    return T.Normalize(CLIP_MEAN, CLIP_STD)(crop)


@torch.no_grad()
def run_job(model, sampler, job: dict, device: torch.device) -> str:
    d = job["dir"]
    p = lambda name: os.path.join(d, name)  # noqa: E731
    steps, seed, order = int(job.get("steps", 50)), int(job.get("seed", 23)), str(job.get("order", "1"))
    torch.manual_seed(seed)
    np.random.seed(seed)

    person = _norm(_img(p("person.png")))[None]
    inpaint = _norm(_img(p("inpaint.png")))[None].to(device)
    gen01 = torch.from_numpy(_mask01(p("mask.png")))[None, None]  # 1 = yeniden çizilecek
    keep = 1.0 - gen01                                              # depodaki inpaint_mask (1 = koru)
    skel = {k: _norm(_img(p(f"skel_{k}.png")))[None].to(device) for k in ("p", "cf", "cb")}
    cloth, refs = {}, {}
    for k in ("f", "b"):
        c = _norm(_img(p(f"cloth_{k}.png")))
        cloth[k] = c[None].to(device)
        refs[k] = _ref_crop(c, _mask01(p(f"cloth_mask_{k}.png"), nearest=True))[None]
    ref = refs["b"] if order == "3" else refs["f"]

    cuda = device.type == "cuda"
    with torch.autocast(device_type=device.type, enabled=cuda), model.ema_scope():
        c = model.get_learned_conditioning(ref.to(device, torch.float16 if cuda else torch.float32))
        c = model.proj_out(c)
        z_inpaint = model.get_first_stage_encoding(model.encode_first_stage(inpaint)).detach()
        keep_lat = T.Resize(list(z_inpaint.shape[-2:]), antialias=True)(keep).to(device)
        ts = torch.full((1,), 999, device=device, dtype=torch.long)
        start_code = model.q_sample(z_inpaint, ts)  # warp_feat = inpaint görüntüsü (test.py ile aynı)
        x_noisy = torch.cat((start_code, z_inpaint, keep_lat), dim=1)
        ehs_text = torch.zeros((1, 1, 768), device=device)
        ehs_p = model.pose_model(skel["p"])
        down_f, mid_f = model.local_controlnet(x_noisy, ts, encoder_hidden_states=ehs_text,
                                               controlnet_cond=cloth["f"], ehs_c=model.pose_model(skel["cf"]),
                                               ehs_p=ehs_p)
        down_b, mid_b = model.local_controlnet(x_noisy, ts, encoder_hidden_states=ehs_text,
                                               controlnet_cond=cloth["b"], ehs_c=model.pose_model(skel["cb"]),
                                               ehs_p=ehs_p)
        down = tuple(torch.cat((a, b), dim=1) for a, b in zip(down_f, down_b))
        samples, _ = sampler.sample(S=steps, conditioning=c, batch_size=1, shape=[4, S // 8, S // 8],
                                    verbose=False, unconditional_guidance_scale=1.0,
                                    unconditional_conditioning=None, eta=0.0, x_T=start_code,
                                    down_samples=down,
                                    test_model_kwargs={"inpaint_mask": keep_lat, "inpaint_image": z_inpaint})
        x = model.decode_first_stage(samples)
    x = torch.clamp((x.float().cpu() + 1.0) / 2.0, 0.0, 1.0)
    src = torch.clamp((person + 1.0) / 2.0, 0.0, 1.0)
    out = x * gen01 + (1.0 - gen01) * src
    arr = (out[0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    path = p("result.png")
    Image.fromarray(arr).save(path)
    return path


def main(argv=None):
    sys.stdout = sys.stderr  # kütüphane print'leri protokolü bozmasın
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/viton512.yaml")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--half", action="store_true", help="ağları fp16 tut (tek GPU'da bellek için)")
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    from ldm.models.diffusion.ddim import DDIMSampler

    t0 = time.time()
    model = load_model(a.config, a.ckpt, device, half=a.half and device.type == "cuda")
    sampler = DDIMSampler(model)
    print(f"MV-VTON hazır ({time.time() - t0:.0f} sn, {device})")
    send({"ready": True})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        t1 = time.time()
        try:
            out = run_job(model, sampler, json.loads(line), device)
            send({"ok": True, "out": out, "sec": round(time.time() - t1, 1)})
        except Exception as e:  # iş hatası süreci öldürmesin
            traceback.print_exc()
            send({"ok": False, "error": f"{type(e).__name__}: {e}"})
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
