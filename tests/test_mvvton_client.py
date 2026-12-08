"""MV-VTON istemcisi ve Kaggle sunucu yardımcıları (sentetik; model ve ağ yok)."""
import importlib.util
import os
import re
import zipfile
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from vton.mvvton_client import (COLORS, MV_FILES, build_bundle, coco18_from_mediapipe, draw_openpose,
                                synthetic_worn_keypoints)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KAGGLE = os.path.join(ROOT, "colab", "kaggle")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(KAGGLE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _landmarks(vis_r_elbow=1.0):
    lm = [SimpleNamespace(x=0.5, y=0.5, visibility=1.0) for _ in range(33)]
    lm[11] = SimpleNamespace(x=0.6, y=0.3, visibility=1.0)   # sol omuz (kişinin solu)
    lm[12] = SimpleNamespace(x=0.4, y=0.3, visibility=1.0)   # sağ omuz
    lm[14] = SimpleNamespace(x=0.38, y=0.45, visibility=vis_r_elbow)
    return SimpleNamespace(landmark=lm)


def test_coco18_mapping_neck_and_occlusion():
    kp = coco18_from_mediapipe(_landmarks(), 100, 200)
    assert np.allclose(kp[1], [50, 60])          # boyun = omuz ortası
    assert np.allclose(kp[2], [40, 60])          # OpenPose 2 = sağ omuz = MediaPipe 12
    assert np.allclose(kp[5], [60, 60])
    hidden = coco18_from_mediapipe(_landmarks(vis_r_elbow=0.1), 100, 200)
    assert np.all(np.isnan(hidden[3]))           # görünmeyen dirsek çizilmez


def test_draw_openpose_limb_colored_background_black():
    kp = np.full((18, 2), np.nan, np.float32)
    kp[2], kp[3] = (100, 100), (100, 300)        # sağ omuz → sağ dirsek (uzuv 2: renk 255,85,0 RGB)
    img = draw_openpose(kp, 400, 400)
    assert img[200, 100].sum() > 0 and img[200, 100, 0] > img[200, 100, 2]
    assert img[200, 300].sum() == 0 and img[20, 20].sum() == 0
    assert tuple(img[100, 100]) != (0, 0, 0)
    assert len(COLORS) == 18


def _tee_mask(h=1024, w=768):
    m = np.zeros((h, w), bool)
    m[200:700, 260:510] = True       # gövde
    m[210:360, 170:260] = True       # yenler
    m[210:360, 510:600] = True
    return m


def test_synthetic_skeleton_front_vs_back():
    m = _tee_mask()
    f = synthetic_worn_keypoints(m, "front")
    b = synthetic_worn_keypoints(m, "back")
    assert f[2, 0] < f[5, 0] and b[2, 0] > b[5, 0]          # önde kişinin sağı görüntünün solunda
    assert np.isfinite(f[0]).all() and np.isnan(b[0]).all()  # arkada yüz görünmez
    assert 200 <= f[2, 1] < 260                              # omuzlar yakanın hemen altında
    assert f[8, 1] > f[2, 1] and abs((f[5, 0] - f[2, 0]) - 0.9 * 250) < 2
    assert np.isnan(synthetic_worn_keypoints(np.zeros((50, 50), bool))).all()


def test_build_bundle_files_frame_and_cloth_background(tmp_path):
    person = np.full((1200, 900, 3), 120, np.uint8)
    inpaint = person.copy()
    mask = np.zeros((1200, 900), np.uint8)
    mask[300:800, 300:600] = 200
    front = np.full((1800, 1200, 3), 40, np.uint8)
    no_pose = lambda img: np.full((18, 2), np.nan, np.float32)  # noqa: E731  askı fotoğrafı: manken yok

    def gmask(img, _gt):
        g = np.zeros(img.shape[:2], bool)
        g[300:700, 250:520] = True
        return g

    zp = str(tmp_path / "b.zip")
    box = build_bundle(person, inpaint, mask, front, None, "Üst Giyim", zp, pose_fn=no_pose, garment_mask_fn=gmask)
    assert box == (0, 0, 768, 1024)
    z = zipfile.ZipFile(zp)
    assert sorted(z.namelist()) == sorted(MV_FILES)
    z.extractall(tmp_path)
    for f in MV_FILES:
        assert cv2.imread(str(tmp_path / f)).shape == (1024, 768, 3)
    cloth = cv2.imread(str(tmp_path / "cloth_f.png"))
    assert tuple(cloth[50, 50]) == (255, 255, 255) and tuple(cloth[500, 400]) == (40, 40, 40)
    m = cv2.imread(str(tmp_path / "mask.png"), 0)
    assert set(np.unique(m)) <= {0, 255}
    assert cv2.imread(str(tmp_path / "skel_cf.png")).sum() > 0   # manken yok → kıyafetten hayali iskelet


def test_server_bundle_contract_and_missing_file(tmp_path):
    srv = _load("vton_server")
    assert tuple(srv.MV_FILES) == tuple(MV_FILES)
    zp = tmp_path / "eksik.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("person.png", b"x")
    with pytest.raises(ValueError):
        srv.unpack_bundle(str(zp))


def test_worker_env_disables_jax_and_tf(tmp_path, monkeypatch):
    """Kaggle'daki yeni JAX, diffusers 0.20'yi çökertir (jax.random.KeyArray yok) → işçide Flax/TF kapalı."""
    srv = _load("vton_server")
    seen = {}

    def fake_popen(cmd, env=None, **kw):
        seen.update(env)
        raise OSError("başlatma yok (test)")

    monkeypatch.setattr(srv.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("USE_FLAX", "AUTO")
    with pytest.raises(OSError):
        srv.MVVTONWorker("repo", "deps", "stubs", "", device="cpu", log_path=str(tmp_path / "w.log"))
    assert seen["USE_FLAX"] == "0" and seen["USE_TF"] == "0" and seen["USE_TORCH"] == "1"


# MV-VTON deposundaki (commit 0c364fc) özgün satırlar: yamaların her biri tam bir kez eşleşmeli
ORIGINAL_SNIPPETS = {
    "ldm/models/diffusion/ddpm.py": (
        '        unet = UNet2DConditionModel.from_pretrained(\n'
        '            "/mnt/pfs-mc0p4k/cvg/team/didonglin/why/my_huggingface/Paint-by-Example", subfolder="unet")\n'
        '        self.vgg.load_state_dict(torch.load("models/vgg/vgg19_conv.pth", map_location="cpu"))\n'),
    "ldm/modules/encoders/modules.py": (
        "        self.transformer = CLIPVisionModel.from_pretrained("
        "'/mnt/pfs-mc0p4k/cvg/team/didonglin/why/my_huggingface/clip-vit-large-patch14/')\n"),
    "ldm/models/diffusion/ddim.py": (
        '            if attr.device != torch.device("cuda"):\n'
        '                attr = attr.to(torch.device("cuda"))\n'),
}


def test_checkpoint_with_unimportable_lightning_class_loads(tmp_path, monkeypatch):
    """PL kaydı geri çağrı sınıfını anahtar olarak saklar; taklit PL ortamında yükleme düşmemeli."""
    import sys
    import types

    import torch

    fake = types.ModuleType("fake_pl_callbacks")

    class ModelCheckpoint:
        def __init__(self):
            self.best = 1.0

    ModelCheckpoint.__module__ = "fake_pl_callbacks"
    ModelCheckpoint.__qualname__ = "ModelCheckpoint"
    fake.ModelCheckpoint = ModelCheckpoint
    monkeypatch.setitem(sys.modules, "fake_pl_callbacks", fake)
    path = tmp_path / "x.ckpt"
    torch.save({"state_dict": {"w": torch.ones(2)}, "callbacks": {ModelCheckpoint: {"best": 1}},
                "obj": ModelCheckpoint()}, path)
    monkeypatch.delitem(sys.modules, "fake_pl_callbacks")
    worker = _load("mvvton_worker")
    sd = worker.load_checkpoint(str(path))
    assert torch.equal(sd["w"], torch.ones(2))


def test_ckpt_archives_are_unpacked_to_loadable_torch_file(tmp_path):
    """Kaggle'da inen mvg.ckpt gzip ile başlıyordu (\\x1f): gzip / tar.gz / zip açılmalı, torch dosyası kalmalı."""
    import gzip
    import io
    import tarfile

    import torch

    setup = _load("mvvton_setup")
    raw = tmp_path / "raw.ckpt"
    torch.save({"state_dict": {"w": torch.arange(3.0)}}, raw, _use_new_zipfile_serialization=False)
    data = raw.read_bytes()

    g = tmp_path / "g.ckpt"
    g.write_bytes(gzip.compress(data))
    t = tmp_path / "t.ckpt"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("checkpoint/mvg.ckpt")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    t.write_bytes(buf.getvalue())
    for p in (raw, g, t):
        setup.normalize_ckpt(str(p), min_mb=0)
        assert p.read_bytes()[:1] == b"\x80"
        sd = torch.load(p, map_location="cpu", weights_only=False)["state_dict"]
        assert torch.equal(sd["w"], torch.arange(3.0))
    html = tmp_path / "h.ckpt"
    html.write_bytes(b"<!DOCTYPE html><html>quota</html>")
    with pytest.raises(RuntimeError):
        setup.normalize_ckpt(str(html), min_mb=0)


def test_setup_patches_match_original_source_once():
    setup = _load("mvvton_setup")
    for rel, pattern, _repl in setup.PATCHES:
        assert len(re.findall(pattern, ORIGINAL_SNIPPETS[rel])) == 1, (rel, pattern)
