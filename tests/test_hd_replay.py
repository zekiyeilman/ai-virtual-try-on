"""GPU sunucusu yokken ısı haritası/öneri yeniden üretimi: önceki HD render'ı yeniden kullanma (VTON_HD_REPLAY_DIR)."""
import os


def test_hd_replay_path_only_when_env_dir_has_the_view(tmp_path, monkeypatch):
    from vton.engine import hd_replay_path

    out = os.path.join("goruntu", "temp_result_on_HD_RENDER.jpg")
    monkeypatch.delenv("VTON_HD_REPLAY_DIR", raising=False)
    assert hd_replay_path(out) is None
    monkeypatch.setenv("VTON_HD_REPLAY_DIR", str(tmp_path))
    assert hd_replay_path(out) is None                      # o görünümün kaydı yok → normal akış
    (tmp_path / "temp_result_on_HD_RENDER.jpg").write_bytes(b"x")
    assert hd_replay_path(out) == str(tmp_path / "temp_result_on_HD_RENDER.jpg")
