"""Bağlantıdan çekme: site erişimi kısıtlarsa net Türkçe hata (engel aşılmaya çalışılmaz, tekrar denenmez)."""
import contextlib
import json

from web.backend.workers import fetch


def test_blocked_site_gives_turkish_error(tmp_path, monkeypatch):
    class DeFactoAccessError(RuntimeError):
        pass

    def boom(url):
        raise DeFactoAccessError("Sayfa yüklenemedi veya erişim engellendi")

    monkeypatch.setattr(fetch, "goruntu_lock", lambda **kw: contextlib.nullcontext())
    monkeypatch.setattr("vton.scraper.defacto.defacto_otonom_boru_hatti", boom)
    inp, out, prog = tmp_path / "i.json", tmp_path / "o.json", tmp_path / "p.json"
    inp.write_text(json.dumps({"url": "https://www.defacto.com.tr/yok-urun-9999999"}), encoding="utf-8")
    assert fetch.main([str(inp), str(out), str(prog)]) == 1
    assert "erişimi kısıtlıyor" in json.loads(out.read_text(encoding="utf-8"))["error"]
