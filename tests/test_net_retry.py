"""Geçici ağ hatası (DNS getaddrinfo, zaman aşımı) HD sunucu çağrısını hemen düşürmemeli."""
import socket

import pytest

from vton import inference_api as api


def test_transient_dns_error_is_retried(monkeypatch):
    monkeypatch.setattr(api.time, "sleep", lambda s: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise socket.gaierror(11001, "getaddrinfo failed")
        return "ok"

    assert api.with_net_retry(flaky, what="test") == "ok" and len(calls) == 3


def test_non_network_error_is_not_retried(monkeypatch):
    monkeypatch.setattr(api.time, "sleep", lambda s: None)
    calls = []

    def broken():
        calls.append(1)
        raise ValueError("bad endpoint argument")

    with pytest.raises(ValueError):
        api.with_net_retry(broken, what="test")
    assert len(calls) == 1


def test_server_kind_failure_is_not_cached_as_idm(monkeypatch):
    """Belirlenemeyen sunucu önbelleğe 'IDM' diye yazılmamalı; sonraki çağrı yeniden sorar."""
    monkeypatch.setattr(api.time, "sleep", lambda s: None)
    monkeypatch.setattr(api, "_SERVER_KIND_CACHE", {})
    state = {"up": False}

    class FakeClient:
        def __init__(self, url, verbose=False):
            if not state["up"]:
                raise socket.gaierror(11001, "getaddrinfo failed")

        def view_api(self, **kw):
            return {"named_endpoints": {api.CATVTON_API_NAME: {}}}

    import gradio_client
    monkeypatch.setattr(gradio_client, "Client", FakeClient)
    assert api.is_catvton_server("https://x.gradio.live") is False
    state["up"] = True
    assert api.is_catvton_server("https://x.gradio.live") is True


def test_short_internet_outage_is_survived(monkeypatch):
    """Gerçek vaka (2026-12-01): ev interneti ~1 dk koptu; 3 deneme/18 sn yetmedi, poplin elbisenin arka ve yanı
    yerel motora düştü. ~2,5 dk katlanarak artan bekleme (en çok 60 sn) kopmayı atlatır."""
    waits = []
    monkeypatch.setattr(api.time, "sleep", lambda s: waits.append(s))
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 7:
            raise socket.gaierror(11001, "getaddrinfo failed")
        return "ok"

    assert api.with_net_retry(flaky, what="test") == "ok"
    assert sum(waits) >= 120 and max(waits) <= 60
