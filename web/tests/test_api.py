import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(env):
    from web.backend import config
    from web.backend.app import create_app
    from web.backend.store import get_store
    config.ensure_dirs()
    st = get_store()
    # küçük sentetik veri: bir profil, bir ürün, bir tohum deneme
    d = config.TRYON_DIR / "p1_u1_M"
    d.mkdir(parents=True)
    img = np.full((80, 60, 3), 200, np.uint8)
    for v in ("on", "arka", "yan"):
        cv2.imwrite(str(d / f"result_{v}.jpg"), img)
        cv2.imwrite(str(d / f"heat_{v}.jpg"), img)
    st.put("profiles", "u1", {"id": "u1", "name": "Test", "gender": "Kadın", "height": 165.0, "chest": 90.0,
                              "waist": 70.0, "hips": 95.0, "photos": {}, "mannequin": {"status": "none"}})
    st.put("products", "p1", {"id": "p1", "name": "Tişört", "category": "ust", "source": "Test", "thumb": None,
                              "sizes": ["S", "M"], "analysis": {}, "fit": "x", "stretch": "y"})
    st.put("tryons", "p1_u1_M", {"id": "p1_u1_M", "product_id": "p1", "profile_id": "u1", "size": "M",
                                 "dir": "tryons/p1_u1_M", "created_at": "2026-01-01T00:00:00",
                                 "files": {"result": {v: f"result_{v}.jpg" for v in ("on", "arka", "yan")},
                                           "heat": {v: f"heat_{v}.jpg" for v in ("on", "arka", "yan")}}})
    st.set_value("active_profile", "u1")
    return TestClient(create_app(False))


def test_health_state(client):
    assert client.get("/api/health").json()["ok"]
    s = client.get("/api/state").json()
    assert s["active_profile"] == "u1" and s["counts"]["tryons"] == 1


def test_wardrobe_wishlist_outfit_diary(client):
    assert client.put("/api/wardrobe/p1", json={"owned": True}).status_code == 200
    assert client.get("/api/wardrobe").json()[0]["entry"]["owned"] is True
    assert client.put("/api/wishlist/p1").status_code == 200
    o = client.post("/api/outfits", json={"name": "A", "items": [{"product_id": "p1", "size": "M"}]}).json()
    assert o["items"][0]["tryon_id"] == "p1_u1_M"
    assert client.put("/api/diary/2026-03-04", json={"outfit_id": o["id"], "note": "n"}).json()["note"] == "n"
    assert client.get("/api/diary?month=2026-03").json()["entries"][0]["outfit_name"] == "A"
    assert client.delete(f"/api/outfits/{o['id']}").json()["ok"]
    assert client.put("/api/diary/bozuk", json={}).status_code == 400


def test_profile_photo_upload_marks_stale(client):
    ok, buf = cv2.imencode(".jpg", np.full((40, 30, 3), 128, np.uint8))
    r = client.post("/api/profiles/u1/photos/on", files={"file": ("a.jpg", buf.tobytes(), "image/jpeg")})
    assert r.status_code == 200 and r.json()["has_photos"]["on"]
    assert client.post("/api/profiles/u1/photos/bozuk", files={"file": ("a.jpg", buf.tobytes())}).status_code == 400
    assert client.post("/api/profiles/u1/mannequin").status_code == 400     # üç fotoğraf yok


def test_fake_tryon_job_end_to_end(client):
    r = client.post("/api/tryons", json={"product_id": "p1", "size": "S"})
    assert r.status_code == 200
    jid = r.json()["id"]
    for _ in range(120):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    assert j["status"] == "done", j
    assert {t["size"] for t in client.get("/api/tryons").json()} == {"M", "S"}


def test_spa_fallback_not_swallowing_api(client):
    assert client.get("/api/yok").status_code in (404, 405)
