"""Trendyol kazıyıcısının tarayıcısız (düz HTML) ayrıştırması — ağ isteği yapmaz."""
import json

from vton.scraper.trendyol import TrendyolOtonomScraper as T

LD = {
    "@context": "https://schema.org", "@type": "Product", "name": "Oversize Örme T-Shirt",
    "image": {"@type": "ImageObject", "contentUrl": [
        "https://cdn.dsmcdn.com/ty1/prod/a/1_org_zoom.jpg",
        "https://cdn.dsmcdn.com/mnresize/128/192/ty1/prod/a/2.jpg",
        "https://cdn.dsmcdn.com/ty1/prod/a/1_org_zoom.jpg"]},
    "audience": {"@type": "PeopleAudience", "suggestedGender": "female"},
    "additionalProperty": [{"name": "Kalıp", "unitText": "Oversize"}, {"name": "Model Boyu", "unitText": "1.76"},
                           {"name": "Model Bedeni", "unitText": "S"}],
}
HTML = f'<html><script type="application/ld+json">{json.dumps(LD)}</script></html>'


def test_ld_product_images_and_attributes():
    p = T._ld_product(HTML)
    assert p["name"] == "Oversize Örme T-Shirt"
    imgs = T._ld_images(p)
    assert len(imgs) == 2                                   # tekrar eden görsel bir kez
    assert "mnresize/1200/1800" in imgs[1]                  # küçük önizleme yüksek çözünürlüğe çevrilir
    attrs = T._ld_attributes(p)
    assert attrs["Kalıp"] == "Oversize" and attrs["Model Bedeni"] == "S"
    assert T._attr_measurements(attrs) == {"manken_boy": 176.0}


def test_no_ld_json_returns_empty():
    assert T._ld_product("<html></html>") == {}
    assert T._ld_images({}) == []
