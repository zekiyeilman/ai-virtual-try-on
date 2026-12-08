"""Koton ayrıştırıcı (sentetik sayfa; ağ yok). Yapı gerçek koton.com ürün sayfasından alınmıştır."""
import json

from vton.scraper.defacto import map_measurements
from vton.scraper.koton import (build_record, list_product_urls, parse_model, parse_size_table, product_id_of)


def _page(rows, sizes, model_item="", modal_items="", name="Wide Leg Pantolon", crumbs=("Kadın", "Giyim", "Pantolon"),
          desc="Fit: Regular Fit&amp;lt;br&amp;gt;Kumaş: %95 Pamuk, %5 Elastan"):
    bc = [{"@type": "ListItem", "position": 1, "name": "Anasayfa"}] + [
        {"@type": "ListItem", "position": i + 2, "name": c} for i, c in enumerate(crumbs)] + [
        {"@type": "ListItem", "position": len(crumbs) + 2, "name": name}]
    prod = {"@context": "https://schema.org", "@type": "Product", "name": name,
            "image": ["https://ktnimg2.mncdn.com/products/a.jpg", "https://ktnimg2.mncdn.com/products/b.jpg"]}
    head = "".join(f"<th>{s}</th>" for s in sizes)
    body = "".join(f'<tr> <td class="product-size-chart-info__label">{lab}</td>' + "".join(f"<td>{v}</td>" for v in vals)
                   + "</tr>" for lab, vals in rows)
    return (f'<script type="application/ld+json">{json.dumps({"@type": "BreadcrumbList", "itemListElement": bc})}</script>'
            f'<script type="application/ld+json">{json.dumps(prod)}</script>'
            f'<p>&lt;p&gt;{desc}&lt;/p&gt;</p>'
            f'<div class="product-info__list-item"><strong>Dış</strong> : %95 PAMUK, %5 ELASTAN </div>'
            f'{model_item}'
            '<table class="product-size-chart-info__table"> <thead> <tr> <th></th>' + head + '</tr> </thead> <tbody>'
            + body + '</tbody> </table>' + modal_items + '"base_code": "7WAK40008PW"')


PANTS_ROWS = [("Boy", [107, 107.5, 108]), ("Bel", [34.5, 36.5, 38.5]), ("Ön Ağ", [28.5, 29, 29.5]),
              ("Yan Boy", [106, 106.5, 107]), ("İç Boy", [0, 80, 0])]


def test_size_table_names_mapped_to_defacto_and_zero_dropped():
    t = parse_size_table(_page(PANTS_ROWS, ["34", "36", "38"]))
    assert set(t) == {"34", "36", "38"}
    assert t["36"]["Önden uzunluk"] == 106.5          # pantolonda Yan Boy, Boy'un önüne geçer
    assert t["34"]["Bel"] == 34.5 and t["38"]["Önden bel yüksekliği"] == 29.5
    assert "İç Boy" not in t["34"] and t["36"]["İç Boy"] == 80
    assert map_measurements(t["36"])["waist_width_cm"] == 36.5
    assert map_measurements(t["36"])["length_cm"] == 106.5


def test_model_info_variants():
    m = parse_model({"model bilgileri": "Jean: 27/32 Modelin Bedeni: S Boy: 176 / Bel: 59 / Göğüs: 79 / Kalça: 88"})
    assert m == {"height_cm": 176.0, "waist_cm": 59.0, "chest_cm": 79.0, "hip_cm": 88.0, "worn_size_raw": "S"}
    m = parse_model({"modelin olculeri": "Boy: 188 / Bel: 78 / Göğüs: 99 / Kalça: 96", "modelin bedeni": "M"})
    assert m["worn_size_raw"] == "M" and m["chest_cm"] == 99.0
    assert parse_model({"model bilgileri": "Jean: 27/32"})["worn_size_raw"] == "27/32"
    assert parse_model({})["worn_size_raw"] is None


def test_build_record_schema_matches_defacto():
    model = ('<div class="product-info__list-item"><strong>Model Bilgileri</strong> :<br> Modelin Bedeni: 36 <br> '
             'Boy: 176 / Bel: 59 / Göğüs: 79 / Kalça: 88 </div>')
    url = "https://www.koton.com/wide-leg-pantolon-siyah-4158104-1/"
    rec = build_record(_page(PANTS_ROWS, ["34", "36", "38"], model_item=model), url)
    assert rec["source"] == "koton" and rec["product_id"] == "koton_4158104"
    assert (rec["category"], rec["sub_category"]) == ("lower_body", "pants")
    assert rec["gender"] == "Kadın" and rec["demografi"] == "kadin"
    assert rec["model_gt"]["height_cm"] == 176.0 and rec["model_gt"]["worn_size_raw"] == "36"
    gg = rec["garment_gt"]
    assert gg["fit_type"] == "Regular" and gg["elastane_pct"] == 5.0
    assert gg["waist_width_cm"] == 36.5 and gg["measured_size_raw"] == "36"   # mankenin bedenindeki ölçü
    assert rec["fit_type_app"].startswith("Regular") and rec["garment_type"].startswith("Alt Giyim - Pantolon")
    assert [p["url"] for p in rec["pictures"]][0].endswith("/a.jpg")
    assert rec["product_code"] == "7WAK40008PW" and rec["olcumler"]["manken_boy"] == 176.0


def test_letter_worn_size_matches_numeric_table_row():
    model = ('<div class="product-info__list-item"><strong>Model Bilgileri</strong> :<br> Jean: 27/32 Modelin Bedeni: S '
             '<br> Boy: 176 / Bel: 59 / Göğüs: 79 / Kalça: 88 </div>')
    rec = build_record(_page(PANTS_ROWS, ["34", "36", "38"], model_item=model),
                       "https://www.koton.com/palazzo-pantolon-4158104-1/")
    assert rec["model_gt"]["worn_size"] == "S"
    assert rec["garment_gt"]["measured_size_raw"] == "36" and rec["garment_gt"]["waist_width_cm"] == 36.5


def test_men_top_and_kid_detection():
    rows = [("Boy", [69, 70]), ("Göğüs", [48, 50]), ("Omuz", [44, 45.5])]
    rec = build_record(_page(rows, ["S", "M"], name="Slim Fit Tişört", crumbs=("Erkek", "Giyim", "Tişört"),
                             desc="Fit: Slim Fit"), "https://www.koton.com/slim-fit-tisort-4233786/")
    assert rec["gender"] == "Erkek" and rec["category"] == "upper_body" and rec["garment_gt"]["fit_type"] == "Slim"
    assert rec["size_table"]["M"] == {"Önden uzunluk": 70, "Göğüs": 50, "Omuz": 45.5}
    kid = build_record(_page(rows, ["S", "M"], crumbs=("Kız Çocuk", "Giyim", "Tişört")),
                       "https://www.koton.com/tisort-4000001/")
    assert kid["demografi"] == "cocuk"


def test_listing_and_product_id():
    page = ('<a href="/pamuklu-tisort-bordo-4156027/">x</a><a href="/kadin-tisort/">k</a>'
            '<a href="/pamuklu-tisort-bordo-4156027/">tekrar</a><a href="/palazzo-pantolon-4158104-1/">y</a>')
    urls = list_product_urls(page)
    assert urls == ["https://www.koton.com/pamuklu-tisort-bordo-4156027/",
                    "https://www.koton.com/palazzo-pantolon-4158104-1/"]
    assert [product_id_of(u) for u in urls] == ["4156027", "4158104"]
    assert product_id_of("https://www.koton.com/kadin-tisort/") is None


def test_crawl_waits_on_block_then_resumes(monkeypatch):
    """403'te: aynı kimlikle artan sürelerle bekleyip yeniden dener; engel kalkınca kategoriye devam eder."""
    from vton.scraper import koton

    calls = {"collect": 0}
    sleeps = []

    class FakeScraper:
        def __init__(self, **kw):
            pass

        def known_ids(self):
            return set()

        def collect_product_urls(self, cat, limit=None, skip_ids=()):
            calls["collect"] += 1
            if calls["collect"] <= 2:
                raise koton.KotonAccessError("HTTP 403: test")
            return ["u1"]

        def build_dataset(self, urls, overwrite=False):
            return ["p"] * len(urls)

    monkeypatch.setattr(koton, "KotonScraper", FakeScraper)
    monkeypatch.setattr(koton.time, "sleep", lambda s: sleeps.append(s))
    assert koton.main(["--category", "kadin-etek", "--wait-on-block"]) == 0
    assert calls["collect"] == 3
    assert sleeps == [koton.BLOCK_WAIT_MIN[0] * 60, koton.BLOCK_WAIT_MIN[1] * 60]


def test_crawl_gives_up_after_all_waits(monkeypatch):
    from vton.scraper import koton

    class Blocked:
        def __init__(self, **kw):
            pass

        def known_ids(self):
            return set()

        def collect_product_urls(self, *a, **k):
            raise koton.KotonAccessError("HTTP 403: test")

    sleeps = []
    monkeypatch.setattr(koton, "KotonScraper", Blocked)
    monkeypatch.setattr(koton.time, "sleep", lambda s: sleeps.append(s))
    assert koton.main(["--category", "kadin-etek", "--wait-on-block"]) == 0
    assert len(sleeps) == len(koton.BLOCK_WAIT_MIN)
    assert koton.main(["--category", "kadin-etek"]) == 0          # bayraksız: eskisi gibi hemen durur
    assert len(sleeps) == len(koton.BLOCK_WAIT_MIN)
