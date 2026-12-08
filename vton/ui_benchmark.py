"""Gradio sekmesi: DeFacto doğrulama veri seti, hedefe uzaklık, yöntem karşılaştırması ve ürün arama.

app.py içinde `build_benchmark_tab(demo)` bir `gr.Tab` bağlamında çağrılır. Ağır işler (kazıma, benchmark,
eğitim) yalnız düğmeye basılınca çalışır; sekme açılışta son kaydedilmiş sonuçları dosyadan gösterir.

Not: Gradio 6'da ana uygulamanın gizli sekmesinde (a) iç içe `gr.Tabs` ve (b) veri yüklü `gr.Dataframe`,
sekme açıldığında tarayıcıyı kilitliyordu (headless Chrome ile yeniden üretildi). Bu yüzden tablolar `gr.HTML`,
grafik `gr.Plot` (matplotlib), alt bölümler `gr.Accordion` ile kurulur.
"""
from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import gradio as gr
import pandas as pd

from .evaluation import MEASURE_TR, accuracy_summary, format_console, grouped_accuracy, iter_products, run_benchmark
from .paths import PROJECT_ROOT
from .scraper.defacto import DEFACTO_DATASET_DIR

OUT_DIR = PROJECT_ROOT / "out" / "benchmark"
CATEGORY_TR = {"upper_body": "Üst giyim", "lower_body": "Alt giyim", "full_body": "Elbise/Tulum"}
METHOD_COLORS = {"physics": "#94a3b8", "physics_cal": "#64748b", "ml": "#f59e0b", "anchor_nophoto": "#818cf8", "anchor_photo": "#4f46e5",
                 "anchor_emb": "#0d9488", "anchor_names": "#0891b2", "anchor_names_knn": "#059669"}
METHOD_NAMES = {"physics": "Fizik (eski)", "ml": "ML düzeltme", "anchor_photo": "Manken Bedeni + Beden Farkı (yeni)"}

CSS = """
.acc-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:4px 0 8px}
.acc-card{border-radius:12px;padding:14px 16px;border:1px solid var(--border-color-primary);
  background:var(--block-background-fill)}
.acc-card .t{font-size:13px;opacity:.8;margin-bottom:4px}
.acc-card .v{font-size:30px;font-weight:700;line-height:1.1}
.acc-card .s{font-size:12px;opacity:.75;margin-top:4px}
.acc-good .v,.acc-table td.acc-good{color:#16a34a}.acc-mid .v,.acc-table td.acc-mid{color:#d97706}
.acc-bad .v,.acc-table td.acc-bad{color:#dc2626}.acc-na .v{opacity:.5}
.acc-table-wrap{max-height:420px;overflow:auto;border:1px solid var(--border-color-primary);border-radius:10px}
.acc-table{width:100%;border-collapse:collapse;font-size:13px}
.acc-table th{position:sticky;top:0;background:var(--background-fill-secondary);text-align:left;
  padding:8px 10px;font-weight:600;border-bottom:1px solid var(--border-color-primary)}
.acc-table td{padding:6px 10px;border-bottom:1px solid var(--border-color-primary)}
.acc-table td.num{text-align:right;font-variant-numeric:tabular-nums}
.acc-table td.acc-good,.acc-table td.acc-mid,.acc-table td.acc-bad{font-weight:600}
.acc-empty{opacity:.7;padding:12px}
.fit-sum{border:1px solid var(--border-color-primary);border-radius:12px;padding:12px 14px}
.fit-sum .warn{border-radius:8px;padding:8px 12px;margin:0 0 10px;font-weight:600;color:#fff}
"""


# ---------------------------------------------------------------------------
# Veri yükleme / biçimlendirme
# ---------------------------------------------------------------------------
def _num(v) -> Optional[float]:
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _load_comparisons() -> List[Dict[str, object]]:
    path = OUT_DIR / "garment_comparisons.csv"
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    for r in rows:
        for k in ("gt_cm", "pred_cm", "err_cm", "abs_pct", "size_step", "elastane_pct"):
            r[k] = _num(r.get(k))
        r["hit5"] = str(r.get("hit5")).lower() in ("true", "1")
    return rows


def _load_summary() -> Dict[str, object]:
    path = OUT_DIR / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _level(value: Optional[float], good: float, mid: float) -> str:
    if value is None:
        return "acc-na"
    return "acc-good" if value >= good else ("acc-mid" if value >= mid else "acc-bad")


# Sütun adı → (iyi, orta) eşikleri: bu sütunlar renklendirilir
_COLORED = {"±%5 isabet (%)": (70, 40), "Ort. % doğruluk": (95, 88)}


def html_table(df: pd.DataFrame, empty: str = "Veri yok.") -> str:
    if df is None or df.empty:
        return f'<div class="acc-empty">{html.escape(empty)}</div>'
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = []
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            is_num = isinstance(v, (int, float)) and not isinstance(v, bool)
            cls = ["num"] if is_num else []
            if c in _COLORED and is_num:
                cls.append(_level(_num(v), *_COLORED[c]))
            txt = "—" if v is None or (is_num and math.isnan(float(v))) else (f"{v:g}" if is_num else str(v))
            cells.append(f'<td class="{" ".join(cls)}">{html.escape(txt)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="acc-table-wrap"><table class="acc-table"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _group_table(rows: Sequence[Dict[str, object]], second: str) -> str:
    groups = grouped_accuracy(rows, ("category", second))
    df = pd.DataFrame([{
        "Kategori": CATEGORY_TR.get(str(g["category"]), g["category"]),
        ("Ölçü" if second == "measure" else "Kalıp"): MEASURE_TR.get(str(g[second]), g[second]),
        "n": g["n"], "±%5 isabet (%)": g["hit5_pct"], "Ort. % doğruluk": g["pct_accuracy"],
        "MAE (cm)": g["mae_cm"], "Sapma (cm)": g["bias_cm"],
    } for g in groups])
    return html_table(df, "Henüz sonuç yok — 'Doğruluğu Hesapla'ya basın.")


# ---------------------------------------------------------------------------
# Hedef paneli ve grafik
# ---------------------------------------------------------------------------
def goal_panel(methods: Dict[str, object]) -> str:
    """'Hedefimiz ne, ne kadar yakınız?' — yöntem başına ilerleme çubuğu + hedef çizgisi."""
    target = float((methods or {}).get("target_hit5", 80.0))
    expl = ("<p style='margin:0 0 10px'><b>Hedef:</b> ölçü tablosu olmayan bir üründe (Trendyol, yüklenen görsel) "
            "seçilen bedenin ölçüsünü <b>gerçeğin ±%5'i içinde</b> tahmin etmek. ±%5 ≈ iki komşu beden arasındaki "
            "fark: bu bandın içindeki tahmin <b>doğru bedeni</b> gösterir, dışındaki kullanıcıyı komşu bedene "
            f"yönlendirebilir. Hedef: ölçümlerin <b>%{target:.0f}</b>'i bu bantta. DeFacto gibi ölçü tablosu veren "
            "ürünlerde tahmine gerek yok — gerçek tablo kullanılır.</p>")
    if not methods:
        return expl + "<div class='acc-empty'>Henüz karşılaştırma yok — <b>③ Modelleri Eğit</b>'e basın.</div>"
    bars = []
    for m in methods.get("methods", []):
        v = _num(m.get("hit5_pct")) or 0.0
        col = METHOD_COLORS.get(m["key"], "#64748b")
        gap = target - v
        bars.append(
            "<div style='margin:8px 0'><div style='display:flex;justify-content:space-between;font-size:13px'>"
            f"<span><b>{html.escape(m['name'])}</b></span><span>%{v:.1f} isabet · ort. hata {m.get('mae_cm', '—')} cm"
            f"{'' if gap <= 0 else f' · hedefe {gap:.1f} puan'}</span></div>"
            "<div style='position:relative;height:16px;background:var(--background-fill-secondary);border-radius:8px'>"
            f"<div style='width:{min(v, 100):.1f}%;height:100%;background:{col};border-radius:8px'></div>"
            f"<div style='position:absolute;left:{target:.0f}%;top:-3px;bottom:-3px;border-left:2px dashed #dc2626'></div>"
            "</div></div>")
    foot = (f"<div style='font-size:12px;opacity:.75;margin-top:6px'>Kırmızı kesikli çizgi = hedef %{target:.0f}. "
            f"{methods.get('n_products')} ürün · {methods.get('n_rows')} ölçüm · fotoğraf ölçümü "
            f"{methods.get('photo_ok_products')} üründe geçerli. "
            + ("Sonuçlar 5 katlı kalıp bazlı çapraz doğrulama: her ürün, onu ve aynı ölçü tablosunu paylaşan "
               "ürünleri (renk varyantları, ortak kalıp) hiç görmemiş bir modelle tahmin edildi.</div>"
               if methods.get("cv_group") == "pattern" else
               "Sonuçlar 5 katlı ürün bazlı çapraz doğrulama: her ürün, onu hiç görmemiş bir modelle tahmin edildi.</div>"))
    return expl + "".join(bars) + foot


_MEASURE_ORDER = [("upper_body", "chest_width_cm"), ("upper_body", "length_cm"), ("lower_body", "waist_width_cm"),
                  ("lower_body", "hip_width_cm"), ("lower_body", "length_cm"), ("full_body", "chest_width_cm"),
                  ("full_body", "waist_width_cm"), ("full_body", "hip_width_cm"), ("full_body", "length_cm")]


def method_bar_figure(methods: Dict[str, object]):
    """Ölçü başına ±%5 isabet: üç yöntem yan yana, hedef çizgisi. Uzun çubuk = daha iyi."""
    import numpy as np
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.0, 5.0), dpi=100, layout="constrained")
    ax = fig.add_subplot()
    by = (methods or {}).get("by_measure") or {}
    if not by:
        ax.text(0.5, 0.5, "Henüz veri yok — ③ Modelleri Eğit", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return fig
    lookup = {k: {(g["category"], g["measure"]): g for g in v} for k, v in by.items()}
    keys = [k for k in _MEASURE_ORDER if (lookup.get("physics", {}).get(k, {}).get("n") or 0) >= 20]
    labels = [f"{CATEGORY_TR[c]} · {MEASURE_TR[m]}" for c, m in keys]
    y = np.arange(len(keys))
    h = 0.26
    for i, mk in enumerate(("physics", "ml", "anchor_photo")):
        vals = [float(lookup.get(mk, {}).get(k, {}).get("hit5_pct") or 0) for k in keys]
        bars = ax.barh(y + (i - 1) * h, vals, height=h, color=METHOD_COLORS[mk], label=METHOD_NAMES[mk])
        if mk == "anchor_photo":
            for b, v in zip(bars, vals):
                ax.text(v + 1, b.get_y() + b.get_height() / 2, f"%{v:.0f}", va="center", fontsize=8)
    target = float(methods.get("target_hit5", 80))
    ax.axvline(target, color="#dc2626", ls="--", lw=1.5, label=f"Hedef %{target:.0f}")
    ax.set_yticks(y, labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Gerçek ölçünün ±%5'i içindeki tahminler (%) — uzun çubuk daha iyi")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    return fig


# ---------------------------------------------------------------------------
# Veri seti, ürün arama
# ---------------------------------------------------------------------------
def dataset_overview() -> Tuple[str, str]:
    prods = list(iter_products(DEFACTO_DATASET_DIR))
    if not prods:
        return "**Veri seti boş.** Kategori seçip *Veri Topla*'ya basın.", ""
    df = pd.DataFrame([{"Kategori": CATEGORY_TR.get(g["category"], g["category"]),
                        "Kalıp": g["garment_gt"].get("fit_type"), "Ürün": 1} for _, g in prods])
    pivot = df.groupby(["Kategori", "Kalıp"], as_index=False)["Ürün"].sum()
    n_sizes = sum(len(g.get("size_table") or {}) for _, g in prods)
    return f"**{len(prods)} ürün**, {n_sizes} beden satırı", html_table(pivot)


def _product_index() -> List[Dict[str, str]]:
    from .scraper.defacto import norm_tr

    out = []
    for pdir, gt in iter_products(DEFACTO_DATASET_DIR):
        name = gt.get("product_name") or ""
        cat = CATEGORY_TR.get(gt["category"], gt["category"])
        fit = gt["garment_gt"].get("fit_type") or ""
        woman = str(gt.get("demografi") or gt.get("gender") or "kadin").lower().startswith(("k", "f", "w"))
        part = "upper" if gt["category"] == "upper_body" else "lower"   # elbise/tulum alt grupta
        out.append({"id": pdir.name, "group": f"{'f' if woman else 'm'}_{part}", "label": f"{pdir.name} · {cat} · {fit} · {name[:60]}",
                    "key": norm_tr(f"{pdir.name} {name} {cat} {fit} {gt.get('gender', '')}")})
    return out


PRODUCT_GROUPS = (("f_upper", "👚 Kadın · Üst giyim"), ("f_lower", "👖 Kadın · Alt giyim (+ elbise / tulum)"),
                  ("m_upper", "👕 Erkek · Üst giyim"), ("m_lower", "👖 Erkek · Alt giyim"))


def search_products(query: str, limit: int = 30):
    """Aramayı 4 gruba böler (kadın/erkek × üst/alt); dönüş: 4 Radio güncellemesi + not."""
    from .scraper.defacto import norm_tr

    terms = norm_tr(query or "").split()
    idx = _product_index()
    hits = [p for p in idx if all(t in p["key"] for t in terms)]
    updates = []
    for key, _ in PRODUCT_GROUPS:
        grp = [p for p in hits if p["group"] == key]
        updates.append(gr.update(choices=[(p["label"], p["id"]) for p in grp[:limit]], value=None,
                                 label=f"{len(grp)} ürün" + (f" (ilk {limit})" if len(grp) > limit else "")))
    note = (f"{len(hits)} ürün bulundu" if terms else
            f"Veri setinde {len(idx)} ürün — aramak için ad, numara, kategori veya kalıp yazın")
    return (*updates, note)


def _nan_to_none(o):
    if isinstance(o, dict):
        return {k: _nan_to_none(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_nan_to_none(v) for v in o]
    return None if isinstance(o, float) and math.isnan(o) else o


# ---------------------------------------------------------------------------
# Olay işleyicileri
# ---------------------------------------------------------------------------
def refresh_view():
    from .learning_pipeline import load_methods

    rows = _load_comparisons()
    methods = load_methods()
    info, pivot = dataset_overview()
    status = "Son kaydedilen sonuçlar gösteriliyor." if rows else "Henüz sonuç yok — *② Doğruluğu Hesapla*'ya basın."
    return (goal_panel(methods), status, _group_table(rows, "measure"), _group_table(rows, "fit_type"),
            method_bar_figure(methods), info, pivot)


def compute_accuracy(with_body: bool, progress=gr.Progress()):
    if not any(Path(DEFACTO_DATASET_DIR).glob("*/ground_truth.json")):
        raise gr.Error("Veri seti boş. Önce '① Veri Topla' ile DeFacto ürünlerini indirin.")

    def cb(i, n, msg):
        progress((i, max(n, 1)), desc=f"Ürün {min(i + 1, n)}/{n} · {msg[:50]}")

    result = run_benchmark(DEFACTO_DATASET_DIR, OUT_DIR, with_body=bool(with_body), progress=cb)
    clean = {k: v for k, v in result.items() if k not in ("rows", "garment_rows")}
    (OUT_DIR / "summary.json").write_text(json.dumps(_nan_to_none(clean), ensure_ascii=False, indent=2), encoding="utf-8")
    out = list(refresh_view())
    out[1] = ("Fizik tahmini yeniden hesaplandı. Yöntem karşılaştırmasını güncellemek için *③ Modelleri Eğit*."
              f"\n\n<details><summary>Ayrıntılı rapor</summary>\n\n```\n{format_console(result)}\n```\n</details>")
    return tuple(out)


def collect_data(categories: List[str], limit: int, delay: float):
    from .scraper.defacto import DeFactoAccessError, DeFactoScraper

    if not categories:
        raise gr.Error("En az bir kategori seçin.")
    log: List[str] = []
    lim = None if int(limit) <= 0 else int(limit)

    def emit(line: str) -> str:
        log.append(line)
        return "\n".join(log[-40:])

    yield emit(f"Tarayıcı başlatılıyor… (istek arası ≥{delay:.0f} sn, kategori başına "
               f"{'tüm yeni ürünler' if lim is None else f'en fazla {lim} yeni ürün'})")
    saved = 0
    with DeFactoScraper(min_delay_s=float(delay)) as s:
        for slug in categories:
            try:
                urls = s.collect_product_urls(slug, limit=lim, skip_ids=s.known_ids())
            except DeFactoAccessError as e:
                yield emit(f"⛔ {slug}: erişim engellendi, durduruldu ({e})")
                break
            yield emit(f"📂 {slug}: {len(urls)} yeni ürün (veri setinde olanlar atlandı)")
            for j, url in enumerate(urls, 1):
                try:
                    p = s.save_product(url)
                    saved += p is not None
                    yield emit(f"   ✓ {j}/{len(urls)} {url.rsplit('/', 1)[-1][:70]}")
                except DeFactoAccessError as e:
                    yield emit(f"⛔ Erişim engellendi — tarama durduruldu: {e}")
                    return
                except Exception as e:
                    yield emit(f"   ✗ {j}/{len(urls)} atlandı ({type(e).__name__}: {str(e)[:80]})")
    yield emit(f"Bitti: {saved} yeni ürün. Şimdi '② Doğruluğu Hesapla' → '③ Modelleri Eğit'.")


def train_model(progress=gr.Progress()):
    from .learning_pipeline import train_all

    rep = train_all(progress=lambda f, m: progress(f, desc=m))
    if not rep.get("ok"):
        raise gr.Error(rep.get("message", "Eğitim başarısız"))
    m = rep["methods"]
    md = "| Yöntem | ±%5 isabet | Ort. % doğruluk | Ort. hata |\n|---|---|---|---|\n" + "".join(
        f"| {x['name']} | %{x['hit5_pct']} | %{x['pct_accuracy']} | {x['mae_cm']} cm |\n" for x in m["methods"])
    md += "\nSanal Kabin, ölçü tablosu olmayan ürünlerde **Manken Bedeni + Beden Farkı** tahminini kullanır (tablo varsa gerçek tablo)."
    return md, goal_panel(m), method_bar_figure(m)


def product_detail(pid: Optional[str]):
    if not pid:
        return [], "", ""
    from .learning_pipeline import OOF_CSV

    pdir = Path(DEFACTO_DATASET_DIR) / str(pid)
    gt = json.loads((pdir / "ground_truth.json").read_text(encoding="utf-8"))
    labels = {"olcu_ref": "Ölçüm referansı", "on": "Ön", "arka": "Arka", "yan": "Yan",
              "duz_on": "Düz zemin (ön)", "duz_arka": "Düz zemin (arka)"}
    gallery = [(str(pdir / f"{k}.jpg"), v) for k, v in labels.items() if (pdir / f"{k}.jpg").exists()]
    rows = [r for r in _load_comparisons() if str(r.get("product_id")) == str(pid)]
    oof: Dict[Tuple[str, str], float] = {}
    if OOF_CSV.exists():
        o = pd.read_csv(OOF_CSV, dtype={"product_id": str, "size_raw": str})
        o = o[o["product_id"] == str(pid)]
        oof = {(str(r.size_raw), r.measure): _num(r.anchor_cm) for r in o.itertuples()}

    def mark(pred, true):
        return "—" if pred is None or true is None else ("✓" if abs(pred - true) <= 0.05 * true else "✗")

    table_rows = []
    for r in rows:
        new = oof.get((str(r["size_raw"]), r["measure"]))
        table_rows.append({
            "Beden": r["size_raw"], "Ölçü": MEASURE_TR.get(r["measure"], r["measure"]),
            "DeFacto gerçek (cm)": r["gt_cm"], "Manken Bedeni + Beden Farkı (cm)": new, "±%5 yeni": mark(new, r["gt_cm"]),
            "Fizik (cm)": r["pred_cm"], "±%5 eski": "✓" if r["hit5"] else "✗",
        })
    mg, gg = gt["model_gt"], gt["garment_gt"]
    acc = accuracy_summary(rows)
    new_rows = [{"pred_cm": oof.get((str(r["size_raw"]), r["measure"])), "gt_cm": r["gt_cm"]} for r in rows]
    acc_new = accuracy_summary(new_rows) if oof else None
    md = (f"### {gt.get('product_name')}\n"
          f"[Ürün sayfası]({gt.get('url')}) · **{CATEGORY_TR.get(gt['category'], gt['category'])}** · "
          f"kalıp **{gg.get('fit_type')}** (sitede: {gg.get('fit_type_raw') or '—'}) · kumaş {gg.get('composition') or '—'}\n\n"
          f"**Manken:** {mg.get('height_cm')} cm · göğüs/bel/kalça {mg.get('chest_cm')}/{mg.get('waist_cm')}/{mg.get('hip_cm')} · "
          f"giydiği beden **{mg.get('worn_size_raw') or 'belirtilmemiş'}**\n\n"
          f"**Fizik:** ±%5 isabet %{acc['hit5_pct']} · ort. hata {acc['mae_cm']} cm"
          + (f"  ·  **Manken Bedeni + Beden Farkı:** ±%5 isabet %{acc_new['hit5_pct']} · ort. hata {acc_new['mae_cm']} cm" if acc_new else ""))
    md += ("\n\n<small>Manken Bedeni + Beden Farkı sütunu dürüst tahmindir: model bu ürünü eğitimde HİÇ görmeden (çapraz doğrulama) "
           "yalnız fotoğraf, manken ölçüleri ve kalıptan tahmin etti.</small>")
    pm = pdir / "photo_measure.json"
    if pm.exists():
        best = json.loads(pm.read_text(encoding="utf-8")).get("best") or {}
        md += ("\n\n**Fotoğraf ölçümü:** " + (
            f"kalite {best.get('quality')} · görüntü {best.get('image')} · ölçek {best.get('scale_source')}"
            if best else "ölçüme uygun fotoğraf yok (yamuk / kapalı poz) → fotoğrafsız tahmin"))
    return gallery, html_table(pd.DataFrame(table_rows), "Bu ürün için karşılaştırma yok (ürün ölçü tablosu boş)."), md


# ---------------------------------------------------------------------------
# Sekme düzeni
# ---------------------------------------------------------------------------
def crawl_status(site: str = "defacto") -> str:
    from .crawl_monitor import status_html
    return status_html(site)


def crawl_start_fn(site: str = "defacto") -> str:
    from .crawl_monitor import start_crawl
    return start_crawl(site)


def crawl_stop_fn(site: str = "defacto") -> str:
    from .crawl_monitor import stop_crawl
    return stop_crawl(site)


def _crawl_panel(title: str) -> tuple:
    """Bir sitenin tarama paneli (durum + Başlat/Durdur); bileşenler olaylara build_benchmark_tab'da bağlanır."""
    gr.Markdown(f"#### 📡 Tüm katalog taraması ({title})")
    html_box = gr.HTML()
    with gr.Row():
        start = gr.Button("▶ Başlat / Devam et", size="sm")
        stop = gr.Button("■ Durdur", size="sm", variant="stop")
    msg = gr.Markdown()
    return html_box, start, stop, msg


def build_benchmark_tab(demo: gr.Blocks) -> None:
    from .scraper.defacto import ALL_CATEGORIES

    gr.Markdown(
        "Kıyafet ölçü tahminlerimiz, **DeFacto'nun her ürün için verdiği gerçek beden ölçüleriyle** karşılaştırılır.  \n"
        "**Akış:** ① Veri Topla → ② Doğruluğu Hesapla → ③ Modelleri Eğit → ④ Ürün Ara"
    )
    goal = gr.HTML()
    status = gr.Markdown()
    with gr.Row(equal_height=False):
        with gr.Column(scale=3):
            with gr.Row():
                with_body = gr.Checkbox(value=False, scale=2,
                                        label="Manken fotoğrafından vücut ölçüsünü de hesapla (yavaş)")
                calc_btn = gr.Button("② Doğruluğu Hesapla", variant="secondary", scale=1)
                train_btn = gr.Button("③ Modelleri Eğit", variant="primary", scale=1)
            gr.Markdown("#### Ölçü başına isabet: eski fizik → ML → Manken Bedeni + Beden Farkı")
            chart = gr.Plot(show_label=False)
            train_md = gr.Markdown()
            with gr.Accordion("Ayrıntılı tablolar (fizik tahmini)", open=False):
                by_measure = gr.HTML()
                by_fit = gr.HTML()
        with gr.Column(scale=2):
            panels = {"defacto": _crawl_panel("DeFacto"), "koton": _crawl_panel("Koton")}
            gr.Markdown("<small>Her tarama ayrı bir süreçtir: arayüzü kapatsan da sürer, paneller 15 sn'de bir "
                        "yenilenir. Çocuk ürünleri ve veri setindekiler atlanır; site engellerse durur. Koton ürünleri "
                        "aynı veri setine <code>koton_&lt;no&gt;</code> adıyla girer (eğitim ikisini birlikte kullanır). "
                        "4 GB ekran kartında ikisini aynı anda çalıştırmak bellek yetmezliği yapabilir.</small>")
            crawl_timer = gr.Timer(15)
            with gr.Accordion("① Veri Topla (DeFacto)", open=False):
                ds_info = gr.Markdown()
                ds_table = gr.HTML()
                cats = gr.CheckboxGroup(list(ALL_CATEGORIES), value=["kadin-t-shirt", "kadin-jean", "kadin-elbise"],
                                        label="Kategoriler")
                with gr.Row():
                    limit = gr.Slider(0, 500, value=0, step=10, label="Kategori başına yeni ürün (0 = tümü)")
                    delay = gr.Slider(3, 15, value=4, step=1, label="İstek arası en az bekleme (sn, +0–3 rastgele)")
                collect_btn = gr.Button("① Veri Topla")
                collect_log = gr.Textbox(label="Kazıma günlüğü", lines=8, max_lines=12, autoscroll=True)
                gr.Markdown("<small>Seçili kategorileri bu sekmede tarar (sekme kapanınca durur). Tüm katalog için "
                            "yukarıdaki panel. Veri setinde olan ürünler sayfası açılmadan atlanır.</small>")

    gr.Markdown("### ④ Ürün Ara")
    with gr.Row():
        query = gr.Textbox(label="Ara (ad, ürün no, kategori, kalıp)", placeholder="ör. jean oversize, 3376831, elbise",
                           scale=3)
        found = gr.Markdown()
    radios = []
    with gr.Row(equal_height=False):
        for _key, title in PRODUCT_GROUPS:
            with gr.Column(min_width=260):
                gr.Markdown(f"**{title}**")
                radios.append(gr.Radio(label="", choices=[], interactive=True))
    with gr.Row(equal_height=False):
        product_gallery = gr.Gallery(label="Görseller", columns=3, height=380, scale=2)
        with gr.Column(scale=3):
            product_md = gr.Markdown()
            product_table = gr.HTML()

    view_outputs = [goal, status, by_measure, by_fit, chart, ds_info, ds_table]
    demo.load(refresh_view, None, view_outputs)
    demo.load(search_products, [query], [*radios, found])
    from functools import partial

    for site, (crawl_html, crawl_start, crawl_stop, crawl_msg) in panels.items():
        status_fn = partial(crawl_status, site)
        demo.load(status_fn, None, [crawl_html])
        crawl_timer.tick(status_fn, None, [crawl_html])
        crawl_start.click(partial(crawl_start_fn, site), None, [crawl_msg]).then(status_fn, None, [crawl_html])
        crawl_stop.click(partial(crawl_stop_fn, site), None, [crawl_msg]).then(status_fn, None, [crawl_html])
    calc_btn.click(compute_accuracy, [with_body], view_outputs)
    collect_btn.click(collect_data, [cats, limit, delay], [collect_log]).then(refresh_view, None, view_outputs)
    train_btn.click(train_model, None, [train_md, goal, chart])
    query.submit(search_products, [query], [*radios, found])
    query.change(search_products, [query], [*radios, found])
    for i, radio in enumerate(radios):   # .input: yalnız kullanıcı seçince; diğer grupların seçimi temizlenir
        radio.input(product_detail, [radio], [product_gallery, product_table, product_md])
        radio.input(lambda _v, i=i: [gr.update(value=None) if j != i else gr.update() for j in range(len(radios))],
                    [radio], radios)
