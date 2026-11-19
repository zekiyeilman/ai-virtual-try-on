"""Gradio sekmesi: DeFacto doğrulama veri seti, doğruluk oranları ve ML düzeltme modeli.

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
MODEL_PATH = PROJECT_ROOT / "out" / "models" / "garment_correction.joblib"

CATEGORY_CHOICES: List[Tuple[str, str]] = [
    ("Kadın Tişört", "kadin-tisort"), ("Kadın Gömlek", "kadin-gomlek"), ("Kadın Sweatshirt", "kadin-sweatshirt"),
    ("Kadın Pantolon", "kadin-pantolon"), ("Kadın Jean", "kadin-jean"), ("Kadın Etek", "kadin-etek"),
    ("Kadın Elbise", "kadin-elbise"), ("Erkek Tişört", "erkek-tisort"), ("Erkek Gömlek", "erkek-gomlek"),
    ("Erkek Jean", "erkek-jean-pantolon"), ("Erkek Pantolon", "erkek-pantolon"),
]
CATEGORY_TR = {"upper_body": "Üst giyim", "lower_body": "Alt giyim", "full_body": "Elbise/Tulum"}
MEASURE_COLORS = {"chest_width_cm": "#6366f1", "waist_width_cm": "#0ea5e9", "hip_width_cm": "#14b8a6", "length_cm": "#f59e0b"}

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


def _load_model():
    if not MODEL_PATH.exists():
        return None
    from .fit_learning import GarmentCorrectionModel

    return GarmentCorrectionModel.load(MODEL_PATH)


def _level(value: Optional[float], good: float, mid: float) -> str:
    if value is None:
        return "acc-na"
    return "acc-good" if value >= good else ("acc-mid" if value >= mid else "acc-bad")


def _card(title: str, value: Optional[float], sub: str, good: float = 80.0, mid: float = 60.0) -> str:
    txt = "—" if value is None else f"{value:.1f}%"
    return (f'<div class="acc-card {_level(value, good, mid)}"><div class="t">{html.escape(title)}</div>'
            f'<div class="v">{txt}</div><div class="s">{html.escape(sub)}</div></div>')


def accuracy_cards(summary: Dict[str, object], model_report: Optional[Dict[str, object]] = None) -> str:
    ga = summary.get("garment_accuracy") or {}
    ba = summary.get("body_accuracy") or {}
    hm = summary.get("heatmap") or {}
    cards = [
        _card("Kıyafet ölçüsü · ±%5 isabet", _num(ga.get("hit5_pct")), f"{ga.get('n', 0)} ölçüm (tüm bedenler)", 70, 40),
        _card("Kıyafet ölçüsü · ort. % doğruluk", _num(ga.get("pct_accuracy")), f"MAE {ga.get('mae_cm', '—')} cm", 95, 88),
        _card("Manken vücut ölçüsü · ort. % doğruluk", _num(ba.get("pct_accuracy")),
              f"fotoğraftan · {ba.get('n', 0)} ölçüm" if ba.get("n") else "hesaplanmadı (yavaş mod kapalı)", 95, 88),
        _card("Isı haritası tutarlılığı", None if not hm.get("n") else 100.0 * float(hm.get("pass_rate") or 0),
              f"{hm.get('n', 0)} ürün · manken kendi bedeninde kırmızı yok", 95, 80),
    ]
    if model_report and model_report.get("ok"):
        a, b = model_report["after"], model_report["before"]
        cards.append(_card("ML düzeltme sonrası · ±%5 isabet", _num(a.get("hit5_pct")),
                           f"görülmemiş ürünlerde · önce %{b['hit5_pct']}", 70, 40))
        cards.append(_card("ML düzeltme sonrası · ort. % doğruluk", _num(a.get("pct_accuracy")),
                           f"önce %{b['pct_accuracy']} · MAE {a['mae_cm']} cm", 95, 88))
    return '<div class="acc-cards">' + "".join(cards) + "</div>"


# Sütun adı → (iyi, orta) eşikleri: bu sütunlar renklendirilir
_COLORED = {"±%5 isabet (%)": (70, 40), "±%5 sonra": (70, 40), "±%5 önce": (70, 40),
            "Ort. % doğruluk": (95, 88), "% doğruluk önce": (95, 88), "% doğruluk sonra": (95, 88)}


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


def scatter_figure(rows: Sequence[Dict[str, object]], model=None):
    """Tahmin vs gerçek: köşegen = mükemmel tahmin, gri bant = ±%5."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.5, 5.2), dpi=100, layout="constrained")
    ax = fig.add_subplot()
    if not rows:
        ax.text(0.5, 0.5, "Henüz veri yok", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return fig
    gt = [float(r["gt_cm"]) for r in rows]
    lo, hi = min(gt) * 0.9, max(gt) * 1.1
    xs = [lo, hi]
    ax.fill_between(xs, [x * 0.95 for x in xs], [x * 1.05 for x in xs], color="#94a3b8", alpha=0.25, label="±%5 bandı")
    ax.plot(xs, xs, color="#64748b", lw=1, ls="--")
    for key, color in MEASURE_COLORS.items():
        sub = [r for r in rows if r["measure"] == key]
        if sub:
            ax.scatter([r["gt_cm"] for r in sub], [r["pred_cm"] for r in sub], s=18, color=color, alpha=0.8,
                       label=f"{MEASURE_TR[key]} · sistem")
    if model is not None:
        corr = model.correct(list(rows))
        ax.scatter(gt, corr, s=22, marker="x", color="#111827", alpha=0.55, label="ML düzeltilmiş")
    ax.set_xlabel("DeFacto gerçek ölçü (cm)")
    ax.set_ylabel("Tahmin (cm)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    return fig


def _product_choices() -> List[Tuple[str, str]]:
    out = []
    for pdir, gt in iter_products(DEFACTO_DATASET_DIR):
        name = (gt.get("product_name") or "")[:60]
        out.append((f"{pdir.name} · {CATEGORY_TR.get(gt['category'], gt['category'])} · "
                    f"{gt['garment_gt'].get('fit_type')} · {name}", pdir.name))
    return out


def dataset_overview() -> Tuple[str, str]:
    prods = list(iter_products(DEFACTO_DATASET_DIR))
    if not prods:
        return "**Veri seti boş.** Aşağıdan kategori seçip *Veri Topla*'ya basın.", ""
    df = pd.DataFrame([{"Kategori": CATEGORY_TR.get(g["category"], g["category"]),
                        "Kalıp": g["garment_gt"].get("fit_type"), "Ürün": 1} for _, g in prods])
    pivot = df.groupby(["Kategori", "Kalıp"], as_index=False)["Ürün"].sum()
    n_sizes = sum(len(g.get("size_table") or {}) for _, g in prods)
    return f"**{len(prods)} ürün**, {n_sizes} beden satırı", html_table(pivot)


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
    summary, rows, model = _load_summary(), _load_comparisons(), _load_model()
    info, pivot = dataset_overview()
    status = "Son kaydedilen sonuçlar gösteriliyor." if rows else "Henüz sonuç yok — *② Doğruluğu Hesapla*'ya basın."
    return (accuracy_cards(summary, model.report if model else None), status, _group_table(rows, "measure"),
            _group_table(rows, "fit_type"), scatter_figure(rows, model), gr.update(choices=_product_choices()),
            info, pivot)


def compute_accuracy(with_body: bool, progress=gr.Progress()):
    if not any(Path(DEFACTO_DATASET_DIR).glob("*/ground_truth.json")):
        raise gr.Error("Veri seti boş. Önce '① Veri Topla' ile DeFacto ürünlerini indirin.")

    def cb(i, n, msg):
        progress((i, max(n, 1)), desc=f"Ürün {min(i + 1, n)}/{n} · {msg[:50]}")

    result = run_benchmark(DEFACTO_DATASET_DIR, OUT_DIR, with_body=bool(with_body), progress=cb)
    clean = {k: v for k, v in result.items() if k not in ("rows", "garment_rows")}
    (OUT_DIR / "summary.json").write_text(json.dumps(_nan_to_none(clean), ensure_ascii=False, indent=2), encoding="utf-8")
    out = list(refresh_view())
    out[1] = ("Hesaplandı. Model eğitilmişse kartlardaki ML sonucu eski veriye aittir; *③ Modeli Eğit* ile yenileyin."
              f"\n\n<details><summary>Ayrıntılı rapor</summary>\n\n```\n{format_console(result)}\n```\n</details>")
    return tuple(out)


def collect_data(categories: List[str], limit: int, delay: float):
    from .scraper.defacto import DeFactoAccessError, DeFactoScraper

    if not categories:
        raise gr.Error("En az bir kategori seçin.")
    log: List[str] = []

    def emit(line: str) -> str:
        log.append(line)
        return "\n".join(log[-40:])

    yield emit(f"Tarayıcı başlatılıyor… (istek arası ≥{delay:.0f} sn)")
    saved = 0
    with DeFactoScraper(min_delay_s=float(delay)) as s:
        for slug in categories:
            try:
                urls = s.collect_product_urls(slug, limit=int(limit))
            except DeFactoAccessError as e:
                yield emit(f"⛔ {slug}: erişim engellendi, durduruldu ({e})")
                break
            yield emit(f"📂 {slug}: {len(urls)} ürün bulundu")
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
    yield emit(f"Bitti: {saved} ürün kaydedildi/güncel. Şimdi '② Doğruluğu Hesapla'ya basın.")


def train_model():
    from .fit_learning import train_correction

    rows = _load_comparisons()
    if not rows:
        raise gr.Error("Önce '② Doğruluğu Hesapla' çalıştırılmalı (eğitim verisi oradan üretilir).")
    rep = train_correction(rows, MODEL_PATH)
    if not rep.get("ok"):
        return f"⚠️ {rep['message']}", "", gr.update(), gr.update()
    b, a = rep["before"], rep["after"]
    md = (f"**Model:** {rep['model']} · {rep['n_products']} ürün, {rep['n_rows']} ölçüm · "
          f"{rep['cv_folds']} katlı ürün bazlı çapraz doğrulama (sonuçlar modelin hiç görmediği ürünlerde)\n\n"
          f"| | ±%5 isabet | Ort. % doğruluk | MAE | Sapma |\n|---|---|---|---|---|\n"
          f"| Sistem (fizik) | %{b['hit5_pct']} | %{b['pct_accuracy']} | {b['mae_cm']} cm | {b['bias_cm']:+} cm |\n"
          f"| + ML düzeltme | **%{a['hit5_pct']}** | **%{a['pct_accuracy']}** | **{a['mae_cm']} cm** | {a['bias_cm']:+} cm |\n\n"
          "Aday modeller (CV MAE): " + ", ".join(f"{k}: {v} cm" for k, v in rep["candidates"].items()))
    per = pd.DataFrame([{
        "Kategori": CATEGORY_TR.get(str(x["category"]), x["category"]),
        "Ölçü": MEASURE_TR.get(str(x["measure"]), x["measure"]),
        "n": x["n"], "±%5 önce": bb["hit5_pct"], "±%5 sonra": x["hit5_pct"],
        "% doğruluk önce": bb["pct_accuracy"], "% doğruluk sonra": x["pct_accuracy"],
    } for bb, x in zip(rep["by_measure_before"], rep["by_measure_after"])])
    return md, html_table(per), accuracy_cards(_load_summary(), rep), scatter_figure(rows, _load_model())


def product_detail(pid: Optional[str]):
    if not pid:
        return [], "", ""
    pdir = Path(DEFACTO_DATASET_DIR) / str(pid)
    gt = json.loads((pdir / "ground_truth.json").read_text(encoding="utf-8"))
    labels = {"olcu_ref": "Ölçüm referansı", "on": "Ön", "arka": "Arka", "yan": "Yan",
              "duz_on": "Düz zemin (ön)", "duz_arka": "Düz zemin (arka)"}
    gallery = [(str(pdir / f"{k}.jpg"), v) for k, v in labels.items() if (pdir / f"{k}.jpg").exists()]
    rows = [r for r in _load_comparisons() if str(r.get("product_id")) == str(pid)]
    model = _load_model()
    corr = model.correct(rows) if model and rows else [None] * len(rows)
    df = pd.DataFrame([{
        "Beden": r["size_raw"], "Sistem bedeni": r["size"], "Ölçü": MEASURE_TR.get(r["measure"], r["measure"]),
        "DeFacto (cm)": r["gt_cm"], "Sistem (cm)": r["pred_cm"], "Fark (cm)": r["err_cm"],
        "±%5": "✓" if r["hit5"] else "✗", "ML düzeltilmiş (cm)": c,
    } for r, c in zip(rows, corr)])
    mg, gg = gt["model_gt"], gt["garment_gt"]
    acc = accuracy_summary(rows)
    md = (f"### {gt.get('product_name')}\n"
          f"[Ürün sayfası]({gt.get('url')}) · **{CATEGORY_TR.get(gt['category'], gt['category'])}** · "
          f"kalıp **{gg.get('fit_type')}** (sitede: {gg.get('fit_type_raw') or '—'}) · kumaş {gg.get('composition') or '—'}\n\n"
          f"**Manken:** {mg.get('height_cm')} cm · göğüs/bel/kalça {mg.get('chest_cm')}/{mg.get('waist_cm')}/{mg.get('hip_cm')} · "
          f"giydiği beden **{mg.get('worn_size_raw') or 'belirtilmemiş'}**\n\n"
          f"**Bu ürün:** ±%5 isabet %{acc['hit5_pct']} · ort. % doğruluk %{acc['pct_accuracy']} · MAE {acc['mae_cm']} cm")
    if model is not None:
        md += ("\n\n<small>ML sütunu: bu ürün eğitim verisinde olduğu için iyimserdir. Modelin gerçek başarısı, "
               "kartlardaki çapraz doğrulama (görülmemiş ürün) değeridir.</small>")
    return gallery, html_table(df, "Bu ürün için karşılaştırma yok (ürün ölçü tablosu boş)."), md


# ---------------------------------------------------------------------------
# Sekme düzeni
# ---------------------------------------------------------------------------
def build_benchmark_tab(demo: gr.Blocks) -> None:
    gr.Markdown(
        "Sistemin kıyafet ölçü tahminleri, **DeFacto'nun her ürün için verdiği gerçek beden ölçüleriyle** karşılaştırılır. "
        "Doğruluk düşükse aynı veriyle **makine öğrenmesi düzeltme modeli** eğitilir.  \n"
        "**Akış:** ① Veri Topla → ② Doğruluğu Hesapla → ③ Modeli Eğit → ④ Ürünleri tek tek incele"
    )
    cards = gr.HTML()
    status = gr.Markdown()

    with gr.Row(equal_height=False):
        with gr.Column(scale=3):
            with gr.Row():
                with_body = gr.Checkbox(value=False, scale=2,
                                        label="Manken fotoğrafından vücut ölçüsünü de hesapla (yavaş, ürün başına ~5 sn)")
                calc_btn = gr.Button("② Doğruluğu Hesapla", variant="primary", scale=1)
            # İç gr.Tabs kullanılmaz: ana sekme içinde iç içe sekme Gradio 6'da tarayıcıyı kilitliyor.
            gr.Markdown("#### Ölçüye göre doğruluk")
            by_measure = gr.HTML()
            with gr.Accordion("Kalıba göre doğruluk", open=False):
                by_fit = gr.HTML()
            with gr.Accordion("Tahmin vs gerçek grafiği", open=True):
                scatter = gr.Plot(show_label=False)
        with gr.Column(scale=2):
            with gr.Accordion("① Veri Topla (DeFacto)", open=False):
                ds_info = gr.Markdown()
                ds_table = gr.HTML()
                cats = gr.CheckboxGroup(CATEGORY_CHOICES, value=["kadin-tisort", "kadin-pantolon", "kadin-elbise"],
                                        label="Kategoriler")
                with gr.Row():
                    limit = gr.Slider(2, 100, value=10, step=1, label="Kategori başına ürün")
                    delay = gr.Slider(3, 15, value=4, step=1, label="İstek arası bekleme (sn)")
                collect_btn = gr.Button("① Veri Topla")
                collect_log = gr.Textbox(label="Kazıma günlüğü", lines=8, max_lines=12, autoscroll=True)
                gr.Markdown("<small>Gerçek tarayıcı, insan hızında. Site engellerse tarama durur; koruma aşılmaz. "
                            "Manken fotoğrafları yalnız yerelde `dataset/defacto/` altında tutulur (git dışı).</small>")
            with gr.Accordion("③ Makine Öğrenmesi Düzeltmesi", open=True):
                train_btn = gr.Button("③ Modeli Eğit", variant="secondary")
                train_md = gr.Markdown("Fizik tahmini korunur; model yalnız sistematik sapmayı (kalıntıyı) öğrenir. "
                                       "Başarı, modelin hiç görmediği ürünlerde ölçülür.")
                train_table = gr.HTML()

    gr.Markdown("### ④ Ürün İncele")
    product_dd = gr.Dropdown(label="Ürün seçin", choices=[], interactive=True)
    with gr.Row(equal_height=False):
        product_gallery = gr.Gallery(label="Görseller (otomatik yön sınıflandırması)", columns=3, height=380, scale=2)
        with gr.Column(scale=3):
            product_md = gr.Markdown()
            product_table = gr.HTML()

    view_outputs = [cards, status, by_measure, by_fit, scatter, product_dd, ds_info, ds_table]
    demo.load(refresh_view, None, view_outputs)
    calc_btn.click(compute_accuracy, [with_body], view_outputs)
    collect_btn.click(collect_data, [cats, limit, delay], [collect_log]).then(refresh_view, None, view_outputs)
    train_btn.click(train_model, None, [train_md, train_table, cards, scatter])
    product_dd.change(product_detail, [product_dd], [product_gallery, product_table, product_md])
