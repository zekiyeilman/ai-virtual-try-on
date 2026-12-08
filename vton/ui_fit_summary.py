"""Sanal Kabin sonuç özeti: 'ürünün gerçek ölçüsü / bizim ölçümümüz / fark / senin vücudun' tablosu."""
from __future__ import annotations

import html
from typing import Dict, List, Optional

_SRC_SHORT = {"Manken Bedeni + Beden Farkı": "Manken Bedeni + Beden Farkı (fotoğraf + manken)", "ML düzeltme": "ML düzeltme",
              "fizik tahmini": "fizik (genel kural)",
              "fizik tahmini (sapması düzeltilmiş)": "fizik (genel kural, sapması düzeltilmiş)"}


def _fmt(v) -> str:
    return "—" if v is None else f"{v:.1f}"


def fit_summary_html(rows: List[Dict[str, object]], verdict: Optional[dict], size: str,
                     product_name: Optional[str] = None, recommended: Optional[str] = None,
                     model_look: Optional[dict] = None) -> str:
    if not rows:
        return "<div class='fit-sum'>Özet yok — önce <b>Analiz Et ve Giydir</b>.</div>"
    has_real = any(r.get("real") is not None for r in rows)
    parts = ["<div class='fit-sum'>"]
    if verdict and verdict.get("code") in ("falls", "slides", "tight"):
        col = "#dc2626" if verdict["code"] in ("falls", "tight") else "#d97706"
        parts.append(f"<div class='warn' style='background:{col}'>⚠ {html.escape(verdict['text'])}</div>")
    title = f"Beden <b>{html.escape(str(size))}</b>" + (f" · {html.escape(product_name)}" if product_name else "")
    if recommended:
        same = str(recommended).upper() == str(size).upper()
        title += (f" · Önerilen: <b style='color:{'#16a34a' if same else '#d97706'}'>{html.escape(str(recommended))}</b>"
                  " <small>(ürünün tasarlanan bolluğu senin vücudunda)</small>")
    parts.append(f"<div style='margin-bottom:6px'>{title}</div>")
    look = (model_look or {}).get("size")
    if recommended and look and str(look).upper() != str(recommended).upper():
        mc = (model_look or {}).get("model_chest")
        who = f"göğsü {mc:g} cm olan manken" if isinstance(mc, (int, float)) else "manken"
        parts.append(f"<div style='font-size:12px;opacity:.8;margin-bottom:6px'>Fotoğraftaki {who} "
                     f"<b>{html.escape(str(model_look.get('worn')))}</b> giymiş; sende o kadar bol görünmesi için "
                     f"<b>{html.escape(str(look))}</b> gerekir.</div>")
    head = ["Ölçü"]
    if has_real:
        head += ["Ürünün gerçek ölçüsü", "Bizim ölçümümüz", "Fark"]
    else:
        head += ["Bizim ölçümümüz"]
    head += ["Senin vücudun", "Uyum"]
    parts.append("<table class='acc-table'><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>")
    for r in rows:
        cells = [f"<td><b>{html.escape(str(r['measure']))}</b></td>"]
        if has_real:
            err, pct = r.get("err_cm"), r.get("err_pct")
            ok = err is not None and (pct or 99.0) <= 5.0
            cls = "acc-good" if ok else ("acc-bad" if err is not None else "")
            diff = "—" if err is None else f"{err:+.1f} cm (%{pct})"
            cells += [f"<td class='num'>{_fmt(r.get('real'))} cm</td>",
                      f"<td class='num'>{_fmt(r.get('estimate'))} cm</td>",
                      f"<td class='num {cls}'>{diff}</td>"]
        else:
            cells += [f"<td class='num'>{_fmt(r.get('estimate'))} cm</td>"]
        body = r.get("body")
        cells += [f"<td class='num'>{'—' if body is None else f'{body:.1f} cm'}</td>",
                  f"<td>{html.escape(str(r.get('status', '—')))}"
                  + (f" <small>({r['ease_cm']:+.0f} cm çevre)</small>" if r.get("ease_cm") is not None else "") + "</td>"]
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.append("</tbody></table>")
    src = {str(r.get("estimate_src")) for r in rows if r.get("estimate_src")}
    note = ("Ölçüler düz serili kıyafet ölçüsüdür (en = çevrenin yarısı; senin vücudun da yarım çevre olarak). "
            f"Bizim ölçümümüz: {', '.join(_SRC_SHORT.get(s, s) for s in sorted(src))}.")
    if has_real:
        note += " Giydirmede ve ısı haritasında ürünün <b>gerçek</b> ölçüsü kullanıldı; fark sütunu tahminimizin ne kadar tuttuğunu gösterir (±%5 içi yeşil)."
    parts.append(f"<div style='font-size:12px;opacity:.75;margin-top:8px'>{note}</div></div>")
    return "".join(parts)
