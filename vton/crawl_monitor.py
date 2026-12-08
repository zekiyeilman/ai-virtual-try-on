"""Tüm katalog taramasını (DeFacto, Koton) arayüzden izleme / başlatma / durdurma.

Her site ayrı bir süreçtir (`python -m vton.scraper.<site> --all`, çıktısı `out/<site>_crawl.log`); arayüz
kapansa da sürer. Durum, günlük satırlarından ve veri setindeki dosya zamanlarından çıkarılır; süreç
`psutil` ile komut satırından bulunur (terminalden başlatılmış tarama da görünür).
"""
from __future__ import annotations

import html
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .paths import PROJECT_ROOT
from .scraper import koton
from .scraper.defacto import ALL_CATEGORIES, DEFACTO_DATASET_DIR

START_MARK = "=== Tarama başladı"


@dataclass(frozen=True)
class CrawlSite:
    """Bir sitenin taraması: günlük etiketi ([DeFacto]/[Koton]), modül, günlük dosyası, kategoriler.
    Ürünler aynı veri setindedir; site klasör önekinden ayrılır (Koton: koton_<no>, DeFacto: yalnız numara)."""
    key: str
    tag: str
    module: str
    log_path: Path
    categories: tuple
    folder_prefix: str = ""

    def owns(self, folder: str) -> bool:
        if self.folder_prefix:
            return folder.startswith(self.folder_prefix)
        return not folder.startswith(koton.PREFIX)


SITES = {
    "defacto": CrawlSite("defacto", "DeFacto", "vton.scraper.defacto", PROJECT_ROOT / "out" / "defacto_crawl.log",
                         tuple(ALL_CATEGORIES)),
    "koton": CrawlSite("koton", "Koton", "vton.scraper.koton", PROJECT_ROOT / "out" / "koton_crawl.log",
                       tuple(koton.ALL_CATEGORIES), koton.PREFIX),
}
# Geriye uyum: eski çağrılar DeFacto içindir
LOG_PATH = SITES["defacto"].log_path
CRAWL_MODULE = SITES["defacto"].module
_RE_SKIPPED = re.compile(r"atlandı")


def _patterns(tag: str):
    """(listelendi, kategori bitti, ürün kaydedildi) satır kalıpları — site etiketine göre."""
    t = re.escape(f"[{tag}]")
    return (re.compile(t + r" ([a-z0-9\-]+): listede (\d+) ürün, (\d+) zaten veri setinde"),
            re.compile(t + r" ([a-z0-9\-]+): (\d+) yeni ürün \| (?:veri seti|\w+ toplam): (\d+)"),
            re.compile(t + r" ([a-z_]*\d{6,}): (\w+)/(\S+) \|"))


@dataclass
class CrawlLog:
    """Günlüğün (son başlatmadan itibaren) özeti."""
    done_categories: List[str] = field(default_factory=list)
    current: Optional[str] = None
    listed: int = 0
    to_open: int = 0          # listede olup veri setinde olmayanlar
    processed: int = 0        # bu kategoride işlenen (kaydedilen + atlanan)
    saved_total: int = 0
    listed_sizes: dict = field(default_factory=dict)   # kategori → listedeki ürün sayısı
    last_products: List[str] = field(default_factory=list)
    blocked: bool = False
    waiting_block: Optional[int] = None   # site erişimi kısıtladı, N dk bekleyip aynı yerden devam edecek
    finished: bool = False
    resting: bool = False
    offline: bool = False
    error: Optional[str] = None
    listing: Optional[tuple] = None   # (sayfa, ürün): kategori listesi henüz çıkarılıyor


def parse_log(text: str, site: str = "defacto") -> CrawlLog:
    tag = SITES[site].tag
    _RE_LISTED, _RE_CAT_DONE, _RE_SAVED = _patterns(tag)
    re_listing = re.compile(re.escape(f"[{tag}]") + r" ([a-z0-9\-]+): liste taranıyor — sayfa (\d+), (\d+) ürün")
    if START_MARK in text:
        text = text[text.rindex(START_MARK):]
    st = CrawlLog()
    for line in text.splitlines():
        line = line.strip()
        if m := re_listing.search(line):
            st.current, st.listing = m.group(1), (int(m.group(2)), int(m.group(3)))
            st.resting, st.waiting_block = False, None
        elif m := _RE_LISTED.search(line):
            st.listing = None
            st.current, st.listed = m.group(1), int(m.group(2))
            st.to_open, st.processed = max(0, st.listed - int(m.group(3))), 0
            st.listed_sizes[st.current] = st.listed
            st.resting = False
        elif m := _RE_CAT_DONE.search(line):
            if m.group(1) not in st.done_categories:
                st.done_categories.append(m.group(1))
            if st.current == m.group(1):
                st.current = None
        elif m := _RE_SAVED.search(line):
            st.processed += 1
            st.saved_total += 1
            st.resting = st.offline = False
            st.waiting_block = None
            st.last_products.append(f"{m.group(1)} · {m.group(2).replace('_body', '')} · {m.group(3)}")
        elif m := re.search(r"Site erişimi kısıtladı .* (\d+) dk bekleniyor", line):
            st.waiting_block = int(m.group(1))
        elif "ENGELLEN" in line or "Kategori okunamadı" in line:
            st.blocked = True
        elif line.startswith(f"[{tag}] Toplam"):
            st.finished = True
        elif "sn mola" in line:
            st.resting = True
        elif "İnternet bağlantısı yok" in line:
            st.offline = True
        elif "İnternet geri geldi" in line:
            st.offline = False
        elif _RE_SKIPPED.search(line) and line.startswith(f"[{tag}]"):
            st.processed += 1
        elif line.startswith("Traceback"):
            st.error = "Tarama hatayla durdu (günlüğe bakın)"
    st.last_products = st.last_products[-6:]
    return st


# ---------------------------------------------------------------------------
# Süreç yönetimi
# ---------------------------------------------------------------------------
def _is_crawl(proc, module: str = CRAWL_MODULE) -> bool:
    try:
        cmd = proc.cmdline()
    except Exception:
        return False
    return module in cmd and "-m" in cmd


def find_crawl_process(site: str = "defacto"):
    """Çalışan tarama sürecinin en üstteki örneği (venv başlatıcısı + gerçek python iki süreç olur)."""
    import psutil

    found = [p for p in psutil.process_iter(["pid"]) if _is_crawl(p, SITES[site].module)]
    pids = {p.pid for p in found}
    for p in found:
        try:
            if p.ppid() not in pids:
                return p
        except Exception:
            continue
    return found[0] if found else None


def start_crawl(site: str = "defacto") -> str:
    cfg = SITES[site]
    if find_crawl_process(site) is not None:
        return "Tarama zaten çalışıyor."
    cfg.log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    log = open(cfg.log_path, "a", encoding="utf-8")
    log.write(f"\n{START_MARK} {time.strftime('%Y-%m-%d %H:%M')} ===\n")
    log.flush()
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    breakaway = 0x01000000   # CREATE_BREAKAWAY_FROM_JOB: VS Code/terminal kapanınca süreç ölmesin
    cmd = [sys.executable, "-m", cfg.module, "--all"]
    if site == "koton":
        # kategori başına 30 yeni ürün (tüm kategorilere yayılır, tek kategoriyi baştan taramaz) + engelde bekle
        cmd += ["--limit", "30", "--wait-on-block"]
    try:
        subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                         creationflags=flags | breakaway)
    except OSError:   # üst süreç job'dan ayrılmaya izin vermiyor
        subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    log.close()
    return "Tarama başlatıldı. Veri setinde olan ürünler atlanır; kaldığı yerden devam eder."


def stop_crawl(site: str = "defacto") -> str:
    cfg = SITES[site]
    proc = find_crawl_process(site)
    if proc is None:
        return "Çalışan tarama yok."
    import psutil

    procs = proc.children(recursive=True) + [proc]   # python + chromedriver + Chrome
    for p in procs:
        try:
            p.terminate()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=10)
    try:
        with open(cfg.log_path, "a", encoding="utf-8") as f:
            f.write(f"[{cfg.tag}] Arayüzden durduruldu.\n")
    except OSError:
        pass
    return "Tarama durduruldu. 'Başlat' ile kaldığı yerden sürer."


# ---------------------------------------------------------------------------
# Hız ve görünüm
# ---------------------------------------------------------------------------
def dataset_stats(window: int = 40, site: str = "defacto"):
    """(sitenin ürün sayısı, son `window` ürüne göre sn/ürün, son kayıttan beri geçen sn)."""
    mtimes = []
    root = Path(DEFACTO_DATASET_DIR)
    if root.exists():
        with os.scandir(root) as it:
            for e in it:
                if not SITES[site].owns(e.name):
                    continue
                try:
                    mtimes.append(os.stat(os.path.join(e.path, "ground_truth.json")).st_mtime)
                except OSError:
                    pass
    if not mtimes:
        return 0, None, None
    mtimes.sort()
    recent = mtimes[-window:]
    rate = None
    if len(recent) >= 5:
        # Araya giren duraklamalar (tarama durdurulup yeniden başlatıldı) hıza karışmasın: 10 dk'dan uzun boşluklar atılır,
        # ortalama alınır (40 üründe bir 60-120 sn mola süreye dahildir, kalan süre tahmini iyimser kalmaz).
        gaps = [b - a for a, b in zip(recent, recent[1:]) if 0 <= b - a <= 600]
        if len(gaps) >= 4:
            rate = float(sum(gaps) / len(gaps))
    return len(mtimes), rate, time.time() - mtimes[-1]


def _dur(sec: Optional[float]) -> str:
    if sec is None:
        return "—"
    sec = int(sec)
    if sec < 90:
        return f"{sec} sn"
    if sec < 5400:
        return f"{sec // 60} dk"
    h, m = divmod(sec // 60, 60)
    return f"{h} sa {m} dk" if h < 48 else f"{h // 24} gün {h % 24} sa"


def _bar(frac: float, color: str) -> str:
    pct = max(0.0, min(1.0, frac)) * 100
    return (f"<div style='height:10px;border-radius:5px;background:var(--background-fill-secondary);overflow:hidden'>"
            f"<div style='width:{pct:.1f}%;height:100%;background:{color}'></div></div>")


def status_html(site: str = "defacto") -> str:
    cfg = SITES[site]
    try:
        text = cfg.log_path.read_text(encoding="utf-8", errors="replace") if cfg.log_path.exists() else ""
    except OSError:
        text = ""
    st = parse_log(text, site)
    running = find_crawl_process(site) is not None
    n_items, rate, since = dataset_stats(site=site)

    if running and st.offline:
        badge, col = "📶 İnternet yok — bağlantı bekleniyor (gelince kendiliğinden sürer)", "#d97706"
    elif running and st.waiting_block:
        badge, col = (f"⏳ Site erişimi kısıtladı — {st.waiting_block} dk bekleniyor, sonra kendiliğinden sürer",
                      "#d97706")
    elif running:
        badge, col = ("☕ Molada (insan hızında gezinme)", "#2563eb") if st.resting else ("● Çalışıyor", "#16a34a")
    elif st.blocked:
        badge, col = "⛔ Site engelledi — durdu (birkaç saat sonra Başlat)", "#dc2626"
    elif st.finished:
        badge, col = "✓ Tamamlandı", "#16a34a"
    elif st.error:
        badge, col = f"✗ {st.error}", "#dc2626"
    else:
        badge, col = "○ Çalışmıyor", "#64748b"

    n_cat = len(cfg.categories)
    done = [c for c in cfg.categories if c in st.done_categories]
    cat_pos = len(done) + (1 if st.current else 0)
    parts = [f"<div class='fit-sum'><div style='display:flex;justify-content:space-between;align-items:center;"
             f"margin-bottom:8px'><b style='color:{col}'>{badge}</b>"
             f"<span style='font-size:22px;font-weight:700'>{n_items} ürün</span></div>"]
    parts.append(f"<div style='font-size:13px;margin:6px 0 3px'>Kategoriler: <b>{len(done)}/{n_cat}</b> bitti</div>"
                 + _bar(len(done) / n_cat, "#4f46e5"))
    if st.current and st.listing:
        parts.append(f"<div style='font-size:13px;margin:10px 0 3px'>Şu an <b>{html.escape(st.current)}</b> "
                     f"({cat_pos}/{n_cat}): ürün listesi çıkarılıyor — sayfa {st.listing[0]}, "
                     f"{st.listing[1]} ürün bulundu <small>(liste bitince kayıt başlar)</small></div>")
    elif st.current:
        frac = st.processed / st.to_open if st.to_open else 0.0
        left = max(0, st.to_open - st.processed)
        eta_cat = left * rate if (rate and running) else None
        parts.append(f"<div style='font-size:13px;margin:10px 0 3px'>Şu an <b>{html.escape(st.current)}</b> "
                     f"({cat_pos}/{n_cat}): {st.processed}/{st.to_open} yeni ürün "
                     f"<small>(listede {st.listed}; kalan süre ≈ {_dur(eta_cat)})</small></div>"
                     + _bar(frac, "#16a34a"))
    # toplam: kalan kategoriler, şimdiye dek görülen kategorilerin ortalama liste boyunda varsayılır
    sizes = list(st.listed_sizes.values())
    if running and rate and sizes:
        left_now = max(0, st.to_open - st.processed) if st.current else 0
        total_eta = (left_now + (n_cat - cat_pos) * sum(sizes) / len(sizes)) * rate
        eta_txt = f"≈ {_dur(total_eta)} <small>(kaba tahmin; kategori boyları farklı)</small>"
    else:
        eta_txt = "—"
    parts.append("<table class='acc-table' style='margin-top:10px'><tbody>"
                 f"<tr><td>Hız</td><td class='num'>{'—' if not rate else f'{rate:.0f} sn / ürün ({3600 / rate:.0f} ürün/saat)'}</td></tr>"
                 f"<tr><td>Son kayıt</td><td class='num'>{_dur(since)} önce</td></tr>"
                 f"<tr><td>Bu taramada eklenen</td><td class='num'>{st.saved_total}</td></tr>"
                 f"<tr><td>Tüm katalog için kalan</td><td class='num'>{eta_txt}</td></tr></tbody></table>")
    if st.last_products:
        items = "".join(f"<li>{html.escape(p)}</li>" for p in reversed(st.last_products))
        parts.append(f"<div style='font-size:12px;margin-top:8px;opacity:.8'>Son eklenenler:<ul style='margin:2px 0 0 "
                     f"18px'>{items}</ul></div>")
    parts.append("</div>")
    return "".join(parts)
