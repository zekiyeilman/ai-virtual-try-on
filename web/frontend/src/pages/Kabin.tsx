import { useEffect, useMemo, useRef, useState } from "react";
import { Heart, Layers, Link2, Pause, Play, Plus, Shirt, Upload, X } from "lucide-react";
import { api, imgUrl, type Any } from "../api";
import { useApp } from "../app-context";
import Viewer, { type Mode, type ViewName } from "../components/Viewer";
import Photo2D from "../components/Photo2D";
import Fit3D from "../components/Fit3D";
import ProductCard from "../components/ProductCard";
import { defaultSize, useFitDetails } from "../components/useFit";
import { FitItemsPanel, FitSkeleton, ZoneList } from "../components/ZoneList";

const CATS = [
  { k: "ust", label: "Üst" },
  { k: "alt", label: "Alt" },
  { k: "elbise", label: "Elbise / Tulum" },
];
export function zoneHeadline(size: string, z: Any): string | null {
  const t: string[] = (z?.zones ?? []).map((r: Any) => r.etiket).filter(Boolean);
  if (!t.length) return null;
  if (t.includes("dar")) return `${size} beden sana dar gelir`;
  if (t.every((x) => x === "bol" || x === "serbest")) return `${size} beden bol durur`;
  if (t.includes("rahat") || t.includes("bol")) return `${size} beden rahat durur`;
  return `${size} beden tam oturur`;
}
const STATUS_TR: Record<string, string> = { dar: "Dar", tam: "Tam", rahat: "Rahat", bol: "Bol" };

export default function Kabin() {
  const { profile, state, refresh, tick } = useApp();
  const [pane, setPane] = useState<"src" | "view" | "fit">("view");
  const [cat, setCat] = useState("ust");
  const [src, setSrc] = useState<"gardirop" | "istek" | "katalog">("gardirop");
  const [list, setList] = useState<Any[]>([]);
  const [q, setQ] = useState("");
  const [cat_items, setCatItems] = useState<{ total: number; items: Any[]; building?: boolean }>({ total: 0, items: [] });
  const [picks, setPicks] = useState<Record<string, Any>>({});
  const [primary, setPrimary] = useState<string | null>(null);
  const [size, setSize] = useState("M");
  const [view, setView] = useState<ViewName>("on");
  const [tab, setTab] = useState<"gorunum" | "uyum">(new URLSearchParams(window.location.search).get("tab") === "uyum" ? "uyum" : "gorunum");
  const [mode] = useState<Mode>("mannequin");
  const legacy3d = new URLSearchParams(window.location.search).get("silhouette") === "1"; // eski silüet gövdesi (devre dışı, bayrak)
  const [auto, setAuto] = useState(false);
  const [scene, setScene] = useState<Any>(null);
  const [detail, setDetail] = useState<Any>(null);
  const [otherSize, setOtherSize] = useState<Record<string, string>>({});
  const [url, setUrl] = useState("");
  const [fetchJob, setFetchJob] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const main = primary ? picks[primary] : null;
  const otherPicks = Object.values(picks).filter((p: Any) => main && p.id !== main.id && p.category !== "elbise" && main.category !== "elbise").slice(0, 1);
  const { details: odet } = useFitDetails(otherPicks.map((p: Any) => p.id), profile?.id, tick);
  const others = otherPicks.map((p: Any) => {
    const d = odet[p.id];
    const sz: string = otherSize[p.id] ?? (d ? defaultSize(d).size : "M");
    return { warn: d ? defaultSize(d).warn : null, id: p.id, name: p.name as string, cat: p.category as string, sub: p.sub as string, size: sz, sizes: (d?.sizes ?? []) as string[], zones: d?.zones?.[sz] };
  });

  // Gardırop / İstek listesi sayfalarından gelen seçim
  useEffect(() => {
    try {
      const raw = sessionStorage.getItem("kabin_pick");
      if (raw) {
        sessionStorage.removeItem("kabin_pick");
        const p = JSON.parse(raw);
        setCat(p.category ?? "ust");
        pick(p);
      }
    } catch {
      /* yoksay */
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // kaynak listesi
  useEffect(() => {
    if (src === "katalog") {
      const t = setTimeout(() => api.catalog({ q, category: cat, limit: 40 }).then(setCatItems).catch(() => {}), 200);
      return () => clearTimeout(t);
    }
    (src === "gardirop" ? api.wardrobe() : api.wishlist()).then(setList).catch(() => {});
  }, [src, q, cat, tick, profile?.id]);
  useEffect(() => {
    if (src === "katalog" && cat_items.building) {
      const t = setTimeout(() => setQ((x) => x + ""), 4000);
      return () => clearTimeout(t);
    }
  }, [cat_items, src]);

  // sahne
  useEffect(() => {
    if (!profile) return;
    let dead = false;
    api.scene({ profile: profile.id, product: main?.id, size: main ? size : undefined }).then((s) => !dead && setScene(s)).catch(() => {});
    return () => {
      dead = true;
    };
  }, [profile?.id, main?.id, size, tick]);
  // Görünüm sekmesi: yeni HD sonuç dosyası gelince (iş sayacından bağımsız) otomatik yenile
  useEffect(() => {
    if (!profile || tab !== "gorunum" || !main) return;
    const t = setInterval(() => {
      api.scene({ profile: profile.id, product: main.id, size }).then((s) => {
        setScene((old: Any) => (JSON.stringify(old?.results) === JSON.stringify(s?.results) && JSON.stringify(old?.heats) === JSON.stringify(s?.heats) ? old : s));
      }).catch(() => {});
    }, 10000);
    return () => clearInterval(t);
  }, [profile?.id, main?.id, size, tab]);
  useEffect(() => {
    if (!main || !profile) {
      setDetail(null);
      return;
    }
    api.product(main.id, profile.id).then(setDetail).catch(() => setDetail(null));
  }, [main?.id, profile?.id, tick]);

  const sizes: string[] = useMemo(() => {
    const s = detail?.sizes?.length ? detail.sizes : state?.options.sizes ?? [];
    return s;
  }, [detail, state]);
  useEffect(() => {
    if (sizes.length && !sizes.includes(size)) setSize(detail?.analysis?.recommended ?? (sizes.includes("M") ? "M" : sizes[Math.floor(sizes.length / 2)]));
  }, [sizes, detail]);

  const pick = (p: Any) => {
    const c = p.category ?? cat;
    setPicks((o) => {
      const n: Record<string, Any> = { ...o, [c]: p };
      if (c === "elbise") {
        delete n.ust;
        delete n.alt;
      } else delete n.elbise;
      return n;
    });
    setPrimary(c);
    setPane("view");
    const rec = (p.recommended as string) || null;
    if (rec) setSize(rec);
  };
  const unpick = (c: string) => {
    setPicks((o) => {
      const n = { ...o };
      delete n[c];
      return n;
    });
    if (primary === c) setPrimary(Object.keys(picks).find((k) => k !== c) ?? null);
  };

  // klavye
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.matches?.("input,textarea,select")) return;
      const m: Record<string, () => void> = {
        "1": () => setView("on"),
        "2": () => setView("yan"),
        "3": () => setView("arka"),
        g: () => setTab("gorunum"),
        u: () => setTab("uyum"),
      };
      m[e.key.toLowerCase()]?.();
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);

  useEffect(() => {
    // bağlantıdan çekme sonucu: hata (ör. site engeli) ya da başarı Türkçe mesajla gösterilir
    const j = fetchJob ? state?.jobs?.find((x: Any) => x.id === fetchJob) : null;
    if (!j) return;
    if (j.status === "error") {
      setMsg(j.message || "Ürün çekilemedi; daha sonra tekrar dene.");
      setFetchJob(null);
    } else if (j.status === "done") {
      setMsg("Ürün gardırobuna eklendi.");
      setFetchJob(null);
      setSrc("gardirop");
    } else if (j.status === "waiting_lock") setMsg("Sırada: paylaşılan klasör başka bir işte.");
    else setMsg(`Ürün çekiliyor… ${Math.round((j.progress ?? 0) * 100)}%`);
  }, [state, fetchJob]);
  const doFetch = async () => {
    if (!url.trim()) return;
    try {
      setMsg("Bağlantı işleniyor…");
      const job = await api.fetchUrl(url.trim());
      setFetchJob(job?.id ?? null);
      setUrl("");
      setMsg("Ürün çekiliyor; üst çubuktan ilerlemeyi izleyebilirsin.");
      refresh();
    } catch (e) {
      setMsg((e as Error).message);
    }
  };
  const doUpload = async (f?: File) => {
    if (!f) return;
    try {
      const p = await api.upload(f, {
        name: ((n: string) => (n.length < 4 ? "Yüklenen kıyafet" : n))(f.name.replace(/\.[^.]+$/, "")),
        garment_type: Object.values(state.options.garment_types)[cat === "ust" ? 0 : cat === "alt" ? 1 : 3] as string,
      });
      setSrc("gardirop");
      pick(p);
      setMsg("Kıyafetin gardırobuna eklendi.");
    } catch (e) {
      setMsg((e as Error).message);
    }
  };
  const doTryon = async () => {
    if (!main) return;
    try {
      await api.tryon({ product_id: main.id, size });
      setMsg(`${size} bedeni deneme kuyruğa alındı.`);
      refresh();
    } catch (e) {
      setMsg((e as Error).message);
    }
  };
  const act = async (kind: "gardirop" | "istek" | "kombin") => {
    if (!main) return;
    try {
      if (kind === "gardirop") await api.putWardrobe(main.id, { owned: true });
      if (kind === "istek") await api.putWishlist(main.id);
      if (kind === "kombin") {
        const items = Object.values(picks).map((p: Any) => ({ product_id: p.id, size }));
        await api.createOutfit({ name: "Yeni kombin", items });
      }
      setMsg(kind === "gardirop" ? "Gardıroba eklendi." : kind === "istek" ? "İstek listesine eklendi." : "Kombin oluşturuldu; Kombinler sayfasında.");
      refresh();
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  const shown = (src === "katalog" ? cat_items.items.map((p) => ({ ...p, category: p.category })) : list).filter((p) => src === "katalog" || !cat || p.category === cat);
  const card = detail?.cards?.[size];
  const zn = detail?.zones?.[size];
  const znHead = zoneHeadline(size, zn);
  const recSize: string | undefined = zn?.recommended ?? detail?.analysis?.recommended;
  const unsold = (s: string) => !!detail?.zones && Object.values(detail.zones as Any).some((z: Any) => z?.sold_sizes) && !(Object.values(detail.zones as Any).find((z: Any) => z?.sold_sizes) as Any).sold_sizes.includes(s);
  // önerilen bedende (esneme sonrası) hâlâ dar bölge varsa ürün uygun değil
  const recZones: Any[] = (recSize && detail?.zones?.[recSize]?.zones) || [];
  const tightRec = recZones.filter((r: Any) => r.etiket === "dar" && r.etkin_pay != null && r.etkin_pay < 0)
    .sort((a: Any, b: Any) => a.ham_pay - b.ham_pay)[0];
  const maxSize = sizes.length ? sizes[sizes.length - 1] : undefined;
  const BOLGE_LOC: Record<string, string> = { GÖĞÜS: "göğüste", BEL: "belde", KALÇA: "kalçada" };
  const znWhy = zn && !tightRec ? [
    recSize === size ? `Seçtiğin beden önerimizle aynı (${recSize}).` : `Önerimiz ${recSize}: ürünün tasarlanan bolluğu senin ölçülerinde en iyi bu bedende oluşuyor.`,
    zn.look_size && zn.look_size !== recSize ? `Mankendeki görünümü ${zn.look_size} bedeni verir; mankenle aynı bolluğu istiyorsan onu dene.` : "",
  ].filter(Boolean).join(" ") : null;
  const znNote = String(zn?.recommendation_basis ?? "").includes("kalıp bolluğu") ? "Manken bedeni bilinmiyor; öneri kalıba göre tahmin." : null;
  useEffect(() => {
    // ←/→: beden değiştir (form alanlarındayken değil)
    const f = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (!sizes.length || ["INPUT", "SELECT", "TEXTAREA"].includes(t?.tagName) || e.altKey || e.ctrlKey || e.metaKey) return;
      const i = sizes.indexOf(size);
      if (e.key === "ArrowLeft" && i > 0) setSize(sizes[i - 1]);
      if (e.key === "ArrowRight" && i >= 0 && i < sizes.length - 1) setSize(sizes[i + 1]);
    };
    window.addEventListener("keydown", f);
    return () => window.removeEventListener("keydown", f);
  }, [sizes, size]);
  const tryonSize = scene?.tryon?.size;
  const meshReady = scene?.status === "ready";
  const mannequinStatus = profile?.mannequin?.status;

  return (
    <main className="page" style={{ paddingTop: 20 }}>
      <div className="panes" role="tablist" aria-label="Bölümler">
        {([["src", "Parçalar"], ["view", "Görünüm"], ["fit", "Uyum"]] as const).map(([k, l]) => (
          <button key={k} role="tab" className="chip" aria-pressed={pane === k} onClick={() => setPane(k)}>
            {l}
          </button>
        ))}
      </div>
      <div className="kabin" data-pane={pane}>
        {/* SOL: kaynaklar */}
        <section className="col left card" aria-label="Kaynaklar">
          <div className="panel">
            <h2>Parçalar</h2>
            <div className="chips" role="group" aria-label="Kategori">
              {CATS.map((c) => (
                <button key={c.k} className="chip" aria-pressed={cat === c.k} onClick={() => setCat(c.k)}>
                  {c.label}
                </button>
              ))}
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              <label className="sr" htmlFor="url">
                Ürün bağlantısı
              </label>
              <input id="url" className="input" placeholder="DeFacto, Trendyol veya Koton bağlantısı" value={url} onChange={(e) => setUrl(e.target.value)} onKeyDown={(e) => e.key === "Enter" && doFetch()} />
              <button className="btn sm" onClick={doFetch} aria-label="Bağlantıdan çek" title="Bağlantıdan çek">
                <Link2 size={16} />
              </button>
              <button className="btn ghost sm" onClick={() => fileRef.current?.click()} aria-label="Kendi kıyafetini yükle" title="Kendi kıyafetini yükle">
                <Upload size={16} />
              </button>
              <input ref={fileRef} type="file" accept="image/*" hidden onChange={(e) => doUpload(e.target.files?.[0])} />
            </div>
            {msg && (
              <div className="small muted" role="status">
                {msg}
              </div>
            )}
            <div className="chips" role="group" aria-label="Kaynak">
              <button className="chip" aria-pressed={src === "gardirop"} onClick={() => setSrc("gardirop")}>
                Gardırop
              </button>
              <button className="chip" aria-pressed={src === "istek"} onClick={() => setSrc("istek")}>
                İstek listesi
              </button>
              <button className="chip" aria-pressed={src === "katalog"} onClick={() => setSrc("katalog")}>
                Katalog
              </button>
            </div>
            {src === "katalog" && <input className="input" placeholder="Katalogda ara" aria-label="Katalogda ara" value={q} onChange={(e) => setQ(e.target.value)} />}
            <div className="scroll">
              {src === "katalog" && cat_items.building && <p className="muted small">Katalog hazırlanıyor, birkaç saniye içinde dolacak…</p>}
              {shown.length === 0 && !(src === "katalog" && cat_items.building) && (
                <div className="empty">
                  <h3>Burada henüz parça yok</h3>
                  <p className="small">Bir bağlantı yapıştır, kendi kıyafetini yükle ya da katalogdan seç.</p>
                </div>
              )}
              <div className="grid" style={{ gridTemplateColumns: "repeat(2,1fr)", gap: 10 }}>
                {shown.map((p: Any) => (
                  <ProductCard key={p.id} p={p} pressed={picks[p.category]?.id === p.id} onClick={() => pick(p)} />
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* ORTA: görüntüleyici */}
        <section className="col stage-col card stage" aria-label="Görünüm ve 3B uyum">
          <div className="stage-top">
            <div className="seg" role="tablist" aria-label="Görünüm türü">
              {([["gorunum", "Görünüm"], ["uyum", "3B Uyum"]] as const).map(([k, l]) => (
                <button key={k} role="tab" aria-selected={tab === k} aria-pressed={tab === k} onClick={() => setTab(k)}>
                  {l}
                </button>
              ))}
            </div>
            {(tab === "gorunum" || legacy3d) && (
              <div className="seg" role="group" aria-label="Görünüş">
                {([["on", "Ön"], ["yan", "Yan"], ["arka", "Arka"]] as const).map(([k, l]) => (
                  <button key={k} aria-pressed={view === k} onClick={() => setView(k)}>
                    {l}
                  </button>
                ))}
              </div>
            )}
          </div>
          <div className="cv">
            <div>
              {tab === "gorunum" ? (
                <Photo2D scene={scene} view={view} />
              ) : legacy3d ? (
                <Viewer scene={scene} view={view} mode={mode} auto={false} onSnap={setView} />
              ) : (
                <Fit3D scene={scene} items={[
                  ...(main ? [{ id: main.id, zones: detail?.zones?.[size], cat: main.category ?? cat, sub: main.sub, name: main.name, size }] : []),
                  ...others.map((o) => ({ id: o.id, zones: o.zones, cat: o.cat, sub: o.sub, name: o.name, size: o.size })),
                ]} />
              )}
            </div>
            {!meshReady && tab === "uyum" && (
              <div className="notice">
                <h3 style={{ color: "var(--ink)", marginBottom: 6 }}>{mannequinStatus === "running" || state?.jobs.some((j: Any) => j.kind === "mannequin" && ["running", "queued"].includes(j.status)) ? "3B manken hazırlanıyor" : "3B manken henüz yok"}</h3>
                <span className="small">Profil sayfasından fotoğraflarını yükleyip mankenini üretebilirsin.</span>
              </div>
            )}
          </div>
          <div className="stage-bottom">
            <div className="sizes" role="group" aria-label="Beden">
              {sizes.map((s) => (
                <button key={s} className="size" aria-pressed={size === s} onClick={() => setSize(s)} style={unsold(s) ? { opacity: 0.45 } : undefined}
                  title={unsold(s) ? "Bu beden satılmıyor" : recSize === s ? "Önerilen beden" : undefined}>
                  {s}
                  {unsold(s) && <span className="small" style={{ display: "block", fontSize: 9, lineHeight: 1 }}>satılmıyor</span>}
                  {recSize === s && <span className="rec" />}
                  {detail?.tried_sizes?.includes(s) && <span className="has" />}
                </button>
              ))}
            </div>
            {main && tryonSize && tryonSize !== size && (
              <div className="hint">
                Gösterilen deneme {tryonSize} bedeni. {size} için{" "}
                <button className="chip" onClick={doTryon} style={{ minHeight: 28, padding: "2px 10px" }}>
                  yeni deneme başlat
                </button>
              </div>
            )}
            {main && tightRec && (
              <div className="hint" role="status" style={{ color: "#b3261e" }}>
                Uyarı: bu ürün önerilen bedende bile dar; denemek istersen “Bu bedeni dene” yine çalışır.
              </div>
            )}
            {main && scene && !scene.tryon && (
              <div className="hint" role="status">
                Bu parça için henüz deneme yok; beden seçip “Bu bedeni dene” de.
              </div>
            )}
            {!main && <div className="hint">Soldan bir parça seç; 1-2-3 ile görünüş, G / U ile Görünüm / 3B Uyum değişir.</div>}
          </div>
        </section>

        {/* SAĞ: Görünümün */}
        <section className="col right card" aria-label="Görünümün">
          <div className="panel">
            <h2>Görünümün</h2>
            <div className="scroll">
              {Object.entries(picks).length === 0 && (
                <div className="empty" style={{ padding: "28px 8px" }}>
                  <h3>Henüz parça seçmedin</h3>
                  <p className="small">Seçtiğin parçalar burada, beden uyumu ve gerekçesiyle birlikte görünür.</p>
                </div>
              )}
              <div style={{ display: "flex", flexDirection: "column", gap: 8, marginBottom: 12 }}>
                {Object.entries(picks).map(([c, p]) => (
                  <div className="picked" key={c} style={primary === c ? { borderColor: "var(--ink)" } : undefined}>
                    <img src={imgUrl(p.thumb || p.cutout, 120)} alt="" />
                    <button className="t" style={{ background: "none", border: 0, textAlign: "left", padding: 0 }} onClick={() => setPrimary(c)}>
                      <div>{p.name}</div>
                      <div className="small muted">{CATS.find((x) => x.k === c)?.label}</div>
                    </button>
                    <button className="iconbtn" onClick={() => unpick(c)} aria-label={`${p.name} parçasını kaldır`}>
                      <X size={16} />
                    </button>
                  </div>
                ))}
              </div>
              {main && (
                <>
                  {tightRec ? (
                    <div role="alert">
                      <div className="verdict" style={{ color: "#b3261e" }}>Bu ürün sana uygun değil</div>
                      <div className="small" style={{ color: "#b3261e" }}>
                        {recSize === maxSize ? `En büyük beden (${recSize})` : `Önerilen beden (${recSize})`} bile {BOLGE_LOC[tightRec.bolge] ?? tightRec.bolge} {Math.abs(tightRec.ham_pay).toFixed(0)} cm dar.
                      </div>
                    </div>
                  ) : (
                    <>
                      <div className="small muted">Önerilen beden</div>
                      <div className="verdict">{zn?.recommended ?? detail?.analysis?.recommended ? `${zn?.recommended ?? detail.analysis.recommended} beden` : "Analiz hazırlanıyor"}</div>
                    </>
                  )}
                  {card || zn ? (
                    <>
                      {others.length > 0 && <div className="small" style={{ fontWeight: 600, marginTop: 8 }}>{main?.name}</div>}
                      <p style={{ margin: "10px 0 4px", fontWeight: 600 }}>{znHead ?? card?.headline}</p>
                      {zn
                        ? <ZoneList z={zn} />
                        : detail?.zones_pending ? <FitSkeleton />
                        : (card?.rows ?? []).filter((r: Any) => r.status).map((r: Any) => (
                            <div className="zone" key={r.key}>
                              <b>{r.zone}</b>
                              <span className={`pill ${r.status}`}>{STATUS_TR[r.status]}</span>
                              <span className="small muted" style={{ gridColumn: "1/-1" }}>
                                ürün {Math.round(r.garment_cm)} cm · sen {Math.round(r.body_cm)} cm · {r.ease_cm >= 0 ? "+" : "−"}{Math.abs(r.ease_cm).toFixed(0)} cm pay
                              </span>
                            </div>
                          ))}
                      {(znWhy || card?.why) && (
                        <div className="card" style={{ padding: 12, marginTop: 10, boxShadow: "none", background: "var(--bg)" }}>
                          <div className="small" style={{ fontWeight: 600, marginBottom: 2 }}>Neden bu beden?</div>
                          <div className="small muted">{znWhy ?? card?.why}</div>
                          {znNote && <div className="small muted" style={{ marginTop: 4, fontStyle: "italic" }}>{znNote}</div>}
                        </div>
                      )}
                      {others.length > 0 && (
                        <div style={{ marginTop: 14, borderTop: "1px solid var(--line, #e5ded2)", paddingTop: 6 }}>
                          <div className="small muted">Kombindeki diğer parça</div>
                          <FitItemsPanel items={others} onSize={(id, sz) => setOtherSize((m) => ({ ...m, [id]: sz }))} />
                        </div>
                      )}
                    </>
                  ) : (
                    <p className="small muted">Bu ürün için uyum analizi arka planda hazırlanıyor.</p>
                  )}
                </>
              )}
            </div>
            <div className="actions">
              <button className="btn" onClick={() => act("gardirop")} disabled={!main}>
                <Shirt size={16} /> Gardıroba ekle
              </button>
              <button className="btn ghost" onClick={() => act("istek")} disabled={!main}>
                <Heart size={16} /> İstek listesine ekle
              </button>
              <button className="btn ghost" onClick={() => act("kombin")} disabled={!main}>
                <Layers size={16} /> Kombine ekle
              </button>
              <button className="btn accent" onClick={doTryon} disabled={!main}>
                <Plus size={16} /> Bu bedeni dene
              </button>
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}
