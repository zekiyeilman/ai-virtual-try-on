import { useEffect, useState } from "react";
import { Plus, Trash2, X } from "lucide-react";
import { api, imgUrl, type Any } from "../api";
import { useApp } from "../app-context";
import { type ViewName } from "../components/Viewer";
import Photo2D from "../components/Photo2D";
import Fit3D from "../components/Fit3D";
import { defaultSize, useFitDetails } from "../components/useFit";
import { FitItemsPanel } from "../components/ZoneList";

const TAGS = ["İş", "Günlük", "Davet", "Spor", "Gezi", "Hafta sonu", "Kış", "Akşam"];

export default function Outfits() {
  const { tick, refresh, state, profile } = useApp();
  const [list, setList] = useState<Any[] | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [scene, setScene] = useState<Any>(null);
  const [wardrobe, setWardrobe] = useState<Any[]>([]);
  const [view, setView] = useState<ViewName>("on");
  const [tab, setTab] = useState<"gorunum" | "uyum">("gorunum");
  const [body, setBody] = useState<Any>(null);
  const load = () => api.outfits().then(setList).catch(() => setList([]));
  useEffect(() => {
    load();
    api.wardrobe().then(setWardrobe).catch(() => {});
  }, [tick]);
  const cur = list?.find((o) => o.id === sel) ?? null;
  useEffect(() => {
    if (!sel) return setScene(null);
    api.outfitScene(sel).then(setScene).catch(() => setScene(null));
  }, [sel, tick, cur?.items.length]);
  const sizes: string[] = state?.options.sizes ?? [];
  useEffect(() => {
    if (tab === "uyum" && profile && !body) api.scene({ profile: profile.id }).then(setBody).catch(() => {});
  }, [tab, profile?.id]);
  const { details } = useFitDetails(tab === "uyum" && cur ? cur.items.map((i: Any) => i.product_id) : [], profile?.id, tick);
  const fitItems = (cur?.items ?? []).map((i: Any) => {
    const w = wardrobe.find((x) => x.id === i.product_id);
    return { id: i.product_id as string, name: i.name as string, cat: (i.category ?? w?.category ?? "ust") as string, sub: w?.sub as string | undefined, size: i.size as string, sizes: (details[i.product_id]?.sizes ?? sizes) as string[], zones: details[i.product_id]?.zones?.[i.size], warn: details[i.product_id] ? defaultSize(details[i.product_id]).warn : null };
  });

  const create = async () => {
    const o = await api.createOutfit({ name: "Yeni kombin", items: [] });
    await load();
    setSel(o.id);
    refresh();
  };
  const patch = async (b: Any) => {
    if (!cur) return;
    await api.patchOutfit(cur.id, b);
    await load();
  };
  const addItem = async (id: string) => {
    if (!cur || cur.items.some((i: Any) => i.product_id === id)) return;
    const p = wardrobe.find((w) => w.id === id);
    // elbise tek başına; aynı kategoriden ikinci parça eskisinin yerine geçer
    const keep = cur.items.filter((i: Any) => p && i.category !== p.category && p.category !== "elbise" && i.category !== "elbise");
    const d = await api.product(id, profile?.id).catch(() => null);
    const sz = d?.zones && Object.keys(d.zones).length ? defaultSize(d).size : (p?.recommended ?? "M");
    patch({ items: [...keep, { product_id: id, size: sz }].map((i: Any) => ({ product_id: i.product_id, size: i.size })) });
  };
  return (
    <main className="page">
      <div className="page-head">
        <div>
          <h1>Kombinler</h1>
          <p className="muted" style={{ margin: "6px 0 0" }}>Gardırobundaki parçalardan kombin kur, mankende gör.</p>
        </div>
        <button className="btn" onClick={create}>
          <Plus size={16} /> Yeni kombin
        </button>
      </div>
      <div className="split">
        <div>
          {list && list.length === 0 && (
            <div className="card empty">
              <h3>Henüz kombin yok</h3>
              <p>“Yeni kombin” ile başla ya da Kabin’de “Kombine ekle” de.</p>
            </div>
          )}
          <div className="outfits">
            {(list ?? []).map((o) => (
              <button key={o.id} className="card ocard" style={{ textAlign: "left", padding: 0, outline: sel === o.id ? "2px solid var(--accent)" : undefined }} onClick={() => setSel(o.id)} aria-pressed={sel === o.id}>
                <div className="cover">
                  {o.items.length === 0 && <span className="muted small" style={{ margin: "auto" }}>Parça eklenmedi</span>}
                  {o.items.slice(0, 3).map((i: Any) => (
                    <img key={i.product_id} src={imgUrl(i.thumb, 360)} alt={i.name} loading="lazy" />
                  ))}
                </div>
                <div className="body">
                  <h3 style={{ fontSize: 20 }}>{o.name}</h3>
                  <div className="chips">
                    {o.tags.map((t: string) => (
                      <span className="tag" key={t}>
                        {t}
                      </span>
                    ))}
                  </div>
                  <span className="small muted">{o.items.map((i: Any) => i.name).join(" + ") || "—"}</span>
                </div>
              </button>
            ))}
          </div>
        </div>
        <aside className="card" style={{ padding: 16, position: "sticky", top: 84 }} aria-label="Kombin ayrıntısı">
          {!cur ? (
            <div className="empty" style={{ padding: "30px 8px" }}>
              <h3>Bir kombin seç</h3>
              <p className="small">Seçince mankende görürsün ve düzenleyebilirsin.</p>
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ height: tab === "uyum" ? 520 : 360, position: "relative", borderRadius: 14, overflow: "hidden", background: "var(--bg2)" }}>
                <div className="outfit-cv" style={{ position: "absolute", inset: 0 }}>
                  {tab === "gorunum" ? <Photo2D scene={scene} view={view} /> : <Fit3D scene={body} items={fitItems} labels={false} />}
                </div>
                <div className="seg" style={{ position: "absolute", top: 8, left: 8, zIndex: 3 }} role="group" aria-label="Sekme">
                  {([["gorunum", "Görünüm"], ["uyum", "3B Uyum"]] as const).map(([k, l]) => (
                    <button key={k} aria-pressed={tab === k} onClick={() => setTab(k)}>
                      {l}
                    </button>
                  ))}
                </div>
                {tab === "gorunum" && (
                  <div className="seg" style={{ position: "absolute", top: 8, right: 8 }} role="group" aria-label="Görünüş">
                    {([["on", "Ön"], ["yan", "Yan"], ["arka", "Arka"]] as const).map(([k, l]) => (
                      <button key={k} aria-pressed={view === k} onClick={() => setView(k)}>
                        {l}
                      </button>
                    ))}
                  </div>
                )}
              </div>
              {tab === "uyum" && fitItems.length > 0 && <FitItemsPanel items={fitItems} />}
              <label className="field">
                Kombin adı
                <input className="input" defaultValue={cur.name} key={cur.id + "n"} onBlur={(e) => e.target.value !== cur.name && patch({ name: e.target.value })} />
              </label>
              <div>
                <div className="small muted" style={{ marginBottom: 6 }}>Parçalar</div>
                {cur.items.map((i: Any) => (
                  <div className="picked" key={i.product_id} style={{ marginBottom: 6 }}>
                    <img src={imgUrl(i.thumb, 120)} alt="" />
                    <div className="t">
                      <div>{i.name}</div>
                      <select className="select" style={{ padding: "2px 24px 2px 8px", fontSize: 12 }} aria-label="Beden" value={i.size} onChange={(e) => patch({ items: cur.items.map((x: Any) => ({ product_id: x.product_id, size: x.product_id === i.product_id ? e.target.value : x.size })) })}>
                        {sizes.map((s) => (
                          <option key={s}>{s}</option>
                        ))}
                      </select>
                    </div>
                    <button className="iconbtn" aria-label={`${i.name} parçasını çıkar`} onClick={() => patch({ items: cur.items.filter((x: Any) => x.product_id !== i.product_id).map((x: Any) => ({ product_id: x.product_id, size: x.size })) })}>
                      <X size={16} />
                    </button>
                  </div>
                ))}
                <label className="sr" htmlFor="addp">Gardıroptan parça ekle</label>
                <select id="addp" className="select" style={{ width: "100%" }} value="" onChange={(e) => addItem(e.target.value)}>
                  <option value="">Gardıroptan parça ekle…</option>
                  {wardrobe.map((w) => (
                    <option key={w.id} value={w.id}>
                      {w.name}
                    </option>
                  ))}
                </select>
              </div>
              <div className="chips" role="group" aria-label="Etiketler">
                {TAGS.map((t) => (
                  <button key={t} className="chip" aria-pressed={cur.tags.includes(t)} onClick={() => patch({ tags: cur.tags.includes(t) ? cur.tags.filter((x: string) => x !== t) : [...cur.tags, t] })}>
                    {t}
                  </button>
                ))}
              </div>
              <label className="field">
                Not
                <textarea className="textarea" rows={2} defaultValue={cur.note} key={cur.id + "t"} onBlur={(e) => e.target.value !== cur.note && patch({ note: e.target.value })} />
              </label>
              <button
                className="btn ghost"
                onClick={async () => {
                  await api.delOutfit(cur.id);
                  setSel(null);
                  load();
                  refresh();
                }}
              >
                <Trash2 size={15} /> Kombini sil
              </button>
            </div>
          )}
        </aside>
      </div>
    </main>
  );
}
