import { useEffect, useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, Trash2 } from "lucide-react";
import { api, imgUrl, type Any } from "../api";
import { useApp } from "../app-context";

const AYLAR = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"];
const GUNLER = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"];
const TAGS = ["İş", "Günlük", "Davet", "Spor", "Gezi", "Hafta sonu", "Kış", "Akşam"];
const iso = (d: Date) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;

export default function Diary() {
  const { tick } = useApp();
  const now = new Date();
  const [ym, setYm] = useState({ y: now.getFullYear(), m: now.getMonth() });
  const [entries, setEntries] = useState<Record<string, Any>>({});
  const [outfits, setOutfits] = useState<Any[]>([]);
  const [day, setDay] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [tags, setTags] = useState<string[]>([]);
  const [oid, setOid] = useState("");
  const month = `${ym.y}-${String(ym.m + 1).padStart(2, "0")}`;
  const load = () =>
    api.diary(month).then((r) => setEntries(Object.fromEntries(r.entries.map((e: Any) => [e.date, e])))).catch(() => {});
  useEffect(() => {
    load();
    api.outfits().then(setOutfits).catch(() => {});
  }, [month, tick]);
  useEffect(() => {
    const e = day ? entries[day] : null;
    setNote(e?.note ?? "");
    setTags(e?.tags ?? []);
    setOid(e?.outfit_id ?? "");
  }, [day, entries]);

  const cells = useMemo(() => {
    const first = new Date(ym.y, ym.m, 1);
    const lead = (first.getDay() + 6) % 7;
    const total = Math.ceil((lead + new Date(ym.y, ym.m + 1, 0).getDate()) / 7) * 7;
    return Array.from({ length: total }, (_, i) => new Date(ym.y, ym.m, 1 - lead + i));
  }, [ym]);
  const today = iso(now);
  const shift = (d: number) => setYm(({ y, m }) => { const x = new Date(y, m + d, 1); return { y: x.getFullYear(), m: x.getMonth() }; });
  const save = async () => {
    if (!day) return;
    await api.putDiary(day, { outfit_id: oid || null, note, tags });
    load();
  };
  return (
    <main className="page">
      <div className="page-head">
        <div>
          <h1>Kombin Günlüğü</h1>
          <p className="muted" style={{ margin: "6px 0 0" }}>Hangi gün ne giydiğini kaydet; gelecek günler için plan yap.</p>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <button className="btn ghost sm" onClick={() => shift(-1)} aria-label="Önceki ay"><ChevronLeft size={16} /></button>
          <h2 style={{ fontSize: 24, minWidth: 150, textAlign: "center" }} aria-live="polite">{AYLAR[ym.m]} {ym.y}</h2>
          <button className="btn ghost sm" onClick={() => shift(1)} aria-label="Sonraki ay"><ChevronRight size={16} /></button>
        </div>
      </div>
      <div className="split">
        <div className="cal" role="grid" aria-label="Takvim">
          {GUNLER.map((g) => (<div className="dow" key={g}>{g}</div>))}
          {cells.map((d) => {
            const k = iso(d);
            const e = entries[k];
            const out = d.getMonth() !== ym.m;
            return (
              <button key={k} className={`day${out ? " out" : ""}${k === today ? " today" : ""}${day === k ? " sel" : ""}`} onClick={() => setDay(k)} aria-label={`${d.getDate()} ${AYLAR[d.getMonth()]}${e?.outfit_name ? `, ${e.outfit_name}` : ""}`}>
                {e?.cover && <img src={imgUrl(e.cover, 200)} alt="" loading="lazy" />}
                <span className="n" style={e?.cover ? { background: "rgba(255,255,255,.85)", borderRadius: 99, padding: "0 6px", alignSelf: "flex-start" } : undefined}>{d.getDate()}</span>
                {e?.planned && <span className="plan">planlandı</span>}
                {e && <span className="shade">{e.outfit_name ?? e.note}</span>}
              </button>
            );
          })}
        </div>
        <aside className="card" style={{ padding: 16, position: "sticky", top: 84 }} aria-label="Gün ayrıntısı">
          {!day ? (
            <div className="empty" style={{ padding: "30px 8px" }}><h3>Bir gün seç</h3><p className="small">Kombin, not ve etiket ekleyebilirsin.</p></div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <h3 style={{ fontSize: 22 }}>{Number(day.slice(8))} {AYLAR[Number(day.slice(5, 7)) - 1]} {day.slice(0, 4)}</h3>
              <label className="field">Kombin
                <select className="select" style={{ width: "100%", marginTop: 5 }} value={oid} onChange={(e) => setOid(e.target.value)}>
                  <option value="">Kombin seçilmedi</option>
                  {outfits.map((o) => (<option key={o.id} value={o.id}>{o.name}</option>))}
                </select>
              </label>
              <label className="field">Not
                <textarea className="textarea" rows={3} value={note} onChange={(e) => setNote(e.target.value)} style={{ marginTop: 5 }} />
              </label>
              <div className="chips" role="group" aria-label="Vesile">
                {TAGS.map((t) => (<button key={t} className="chip" aria-pressed={tags.includes(t)} onClick={() => setTags((x) => (x.includes(t) ? x.filter((y) => y !== t) : [...x, t]))}>{t}</button>))}
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button className="btn" onClick={save} style={{ flex: 1 }}>Kaydet</button>
                {entries[day] && (
                  <button className="btn ghost" aria-label="Kaydı sil" onClick={async () => { await api.delDiary(day); load(); }}><Trash2 size={15} /></button>
                )}
              </div>
            </div>
          )}
        </aside>
      </div>
    </main>
  );
}
