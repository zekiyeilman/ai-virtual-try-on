import { useEffect, useMemo, useState } from "react";
import { Grid2x2, Rows3, Trash2 } from "lucide-react";
import { api, type Any } from "../api";
import { useApp } from "../app-context";
import Hanger from "../components/Hanger";
import ProductCard from "../components/ProductCard";
import { useGoKabin } from "../components/useGoKabin";

const CATS = [["", "Tümü"], ["ust", "Üst"], ["alt", "Alt"], ["elbise", "Elbise / Tulum"]];
const WHO = [["all", "Hepsi"], ["owned", "Sahip olduklarım"], ["tried", "Denediklerim"]];

export default function Wardrobe() {
  const { tick, refresh } = useApp();
  const [items, setItems] = useState<Any[] | null>(null);
  const [cat, setCat] = useState("");
  const [who, setWho] = useState("all");
  const [view, setView] = useState<"rail" | "grid">("rail");
  const go = useGoKabin();
  useEffect(() => {
    api.wardrobe().then(setItems).catch(() => setItems([]));
  }, [tick]);
  const shown = useMemo(
    () =>
      (items ?? []).filter((p) => (!cat || p.category === cat) && (who === "all" || (who === "owned" ? p.entry.owned : !p.entry.owned))),
    [items, cat, who],
  );
  const palette = useMemo(() => {
    const c: Record<string, number> = {};
    shown.forEach((p) => (p.colors ?? []).forEach((h: string) => (c[h] = (c[h] ?? 0) + 1)));
    return Object.entries(c).sort((a, b) => b[1] - a[1]).slice(0, 10).map(([h]) => h);
  }, [shown]);
  return (
    <main className="page">
      <div className="page-head">
        <div>
          <h1>Gardırop</h1>
          <p className="muted" style={{ margin: "6px 0 0" }}>
            {items ? `${shown.length} parça` : "Yükleniyor…"} · sahip olduklarını ve denediklerini bir arada gör.
          </p>
        </div>
        <div className="chips">
          <button className="chip" aria-pressed={view === "rail"} onClick={() => setView("rail")}>
            <Rows3 size={14} style={{ verticalAlign: -2 }} /> Askı
          </button>
          <button className="chip" aria-pressed={view === "grid"} onClick={() => setView("grid")}>
            <Grid2x2 size={14} style={{ verticalAlign: -2 }} /> Izgara
          </button>
        </div>
      </div>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", justifyContent: "space-between", marginBottom: 18 }}>
        <div className="chips" role="group" aria-label="Kategori">
          {CATS.map(([k, l]) => (
            <button key={k} className="chip" aria-pressed={cat === k} onClick={() => setCat(k)}>
              {l}
            </button>
          ))}
        </div>
        <div className="chips" role="group" aria-label="Kaynak">
          {WHO.map(([k, l]) => (
            <button key={k} className="chip" aria-pressed={who === k} onClick={() => setWho(k)}>
              {l}
            </button>
          ))}
        </div>
      </div>
      {palette.length > 0 && (
        <div className="palette" style={{ marginBottom: 14 }} aria-label="Gardırop renk paleti">
          <span className="small muted" style={{ marginRight: 6 }}>Renk paletin</span>
          {palette.map((h) => (
            <i key={h} style={{ background: h }} title={h} />
          ))}
        </div>
      )}
      {items && shown.length === 0 && (
        <div className="card empty">
          <h3>Bu filtrede parça yok</h3>
          <p>Kabin ekranından bir ürün deneyip gardıroba ekleyebilirsin.</p>
        </div>
      )}
      {view === "rail" ? (
        <div className="rail-wrap">
          <div className="rail">
            {shown.map((p) => (
              <Hanger key={p.id} p={p} onClick={() => go(p)} />
            ))}
          </div>
        </div>
      ) : (
        <div className="grid">
          {shown.map((p) => (
            <ProductCard
              key={p.id}
              p={p}
              onClick={() => go(p)}
              extra={
                <span style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span className="tag">{p.entry.owned ? "Sahibim" : "Denedim"}</span>
                  <span
                    role="button"
                    tabIndex={0}
                    aria-label="Gardıroptan çıkar"
                    className="iconbtn"
                    onClick={async (e) => {
                      e.stopPropagation();
                      await api.delWardrobe(p.id);
                      refresh();
                    }}
                  >
                    <Trash2 size={15} />
                  </span>
                </span>
              }
            />
          ))}
        </div>
      )}
    </main>
  );
}
