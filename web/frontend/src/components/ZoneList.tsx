import type { Any } from "../api";

const ZONE_TR: Record<string, string> = { GÖĞÜS: "Göğüs", BEL: "Bel", KALÇA: "Kalça" };

export function ZoneList({ z }: { z: Any }) {
  return (
    <>
      {(z?.zones ?? []).map((r: Any) => (
        <div className="zone" key={r.bolge}>
          <b>{ZONE_TR[r.bolge] ?? r.bolge}</b>
          <span className={`pill ${r.etiket === "serbest" ? "bol" : r.etiket ?? ""}`}>{r.durum ?? "veri yok"}</span>
          <span className="small muted" style={{ gridColumn: "1/-1" }}>
            {r.etkin_pay == null
              ? "veri yok"
              : `ürün ${r.kaynak === "≈ tahmin" ? "≈ " : ""}${Math.round(r.urun_cm)} cm${r.kaynak === "≈ tahmin" ? " (yaklaşık)" : ""} · sen ${Math.round(r.vucut_cm)} cm · ${r.ham_pay >= 0 ? "+" : "−"}${Math.abs(r.ham_pay).toFixed(0)} cm pay`}
          </span>
        </div>
      ))}
    </>
  );
}

export function FitSkeleton() {
  return (
    <div className="skel" aria-busy="true" aria-label="Uyum hesaplanıyor">
      <i /><i /><i />
    </div>
  );
}

/** Üst + alt (ya da tek parça) için bölge listesi; her ürün kendi başlığı ve bedeniyle. */
export function FitItemsPanel({ items, onSize }: { items: { id: string; name: string; size: string; sizes: string[]; zones: Any; warn?: string | null }[]; onSize?: (id: string, s: string) => void }) {
  return (
    <>
      {items.map((it) => (
        <section key={it.id} aria-label={it.name} style={{ marginTop: 10 }}>
          <div style={{ display: "flex", gap: 8, alignItems: "center", justifyContent: "space-between" }}>
            <b className="small">{it.name}</b>
            {onSize ? (
              <select className="select" style={{ padding: "2px 24px 2px 8px", fontSize: 12 }} aria-label={`${it.name} bedeni`} value={it.size} onChange={(e) => onSize(it.id, e.target.value)}>
                {it.sizes.map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </select>
            ) : (
              <span className="small muted">{it.size}</span>
            )}
          </div>
          {it.warn && <div className="small" role="alert" style={{ color: "#b3261e", margin: "4px 0" }}>{it.warn}</div>}
          {it.zones ? <ZoneList z={it.zones} /> : <FitSkeleton />}
        </section>
      ))}
    </>
  );
}
