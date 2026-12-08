import { imgUrl, type Any } from "../api";

const FIT_TR: Record<string, string> = { dar: "dar gelir", tam: "tam oturur", rahat: "rahat", bol: "bol" };

export default function ProductCard({ p, onClick, pressed, extra }: { p: Any; onClick?: () => void; pressed?: boolean; extra?: React.ReactNode }) {
  const src = p.thumb || p.cutout;
  return (
    <button className="pcard" onClick={onClick} aria-pressed={pressed} title={p.name}>
      <div className="ph">{src ? <img src={imgUrl(src, 360)} alt={p.name} loading="lazy" /> : null}</div>
      <div className="meta">
        <span className="nm">{p.name}</span>
        <span className="sub">
          {p.source}
          {p.fit_badge?.fit === "dar" ? "" : (p.fit_badge?.size ?? p.recommended) ? ` · öneri ${p.fit_badge?.size ?? p.recommended}` : ""}
        </span>
        {p.fit_badge && (
          <span className={`pill ${p.fit_badge.fit}`} style={{ alignSelf: "flex-start", marginTop: 4 }}>
            {p.fit_badge.fit === "dar" ? "uymuyor" : `${p.fit_badge.size} · ${FIT_TR[p.fit_badge.fit]}`}
          </span>
        )}
        {extra}
      </div>
    </button>
  );
}
