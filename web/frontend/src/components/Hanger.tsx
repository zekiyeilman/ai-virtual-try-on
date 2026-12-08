import { imgUrl, type Any } from "../api";

export default function Hanger({ p, onClick }: { p: Any; onClick: () => void }) {
  return (
    <button className="hang" onClick={onClick} aria-label={`${p.name}: Kabinde dene`}>
      <svg className="hook" viewBox="0 0 30 30" aria-hidden>
        <path d="M15 28 V16 c0-3 5-3 5-7 a5 5 0 1 0-10 0" fill="none" stroke="#8c867a" strokeWidth="2" strokeLinecap="round" />
      </svg>
      <div className="gimg">
        {p.cutout ? <img src={imgUrl(p.cutout, 0)} alt="" loading="lazy" /> : <img className="photo" src={imgUrl(p.thumb, 360)} alt="" loading="lazy" />}
      </div>
      <div className="cap">{p.name}</div>
      <div className="small muted">{p.source}</div>
    </button>
  );
}
