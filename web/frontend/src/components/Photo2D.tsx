import { useRef, useState } from "react";
import { Minus, Plus, RotateCcw } from "lucide-react";
import type { Any } from "../api";
import type { ViewName } from "./Viewer";

// "Görünüm": HD giydirme sonuçları temiz 2B görüntüleyicide. Oran korunur (object-fit: contain); kaydırma, yakınlaştırma,
// isteğe bağlı önce/sonra sürgüsü (özgün fotoğraf ↔ sonuç) ve ısı haritası görüntüsü.
export default function Photo2D({ scene, view }: { scene: Any; view: ViewName }) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [cmp, setCmp] = useState(false);
  const [heat, setHeat] = useState(false);
  const [split, setSplit] = useState(50);
  const drag = useRef<{ x: number; y: number; px: number; py: number } | null>(null);
  const res: string | undefined = (heat ? scene?.heats?.[view] : undefined) ?? scene?.results?.[view];
  const orig: string | undefined = scene?.originals?.[view];
  const shown = res ?? orig;
  const clamp = (z: number) => Math.min(5, Math.max(1, z));
  const reset = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };
  if (!shown) {
    return (
      <div className="notice" style={{ position: "static" }}>
        <h3 style={{ color: "var(--ink)", marginBottom: 6 }}>Görüntü yok</h3>
        <span className="small">Bu görünüş için fotoğraf ya da deneme sonucu henüz yok.</span>
      </div>
    );
  }
  const tf = `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`;
  return (
    <div className="photo2d" data-testid="photo2d">
      <div
        className="p2-stage"
        onWheel={(e) => setZoom((z) => clamp(z * (e.deltaY < 0 ? 1.12 : 0.89)))}
        onPointerDown={(e) => {
          if (zoom <= 1) return;
          drag.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
          (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => drag.current && setPan({ x: drag.current.px + e.clientX - drag.current.x, y: drag.current.py + e.clientY - drag.current.y })}
        onPointerUp={() => (drag.current = null)}
        style={{ cursor: zoom > 1 ? "grab" : "default" }}
      >
        <div className="p2-inner" style={{ transform: tf }}>
          <img src={shown} alt="Giydirme sonucu" draggable={false} />
          {cmp && orig && res && (
            <img src={orig} alt="Özgün fotoğraf" draggable={false} style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }} />
          )}
          {cmp && orig && res && <div className="p2-split" style={{ left: `${split}%` }} />}
        </div>
      </div>
      <div className="p2-ctl">
        <button className="iconbtn" onClick={() => setZoom((z) => clamp(z * 1.25))} aria-label="Yakınlaştır">
          <Plus size={16} />
        </button>
        <button className="iconbtn" onClick={() => setZoom((z) => clamp(z / 1.25))} aria-label="Uzaklaştır">
          <Minus size={16} />
        </button>
        <button className="iconbtn" onClick={reset} aria-label="Sıfırla">
          <RotateCcw size={16} />
        </button>
        {orig && res && (
          <label className="chk">
            <input type="checkbox" checked={cmp} onChange={(e) => setCmp(e.target.checked)} /> Önce / sonra
          </label>
        )}
        {scene?.heats?.[view] && (
          <label className="chk">
            <input type="checkbox" checked={heat} onChange={(e) => setHeat(e.target.checked)} /> Isı haritası
          </label>
        )}
        {cmp && <input type="range" min={0} max={100} value={split} onChange={(e) => setSplit(Number(e.target.value))} aria-label="Önce / sonra sürgüsü" />}
      </div>
    </div>
  );
}
