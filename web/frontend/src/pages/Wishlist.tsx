import { useEffect, useState } from "react";
import { ExternalLink, Shirt, Trash2 } from "lucide-react";
import { api, type Any } from "../api";
import { useApp } from "../app-context";
import ProductCard from "../components/ProductCard";
import { useGoKabin } from "../components/useGoKabin";

export default function Wishlist() {
  const { tick, refresh } = useApp();
  const [items, setItems] = useState<Any[] | null>(null);
  const go = useGoKabin();
  useEffect(() => {
    api.wishlist().then(setItems).catch(() => setItems([]));
  }, [tick]);
  return (
    <main className="page">
      <div className="page-head">
        <div>
          <h1>İstek Listesi</h1>
          <p className="muted" style={{ margin: "6px 0 0" }}>Almayı düşündüğün parçalar; satın almadan önce kabinde dene.</p>
        </div>
      </div>
      {items && items.length === 0 && (
        <div className="card empty">
          <h3>İstek listen boş</h3>
          <p>Kabin ekranında bir parçayı seçip “İstek listesine ekle” de.</p>
        </div>
      )}
      <div className="grid">
        {(items ?? []).map((p) => (
          <div key={p.id} style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <ProductCard p={p} onClick={() => go(p)} />
            <div style={{ display: "flex", gap: 6 }}>
              <button className="btn sm" onClick={() => go(p)} style={{ flex: 1 }}>
                <Shirt size={14} /> Kabinde dene
              </button>
              {p.url && (
                <a className="btn ghost sm" href={p.url} target="_blank" rel="noreferrer" aria-label="Ürün sayfasını aç">
                  <ExternalLink size={14} />
                </a>
              )}
              <button
                className="btn ghost sm"
                aria-label="İstek listesinden çıkar"
                onClick={async () => {
                  await api.delWishlist(p.id);
                  refresh();
                }}
              >
                <Trash2 size={14} />
              </button>
            </div>
          </div>
        ))}
      </div>
    </main>
  );
}
