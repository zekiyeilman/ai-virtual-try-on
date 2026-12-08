export type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

async function req<T = Any>(path: string, opts: RequestInit = {}): Promise<T> {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try {
      const j = await r.json();
      msg = typeof j.detail === "string" ? j.detail : msg;
    } catch {
      /* yoksay */
    }
    throw new Error(msg);
  }
  return r.json();
}
const json = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
});

export const api = {
  state: () => req("/api/state"),
  scene: (q: Record<string, string | undefined>) => {
    const p = new URLSearchParams();
    Object.entries(q).forEach(([k, v]) => v && p.set(k, v));
    return req(`/api/scene?${p}`);
  },
  catalog: (q: Record<string, string | number>) => {
    const p = new URLSearchParams();
    Object.entries(q).forEach(([k, v]) => v !== "" && p.set(k, String(v)));
    return req(`/api/catalog?${p}`);
  },
  product: (id: string, profile?: string) => req(`/api/products/${id}${profile ? `?profile=${profile}` : ""}`),
  wardrobe: () => req("/api/wardrobe"),
  wishlist: () => req("/api/wishlist"),
  putWardrobe: (id: string, body: Any = {}) => req(`/api/wardrobe/${id}`, json("PUT", body)),
  delWardrobe: (id: string) => req(`/api/wardrobe/${id}`, json("DELETE")),
  putWishlist: (id: string, body: Any = {}) => req(`/api/wishlist/${id}`, json("PUT", body)),
  delWishlist: (id: string) => req(`/api/wishlist/${id}`, json("DELETE")),
  outfits: () => req("/api/outfits"),
  createOutfit: (b: Any) => req("/api/outfits", json("POST", b)),
  patchOutfit: (id: string, b: Any) => req(`/api/outfits/${id}`, json("PATCH", b)),
  delOutfit: (id: string) => req(`/api/outfits/${id}`, json("DELETE")),
  outfitScene: (id: string) => req(`/api/outfits/${id}/scene`),
  diary: (month: string) => req(`/api/diary?month=${month}`),
  putDiary: (day: string, b: Any) => req(`/api/diary/${day}`, json("PUT", b)),
  delDiary: (day: string) => req(`/api/diary/${day}`, json("DELETE")),
  tryon: (b: Any) => req("/api/tryons", json("POST", b)),
  fetchUrl: (url: string) => req("/api/products/fetch", json("POST", { url })),
  upload: (file: File, f: Record<string, string>) => {
    const fd = new FormData();
    fd.append("file", file);
    Object.entries(f).forEach(([k, v]) => fd.append(k, v));
    return req("/api/products/upload", { method: "POST", body: fd });
  },
  job: (id: string) => req(`/api/jobs/${id}`),
  activate: (id: string) => req(`/api/profiles/${id}/activate`, json("POST")),
  createProfile: (b: Any) => req("/api/profiles", json("POST", b)),
  patchProfile: (id: string, b: Any) => req(`/api/profiles/${id}`, json("PATCH", b)),
  photo: (id: string, view: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return req(`/api/profiles/${id}/photos/${view}`, { method: "POST", body: fd });
  },
  makeMannequin: (id: string) => req(`/api/profiles/${id}/mannequin`, json("POST")),
  mannequinInfo: (id: string) => req(`/api/profiles/${id}/mannequin`),
  patchSettings: (b: Any) => req("/api/settings", json("PATCH", b)),
};

export const imgUrl = (src?: string | null, w = 400) =>
  src ? `/api/img?src=${encodeURIComponent(src)}&w=${w}` : "";
