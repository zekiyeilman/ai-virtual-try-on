import { useEffect, useState } from "react";
import { api, type Any } from "../api";

/** Ürün ayrıntıları (zones dahil); sunucu uyum bölgelerini hâlâ hesaplıyorsa 1,5 sn'de bir yoklar. */
export function useFitDetails(ids: string[], profileId: string | undefined, tick: number): { details: Record<string, Any>; pending: boolean } {
  const [details, setDetails] = useState<Record<string, Any>>({});
  const [pending, setPending] = useState(false);
  const key = ids.join(",");
  useEffect(() => {
    if (!profileId || !ids.length) {
      setDetails({});
      setPending(false);
      return;
    }
    let dead = false;
    let timer: ReturnType<typeof setTimeout>;
    const load = async () => {
      const got = await Promise.all(ids.map((i) => api.product(i, profileId).catch(() => null)));
      if (dead) return;
      const m: Record<string, Any> = {};
      ids.forEach((i, n) => got[n] && (m[i] = got[n]));
      setDetails(m);
      const wait = got.some((g) => g?.zones_pending);
      setPending(wait);
      if (wait) timer = setTimeout(load, 1500);
    };
    load();
    return () => {
      dead = true;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, profileId, tick]);
  return { details, pending };
}

const LOC: Record<string, string> = { GÖĞÜS: "göğüste", BEL: "belde", KALÇA: "kalçada" };

/** Varsayılan beden: son denenen → fit_zones önerisi; ürün "uymuyor" ise satılan en büyük beden + uyarı. */
export function defaultSize(d: Any): { size: string; warn: string | null } {
  const z = d?.zones ?? {};
  const rec: string | undefined = z.M?.recommended ?? Object.values(z as Any).map((v: Any) => v?.recommended).find(Boolean);
  const tight = ((rec && z[rec]?.zones) || []).filter((r: Any) => r.etiket === "dar" && r.etkin_pay != null && r.etkin_pay < 0).sort((a: Any, b: Any) => a.ham_pay - b.ham_pay)[0];
  const sold: string[] = (Object.values(z as Any).find((v: Any) => v?.sold_sizes) as Any)?.sold_sizes ?? d?.sizes ?? [];
  const order = ["XS", "S", "M", "L", "XL", "XXL"];
  const biggest = [...sold].sort((a, b) => order.indexOf(a) - order.indexOf(b)).pop();
  if (tight && biggest) return { size: biggest, warn: `Bu ürün sana uygun değil: en büyük beden (${biggest}) bile ${LOC[tight.bolge] ?? tight.bolge} ${Math.abs(tight.ham_pay).toFixed(0)} cm dar.` };
  const tried: string[] = d?.tried_sizes ?? [];
  return { size: tried[tried.length - 1] ?? rec ?? "M", warn: null };
}
