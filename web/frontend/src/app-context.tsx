import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { api, type Any } from "./api";

type Ctx = {
  state: Any;
  profile: Any;
  refresh: () => Promise<void>;
  setActive: (id: string) => Promise<void>;
  tick: number; // veri değişimi sayacı (listeleri yenilemek için)
};
const C = createContext<Ctx>(null as unknown as Ctx);
export const useApp = () => useContext(C);

export function AppProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<Any>(null);
  const [tick, setTick] = useState(0);
  const last = useRef("");
  const refresh = useCallback(async () => {
    try {
      const s = await api.state();
      setState(s);
      const sig = JSON.stringify(s.jobs.map((j: Any) => [j.id, j.status])) + s.profiles.map((p: Any) => p.mannequin?.status);
      if (sig !== last.current) {
        last.current = sig;
        setTick((t) => t + 1);
      }
    } catch {
      /* sunucu kapalıysa sessiz */
    }
  }, []);
  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 3000);
    return () => clearInterval(t);
  }, [refresh]);
  const profile = state?.profiles.find((p: Any) => p.id === state.active_profile) ?? null;
  const setActive = async (id: string) => {
    await api.activate(id);
    await refresh();
    setTick((t) => t + 1);
  };
  return <C.Provider value={{ state, profile, refresh, setActive, tick }}>{children}</C.Provider>;
}
