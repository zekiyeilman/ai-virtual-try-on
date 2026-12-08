import { useNavigate } from "react-router-dom";
import type { Any } from "../api";

export function useGoKabin() {
  const nav = useNavigate();
  return (p: Any) => {
    try {
      sessionStorage.setItem("kabin_pick", JSON.stringify(p));
    } catch {
      /* depolama kapalı olabilir */
    }
    nav("/");
  };
}
