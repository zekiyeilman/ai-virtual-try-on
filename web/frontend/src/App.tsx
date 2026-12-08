import { NavLink, Route, Routes } from "react-router-dom";
import { CalendarDays, Heart, Layers, Shirt, Sparkles, User } from "lucide-react";
import { useApp } from "./app-context";
import Kabin from "./pages/Kabin";
import Wardrobe from "./pages/Wardrobe";
import Wishlist from "./pages/Wishlist";
import Outfits from "./pages/Outfits";
import Diary from "./pages/Diary";
import Profile from "./pages/Profile";

const NAV = [
  { to: "/", label: "Kabin", icon: Sparkles, end: true },
  { to: "/gardirop", label: "Gardırop", icon: Shirt },
  { to: "/istek-listesi", label: "İstek Listesi", icon: Heart },
  { to: "/kombinler", label: "Kombinler", icon: Layers },
  { to: "/kombin-gunlugu", label: "Kombin Günlüğü", icon: CalendarDays },
  { to: "/profil", label: "Profil", icon: User },
];

export default function App() {
  const { state, setActive } = useApp();
  const running = (state?.jobs ?? []).filter((j: { status: string }) => ["queued", "running", "waiting_lock"].includes(j.status));
  return (
    <div className="shell">
      <header className="top">
        <NavLink to="/" className="brand" aria-label="Kabin360 ana sayfa">
          Kabin<i>360</i>
        </NavLink>
        <nav className="nav" aria-label="Ana gezinme">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.end}>
              {n.label}
            </NavLink>
          ))}
        </nav>
        <div className="top-right">
          {running.length > 0 && (
            <span className="jobdot" role="status" title={running[0].message}>
              <span className="spin" />
              <span className="jobtxt">
                {running[0].label} {Math.round(running[0].progress * 100)}%
              </span>
            </span>
          )}
          {state && (
            <>
              <label className="sr" htmlFor="profil-sec">
                Profil
              </label>
              <select id="profil-sec" className="select" value={state.active_profile ?? ""} onChange={(e) => setActive(e.target.value)}>
                {state.profiles.map((p: { id: string; name: string }) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </>
          )}
        </div>
      </header>
      <Routes>
        <Route path="/" element={<Kabin />} />
        <Route path="/gardirop" element={<Wardrobe />} />
        <Route path="/istek-listesi" element={<Wishlist />} />
        <Route path="/kombinler" element={<Outfits />} />
        <Route path="/kombin-gunlugu" element={<Diary />} />
        <Route path="/profil" element={<Profile />} />
      </Routes>
      <nav className="tabbar" aria-label="Alt gezinme">
        {NAV.map((n) => (
          <NavLink key={n.to} to={n.to} end={n.end}>
            <n.icon size={20} aria-hidden />
            {n.label.replace("İstek Listesi", "İstek").replace("Kombin Günlüğü", "Günlük")}
          </NavLink>
        ))}
      </nav>
    </div>
  );
}
