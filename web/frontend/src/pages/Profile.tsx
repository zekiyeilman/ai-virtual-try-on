import { useEffect, useRef, useState } from "react";
import { Camera, Plus } from "lucide-react";
import { api, type Any } from "../api";
import { useApp } from "../app-context";

const VIEWS: [string, string, string][] = [
  ["on", "Ön", "Karşıya dik bak, kollar hafif açık, tüm vücut kadrajda."],
  ["arka", "Arka", "Sırtını dön, aynı mesafe ve duruş."],
  ["yan", "Yan", "Tam profil, kollar yanda, tüm vücut kadrajda."],
];
const NUM: [string, string][] = [["height", "Boy (cm)"], ["chest", "Göğüs (cm)"], ["waist", "Bel (cm)"], ["hips", "Basen (cm)"]];
const MEAS_TR: Record<string, string> = { chest: "Göğüs", waist: "Bel", hips: "Basen" };

export default function Profile() {
  const { profile, state, refresh, setActive, tick } = useApp();
  const [form, setForm] = useState<Any>({});
  const [info, setInfo] = useState<Any>(null);
  const [msg, setMsg] = useState("");
  const [gpu, setGpu] = useState("");
  const [bust, setBust] = useState(0);
  const refs = useRef<Record<string, HTMLInputElement | null>>({});
  useEffect(() => {
    if (profile) setForm({ name: profile.name, subtitle: profile.subtitle, gender: profile.gender, height: profile.height, chest: profile.chest, waist: profile.waist, hips: profile.hips });
  }, [profile?.id]);
  useEffect(() => {
    if (state) setGpu(state.settings.gpu_server_url ?? "");
  }, [state?.settings.gpu_server_url]);
  useEffect(() => {
    if (profile) api.mannequinInfo(profile.id).then(setInfo).catch(() => setInfo(null));
  }, [profile?.id, tick, profile?.mannequin?.status]);
  if (!profile || !state) return <main className="page"><p className="muted">Yükleniyor…</p></main>;
  const job = state.jobs.find((j: Any) => j.kind === "mannequin" && ["queued", "running"].includes(j.status) && j.label.includes(profile.name));
  const hasAll = VIEWS.every(([v]) => profile.has_photos[v]);

  const save = async () => {
    const b: Any = { ...form };
    NUM.forEach(([k]) => (b[k] = Number(b[k])));
    await api.patchProfile(profile.id, b);
    setMsg("Ölçüler kaydedildi. Manken yeniden üretilince bu ölçülere eşlenir.");
    refresh();
  };
  const up = async (v: string, f?: File) => {
    if (!f) return;
    setMsg("Fotoğraf yükleniyor…");
    try {
      await api.photo(profile.id, v, f);
      setBust(Date.now());
      setMsg("Fotoğraf yüklendi.");
      refresh();
    } catch (e) {
      setMsg((e as Error).message);
    }
  };
  const make = async () => {
    try {
      await save();
      await api.makeMannequin(profile.id);
      setMsg("3B manken üretimi başladı.");
      refresh();
    } catch (e) {
      setMsg((e as Error).message);
    }
  };
  const newProfile = async () => {
    const p = await api.createProfile({ name: "Yeni profil" });
    await setActive(p.id);
  };
  const pipe = info?.pipeline === "blender" ? "Blender ile üretildi" : info?.pipeline ? "Python yedek yolu" : null;
  return (
    <main className="page">
      <div className="page-head">
        <div>
          <h1>Profil</h1>
          <p className="muted" style={{ margin: "6px 0 0" }}>Fotoğraflarından ve ölçülerinden kendi 3B mankenini üret.</p>
        </div>
        <button className="btn ghost" onClick={newProfile}><Plus size={16} /> Yeni profil</button>
      </div>
      <div className="profile-grid">
        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <section className="card" style={{ padding: 20 }}>
            <h2 style={{ fontSize: 22, marginBottom: 12 }}>Fotoğraflar</h2>
            <div className="photos">
              {VIEWS.map(([v, l, tip]) => (
                <div key={v}>
                  <div className="photo" role="button" tabIndex={0} aria-label={`${l} fotoğrafı yükle`} onClick={() => refs.current[v]?.click()} onKeyDown={(e) => e.key === "Enter" && refs.current[v]?.click()}>
                    {profile.has_photos[v] ? <img src={`/api/img?src=${encodeURIComponent(`data/profiles/${profile.id}/${v}.jpg`)}&w=500&b=${bust}`} alt={`${l} fotoğraf`} /> : <span><Camera size={22} /><br />Yükle</span>}
                    <span className="lab">{l}</span>
                    <input ref={(el) => { refs.current[v] = el; }} type="file" accept="image/*" hidden onChange={(e) => up(v, e.target.files?.[0])} />
                  </div>
                  <p className="small muted" style={{ margin: "6px 2px 0" }}>{tip}</p>
                </div>
              ))}
            </div>
          </section>
          <section className="card" style={{ padding: 20 }}>
            <h2 style={{ fontSize: 22, marginBottom: 12 }}>Ölçüler</h2>
            <div className="form2">
              <label className="field">Ad<input className="input" value={form.name ?? ""} onChange={(e) => setForm({ ...form, name: e.target.value })} /></label>
              <label className="field">Cinsiyet
                <select className="input" value={form.gender ?? "Kadın"} onChange={(e) => setForm({ ...form, gender: e.target.value })}>
                  <option>Kadın</option><option>Erkek</option>
                </select>
              </label>
              {NUM.map(([k, l]) => (
                <label className="field" key={k}>{l}<input className="input" type="number" inputMode="decimal" value={form[k] ?? ""} onChange={(e) => setForm({ ...form, [k]: e.target.value })} /></label>
              ))}
            </div>
            <div style={{ display: "flex", gap: 10, marginTop: 16, flexWrap: "wrap" }}>
              <button className="btn ghost" onClick={save}>Ölçüleri kaydet</button>
              <button className="btn accent" onClick={make} disabled={!hasAll || !!job}>{info?.status === "ready" ? "3B mankeni yeniden üret" : "3B mankeni üret"}</button>
            </div>
            {!hasAll && <p className="small muted">Mankeni üretmek için ön, arka ve yan fotoğraf gerekir.</p>}
            {msg && <p className="small muted" role="status">{msg}</p>}
            {job && (
              <div style={{ marginTop: 10 }} role="status">
                <div className="small">{job.message || "Hazırlanıyor"} · %{Math.round(job.progress * 100)}</div>
                <div className="progress"><span style={{ width: `${job.progress * 100}%` }} /></div>
              </div>
            )}
          </section>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <section className="card" style={{ padding: 20 }} aria-label="Manken durumu">
            <h2 style={{ fontSize: 22, marginBottom: 8 }}>3B manken</h2>
            {info?.status === "ready" ? (
              <>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 10 }}>
                  <span className="tag" style={{ background: "var(--accent-soft)", color: "var(--accent)", fontWeight: 600 }}>{pipe}</span>
                  <span className="tag">{info.faces?.toLocaleString("tr-TR")} üçgen</span>
                  {info.stale && <span className="tag">Fotoğraf ya da ölçü değişti: yeniden üret</span>}
                </div>
                <table className="t">
                  <thead><tr><th>Bölge</th><th>Mezura</th><th>Manken</th><th>Yalnız fotoğraf</th></tr></thead>
                  <tbody>
                    {Object.entries(info.measurements).map(([k, v]: [string, Any]) => (
                      <tr key={k}>
                        <td>{MEAS_TR[k] ?? k}</td>
                        <td>{v.target_cm?.toFixed(1)} cm</td>
                        <td><b>{v.model_cm?.toFixed(1)} cm</b></td>
                        <td className="muted">{info.calibration?.[k]?.photo_only_cm ? `${info.calibration[k].photo_only_cm.toFixed(1)} cm` : "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {Object.values(info.measurements).some((v: Any) => Math.abs(v.model_cm - v.target_cm) > 4) && (
                  <p className="small err" role="alert">
                    Manken ölçüleri mezuradan belirgin ayrışıyor. Fotoğraflar tam boy ve aynı mesafeden değilse (ör. yakın çekim yan fotoğraf, kalkık kol) 3B manken güvenilir olmaz; tam boy, kollar yanda üç fotoğraf yükleyip yeniden üret.
                  </p>
                )}
                <p className="small muted" style={{ marginBottom: 0 }}>Manken, fotoğraftaki silüete ve mezura ölçülerine eşlenir; “yalnız fotoğraf” sütunu eşleme olmadan çıkan çevredir.</p>
              </>
            ) : (
              <p className="muted">Henüz 3B manken yok. Üç fotoğrafı yükleyip “3B mankeni üret” de.</p>
            )}
          </section>
          <section className="card" style={{ padding: 20 }}>
            <h2 style={{ fontSize: 22, marginBottom: 8 }}>Ayarlar</h2>
            <label className="field">HD render için GPU sunucu adresi
              <input className="input" placeholder="https://….gradio.live (boşsa yerel mod)" value={gpu} onChange={(e) => setGpu(e.target.value)} />
            </label>
            <button className="btn ghost sm" style={{ marginTop: 10 }} onClick={async () => { await api.patchSettings({ gpu_server_url: gpu }); setMsg("Ayar kaydedildi."); refresh(); }}>Kaydet</button>
            <p className="small muted" style={{ marginBottom: 0 }}>Boş bırakırsan denemeler yerel modda (GPU’suz) çalışır.</p>
          </section>
        </div>
      </div>
    </main>
  );
}
