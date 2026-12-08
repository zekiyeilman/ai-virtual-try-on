import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Line, OrbitControls, useGLTF } from "@react-three/drei";
import { Suspense, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import type { Any } from "../api";

// 3B Uyum: şablon (mağaza) manken + yarı saydam beden kabuğu. Fotoğraf dokusu yok.
// Kabuk yarıçapı = gövde yarıçapı + max(0, etkin bolluk)/(2π); renk ölçeği vton/nodes/heatmap.py ile aynıdır.

const NB = 3;

const SHELL_VERT = /* glsl */ `
attribute vec2 flags;
uniform float lift; uniform float bY[3]; uniform float bE[3]; uniform float bOn[3]; uniform vec3 bC[3];
varying float vOn; varying float vY; varying float vArm; varying vec3 vViewN; varying vec3 vC;
float w(float y, out int i0, out int i1){
  if (y >= bY[0]) { i0 = 0; i1 = 0; return 0.0; }
  if (y >= bY[1]) { i0 = 1; i1 = 0; return (y - bY[1]) / max(bY[0] - bY[1], 1e-4); }
  if (y >= bY[2]) { i0 = 2; i1 = 1; return (y - bY[2]) / max(bY[1] - bY[2], 1e-4); }
  i0 = 2; i1 = 2; return 0.0;
}
vec3 cat(int i){ return i == 0 ? bC[0] : (i == 1 ? bC[1] : bC[2]); }
float eat(int i){ return i == 0 ? bE[0] : (i == 1 ? bE[1] : bE[2]); }
void main(){
  int i0; int i1; float t = w(position.y, i0, i1);
  float t2 = smoothstep(0.0, 1.0, t);          // halkalar arasında yumuşak geçiş
  float e = mix(eat(i0), eat(i1), t2);
  vC = mix(cat(i0), cat(i1), t2);
  int k = 0; float dm = abs(position.y - bY[0]);
  for (int i = 1; i < 3; i++) { float d = abs(position.y - bY[i]); if (d < dm) { dm = d; k = i; } }
  vOn = bOn[k]; vY = position.y; vArm = flags.x;
  vec3 nh = vec3(normal.x, 0.0, normal.z);
  nh = length(nh) > 1e-4 ? normalize(nh) : vec3(0.0);
  float off = flags.x > 0.5 ? 0.008 + lift : max(0.0, e) / 628.3185 + 0.0025 + lift;      // çevre farkı (cm) / 2π → yarıçap (m)
  vec3 p = position + nh * off;
  vViewN = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
}`;
const SHELL_FRAG = /* glsl */ `
uniform float yTop; uniform float yHem; uniform float opacity; uniform float yGrey; uniform float armOn; uniform float armY;
varying float vOn; varying float vY; varying float vArm; varying vec3 vViewN; varying vec3 vC;
void main(){
  bool arm = vArm > 0.5;
  if (arm) { if (armOn < 0.5 || vY < armY || vY > yTop) discard; }
  else if (vY > yTop || vY < yHem) discard;
  vec3 base = (!arm && vOn > 0.5 && vY >= yGrey) ? vC : vec3(0.62);
  vec3 nv = normalize(vViewN);
  float l = clamp(dot(nv, normalize(vec3(0.3, 0.5, 1.0))), 0.0, 1.0);
  gl_FragColor = vec4(base * (0.62 + 0.5 * l), opacity);
  #include <colorspace_fragment>
}`;

function useFlagged(url: string) {
  const gltf = useGLTF(url) as unknown as { scene: THREE.Group };
  return useMemo(() => {
    const root = gltf.scene.clone(true);
    root.traverse((o: THREE.Object3D) => {
      const m = o as THREE.Mesh;
      if (!m.isMesh) return;
      const g = m.geometry as THREE.BufferGeometry;
      const c = g.getAttribute("color");
      const n = g.getAttribute("position").count;
      const f = new Float32Array(n * 2);
      if (c) for (let i = 0; i < n; i++) { f[i * 2] = c.getX(i); f[i * 2 + 1] = c.getY(i); }
      g.setAttribute("flags", new THREE.BufferAttribute(f, 2));
    });
    return root;
  }, [gltf]);
}

export type Band = { key: string; zone: string; y: number; on: boolean; e: number; hex: string; text: string };
export type Cover = { yTop: number; yHem: number; yGrey: number; armY: number | null; note: string | null; skirt: Any | null; ringsAdj: Any };

function Body({ url }: { url: string }) {
  const root = useFlagged(url);
  const mat = useMemo(() => new THREE.MeshStandardMaterial({ color: "#e9e4da", roughness: 0.55, metalness: 0 }), []);
  useEffect(() => {
    root.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) (o as THREE.Mesh).material = mat;
    });
  }, [root, mat]);
  return <primitive object={root} />;
}

function Shell({ url, bands, cov, opacity, visible, lift, order }: { url: string; bands: Band[]; cov: Cover; opacity: number; visible: boolean; lift: number; order: number }) {
  const root = useFlagged(url);
  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: SHELL_VERT,
        fragmentShader: SHELL_FRAG,
        uniforms: {
          bY: { value: [1.2, 1.0, 0.8] },
          bE: { value: [0, 0, 0] },
          bOn: { value: [0, 0, 0] },
          bC: { value: [new THREE.Color(), new THREE.Color(), new THREE.Color()] },
          lift: { value: 0 },
          yGrey: { value: -9 },
          armOn: { value: 0 },
          armY: { value: 0 },
          yTop: { value: 2 },
          yHem: { value: 0 },
          opacity: { value: 0.45 },
        },
        transparent: true,
        depthWrite: false,
        side: THREE.FrontSide,
      }),
    [],
  );
  useEffect(() => {
    root.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) {
        (o as THREE.Mesh).material = mat;
        o.renderOrder = order;
      }
    });
  }, [root, mat, order]);
  const cur = useRef<number[] | null>(null); // yumuşak büyüme/küçülme için anlık bolluklar
  const sorted = useMemo(() => [...bands].sort((a, b) => b.y - a.y).slice(0, NB), [bands]);
  useFrame((_, dt) => {
    const tgt = sorted.map((b) => (b.on ? b.e : 0));
    while (tgt.length < NB) tgt.push(0);
    if (!cur.current || cur.current.length !== NB) cur.current = [...tgt];
    const k = Math.min(1, dt * 6);
    cur.current = cur.current.map((v, i) => v + (tgt[i] - v) * k);
    const u = mat.uniforms;
    u.bY.value = [0, 1, 2].map((i) => sorted[Math.min(i, sorted.length - 1)]?.y ?? 1 - i * 0.1);
    u.bE.value = cur.current;
    u.bOn.value = [0, 1, 2].map((i) => (sorted[i]?.on ? 1 : 0));
    [0, 1, 2].forEach((i) => {
      const tc = new THREE.Color(sorted[i]?.hex || "#9e9e9e");
      const c = u.bC.value[i] as THREE.Color;
      c.lerp(tc, k);
    });
    u.yTop.value = cov.yTop;
    u.yHem.value = cov.yHem;
    u.yGrey.value = cov.yGrey;
    u.armOn.value = cov.armY != null ? 1 : 0;
    u.armY.value = cov.armY ?? 0;
    u.lift.value = lift;
    u.opacity.value = opacity;
  });
  return <primitive object={root} visible={visible} />;
}

function Rings({ rings, only }: { rings: Any; only?: string[] }) {
  return (
    <group>
      {Object.entries(rings || {})
        .filter(([k]) => !only || only.includes(k))
        .map(([k, r]: [string, Any]) => (
          <Line key={k} points={[...r.pts, r.pts[0]].map(([x, z]: number[]) => new THREE.Vector3(x, r.y, z))} color="#A0482F" lineWidth={1.6} />
        ))}
    </group>
  );
}

function Rig({ h, az }: { h: number; az: number }) {
  const { camera, size } = useThree();
  useEffect(() => {
    const cam = camera as THREE.PerspectiveCamera;
    const d = (h * 0.56) / Math.tan((cam.fov * Math.PI) / 360) * Math.max(1, 0.85 * size.height / Math.max(size.width, 1));
    const a = (az * Math.PI) / 180;
    cam.position.set(Math.sin(a) * d, h * 0.52, Math.cos(a) * d);
    cam.lookAt(0, h * 0.5, 0);
    cam.near = 0.1;
    cam.far = 50;
    cam.updateProjectionMatrix();
  }, [camera, size, h, az]);
  return null;
}

const TAN: Record<string, number> = { skinny: 0, slim: 0.03, regular: 0.1, oversize: 0.18 };

export function makeBands(scene: Any, z: Any, cat: string, sub: string, name: string): { bands: Band[]; cov: Cover } {
  const T = scene?.template;
  const H = scene?.height_m ?? 1.7;
  const rings = T?.rings ?? {};
  const zl: Any[] = z?.zones ?? [];
  const lower = cat === "alt";
  const skirt = sub === "etek" || cat === "elbise";
  // bel halkası: doğal bel ya da kemer hizası (kalçaya doğru `rise` oranında)
  const adj: Any = { ...rings };
  if (lower && z?.waist_basis === "kemer hizası" && rings.waist && rings.hips && z.rise != null) {
    const r = z.rise as number, w = rings.waist, h = rings.hips;
    const pts = w.pts.length === h.pts.length ? w.pts.map((p: number[], i: number) => [p[0] + r * (h.pts[i][0] - p[0]), p[1] + r * (h.pts[i][1] - p[1])]) : w.pts;
    adj.waist = { ...w, y: w.y + r * (h.y - w.y), pts };
  }
  const length = z?.length_cm as number | null | undefined;
  const sleeve = z?.sleeve_cm as number | null | undefined;
  const shoulder = scene?.shoulder_m || 0.8 * H;
  let yTop = shoulder + 0.02;
  let yHem: number;
  let note: string | null = null;
  if (lower) {
    yTop = (adj.waist?.y ?? 0.62 * H) + 0.015;
    yHem = sub === "etek" ? (length ? yTop - length / 100 : (adj.hips?.y ?? 0.5 * H)) : 0.045 * H;
    if (sub === "etek" && !length) note = "Ürün boyu tabloda yok; etek ucu gösterilemiyor.";
  } else if (length) {
    yHem = yTop - length / 100;
  } else {
    yHem = adj.hips?.y ?? 0.5 * H;
    note = "Ürün boyu tabloda yok; kapsam kalçaya kadar gösteriliyor.";
  }
  const KEYS: [string, string, string][] = [["GÖĞÜS", "chest", "Göğüs"], ["BEL", "waist", "Bel"], ["KALÇA", "hips", "Kalça"]];
  const bands: Band[] = [];
  for (const [bolge, key, label] of KEYS) {
    const r = adj[key];
    if (!r) continue;
    const row = zl.find((x) => x.bolge === bolge);
    if (!row) continue;
    if (r.y > yTop + 0.01 || (r.y < yHem - 0.01 && !(skirt && key === "hips"))) continue;
    const ok = row.etkin_pay != null && row.kaynak !== "veri yok";
    const approx = row.kaynak === "≈ tahmin";
    const text = ok
      ? `${label}: ürün ${approx ? "≈ " : ""}${Math.round(row.urun_cm)} · sen ${Math.round(row.vucut_cm)} · ${row.ham_pay >= 0 ? "+" : "−"}${Math.abs(row.ham_pay).toFixed(0)} cm · ${row.durum}${approx ? " (yaklaşık)" : ""}`
      : `${label}: veri yok`;
    bands.push({ key, zone: label, y: r.y, on: ok, e: ok ? Math.max(0, row.etkin_pay) : 0, hex: ok ? row.renk_hex : "#9e9e9e", text });
  }
  if (cat !== "alt") {
    bands.push({ key: "sleeve", zone: "Kol", y: shoulder, on: false, e: 0, hex: "#9e9e9e",
      text: sleeve ? `Kol boyu: ürün ${Math.round(sleeve)} cm (genişlik verisi yok)` : "Kol: veri yok" });
  }
  const shellBands = bands.filter((b) => b.key !== "sleeve");
  const onYs = shellBands.filter((b) => b.on).map((b) => b.y);
  // pantolon: tablo verisi olan en alçak bandın altı (bacaklar) gri; üstler/elbiselerde gövde son banda uzar
  const yGrey = lower && sub !== "etek" && onYs.length ? Math.min(...onYs) - 0.03 : -9;
  const armY = cat !== "alt" && sleeve ? shoulder - (sleeve / 100) * 0.98 : null;
  let sk: Any = null;
  const hips = adj.hips, hb = shellBands.find((b) => b.key === "hips");
  if (skirt && hips && length && yHem < hips.y - 0.05) {
    const key = /a kesim|kloş|klos|pileli/i.test(name) ? "oversize" : String(z?.fit_key || "regular");
    sk = { pts: hips.pts, y0: hips.y, y1: yHem, tan: TAN[key] ?? 0.1, e: hb?.on ? hb.e : 0, hex: hb?.on ? hb.hex : "#9e9e9e" };
    yHem = hips.y;     // gövde kabuğu kalçada biter; etek koni olarak devam eder
  }
  return { bands: shellBands.concat(bands.filter((b) => b.key === "sleeve")), cov: { yTop, yHem, yGrey, armY, note, skirt: sk, ringsAdj: adj } };
}

function Skirt({ sk, opacity, visible, lift, order }: { sk: Any; opacity: number; visible: boolean; lift: number; order: number }) {
  const N = sk.pts.length, K = 12;
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * (K + 1) * 3), 3));
    const idx: number[] = [];
    for (let j = 0; j < K; j++) for (let i = 0; i < N; i++) {
      const a = j * N + i, b = j * N + ((i + 1) % N), c = (j + 1) * N + i, d = (j + 1) * N + ((i + 1) % N);
      idx.push(a, c, b, b, c, d);
    }
    g.setIndex(idx);
    return g;
  }, [N]);
  const cur = useRef<number | null>(null);
  const mat = useMemo(() => new THREE.MeshStandardMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, roughness: 0.8 }), []);
  useFrame((_, dt) => {
    const ce: number = cur.current == null ? sk.e : cur.current + (sk.e - cur.current) * Math.min(1, dt * 6);
    cur.current = ce;
    const cx = sk.pts.reduce((s: number, p: number[]) => s + p[0], 0) / N, cz = sk.pts.reduce((s: number, p: number[]) => s + p[1], 0) / N;
    const pos = geo.getAttribute("position") as THREE.BufferAttribute;
    const len = sk.y0 - sk.y1;
    for (let j = 0; j <= K; j++) {
      const t = j / K;
      for (let i = 0; i < N; i++) {
        const dx = sk.pts[i][0] - cx, dz = sk.pts[i][1] - cz, r = Math.hypot(dx, dz) || 1;
        const off = ce / 628.3185 + 0.0025 + lift + t * len * sk.tan;
        pos.setXYZ(j * N + i, cx + dx * (1 + off / r), sk.y0 - t * len, cz + dz * (1 + off / r));
      }
    }
    pos.needsUpdate = true;
    geo.computeVertexNormals();
    mat.color.lerp(new THREE.Color(sk.hex), Math.min(1, dt * 6));
    mat.opacity = opacity;
  });
  return <mesh geometry={geo} material={mat} visible={visible} renderOrder={order} frustumCulled={false} />;
}

export type FitItem = { id: string; zones?: Any; cat: string; sub?: string; name?: string; size: string };

export default function Fit3D({ scene, items, labels = true }: { scene: Any; items: FitItem[]; labels?: boolean }) {
  const T = scene?.template;
  const [shell, setShell] = useState(true);
  const [ringsOn, setRingsOn] = useState(true);
  const [opacity, setOpacity] = useState(0.45);
  const qp = new URLSearchParams(window.location.search);
  const az = Number(qp.get("az")) || 0;
  const h = scene?.height_m ?? 1.7;
  // alt önce, üst sonra çizilir; üst kabuk belde dışta (lift)
  const built = useMemo(() => {
    const sorted = [...items].sort((a, b) => (a.cat === "alt" ? 0 : 1) - (b.cat === "alt" ? 0 : 1));
    const multi = sorted.length > 1;
    return sorted.map((it, i) => ({ it, ...makeBands(scene, it.zones, it.cat, it.sub ?? "", it.name ?? ""), lift: multi && it.cat !== "alt" ? 0.007 : 0, order: 2 + i * 2 }));
  }, [scene, items]);
  const hasRows = built.some((b) => (b.it.zones?.zones?.length ?? 0) > 0);
  const belt = built.find((b) => b.it.cat === "alt") ?? built[0];
  const ringSet = belt?.cov.ringsAdj ?? T?.rings;
  const notes = built.map((b) => b.cov.note).filter(Boolean);
  if (!T) {
    return (
      <div className="notice" style={{ position: "static" }}>
        <h3 style={{ color: "var(--ink)", marginBottom: 6 }}>Şablon manken henüz yok</h3>
        <span className="small">Şablon, Blender + MPFB kuruluysa profil mankeninden otomatik üretilir.</span>
      </div>
    );
  }
  return (
    <div className="fit3d" data-testid="fit3d">
      <Canvas dpr={[1.5, 2]} gl={{ antialias: true, preserveDrawingBuffer: true }} camera={{ fov: 28, position: [0, h * 0.5, 6] }} style={{ touchAction: "none" }}>
        <Rig h={h} az={az} />
        <hemisphereLight args={["#fffaf0", "#d9d2c5", 1.1]} />
        <directionalLight position={[2, 3, 4]} intensity={1.4} />
        <directionalLight position={[-3, 1, 2]} intensity={0.5} />
        <mesh position={[0, -0.03, 0]}>
          <cylinderGeometry args={[0.52, 0.55, 0.06, 64]} />
          <meshBasicMaterial color="#e6dfd3" />
        </mesh>
        <Suspense fallback={null}>
          <Body url={T.url} />
          {built.map((b) => b.it.zones && (
            <group key={b.it.id}>
              <Shell url={T.url} bands={b.bands} cov={b.cov} opacity={opacity} visible={shell} lift={b.lift} order={b.order} />
              {b.cov.skirt && <Skirt sk={b.cov.skirt} opacity={opacity} visible={shell} lift={b.lift} order={b.order + 1} />}
            </group>
          ))}
          {ringsOn && <Rings rings={ringSet} />}
        </Suspense>
        <OrbitControls target={[0, h * 0.5, 0]} enablePan={false} minDistance={1.2} maxDistance={6} />
      </Canvas>
      {labels && hasRows && shell && (
        <div className="fit3d-labels" aria-label="Ölçü etiketleri">
          {built.map((b) => (
            <div key={b.it.id}>
              {built.length > 1 && <div className="small" style={{ fontWeight: 600, margin: "2px 0" }}>{b.it.name}</div>}
              {b.bands.map((bd) => (
                <div key={bd.key} className={`ringlab ${bd.on ? "" : "nodata"}`}>{bd.text}</div>
              ))}
            </div>
          ))}
        </div>
      )}
      <div className="fit3d-ctl">
        <label>
          <input type="checkbox" checked={shell} onChange={(e) => setShell(e.target.checked)} /> Beden kabuğu ({built.map((b) => b.it.size).join(" + ")})
        </label>
        <label>
          <input type="checkbox" checked={ringsOn} onChange={(e) => setRingsOn(e.target.checked)} /> Ölçü halkaları
        </label>
        <label className="op">
          Saydamlık
          <input type="range" min={0.1} max={0.9} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} aria-label="Kabuk saydamlığı" />
        </label>
      </div>
      <div className="fit3d-legend" aria-label="Renk ölçeği">
        <span>dar</span>
        <i className="ramp" />
        <span>bol</span>
        <i className="nod" />
        <span>veri yok</span>
      </div>
      {notes.map((n) => <div className="hint" key={String(n)}>{n}</div>)}
      {!hasRows && <div className="hint">Bu ürün için uyum analizi hazır olunca kabuk görünür.</div>}
    </div>
  );
}
