import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { ContactShadows, Line, useGLTF } from "@react-three/drei";
import { Suspense, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { Any } from "../api";

export type ViewName = "on" | "yan" | "arka";
export type Mode = "dressed" | "mannequin" | "heat";

const VERT = /* glsl */ `
attribute vec4 vis;
varying vec3 vPos; varying vec3 vN; varying vec4 vVis; varying vec3 vViewN;
void main(){
  vPos = position; vN = normal; vVis = vis;
  vViewN = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0);
}`;
const FRAG = /* glsl */ `
uniform sampler2D texOn, texArka, texYan;
uniform vec4 rectFront, rectSide;
uniform int mode; uniform float hasTex; uniform vec3 porcelain; uniform float headY; uniform float photo; uniform vec3 neutral; uniform float alpha; uniform float hasTpl; uniform float shY; uniform float camX;
varying vec3 vPos; varying vec3 vN; varying vec4 vVis; varying vec3 vViewN;
void main(){
  vec3 n = normalize(vN);
  vec2 uf = vec2((vPos.x-rectFront.x)/(rectFront.z-rectFront.x),(vPos.y-rectFront.y)/(rectFront.w-rectFront.y));
  vec2 us = vec2((vPos.z-rectSide.x)/(rectSide.z-rectSide.x),(vPos.y-rectSide.y)/(rectSide.w-rectSide.y));
  // baş bölgesinde yüz yalnız ön fotoğraftan (karışım yüzü bulanıklaştırıyordu); gövdede yumuşak geçiş
  float k = (vPos.y > headY) ? 9.0 : 4.0;
  // üste/aşağı bakan yüzeyler (omuz üstü) ön/arka ortografik izdüşümden boyanır; yan fotoğrafın izi bulaşmasın
  float wF = (pow(max(n.z,0.0),k)+0.05)*vVis.b;
  float wB = (pow(max(-n.z,0.0),k)+0.05)*vVis.a;
  float wS = pow(abs(n.x),k)*(n.x>0.0 ? vVis.r : vVis.g);
  if (shY > 0.0 && vPos.y > shY - 0.20 && vPos.y < shY + 0.03) wS *= 0.06;   // omuz kuşağı: yan fotoğraf izi ön/arkaya bulaşmasın
  if (vPos.y > headY) { wF *= 600.0; wB *= 600.0; }   // yüz/ense ön-arka fotoğraftan; profil yalnız ~65° üstünde
  vec4 cF = texture2D(texOn,uf), cB = texture2D(texArka,uf), cS = texture2D(texYan,us);
  // omuz köprüsü (ağ bütünlüğü için kol–gövde bağlantısı) omuz çizgisinin üstüne taşarsa görünmez: noktanın ~1 cm
  // altındaki ön/arka fotoğraf pikseli kişi değilse nokta silüetin dışındadır
  if (shY > 0.0 && vPos.y > shY - 0.085 && vPos.y < shY + 0.03 && abs(n.x) < 0.5) {
    vec2 dn = vec2(0.0, 0.012/(rectFront.w-rectFront.y));
    if (texture2D(texOn,uf-dn).a < 0.5 || texture2D(texArka,uf-dn).a < 0.5) discard;
  }
  // alfa = fotoğrafta geçerli (kişi, kenarı aşındırılmış) piksel; geçersiz piksel neredeyse hiç ağırlık almaz
  float aF = cF.a*cF.a, aB = cB.a*cB.a, aS = cS.a*cS.a;
  float vF = wF*aF*aF, vB = wB*aB*aB, vS = wS*aS*aS;
  float sw = vF+vB+vS;
  if (sw < 1e-12) { vF = pow(max(n.z,0.0),k); vB = pow(max(-n.z,0.0),k); vS = pow(abs(n.x),k); sw = vF+vB+vS+1e-9; }
  vec3 c = (vF*cF.rgb + vB*cB.rgb + vS*cS.rgb)/sw;
  vec3 nv = normalize(vViewN);
  float l = clamp(dot(nv, normalize(vec3(0.3,0.5,1.0))),0.0,1.0);
  float l2 = clamp(dot(nv, normalize(vec3(-0.7,0.2,0.4))),0.0,1.0);
  // ara açılarda fotoğraf dokusu yok: mat, özelliksiz mağaza mankeni; yalnız Ön/Yan/Arka'da fotoğraf
  vec3 mat = neutral*(0.52 + 0.42*l + 0.14*l2);
  float pm = hasTpl > 0.5 ? 1.0 : photo;   // şablon varsa silüet gövdesi hep fotoğraflı; ara açıda şablona çapraz geçer
  vec3 col = (hasTex > 0.5) ? mix(mat, c*mix(1.0,0.78+0.4*l,0.25), pm) : mat;
  gl_FragColor = vec4(col, alpha);
  #include <colorspace_fragment>
}`;

function useTex(url?: string): THREE.Texture {
  const tex = useMemo(() => {
    const t = new THREE.Texture();
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }, []);
  useEffect(() => {
    if (!url) return;
    let dead = false;
    new THREE.TextureLoader().load(url, (t) => {
      if (dead) return;
      tex.image = t.image;
      tex.flipY = true;
      tex.generateMipmaps = true;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.anisotropy = 8;
      tex.needsUpdate = true;
    });
    return () => {
      dead = true;
    };
  }, [url, tex]);
  return tex;
}

function Body({ scene, mode, photoRef }: { scene: Any; mode: Mode; photoRef: React.MutableRefObject<number> }) {
  const gltf = useGLTF(scene.mesh_url) as unknown as { scene: THREE.Group };
  const set = mode === "heat" && scene.heat_textures ? scene.heat_textures : mode === "mannequin" ? scene.body_textures || scene.textures : scene.textures;
  const tOn = useTex(set?.on);
  const tArka = useTex(set?.arka);
  const tYan = useTex(set?.yan);
  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: VERT,
        fragmentShader: FRAG,
        uniforms: {
          texOn: { value: null },
          texArka: { value: null },
          texYan: { value: null },
          rectFront: { value: new THREE.Vector4(...(scene.rects?.front ?? [-0.4, 0, 0.4, 1.7])) },
          rectSide: { value: new THREE.Vector4(...(scene.rects?.side ?? [-0.3, 0, 0.3, 1.7])) },
          mode: { value: 1 },
          hasTex: { value: 0 },
          headY: { value: (scene.height_m ?? 1.7) * 0.865 },
          porcelain: { value: new THREE.Color("#e7dfd3") },
          photo: { value: 0 },
          neutral: { value: new THREE.Color("#d9cfbf") },
          alpha: { value: 1 },
          hasTpl: { value: scene.template ? 1 : 0 },
          camX: { value: 0 },
          shY: { value: scene.template ? scene.shoulder_m ?? 0 : 0 },
        },
        side: THREE.DoubleSide,
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [scene.mesh_url],
  );
  mat.uniforms.texOn.value = tOn;
  mat.uniforms.texArka.value = tArka;
  mat.uniforms.texYan.value = tYan;
  mat.uniforms.hasTex.value = set?.on ? 1 : 0;
  const root = useRef<THREE.Group>(null);
  const inv = useMemo(() => new THREE.Matrix4(), []);
  const dir = useMemo(() => new THREE.Vector3(), []);
  useFrame(({ camera }) => {
    const p = photoRef.current;
    mat.uniforms.photo.value = p;
    if (root.current) {
      // kamera yönünün gövde eksenindeki x bileşeni: yan görünümde 1, ön/arkada 0
      inv.copy(root.current.matrixWorld).invert();
      dir.set(0, 0, 1).transformDirection(inv);
      mat.uniforms.camX.value = Math.abs(dir.x);
    }
    if (scene.template) {
      // silüet gövdesi (fotoğraf dokulu) yalnız tam açıda; geçişte şablon manken devralır
      mat.uniforms.alpha.value = p;
      mat.transparent = p < 0.999;
      if (root.current) root.current.visible = p > 0.01;
    }
  });
  const obj = useMemo(() => {
    const root = gltf.scene.clone(true);
    root.traverse((o: THREE.Object3D) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) {
        const g = m.geometry as THREE.BufferGeometry;
        const c = g.getAttribute("color");
        if (c && !g.getAttribute("vis")) {
          // COLOR_0 3 bileşenli gelirse A = 1 varsay
          const a = new Float32Array(c.count * 4);
          for (let i = 0; i < c.count; i++) {
            a[i * 4] = c.getX(i);
            a[i * 4 + 1] = c.getY(i);
            a[i * 4 + 2] = c.getZ(i);
            a[i * 4 + 3] = c.itemSize > 3 ? c.getW(i) : 1;
          }
          g.setAttribute("vis", new THREE.BufferAttribute(a, 4));
        } else if (!g.getAttribute("vis")) {
          const a = new Float32Array(g.getAttribute("position").count * 4).fill(1);
          g.setAttribute("vis", new THREE.BufferAttribute(a, 4));
        }
        m.material = mat;
      }
    });
    return root;
  }, [gltf, mat]);
  return <group ref={root}><primitive object={obj} /></group>;
}

const TPL_VERT = /* glsl */ `
attribute vec2 flags;
varying vec3 vPos; varying vec3 vViewN; varying vec2 vFlags;
void main(){
  vPos = position; vFlags = flags;
  vViewN = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0);
}`;
// Şablon: mat beyaz-taş mağaza mankeni; giydirilmiş ürün varsa ilgili bölge ürünün ortanca rengiyle boyanır
// (kumaş gibi hafif gölgelendirme). Bölge sınırları giydirilmiş sonucun etiketlerinden gelir.
const TPL_FRAG = /* glsl */ `
uniform vec3 neutral; uniform float alpha;
uniform vec3 gColor[4]; uniform vec4 gBand[4];
varying vec3 vPos; varying vec3 vViewN; varying vec2 vFlags;
float band(float y, float lo, float hi){ return smoothstep(lo-0.004, lo+0.004, y) * (1.0 - smoothstep(hi-0.004, hi+0.004, y)); }
void main(){
  vec3 nv = normalize(vViewN);
  vec3 L = normalize(vec3(0.3,0.5,1.0));
  float l = clamp(dot(nv, L),0.0,1.0);
  float l2 = clamp(dot(nv, normalize(vec3(-0.7,0.2,0.4))),0.0,1.0);
  float arm = smoothstep(0.35, 0.65, vFlags.x);
  float leg = smoothstep(0.35, 0.65, vFlags.y);
  vec3 base = neutral; float cov = 0.0;
  for (int i = 0; i < 4; i++) {
    float t = gBand[i].w;
    if (t < -0.5) continue;
    float inR = band(vPos.y, gBand[i].y, gBand[i].x);
    float c = inR * (1.0 - arm);                                          // pantolon / etek: kol hariç
    if (t > 1.5) {                                                        // elbise / üst: kol yalnız kol ucuna kadar
      float sl = band(vPos.y, gBand[i].z, gBand[i].x);
      c = inR * mix(1.0, sl, arm);
    }
    base = mix(base, gColor[i], c);
    cov = max(cov, c);
  }
  float weave = 0.5 + 0.5*sin(vPos.x*1100.0)*sin(vPos.y*1100.0);
  float folds = sin(vPos.x*55.0 + vPos.y*9.0) * 0.5 + 0.5;
  float cloth = (1.0 - 0.05*weave) * (1.0 - 0.07*folds*cov);
  vec3 lit = base * (0.50 + 0.46*l + 0.16*l2) * mix(1.0, cloth, cov);
  vec3 h = normalize(L + vec3(0.0,0.0,1.0));
  float spec = pow(max(dot(nv, h), 0.0), 46.0) * 0.14 * (1.0 - cov);       // mankende hafif parlaklık
  gl_FragColor = vec4(lit + spec, alpha);
  #include <colorspace_fragment>
}`;

// Şablon (mağaza) mankeni: ara açılarda silüet gövdesinin yerini alır; aynı ayak tabanı, boy, eksen ve kamera
function Template({ scene, photoRef, mode }: { scene: Any; photoRef: React.MutableRefObject<number>; mode: Mode }) {
  const t = scene.template;
  const gltf = useGLTF(t.url) as unknown as { scene: THREE.Group };
  const grp = useRef<THREE.Group>(null);
  const rings = useRef<THREE.Group>(null);
  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: TPL_VERT,
        fragmentShader: TPL_FRAG,
        uniforms: {
          neutral: { value: new THREE.Color("#e9e4da") },
          alpha: { value: 0 },
          gColor: { value: [0, 1, 2, 3].map(() => new THREE.Color("#888888")) },
          gBand: { value: [0, 1, 2, 3].map(() => new THREE.Vector4(0, 0, 0, -1)) },
        },
        transparent: true,
        side: THREE.DoubleSide,
      }),
    [],
  );
  const obj = useMemo(() => {
    const root = gltf.scene.clone(true);
    root.traverse((o: THREE.Object3D) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) {
        const g = m.geometry as THREE.BufferGeometry;
        const c = g.getAttribute("color");
        const n = g.getAttribute("position").count;
        const f = new Float32Array(n * 2);
        if (c) for (let i = 0; i < n; i++) { f[i * 2] = c.getX(i); f[i * 2 + 1] = c.getY(i); }
        g.setAttribute("flags", new THREE.BufferAttribute(f, 2));
        m.material = mat;
      }
    });
    return root;
  }, [gltf, mat]);
  // giydirilmiş ürün bölgeleri (yalnız "Giydirilmiş" kipinde); yoksa nötr manken
  const gar: Any[] = mode === "dressed" ? (scene.garments ?? []).slice(0, 4) : [];
  const KIND: Record<string, number> = { pants: 0, skirt: 1, dress: 2, upper: 3 };
  for (let i = 0; i < 4; i++) {
    const g = gar[i];
    if (g) {
      (mat.uniforms.gColor.value as THREE.Color[])[i].setRGB(g.color[0], g.color[1], g.color[2], THREE.SRGBColorSpace);
      (mat.uniforms.gBand.value as THREE.Vector4[])[i].set(g.top, g.hem, g.sleeve, KIND[g.kind] ?? 0);
    } else (mat.uniforms.gBand.value as THREE.Vector4[])[i].set(0, 0, 0, -1);
  }
  useFrame(() => {
    const a = 1 - photoRef.current;
    mat.uniforms.alpha.value = a;
    mat.transparent = a < 0.999;
    if (grp.current) grp.current.visible = a > 0.01;
    if (rings.current) rings.current.visible = mode === "mannequin" && a > 0.5;
  });
  return (
    <group ref={grp} position={[t.offset?.[0] ?? 0, 0, t.offset?.[1] ?? 0]}>
      <primitive object={obj} />
      <group ref={rings}>
        <Rings rings={t.rings} />
      </group>
    </group>
  );
}

function Rings({ rings, photoRef }: { rings: Any; photoRef?: React.MutableRefObject<number> }) {
  const g = useRef<THREE.Group>(null);
  useFrame(() => {
    if (photoRef && g.current) g.current.visible = photoRef.current >= 0.5;
  });
  return (
    <group ref={g}>
      {Object.entries(rings || {}).map(([k, r]: [string, Any]) => (
        <Line
          key={k}
          points={[...r.pts, r.pts[0]].map(([x, z]: number[]) => new THREE.Vector3(x, r.y, z))}
          color="#A0482F"
          lineWidth={1.6}
        />
      ))}
    </group>
  );
}

const TAU = Math.PI * 2;

function Rig({ azimuth, auto, side, onSnap, photoRef, children }: { azimuth: number; auto: boolean; side: number; onSnap?: (v: ViewName) => void; photoRef: React.MutableRefObject<number>; children: React.ReactNode }) {
  const g = useRef<THREE.Group>(null!);
  const cur = useRef(0);
  const target = useRef(azimuth);
  const drag = useRef<{ x: number; a: number } | null>(null);
  const autoRef = useRef(auto);
  const { gl } = useThree();
  const canon: [ViewName, number][] = [["on", 0], ["yan", side], ["arka", Math.PI]];
  const nearest = (a: number) => {
    let best = canon[0], bd = 9;
    for (const c of canon) {
      const d = Math.abs(Math.atan2(Math.sin(a - c[1]), Math.cos(a - c[1])));
      if (d < bd) { bd = d; best = c; }
    }
    return { view: best[0], az: best[1] + TAU * Math.round((a - best[1]) / TAU), dist: bd };
  };
  const snap = () => {
    const n = nearest(target.current);
    target.current = n.az;
    onSnap?.(n.view);
  };
  useEffect(() => {
    // görünüm düğmesi / dışarıdan gelen hedef: en kısa yoldan oraya git
    target.current = azimuth + TAU * Math.round((target.current - azimuth) / TAU);
  }, [azimuth]);
  useEffect(() => {
    if (autoRef.current && !auto) snap();
    autoRef.current = auto;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [auto]);
  useEffect(() => {
    const el = gl.domElement;
    const down = (e: PointerEvent) => {
      drag.current = { x: e.clientX, a: target.current };
      el.setPointerCapture(e.pointerId);
    };
    const move = (e: PointerEvent) => {
      if (!drag.current) return;
      target.current = drag.current.a - (e.clientX - drag.current.x) * 0.012;
      cur.current = target.current;
    };
    const up = () => {
      if (drag.current) {
        drag.current = null;
        snap(); // bırakınca en yakın Ön/Yan/Arka'ya yumuşakça otur
      }
    };
    el.addEventListener("pointerdown", down);
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up);
    el.addEventListener("pointercancel", up);
    return () => {
      el.removeEventListener("pointerdown", down);
      el.removeEventListener("pointermove", move);
      el.removeEventListener("pointerup", up);
      el.removeEventListener("pointercancel", up);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gl, side, onSnap]);
  useFrame((_, dt) => {
    if (auto && !drag.current) {
      target.current += dt * 0.5;
      cur.current = target.current;
    } else if (!drag.current) {
      const d = target.current - cur.current;
      cur.current += d * Math.min(1, dt * 9); // ≈300 ms
      if (Math.abs(d) < 0.0008) cur.current = target.current;
    }
    g.current.rotation.y = -cur.current;
    // fotoğraf dokusu yalnız tam açıda: sürüklerken / dönerken / geçişte hızla söner, oturunca geri gelir
    const dist = nearest(cur.current).dist;
    const force = new URLSearchParams(window.location.search).get("force"); // geliştirme: ?force=tpl|photo hizalama denetimi
    const want = force === "tpl" ? 0 : force === "photo" ? 1 : drag.current || auto ? 0 : 1 - Math.min(1, Math.max(0, (dist - 0.012) / 0.07));
    const k = want > photoRef.current ? 6 : 16;
    photoRef.current += (want - photoRef.current) * Math.min(1, dt * k);
    if (Math.abs(want - photoRef.current) < 0.002) photoRef.current = want;
  });
  return <group ref={g}>{children}</group>;
}

function Camera({ h }: { h: number }) {
  const { camera, size } = useThree();
  useEffect(() => {
    // Ortografik kamera: dokular ortografik çıkarıldığı için Ön/Yan/Arka'da fotoğrafla piksel piksel hizalanır
    const cam = camera as THREE.OrthographicCamera;
    const qp = new URLSearchParams(window.location.search); // geliştirme: ?zoom=0.4&ty=0.6 yakın plan
    const zm = Number(qp.get("zoom")) || 1;
    const ty = Number(qp.get("ty")) || 0.5;
    cam.zoom = Math.min(size.height / (h * 1.16), size.width / 1.0) / zm;
    cam.position.set(0, h * ty, 6);
    cam.lookAt(0, h * ty, 0);
    cam.near = 0.1;
    cam.far = 30;
    cam.updateProjectionMatrix();
  }, [camera, size, h]);
  return null;
}

export default function Viewer({
  scene,
  view,
  mode,
  auto,
  onSnap,
}: {
  scene: Any;
  view: ViewName;
  mode: Mode;
  auto: boolean;
  onSnap?: (v: ViewName) => void;
}) {
  const h = scene?.height_m ?? 1.7;
  const az = view === "on" ? 0 : view === "arka" ? Math.PI : scene?.side_camera === "+x" ? Math.PI / 2 : -Math.PI / 2;
  const side = scene?.side_camera === "+x" ? Math.PI / 2 : -Math.PI / 2;
  const photoRef = useRef(1);
  const ready = scene?.status === "ready" && scene.mesh_url;
  return (
    <Canvas
      orthographic
      dpr={[1.5, 2]}
      gl={{ antialias: true, preserveDrawingBuffer: true }}
      camera={{ zoom: 200, position: [0, 0.9, 6] }}
      data-testid="viewer-canvas"
      style={{ touchAction: "pan-y" }}
    >
      <Camera h={h} />
      <hemisphereLight args={["#fffaf0", "#d9d2c5", 1.0]} />
      <Rig azimuth={az} auto={auto} side={side} onSnap={onSnap} photoRef={photoRef}>
        <mesh position={[0, -0.03, 0]} receiveShadow>
          <cylinderGeometry args={[0.52, 0.55, 0.06, 64]} />
          <meshBasicMaterial color="#e6dfd3" />
        </mesh>
        <mesh position={[0, 0.0045, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.47, 0.485, 96]} />
          <meshBasicMaterial color="#c9bfae" side={THREE.DoubleSide} />
        </mesh>
        {ready && (
          <Suspense fallback={null}>
            <Body scene={scene} mode={mode} photoRef={photoRef} />
            {scene.template && <Template scene={scene} photoRef={photoRef} mode={mode} />}
            {mode === "mannequin" && <Rings rings={scene.rings} photoRef={scene.template ? photoRef : undefined} />}
          </Suspense>
        )}
      </Rig>
      <ContactShadows position={[0, 0.002, 0]} opacity={0.35} scale={2.2} blur={2.4} far={1.2} />
    </Canvas>
  );
}
