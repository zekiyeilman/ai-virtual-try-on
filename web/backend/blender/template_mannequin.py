"""Blender (bpy) betiği: MPFB 2 (MakeHuman) ile kullanıcı ölçüsüne uyan şablon (mağaza) mankeni üretir.

Başsız kullanım (BLENDER_USER_RESOURCES = MPFB'nin kurulu olduğu araç klasörü; bkz. template_runner.py):
    blender -b --factory-startup -P template_mannequin.py -- --params p.json --out template.glb --blend template.blend

İzleme kullanımı (pencereli; adımlar ~2 sn arayla tek tek çalışır, ekranda adım adı görünür):
    blender --factory-startup -P template_mannequin.py -- --params p.json --show --blend template_izleme.blend

p.json: {"height_cm":170, "targets":{"chest":96,"waist":78,"hips":100}, "levels_cm":{"chest":125,"waist":105,"hips":88},
         "arm_deg":18}
Adımlar: kadın taban gövde → makro kaydırıcıları ölçüye oturt (boy+3 çevre, Gauss-Newton) → kolsuz gövdede halka başına
radyal ince ayar → gövdeyi boya ölçekle → yardımcı geometriyi sil → kol iskeleti ile hafif A-pozu → yüzü yumuşat →
mat taş-bej malzeme → GLB (+ .blend) + ölçü/halka JSON'u.
Sözleşme (silüet gövdesiyle aynı): metre, Y yukarı, +Z yüz yönü, ayak tabanı y=0.
Lisans: MPFB GPL-3.0 (yalnız araç olarak çalıştırılır); makehuman system assets CC0.
"""
import argparse
import json
import math
import os
import sys

import bpy  # noqa: F401  (yalnız Blender içinde)
import numpy as np

LABEL_NAME = "Kabin360_Adim"
MESH_NAME = "Kabin360_Sablon"
STONE = (0.88, 0.86, 0.81, 1.0)          # mat taş-bej
EXT = "bl_ext.user_default.mpfb"


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--blend", default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--interval", type=float, default=2.0)
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# MPFB
# ---------------------------------------------------------------------------
def enable_mpfb():
    import addon_utils
    addon_utils.enable(EXT, default_set=True, persistent=True)
    try:
        from bl_ext.user_default.mpfb.services.humanservice import HumanService
        from bl_ext.user_default.mpfb.services.targetservice import TargetService
    except Exception as e:
        raise SystemExit(f"MPFB yüklü değil ({e}); BLENDER_USER_RESOURCES araç klasörünü göstermeli")
    return HumanService, TargetService


def _override(obj=None):
    ctx = {}
    wm = bpy.context.window_manager
    if wm and wm.windows:
        win = wm.windows[0]
        ctx.update(window=win, screen=win.screen)
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                ctx.update(area=area, region=next((r for r in area.regions if r.type == "WINDOW"), None))
                break
    if obj is not None:
        ctx.update(object=obj, active_object=obj, selected_objects=[obj], selected_editable_objects=[obj])
    return bpy.context.temp_override(**ctx)


class Fit:
    """Taban gövde + ölçüm yardımcıları. Makro hedefleri şekil anahtarı olduğundan ölçüm değerlendirilmiş ağdan yapılır."""

    def __init__(self, a, params):
        self.p = params
        self.HS, self.TS = enable_mpfb()
        d = self.TS.get_default_macro_info_dict()
        d.update(gender=0.0, age=0.5, muscle=0.5, weight=0.5, height=0.5, proportions=0.5, cupsize=0.25, firmness=0.5)
        self.obj = self.HS.create_human(mask_helpers=False, detailed_helpers=True, extra_vertex_groups=True,
                                        feet_on_ground=True, macro_detail_dict=d)
        self.obj.name = MESH_NAME
        gi = self.obj.vertex_groups["body"].index
        self.body = np.array([any(g.group == gi for g in v.groups) for v in self.obj.data.vertices])
        self.obj.data.calc_loop_triangles()
        tris = np.array([t.vertices[:] for t in self.obj.data.loop_triangles])
        self.tris = tris[self.body[tris].all(axis=1)]
        self.macro = dict(d)

    # -- ağ
    def verts(self):
        dg = bpy.context.evaluated_depsgraph_get()
        ev = self.obj.evaluated_get(dg)
        me = ev.to_mesh()
        v = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get("co", v)
        ev.to_mesh_clear()
        return v.reshape(-1, 3)

    def set_macro(self, **kw):
        from bl_ext.user_default.mpfb.entities.objectproperties import HumanObjectProperties
        for k, val in kw.items():
            self.macro[k] = float(min(1.0, max(0.0, val)))
            HumanObjectProperties.set_value(k, self.macro[k], entity_reference=self.obj)
        self.TS.reapply_macro_details(self.obj)

    def height(self, v):
        b = v[self.body]
        return float(b[:, 2].max() - b[:, 2].min())

    # -- kesit: z=y düzlemi (Blender Z yukarı); halka = gövde merkezini çevreleyen kapalı döngü
    def loop(self, v, z):
        t = self.tris
        zz = v[:, 2] - z
        s = zz[t] > 0
        cross = s.any(axis=1) & ~s.all(axis=1)
        t = t[cross]
        if len(t) == 0:
            return None
        nodes, adj = {}, {}

        def point(i, j):
            key = (i, j) if i < j else (j, i)
            if key not in nodes:
                a, b = v[i], v[j]
                u = (z - a[2]) / (b[2] - a[2])
                nodes[key] = a + u * (b - a)
            return key

        for tri in t:
            pts = []
            for i, j in ((0, 1), (1, 2), (2, 0)):
                a, b = tri[i], tri[j]
                if (zz[a] > 0) != (zz[b] > 0):
                    pts.append(point(a, b))
            if len(pts) == 2:
                adj.setdefault(pts[0], []).append(pts[1])
                adj.setdefault(pts[1], []).append(pts[0])
        seen, loops = set(), []
        for k in adj:
            if k in seen:
                continue
            comp, stack = [], [k]
            while stack:
                n = stack.pop()
                if n in seen:
                    continue
                seen.add(n)
                comp.append(n)
                stack.extend(adj[n])
            order = [comp[0]]
            used = {comp[0]}
            cur = comp[0]
            while True:
                nxt = [m for m in adj[cur] if m not in used]
                if not nxt:
                    break
                cur = nxt[0]
                used.add(cur)
                order.append(cur)
            if len(order) >= 8:
                loops.append(np.array([nodes[n] for n in order]))
        best, score = None, 1e9
        for lp in loops:
            xy = lp[:, :2]
            inside = abs(xy[:, 0].min()) > 0 and xy[:, 0].min() < 0 < xy[:, 0].max()
            sc = (0 if inside else 1) * 10 + abs(xy[:, 0].mean()) - 0.001 * len(lp)
            if sc < score:
                best, score = lp, sc
        return best

    @staticmethod
    def length(lp):
        c = np.vstack([lp, lp[:1]])
        return float(np.linalg.norm(np.diff(c[:, :2], axis=0), axis=1).sum())

    def metrics(self, v, scale=1.0):
        out = {"height": self.height(v) * scale}
        for k, y in self.p["levels"].items():
            lp = self.loop(v, y / scale)
            out[k] = self.length(lp) * scale if lp is not None else float("nan")
        return out

    # -- makro çözümü
    def solve(self, iters=6):
        tg = {"height": self.p["height_cm"] / 100.0, **{k: x / 100.0 for k, x in self.p["targets"].items()}}
        keys = list(tg)
        names = ["height", "weight", "proportions"]
        lo = np.array([0.0, 0.0, 0.3])
        hi = np.array([1.0, 1.0, 0.75])
        x = np.array([self.macro[n] for n in names])

        def f(xv):
            self.set_macro(**dict(zip(names, xv)))
            m = self.metrics(self.verts())
            return np.array([m[k] for k in keys])

        for it in range(iters):
            r = f(x) - np.array([tg[k] for k in keys])
            if np.abs(r).max() < 0.004:
                break
            J = np.zeros((len(keys), len(names)))
            for j in range(len(names)):
                xp = x.copy()
                xp[j] += 0.05 if x[j] < 0.95 else -0.05
                J[:, j] = (f(xp) - (r + np.array([tg[k] for k in keys]))) / (xp[j] - x[j])
            step = np.linalg.lstsq(J.T @ J + 1e-6 * np.eye(len(names)), -J.T @ r, rcond=None)[0]
            x = np.clip(x + np.clip(step, -0.3, 0.3), lo, hi)
        self.set_macro(**dict(zip(names, x)))
        return dict(zip(names, [float(e) for e in x]))

    # -- şekil anahtarlarını göm, yardımcıları sil
    def bake_shape(self):
        with _override(self.obj):
            bpy.context.view_layer.objects.active = self.obj
            if self.obj.data.shape_keys:
                bpy.ops.object.shape_key_remove(all=True, apply_mix=True)

    def radial_fix(self):
        """Halka başına yatay ölçek (Gauss, z boyunca) — son birkaç mm ölçüyü kapatır; yalnız halkanın kendi genişliği içinde."""
        v = self.verts()
        co = v.copy()
        gain = np.zeros(len(v))
        s_tot = np.zeros(len(v))
        for k, y in self.p["levels"].items():
            lp = self.loop(v, y)
            if lp is None:
                continue
            s = self.p["targets"][k] / 100.0 / self.length(lp)
            cx, cy = lp[:, 0].mean(), lp[:, 1].mean()
            hw = (lp[:, 0].max() - lp[:, 0].min()) / 2.0
            w = np.exp(-0.5 * ((v[:, 2] - y) / 0.045) ** 2)
            fade = np.clip((hw + 0.04 - np.abs(v[:, 0] - cx)) / 0.04, 0.0, 1.0)
            wk = w * fade
            co[:, 0] += (v[:, 0] - cx) * (s - 1.0) * wk
            co[:, 1] += (v[:, 1] - cy) * (s - 1.0) * wk
            s_tot += wk
        self.obj.data.vertices.foreach_set("co", co.reshape(-1))
        self.obj.data.update()

    def scale_to_height(self):
        v = self.verts()
        h = self.height(v)
        f = self.p["height_cm"] / 100.0 / h
        b = v[self.body]
        zmin = b[:, 2].min()
        v = v * f
        v[:, 2] -= zmin * f
        self.obj.data.vertices.foreach_set("co", v.reshape(-1))
        self.obj.data.update()
        return f

    def drop_helpers(self):
        with _override(self.obj):
            bpy.ops.object.mode_set(mode="OBJECT")
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(self.obj.data)
        gl = bm.verts.layers.deform.verify()
        gi = self.obj.vertex_groups["body"].index
        self._kept = np.array([gi in vt[gl] for vt in bm.verts])
        kill = [vt for vt in bm.verts if gi not in vt[gl]]
        bmesh.ops.delete(bm, geom=kill, context="VERTS")
        bm.to_mesh(self.obj.data)
        bm.free()
        self.obj.data.update()
        self.refresh_topology()

    def refresh_topology(self):
        self.body = np.ones(len(self.obj.data.vertices), dtype=bool)
        self.obj.data.calc_loop_triangles()
        self.tris = np.array([t.vertices[:] for t in self.obj.data.loop_triangles])

    # -- A-pozu (MPFB varsayılan iskeleti + ağırlıklar)
    def pose(self, arm_deg):
        arm = self.HS.add_builtin_rig(self.obj, "default", import_weights=True)
        bpy.context.view_layer.update()
        from mathutils import Matrix
        with _override(arm):
            bpy.context.view_layer.objects.active = arm
            bpy.ops.object.mode_set(mode="POSE")
        from mathutils import Vector

        def aim(side, bone, end, target):
            pb, pe = arm.pose.bones.get(f"{bone}.{side}"), arm.pose.bones.get(f"{end}.{side}")
            if pb is None or pe is None:
                raise SystemExit(f"iskelette {bone}/{end} kemiği yok")
            head = arm.matrix_world @ pb.head
            d = (arm.matrix_world @ pe.head) - head
            q = d.normalized().rotation_difference(Vector(target).normalized())
            rot = q.to_matrix().to_4x4()
            pivot = Matrix.Translation(head) @ rot @ Matrix.Translation(-head)
            pb.matrix = arm.matrix_world.inverted() @ (pivot @ (arm.matrix_world @ pb.matrix))
            bpy.context.view_layer.update()

        a1 = math.radians(arm_deg)
        for side in ("L", "R"):
            sgn = 1.0 if (arm.matrix_world @ arm.pose.bones[f"upperarm01.{side}"].head).x > 0 else -1.0
            # üst kol dikeyden arm_deg dışa; ön kol hafif öne (dirsekte ~14° büküm) ve aynı açıda dışa — iki taraf birebir simetrik
            aim(side, "upperarm01", "lowerarm01", (sgn * math.sin(a1), 0.0, -math.cos(a1)))
            aim(side, "lowerarm01", "wrist", (sgn * math.sin(a1), -0.24, -math.cos(a1)))
        with _override(arm):
            bpy.ops.object.mode_set(mode="OBJECT")
        # modifiyeyi uygula, iskeleti sil
        with _override(self.obj):
            bpy.context.view_layer.objects.active = self.obj
            for m in list(self.obj.modifiers):
                if m.type == "ARMATURE":
                    bpy.ops.object.modifier_apply(modifier=m.name)
        self.obj.parent = None
        bpy.data.objects.remove(arm, do_unlink=True)
        bpy.context.view_layer.update()
        with _override(self.obj):
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        self.compute_flags()
        self.drop_helpers()
        self.flags = self.flags[self._kept]

    ARM_KEYS = ("upperarm", "lowerarm", "wrist", "finger", "thumb", "metacarpal", "hand")
    LEG_KEYS = ("upperleg", "lowerleg", "foot", "toe", "ankle")

    def smooth_form(self):
        """Mağaza mankeni/terzi formu: göğüs ucu, göbek, kasık ve kalça ayrıntısını yumuşat (poz öncesi, gövde bölgesi)."""
        v = self.verts()
        z0 = v[self.body][:, 2].min()
        h = self.height(v)
        r = (v[:, 2] - z0) / h
        side = np.clip((0.19 - np.abs(v[:, 0])) / 0.03, 0.0, 1.0)                  # kollar hariç
        for name, lo, hi, its in (("form_gogus", 0.60, 0.80, 60), ("form_karin", 0.42, 0.63, 12)):
            w = np.clip((r - lo) / 0.03, 0, 1) * np.clip((hi - r) / 0.03, 0, 1) * side
            g = self.obj.vertex_groups.new(name=name)
            for i in np.nonzero(w > 0.01)[0]:
                g.add([int(i)], float(w[i]), "REPLACE")
            sm = self.obj.modifiers.new("kabin_" + name, "LAPLACIANSMOOTH")
            sm.vertex_group = g.name
            sm.iterations = its
            sm.lambda_factor = 0.7
            sm.use_volume_preserve = True
            with _override(self.obj):
                bpy.context.view_layer.objects.active = self.obj
                bpy.ops.object.modifier_apply(modifier=sm.name)

    def compute_flags(self):
        """Kol/bacak üyeliği (iskelet ağırlıklarından) — giysi boyaması için tepe noktası rengi olarak yazılır."""
        names = {g.index: g.name.lower() for g in self.obj.vertex_groups}
        n = len(self.obj.data.vertices)
        arm, leg = np.zeros(n), np.zeros(n)
        for i, vt in enumerate(self.obj.data.vertices):
            for g in vt.groups:
                nm = names.get(g.group, "")
                if any(k in nm for k in self.ARM_KEYS):
                    arm[i] += g.weight
                elif any(k in nm for k in self.LEG_KEYS):
                    leg[i] += g.weight
        self.flags = np.stack([np.clip(arm, 0, 1), np.clip(leg, 0, 1)], axis=1)

    def add_mittens(self):
        """Parmaksız eldiven eli: her elin parmak/başparmak tepelerinin dışbükey kabuğu ağa eklenir; voxel remesh birleşimi alır,
        parmaklar kabuğun içinde kaybolur."""
        import bmesh
        names = {g.index: g.name.lower() for g in self.obj.vertex_groups}
        keys = ("finger", "thumb", "metacarpal")
        co = np.array([list(v.co) for v in self.obj.data.vertices])
        w = np.zeros(len(co))
        for i, vt in enumerate(self.obj.data.vertices):
            for g in vt.groups:
                if any(k in names.get(g.group, "") for k in keys):
                    w[i] += g.weight
        hulls = []
        for sgn in (1.0, -1.0):
            idx = np.nonzero((w > 0.5) & (np.sign(co[:, 0]) == sgn))[0]
            if len(idx) < 8:
                continue
            bm = bmesh.new()
            for i in idx:
                bm.verts.new(co[i])
            bm.verts.ensure_lookup_table()
            bmesh.ops.convex_hull(bm, input=bm.verts[:])
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            bm.verts.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[vv for vv in bm.verts if not vv.link_faces], context="VERTS")
            me = bpy.data.meshes.new("kabin_el_kabuk")
            bm.to_mesh(me)
            bm.free()
            ob = bpy.data.objects.new("kabin_el_kabuk", me)
            bpy.context.scene.collection.objects.link(ob)
            hulls.append(ob)
        if not hulls:
            return
        with _override(self.obj):
            for o in bpy.context.scene.objects:
                o.select_set(False)
            for o in hulls + [self.obj]:
                o.select_set(True)
            bpy.context.view_layer.objects.active = self.obj
            with bpy.context.temp_override(active_object=self.obj, selected_objects=hulls + [self.obj],
                                           selected_editable_objects=hulls + [self.obj], object=self.obj):
                bpy.ops.object.join()
        self.flags = np.vstack([self.flags, np.tile([[1.0, 0.0]], (len(self.obj.data.vertices) - len(self.flags), 1))])

    def fuse_and_flag(self, voxel=0.011):
        """Parmakları birleştirip eli yumuşat (voxel remesh), sonra bayrakları en yakın eski tepeden aktar."""
        from mathutils import kdtree
        old = self.verts()
        kd = kdtree.KDTree(len(old))
        for i, p in enumerate(old):
            kd.insert(p, i)
        kd.balance()
        self.add_mittens()
        for g in list(self.obj.vertex_groups):
            self.obj.vertex_groups.remove(g)
        rm = self.obj.modifiers.new("kabin_remesh", "REMESH")
        rm.mode = "VOXEL"
        rm.voxel_size = voxel
        if hasattr(rm, "adaptivity"):
            rm.adaptivity = 0.0
        with _override(self.obj):
            bpy.context.view_layer.objects.active = self.obj
            bpy.ops.object.modifier_apply(modifier=rm.name)
        sm = self.obj.modifiers.new("kabin_pur", "LAPLACIANSMOOTH")
        sm.iterations = 16
        sm.lambda_factor = 0.6
        sm.use_volume_preserve = True
        with _override(self.obj):
            bpy.ops.object.modifier_apply(modifier=sm.name)
        nv = self.verts()
        hz = (np.abs(nv[:, 0]) > 0.235) & (nv[:, 2] < 0.80) & (nv[:, 2] > 0.65)     # el bölgesi: parmaklar tek kütle
        if hz.any():
            g = self.obj.vertex_groups.new(name="el")
            for i in np.nonzero(hz)[0]:
                g.add([int(i)], 1.0, "REPLACE")
            sm2 = self.obj.modifiers.new("kabin_el", "LAPLACIANSMOOTH")
            sm2.vertex_group = g.name
            sm2.iterations = 25
            sm2.lambda_factor = 0.7
            sm2.use_volume_preserve = True
            with _override(self.obj):
                bpy.ops.object.modifier_apply(modifier=sm2.name)
        new = self.verts()
        fl = np.zeros((len(new), 4), dtype=np.float32)
        fl[:, 3] = 1.0
        for i, p in enumerate(new):       # 2,5 cm komşulukta ortalama: iskelet ağırlığı gürültüsü yumuşar
            idx = [j for _, j, _ in kd.find_range(p, 0.025)] or [kd.find(p)[1]]
            fl[i, :2] = self.flags[idx].mean(axis=0)
        hand = (np.abs(new[:, 0]) > 0.255) & (new[:, 2] > 0.6) & (new[:, 2] < 1.0)
        fl[hand, 0] = 1.0                      # el/ön kol bölgesi kesin 'kol' (giysi boyası ele sızmasın)
        fl[hand, 1] = 0.0
        me = self.obj.data
        for a in list(me.color_attributes):
            me.color_attributes.remove(a)
        att = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        att.data.foreach_set("color", fl.reshape(-1))
        me.color_attributes.active_color = att
        self.refresh_topology()

    def flatten_ears(self):
        """Mağaza mankeninde kulak yok: kafatası genişliğini aşan yatay çıkıntılar kafatası genişliğine kırpılır."""
        v = self.verts()
        z0 = v[:, 2].min()
        h = self.height(v)
        head = v[:, 2] > z0 + 0.865 * h
        if not head.any():
            return
        W = 1.02 * np.percentile(np.abs(v[head, 0]), 88)
        over = head & (np.abs(v[:, 0]) > W)
        v[over, 0] = np.sign(v[over, 0]) * W
        self.obj.data.vertices.foreach_set("co", v.reshape(-1))
        self.obj.data.update()

    def soften_face(self):
        v = self.verts()
        h = self.height(v)
        z0 = v[:, 2].min() + h * 0.86
        g = self.obj.vertex_groups.new(name="yumusat")
        w = np.clip((v[:, 2] - z0) / (h * 0.03), 0.0, 1.0)
        for i in np.nonzero(w > 0.01)[0]:
            g.add([int(i)], float(w[i]), "REPLACE")
        sm = self.obj.modifiers.new("kabin_yumusat", "LAPLACIANSMOOTH")
        sm.vertex_group = g.name
        sm.iterations = 30
        sm.lambda_factor = 0.8
        sm.use_volume_preserve = False
        with _override(self.obj):
            bpy.context.view_layer.objects.active = self.obj
            bpy.ops.object.modifier_apply(modifier=sm.name)

    def restore_height(self):
        """Yumuşatma baş tepesini birkaç mm indirir; yalnız dikey eksende boya geri çek (halka çevresi değişmez)."""
        v = self.verts()
        z0, z1 = v[:, 2].min(), v[:, 2].max()
        f = self.p["height_cm"] / 100.0 / (z1 - z0)
        v[:, 2] = (v[:, 2] - z0) * f
        self.obj.data.vertices.foreach_set("co", v.reshape(-1))
        self.obj.data.update()

    def material(self):
        me = self.obj.data
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.update()
        mat = bpy.data.materials.new("Kabin360_TasBej")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = STONE
        bsdf.inputs["Roughness"].default_value = 0.5
        for n in ("Specular IOR Level", "Specular"):
            if n in bsdf.inputs:
                bsdf.inputs[n].default_value = 0.35
        me.materials.clear()
        me.materials.append(mat)

    def report(self):
        v = self.verts()
        b = v[self.body] if len(v) == len(self.body) else v
        out = {"height_cm": round(self.height(v) * 100, 1), "rings": {}}
        for k, y in self.p["levels"].items():
            lp = self.loop(v, y)
            if lp is None:
                continue
            step = max(1, len(lp) // 160)
            # Blender (x, y, z) -> glTF (x, z, -y)
            out["rings"][k] = {"y_cm": round(y * 100, 1), "model_cm": round(self.length(lp) * 100, 1),
                               "target_cm": self.p["targets"][k],
                               "center": [round(float(lp[:, 0].mean()), 4), round(float(-lp[:, 1].mean()), 4)],
                               "ring": [[round(float(p[0]) * 100, 2), round(float(-p[1]) * 100, 2)] for p in lp[::step]]}
        out["center_x_z_cm"] = [0.0, 0.0]
        out["arm_deg"] = self.p.get("arm_deg", 12.0)
        return out


def export_glb(obj, path):
    for o in bpy.context.scene.objects:
        o.select_set(o == obj)
    with _override(obj):
        kw = dict(filepath=path, export_format="GLB", use_selection=True, export_yup=True, export_apply=True,
                  export_normals=True, export_texcoords=False)
        for extra in ({"export_vertex_color": "ACTIVE", "export_materials": "NONE"}, {"export_active_vertex_color_when_no_material": True, "export_materials": "NONE"}, {}):
            try:
                bpy.ops.export_scene.gltf(**kw, **extra)
                return
            except TypeError:
                continue


def save_blend(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with _override():
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(path), check_existing=False)


def _prepare(params):
    p = dict(params)
    h = float(p["height_cm"])
    lv = {k: float(y) for k, y in (p.get("levels_cm") or {}).items()}
    if "chest" in lv:
        lv["chest"] = min(lv["chest"], 0.73 * h)     # koltuk altı üstüne çıkmasın (kol halkaya karışır)
    p["levels"] = {k: y / 100.0 for k, y in lv.items()}
    return p


STEPS = [
    ("Kadın taban gövde (MPFB 2, makro kaydırıcılar)", "create"),
    ("Makro kaydırıcıları boy/göğüs/bel/basen ölçüsüne oturt", "solve"),
    ("Boya ölçekle + halka başına radyal ince ayar", "radial"),
    ("Mağaza mankeni formu: göğüs/göbek/kasık/kalça yumuşat", "form"),
    ("Hafif A-pozu (kollar aşağıda), yardımcı geometriyi sil", "pose"),
    ("Yüzü yumuşat, mat taş-bej malzeme", "soften"),
]


class Runner:
    def __init__(self, a):
        self.a = a
        self.p = _prepare(json.load(open(a.params, encoding="utf-8")))
        self.fit = None
        self.info = {}

    def do(self, name):
        f = self.fit
        if name == "create":
            self.fit = Fit(self.a, self.p)
        elif name == "solve":
            self.info["macro"] = f.solve()
        elif name == "radial":
            f.bake_shape()
            self.info["scale"] = f.scale_to_height()
            f.radial_fix()
            f.radial_fix()
        elif name == "form":
            f.smooth_form()
            f.radial_fix()
            f.radial_fix()
            self.info["rep"] = f.report()          # halka ölçüsü kolsuz (poz öncesi) gövdeden alınır
        elif name == "pose":
            f.pose(float(self.p.get("arm_deg", 12.0)))
        elif name == "soften":
            f.fuse_and_flag()
            f.flatten_ears()
            f.soften_face()
            f.restore_height()
            f.material()
            # son ağda (el birleştirme + yumuşatma sonrası) halkaları yeniden denetle; makul ve ±1 cm ise onu kullan
            t = self.p["targets"]
            for _ in range(2):
                rep = f.report()
                if rep["rings"] and all(0.7 < v["model_cm"] / t[k] < 1.4 for k, v in rep["rings"].items()):
                    if all(abs(v["model_cm"] - t[k]) <= 0.5 for k, v in rep["rings"].items()):
                        break
                    f.radial_fix()
            rep = f.report()
            if rep["rings"] and all(abs(v["model_cm"] - t[k]) <= 1.0 for k, v in rep["rings"].items()):
                self.info["rep"] = rep

    def finish(self):
        f = self.fit
        a = self.a
        rep = self.info.get("rep") or f.report()
        rep["macro"] = self.info.get("macro")
        rep["generator"] = "MPFB 2.0 (GPL-3.0, yalnız araç) + makehuman system assets (CC0)"
        if a.out:
            export_glb(f.obj, a.out)
            with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
                json.dump(rep, fh, ensure_ascii=False)
        if a.blend:
            save_blend(a.blend)
        return rep


def _label(text):
    lab = bpy.data.objects.get(LABEL_NAME)
    if lab is None:
        curve = bpy.data.curves.new(LABEL_NAME, type="FONT")
        for fnt in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"):
            if os.path.exists(fnt):
                try:
                    curve.font = bpy.data.fonts.load(fnt, check_existing=True)
                except Exception:
                    pass
                break
        curve.align_x = "CENTER"
        curve.size = 0.055
        lab = bpy.data.objects.new(LABEL_NAME, curve)
        bpy.context.scene.collection.objects.link(lab)
        lab.location = (0.0, 0.0, 1.95)
        lab.rotation_euler = (math.radians(90), 0.0, 0.0)
    lab.data.body = text


def _focus(az):
    wm = bpy.context.window_manager
    if not wm or not wm.windows:
        return
    win = wm.windows[0]
    for area in win.screen.areas:
        if area.type == "VIEW_3D":
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            sp = area.spaces.active
            sp.shading.type = "SOLID"
            from mathutils import Euler
            r3d = sp.region_3d
            r3d.view_perspective = "PERSP"
            r3d.view_rotation = Euler((math.radians(82), 0.0, math.radians(az)), "XYZ").to_quaternion()
            with bpy.context.temp_override(window=win, screen=win.screen, area=area, region=region):
                bpy.ops.view3d.view_all()
            area.tag_redraw()
            return


def run_show(a):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    r = Runner(a)
    st = {"i": 0}

    def tick():
        i = st["i"]
        if i < len(STEPS):
            title, name = STEPS[i]
            r.do(name)
            _label(f"Kabin360  {i + 1}/{len(STEPS)}  {title}")
            _focus(20.0 + 15.0 * i)
            st["i"] += 1
            return a.interval
        rep = r.finish()
        _label("Kabin360  Tamam · " + "  ".join(f"{k} {v['model_cm']}/{v['target_cm']}" for k, v in rep["rings"].items()))
        _focus(20.0)
        print("[kabin360-blender] şablon izleme tamam")
        return None

    bpy.app.timers.register(tick, first_interval=1.5)


def run_batch(a):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    r = Runner(a)
    for _, name in STEPS:
        r.do(name)
    rep = r.finish()
    print("[kabin360-blender] şablon tamam:", json.dumps({k: [v["model_cm"], v["target_cm"]] for k, v in rep["rings"].items()}))


def main():
    a = _args()
    run_show(a) if a.show else run_batch(a)


if __name__ == "__main__":
    main()
