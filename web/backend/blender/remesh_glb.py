"""Blender (bpy) betiği: manken ağını yeniden örgüler, GLB ve .blend olarak yazar.

Otomatik (başsız) kullanım — uygulamanın her manken üretiminde çalışan yol:
    blender -b --factory-startup -P remesh_glb.py -- --in body_raw.glb --out body.glb --blend body.blend \
        --faces 150000 --voxel 0.006

İzleme kullanımı (pencereli; adımlar ~2 sn arayla tek tek uygulanır, ekranda adım adı görünür, sonda .blend
kaydedilir ve pencere açık kalır):
    blender --factory-startup -P remesh_glb.py -- --in body_raw.glb --show --blend body_izleme.blend

Adımlar: içe aktar → tek nesne → Voxel Remesh → Laplacian yumuşatma → Decimate (hedef üçgen) → yumuşak
gölgeleme → GLB (malzemesiz, Y yukarı). Python yedek yolu ile aynı sözleşme: metre, Y yukarı, +Z yüz yönü
(glTF içe/dışa aktarımı eksen dönüşümünü geri alır).
"""
import argparse
import math
import os
import sys

import bpy  # noqa: F401  (yalnız Blender içinde)

LABEL_NAME = "Kabin360_Adim"
MESH_NAME = "Kabin360_Manken"


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--blend", default=None)
    ap.add_argument("--faces", type=int, default=150000)
    ap.add_argument("--voxel", type=float, default=0.006)
    ap.add_argument("--smooth", type=int, default=4)
    ap.add_argument("--show", action="store_true", help="pencerede adım adım göster")
    ap.add_argument("--interval", type=float, default=2.0)
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# Bağlam yardımcıları (pencereli ve başsız modda aynı kod)
# ---------------------------------------------------------------------------
def _view3d():
    wm = bpy.context.window_manager
    if not wm or not wm.windows:
        return None
    win = wm.windows[0]
    for area in win.screen.areas:
        if area.type == "VIEW_3D":
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            return win, area, region
    return None


def _override(obj=None):
    ctx = {}
    v = _view3d()
    if v:
        ctx.update(window=v[0], screen=v[0].screen, area=v[1], region=v[2])
    if obj is not None:
        ctx.update(object=obj, active_object=obj, selected_objects=[obj], selected_editable_objects=[obj])
    return bpy.context.temp_override(**ctx)


def _tri_count(obj):
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def _apply_modifier(obj, mod):
    with _override(obj):
        bpy.ops.object.modifier_apply(modifier=mod.name)


# ---------------------------------------------------------------------------
# Adımlar
# ---------------------------------------------------------------------------
def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)


def import_mesh(path):
    with _override():
        bpy.ops.import_scene.gltf(filepath=path)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("içe aktarılan dosyada ağ yok")
    obj = meshes[0]
    if len(meshes) > 1:
        with _override(obj):
            bpy.context.view_layer.objects.active = obj
            for o in meshes:
                o.select_set(True)
            bpy.ops.object.join()
    with _override(obj):
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.name = MESH_NAME
    return obj


def step_remesh(obj, a):
    rm = obj.modifiers.new("kabin_remesh", "REMESH")
    rm.mode = "VOXEL"
    rm.voxel_size = a.voxel
    if hasattr(rm, "adaptivity"):
        rm.adaptivity = 0.0
    _apply_modifier(obj, rm)


def step_smooth(obj, a):
    if a.smooth <= 0:
        return
    sm = obj.modifiers.new("kabin_smooth", "LAPLACIANSMOOTH")
    sm.iterations = a.smooth
    sm.lambda_factor = 0.6
    sm.use_volume_preserve = True
    _apply_modifier(obj, sm)


def step_decimate(obj, a):
    tris = _tri_count(obj)
    if tris <= a.faces:
        return
    dec = obj.modifiers.new("kabin_decimate", "DECIMATE")
    dec.ratio = max(0.02, a.faces / float(tris))
    dec.use_collapse_triangulate = True
    _apply_modifier(obj, dec)


def step_shade(obj, a):
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    obj.data.materials.clear()


def export_glb(obj, path):
    for o in bpy.context.scene.objects:
        o.select_set(o == obj)
    kw = dict(filepath=path, export_format="GLB", use_selection=True, export_yup=True, export_apply=True,
              export_normals=True, export_texcoords=False)
    with _override(obj):
        for extra in ({"export_materials": "NONE"}, {}):
            try:
                bpy.ops.export_scene.gltf(**kw, **extra)
                return
            except TypeError:
                continue


def save_blend(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with _override():
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(path), check_existing=False)


# ---------------------------------------------------------------------------
# İzleme modu: etiket + görünüm odağı
# ---------------------------------------------------------------------------
def _label(obj, text):
    lab = bpy.data.objects.get(LABEL_NAME)
    if lab is None:
        curve = bpy.data.curves.new(LABEL_NAME, type="FONT")
        for f in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"):
            if os.path.exists(f):
                try:
                    curve.font = bpy.data.fonts.load(f, check_existing=True)
                except Exception:
                    pass
                break
        curve.align_x = "CENTER"
        curve.size = 0.055
        lab = bpy.data.objects.new(LABEL_NAME, curve)
        bpy.context.scene.collection.objects.link(lab)
        top = max((obj.matrix_world @ v.co).z for v in obj.data.vertices) if obj.data.vertices else 1.7
        lab.location = (0.0, 0.0, top + 0.1)
        lab.rotation_euler = (math.radians(90), 0.0, 0.0)      # ön görünüşe (-Y) bakar
    lab.data.body = text
    return lab


def _focus(obj, azimuth_deg, wire):
    v = _view3d()
    if not v:
        return
    win, area, region = v
    space = area.spaces.active
    try:
        space.shading.type = "SOLID"
        space.overlay.show_wireframes = wire
        space.overlay.wireframe_threshold = 1.0
    except Exception:
        pass
    from mathutils import Euler

    r3d = space.region_3d
    r3d.view_perspective = "PERSP"
    r3d.view_rotation = Euler((math.radians(82), 0.0, math.radians(azimuth_deg)), "XYZ").to_quaternion()
    lab = bpy.data.objects.get(LABEL_NAME)
    for o in bpy.context.scene.objects:
        o.select_set(o == obj or o == lab)
    with bpy.context.temp_override(window=win, screen=win.screen, area=area, region=region):
        bpy.ops.view3d.view_selected()
    area.tag_redraw()


def run_show(a):
    clear_scene()
    obj = import_mesh(a.src)
    steps = [
        ("Ham ağ (Python: silüet kesitleri + marching cubes)", None, True),
        ("Voxel Remesh", step_remesh, True),
        ("Laplacian yumuşatma", step_smooth, True),
        ("Decimate (hedef üçgen sayısı)", step_decimate, True),
        ("Yumuşak gölgeleme", step_shade, False),
    ]
    state = {"i": 0}

    def tick():
        i = state["i"]
        if i < len(steps):
            title, fn, wire = steps[i]
            if fn is not None:
                fn(obj, a)
            _label(obj, f"Kabin360  {i + 1}/{len(steps)}  {title}\n{_tri_count(obj):,} üçgen".replace(",", "."))
            _focus(obj, 25.0 + 18.0 * i, wire)
            state["i"] += 1
            return a.interval
        done = "Tamam"
        if a.out:
            export_glb(obj, a.out)
            done += " · GLB yazıldı"
        if a.blend:
            _label(obj, f"Kabin360  {done} · .blend kaydedildi\n{_tri_count(obj):,} üçgen".replace(",", "."))
            save_blend(a.blend)
        else:
            _label(obj, f"Kabin360  {done}\n{_tri_count(obj):,} üçgen".replace(",", "."))
        _focus(obj, 25.0, False)
        print(f"[kabin360-blender] izleme tamam: {_tri_count(obj)} üçgen")
        return None          # zamanlayıcı biter; pencere açık kalır

    bpy.app.timers.register(tick, first_interval=1.5)


def run_batch(a):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    obj = import_mesh(a.src)
    step_remesh(obj, a)
    step_smooth(obj, a)
    step_decimate(obj, a)
    step_shade(obj, a)
    if a.out:
        export_glb(obj, a.out)
    if a.blend:
        save_blend(a.blend)
    print(f"[kabin360-blender] tamam: {_tri_count(obj)} üçgen -> {a.out}")


def main():
    a = _args()
    if a.show:
        run_show(a)
    else:
        run_batch(a)


if __name__ == "__main__":
    main()
