# ray traced pictures of a car in the same shop the site uses. run it with blender:
# blender -b -P models/blender/shoot.py -- <folder with the carved files> <car> <picture.png> [samples] [width]
import math
import os
import re
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "../../web")
folder, car, out, *more = sys.argv[sys.argv.index("--") + 1:]
samples, wide = int(more[0]) if more else 96, int(more[1]) if len(more) > 1 else 1600
# the camera: what it looks at, how far away, turned, tilted, and its lens
VIEW = [float(v) for v in os.environ.get("VIEW", "0.1,0.6,0,7.4,0.85,0.09,62").split(",")]
DIM, EYE, WALL, TURN, HIGH = 0.44, 1.65, 11, 2.5, 3.3
LAMPS = [(0.1, 1.55, 2.7, 0.16, 15), (0.1, -1.55, 2.7, 0.16, 15), (3.6, 0, 0.16, 1.5, 9), (-3.4, 0, 0.16, 1.5, 7)]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
flip = lambda x, y, z: (x, -z, y)


# ---- paint, straight from the site's own list, so both always match ----
text = open(os.path.join(WEB, "src/catalog.ts")).read()
spot = re.compile(r"(\w+): \['(#[0-9a-f]{6})', ([\d.]+), ([\d.]+)(?:, ([\d.]+))?\]")
paint = {}
head = text[:text.index("export const CARS")]
mine = text[text.index(f"id: '{car}'"):]
mine = mine[:mine.index("from: [")]
for part in (head, mine[:mine.index("colors:")]):
    for n, c, r, m, k in spot.findall(part):
        paint[n] = (c, float(r), float(m), float(k or 0))
color = os.environ.get("COLOR") or re.search(r"color: '(#[0-9a-f]{6})'", mine).group(1)
metal = "metallic" in mine[mine.index("colors:"):][:160]
rim = re.search(r"rim: \['(#[0-9a-f]{6})', ([\d.]+), ([\d.]+)", mine)
paint["rim"] = (rim[1], float(rim[2]), float(rim[3]), 1)
lip = re.search(r"lip: \['(#[0-9a-f]{6})', ([\d.]+), ([\d.]+)", mine)
if lip:
    paint["lip"] = (lip[1], float(lip[2]), float(lip[3]), 0)
BODY = {"paint", "hood", "roof", "wing", "stripe", "mirrors"}
light = lambda h: tuple((int(h[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)) + (1,)


def dress(m):
    name = m.name.split(".")[0].split(":")[-1]
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    end, b = t.nodes.new("ShaderNodeOutputMaterial"), t.nodes.new("ShaderNodeBsdfPrincipled")
    t.links.new(b.outputs[0], end.inputs[0])
    put = lambda **k: [b.inputs[n.replace("_", " ")].__setattr__("default_value", v) for n, v in k.items()]
    if name in ("glass", "cover", "beam"):
        # thin glass: see through it, with a real reflection on top
        clear, shine, mix, edge = (t.nodes.new("ShaderNode" + n) for n in ("BsdfTransparent", "BsdfGlossy", "MixShader", "Fresnel"))
        clear.inputs[0].default_value = (0.42, 0.45, 0.46, 1) if name == "glass" else (0.96, 0.97, 0.98, 1)
        shine.inputs["Roughness"].default_value = 0.0
        edge.inputs[0].default_value = 1.52
        for a, z in ((edge.outputs[0], mix.inputs[0]), (clear.outputs[0], mix.inputs[1]), (shine.outputs[0], mix.inputs[2]), (mix.outputs[0], end.inputs[0])):
            t.links.new(a, z)
        return
    if name in BODY:
        # base coat with metal flakes that each lean their own way, under a clear coat
        put(Base_Color=light(color), Roughness=0.34 if metal else 0.45, Metallic=0.72 if metal else 0.0, Coat_Weight=1.0, Coat_Roughness=0.015, Coat_IOR=1.5)
        where, cells, bump = t.nodes.new("ShaderNodeTexCoord"), t.nodes.new("ShaderNodeTexVoronoi"), t.nodes.new("ShaderNodeNormalMap")
        cells.inputs["Scale"].default_value = 2600
        bump.space, bump.inputs["Strength"].default_value = "OBJECT", 0.09 if metal else 0.0
        t.links.new(where.outputs["Object"], cells.inputs["Vector"])
        t.links.new(cells.outputs["Color"], bump.inputs["Color"])
        if metal:
            shade = t.nodes.new("ShaderNodeHueSaturation")
            shade.inputs["Color"].default_value = light(color)
            size = t.nodes.new("ShaderNodeMapRange")
            size.inputs["To Min"].default_value, size.inputs["To Max"].default_value = 0.6, 1.5
            t.links.new(cells.outputs["Color"], size.inputs["Value"])
            t.links.new(size.outputs[0], shade.inputs["Value"])
            t.links.new(shade.outputs[0], b.inputs["Base Color"])
        return
    c, r, k, coat = paint.get(name, ("#1a1a1b", 0.5, 0, 0))
    put(Base_Color=light(c), Roughness=r, Metallic=k, Coat_Weight=coat, Coat_Roughness=0.03)
    if name in ("led", "red"):
        put(Emission_Color=light("#e8f1ff" if name == "led" else "#ff1810"), Emission_Strength=9 if name == "led" else 0.8)
    if name in ("tire", "seat", "dash", "rubber", "trim"):
        # nothing that's molded or worn is perfectly even
        where, noise, size, bump = (t.nodes.new("ShaderNode" + n) for n in ("TexCoord", "TexNoise", "MapRange", "Bump"))
        noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 38, 9
        size.inputs["To Min"].default_value, size.inputs["To Max"].default_value = max(0.1, r - 0.14), min(1, r + 0.14)
        bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.12, 0.0006
        t.links.new(where.outputs["Object"], noise.inputs["Vector"])
        t.links.new(noise.outputs[0], size.inputs["Value"])
        t.links.new(size.outputs[0], b.inputs["Roughness"])
        t.links.new(noise.outputs[0], bump.inputs["Height"])
        t.links.new(bump.outputs[0], b.inputs["Normal"])


# ---- the car, with a wheel on every corner ----
def load(file):
    had = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=file)
    new = set(bpy.data.objects) - had
    holder = bpy.data.objects.new("holder", None)
    scene.collection.objects.link(holder)
    for o in new:
        if o.parent is None:
            o.parent = holder
    return holder


number = lambda key: float(re.search(key + r": ([\d.]+)", mine).group(1))
axles = [float(v) for v in re.search(r"axles: \[([^\]]+)\]", mine).group(1).split(",")]
small = re.search(r"front: \{ hub: ([\d.]+), size: ([\d.]+)", mine)
wheel = re.search(r"wheels: \[\s*\{[^}]*file: '([\w-]+)'", mine).group(1)
load(os.path.join(folder, car + ".glb"))
for x in axles:
    for side in (1, -1):
        w, front = load(os.path.join(folder, wheel + ".glb")), small and x > 0
        w.location = flip(x, float(small[1]) if front else number("hub"), number("out") * side)
        w.scale = (float(small[2]),) * 3 if front else (1, 1, 1)
        w.rotation_euler = (0, 0, 0 if side > 0 else math.pi)
for m in bpy.data.materials:
    dress(m)


# ---- the shop ----
def picture(name):
    i = bpy.data.images.load(os.path.join(WEB, "public", name))
    i.colorspace_settings.name = "Non-Color"
    a = np.empty(i.size[0] * i.size[1] * 4, np.float32)
    i.pixels.foreach_get(a)
    return a.reshape(i.size[1], i.size[0], 4), i


a, _ = picture("room.jpg")
# back from the squeezed jpg to real light
c = np.clip(a[:, :, :3], 0, 1) ** 2.2
a[:, :, :3] = c / (1.004 - c) * DIM
room = bpy.data.images.new("room", a.shape[1], a.shape[0], float_buffer=True, alpha=False)
room.colorspace_settings.name = "Linear Rec.709"
room.pixels.foreach_set(a.ravel())
room.update()
# walls: a dome around the spot the photo was taken from
N, M = 256, 96
spots, faces, uvs = [], [], []
for j in range(M + 1):
    for i in range(N + 1):
        up, round_ = -0.16 + (math.pi / 2 + 0.16) * j / M, 2 * math.pi * i / N - math.pi
        d = (math.cos(up) * math.cos(round_), math.sin(up), math.cos(up) * math.sin(round_))
        spots.append(flip(d[0] * WALL, d[1] * WALL + EYE, d[2] * WALL))
        uvs.append((round_ / (2 * math.pi) + TURN / (2 * math.pi), up / math.pi + 0.5))
for j in range(M):
    for i in range(N):
        k = j * (N + 1) + i
        faces.append((k, k + 1, k + N + 2, k + N + 1))
mesh = bpy.data.meshes.new("walls")
mesh.from_pydata(spots, [], faces)
layer = mesh.uv_layers.new()
for l in mesh.loops:
    layer.data[l.index].uv = uvs[l.vertex_index]
m = bpy.data.materials.new("walls_")
m.use_nodes = True
t = m.node_tree
t.nodes.clear()
end, glow, tex = (t.nodes.new("ShaderNode" + n) for n in ("OutputMaterial", "Emission", "TexImage"))
tex.image = room
t.links.new(tex.outputs[0], glow.inputs[0])
t.links.new(glow.outputs[0], end.inputs[0])
mesh.materials.append(m)
scene.collection.objects.link(bpy.data.objects.new("walls", mesh))
# the floor: sealed concrete, shinier where it's worn
bpy.ops.mesh.primitive_plane_add(size=22)
m = bpy.data.materials.new("floor_")
m.use_nodes = True
t = m.node_tree
b = t.nodes["Principled BSDF"]
where, scale, tex, size, tone, big, bump = (t.nodes.new("ShaderNode" + n) for n in ("TexCoord", "Mapping", "TexImage", "MapRange", "MapRange", "TexNoise", "Bump"))
tex.image = picture("floor.jpg")[1]
scale.inputs["Scale"].default_value = (0.42, 0.42, 0.42)
size.inputs["To Min"].default_value, size.inputs["To Max"].default_value = 0.16, 0.5
tone.inputs["To Min"].default_value, tone.inputs["To Max"].default_value = 0.10, 0.17
big.inputs["Scale"].default_value = 0.8
bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.10, 0.001
for p, q in ((where.outputs["Object"], scale.inputs[0]), (scale.outputs[0], tex.inputs[0]), (tex.outputs[0], size.inputs["Value"]), (tex.outputs[0], tone.inputs["Value"]), (size.outputs[0], b.inputs["Roughness"]), (tone.outputs[0], b.inputs["Base Color"]), (tex.outputs[0], bump.inputs["Height"]), (bump.outputs[0], b.inputs["Normal"])):
    t.links.new(p, q)
bpy.context.object.data.materials.append(m)
for x, z, l, w, power in LAMPS:
    lamp = bpy.data.lights.new("lamp", "AREA")
    lamp.shape, lamp.size, lamp.size_y, lamp.color = "RECTANGLE", l * 2, w * 2, (0.95, 0.97, 1)
    # watts for a panel of this size and brightness
    lamp.energy = power * math.pi * l * w * 4
    o = bpy.data.objects.new("lamp", lamp)
    o.location = flip(x, HIGH, z)
    scene.collection.objects.link(o)

# ---- the camera ----
x, y, z, far, yaw, pitch, lens = VIEW
lookat = bpy.data.objects.new("look", None)
lookat.location = flip(x, y, z)
scene.collection.objects.link(lookat)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.location = flip(x + math.sin(yaw) * math.cos(pitch) * far, max(0.15, y + math.sin(pitch) * far), z + math.cos(yaw) * math.cos(pitch) * far)
cam.data.lens = lens
hold = cam.constraints.new("TRACK_TO")
hold.target = lookat
cam.data.dof.use_dof, cam.data.dof.aperture_fstop, cam.data.dof.focus_distance = True, 2.8, far - 1.3
scene.collection.objects.link(cam)
scene.camera = cam

r, cy = scene.render, scene.cycles
r.engine, cy.samples, cy.use_denoising, cy.adaptive_threshold = "CYCLES", samples, True, 0.02
cy.max_bounces, cy.transparent_max_bounces, cy.sample_clamp_indirect = 10, 24, 8
r.resolution_x, r.resolution_y, r.filepath = wide, round(wide * 9 / 16), os.path.abspath(out)
scene.view_settings.view_transform, scene.view_settings.look, scene.view_settings.exposure = "AgX", "AgX - Medium High Contrast", float(os.environ.get("LIGHT", "0.6"))
start = time.time()
bpy.ops.render.render(write_still=True)
print("DONE in", round(time.time() - start), "seconds")
