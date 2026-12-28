# the shop and the paint, shared by the pictures and the film. everything reads the site's own files, so both always match
import math
import os
import re

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "../../web")
DIM, EYE, WALL, TURN, HIGH = 0.44, 1.65, 11, 2.5, 3.3
LAMPS = [(0.1, 1.55, 2.7, 0.16, 15), (0.1, -1.55, 2.7, 0.16, 15), (3.6, 0, 0.16, 1.5, 9), (-3.4, 0, 0.16, 1.5, 7)]
BODY = {"paint", "hood", "roof", "wing", "mirrors", "sills", "stripe_"}
CLEAR = {"glass", "cover", "beam"}
# the page's space has y up, blender's has z up
flip = lambda x, y, z: (x, -z, y)
light = lambda h: tuple((int(h[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)) + (1,)


# one car's entry in the site's list, and every part's paint for it
class Car:
    def __init__(self, id_, color=None):
        text = open(os.path.join(WEB, "src/catalog.ts")).read()
        spot = re.compile(r"(\w+): \['(#[0-9a-f]{6})', ([\d.]+), ([\d.]+)(?:, ([\d.]+))?\]")
        mine = text[text.index(f"id: '{id_}'"):]
        self.entry = mine = mine[:mine.index("from: [")]
        self.paint = {}
        for part in (text[:text.index("export const CARS")], mine[:mine.index("colors:")]):
            for n, c, r, m, k in spot.findall(part):
                self.paint[n] = (c, float(r), float(m), float(k or 0))
        first = re.search(r"colors: \[\s*\{[^}]*name: '([^']+)', color: '(#[0-9a-f]{6})', finish: '(\w+)'", mine)
        self.color, self.metal, self.name = color or first[2], first[3] == "metallic", first[1]
        wheel = mine[mine.index("wheels:"):]
        for n in ("rim", "lip"):
            m = re.search(n + r": \['(#[0-9a-f]{6})', ([\d.]+), ([\d.]+)", wheel)
            if m:
                self.paint[n] = (m[1], float(m[2]), float(m[3]), 1 if n == "rim" else 0)
        # a car without a black of its own gets the site's
        black = r"\['(#[0-9a-f]{6})', ([\d.]+), ([\d.]+)(?:, ([\d.]+))?"
        self.black = re.search("black: " + black, mine) or re.search(r"const BLACK[^=]*= " + black, text)
        self.file, self.wheel = re.search(r"file: '([\w-]+)'", mine)[1], re.search(r"wheels: \[\s*\{[^}]*file: '([\w-]+)'", mine)[1]
        self.axles = [float(v) for v in re.search(r"axles: \[([^\]]+)\]", mine)[1].split(",")]
        small = re.search(r"front: \{ hub: ([\d.]+), size: ([\d.]+)", mine)
        self.small = (float(small[1]), float(small[2])) if small else None
        spare = re.search(r"spare: \[([^\]]+)\]", mine)
        self.spare = [float(v) for v in spare[1].split(",")] if spare else None
        num = lambda key: float(re.search(r"\b" + key + r": ([\d.]+)", mine)[1])
        self.hub, self.out, self.plate = num("hub"), num("out"), re.search(r"plate: '([^']+)'", mine)[1]
        # trims that start out black. a car that doesn't say starts with all of them black, like on the page
        starts, trims = re.search(r"start: \[([^\]]*)\]", mine), re.findall(r"\{ id: '(\w+)', name: '[^']+', parts: \[([^\]]+)\]", mine)
        on = re.findall(r"'(\w+)'", starts[1]) if starts else [t_ for t_, _ in trims]
        parts = {t_: re.findall(r"'(\w+)'", ps) for t_, ps in trims}
        self.dark = {p for t_ in on for p in parts[t_]}
        self.same = {p for ps in parts.values() for p in ps} - self.dark


def new(t, *names):
    return [t.nodes.new("ShaderNode" + n) for n in names]


def dress(m, car):
    name, color, metal, paint = m.name.split(".")[0].split(":")[-1], car.color, car.metal, car.paint
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    end, b = t.nodes.new("ShaderNodeOutputMaterial"), t.nodes.new("ShaderNodeBsdfPrincipled")
    t.links.new(b.outputs[0], end.inputs[0])
    put = lambda **k: [b.inputs[n.replace("_", " ")].__setattr__("default_value", v) for n, v in k.items()]
    if name in CLEAR:
        # thin glass: see through it, with a real reflection on top
        clear, shine, mix, edge = (t.nodes.new("ShaderNode" + n) for n in ("BsdfTransparent", "BsdfGlossy", "MixShader", "Fresnel"))
        clear.inputs[0].default_value = (0.60, 0.63, 0.64, 1) if name == "glass" else (0.96, 0.97, 0.98, 1)
        shine.inputs["Roughness"].default_value = 0.0
        # the inner side of a thin pane reflects as little as the outer one, not like the inside of a solid block
        side, pick = t.nodes.new("ShaderNodeNewGeometry"), t.nodes.new("ShaderNodeMapRange")
        pick.inputs["To Min"].default_value, pick.inputs["To Max"].default_value = 1.52, 1 / 1.52
        t.links.new(side.outputs["Backfacing"], pick.inputs["Value"])
        t.links.new(pick.outputs[0], edge.inputs[0])
        for a, z in ((edge.outputs[0], mix.inputs[0]), (clear.outputs[0], mix.inputs[1]), (shine.outputs[0], mix.inputs[2]), (mix.outputs[0], end.inputs[0])):
            t.links.new(a, z)
        return
    if name in car.dark:
        paint = {**paint, name: (car.black[1], float(car.black[2]), float(car.black[3]), float(car.black[4] or 0))}
    elif name in BODY or name in car.same or name not in paint:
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
    if name in ("led", "lamp", "red", "deep"):
        put(Emission_Color=light("#e8f1ff" if name in ("led", "lamp") else "#ff1810"), Emission_Strength={"led": 24, "lamp": 5}.get(name, 0.22))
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


def picture(name):
    i = bpy.data.images.load(os.path.join(WEB, "public", name))
    i.colorspace_settings.name = "Non-Color"
    a = np.empty(i.size[0] * i.size[1] * 4, np.float32)
    i.pixels.foreach_get(a)
    return a.reshape(i.size[1], i.size[0], 4), i


# builds the walls, the floor and the lamps. hands back what the film needs to dim them
def shop(scene):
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
    tone.inputs["To Min"].default_value, tone.inputs["To Max"].default_value = 0.045, 0.085
    big.inputs["Scale"].default_value = 0.8
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.10, 0.001
    for p, q in ((where.outputs["Object"], scale.inputs[0]), (scale.outputs[0], tex.inputs[0]), (tex.outputs[0], size.inputs["Value"]), (tex.outputs[0], tone.inputs["Value"]), (size.outputs[0], b.inputs["Roughness"]), (tone.outputs[0], b.inputs["Base Color"]), (tex.outputs[0], bump.inputs["Height"]), (bump.outputs[0], b.inputs["Normal"])):
        t.links.new(p, q)
    bpy.context.object.data.materials.append(m)
    bpy.context.object.name = "floor"
    panels = []
    for x, z, l, w, power in LAMPS:
        lamp = bpy.data.lights.new("lamp", "AREA")
        # the two across the ends are wider and weaker here, or they draw one hard white stripe down the hood
        broad = 3.2 if l < 1 else 1
        lamp.shape, lamp.size, lamp.size_y, lamp.color = "RECTANGLE", l * 2 * broad, w * 2, (0.95, 0.97, 1)
        # watts for a panel of this size and brightness
        lamp.energy = power * math.pi * l * w * 4
        o = bpy.data.objects.new("lamp", lamp)
        o.location = flip(x, HIGH, z)
        scene.collection.objects.link(o)
        panels.append((lamp, lamp.energy))
    return glow, panels


# loads one carved file under a holder of its own
def load(scene, file):
    had = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=file)
    holder = bpy.data.objects.new("holder", None)
    scene.collection.objects.link(holder)
    new_ = [o for o in bpy.data.objects if o not in had and o is not holder]
    for o in new_:
        if o.parent is None:
            o.parent = holder
    return holder, [o for o in new_ if o.type == "MESH"]


# the word on the plates, as real letters
def plates(scene, meshes, word, holder=None):
    ink = bpy.data.materials.new("ink_")
    ink.use_nodes = True
    ink.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.012, 0.03, 0.12, 1)
    made = []
    for o in meshes:
        # a file can hold the whole car as one mesh, so only the faces painted as the plate count
        mine = {i for i, m in enumerate(o.data.materials) if m and re.search(r"\bplate\b", m.name)}
        ids = sorted({v for f in o.data.polygons if f.material_index in mine for v in f.vertices}) if mine else []
        if not ids:
            continue
        at = np.array([o.matrix_world @ o.data.vertices[i].co for i in ids])
        for side in (1, -1):
            p = at[at[:, 0] * side > 0]
            if not len(p):
                continue
            low, high = p.min(0), p.max(0)
            c = bpy.data.curves.new("word", "FONT")
            c.body, c.align_x, c.align_y, c.extrude = word, "CENTER", "CENTER", 0.0006
            font = "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"
            if os.path.exists(font):
                c.font = bpy.data.fonts.load(font, check_existing=True)
            c.size = (high[2] - low[2]) * 0.85
            t = bpy.data.objects.new("word", c)
            t.data.materials.append(ink)
            scene.collection.objects.link(t)
            # long words get smaller until they fit
            bpy.context.view_layer.update()
            c.size *= min(1, (high[1] - low[1]) * 0.86 / max(t.dimensions.x, 1e-6))
            t.location = ((high[0] if side > 0 else low[0]) + 0.0012 * side, (low[1] + high[1]) / 2, (low[2] + high[2]) / 2 - 0.006)
            t.rotation_euler = (math.pi / 2, 0, math.pi / 2 * side)
            if holder:
                t.parent = holder
            made.append(t)
    return made


def settings(scene, wide, samples, exposure):
    r, cy = scene.render, scene.cycles
    r.engine, cy.samples, cy.use_denoising, cy.adaptive_threshold = "CYCLES", samples, True, 0.02
    cy.max_bounces, cy.transparent_max_bounces, cy.sample_clamp_indirect = 8, 24, 6
    r.resolution_x, r.resolution_y, r.use_persistent_data = wide, round(wide * 9 / 16), True
    scene.view_settings.view_transform, scene.view_settings.look, scene.view_settings.exposure = "AgX", "AgX - Medium High Contrast", exposure
