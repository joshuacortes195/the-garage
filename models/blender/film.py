# the way in, ray traced. it follows the page's own film frame by frame, from what web/scripts/moves.mjs wrote down:
# blender -b -P models/blender/film.py -- <moves.json> <folder with the carved files> <folder for the frames> [samples] [width] [first] [last] [step]
# frames that already exist are skipped, so it can be stopped and picked up again
import json
import math
import os
import random
import sys
import time

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shop import Car, dress, flip, load, new, plates, settings, shop

moves, folder, out, *more = sys.argv[sys.argv.index("--") + 1:]
film = json.load(open(moves))
frames, names, still = film["frames"], film["names"], film["still"]
samples, wide, first, last, step = [int(v) for v in more] + [32, 1600, 0, len(frames) - 1, 1][len(more):]
# seconds of the hard cuts, the same as in web/src/drive.ts
PIPES, BAY, PISTONS = 2.1, 3.4, 5.2
bpy.ops.wm.read_factory_settings(use_empty=True)
scene, car = bpy.context.scene, Car("turbos")
scene.render.fps = film["rate"]
UP = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
# the page writes its matrices column by column
turn = lambda m: UP @ Matrix([m[0:4], m[4:8], m[8:12], m[12:16]]).transposed() @ UP.inverted()

# ---- everything that shows up, one object per part ----
mesh = {}
for file in {n.split("|")[0] for n in names}:
    got = load(scene, os.path.join(folder, file + ".glb"))[1]
    bpy.context.view_layer.update()
    for o in got:
        # the files keep their size on the object. the page bakes it into the shape, so this does too
        o.data.transform(o.matrix_world)
        kind = o.data.materials[0].name.split(".")[0].split(":")[-1]
        o.data.materials[0].name = f"{file}/{kind}"
        mesh[file, kind] = o.data
        o.hide_render = o.hide_viewport = True
cut_nodes, disc_nodes = [], []
for (file, kind), data in mesh.items():
    m = data.materials[0]
    m.name = kind
    dress(m, car)
    m.name = f"{file}/{kind}"
    t = m.node_tree
    end = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL")
    if kind == "disc":
        # hot iron: bright orange out where the pads grab, dull red toward the middle
        where, far, ramp, glow, mix = new(t, "TexCoord", "VectorMath", "ValToRGB", "Emission", "AddShader")
        flat = new(t, "VectorMath")[0]
        flat.operation, flat.inputs[1].default_value = "MULTIPLY", (1, 0, 1)
        far.operation = "LENGTH"
        size = new(t, "MapRange")[0]
        size.inputs["From Min"].default_value, size.inputs["From Max"].default_value = 0.09, 0.205
        c = ramp.color_ramp
        c.elements[0].color, c.elements[1].color = (0.10, 0.002, 0.0, 1), (1.0, 0.30, 0.05, 1)
        mid = c.elements.new(0.45)
        mid.color = (0.80, 0.075, 0.006, 1)
        was = end.inputs[0].links[0].from_socket
        for a, b in ((where.outputs["Object"], flat.inputs[0]), (flat.outputs[0], far.inputs[0]), (far.outputs["Value"], size.inputs[0]), (size.outputs[0], ramp.inputs[0]), (ramp.outputs[0], glow.inputs[0]), (was, mix.inputs[0]), (glow.outputs[0], mix.inputs[1]), (mix.outputs[0], end.inputs[0])):
            t.links.new(a, b)
        disc_nodes.append(glow.inputs[1])
    if file == "turbos":
        # the lid comes off for the engine: high up and behind the back window, the car turns see through
        geo, split, high, back, both, on, clear, mix = new(t, "NewGeometry", "SeparateXYZ", "Math", "Math", "Math", "Math", "BsdfTransparent", "MixShader")
        high.operation, high.inputs[1].default_value = "GREATER_THAN", 0.7
        back.operation, back.inputs[1].default_value = "LESS_THAN", -1.42
        both.operation = on.operation = "MULTIPLY"
        was = end.inputs[0].links[0].from_socket
        for a, b in ((geo.outputs["Position"], split.inputs[0]), (split.outputs["Z"], high.inputs[0]), (split.outputs["X"], back.inputs[0]), (high.outputs[0], both.inputs[0]), (back.outputs[0], both.inputs[1]), (both.outputs[0], on.inputs[0]), (on.outputs[0], mix.inputs[0]), (was, mix.inputs[1]), (clear.outputs[0], mix.inputs[2]), (mix.outputs[0], end.inputs[0])):
            t.links.new(a, b)
        cut_nodes.append(on.inputs[1])


def key(o, matrix, f):
    o.matrix_world = matrix
    for p in ("location", "rotation_quaternion", "scale"):
        o.keyframe_insert(p, frame=f)


things = []
for i, name in enumerate(names):
    file, kind, _ = name.split("|")
    o = bpy.data.objects.new(name, mesh[file, kind])
    o.rotation_mode = "QUATERNION"
    scene.collection.objects.link(o)
    # light that only grazes the big flat triangles would leave a torn edge, this smooths it over
    o.cycles.shadow_terminator_offset, o.cycles.shadow_terminator_geometry_offset = 0.25, 0.3
    things.append(o)
    last_q = None
    if still[i]:
        o.matrix_world = turn(still[i])
        continue
    for f, frame in enumerate(frames):
        if frame["parts"][i]:
            key(o, turn(frame["parts"][i]), f)
body = [o for o, n in zip(things, names) if n.startswith("turbos|plate")]
scene.frame_set(0)
bpy.context.view_layer.update()
words = plates(scene, body, "THE GARAGE")

# ---- fire: soft balls that only glow where they're thick ----
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=1)
ball = bpy.context.object
bpy.ops.object.shade_smooth()
ball.hide_render = True


def flame(name, tail=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    # rough it up so it licks around like fire and never reads as a ball
    rough, lump, bite = new(t, "TexCoord", "TexNoise", "Math")
    lump.inputs["Scale"].default_value, lump.inputs["Detail"].default_value = 2.2, 5
    lump.noise_dimensions = "4D"
    bite.operation = "MULTIPLY_ADD"
    bite.inputs[1].default_value, bite.inputs[2].default_value = 3.2, -1.0
    bite.use_clamp = True
    t.links.new(rough.outputs["Object"], lump.inputs["Vector"])
    t.links.new(lump.outputs[0], bite.inputs[0])
    end, layer, power, tone, glow, clear, mix = new(t, "OutputMaterial", "LayerWeight", "Math", "ValToRGB", "Emission", "BsdfTransparent", "AddShader")
    layer.inputs[0].default_value = 0.5
    inside = new(t, "Math")[0]
    inside.operation, inside.inputs[0].default_value = "SUBTRACT", 1
    power.operation, power.inputs[1].default_value = "POWER", 2.2
    thick = new(t, "Math")[0]
    thick.operation = "MULTIPLY"
    if tail:
        # out of a pipe it burns hard at the mouth and thins out to nothing at the tip
        along, place, fade, both = new(t, "SeparateXYZ", "MapRange", "Math", "Math")
        place.inputs["From Min"].default_value, place.inputs["From Max"].default_value = -0.95, 0.7
        fade.operation, fade.inputs[1].default_value = "POWER", 1.8
        both.operation = "MULTIPLY"
        for a, b in ((rough.outputs["Object"], along.inputs[0]), (along.outputs["X"], place.inputs["Value"]), (place.outputs[0], fade.inputs[0]), (fade.outputs[0], both.inputs[0]), (bite.outputs[0], both.inputs[1])):
            t.links.new(a, b)
        bite = both
    t.links.new(bite.outputs[0], thick.inputs[1])
    tone.color_ramp.elements[0].color, tone.color_ramp.elements[1].color = (0, 0, 0, 1), (1.0, 0.62, 0.26, 1)
    tone.color_ramp.elements.new(0.4).color = (0.9, 0.13, 0.012, 1)
    for a, b in ((layer.outputs["Facing"], inside.inputs[1]), (inside.outputs[0], power.inputs[0]), (power.outputs[0], thick.inputs[0]), (thick.outputs[0], tone.inputs[0]), (tone.outputs[0], glow.inputs[0]), (glow.outputs[0], mix.inputs[0]), (clear.outputs[0], mix.inputs[1]), (mix.outputs[0], end.inputs[0])):
        t.links.new(a, b)
    o = bpy.data.objects.new(name, ball.data.copy())
    o.data.materials.clear()
    o.data.materials.append(m)
    o.visible_shadow = False
    scene.collection.objects.link(o)
    return o, glow.inputs[1], lump.inputs["W"]


puffs, fires = [flame(f"puff{i}", True) for i in range(2)], [flame(f"fire{i}") for i in range(6)]

# ---- sparks off the brake: they fly off the disc, fall and cool ----
random.seed(4)
hot = bpy.data.materials.new("spark_")
hot.use_nodes = True
b = hot.node_tree.nodes["Principled BSDF"]
b.inputs["Emission Color"].default_value, b.inputs["Emission Strength"].default_value = (1.0, 0.30, 0.06, 1), 60
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.0011)
bit = bpy.context.object
bit.data.materials.append(hot)
bit.hide_render = True
hub = Vector((car.axles[0], 0.343, 0.80))
sparks = []
for _ in range(90):
    o = bpy.data.objects.new("spark", bit.data)
    scene.collection.objects.link(o)
    sparks.append(o)
    a, b, c, d = (random.random() for _ in range(4))
    life, wait = 0.35 + a * 0.5, 0.5 * c
    for f in range(round(PIPES * film["rate"]) + 1):
        clock = f / film["rate"] + b * 7
        t = clock % (life + wait)
        ang = (d + int(clock / (life + wait)) * 0.37) * 6.283
        p = hub + Vector((math.cos(ang) * 0.19, math.sin(ang) * 0.19, 0)) + Vector((-math.sin(ang) * 1.5, math.cos(ang) * 1.5 + 0.3, 0.35 + c * 0.9)) * t * (0.6 + b)
        p.y = max(p.y - 3.2 * t * t, 0.004)
        o.location = flip(*p)
        o.scale = (max(0.0, 1 - t / life) ** 0.5 if t < life else 0,) * 3
        o.keyframe_insert("location", frame=f)
        o.keyframe_insert("scale", frame=f)

# ---- light ----
wall_glow, panels = shop(scene)
# the camera sees darker walls than the car does, the way the page does it
t = next(m for m in bpy.data.materials if m.name == "walls_").node_tree
path, pick = new(t, "LightPath", "Mix")
pick.data_type = "FLOAT"
t.links.new(path.outputs["Is Camera Ray"], pick.inputs["Factor"])
t.links.new(pick.outputs[0], wall_glow.inputs[1])


def lamp(size, color):
    l = bpy.data.lights.new("spot", "POINT")
    l.color, l.shadow_soft_size = color, size
    o = bpy.data.objects.new("spot", l)
    scene.collection.objects.link(o)
    return o


glow_, spark_, cabin_ = lamp(0.05, (1, 0.10, 0.012)), lamp(0.03, (1, 0.25, 0.045)), lamp(0.12, (1, 0.88, 0.72))

# ---- the camera ----
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.rotation_mode = "QUATERNION"
scene.collection.objects.link(cam)
scene.camera = cam
cam.data.sensor_fit, cam.data.clip_start = "VERTICAL", 0.01
# blender's camera looks down its own z like the page's, only the world is turned
view = lambda m: UP @ Matrix([m[0:4], m[4:8], m[8:12], m[12:16]]).transposed()
cuts = [math.ceil(s * film["rate"] - 1e-6) for s in (PIPES, BAY, PISTONS)]
for f, frame in enumerate(frames):
    if f in cuts:
        # a hard cut. the frame before it gets an end of its own, or it would smear toward the next shot
        a, b_ = view(frames[f - 2]["cam"]), view(frames[f - 1]["cam"])
        key(cam, Matrix.Translation(b_.translation - a.translation) @ b_, f - 0.02)
    key(cam, view(frame["cam"]), f)
    cam.data.angle = math.radians(frame["fov"])
    cam.data.keyframe_insert("lens", frame=f)
for a in bpy.data.actions:
    for c in a.fcurves:
        for k in c.keyframe_points:
            k.interpolation = "LINEAR"
        if "rotation" in c.data_path:
            c.update()

settings(scene, wide, samples, float(os.environ.get("LIGHT", "0.7")))
r = scene.render
r.use_motion_blur, r.motion_blur_shutter, r.motion_blur_position = True, 0.5, "START"
r.image_settings.file_format = "PNG"
# a glow around what's really bright, and dark corners, the way a lens does it
scene.use_nodes = True
t = scene.node_tree
t.nodes.clear()
src, glare, end = t.nodes.new("CompositorNodeRLayers"), t.nodes.new("CompositorNodeGlare"), t.nodes.new("CompositorNodeComposite")
glare.glare_type, glare.quality = "BLOOM", "HIGH"
for n, v in (("Threshold", 1.6), ("Strength", 0.35), ("Size", 0.6)):
    if n in glare.inputs:
        glare.inputs[n].default_value = v
t.links.new(src.outputs[0], glare.inputs[0])
t.links.new(glare.outputs[0], end.inputs[0])

os.makedirs(out, exist_ok=True)
for f in range(first, last + 1, step):
    r.filepath = os.path.join(os.path.abspath(out), f"{f:04d}.png")
    if os.path.exists(r.filepath):
        continue
    start, frame = time.time(), frames[f]
    scene.frame_set(f)
    for o, seen in zip(things, frame["parts"]):
        o.hide_render = not seen
    for o in words:
        o.hide_render = bool(frame["cut"]) and o.location.x < 0
    for s in cut_nodes:
        s.default_value = 1 if frame["cut"] else 0
    for s in disc_nodes:
        s.default_value = 1.8 * frame["disc"]
    for got, made, power in ((frame["puffs"], puffs, 3.5), (frame["fires"], fires, 9)):
        for (m, heat), (o, s, w) in zip(got, made):
            o.matrix_world, o.hide_render, s.default_value = turn(m), heat < 0.01, power * heat
            w.default_value = frame["t"] * 9
    # nothing under the engine but the dark
    bpy.data.objects["floor"].hide_render = bool(frame["cut"])
    for o in sparks:
        o.hide_render = frame["t"] >= PIPES
    for (x, y, z, v), o in ((frame["glow"], glow_), (frame["spark"], spark_), (frame["cabin"], cabin_)):
        o.location, o.data.energy = flip(x, y, z), v * 4 * math.pi
    pick.inputs["A"].default_value, pick.inputs["B"].default_value = frame["lit"], frame["walls"] * 0.6
    for l, full in panels:
        l.energy = full * frame["lit"]
    bpy.ops.render.render(write_still=True)
    print("FRAME", f, "in", round(time.time() - start), "seconds", flush=True)
