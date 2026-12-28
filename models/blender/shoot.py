# ray traced pictures of a car in the same shop the site uses. run it with blender:
# blender -b -P models/blender/shoot.py -- <folder with the carved files> <car id> <picture, without its ending> [samples] [width]
# it takes three on its own: the front, the back, and up close at a front corner. VIEWS changes that. it holds one or more cameras, split by a slash: what it looks at, how far, turned, tilted, lens
import math
import os
import sys
import time

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shop import Car, dress, flip, load, plates, settings, shop

folder, id_, out, *more = sys.argv[sys.argv.index("--") + 1:]
samples, wide = int(more[0]) if more else 64, int(more[1]) if len(more) > 1 else 1600
bpy.ops.wm.read_factory_settings(use_empty=True)
scene, car = bpy.context.scene, Car(id_, os.environ.get("COLOR"))
_, body = load(scene, os.path.join(folder, car.file + ".glb"))
for x in car.axles:
    for side in (1, -1):
        w, _ = load(scene, os.path.join(folder, car.wheel + ".glb"))
        front = car.small if x > 0 else None
        w.location = flip(x, front[0] if front else car.hub, car.out * side)
        w.scale = (front[1],) * 3 if front else (1, 1, 1)
        w.rotation_euler = (0, 0, 0 if side > 0 else math.pi)
if car.spare:
    # the spare hangs on the back door, facing out
    w, _ = load(scene, os.path.join(folder, car.wheel + ".glb"))
    w.location, w.rotation_euler = flip(*car.spare), (0, 0, -math.pi / 2)
for m in bpy.data.materials:
    dress(m, car)
bpy.context.view_layer.update()
plates(scene, body, car.plate)
shop(scene)
settings(scene, wide, samples, float(os.environ.get("LIGHT", "0.85")))
# keeps strong paint strong. the film doesn't need it, it's mostly dark
scene.view_settings.look = "AgX - Punchy"

# how big it is decides how far back to stand
spots = [o.matrix_world @ Vector(c) for o in body for c in o.bound_box]
tall, long = max(p.z for p in spots), max(p.x for p in spots) - min(p.x for p in spots)
mid, far, up, nose = (max(p.x for p in spots) + min(p.x for p in spots)) / 2, 1.63 * long, tall * 0.46, car.axles[0]
three = f"{mid + 0.32},{up},0,{far},0.85,0.09,58/{mid - 0.32},{up},0,{far},-0.92,0.13,58/{nose + 0.35},{tall * 0.40},0.5,{far * 0.42},0.72,0.07,60"

look = bpy.data.objects.new("look", None)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
for o in (look, cam):
    scene.collection.objects.link(o)
cam.constraints.new("TRACK_TO").target = look
cam.data.dof.use_dof, cam.data.dof.aperture_fstop = True, 2.8
scene.camera = cam
for i, view in enumerate(os.environ.get("VIEWS", three).split("/")):
    x, y, z, far, yaw, pitch, cam.data.lens = map(float, view.split(","))
    look.location = flip(x, y, z)
    cam.location = flip(x + math.sin(yaw) * math.cos(pitch) * far, max(0.15, y + math.sin(pitch) * far), z + math.cos(yaw) * math.cos(pitch) * far)
    cam.data.dof.focus_distance = max(0.4, far - 1.3)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = os.path.abspath(f"{out}-{i + 1}.png")
    start = time.time()
    bpy.ops.render.render(write_still=True)
    print("DONE", i + 1, "in", round(time.time() - start), "seconds")
