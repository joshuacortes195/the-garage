# wings, splitters, bumpers and a soft top for the other cars. they use the shape of the car itself, so they always fit it.
# carve the car first, the new part gets shaded next to it. millimetres. use: python kits.py folder [names]
import importlib
import json
import struct
import sys

import numpy as np

from mesh import brick, glue, light, pair, skin, spin, write
from solid import Block, Sheet, both, cut, join, ramp, rod, rounded
from spots import KIND, view


# a spot at one fixed height, so the outline of the car down there can be stretched outward
class At:
    def __init__(self, b, y):
        self.x, self.y, self.z = b.x, np.full((1, 1, 1), float(y), np.float32), b.z


# everything on the finished car, for the light to bounce off
def finished(path, without=()):
    raw = bytearray(open(path, "rb").read())
    n = struct.unpack("<I", raw[12:16])[0]
    doc, base, out = json.loads(raw[20:20 + n]), 28 + n, {}
    for node in doc["nodes"]:
        if "mesh" not in node:
            continue
        p = doc["meshes"][node["mesh"]]["primitives"][0]
        name = doc["materials"][p["material"]]["name"]
        if name.split(":")[0] in without or name.split(":")[-1] in ("glass", "cover", "beam"):
            continue
        a = doc["accessors"][p["attributes"]["POSITION"]]
        v = view(doc, raw, base, p["attributes"]["POSITION"], 3).astype(float)
        v = (v / 32767 if a.get("normalized") else v) * node.get("scale", [1, 1, 1]) + node.get("translation", [0, 0, 0])
        t = view(doc, raw, base, p["indices"], 1).reshape(-1, 3).astype(np.int64)
        out[f"car {name} {len(out)}"] = {"pos": v * 1000, "nor": np.zeros_like(v), "tri": t}
    return out


# parts that cross the middle get carved a little past it, so the two halves meet without a gap
# a round bar through a list of spots
def bar(b, spots, r):
    f = None
    for p, q in zip(spots, spots[1:]):
        g = rod(b.x, b.y, b.z, p, q, r, flat=False)
        f = g if f is None else np.minimum(f, g)
    return f


# a solid with flat faces: every face is a direction and how far out it sits
def faceted(b, *faces, soft=3.0):
    f = None
    for (nx, ny, nz), at in faces:
        s = (nx * nx + ny * ny + nz * nz) ** 0.5
        g = (b.x * nx + b.y * ny + np.abs(b.z) * nz - at) / s
        f = g if f is None else both(f, g, soft)
    return f


def bolts(spots, axis=0, r=9.0, high=6.0):
    return glue(*[spin([(0, high), (r - 2, high), (r, high - 2), (r, 0), (r + 4, 0), (r + 4, -3)], axis=axis, at=s, sides=6) for s in spots])


# ---- mustang: the performance pack style spoiler, a wing on two posts that runs down into the fenders, with a carbon flap standing on it ----
def mustang_spoiler(car, add):
    line = lambda z: -2318 + 0.00012 * z ** 2 + 0.0000000006 * z ** 4
    b = Block((-2420, 860, -7), (-1980, 1120, 850), 2.6)
    a = np.abs(b.z)
    back, deck = line(a) - 62, car.deck(b.x, b.z)
    chord = 128 + 60 * ramp(560, 780, a)
    t = (b.x - back) / chord
    # flat over the trunk, then the ends lean down to the body
    base = 1036 - 78 * ramp(600, 815, a) ** 1.5 - 0.00001 * a ** 2
    mid = base + 16 * (0.5 - t)
    f = both((np.abs(b.y - mid) - np.interp(np.clip(t, 0, 1), [0, 0.25, 0.75, 1], [6, 9.5, 9, 3])) * 0.95, np.maximum(-t, t - 1) * chord, 5)
    f = both(f, a - 812, 8)
    # the fins at the ends reach down onto the fender
    fin = both(both(np.abs(a - 800 - 0.10 * (b.y - 980)) - 8, np.maximum(back + 6 - b.x, b.x - back - chord - 60), 6), np.maximum(b.y - base - 6, -car.body(b) - 5), 4)
    f = join(f, fin, 14)
    post = both(both(np.abs(a - 235) - 7 - 5 * ramp(980, 1020, b.y), np.maximum(back + 30 - b.x, b.x - back - 118 + 0.4 * (1030 - b.y)), 5), np.maximum(b.y - base, -car.body(b) - 4), 4)
    f = join(f, post, 8)
    add("trim", pair(skin(b, f, 26000)))
    b = Block((-2420, 960, -7), (-2200, 1110, 850), 2.0)
    a = np.abs(b.z)
    back = line(a) - 62
    base = 1036 - 78 * ramp(600, 815, a) ** 1.5 - 0.00001 * a ** 2 + 8
    tall = 14 + 34 * ramp(350, 290, a) + 8 * ramp(740, 790, a)
    f = both(both(np.abs(b.x - back - 3 + 0.30 * (b.y - base)) - 2.6, np.maximum(b.y - base - tall, base - 14 - b.y), 1.5), a - 806, 3)
    add("carbon", pair(skin(b, f, 14000)))


# ---- mustang: carbon side skirts, a blade under each door that kicks up into a small fin ahead of the back wheel ----
def mustang_skirts(car, add):
    b = Block((-985, 178, 700), (985, 400, 1010), 3.0)
    edge = car.half(b.x, np.float32(262))
    out = b.z - edge
    reach = 34 + 12 * ramp(200, -600, b.x) - 26 * ramp(880, 975, b.x)
    top = 214 + 0.05 * out
    f = both(both(np.abs(b.y - top) - 6.5, np.maximum(out - reach, -70 - out), 5), np.abs(b.x) - 968, 14)
    # the inside edge climbs the rocker, with a channel in between
    wall = both(both(np.abs(car.body(b) - 5) - 4, np.maximum(b.y - 262, 208 - b.y), 3), np.abs(b.x) - 960, 6)
    f = join(f, wall, 10)
    lip = both(both(np.abs(out - reach + 4) - 3.5, np.maximum(b.y - top - 9, top - 7 - b.y), 2), np.abs(b.x) - 940, 8)
    f = join(f, lip, 4)
    fin = both(both(np.abs(out - reach + 7) - 4, np.maximum(b.x + 720 + 0.9 * (b.y - 214), -952 - b.x), 6), np.maximum(208 - b.y, b.y - 332 - 0.12 * (b.x + 900)), 8)
    f = join(f, fin, 8)
    add("carbon", pair(skin(b, f, 40000)))


# ---- corvette: the high wing. four posts, a blade that dips in the middle, and a plate on each end ----
def c8_wing(car, add):
    line = lambda a: -2098 + 74 * (a / 900) ** 2
    height = lambda a: 1112 - 26 * ramp(330, 0, a) + 24 * (a / 900) ** 2
    b = Block((-2160, 1040, -7), (-1780, 1190, 945), 2.6)
    a = np.abs(b.z)
    back, chord = line(a), 196 - 20 * (a / 900) ** 2
    t = (b.x - back) / chord
    mid = height(a) + 30 * (1 - np.clip(t, 0, 1)) ** 1.5 - 8
    thick = 1.8 + 24 * np.sqrt(np.clip(1 - t, 0, 1) * 0 + np.clip(1 - t, 0, 1)) * np.clip(t, 0, 1) ** 0.6 * 0.62
    f = both(both((np.abs(b.y - mid) - thick) * 0.92, np.maximum(-t, t - 1) * chord, 3), a - 905, 2)
    lip = both(both(np.abs(b.x - back - 2) - 2.4, np.maximum(b.y - mid - 13, mid - 8 - b.y), 1), a - 900, 2)
    add("wing", pair(skin(b, np.minimum(f, lip), 24000)))
    s = Sheet((-2200, 960), (-1780, 1240), 2.0)
    plate = s.outline(rounded([(-1838, 1128), (-1866, 1172), (-2052, 1200), (-2070, 1178), (-2024, 1034), (-1994, 1018), (-1950, 1056)], [14, 20, 12, 12, 20, 16, 60]))
    b = Block((-2090, 1005, 895), (-1820, 1212, 935), 1.9)
    f = both(car_look(s, b, plate), np.abs(b.z - 912 - 0.05 * (b.y - 1120)) - 5, 2.5)
    add("wing", pair(skin(b, f, 7000)))
    add("chrome", pair(bolts([(-1935, 1118, 916), (-1990, 1128, 916)], axis=2, r=6, high=3)))
    b = Block((-2110, 880, 230), (-1830, 1140, 900), 3.0)
    f = None
    for z0, lean in ((298, -0.12), (800, 0.22)):
        back = line(z0)
        mid = z0 + lean * (b.y - 940)
        w = both(both(np.abs(b.z - mid) - 6 * np.sqrt(np.clip(1 - ((b.x - back - 108 - 0.25 * (b.y - 1040)) / 72) ** 2, 0.02, 1)), np.abs(b.x - back - 108 - 0.25 * (b.y - 1040)) - 68, 3), np.maximum(b.y - height(z0) - 8, -car.body(b) - 6), 3)
        foot = both(both(np.abs(car.body(b) - 3) - 5, np.abs(b.z - mid) - 16, 5), np.abs(b.x - back - 90) - 84, 10)
        w = join(w, foot, 6)
        f = w if f is None else np.minimum(f, w)
    add("wing", pair(skin(b, f, 16000)))


# reads a drawing made from the side
def car_look(s, b, field):
    from scipy import ndimage
    i = np.stack(np.broadcast_arrays((b.x - s.low[0]) / s.step, (b.y - s.low[1]) / s.step))
    return ndimage.map_coordinates(field, i, order=1, mode="nearest").astype(np.float32)


# ---- bmw m performance splitter: a thin carbon lip in the middle, and a taller piece on each side that sweeps up around the corner ----
def m3_splitter(car, add):
    b = Block((1790, 130, -7), (2345, 330, 965), 2.8)
    q = car.body(At(b, 246))
    a = np.abs(b.z)
    side = ramp(430, 520, a)
    reach = 22 + 20 * side
    base = 166 + 6 * ramp(300, 900, a)
    f = both(np.abs(b.y - base) - 5.5, np.maximum(q - reach, -q - 120), 4)
    # the side pieces: a wall that leans out and climbs toward the wheel
    climb = 26 + 74 * ramp(470, 900, a)
    lean = q - reach + 6 + 0.32 * (b.y - base)
    wing = both(both(np.abs(lean) - 4.5, np.maximum(b.y - base - climb, base - 6 - b.y), 3), 455 + 0.35 * (b.y - base) - a, 4)
    f = join(f, wing, 9)
    shelf = both(both(np.abs(b.y - base - climb + 5) - 3.5, np.maximum(lean, -q - 6), 3), 470 - a, 5)
    f = join(f, shelf, 6)
    # and stops ahead of the wheel
    f = both(f, 1806 - b.x, 4)
    f = both(f, -np.hypot(b.x - car.AXLE, b.y - car.HUB) + 372, 5)
    add("carbon", pair(skin(b, f, 52000)))


# ---- challenger widebody: a flat black chin that sticks out, with a turned up edge, a fence at each wheel and two support rods ----
def challenger_chin(car, add):
    b = Block((1880, 150, -7), (2470, 420, 1085), 3.0)
    q = car.body(At(b, 300))
    a = np.abs(b.z)
    reach = 66 + 10 * ramp(500, 850, a)
    base = 184
    f = both(np.abs(b.y - base) - 6, np.maximum(q - reach, -q - 90), 5)
    edge = both(np.abs(q - reach + 5 + 0.35 * (b.y - base)) - 4, np.maximum(b.y - base - 19, base - 6 - b.y), 3)
    f = join(f, edge, 8)
    fence = both(both(np.abs(q - 26 - 0.10 * (b.y - base)) - 5, np.maximum(b.y - 372 + 0.5 * np.clip(b.x - 1990, 0, None), base - 5 - b.y), 5), np.maximum(b.x - 2070, 880 - a), 6)
    # slots in the fence
    for k in range(5):
        fence = cut(fence, both(np.abs(b.y - 236 - 24 * k) - 4, np.abs(b.x - 1980 + 6 * k) - 26, 3), 2)
    f = join(f, fence, 8)
    f = both(f, 1925 - b.x, 4)
    add("trim", pair(skin(b, f, 44000)))
    # the rods, from the chin up to the bumper
    lo, hi = (2392, 192, 262), (2312, 436, 236)
    b = Block((2290, 180, 220), (2412, 446, 280), 1.8)
    f = rod(b.x, b.y, b.z, lo, hi, 3.6)
    ends = np.minimum(rod(b.x, b.y, b.z, lo, tuple(np.array(lo) + 0.13 * (np.array(hi) - lo)), 6.2), rod(b.x, b.y, b.z, tuple(np.array(hi) - 0.13 * (np.array(hi) - lo)), hi, 6.2))
    add("chrome", pair(skin(b, np.minimum(f, ends), 3000)))
    add("chrome", pair(bolts([(2392, 190, 262)], axis=1, r=8, high=5)))


# ---- challenger: a wicker bill, a tall smoked strip on the edge of the back spoiler ----
def challenger_wicker(car, add):
    b = Block((-2665, 1070, -7), (-2540, 1185, 800), 2.0)
    a = np.abs(b.z)
    edge = np.interp(a, [0, 200, 400, 600, 700, 780, 840], [-2638, -2634, -2622, -2603, -2590, -2578, -2569])
    top = np.interp(a, [0, 400, 700, 840], [1109, 1105, 1094, 1085])
    tall = 16 + 42 * ramp(545, 470, a)
    f = both(both(np.abs(b.x - edge - 1.5 + 0.18 * (b.y - top)) - 2.6, np.maximum(b.y - top - tall, top - 24 - b.y), 1.6), a - 770, 6)
    add("gloss", pair(skin(b, f, 14000)))
    add("chrome", pair(bolts([(-2640 + d, y, z) for z, d, y in ((60, 1, 1098), (250, 5, 1096), (440, 18, 1092), (640, 41, 1086))], axis=0, r=4, high=-4)))


# ---- 911 carrera: a fixed carbon spoiler. a painted base sweeps up off the engine lid to a black lip, with a mesh duct in its back ----
def p911_tail(car, add):
    wide = lambda y: 640 + 0.35 * (y - 800)
    lip = lambda a: -2150 + 95 * (a / 650) ** 2 + 60 * (a / 650) ** 6
    top = lambda a: 968 - 70 * (a / 650) ** 2 - 60 * (a / 650) ** 6
    b = Block((-2230, 760, -7), (-1660, 1010, 760), 3.0)
    a = np.abs(b.z)
    q = car.body(b)
    u = np.clip((-1700 - b.x) / (-1700 - lip(a)), 0, 1.3)
    start = car.deck(np.float32(-1700), b.z)
    rise = start + 4 + (top(a) - start) * (0.32 * u + 0.68 * u ** 2.6)
    # the back leans forward under the lip
    behind = lip(a) + 14 + 0.42 * np.clip(top(a) - b.y, 0, None) - b.x
    f = both(both((b.y - rise) * 0.8, behind * 0.92, 7), np.maximum(a - wide(b.y), -q - 7), 5)
    f = both(f, b.x + 1702, 4)
    duct = both(both(np.abs(b.y - top(a) + 78 - 0.00006 * a ** 2) - 21, a - 330 - 0.4 * (b.y - 880), 9), b.x + 2030, 1)
    body = cut(f, duct, 3)
    body = both(body, b.y - rise + 6, 1)
    add("paint", pair(skin(b, body, 34000)))
    # the lip: a thin black sheet over the top that runs past the edge
    sheet = both(both(np.abs(b.y - rise + 1) - 6, np.maximum(lip(a) - 14 - b.x, b.x + 1720 + 0.55 * a), 4), a - wide(b.y) - 5, 5)
    add("carbon", pair(skin(b, sheet, 26000)))
    b = Block((-2160, 850, -7), (-1990, 930, 380), 2.2)
    a = np.abs(b.z)
    behind = lip(a) + 14 + 0.42 * np.clip(top(a) - b.y, 0, None) - b.x
    net = np.minimum(np.abs(((b.y + a * 0.6) / 11) % 1 - 0.5), np.abs(((b.y - a * 0.6) / 11) % 1 - 0.5)) * 11 - 1.5
    d = both(np.abs(b.y - top(a) + 78 - 0.00006 * a ** 2) - 23, a - 332 - 0.4 * (b.y - 880), 9)
    add("trim", pair(skin(b, both(both(net, np.abs(behind + 16) - 2.5, 0.6), d, 1), 22000)))
    add("dark", pair(skin(b, both(np.abs(behind + 30) - 3, d, 1), 1500)))


# ---- raptor: a low steel bumper, all flat plates, with two rows of light bars in the middle and a pod in each wing ----
def raptor_bumper(car, add):
    # the middle box
    b = Block((2280, 420, -7), (2860, 835, 660), 4.0)
    a = np.abs(b.z)
    mid = faceted(b, ((1, 0, 0), 2805), ((1, 0.55, 0), 2805 + 0.55 * 770), ((1, -0.75, 0), 2805 - 0.75 * 560), ((0, 1, 0), 812), ((0, -1, 0), -470), ((0.55, 0, 1), 0.55 * 2805 + 470), ((0, -0.8, 1), 540 - 0.8 * 480), soft=2.5)
    mid = both(mid, 2360 - b.x, 3)
    # the opening the lights sit in, and a notch under it for the skid plate
    hole = both(both(a - 268, np.abs(b.y - 668) - 66, 8), 2690 - b.x, 2)
    mid = cut(mid, hole, 2)
    for x, y, z in ((2806, 668, 326),):
        mid = cut(mid, np.maximum(np.hypot(b.y - y, a - z) - 20, 2780 - b.x), 2)
    # long slots in the lower face
    lower = b.x - 0.75 * b.y - 2805 + 0.75 * 560
    for z0, w in ((60, 34), (150, 34), (240, 34)):
        mid = cut(mid, np.maximum(both(np.abs(a - z0) - w, np.abs(b.y - 515) - 9, 5), -lower / 1.25 - 9), 1.5)
    add("trim", pair(skin(b, mid, 40000)))
    # the wings, sweeping back to the wheels
    b = Block((2180, 560, 380), (2800, 835, 1015), 4.0)
    a = np.abs(b.z)
    wing = faceted(b, ((1, 0, 0.62), 2770 + 0.62 * 470), ((1, 0.8, 0.62), 2770 + 0.62 * 470 + 0.8 * 760), ((1, -0.9, 0.62), 2770 + 0.62 * 470 - 0.9 * 650), ((0, 1, 0), 808), ((0.10, -1, 0.10), 0.1 * 2700 - 640 + 60), ((0, 0, 1), 985), ((0, 0, -1), -420), soft=2.5)
    wing = both(wing, 2240 - b.x, 3)
    slope = (b.x + 0.62 * a - 2770 - 0.62 * 470) / 1.177
    for z0, w in ((628, 62), (800, 74)):
        wing = cut(wing, np.maximum(both(np.abs(a - z0) - w, np.abs(b.y - 712 + 0.05 * (a - 628)) - 36 + 0.10 * (a - z0) * (z0 > 700), 6), -slope - 60), 2)
    add("trim", pair(skin(b, wing, 34000)))
    # two rows of round lights, white over amber, in a frame with slanted bars across
    b = Block((2688, 596, -7), (2800, 740, 280), 2.6)
    a = np.abs(b.z)
    rows = both(both(a - 262, np.abs(np.abs(b.y - 668) - 31) - 27, 5), np.abs(b.x - 2728) - 26, 3)
    cups = np.hypot((a % 48) - 24, np.abs(b.y - 668) - 31)
    rows = cut(rows, np.maximum(cups - 21, 2738 - b.x), 1.5)
    add("gloss", pair(skin(b, rows, 22000)))
    lamps = both(cups - 20.4, np.abs(b.x - 2742 - 3 * (1 - (cups / 20) ** 2)) - 3, 1.5)
    lamps = both(lamps, a - 260, 1)
    add("lens", pair(skin(b, np.maximum(lamps, 668 - b.y), 9000)))
    add("marker", pair(skin(b, np.maximum(lamps, b.y - 668), 9000)))
    guard = np.minimum(np.abs(a - 150 - 0.75 * np.abs(b.y - 668)) - 5, np.abs(b.y - 668) - 4 + 99 * (a > 152))
    add("trim", pair(skin(b, both(both(guard, np.abs(b.x - 2776) - 4, 1), np.abs(b.y - 668) - 66, 1), 6000)))
    # the pods in the wings, four lights each, and a small mesh behind the outer opening
    b = Block((2560, 660, 560), (2690, 770, 700), 2.4)
    slope = (b.x + 0.62 * b.z - 2770 - 0.62 * 470) / 1.177
    along, up = (b.z - 628) * 1.177, b.y - 712
    pod = both(both(both(np.abs(along) - 40, np.abs(up) - 34, 9), slope + 14, 2), -slope - 58, 2)
    ring = np.hypot(np.abs(along) - 19, np.abs(up) - 16.5)
    pod = cut(pod, np.maximum(ring - 14.5, -slope - 24), 1.5)
    add("gloss", pair(skin(b, pod, 9000)))
    add("lens", pair(skin(b, both(ring - 14, np.abs(slope + 21) - 2.6, 1), 4000)))
    b = Block((2440, 660, 700), (2640, 770, 900), 2.4)
    slope = (b.x + 0.62 * b.z - 2770 - 0.62 * 470) / 1.177
    net = np.minimum(np.abs(((b.y + b.z * 0.9) / 15) % 1 - 0.5), np.abs(((b.y - b.z * 0.9) / 15) % 1 - 0.5)) * 15 - 1.8
    add("trim", pair(skin(b, both(both(net, np.abs(slope + 34) - 2.4, 0.5), np.maximum(np.abs(b.z - 800) - 76, np.abs(b.y - 703) - 44), 1), 12000)))
    add("dark", pair(skin(b, both(np.abs(slope + 48) - 3, np.maximum(np.abs(b.z - 800) - 78, np.abs(b.y - 703) - 46), 1), 900)))
    # the plate underneath with cut out lines, tow points, and all the bolts
    b = Block((2150, 400, -7), (2660, 520, 470), 4.0)
    skid = both(both(np.abs((b.y - 474 - 0.10 * (b.x - 2560)) / 1.005) - 4, b.z - 430 + 0.25 * (2600 - b.x), 8), np.maximum(b.x - 2640, 2180 - b.x), 6)
    for x0 in (2300, 2380, 2460, 2540):
        skid = cut(skid, both(np.abs(b.x - x0 - 0.35 * b.z) - 9, np.abs(b.z - 150) - 88, 7), 1.5)
    add("trim", pair(skin(b, skid, 9000)))
    b = Block((2660, 590, 405), (2850, 720, 450), 2.4)
    hook = both(both(np.hypot((b.x - 2790) * 0.9, b.y - 640) - 40, 2680 - b.x, 1), np.abs(b.z - 428) - 10, 4)
    hook = cut(np.minimum(hook, both(np.maximum(np.abs(b.x - 2730) - 50, np.abs(b.y - 640) - 34), np.abs(b.z - 428) - 10, 4)), np.hypot(b.x - 2796, b.y - 640) - 19, 3)
    add("bumper", pair(skin(b, hook, 5000)))
    add("chrome", pair(bolts([(2806, y, z) for y, z in ((742, 60), (742, 160), (742, 250), (594, 60), (594, 160), (594, 250), (640, 290), (700, 290))], r=6, high=4)))
    add("lens", pair(spin([(0, 5), (12, 4), (16, 0), (16, -6)], axis=0, at=(2790, 668, 326), sides=40)))


# ---- wrangler: a short steel winch bumper with a hoop, two round lights and a shackle on each side ----
def wrangler_bumper(car, add):
    b = Block((1690, 480, -7), (2060, 780, 700), 3.4)
    a = np.abs(b.z)
    f = faceted(b, ((1, 0, 0), 2010), ((1, 0.9, 0), 2010 + 0.9 * 688), ((1, -0.7, 0), 2010 - 0.7 * 556), ((0, 1, 0), 730), ((0, -1, 0), -510), ((0.9, 0, 1), 0.9 * 2010 + 330), ((0, 0.25, 1), 640 + 0.25 * 620), ((0, -0.7, 1), 600 - 0.7 * 530), soft=3)
    f = both(f, 1790 - b.x, 3)
    # the tray the winch sits down into, holes for the lights, and three slots underneath
    f = cut(f, both(both(a - 285, 700 - b.y, 5), np.abs(b.x - 1880) - 92, 5), 2)
    f = cut(f, np.maximum(np.hypot(a - 165, b.y - 632) - 47, 1960 - b.x), 2)
    for z0 in (0, 76):
        f = cut(f, np.maximum(both(np.abs(a - z0) - 13, np.abs(b.y - 548) - 22, 10), 1985 - b.x), 2)
    add("trim", pair(skin(b, f, 34000)))
    # frame horns behind it
    b = Block((1580, 520, 330), (1810, 700, 470), 5)
    add("dark", pair(skin(b, both(both(np.abs(b.z - 400) - 42, np.abs(b.y - 620) - 62, 6), np.abs(b.x - 1695) - 108, 3), 1500)))
    # the hoop: out from the corners, up, and across in front of the grille
    b = Block((1850, 700, -7), (2090, 905, 470), 3.0)
    path = [(1935, 712, 420), (1985, 800, 370), (2012, 862, 318), (2016, 868, 300), (2016, 868, -20)]
    hoop = bar(b, path, 25)
    hoop = np.minimum(hoop, bar(b, [(1935, 712, 420), (1880, 712, 432)], 25))
    add("trim", pair(skin(b, hoop, 12000)))
    b = Block((1880, 716, 385), (2000, 850, 415), 2.4)
    add("trim", pair(skin(b, both(both(np.abs(b.z - 398) - 4, 726 - b.y, 1), np.maximum(b.x + 0.7 * b.y - 2010 - 0.7 * 700, 1890 - b.x), 3), 2500)))
    # the winch: a drum of rope between two round housings, a tray, and a fairlead in front
    b = Block((1815, 690, -300), (1945, 800, 300), 2.4)
    r = np.hypot(b.x - 1880, b.y - 752)
    ends = both(both(r - 44, np.abs(np.abs(b.z) - 190) - 78, 7), -99 + 0 * b.z, 1)
    ribs = 2.0 * np.abs(((np.abs(b.z) - 112) / 13) % 1 - 0.5) * (np.abs(b.z) < 225)
    add("gloss", skin(b, ends + ribs, 20000))
    wrap = r - 33 + 2.0 * np.abs((b.z / 9 + np.arctan2(b.y - 752, b.x - 1880) / (2 * np.pi)) % 1 - 0.5) * 2
    add("marker", skin(b, both(wrap, np.abs(b.z) - 111, 2), 22000))
    ties = np.minimum(np.hypot(b.x - 1846, b.y - 792), np.hypot(b.x - 1914, b.y - 792)) - 6
    add("chrome", skin(b, both(ties, np.abs(b.z) - 118, 1), 1600))
    b = Block((1998, 694, -150), (2040, 780, 150), 1.8)
    lead = both(both(np.abs(b.z) - 122, np.abs(b.y - 736) - 27, 26), np.abs(b.x - 2016) - 11, 5)
    lead = cut(lead, both(np.abs(b.z) - 76, np.abs(b.y - 736) - 9, 8), 8)
    lead = cut(lead, np.maximum(np.hypot(np.abs(b.z) - 102, b.y - 736) - 7, 2020 - b.x), 1)
    add("chrome", skin(b, lead, 12000))
    # rope from the drum, through the fairlead, over to a hook on the shackle
    b = Block((1900, 610, -40), (2070, 770, 440), 2.2)
    rope = bar(b, [(1912, 744, 20), (2016, 736, 10), (2040, 726, 40), (2042, 650, 360)], 5)
    add("marker", skin(b, rope, 5000))
    add("chrome", spin([(0, 16), (9, 14), (11, 8), (11, -12), (6, -16)], axis=2, at=(2042, 652, 372), sides=24))
    # round lights
    for part, prof in (("gloss", [(45, -26), (45, 5), (40, 8), (37, 4), (37, -4)]), ("chrome", [(37, -4), (24, -22), (0, -26)]), ("lens", [(0, 3), (22, 2), (37, -1), (37, -5)])):
        add(part, pair(spin(prof, axis=0, at=(2006, 632, 165), sides=56)))
    # shackles and what they hang from
    b = Block((1960, 520, 380), (2090, 700, 440), 2.0)
    tab = both(both(np.hypot(b.x - 2032, b.y - 634) - 30, 1970 - b.x, 1), np.abs(b.z - 410) - 9, 3)
    tab = np.minimum(tab, both(np.maximum(np.abs(b.x - 1996) - 34, np.abs(b.y - 634) - 38), np.abs(b.z - 410) - 9, 3))
    add("trim", pair(skin(b, cut(tab, np.hypot(b.x - 2036, b.y - 634) - 13, 2), 3500)))
    b = Block((1985, 515, 365), (2085, 660, 455), 1.8)
    bow = bar(b, [(2036, 634, 384), (2036, 600, 380), (2038, 566, 386), (2040, 544, 401), (2040, 540, 410), (2040, 544, 419), (2038, 566, 434), (2036, 600, 440), (2036, 634, 436)], 8.5)
    pin = np.minimum(both(np.hypot(b.x - 2036, b.y - 634) - 9, np.abs(b.z - 410) - 38, 2), both(np.hypot(b.x - 2036, b.y - 634) - 15, np.abs(np.abs(b.z - 410) - 27) - 8, 3))
    add("chrome", pair(skin(b, np.minimum(bow, pin), 7000)))
    add("chrome", pair(bolts([(2008, y, z) for y, z in ((680, 250), (590, 250), (680, 90), (590, 90))], r=6, high=4)))


# ---- wrangler: the half top. cloth from the windshield to behind the seats, small side windows, a clear back, and a flat cover over the cargo area ----
def wrangler_top(car, add):
    # the cloth roof sags a little between its bows
    wide = lambda x: np.interp(x, [-1080, -640, 20], [735, 722, 700])
    high = lambda x: np.interp(x, [-1090, -1060, -700, -640, -300, -20, 24], [1812, 1822, 1826, 1830, 1822, 1802, 1788])
    b = Block((-1120, 1660, -7), (40, 1850, 780), 3.6)
    a = np.abs(b.z)
    top = high(b.x) - 0.00006 * a ** 2 - 5 * np.sin(np.clip((b.x + 640) / 620, 0, 1) * np.pi) ** 2 * ramp(650, 200, a)
    cloth = both(both(b.y - top, a - wide(b.x) - 0.10 * (1800 - b.y), 26), np.maximum(b.x - 26, -1096 - b.x), 10)
    cloth = cut(cloth, both(both(b.y - top + 7, a - wide(b.x) + 7 - 0.10 * (1800 - b.y), 20), np.maximum(b.x - 40, -1130 - b.x), 1), 1)
    cloth = np.maximum(cloth, 1716 + 0.00 * b.x - b.y)
    # seams where the panels are sewn, and a hem along the edge
    seam = np.minimum(np.minimum(np.abs(b.x + 640), np.abs(b.x + 1068)), np.abs(b.y - 1732))
    cloth = cloth - 1.6 * ramp(9, 6, seam) + 1.0 * ramp(1.6, 0.6, np.abs(seam - 7))
    add("top", pair(skin(b, cloth, 40000)))
    # the side panels behind the doors: cloth frames around a clear window
    b = Block((-1110, 1228, 660), (-620, 1740, 790), 3.0)
    wall = b.z - 748 + 0.085 * (b.y - 1240)
    shape = both(np.maximum(b.x + 638, -1078 - b.x - 0.05 * (b.y - 1240)), np.maximum(1236 - b.y, b.y - 1736), 6)
    pane = both(both(np.abs(b.x + 858) - 168, np.abs(b.y - 1486) - 172, 46), -99 + 0 * wall, 1)
    panel = both(cut(shape, pane, 2), np.abs(wall) - 3.5, 2)
    rolled = 1.5 * ramp(8, 4, np.abs(pane - 14))
    add("top", pair(skin(b, panel - rolled * (np.abs(wall) < 9), 16000)))
    add("glass", pair(skin(b, both(np.abs(wall) - 1.6, pane - 5, 1), 2500)))
    # the back: posts of cloth at the corners, and a clear window between
    b = Block((-1120, 1228, -7), (-1040, 1800, 775), 3.0)
    wall = b.x + 1076 + 0.02 * (b.y - 1240)
    shape = both(b.z - 748 + 0.085 * (b.y - 1240), np.maximum(1236 - b.y, b.y - 1806), 6)
    pane = both(both(b.z - 560, np.abs(b.y - 1520) - 214, 50), -99 + 0 * wall, 1)
    add("top", pair(skin(b, both(cut(shape, pane, 2), np.abs(wall) - 3.5, 2) - 1.5 * ramp(8, 4, np.abs(pane - 14)) * (np.abs(wall) < 9), 14000)))
    add("glass", pair(skin(b, both(np.abs(wall) - 1.6, pane - 5, 1), 2500)))
    # the cover over the back, pulled tight over the rails
    b = Block((-1880, 1205, -7), (-1060, 1262, 790), 3.6)
    flat = 1246 - 6 * np.sin(np.clip((b.x + 1850) / 780, 0, 1) * np.pi) * ramp(740, 400, b.z)
    cover = both(both(b.y - flat, 1212 - b.y, 2), both(b.z - 766, np.maximum(-1856 - b.x, b.x + 1068), 34), 10)
    cover = cover - 1.4 * ramp(8, 5, np.minimum(np.abs(b.z - 738), np.abs(b.x + 1828))) * (b.y > 1230)
    add("top", pair(skin(b, cover, 16000)))


KITS = {
    "mustang-spoiler": ("mustang", (), mustang_spoiler), "mustang-skirts": ("mustang", (), mustang_skirts), "c8-highwing": ("c8", ("wing",), c8_wing), "m3-splitter": ("m3", (), m3_splitter),
    "challenger-chin": ("challenger", (), challenger_chin), "challenger-wicker": ("challenger", (), challenger_wicker), "p911-tail": ("p911", (), p911_tail),
    "raptor-steel": ("raptor", ("bumper",), raptor_bumper), "wrangler-winch": ("wrangler", ("bumper",), wrangler_bumper), "wrangler-halftop": ("wrangler", ("top",), wrangler_top),
}

if __name__ == "__main__":
    out = sys.argv[1]
    for name in sys.argv[2:] or KITS:
        file, gone, build = KITS[name]
        new = {}
        build(importlib.import_module(file), lambda part, *p: new.setdefault(part, []).extend(p))
        new = {k: glue(*v) for k, v in new.items()}
        light({**finished(f"{out}/{file}.glb", gone), **new}, floor=f"{out}/{file}-shade.png", only=new)
        write(f"{out}/{name}.glb", new)
        print(name, sum(len(p["tri"]) for p in new.values()), "triangles")
