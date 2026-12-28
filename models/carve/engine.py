# a flat six for the way in, sitting where the 911's does, behind the back wheels. the block is cut open from above so you can
# watch the pistons. the moving parts are their own files, the page moves them the way the crank says. millimetres, same axes as the car
import sys

import numpy as np

from mesh import glue, light, moved, skin, spin, write
from solid import Block, both, curve, cut, join, ramp, rod

# where the crank turns, where each cylinder is along it, and the numbers that decide how the pistons move
Y = 400.0
RIGHT, LEFT = (-1560.0, -1678.0, -1796.0), (-1594.0, -1712.0, -1830.0)
BORE, THROW, ROD, CROWN = 48.5, 40.5, 140.0, 32.0
DECK = THROW + ROD + CROWN + 1.5
flip = lambda p: {**p, "pos": p["pos"] * [1, 1, -1], "nor": p["nor"] * [1, 1, -1], "tri": np.asarray(p["tri"])[:, ::-1]}


# a round pipe along a line of spots
def hose(points, r, sides=28, count=90):
    p = curve(points, count, closed=False)
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # carries the same up along the line, so it never twists
    up, ups = np.cross(d[0], [0.3, 1, 0.2]), []
    for t in d:
        up = up - (up @ t) * t
        up = up / np.linalg.norm(up)
        ups.append(up)
    u = np.array(ups)
    w = np.cross(d, u)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    n = u[:, None] * np.cos(a)[None, :, None] + w[:, None] * np.sin(a)[None, :, None]
    r = np.broadcast_to(np.asarray(r(np.linspace(0, 1, len(p))) if callable(r) else r, float), len(p))
    v = p[:, None] + n * r[:, None, None]
    i, j = np.meshgrid(np.arange(len(p) - 1), np.arange(sides), indexing="ij")
    at = lambda i, j: i * sides + j % sides
    tri = np.concatenate([np.stack([at(i, j), at(i + 1, j), at(i, j + 1)], -1).reshape(-1, 3), np.stack([at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], -1).reshape(-1, 3)])
    q = v.reshape(-1, 3)
    if np.cross(q[tri[0, 1]] - q[tri[0, 0]], q[tri[0, 2]] - q[tri[0, 0]]) @ n.reshape(-1, 3)[tri[0, 0]] < 0:
        tri = tri[:, ::-1]
    return {"pos": q, "nor": n.reshape(-1, 3), "tri": tri}


# a bolt head pointing along an axis
def bolt(at, axis=1, r=6.5, tall=7, way=1):
    return moved(spin([(0, way * tall * 0.75), (r * 0.5, way * tall * 0.75), (r * 0.52, way * tall), (r * 0.94, way * tall), (r, way * tall * 0.8), (r, 0), (r * 1.5, 0), (r * 1.5, -2 * way)], axis=axis, sides=6), at)


# ---- the parts that move ----
def piston(out):
    b = Block((-52, -52, -36), (52, 52, 36), 1.3)
    q, a = np.hypot(b.x, b.y), np.arctan2(b.y, b.x)
    z = b.z
    # crown, ring lands, and a skirt that's cut away over the pin
    f = both(q - BORE + 0.8, np.maximum(z - CROWN, -30 - z), 1.2)
    f = cut(f, np.maximum(np.maximum(np.abs(b.y) - 99, 28 - np.abs(b.x)), z - 3) + 30 * (np.abs(b.x) < 28), 5)
    f = cut(f, both(q - 40, z - 14, 6), 3)
    boss = both(both(np.hypot(b.y, z) - 17, np.abs(b.x) - 41, 2), 12 - np.abs(b.x), 2)
    f = join(f, boss, 5)
    f = cut(f, np.hypot(b.y, z) - 10.8, 0.5)
    # the shallow bowl on top with a pocket for each valve
    f = cut(f, (np.sqrt(b.x ** 2 + b.y ** 2 + (z - CROWN - 70) ** 2) - 75), 2)
    for sx in (1, -1):
        for sy in (1, -1):
            f = cut(f, np.maximum(np.hypot(b.x - sx * 19, b.y - sy * 20) - 17, CROWN - 2.4 - z), 0.8)
    rings = []
    for z0 in (24.5, 17.5, 10):
        f = cut(f, np.maximum(np.abs(z - z0) - 1.6, 44.5 - q), 0.3)
        rings.append(spin([(44, z0 - 1.2), (48.2, z0 - 1.2), (48.4, z0), (48.2, z0 + 1.2), (44, z0 + 1.2)], sides=96))
    pin = spin([(5.6, -40), (10.5, -40), (10.5, 40), (5.6, 40), (5.6, -40)], axis=0, sides=40)
    write(f"{out}/flat6-piston.glb", light({"cast": skin(b, f, 60000), "chrome": glue(pin, *rings)}, ground=-2000, rays=96))


def connecting_rod(out):
    b = Block((-13, -36, -40), (13, 36, ROD + 20), 1.2)
    y, z = b.y, b.z
    big, small = np.hypot(y, z), np.hypot(y, z - ROD)
    wide = np.interp(z, [20, 70, 120], [16, 12, 10.5])
    f = both(both(np.abs(y) - wide, np.maximum(18 - z, z - ROD + 8), 1), np.abs(b.x) - 9, 2)
    # the hollow down each side
    f = cut(f, both(both(np.abs(y) - wide + 4.2, np.maximum(36 - z, z - ROD + 22), 4), 3 - np.abs(b.x), 2), 2)
    f = join(f, both(big - 33, np.abs(b.x) - 11, 2), 12)
    f = join(f, both(both(np.abs(np.abs(y) - 28) - 8, np.maximum(-24 - z, z - 24), 3), np.abs(b.x) - 10, 2), 5)
    f = join(f, both(small - 17, np.abs(b.x) - 11, 2), 8)
    f = cut(cut(f, big - 25, 0.6), small - 10.8, 0.6)
    f = cut(f, np.maximum(np.abs(z) - 0.4, big - 60) + 9 * (np.abs(b.x) < 9.6), 0.2)
    bolts = glue(*[bolt((0, s * 28, -24), axis=2, r=5.4, tall=7, way=-1) for s in (1, -1)])
    shell_ = spin([(25.4, -10.6), (25.4, 10.6), (23.6, 10.6), (23.6, -10.6), (25.4, -10.6)], axis=0, sides=64)
    write(f"{out}/flat6-rod.glb", light({"steel": skin(b, f, 40000), "chrome": glue(bolts, shell_)}, ground=-2000, rays=96))


# which way each throw points. the ones across from each other are half a turn apart, so the two pistons always move as mirror images
ANGLES = [0.0, 2 * np.pi / 3, 4 * np.pi / 3]


def crank(out):
    parts, bright = [], []
    xs = sorted([(x, ANGLES[i]) for i, x in enumerate(RIGHT)] + [(x, ANGLES[i] + np.pi) for i, x in enumerate(LEFT)], reverse=True)
    mid = -1695.0
    for x, t in xs:
        c, s = np.cos(t), np.sin(t)
        x -= mid
        bright.append(moved(spin([(0, -12), (23.4, -12), (23.4, 12), (0, 12)], axis=0, sides=56), (x, THROW * c, THROW * s)))
        for side in (-1, 1):
            b = Block((x + side * 14.6 - 4, -86, -86), (x + side * 14.6 + 4, 86, 86), 1.7)
            u, v = b.y * c + b.z * s, -b.y * s + b.z * c
            web = both(np.maximum(np.abs(v) - 32 - 0.10 * (THROW - u), np.hypot(u, v) - 70), np.maximum(u - THROW - 27, -u - 12), 8)
            weight = both(np.hypot(u, v) - 76, np.maximum(u + 4, np.abs(v) + 0.62 * u - 40 + 26), 8)
            f = both(join(web, weight, 10), np.abs(b.x - x - side * 14.6) - 2.6, 1.2)
            parts.append(skin(b, f, 5000))
    # the main journals it turns on
    bright.append(spin([(0, RIGHT[0] - mid + 62), (30, RIGHT[0] - mid + 62), (30, LEFT[2] - mid - 60), (0, LEFT[2] - mid - 60)], axis=0, sides=64))
    # the pulley at the back and the toothed flywheel in front
    back = LEFT[2] - mid - 74
    parts.append(spin([(0, back - 26), (30, back - 26), (32, back - 24), (70, back - 24), (72, back - 22), (72, back - 19), (66, back - 16), (72, back - 13), (66, back - 10), (72, back - 7), (66, back - 4), (72, back - 1), (72, back + 2), (0, back + 2)], axis=0, sides=96))
    b = Block((RIGHT[0] - mid + 60, -128, -128), (RIGHT[0] - mid + 86, 128, 128), 2.2)
    q, a = np.hypot(b.y, b.z), np.arctan2(b.z, b.y)
    f = both(q - 120 + 3 * (np.abs((a / (2 * np.pi) * 90) % 1 - 0.5) < 0.25), np.abs(b.x - RIGHT[0] + mid - 73) - 9, 1)
    f = cut(f, np.maximum(np.hypot(q - 82, 0) - 14, np.abs((a / (2 * np.pi) * 6) % 1 - 0.5) * 2 * np.pi / 6 * 82 - 22) + 0 * b.x, 4)
    parts.append(skin(b, f, 22000))
    write(f"{out}/flat6-crank.glb", light({"steel": glue(*parts), "chrome": glue(*bright)}, ground=-2000, rays=96))


# ---- the block, cut open across the top ----
def block(out):
    m = {k: [] for k in ("cast", "cutface", "chrome", "steel", "dark", "hot")}
    # the cut: everything above this height is gone, a bit lower over the cylinders
    top = Y + 6
    for z_way, xs in ((1, RIGHT), (-1, LEFT)):
        x0, x1 = xs[2] - 66, xs[0] + 66
        b = Block((x0 - 4, Y - 78, 70), (x1 + 4, top + 1, 352), 2.6)
        near = lambda k: np.min([k(x) for x in xs], axis=0)
        bore = near(lambda x: np.hypot(b.x - x, b.y - Y))
        # water jacket between the liners, solid deck, then the head with its chambers
        f = both(both(np.maximum(x0 - b.x, b.x - x1), Y - 70 - b.y, 8), np.maximum(np.maximum(78 - b.z, b.z - 344), b.y - top), 1.5)
        inside_ = np.maximum(bore - BORE, b.z - DECK)
        f = cut(f, inside_, 0.3)
        jacket = both(both(bore - 66, 55 - bore, 3), np.maximum(104 - b.z, b.z - DECK + 16), 3)
        f = cut(f, jacket, 2)
        # a rounded roof over each piston
        dome = near(lambda x: np.sqrt((b.x - x) ** 2 + (b.y - Y) ** 2 + (b.z - DECK + 34) ** 2) - 59)
        f = cut(f, np.maximum(dome, DECK - 2 - b.z), 1.5)
        # ports curving out of each chamber, and the space for the cams
        for x in xs:
            f = cut(f, rod(b.x, b.y, b.z, (x + 19, Y + 4, DECK + 28), (x + 24, Y + 22, DECK + 84), 14, 17, flat=False), 2)
            f = cut(f, rod(b.x, b.y, b.z, (x - 19, Y + 4, DECK + 28), (x - 24, Y + 22, DECK + 84), 12, 15, flat=False), 2)
        f = cut(f, both(both(np.maximum(x0 + 10 - b.x, b.x - x1 + 10), np.maximum(DECK + 78 - b.z, b.z - 334), 6), Y - 42 - b.y, 6), 3)
        # fins and ribs along the outside
        f = f + 1.6 * ((np.abs((b.x / 22) % 1 - 0.5) < 0.12) & (b.z > 300) & (b.y < Y - 20))
        half = skin(b, f, 120000)
        # the freshly cut faces get their own paint, like the ones in a showroom
        flat = (half["nor"][half["tri"]].mean(axis=1)[:, 1] > 0.93) & (np.abs(half["pos"][half["tri"]][:, :, 1] - top).max(axis=1) < 1.2)
        put = lambda name, p: m[name].append(p if z_way > 0 else flip(p))
        put("cutface", {**half, "tri": half["tri"][flat]})
        put("cast", {**half, "tri": half["tri"][~flat]})
        for x in xs:
            # steel liner, open over the top half
            c = Block((x - 56, Y - 56, 84), (x + 56, top + 2, DECK + 1), 1.8)
            q = np.hypot(c.x - x, c.y - Y)
            put("chrome", skin(c, both(both(q - 53, BORE + 0.2 - q, 0.4), np.maximum(np.maximum(86 - c.z, c.z - DECK), c.y - top - 0.6), 0.6), 14000))
            # two valves you can see, with springs, and the plug between them
            for s in (1, -1):
                base, end = np.array([x + s * 19, Y + 2, DECK + 14.0]), np.array([x + s * 25, Y + 10, DECK + 104.0])
                d = (end - base) / np.linalg.norm(end - base)
                turn = np.linalg.qr(np.column_stack([d, [1, 0, 0], [0, 1, 0]]))[0]
                turn[:, 0] = d
                turn[:, 2] = np.cross(d, turn[:, 1])
                # the head is flat and flares out of a thin stem
                v = spin([(0, 0), (16.5, 0), (17, 2), (12, 5), (5, 13), (3.4, 24), (3.4, 106), (0, 106)], axis=0, sides=40)
                lay = lambda p: {**p, "pos": p["pos"] @ turn.T + base, "nor": p["nor"] @ turn.T, "tri": np.asarray(p["tri"]) if np.linalg.det(turn) > 0 else np.asarray(p["tri"])[:, ::-1]}
                put("chrome", lay(v))
                k = np.linspace(0, 1, 160)
                coil = np.column_stack([58 + 38 * k, 11 * np.cos(k * 2 * np.pi * 6), 11 * np.sin(k * 2 * np.pi * 6)])
                put("steel", lay(hose(coil, 1.9, sides=10, count=260)))
                put("steel", lay(spin([(3.6, 95), (13, 96), (13.4, 99), (9, 102), (3.6, 103)], axis=0, sides=32)))
            put("dark", hose([(x, Y + 4, DECK + 24), (x, Y + 4, DECK + 60), (x, Y + 5, DECK + 124)], lambda t: np.interp(t, [0, 0.12, 0.13, 0.4, 0.42, 1], [4, 4, 9, 9, 11, 11]), sides=20, count=60))
        # a cam over each row of valves
        for y, turn_ in ((Y + 12, 0.0),):
            xs_ = np.linspace(x0 + 14, x1 - 14, 4)
            put("chrome", spin([(0, x0 + 12), (11, x0 + 12), (11, x1 - 12), (0, x1 - 12)], axis=0, sides=36, at=(0, y, DECK + 118)))
            lobes = []
            for i, x in enumerate(xs):
                for s in (1, -1):
                    c = Block((x + s * 25 - 7, y - 26, DECK + 118 - 26), (x + s * 25 + 7, y + 26, DECK + 118 + 26), 1.5)
                    t = ANGLES[i] / 2 + s * 0.9
                    lobes.append(skin(c, both(join(np.hypot(c.y - y, c.z - DECK - 118) - 15, np.hypot(c.y - y - 9 * np.cos(t), c.z - DECK - 118 - 9 * np.sin(t)) - 9, 6), np.abs(c.x - x - s * 25) - 5.6, 0.8), 1800))
            put("steel", glue(*lobes))
    # the lower half of the case under the crank, with a saddle for each journal
    x0, x1 = LEFT[2] - 72, RIGHT[0] + 66
    b = Block((x0 - 4, Y - 190, -96), (x1 + 4, Y + 2, 96), 3.0)
    q = np.hypot(b.y - Y, b.z)
    f = both(both(np.maximum(x0 - b.x, b.x - x1), np.maximum(np.abs(b.z) - 88, Y - 180 - b.y), 14), b.y - Y + 4, 1.5)
    f = cut(f, both(np.maximum(q - 82, -99), np.maximum(x0 + 8 - b.x, b.x - x1 + 8), 4), 3)
    walls = np.min([np.abs(b.x - x) - 5.5 for x in np.arange(6) * -59.0 - 1541], axis=0)
    f = join(f, both(both(walls, np.maximum(b.y - Y + 4, q - 90), 1), 31 - q, 1), 4)
    m["cast"].append(skin(b, f, 60000))
    write(f"{out}/flat6-block.glb", light({k: glue(*v) for k, v in m.items() if v}, ground=0, rays=96))


# ---- what sits on top: intake, pipes, fans, coils and the two turbos ----
def top(out):
    m = {k: [] for k in ("poly", "cast", "chrome", "carbon", "rubber", "dark", "redcap", "hot", "steel", "fan")}
    H = 640.0
    # the plenum down the middle, ribbed plastic with a carbon lid
    b = Block((-1880, H - 62, -130), (-1500, H + 66, 130), 3.0)
    x, y, z = b.x + 1690, b.y - H, b.z
    n = 3.2
    f = ((np.abs(x / 176) ** 5 + np.abs(y / 46) ** n + np.abs(z / 112) ** n) ** (1 / n) - 1) * 42
    f = f + 2.0 * (np.abs((b.x / 24) % 1 - 0.5) < 0.14) * (y < 26)
    f = cut(f, np.abs(y - 26) - 1.1 + 9 * (f < -5), 0.6)
    m["poly"].append(skin(b, both(f, y - 25, 1.5), 40000))
    lid = both(f, 27.5 - y, 1.5)
    lid = cut(lid, np.maximum(np.maximum(np.abs(z) - 54, np.abs(x) - 128), 37 - y) + 0, 3)
    m["carbon"].append(skin(b, lid, 26000))
    for sx in (-150, -50, 50, 150):
        for sz in (92, -92):
            m["chrome"].append(bolt((-1690 + sx, H + 27, sz * (0.9 if abs(sx) > 100 else 1)), r=6, tall=7))
    # a runner to every cylinder, with a rubber sleeve and two clamps, the coil on each head and its lead
    for z_way, xs in ((1, RIGHT), (-1, LEFT)):
        put = lambda name, p: m[name].append(p if z_way > 0 else flip(p))
        for x_ in xs:
            xr = float(np.clip(x_, -1840, -1540))
            line = [(xr, H - 6, 92), (xr, H + 10, 138), (x_, H - 14, 196), (x_, H - 72, 234), (x_, H - 128, 250)]
            put("poly", hose(line, lambda t: 27 - 3 * np.sin(np.pi * t), sides=36))
            for t0 in (0.60, 0.74):
                p = curve(line, 100, closed=False)
                i = int(t0 * 99)
                put("chrome", hose([p[i - 2], p[i], p[i + 2]], 27.6, sides=36, count=8))
            put("rubber", hose([curve(line, 100, closed=False)[i] for i in (58, 66, 76)], 26.4, sides=36, count=20))
            # coil pack
            c = Block((x_ - 26, Y + 74, 296), (x_ + 26, Y + 118, 372), 2.2)
            u = both(both(np.abs(c.x - x_) - 19, np.abs(c.y - Y - 92) - 13, 5), np.abs(c.z - 334) - 30, 4)
            put("dark", skin(c, join(u, both(both(np.abs(c.x - x_) - 11, np.abs(c.y - Y - 108) - 7, 2), np.abs(c.z - 318) - 13, 2), 2), 5000))
            put("redcap", moved(spin([(0, 9), (7, 9), (8, 8), (8, 0)], axis=1, sides=20), (x_ + 12, Y + 105, 350)))
            put("rubber", hose([(x_, Y + 112, 312), (x_ - 8, Y + 134, 300), (x_ - 40, Y + 140, 292), (x_ - 90, Y + 138, 290)], 4.2, sides=12, count=40))
        # the cam cover: a long ribbed lid with bolts around it
        x0, x1 = xs[2] - 64, xs[0] + 64
        c = Block((x0 - 6, Y + 8, 236), (x1 + 6, Y + 92, 392), 2.8)
        u = both(both(np.abs(c.x - (x0 + x1) / 2) - (x1 - x0) / 2, np.abs(c.z - 314) - 66, 14), np.maximum(Y + 14 - c.y, c.y - Y - 74 + 0.0016 * (c.z - 314) ** 2), 10)
        u = u + 2.2 * (np.abs((c.z / 19) % 1 - 0.5) < 0.18) * (np.abs(c.z - 314) < 48) * (c.y > Y + 50) * (np.abs(c.x - (x0 + x1) / 2) < (x1 - x0) / 2 - 16)
        u = join(u, both(both(np.abs(c.x - (x0 + x1) / 2) - (x1 - x0) / 2 - 2, np.abs(c.z - 314) - 74, 12), np.abs(c.y - Y - 20) - 5, 2), 4)
        put("cast", skin(c, u, 40000))
        for bx in np.linspace(x0 + 10, x1 - 10, 6):
            put("chrome", bolt((bx, Y + 25, 384), r=5.5, tall=6))
        put("rubber", hose([(x0 + 40, Y + 139, 290), (x1 - 60, Y + 139, 290), (x1 - 6, Y + 150, 262), (x1 + 20, Y + 190, 210)], 7, sides=16, count=60))
        # exhaust: three pipes into one, hot, running back to the turbo
        for i, x_ in enumerate(xs):
            put("hot", hose([(x_, Y - 50, 318), (x_, Y - 96, 352), (x_ - 40, Y - 118, 384), (-1890, Y - 96 + 14 * i, 396 + 8 * i)], 19, sides=24, count=60))
        # turbo: a snail on each end of a short middle. the front one is the cold side
        for name, x_, r0, way in (("hot", -1948, 60, -1), ("cast", -1864, 66, 1)):
            c = Block((x_ - 34, Y - 190, 300), (x_ + 34, Y + 50, 520), 2.6)
            yy, zz = c.y - Y + 76, c.z - 410
            q, a = np.hypot(yy, zz), (np.arctan2(yy, zz) + 0.4) % (2 * np.pi)
            size = 13 + 17 * a / (2 * np.pi)
            u = np.hypot(q - r0 + 8 - size * 0.35, c.x - x_) - size
            u = join(u, both(q - r0 + 6, np.abs(c.x - x_) - 9, 4), 6)
            # the straight part where the air leaves
            u = join(u, rod(c.x, c.y, c.z, (x_, Y - 76 + r0 * 0.9, 410), (x_, Y + 30, 350), 27, 29, flat=False), 8)
            u = join(u, both(q - 34, np.abs(c.x - x_ - way * 18) - 15, 3), 6)
            u = cut(u, both(q - 28, -way * (c.x - x_) + 12, 1), 2)
            put(name, skin(c, u, 26000))
        put("steel", spin([(0, -1934), (30, -1934), (30, -1926), (22, -1922), (22, -1888), (30, -1884), (30, -1876), (0, -1876)], axis=0, sides=48, at=(0, Y - 76, 410)))
        # the wheel inside the cold side
        b2 = Block((-1862, Y - 106, 380), (-1838, Y - 46, 440), 1.4)
        q, a = np.hypot(b2.y - Y + 76, b2.z - 410), np.arctan2(b2.y - Y + 76, b2.z - 410)
        blade = np.abs(((a / (2 * np.pi) * 11 + (b2.x + 1850) * 0.012) % 1) - 0.5) * 2 * np.pi / 11 * np.maximum(q, 4) - 1.1
        put("chrome", skin(b2, both(np.minimum(blade, q - 7), np.maximum(q - 26, np.abs(b2.x + 1850) - 9), 0.5), 9000))
        # polished charge pipe from the turbo up over the head into the plenum
        line = [(-1864, Y + 30, 350), (-1886, Y + 90, 330), (-1900, Y + 170, 270), (-1894, H + 4, 170), (-1866, H + 6, 96)]
        put("chrome", hose(line, 28, sides=40, count=110))
        p = curve(line, 100, closed=False)
        for i in (30, 88):
            put("rubber", hose([p[i - 7], p[i], p[i + 7]], 31, sides=40, count=16))
            for k in (-5, 5):
                put("steel", hose([p[i + k - 1], p[i + k], p[i + k + 1]], 32.4, sides=40, count=6))
        # one fan on each side, low at the back, in a round shroud
        c = Block((-2080, H - 40, 60), (-1900, H + 30, 250), 3.0)
        q, a = np.hypot(c.x + 1990, c.z - 155), np.arctan2(c.x + 1990, c.z - 155)
        rim = both(both(q - 88, 80 - q, 2), np.abs(c.y - H + 4) - 22, 3)
        arms = both(np.abs((a / (2 * np.pi) * 3) % 1 - 0.5) * 2 * np.pi / 3 * q - 4, np.maximum(q - 84, np.abs(c.y - H + 20) - 3), 1.5)
        put("poly", skin(c, np.minimum(rim, arms), 16000))
        tilt = (c.y - H - 2) + 9 * ((a / (2 * np.pi) * 9) % 1 - 0.5) * 2
        put("fan", skin(c, np.minimum(both(np.abs(tilt) - 1.6, np.maximum(q - 77, 20 - q), 1), both(q - 23, np.abs(c.y - H - 2) - 9, 3)), 14000))
    # oil filler, dipstick and a few hoses that tie it all together
    m["redcap"].append(moved(spin([(0, 20), (17, 20), (21, 17), (22, 4), (24, 0), (24, -20)], axis=1, sides=12), (-1530, H - 6, 158)))
    m["poly"].append(hose([(-1530, H - 14, 158), (-1534, H - 70, 150), (-1548, Y + 90, 120)], 17, sides=28, count=40))
    m["rubber"].append(hose([(-1500, H - 30, -40), (-1480, H - 10, -90), (-1486, H - 40, -170), (-1520, Y + 120, -230)], 12, sides=20, count=60))
    m["rubber"].append(hose([(-1500, H - 34, 30), (-1470, H - 30, 60), (-1476, Y + 150, 110), (-1500, Y + 60, 120)], 15, sides=20, count=60))
    m["steel"].append(hose([(-1880, H - 60, 0), (-1930, H - 50, 20), (-1960, H - 110, 10), (-1960, Y + 60, 0)], 9, sides=18, count=60))
    write(f"{out}/flat6-top.glb", light({k: glue(*v) for k, v in m.items() if v}, ground=0, rays=96))


ALL = {"piston": piston, "rod": connecting_rod, "crank": crank, "block": block, "top": top}
if __name__ == "__main__":
    for name in sys.argv[2:] or ALL:
        ALL[name](sys.argv[1])
