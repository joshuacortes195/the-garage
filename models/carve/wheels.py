# wheels and tires. a wheel stands upright in the x y plane with its face toward z, its middle at zero
import numpy as np

from mesh import glue, skin, spin
from solid import Block, both, cut, join, ramp, rod


# a tire from its size, like 295 40 22, with grooves around it and small cuts across the edges
def tire(width, share, rim, squash=0.0):
    r0 = rim * 25.4 / 2
    r1 = r0 + width * share / 100
    h = width / 2
    # one side, from the bead out to the tread
    side = [(r0 + 2, h * 0.76), (r0 + 7, h * 0.88), (r0 + 16, h * 0.95), (r0 + (r1 - r0) * 0.38, h * 1.0), (r0 + (r1 - r0) * 0.62, h * 0.99), (r1 - 24, h * 0.95), (r1 - 11, h * 0.90), (r1 - 4, h * 0.82), (r1 - 1, h * 0.72)]
    grooves = []
    for at in (0.46, 0.16, -0.16, -0.46):
        z = h * at
        grooves += [(r1, z + 5.5), (r1 - 7, z + 4.5), (r1 - 7, z - 4.5), (r1, z - 5.5)]
    line = side + grooves + [(r, -z) for r, z in side[::-1]]
    out = [spin(line, sides=160)]
    # little blocks along the shoulder
    n = 78
    a = np.arange(n) * 2 * np.pi / n
    box = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    face = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [3, 6, 2], [3, 7, 6], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]])
    for s in (1, -1):
        for t in a + (0 if s > 0 else np.pi / n):
            c, q = np.cos(t), np.sin(t)
            p = box * [4.5, 9.2, h * 0.16] + [r1 - 5.2, 0, s * h * 0.70]
            p = np.column_stack([p[:, 0] * c - p[:, 1] * q, p[:, 0] * q + p[:, 1] * c, p[:, 2]])[face].reshape(-1, 3)
            m = np.cross(p[1::3] - p[0::3], p[2::3] - p[0::3])
            m /= np.linalg.norm(m, axis=1, keepdims=True)
            out.append({"pos": p, "nor": np.repeat(m, 3, axis=0), "tri": np.arange(36).reshape(-1, 3)})
    return glue(*out)


# the barrel behind the spokes: lip, drop and the back edge
def barrel(rim, width, face):
    r = rim * 25.4 / 2
    b = face - width * 25.4 - 14
    return spin([(r - 26, face - 26), (r - 14, face - 4), (r - 8, face), (r + 9, face), (r + 13, face - 3), (r + 13, face - 9), (r + 3, face - 16), (r + 1, b + 12), (r + 12, b + 4), (r + 12, b), (r + 4, b), (r - 10, b + 10), (r - 14, face - 60), (r - 26, face - 26)], sides=128)


# a disc with a caliper over its back half
def brake(size, face):
    r = size / 2
    disc = spin([(60, face - 6), (92, face - 6), (92, face - 22), (r - 1, face - 22), (r, face - 24), (r, face - 52), (r - 1, face - 54), (60, face - 54)], sides=96)
    b = Block((-r * 1.12, -r * 0.62, face - 78), (-r * 0.45, r * 0.62, face + 6), 3.0)
    q, a = np.hypot(b.x, b.y), np.arctan2(b.y, -b.x)
    f = both(both(np.abs(q - r * 0.86) - r * 0.17, np.abs(a) - 0.52, 14), np.abs(b.z - face + 36) - 38, 12)
    f = cut(f, np.maximum(np.abs(b.z - face + 38) - 17, q - r - 4), 3)
    f = cut(f, both(np.abs(a) - 0.10, np.abs(q - r * 0.9) - r * 0.06, 6) + np.where(b.z > face - 10, 0, 99), 4)
    return disc, skin(b, f, 5000)


# spokes. n groups around, each one a pair of thin bars that starts together at the hub and opens toward the rim
def twin(rim, face, n=7, spread=0.17, bar=9.5, dish=34, hub=78, turn=0.0):
    r = rim * 25.4 / 2
    b = Block((-r, -r, face - 92), (r, r, face + 8), 2.6)
    q, a = np.hypot(b.x, b.y), np.arctan2(b.y, b.x) - turn
    a = (a + np.pi / n) % (2 * np.pi / n) - np.pi / n
    u = np.clip((q - hub * 0.8) / (r - hub * 0.8), 0, 1)
    # how far each bar has moved off the middle line of its group
    open_ = spread * q * ramp(0.05, 0.95, u)
    side = np.abs(np.abs(q * np.sin(a)) - open_) - (bar + 3.0 * (1 - u))
    front = face - 4 - dish * (1 - u) ** 1.6
    back = front - 46 + 14 * u
    f = both(both(side, np.maximum(b.z - front, back - b.z), 6), q - r + 8, 1.5)
    # the hub, with a cap and holes for the bolts
    low = face - 4 - dish
    middle = both(q - hub, np.maximum(b.z - low, low - 60 - b.z), 8)
    f = join(f, middle, 16)
    k = 5
    t = (np.arctan2(b.y, b.x) + np.pi / k) % (2 * np.pi / k) - np.pi / k
    f = cut(f, np.maximum(np.hypot(q * np.cos(t) - 56, q * np.sin(t)) - 11, low - 26 - b.z), 2)
    f = cut(f, np.maximum(np.abs(q - 37) - 1.0, low - 3 - b.z), 0.8)
    return skin(b, f, 30000)


# chunky all terrain tread: little zigzag blocks standing on a plain tire, repeated around it
def chunky(width, share, rim, n=36):
    r0 = rim * 25.4 / 2
    r1 = r0 + width * share / 100
    h = width / 2
    low = r1 - 13
    side = [(r0 + 2, h * 0.70), (r0 + 8, h * 0.84), (r0 + 18, h * 0.92), (r0 + 30, h * 0.95), (r0 + (r1 - r0) * 0.45, h * 1.0), (r0 + (r1 - r0) * 0.68, h * 0.98), (r1 - 40, h * 0.94), (low - 6, h * 0.86), (low, h * 0.78)]
    out = [spin(side + [(r, -z) for r, z in side[::-1]], sides=144)]
    step = 2 * np.pi * r1 / n
    # one repeat of the pattern, in mm along the tire and across it
    one = [
        [(3, -3), (30, 3), (40, 22), (32, 40), (10, 36), (-3, 18)],
        [(39, 3), (66, -3), (70, -20), (60, -38), (38, -32), (32, -14)],
        [(2, 46), (28, 48), (40, 62), (34, 80), (8, 82), (-2, 66)],
        [(38, -46), (64, -42), (74, -60), (66, -80), (42, -82), (32, -66)],
        [(48, 14), (66, 10), (70, 34), (60, 52), (46, 40)],
        [(6, -14), (22, -10), (28, -36), (18, -54), (4, -44)],
        [(4, 90), (32, 88), (35, 124), (6, 126)], [(44, 60), (66, 56), (70, 112), (42, 114)],
        [(4, -90), (32, -88), (35, -114), (6, -116)], [(42, -92), (66, -90), (70, -124), (40, -126)],
    ]
    pos, nor = [], []

    def tri(a, b, c, away):
        m = np.cross(b - a, c - a)
        m /= max(np.linalg.norm(m), 1e-9)
        if m @ away < 0:
            b, c, m = c, b, -m
        pos.extend((a, b, c))
        nor.extend((m, m, m))
    for shape in one:
        p = np.array(shape, float) * [step / 72, h / 142]
        mid = p.mean(axis=0)
        d = (p - mid) / np.linalg.norm(p - mid, axis=1, keepdims=True)
        # the top follows the round shoulder down a little
        rise = lambda q: r1 - 2.2 * np.abs(q[:, 1] / h) - 9 * np.clip(np.abs(q[:, 1]) / h - 0.62, 0, None) ** 1.5 * 6
        rings = [np.column_stack([q, z]) for q, z in ((p + d * 1.5, np.full(len(p), low - 4)), (p, rise(p) - 1.8), (p - d * 2, rise(p)))]
        top = np.append(mid, rise(mid[None])[0])
        core = np.append(mid, low - 40)
        for i in range(len(p)):
            j = (i + 1) % len(p)
            for lo, hi in zip(rings[:-1], rings[1:]):
                for t in ((lo[i], lo[j], hi[j]), (lo[i], hi[j], hi[i])):
                    tri(*t, sum(t) / 3 - core)
            tri(rings[-1][i], rings[-1][j], top, np.array([0, 0, 1.0]))
    # lugs reaching down the side
    for s in (1, -1):
        for at, long in ((6, 34), (42, 24)):
            x0, x1 = at * step / 72, (at + 25) * step / 72
            z0, z1 = s * h * 0.80, s * h * 0.965
            a = np.array([[x0, z1 * 0.985, r1 - 12], [x1, z1 * 0.985, r1 - 12], [x1 - 3, z1 * 1.012, r1 - 14 - long], [x0 + 3, z1 * 1.012, r1 - 14 - long]])
            q = a.copy()
            q[:, 1] = z0
            core = np.vstack([a, q]).mean(axis=0)
            for i in range(4):
                j = (i + 1) % 4
                for t in ((a[i], a[j], q[j]), (a[i], q[j], q[i])):
                    tri(*t, sum(t) / 3 - core)
            for t in ((a[0], a[1], a[2]), (a[0], a[2], a[3])):
                tri(*t, np.array([0, s, 0.0]))
    pos, nor = np.array(pos), np.array(nor)
    # bend the flat strip around the tire
    for k in range(n):
        t = pos[:, 0] / r1 + k * 2 * np.pi / n
        c, q = np.cos(t), np.sin(t)
        out.append({"pos": np.column_stack([pos[:, 2] * c, pos[:, 2] * q, pos[:, 1]]), "nor": np.column_stack([nor[:, 2] * c - nor[:, 0] * q, nor[:, 2] * q + nor[:, 0] * c, nor[:, 1]]), "tri": np.arange(len(pos)).reshape(-1, 3)[:, ::-1]})
    done = glue(*out)
    # every triangle faces the way it's lit
    a, b, c = (done["pos"][done["tri"][:, i]] for i in range(3))
    wrong = (np.cross(b - a, c - a) * done["nor"][done["tri"][:, 0]]).sum(axis=1) < 0
    done["tri"][wrong] = done["tri"][wrong][:, ::-1]
    return done


# five windows framed by one bright zigzag line over a dark body, for a 17 inch rim. gives back the body, the bright face and the nuts
def fork(rim, face):
    r = rim * 25.4 / 2
    b = Block((-r - 4, -r - 4, face - 95), (r + 4, r + 4, face + 6), 2.5)
    a = np.arctan2(b.y, b.x) + np.pi / 2
    a = (a + np.pi / 5) % (2 * np.pi / 5) - np.pi / 5
    q = np.hypot(b.x, b.y)
    # along the middle of the nearest window, and off to its side
    p, s = q * np.cos(a), np.abs(q * np.sin(a))
    bar = lambda m, n, w0, w1: rod(p, s, p * 0, (*m, 0), (*n, 0), w0, w1, flat=False)
    line = np.minimum(bar((86, 53), (190, 50), 8.5, 7.5), bar((190, 50), (194, 0), 6, 6))
    line = join(line, bar((86, 54), (43, 31), 13, 3), 10)
    u = np.clip((q - 40) / 150, 0, 1)
    front = face - 5 - 26 * (1 - u) ** 1.4
    f = both(line - 4.5, np.maximum(b.z - front, front - 46 - b.z), 5)
    # dark pads that tie each corner to the rim
    pads = both(both(np.abs(p - 206) - 18, s - 58, 6), np.maximum(b.z - face + 11, face - 50 - b.z), 5)
    f = join(f, pads, 6)
    low = face - 33
    hub = join(q - 56, np.hypot(p - 63.5, s) - 27, 26)
    f = join(f, both(hub, np.maximum(b.z - low, low - 48 - b.z), 7), 10)
    f = both(f, q - r + 1, 1)
    f = cut(f, np.maximum(np.hypot(p - 63.5, s) - 15, low - 14 - b.z), 3)
    bright = both(line, np.abs(b.z - front) - 1.8, 1)
    ends = np.pi * 3 / 2 + np.arange(5) * 2 * np.pi / 5
    nuts = [spin([(0, 9), (7, 8), (10, 4), (10, -20)], at=(63.5 * np.cos(k), 63.5 * np.sin(k), low - 4), sides=6) for k in ends]
    lip = spin([(r - 13, face - 5), (r - 10, face + 1.5), (r + 8, face + 1.5), (r + 11, face - 1)], sides=128)
    return skin(b, f, 24000), glue(skin(b, bright, 12000), lip), glue(*nuts)


# five fat tapered spokes set deep behind a wide polished lip. gives back the spokes and the bright outer part
def five(rim, width, face, deep=46):
    r = rim * 25.4 / 2
    b = Block((-r, -r, face - 130), (r, r, face), 2.5)
    a = np.arctan2(b.y, b.x) - np.pi / 2
    a = (a + np.pi / 5) % (2 * np.pi / 5) - np.pi / 5
    q = np.hypot(b.x, b.y)
    p, s = q * np.cos(a), np.abs(q * np.sin(a))
    u = np.clip((p - 40) / (r - 60), 0, 1)
    # each spoke is rounded across and curves back toward the rim
    front = face - deep + 14 * (1 - u) - 26 * ramp(0.55, 1, u) - s ** 2 / 34
    f = both(both(s - 30 + 9 * u - 7 * ramp(0.75, 1, u), np.maximum(b.z - front, front - 40 - b.z), 10), 20 - p, 4)
    hub = both(q - 62, np.maximum(b.z - face + deep - 8, face - deep - 48 - b.z), 10)
    f = both(join(f, hub, 16), q - r + 14, 2)
    t = (np.arctan2(b.y, b.x) + np.pi / 5 - np.pi / 2 + np.pi / 5) % (2 * np.pi / 5) - np.pi / 5
    f = cut(f, np.maximum(np.hypot(q * np.cos(t) - 60, q * np.sin(t)) - 12, face - deep - 14 - b.z), 3)
    back = face - width * 25.4 - 14
    lip = spin([(r - 14, face - deep - 26), (r - 12, face - 14), (r - 6, face - 1), (r + 6, face + 1), (r + 13, face - 2), (r + 13, face - 9), (r + 3, face - 16), (r + 1, back + 12), (r + 12, back + 4), (r + 12, back), (r + 4, back), (r - 10, back + 10), (r - 16, face - deep - 50), (r - 14, face - deep - 26)], sides=128)
    ends = np.pi / 2 - np.pi / 5 + np.arange(5) * 2 * np.pi / 5
    nuts = [spin([(0, 14), (6, 13), (9, 9), (10, -16)], at=(60 * np.cos(k), 60 * np.sin(k), face - deep - 6), sides=6) for k in ends]
    cap = spin([(0, face - deep + 26), (24, face - deep + 24), (31, face - deep + 18), (33, face - deep)], sides=48, crisp=0.7)
    return skin(b, f, 20000), glue(lip, cap, *nuts)


# ten points at the rim, each one a narrow v. every other pair of points meets in a small bridge, then five arms go down to the hub
def zigzag(rim, face, dish=30):
    r = rim * 25.4 / 2
    b = Block((-r, -r, face - 92), (r, r, face + 6), 2.2)
    a = np.arctan2(b.y, b.x) - np.pi / 2
    a = (a + np.pi / 5) % (2 * np.pi / 5) - np.pi / 5
    q = np.hypot(b.x, b.y)
    # along the middle of the nearest bridge, and off to its side
    p, s = q * np.cos(a), np.abs(q * np.sin(a))
    bar = lambda m, n, w0, w1: rod(p, s, p * 0, (*m, 0), (*n, 0), w0, w1, flat=False)
    tip = ((r - 6) * np.cos(np.pi / 10), (r - 6) * np.sin(np.pi / 10))
    line = join(bar((143, 11), tip, 8, 7.5), bar((74, 38), tip, 12, 7.5), 3)
    line = join(line, bar((80, 22), (143, 11), 12, 8), 4)
    line = join(line, bar((143, 0), (143, 11), 8, 8), 4)
    u = np.clip((q - 55) / (r - 70), 0, 1)
    front = face - 4 - dish * (1 - u) ** 1.5
    # each bar has a ridge down its middle and falls off to both sides
    f = both(line, np.maximum(b.z - front + 0.62 * np.clip(line + 8, 0, None), front - 44 + 12 * u - b.z), 2.5)
    low = face - 4 - dish
    f = join(f, both(q - 72, np.maximum(b.z - low + 2, low - 52 - b.z), 8), 10)
    f = both(f, q - r + 8, 1.5)
    # wells for the nuts, between the bridges
    n = (np.arctan2(b.y, b.x) - np.pi / 2) % (2 * np.pi / 5) - np.pi / 5
    f = cut(f, np.maximum(np.hypot(q * np.cos(n) - 57, q * np.sin(n)) - 14, low - 20 - b.z), 3)
    f = cut(f, np.maximum(np.abs(q - 33) - 1.0, low - 4 - b.z), 0.8)
    ends = np.pi / 2 + np.pi / 5 + np.arange(5) * 2 * np.pi / 5
    nuts = [spin([(0, 9), (6, 8), (9, 5), (10, -18)], at=(57 * np.cos(k), 57 * np.sin(k), low - 8), sides=6) for k in ends]
    return skin(b, f, 34000), glue(*nuts)
