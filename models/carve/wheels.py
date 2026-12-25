# wheels and tires. a wheel stands upright in the x y plane with its face toward z, its middle at zero
import numpy as np

from mesh import glue, skin, spin
from solid import Block, both, cut, join, ramp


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
