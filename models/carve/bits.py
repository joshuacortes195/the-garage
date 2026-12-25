# small parts every car has: mirrors, door handles, license plates, light covers. millimetres
import numpy as np

from inside import soft
from mesh import brick, glue, moved, skin, spin
from solid import Block, both, cut, join, ramp, rod


# a door mirror: shell, black foot, glass set into the back and a turn light on the front edge
def mirror(add, at, size=(62, 70, 104), foot=(20, -70, -120), color="paint", light="amber", glass="mirror"):
    x, y, z = at
    a, h, w = size
    b = Block((x - a - 40, y - h - 60, z - w - 60), (x + a + 40, y + h + 20, z + w + 20), 2.6)
    # fuller toward the car, flat at the back
    u, v, s = (b.x - x) / (a * 1.15), (b.y - y) / (h * (1 - 0.10 * (b.z - z) / w)), (b.z - z) / w
    f = ((np.abs(u) ** 2.4 + np.abs(v) ** 3.2 + np.abs(s) ** 3.2) ** (1 / 3) - 1) * h
    f = both(f, x - a * 0.62 - b.x, 9)
    # the hollow behind the glass
    pocket = np.maximum(((np.abs(v) ** 3.6 + np.abs(s) ** 3.6) ** (1 / 3.6) - 0.88) * h, b.x - x + a * 0.62 - 12)
    f = cut(f, pocket, 3)
    # a seam where the black lower half starts
    seam = y - h * 0.42 + 0.06 * (b.x - x)
    add(color, side_pair(skin(b, both(f, seam + 0.8 - b.y, 1.5), 7000)))
    base = both(both(f, b.y - seam + 0.8, 1.5), 0 * b.x - 9, 0)
    c = Block((x - 70, y + foot[1] - 30, z + foot[2] - 40), (x + 90, y - h * 0.3, z + 30), 2.8)
    arm = both(rod(c.x, c.y, c.z, (x + foot[0], y + foot[1], z + foot[2]), (x + 6, y - h * 0.72, z - w * 0.45), 30, 26, flat=False), np.abs(c.x - x - foot[0] * 0.6) - 36, 14)
    add("trim", side_pair(skin(b, base, 3500)), side_pair(skin(c, arm, 2500)))
    p = Block((x - a * 0.62 + 2, y - h, z - w), (x - a * 0.62 + 12, y + h, z + w), 2.4)
    q = ((np.abs((p.y - y) / h) ** 3.6 + np.abs((p.z - z) / w) ** 3.6) ** (1 / 3.6) - 0.86) * h
    add(glass, side_pair(skin(p, both(q, np.abs(p.x - x + a * 0.62 - 7) - 2.2, 1), 900)))
    if light:
        t = both(np.abs(b.y - y + h * 0.18) - 3.2, np.abs(b.z - z - w * 0.35) - w * 0.5, 3)
        add(light, side_pair(skin(b, both(both(f - 0.8, -f - 5, 1), np.maximum(t, x - b.x), 1), 1500)))


def side_pair(p):
    from mesh import pair
    return pair(p)


# a pull handle over a scooped cup, with a lock beside it. half gives how far out the door is at a spot
def handle(add, half, x, y, long=190, color="paint", out=30, key=True):
    b = Block((x - long / 2 - 30, y - 45, float(half(np.array(x), np.array(y))) - 40), (x + long / 2 + 30, y + 45, float(half(np.array(x), np.array(y))) + out + 14), 2.2)
    w = half(b.x, b.y)
    u = (b.x - x) / (long / 2)
    # the bar bows out in the middle and its ends turn into the door
    mid = w + out - 9 * u ** 2 - 26 * ramp(0.80, 1.05, np.abs(u))
    bar = both(both(np.abs(b.y - y - 2 * u ** 2) - 13 + 2 * u ** 2, np.abs(b.z - mid) - 7.5, 10), np.abs(u) * long / 2 - long / 2, 10)
    ends = both(both(np.abs(np.abs(b.x - x) - long / 2 + 15) - 14, np.abs(b.y - y) - 12, 8), np.maximum(w - 6 - b.z, b.z - mid - 5), 6)
    add(color, side_pair(skin(b, join(bar, ends, 8), 6000)))
    if key:
        add("chrome", side_pair(moved(spin([(0, 2.4), (6, 2.4), (7.5, 1.6), (8, -3)], sides=32), (x - long / 2 - 16, y, float(half(np.array(x - long / 2 - 16.0), np.array(float(y)))) + 1))))


# the scoop a handle sits over, to cut out of the door
def cup(b, half, x, y, deep=17, wide=66, high=25):
    w = half(b.x, b.y)
    return (np.sqrt(((b.x - x) / wide) ** 2 + ((b.y - y) / high) ** 2 + ((b.z - w - 3) / (deep + 3)) ** 2) - 1) * deep


# a us size license plate in a thin frame, with its two top bolts. way is 1 for the front of the car
def tag(add, x, y, way, lean=0.0):
    b = Block((-8, -84, -160), (8, 84, 160), 2.0)
    d = soft(0 * b.x, b.y, b.z, (99, 76, 152), 12)
    parts = {"plate": brick((-1.6, -75, -151), (1.6, 75, 151), 1), "gloss": skin(b, both(both(d - 3, -d - 5, 1), np.abs(b.x - 1) - 4, 2.5), 3500)}
    parts["chrome"] = glue(*[moved(spin([(0, 5), (4, 4.6), (6.5, 2.4), (7, 0)], axis=0, sides=24), (1.5, 62, z)) for z in (-89, 89)])
    c, s = np.cos(lean), np.sin(lean)
    for k, p in parts.items():
        p["pos"], p["nor"] = (np.column_stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c, v[:, 2]]) for v in (p["pos"], p["nor"]))
        if way < 0:
            p["pos"], p["nor"] = p["pos"] * [-1, 1, -1], p["nor"] * [-1, 1, -1]
        add(k, moved(p, (x, y, 0)))
