# extra wheels to pick from, each one carved for the size a car already rides on. millimetres
import sys

import numpy as np

from mesh import glue, light, skin, spin, write
from solid import Block, both, cut, join, ramp, rod
from wheels import barrel, brake, chunky, tire


# folds the wheel into n equal slices. gives the distance from the middle, and along and across the nearest spoke
def slices(b, n, turn=np.pi / 2):
    q, a = np.hypot(b.x, b.y), np.arctan2(b.y, b.x) - turn
    a = (a + np.pi / n) % (2 * np.pi / n) - np.pi / n
    return q, q * np.cos(a), q * np.sin(a)


# lug nuts sitting in their wells, and a plain cap over the middle
def nuts(low, r=57, n=5, turn=np.pi / 2):
    a = turn + np.arange(n) * 2 * np.pi / n
    return glue(*[spin([(0, 9), (6, 8), (9, 5), (10, -18)], at=(r * np.cos(k), r * np.sin(k), low - 6), sides=6) for k in a])


def cap(low, r=30):
    return spin([(0, low + 5), (r - 6, low + 4), (r - 1, low + 1), (r, low - 20)], sides=64)


# drills the wells for the nuts
def wells(f, b, low, r=57, n=5, turn=np.pi / 2, wide=14):
    _, p, s = slices(b, n, turn)
    f = cut(f, np.maximum(np.hypot(p - r, s) - wide, low - 20 - b.z), 3)
    # and the hole the cap sits in
    return cut(f, np.maximum(np.hypot(b.x, b.y) - 32, low - 16 - b.z), 2)


# six thick flat spokes that get wide again at the rim, like a volk te37
def six(rim, face, dish):
    r = rim * 25.4 / 2
    b = Block((-r, -r, face - 96), (r, r, face + 6), 2.4)
    q, p, s = slices(b, 6)
    u = np.clip((q - 60) / (r - 74), 0, 1)
    wide = 25 + 9 * ramp(0.45, 0, u) + 12 * ramp(0.72, 1, u) ** 1.4
    # flat on top, sloping down toward the hub, with a cut edge along both sides
    front = face - 5 - dish * (1 - u) ** 1.25
    side = np.abs(s) - wide
    f = both(both(side, 8 - p, 4), np.maximum(b.z - front, front - 40 + 10 * u - b.z), 2)
    f = both(f, (side + 0.9 * (b.z - front) + 7) * 0.74, 2)
    low = face - 5 - dish
    f = join(f, both(q - 80, np.maximum(b.z - low, low - 52 - b.z), 6), 22)
    f = both(f, q - r + 8, 1.5)
    # rounds the corner where a spoke meets the rim
    f = join(f, both(np.maximum(r - 26 - q, q - r + 8), np.maximum(b.z - face + 9, face - 40 - b.z), 4), 24)
    f = wells(f, b, low)
    return glue(skin(b, f, 26000)), None, nuts(low), cap(low, 31)


# five spokes that split into a y close to the hub, like a bbs sr
def fork_y(rim, face, dish):
    r = rim * 25.4 / 2
    b = Block((-r, -r, face - 96), (r, r, face + 6), 2.4)
    q, p, s = slices(b, 5, -np.pi / 2)
    s = np.abs(s)
    end = ((r - 6) * np.cos(np.radians(17.5)), (r - 6) * np.sin(np.radians(17.5)))
    bar = lambda m, n, w0, w1: rod(p, s, p * 0, (*m, 0), (*n, 0), w0, w1, flat=False)
    line = join(bar((40, 0), (96, 4), 21, 15), bar((96, 6), end, 13, 11), 20)
    u = np.clip((q - 60) / (r - 74), 0, 1)
    front = face - 4 - dish * (1 - u) ** 1.7
    # a soft round top
    f = both(line, np.maximum(b.z - front + 0.022 * np.clip(line + 14, 0, None) ** 2, front - 44 + 14 * u - b.z), 7)
    low = face - 4 - dish
    f = join(f, both(q - 70, np.maximum(b.z - low, low - 54 - b.z), 8), 18)
    f = both(f, q - r + 8, 1.5)
    f = join(f, both(np.maximum(r - 22 - q, q - r + 8), np.maximum(b.z - face + 8, face - 36 - b.z), 4), 14)
    f = wells(f, b, low, turn=np.pi / 2)
    return skin(b, f, 28000), None, nuts(low), cap(low, 31)


# an off road wheel: short spokes with round ended windows, and a bolted ring that clamps the tire, like a kmc impact
def ring(rim, face, dish):
    r = rim * 25.4 / 2
    b = Block((-r - 14, -r - 14, face - 96), (r + 14, r + 14, face + 12), 2.4)
    q, p, s = slices(b, 10, np.pi / 2 + np.pi / 10)
    edge = r - 30
    # one window in every slice, wider at the outside
    half = np.clip(0.325 * p - 14, 4, None)
    window = both(both((np.abs(s) - half) * 0.96, 92 - p, 9), q - edge + 8, 9)
    front = face - 14 - dish * (1 - np.clip((q - 80) / (edge - 80), 0, 1)) ** 1.3
    f = both(q - edge - 4, np.maximum(b.z - front, front - 42 - b.z), 4)
    f = cut(f, window, 6)
    low = face - 14 - dish
    f = join(f, both(q - 86, np.maximum(b.z - low - 4, low - 50 - b.z), 6), 10)
    f = wells(f, b, low + 4, 63.5)
    # the ring, with a notch between every pair of bolts
    q2, p2, s2 = slices(b, 20)
    band = both(np.maximum(edge - 6 - q, q - r - 10), np.maximum(b.z - face - 5, face - 18 - b.z), 4)
    _, p3, s3 = slices(b, 20, np.pi / 2 + np.pi / 20)
    band = cut(band, both(both(np.abs(s3) - 13, np.abs(p3 - r - 6) - 9, 4), face - 4 - b.z, 1), 3)
    a = np.pi / 2 + np.arange(20) * np.pi / 10
    bolts = [spin([(0, 7), (5.5, 6.6), (7, 5), (7, 0), (9.5, 0), (9.5, -3)], at=((r - 13) * np.cos(k), (r - 13) * np.sin(k), face + 5), sides=6) for k in a]
    return skin(b, f, 26000), skin(b, band, 18000), glue(*bolts, nuts(low + 4, 63.5)), cap(low, 34)


# which wheel goes on which car: the design, its size, where its face sits, and the tire and brake it shares with the first wheel
SETS = {
    "g63-six": (six, 22, 10, 118, 44, lambda: tire(295, 40, 22), (400, 62)),
    "wrangler-ring": (ring, 17, 7.5, 86, 26, lambda: chunky(285, 70, 17), (330, 70)),
    "challenger-six": (six, 20, 11, 132, 46, lambda: tire(305, 35, 20), (390, 64)),
    "challenger-y": (fork_y, 20, 11, 132, 40, lambda: tire(305, 35, 20), (390, 64)),
    "mustang-six": (six, 19, 9.5, 118, 40, lambda: tire(275, 40, 19), (380, 58)),
    "mustang-y": (fork_y, 19, 9.5, 118, 34, lambda: tire(275, 40, 19), (380, 58)),
    "raptor-ring": (ring, 17, 8.5, 108, 44, lambda: chunky(318, 76, 17), (350, 74)),
    "raptor-six": (six, 17, 8.5, 108, 44, lambda: chunky(318, 76, 17), (350, 74)),
    "skyline-six": (six, 18, 9, 112, 38, lambda: tire(245, 40, 18), (324, 56)),
    "skyline-y": (fork_y, 18, 9, 112, 32, lambda: tire(245, 40, 18), (324, 56)),
}


def wheel(name, out):
    make, rim, width, front, dish, rubber, (disc_size, behind) = SETS[name]
    rim_, lip, bolts, middle = make(rim, front, dish)
    disc, cal = brake(disc_size, front - behind)
    parts = {"tire": rubber(), "rim": glue(rim_, barrel(rim, width, front)), "chrome": bolts, "gloss": middle, "disc": disc, "caliper": cal}
    if lip is not None:
        parts["lip"] = lip
    write(f"{out}/{name}.glb", light(parts, ground=-2000))


if __name__ == "__main__":
    for n in sys.argv[2:] or SETS:
        wheel(n, sys.argv[1])
