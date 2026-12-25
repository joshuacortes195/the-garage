# a dodge challenger srt hellcat widebody. x runs toward the front with zero halfway between the axles, y up from the ground, z out to the right. millimetres
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from bits import cup, handle, mirror, tag
from inside import cabin, hollow
from mesh import glue, light, moved, pair, skin, spin, write
from solid import Block, Sheet, both, curve, cut, join, ramp, rod, rounded
from wheels import barrel, brake, tire, twin

AXLE = 1475.0
HUB = 361.0
TRACK = 846.0
GAP = 3.0


# a smooth line through measured spots. soft blurs it a little (in mm), so its bend never jumps and reflections flow
def line(*spots, soft=60):
    p = np.array(sorted(spots), float)
    f = PchipInterpolator(p[:, 0], p[:, 1])
    v = np.arange(p[0, 0] - 4 * soft, p[-1, 0] + 4 * soft, soft / 12)
    a, b = f.derivative()(p[[0, -1], 0])
    y = f(np.clip(v, p[0, 0], p[-1, 0])) + a * np.minimum(v - p[0, 0], 0) + b * np.maximum(v - p[-1, 0], 0)
    s = CubicSpline(v, gaussian_filter1d(y, 12, mode="nearest"))
    return lambda q: s(np.clip(q, p[0, 0], p[-1, 0])).astype(np.float32)


# ---- the shape of the body, all read off the photos ----
WIDE = line((2330, 868), (1900, 922), (1475, 936), (800, 926), (100, 916), (-600, 930), (-1200, 954), (-1475, 958), (-2100, 942), (-2690, 900), soft=160)
SIDE = line((150, -62), (254, -42), (450, -10), (650, 0), (790, -4), (850, -10), (1200, -34), soft=50)
CREASE = line((2300, 790), (1475, 838), (300, 852), (-500, 866), (-900, 930), (-1500, 960), (-2300, 940), soft=160)
DECK = line((2400, 740), (2320, 776), (2260, 806), (2185, 838), (2007, 906), (1785, 956), (1340, 1000), (960, 1018), (500, 1000), (-300, 1004), (-900, 1050), (-1560, 1092), (-1864, 1098), (-2300, 1080), (-2560, 1052), (-2700, 1030), soft=40)
NOSE = line((900, 2215), (840, 2268), (790, 2312), (720, 2330), (600, 2334), (500, 2326), (420, 2306), (300, 2276), (200, 2262), soft=14)
TAIL = line((1100, -2540), (1050, -2575), (940, -2612), (820, -2655), (700, -2684), (590, -2690), (520, -2668), (430, -2634), (300, -2570), (200, -2500), soft=18)
ROOF = line((1120, 960), (1010, 1012), (640, 1180), (250, 1346), (60, 1394), (-140, 1418), (-400, 1430), (-700, 1420), (-950, 1384), (-1330, 1240), (-1600, 1112), (-1760, 1050), (-1900, 1000))


def half(x, y):
    up = np.clip(y - CREASE(x), -40, None)
    return WIDE(x) + SIDE(y) - 0.30 * (np.sqrt(up ** 2 + 90) + up) / 2 - 0.0005 * np.clip(up, 0, None) ** 2


def deck(x, z):
    # the hood has a raised middle, the trunk is nearly flat
    a = np.abs(z)
    front = ramp(500, 1100, x)
    return DECK(x) - (34 * front + 14) * (a / 800) ** 2 + 13 * front * ramp(640, 560, a) * ramp(2150, 1700, x)


def low(b, inset=0.0):
    f = both(np.abs(b.z) - half(b.x, b.y), b.y - deck(b.x, b.z), 120)
    f = both(f, b.x - NOSE(b.y) + 0.00019 * b.z ** 2, 210)
    f = both(f, TAIL(b.y) + 0.00012 * b.z ** 2 - b.x, 200)
    return f + inset


# where the black lower part of the tail begins
def hem(x):
    return 356 + 0.19 * np.clip(-2060 - x, 0, 400)


# windshield, roof and back glass are one long line, bowed across the car
def top(b, inset=0.0):
    x = b.x + 150 * (b.z / 720) ** 2 * ramp(-100, 600, b.x) - 90 * (b.z / 720) ** 2 * ramp(-700, -1300, b.x)
    slope_ = 1 / np.sqrt(1 + ((ROOF(x + 5) - ROOF(x - 5)) / 10) ** 2)
    f = (b.y - ROOF(x) + 26 * (b.z / 600) ** 2 * ramp(500, 0, b.x) * ramp(-1300, -900, b.x)) * slope_
    side = np.abs(b.z) - 812 + 0.56 * np.clip(b.y - 960, 0, None) + 0.00005 * np.clip(-900 - b.x, 0, None) ** 2
    f = both(f, side * 0.87, 74)
    # it ends inside the hood and the trunk
    return both(f, np.maximum(b.x - 1080, -1840 - b.x), 20) + inset


def body(b, inset=0.0):
    return join(low(b), top(b), 46) + inset


S = Sheet((-2800, 100), (2450, 1500), 4.0)
F = Sheet((-1080, 100), (1080, 1500), 3.0)


def look(b, field):
    x, y = np.broadcast_arrays(b.x[:, :, 0], b.y[:, :, 0])
    return S.read(field, x, y)[:, :, None]


def face(b, field):
    return F.read(field, *np.broadcast_arrays(b.z[0], b.y[0]))[None]


# from above
U = Sheet((-2800, -1080), (2450, 1080), 5.0)


def above(b, field):
    x, z = np.broadcast_arrays(b.x[:, 0, :], b.z[:, 0, :])
    return U.read(field, x, z)[:, None, :]


def shell(b, thick=20, shape=body):
    f = shape(b)
    return both(f, -f - thick, 1)


DOOR = rounded([(814, 860), (690, 958), (-594, 996), (-600, 850), (-514, 254), (814, 254)], [90, 60, 14, 200, 60, 40])
GLASS = rounded([(640, 962), (150, 1296), (-240, 1330), (-520, 1326), (-800, 1290), (-1010, 1106), (-594, 1000)], [20, 90, 300, 300, 90, 24, 40])
FRONT_OPEN = curve([(AXLE + 393 * np.cos(t), HUB + 393 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 40, endpoint=False)], 120)
REAR_OPEN = FRONT_OPEN - [2 * AXLE, 0]


# flares: a wide band around each wheel, with a leg down to the sill
def band(x, r, inner, outer):
    t = np.radians(np.linspace(8, 172, 40))
    return np.vstack([[(x + r + outer, 244)], np.column_stack([x + r * np.cos(t), HUB + r * np.sin(t)]), [(x - r - inner, 244)], [(x - 300, 244), (x + 300, 244)]])


FRONT_BAND = band(AXLE, 500, 84, -10)
REAR_BAND = band(-AXLE, 536, 24, 40)[::1]


# where the cabin starts and ends
ROOM = {"floor": 290, "belt": 950, "front": 890, "back": -1230, "back_top": -1640, "wall": 100}


def challenger(out):
    names = ("paint", "roof", "hood", "wing", "gloss", "trim", "glass", "dark", "chrome", "red", "amber", "lamp", "rubber", "plate", "frame", "seat", "dash", "carpet", "liner", "gauge", "screen", "mirror", "cover")
    parts = {k: [] for k in names}
    add = lambda name, *p: parts.setdefault(name, []).extend(p)
    door, glass_, f_open, r_open = (S.outline(o) for o in (DOOR, GLASS, FRONT_OPEN, REAR_OPEN))

    # ---- sides ----
    b = Block((-620, 240, 700), (830, 1010, 960), 4.0)
    f = both(shell(b), look(b, door) + GAP, 5)
    f = cut(f, look(b, glass_), 5)
    # the scoop behind the handle, with its own back wall
    scoop = cup(b, half, -443, 894)
    f = join(cut(f, scoop, 4), both(both(scoop - 5, -scoop, 1), b.z - half(b.x, b.y) + 1, 1), 1)
    add("paint", pair(skin(b, f, 18000, shape=body)))
    # front fender, between the door, the hood and the bumper
    fender = S.outline(rounded([(817, 254), (817, 862), (692, 962), (700, 1040), (2120, 1040), (2120, 480), (1900, 254)], [4, 90, 60, 4, 4, 4, 4]))
    lid = U.outline(rounded([(2196, -790), (2212, 0), (2196, 790), (1750, 838), (980, 826), (860, 700), (985, 0), (860, -700), (980, -826), (1750, -838)], [60, 900, 60, 200, 80, 40, 600, 40, 80, 200]))
    b = Block((690, 245, 560), (2130, 1045, 960), 4.5)
    f = both(shell(b), look(b, fender) + GAP / 2, 4)
    f = cut(f, np.maximum(above(b, lid) - GAP, 800 - b.y), 5)
    f = cut(f, look(b, f_open), 5)
    f = both(f, np.where(b.y > 940, b.z * 0 - 9 + 0 * b.x, -9), 1)
    add("paint", pair(skin(b, f, 15000, shape=body)))
    # back corner, up into the roof post
    rear = S.outline(rounded([(-597, 1000), (-603, 850), (-517, 254), (-2330, 254), (-2330, 700), (-2480, 900), (-2480, 1300), (-1150, 1330), (-1010, 1100)], [10, 200, 60, 4, 60, 60, 4, 4, 30]))
    trunk = U.outline(rounded([(-1660, -700), (-1700, 0), (-1660, 700), (-2100, 770), (-2520, 770), (-2720, 700), (-2720, -700), (-2520, -770), (-2100, -770)], [60, 900, 60, 200, 60, 4, 4, 60, 200]))
    back_glass = U.outline(rounded([(-930, -560), (-905, 0), (-930, 560), (-1540, 690), (-1610, 0), (-1540, -690)], [70, 900, 70, 80, 900, 80]))
    b = Block((-2490, 245, 0), (-505, 1345, 970), 5.0)
    f = both(shell(b), look(b, rear) + GAP / 2, 4)
    f = cut(f, look(b, glass_), 6)
    f = cut(f, np.maximum(above(b, trunk) - GAP, 1000 - b.y), 5)
    f = cut(f, np.maximum(above(b, back_glass), 1040 - b.y), 6)
    f = cut(f, look(b, r_open), 5)
    f = both(f, np.where(b.x < -2056, hem(b.x) + 2 - b.y, -9), 1)
    add("paint", pair(skin(b, f, 24000, shape=body)))
    # flares
    for x, o, hole, reach in ((AXLE, FRONT_BAND, f_open, 1004), (-AXLE, REAR_BAND, r_open, 1010)):
        g = np.asarray(o)
        b = Block((g[:, 0].min() - 8, 240, 800), (g[:, 0].max() + 8, HUB + 560, 1020), 4.0)
        d = look(b, S.outline(o))
        r = np.hypot(b.x - x, b.y - HUB)
        # proud at the opening, melting toward the body at the outside edge
        out_ = half(b.x, np.minimum(b.y, 860)) + 14 + (reach - half(b.x, np.minimum(b.y, 860)) - 14) * ramp(560, 400, r) ** 0.8 - 20 * ramp(420, 250, b.y)
        f = both(both(b.z - out_, d, 9), np.maximum(-look(b, hole), half(b.x, b.y) - 26 - b.z), 14)
        add("paint", pair(skin(b, f, 15000)))
    # sills
    b = Block((-1000, 168, 720), (1000, 262, 960), 4)
    f = both(both(b.z - 922 + 0.25 * np.clip(230 - b.y, 0, None), np.abs(b.y - 215) - 38, 12), np.maximum(740 - b.z, np.abs(b.x) - 985), 6)
    add("trim", pair(skin(b, f, 3000)))
    # windows with a dark edge
    b = Block((-1030, 950, 560), (670, 1345, 880), 3.4)
    d = look(b, glass_)
    f = body(b, 8)
    add("glass", pair(skin(b, both(both(f, -f - 16, 1), d - 6, 1), 7000, shape=lambda q: body(q, 8))))
    f = body(b, 1)
    ring = np.maximum(d - 5, -d - 14)
    post = both(np.abs(b.x + 500 + 0.10 * (b.y - 1000)) - 26, d, 1)
    add("gloss", pair(skin(b, both(both(f, -f - 10, 1), np.minimum(ring, post), 3), 14000)))
    # dark behind every gap
    b = Block((-2620, 190, 0), (2240, 1400, 940), 18)
    f = body(b, 40)
    f = cut(f, np.maximum(np.minimum(np.hypot(b.x - AXLE, b.y - HUB), np.hypot(b.x + AXLE, b.y - HUB)) - 402, 600 - b.z), 10)
    # room for the grille and the tail lights
    f = cut(f, np.maximum(2130 - b.x, np.abs(b.y - 700) - 110), 5)
    f = both(f, 220 - b.y, 10)
    f = hollow(f, b, body, **ROOM)
    add("dark", pair(skin(b, f, 12000)))

    # ---- hood, roof and trunk ----
    b = Block((850, 780, -860), (2220, 1050, 860), 5.0)
    f = both(shell(b), above(b, lid) + GAP / 2, 4)
    f = both(f, 800 - b.y, 2)
    # two scoops looking forward
    a = np.abs(b.z)
    scoop = both(np.abs(a - 354) - 172 + 0.10 * np.abs(b.x - 1950), np.abs(b.x - 1935) - 62, 60)
    swell = 26 * ramp(260, 120, np.abs(a - 354)) * ramp(1400, 1830, b.x) * ramp(2010, 1900, b.x)
    f2 = body(b) - swell
    f = both(both(f2, -f2 - 22, 1), np.maximum(above(b, lid) + GAP / 2, 800 - b.y), 4)
    f = cut(f, scoop, 14)
    add("hood", skin(b, f, 26000, shape=lambda q: body(q) - 26 * ramp(260, 120, np.abs(np.abs(q.z) - 354)) * ramp(1400, 1830, q.x) * ramp(2010, 1900, q.x)))
    b = Block((1850, 850, 160), (2020, 990, 550), 3)
    f = body(b) + 16
    f = both(both(f, -f - 12, 1), both(np.abs(b.z - 354) - 180 + 0.10 * np.abs(b.x - 1950), np.abs(b.x - 1935) - 70, 60), 2)
    add("gloss", pair(skin(b, f, 1500)))
    screen = U.outline(rounded([(955, -650), (1050, 0), (955, 650), (260, 540), (290, 0), (260, -540)], [60, 900, 60, 70, 900, 70]))
    b = Block((-1160, 1090, -720), (560, 1445, 720), 5.0)
    f = shell(b)
    f = cut(f, above(b, screen), 7)
    f = cut(f, above(b, back_glass), 7)
    f = cut(f, look(b, glass_), 6)
    f = both(f, np.maximum(look(b, rear) * -1 + GAP / 2, 1290 - b.y - 60 * ramp(-200, 200, b.x) - 200 * ramp(-480, -520, b.x)), 3)
    f = cut(f, np.maximum(np.abs(np.abs(b.z) - 560 + 0.02 * np.abs(b.x + 300)) - 3, -body(b) - 8), 2)
    add("roof", skin(b, f, 16000, shape=body))
    # front posts
    b = Block((140, 950, 500), (1010, 1345, 850), 4.2)
    f = shell(b)
    f = cut(f, above(b, screen), 7)
    f = cut(f, look(b, glass_), 6)
    f = both(f, np.maximum(1290 - 60 * ramp(-200, 200, b.x) - b.y, -9) * -1 + 0 * b.x, 2)
    f = both(f, -look(b, door) * 1.0 + GAP, 3)
    f = cut(f, np.maximum(above(b, lid) - GAP, -9), 3)
    f = both(f, np.where(b.x > 690, 965 + 30 - b.y, -9), 1)
    add("paint", pair(skin(b, f, 5000, shape=body)))
    for o, lo, hi, n in ((screen, (230, 950, -700), (1080, 1370, 700), 5000), (back_glass, (-1640, 1030, -720), (-880, 1420, 720), 5000)):
        b = Block(lo, hi, 5)
        d = above(b, o)
        f = body(b, 10)
        add("glass", skin(b, both(both(f, -f - 14, 1), d - 5, 1), n, shape=lambda q: body(q, 10)))
        f = body(b, 3)
        add("rubber", skin(b, both(both(f, -f - 10, 1), np.maximum(d - 6, -d - 26), 4), n, shape=lambda q: body(q, 3)))
    holes = lambda q: np.minimum(np.minimum(look(q, glass_), above(q, screen)), above(q, back_glass) + np.where(q.x > -860, 200, 0))
    cabin(add, body, holes, **ROOM, hip=(-250, 520, 365), rear=(-1010, 540, 1120), wheel=(300, 865, -365), dash=(500, 935), wide=900, view=(395, 1225), top=1450)
    # cowl and wipers
    b = Block((820, 930, -760), (1100, 1040, 760), 4)
    f = body(b, 12)
    f = both(both(f, -f - 10, 1), np.maximum(-above(b, screen) - 4, above(b, lid) * -1 - 6), 2)
    add("trim", skin(b, f, 3500))
    for z0 in (60, 620):
        spots = [np.array([x, 0, z]) for x, z in ((960, z0 - 40), (930, z0 - 330), (905, z0 - 620))]
        for p in spots:
            p[1] = ROOF(p[0] + 150 * (p[2] / 720) ** 2) + 9
        for a, c in zip(spots[:-1], spots[1:]):
            b = Block(np.minimum(a, c) - 16, np.maximum(a, c) + 16, 3)
            add("trim", skin(b, rod(b.x, b.y, b.z, a, c, 7, 6, flat=False), 600))
    b = Block((-2600, 940, -790), (-1640, 1120, 790), 5)
    f = both(shell(b), above(b, trunk) + GAP / 2, 4)
    f = both(f, 965 - b.y, 3)
    add("paint", skin(b, f, 10000, shape=body))

    # ---- nose ----
    brow = F.outline(rounded([(-862, 782), (-500, 790), (500, 790), (862, 782), (872, 640), (560, 610), (500, 634), (-500, 634), (-560, 610), (-872, 640)], [46, 200, 200, 46, 60, 60, 60, 60, 60, 60]))
    mouth = F.outline(rounded([(-600, 424), (600, 424), (520, 300), (-520, 300)], [24, 24, 60, 60]))
    side_in = F.outline(rounded([(628, 412), (762, 412), (756, 318), (672, 318)], [22, 22, 24, 30]))
    b = Block((1880, 205, -950), (2345, 880, 950), 5.0)
    f = shell(b, 26)
    f = both(f, np.where(b.y > 790, above(b, lid) * -1 + GAP / 2, -9), 4)
    f = both(f, np.maximum(-look(b, fender) + GAP / 2, 238 - b.y), 4)
    f = cut(f, np.maximum(look(b, S.outline(FRONT_BAND)) - 2, -9), 4)
    f = cut(f, np.maximum(face(b, brow), 2000 - b.x), 16)
    f = cut(f, np.maximum(face(b, mouth), 2000 - b.x), 18)
    d = np.minimum(face(b, side_in), face(b, side_in[::-1]))
    f = cut(f, np.maximum(d, 2000 - b.x), 14)
    add("paint", skin(b, f, 34000, shape=body))
    # brick pattern mesh behind both openings
    for field, y0, y1, w, deep, n in ((brow, 604, 800, 880, 78, 26000), (mouth, 290, 432, 612, 50, 16000)):
        b = Block((2060, y0, -w), (2300, y1, w), 3.4)
        at = NOSE(b.y) - 0.00019 * b.z ** 2 - deep
        row = np.floor(b.y / 17)
        bars = np.minimum(np.abs((b.y / 17) % 1 - 0.5) * 17, np.abs(((b.z / 44) + 0.5 * (row % 2)) % 1 - 0.5) * 44)
        f = both(both(bars - 2.6, np.abs(b.x - at) - 5, 1), face(b, field) - 4, 1)
        if y0 > 500:
            f = both(f, np.abs(b.z) - 500, 1)
        add("trim", skin(b, f, n))
        b = Block((2000, y0, -w), (2290, y1, w), 6)
        at = NOSE(b.y) - 0.00019 * b.z ** 2 - deep - 16
        add("dark", skin(b, both(np.abs(b.x - at) - 6, face(b, field) - 7, 1), 1500))
        # the wall of the opening
        b = Block((2040, y0 - 8, -w - 10), (2345, y1 + 8, w + 10), 5)
        q, d = body(b), face(b, field)
        add("gloss", skin(b, both(both(q + 10, NOSE(b.y) - 0.00019 * b.z ** 2 - deep - 14 - b.x, 1), np.maximum(-d - 3, d - 7), 2), 5000))
    b = Block((2080, 300, 610), (2300, 425, 780), 3.4)
    at = NOSE(b.y) - 0.00019 * b.z ** 2 - 60
    bars = np.minimum(np.abs((b.y / 17) % 1 - 0.5) * 17, np.abs((b.z / 34) % 1 - 0.5) * 34) - 2.6
    add("trim", pair(skin(b, both(both(np.minimum(bars, b.x - at + 9), np.abs(b.x - at + 4) - 10, 1), face(b, side_in) - 4, 1), 2500)))
    # four round headlights. the outer pair glows around the edge
    for z, r in ((772, 80), (596, 74)):
        x = float(NOSE(np.array(712.0))) - 0.00019 * z ** 2 - 52
        at = (x, 712, z)
        add("gloss", pair(moved(spin([(r - 9, 6), (r + 4, 14), (r + 10, 10), (r + 13, 0), (r + 13, -50)], axis=0, sides=96), at)))
        # a stepped dark bowl, the light ring, then a bright ring around the projector
        add("gloss", pair(moved(spin([(r - 19, -12), (r - 25, -18), (r - 27, -26), (r - 32, -28), (r - 33, -36), (r - 38, -38), (r - 39, -48)], axis=0, sides=96, crisp=0.9), at)))
        add("lamp", pair(moved(spin([(r - 19, -12), (r - 18, -3), (r - 14, 1), (r - 11, -2), (r - 10, -14)], axis=0, sides=96), at)))
        add("chrome", pair(moved(spin([(30, -44), (31, -26), (34, -22), (37, -24), (39, -48)], axis=0, sides=72), at)))
        add("lens", pair(moved(spin([(0, -16), (10, -17), (20, -21), (27, -28), (30, -38)], axis=0, sides=48, crisp=0.7), at)))
        add("chrome" if z < 700 else "gloss", pair(moved(spin([(r - 39, -48), (30, -50)], axis=0, sides=48), at)))
        add("cover", pair(moved(spin([(0, 17), (24, 16), (46, 13), (r - 14, 8), (r - 8, 4)], axis=0, sides=72, crisp=0.7), at)))
    # chin
    b = Block((1700, 150, 0), (2400, 262, 1010), 4.5)
    reach = 2352 - 0.00016 * b.z ** 2 - 40 * ramp(200, 245, b.y)
    f = both(b.x - reach, b.z - 968 + 0.00035 * np.clip(b.x - 1900, 0, None) ** 2 * 0 - 0.06 * np.clip(b.x - 1900, -60, 0), 260)
    f = both(f, np.maximum(b.y - 246 - 40 * ramp(1990, 1900, b.x) * 0, 172 - b.y), 10)
    f = both(f, np.maximum(1905 - b.x, -both(b.x - reach + 120, b.z - 850, 260)), 6)
    add("trim", pair(skin(b, f, 8000)))
    # side markers
    b = Block((1960, 440, 700), (2200, 500, 960), 3)
    f = body(b, -3)
    add("amber", pair(skin(b, both(both(f, -f - 8, 1), both(np.abs(b.y - 470) - 13, np.abs(b.x - 2085) - 74, 8), 2), 1500)))
    tag(add, 2339, 525, 1)

    # ---- tail ----
    panel = F.outline(rounded([(-858, 936), (858, 936), (876, 722), (-876, 722)], [70, 70, 60, 60]))
    b = Block((-2705, 380, -950), (-2200, 1090, 950), 5.0)
    f = shell(b, 26)
    f = both(f, np.where(b.y > 975, above(b, trunk) * -1 + GAP / 2, -9), 4)
    f = both(f, np.maximum(-look(b, rear) + GAP / 2, hem(b.x) + 2 - b.y), 4)
    f = cut(f, np.maximum(look(b, S.outline(REAR_BAND)) - 2, -9), 4)
    f = cut(f, np.maximum(face(b, panel), b.x + 2350), 10)
    f = cut(f, np.maximum(both(np.abs(b.z) - 285 + 0.35 * (b.y - 420), np.abs(b.y - 480) - 78, 16), -body(b) - 16), 10)
    add("paint", skin(b, f, 26000, shape=body))
    b = Block((-2700, 715, -890), (-2280, 945, 890), 4.5)
    q = body(b, 9)
    add("gloss", skin(b, both(both(q, -q - 16, 1), face(b, panel) - 5, 2), 9000, shape=lambda p: body(p, 9)))
    # two lit loops on each side, split in the middle
    for z0, z1 in ((520, 824), (212, 512)):
        o = F.outline(rounded([(z0, 878), (z1, 878), (z1, 764), (z0, 764)], [10 if z0 > 400 else 30, 40 if z1 > 700 else 10, 40 if z1 > 700 else 10, 10 if z0 > 400 else 30]))
        b = Block((-2700, 755, z0 - 8), (-2280, 888, z1 + 8), 3.0)
        q, d = body(b, 3), face(b, o)
        # bright along the bottom, thinner on top
        inner = both(np.abs(b.y - 832) - 24, np.maximum(z0 + (30 if z0 < 400 else 4) - b.z, b.z - z1 + (34 if z1 > 700 else 4)), 10)
        add("red", pair(skin(b, both(both(q, -q - 12, 1), np.maximum(d, -inner), 4), 5000)))
        q = body(b, 7)
        add("deep", pair(skin(b, both(both(q, -q - 6, 1), inner - 2, 2), 1200)))
    # the black lower part, with red markers and two wide tips
    b = Block((-2660, 205, -900), (-2050, 460, 900), 5)
    f = both(body(b, 4), 238 - b.y, 24)
    f = both(f, np.maximum(b.y - hem(b.x) + 2, b.x + 2062), 5)
    f = cut(f, np.maximum(np.hypot(b.x + AXLE, b.y - HUB) - 560, 600 - np.abs(b.z)), 5)
    add("trim", skin(b, f, 9000))
    b = Block((-2660, 385, 440), (-2540, 425, 700), 3)
    f = body(b, 0)
    add("red", pair(skin(b, both(both(f, -f - 10, 1), both(np.abs(b.y - 404) - 11, np.abs(b.z - 566) - 112, 6), 2), 1200)))
    for s in (1, -1):
        b = Block((-2590, 206, s * 556 - 124), (-2380, 296, s * 556 + 124), 3)
        pipe = both(np.abs(b.y - 252) - 32, np.abs(b.z - s * 556) - 112, 34)
        f = both(cut(pipe, np.maximum(pipe + 5, b.x + 2480), 1), np.maximum(-2566 - b.x, b.x + 2390), 3)
        add("chrome", skin(b, f, 3000))
    tag(add, float(TAIL(np.array(484.0))) - 6, 484, -1)
    # side markers at the back
    b = Block((-2480, 520, 780), (-2220, 575, 960), 3)
    f = body(b, -3)
    add("red", pair(skin(b, both(both(f, -f - 8, 1), both(np.abs(b.y - 548) - 12, np.abs(b.x + 2350) - 96, 8), 2), 1500)))
    # spoiler
    b = Block((-2700, 1030, 0), (-2060, 1130, 860), 4)
    rise = 1104 + 0.02 * np.clip(-2300 - b.x, 0, None) - 0.00003 * b.z ** 2
    f = both(b.y - rise, np.maximum(b.z - 832, -2640 + 0.00010 * b.z ** 2 - b.x), 18)
    f = both(f, np.maximum(b.x + 2360 + 260 * ramp(690, 830, b.z) * -1 + 0 * b.y, rise - 22 - 40 * ramp(-2560, -2420, b.x) - b.y), 10)
    f = np.minimum(f, both(both(b.y - rise + 6, 1030 - b.y, 4), np.maximum(np.abs(b.x + 2450) - 60, b.z - 800), 14))
    add("wing", pair(skin(b, f, 8000)))

    # ---- small things ----
    handle(add, half, -443, 894)
    # race car fuel cap, only on the left
    cap = spin([(0, 10), (52, 11), (56, 8), (60, 14), (74, 13), (79, 4), (79, -20)], axis=2, sides=72, crisp=0.8)
    lean = np.radians(-24)
    p, n = cap["pos"].copy(), cap["nor"].copy()
    for v in (p, n):
        v[:, 1], v[:, 2] = v[:, 1] * np.cos(lean) - v[:, 2] * np.sin(lean), v[:, 1] * np.sin(lean) + v[:, 2] * np.cos(lean)
    cap = {"pos": (p + [-1560, 1000, float(half(np.array(-1560.0), np.array(1000.0))) - 2]) * [1, 1, -1], "nor": n * [1, 1, -1], "tri": cap["tri"][:, ::-1]}
    add("gloss", cap)
    # mirrors
    mirror(add, (610, 1096, 976), foot=(24, -92, -200))
    # floor and axles
    b = Block((-2350, 150, 0), (2200, 330, 860), 14)
    f = both(both(np.abs(b.x) - 2280, b.z - 690, 40), np.abs(b.y - 235) - 50, 24)
    f = np.minimum(f, np.minimum(np.hypot(b.x - AXLE, b.y - 330) - 50, np.hypot(b.x + AXLE, b.y - 330) - 50) + np.where(b.z > 760, 99, 0))
    add("dark", pair(skin(b, f, 4000)))

    done = {k: glue(*v) for k, v in parts.items() if v}
    rubber = tire(305, 35, 20)
    done["wheels"] = glue(*[pair(moved(rubber, (x, HUB, TRACK))) for x in (AXLE, -AXLE)])
    light(done, shadow=f"{out}/challenger-shade.png")
    del done["wheels"]
    write(f"{out}/challenger.glb", done)

    front = 132
    disc, cal = brake(390, front - 64)
    write(f"{out}/challenger-wheel.glb", light({"tire": rubber, "rim": glue(twin(20, front, n=5, spread=0.205, bar=11, dish=40, hub=74, turn=np.pi / 2), barrel(20, 11, front)), "disc": disc, "caliper": cal,
                                                "gloss": spin([(0, front - 36), (28, front - 37), (33, front - 41), (34, front - 54)], sides=40)}, ground=-2000))


if __name__ == "__main__":
    challenger(sys.argv[1] if len(sys.argv) > 1 else ".")
