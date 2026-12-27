# a seventh generation ford mustang gt. x runs toward the front with zero halfway between the axles, y up from the ground, z out to the right. millimetres
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from bits import cup, handle, mirror, tag
from inside import cabin, hollow
from mesh import glue, light, moved, pair, skin, spin, write
from solid import Block, Sheet, both, curve, cut, join, ramp, rod, rounded
from wheels import barrel, brake, tire, zigzag

AXLE = 1360.0
HUB = 339.0
FRONT_TRACK = 787.0
REAR_TRACK = 805.0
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
WIDE = line((2330, 890), (1900, 918), (1600, 934), (1360, 938), (1050, 922), (600, 899), (0, 886), (-500, 884), (-800, 900), (-1100, 932), (-1360, 934), (-1650, 936), (-2000, 925), (-2500, 890), soft=130)
SIDE = line((150, -62), (230, -50), (290, -34), (400, -16), (500, -6), (620, 0), (760, 0), (1200, -14), soft=50)
CREASE = line((2300, 660), (1800, 730), (1360, 800), (900, 790), (300, 770), (-500, 770), (-900, 800), (-1360, 850), (-1800, 850), (-2400, 830), soft=160)
DECK = line((2400, 580), (2320, 648), (2230, 710), (2090, 774), (1900, 838), (1700, 890), (1360, 946), (1000, 974), (600, 986), (0, 990), (-900, 1006), (-1500, 1026), (-1800, 1012), (-2100, 988), (-2300, 968), (-2500, 948), soft=50)
NOSE = line((800, 2180), (720, 2250), (680, 2272), (620, 2284), (500, 2290), (400, 2290), (300, 2296), (200, 2290), soft=14)
TAIL = line((1060, -2350), (1000, -2390), (960, -2402), (925, -2392), (880, -2366), (843, -2352), (835, -2354), (760, -2384), (710, -2402), (665, -2430), (640, -2438), (560, -2438), (480, -2430), (400, -2404), (300, -2334), (200, -2250), soft=7)
ROOF = line((1000, 780), (800, 882), (620, 972), (300, 1136), (50, 1248), (-120, 1304), (-300, 1332), (-500, 1346), (-700, 1338), (-909, 1310), (-1200, 1230), (-1500, 1120), (-1800, 1008), (-2000, 940))


# the sharp line low on the doors. the panel tucks in under it, then comes back out at the sill
TUCK = line((-1100, 430), (-989, 422), (-655, 408), (-354, 389), (164, 352), (515, 328), (705, 300), (934, 262), (1100, 240), soft=30)


S = Sheet((-2600, 100), (2450, 1450), 4.0)
F = Sheet((-1080, 100), (1080, 1450), 3.0)
U = Sheet((-2600, -1080), (2450, 1080), 5.0)
SCOOP = F.outline(rounded([(842, 566), (560, 572), (520, 480), (420, 364), (490, 268), (520, 246), (800, 262), (872, 340)], [40, 40, 60, 30, 30, 30, 50, 50]))


def half(x, y):
    up = np.clip(y - CREASE(x), -40, None)
    under = TUCK(x) - y
    tuck = 13 * ramp(0, 15, under) * ramp(120, 25, under) * ramp(-1040, -900, x) * ramp(980, 860, x)
    # the muscle over the back wheel, the waist in front of it, and a small lip around each wheel
    hump = 22 * np.exp(-((x + 1330) / 400) ** 2 - ((y - 770) / 130) ** 2) + 9 * np.exp(-((x - 1360) / 380) ** 2 - ((y - 740) / 90) ** 2)
    waist = 24 * np.exp(-((x + 840) / 210) ** 2 - ((y - 560) / 170) ** 2)
    lip = sum(7 * np.exp(-((np.hypot(x - a, y - HUB) - 384) / 20) ** 2) for a in (AXLE, -AXLE)) * ramp(230, 300, y)
    return WIDE(x) + hump - waist + lip - tuck + SIDE(y) - 0.26 * (np.sqrt(up ** 2 + 200) + up) / 2 - 0.0016 * np.clip(up, 0, None) ** 2


def deck(x, z):
    # fenders sit lower than the hood, the trunk is nearly flat
    a = np.abs(z)
    front = ramp(400, 1000, x)
    return DECK(x) - (30 * front + 24 + 26 * ramp(-1700, -2300, x)) * (a / 800) ** 2 + 10 * front * ramp(560, 470, a) * ramp(2200, 1700, x)


def low(b, inset=0.0):
    a = np.abs(b.z)
    f = both(a - half(b.x, b.y), b.y - deck(b.x, b.z), 84)
    f = both(f, (b.x - NOSE(b.y) + 0.00030 * a ** 2 + 330 * (a / 1000) ** 4) * 0.88, 100)
    if np.max(b.x) > 1740:
        # the corners of the bumper are scooped in around the side openings
        d = F.read(SCOOP, np.abs(b.z), b.y)
        f = f + 30 * ramp(4, -40, d) * ramp(1740, 1850, b.x)
    f = both(f, (TAIL(b.y) + 0.00013 * a ** 2 + 270 * (a / 1000) ** 4 - b.x) * 0.92, 90)
    return f + inset


# windshield, roof and back glass are one long line, bowed across the car
def top(b, inset=0.0):
    bow = (b.z / 660) ** 2
    x = b.x + 60 * bow * ramp(-100, 500, b.x) - 60 * bow * ramp(-700, -1300, b.x)
    tilt = 1 / np.sqrt(1 + ((ROOF(x + 5) - ROOF(x - 5)) / 10) ** 2)
    f = (b.y - ROOF(x) + 18 * (b.z / 560) ** 2 * ramp(300, -100, b.x) * ramp(-1500, -900, b.x)) * tilt
    side = np.abs(b.z) - 800 + 0.74 * np.clip(b.y - 940, -60, None) + 0.00020 * np.clip(-900 - b.x, 0, None) ** 2
    f = both(f, side * 0.80, 50)
    # it ends inside the hood and the trunk
    return both(f, np.maximum(b.x - 900, -1900 - b.x), 20) + inset


def body(b, inset=0.0):
    return join(low(b), top(b), 60) + inset




# reads a drawing made from the side, from the front and from above
def look(b, field):
    x, y = np.broadcast_arrays(b.x[:, :, 0], b.y[:, :, 0])
    return S.read(field, x, y)[:, :, None]


def face(b, field):
    return F.read(field, *np.broadcast_arrays(b.z[0], b.y[0]))[None]


def above(b, field):
    x, z = np.broadcast_arrays(b.x[:, 0, :], b.z[:, 0, :])
    return U.read(field, x, z)[:, None, :]


# half an outline, mirrored to the other side
def across(*right):
    return list(right) + [(-z, y) for z, y in right[::-1]]


def shell(b, thick=20, shape=body):
    f = shape(b)
    return both(f, -f - thick, 1)


# a honeycomb of open cells, how far each spot is from the nearest wall
def honeycomb(a, b, size=15.0, squash=0.62):
    b = b / squash
    w, h = size * 3 ** 0.5, size * 1.5
    best = None
    for k in (0, 1):
        u = (a + k * w / 2) % w - w / 2
        v = (b + k * h) % (2 * h) - h
        d = np.maximum(np.abs(u), np.abs(u) / 2 + np.abs(v) * 3 ** 0.5 / 2)
        best = d if best is None else np.minimum(best, d)
    return w / 2 - best


DOOR = rounded([(575, 936), (612, 800), (636, 690), (600, 365), (582, 254), (-478, 268), (-570, 330), (-640, 480), (-705, 640), (-757, 770), (-748, 860), (-708, 966)], [10, 60, 200, 60, 40, 60, 60, 200, 200, 60, 60, 6])
GLASS = rounded([(405, 958), (395, 984), (231, 1068), (-53, 1186), (-200, 1224), (-337, 1243), (-500, 1247), (-690, 1240), (-865, 1224), (-1080, 1168), (-1245, 1104), (-1185, 1042), (-1010, 1000), (-690, 966), (-58, 951)], [8, 14, 300, 300, 200, 200, 200, 200, 200, 200, 14, 40, 200, 300, 400])
ROUND = np.column_stack([np.cos(np.linspace(0, 2 * np.pi, 40, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 40, endpoint=False))]) * 378
FRONT_OPEN = curve(ROUND + [AXLE, HUB], 120)
REAR_OPEN = FRONT_OPEN - [2 * AXLE, 0]
HOOD = rounded([(2142, 0), (2118, 440), (2094, 600), (1986, 738), (1890, 768), (1600, 785), (1000, 752), (560, 700), (715, 0), (560, -700), (1000, -752), (1600, -785), (1890, -768), (1986, -738), (2094, -600), (2118, -440)], [900, 60, 60, 60, 200, 300, 300, 30, 900, 30, 300, 300, 200, 60, 60, 60])
SCREEN = rounded([(470, -650), (655, 0), (470, 650), (-50, 525), (-15, 0), (-50, -525)], [50, 900, 50, 50, 900, 50])
BACK = rounded([(-1015, -545), (-985, 0), (-1015, 545), (-1500, 545), (-1672, 500), (-1712, 0), (-1672, -500), (-1500, -545)], [50, 900, 50, 300, 50, 900, 50, 300])
TRUNK = rounded([(-1680, -510), (-1725, 0), (-1680, 510), (-2240, 648), (-2700, 652), (-2700, -652), (-2240, -648)], [30, 900, 30, 200, 4, 4, 200])


# where the black lower part of the tail starts, across the back and then down the side
BACK_HEM = PchipInterpolator([0, 262, 310, 384, 742, 770, 1100], [493, 493, 498, 542, 530, 518, 500])
SIDE_HEM = PchipInterpolator([-2600, -2290, -2246, -2124, -2087, -1803, -1600], [640, 560, 488, 314, 303, 259, 230])


def hem(b):
    return np.minimum(BACK_HEM(np.abs(b.z)), SIDE_HEM(b.x)).astype(np.float32)


# where the cabin starts and ends
ROOM = {"floor": 235, "belt": 925, "front": 760, "back": -1080, "back_top": -1500, "wall": 100}


def mustang(out):
    names = ("paint", "roof", "hood", "wing", "gloss", "trim", "glass", "dark", "chrome", "red", "amber", "lamp", "rubber", "plate", "frame", "seat", "dash", "carpet", "liner", "gauge", "screen", "mirror", "cover")
    parts = {k: [] for k in names}
    add = lambda name, *p: parts.setdefault(name, []).extend(p)
    door, glass_, f_open, r_open = (S.outline(o) for o in (DOOR, GLASS, FRONT_OPEN, REAR_OPEN))
    lid, screen, back_glass, trunk = (U.outline(o) for o in (HOOD, SCREEN, BACK, TRUNK))
    grille = F.outline(rounded(across((455, 688), (542, 516), (446, 407)), [16, 40, 40, 40, 40, 16]))
    mouth = F.outline(rounded(across((392, 360), (470, 252)), [14, 24, 24, 14]))
    side_in = F.outline(rounded([(809, 512), (719, 502), (690, 480), (592, 366), (668, 281), (797, 282), (848, 350)], [10, 16, 20, 14, 16, 20, 20]))
    lamp = F.outline(rounded([(912, 731), (733, 722), (600, 708), (519, 690), (580, 612), (601, 607), (821, 627), (893, 678)], [10, 200, 200, 8, 10, 10, 60, 40]))
    front_of = lambda b: 1700 - b.x
    # everything that opens up the front bumper, right side and left side
    ports = lambda b: np.maximum(np.minimum(np.minimum(face(b, grille), face(b, mouth)), np.minimum(face(b, side_in), face(b, side_in[::-1]))), front_of(b))
    lights = lambda b: np.maximum(np.minimum(face(b, lamp), face(b, lamp[::-1])), front_of(b))

    # ---- sides ----
    b = Block((-770, 245, 640), (650, 985, 960), 4.0)
    f = both(shell(b), look(b, door) + GAP / 2, 5)
    f = cut(f, look(b, glass_), 5)
    add("paint", pair(skin(b, cut(f, cup(b, half, -555, 792, wide=80), 4), 20000, shape=body)))
    # front fender, from the door to the headlight
    seam = S.outline(rounded([(570, 200), (570, 1010), (1760, 1010), (1760, 738), (1690, 610), (1690, 200)], [4, 4, 4, 4, 60, 4]))
    b = Block((540, 200, 560), (1960, 1000, 960), 4.5)
    f = both(shell(b), np.maximum(-look(b, door) + GAP / 2, look(b, seam) + GAP / 2), 4)
    f = cut(f, np.maximum(above(b, lid) - GAP, 690 - b.y), 5)
    f = cut(f, look(b, f_open), 6)
    f = cut(f, look(b, glass_), 5)
    f = both(f, 236 - b.y, 3)
    f = cut(f, np.maximum(above(b, screen), 940 - b.y), 5)
    add("paint", pair(skin(b, f, 18000, shape=body)))
    # back corner, up into the roof post and around to the bumper line
    b = Block((-2300, 236, 380), (-480, 1300, 960), 5.0)
    # the seam runs from the corner of the light down to the wheel
    bumper = lambda b: (b.x + 1938 + 2.18 * (b.y - 703)) / 2.4
    f = both(shell(b), np.maximum(-look(b, door) + GAP / 2, -bumper(b) + GAP / 2), 4)
    f = cut(f, look(b, glass_), 6)
    f = cut(f, np.maximum(above(b, trunk) - GAP, 850 - b.y), 5)
    f = cut(f, np.maximum(above(b, back_glass), 950 - b.y), 6)
    f = cut(f, look(b, r_open), 6)
    f = both(f, np.where(b.x < -1700, hem(b) + 2 - b.y, 238 - b.y), 1)
    f = both(f, 380 - b.z, 1)
    add("paint", pair(skin(b, f, 28000, shape=body)))
    # the strip of paint under the door
    b = Block((-640, 226, 740), (660, 420, 960), 4.0)
    f = both(shell(b), np.maximum(-look(b, door) + GAP / 2, np.maximum(236 - b.y, b.x - 566)), 3)
    f = both(f, -484 - b.x, 1)
    add("paint", pair(skin(b, f, 3000, shape=body)))
    # sills
    b = Block((-1010, 160, 700), (1010, 268, 960), 4)
    f = both(both(b.z - half(b.x, np.float32(262)) - 26 + 0.45 * np.clip(212 - b.y, 0, None), np.abs(b.y - 212) - 34, 10), np.maximum(720 - b.z, np.abs(b.x) - 1000), 6)
    f = cut(f, np.minimum(look(b, f_open), look(b, r_open)) - 6, 3)
    add("trim", pair(skin(b, f, 4000)))
    # windows with a black edge, and the post behind the door glass
    b = Block((-1260, 940, 500), (430, 1262, 850), 3.4)
    d = look(b, glass_)
    f = body(b, 8)
    add("glass", pair(skin(b, both(both(f, -f - 16, 1), d - 6, 1), 7000, shape=lambda q: body(q, 8))))
    f = body(b, 1)
    ring = np.maximum(d - 5, -d - 13)
    post = both(np.abs(b.x + 652 + 0.64 * (b.y - 966)) - 20, d, 1)
    add("gloss", pair(skin(b, both(both(f, -f - 10, 1), np.minimum(ring, post), 3), 16000, shape=lambda q: body(q, 1))))
    # dark behind every gap
    b = Block((-2440, 190, 0), (2260, 1360, 940), 16)
    f = body(b, 42)
    f = cut(f, np.maximum(np.minimum(np.hypot(b.x - AXLE, b.y - HUB), np.hypot(b.x + AXLE, b.y - HUB)) - 386, 590 - b.z), 10)
    # room for the grille, the headlights and the hood vent
    f = cut(f, np.maximum(2010 - b.x, b.y - 720), 5)
    f = cut(f, np.maximum(1690 - b.x, np.maximum(500 - b.z, b.y - 760)), 5)
    f = cut(f, np.maximum(np.abs(b.x - 1800) - 130, np.maximum(b.z - 290, 780 - b.y)), 5)
    f = both(f, 220 - b.y, 10)
    f = hollow(f, b, body, **ROOM)
    add("dark", pair(skin(b, f, 12000)))

    # ---- hood, roof and back ----
    # two long folds run from the vent to the windshield, so the middle sits a little higher
    b = Block((540, 660, -800), (2170, 1000, 800), 4.6)
    vent = U.outline(rounded([(1700, -256), (1700, 256), (1896, 234), (1896, -234)], [14, 14, 14, 14]))
    f = both(shell(b), above(b, lid) + GAP / 2, 4)
    f = both(f, 690 - b.y, 2)
    f = cut(f, above(b, vent), 6)
    add("hood", skin(b, f, 30000, shape=body))
    # the vent: a black frame and slats that lean back
    b = Block((1670, 780, -275), (1930, 930, 275), 3)
    d, q = above(b, vent), body(b)
    frame = both(both(q + 3, -q - 26, 1), np.maximum(d + 2, -d - 16), 3)
    slat = np.abs((b.x + 0.9 * (b.y - 850)) / 34 % 1 - 0.5) * 34 - 5
    slats = both(both(slat, np.maximum(q + 9, -q - 30), 2), d + 8, 1)
    floor = both(np.maximum(q + 34, -q - 40), d - 6, 1)
    add("trim", skin(b, np.minimum(np.minimum(frame, slats), floor), 12000))
    b = Block((-1160, 1010, -660), (520, 1375, 660), 4.8)
    f = shell(b)
    f = cut(f, above(b, screen), 7)
    f = cut(f, above(b, back_glass), 7)
    f = cut(f, look(b, glass_), 6)
    # the roof ends where the back corner and the front post start
    f = both(f, np.where(b.x < -480, -9, 1210 - b.y), 1)
    f = cut(f, np.maximum(np.maximum(b.x + 490, 388 - np.abs(b.z)), b.y - 1290), 1)
    add("roof", skin(b, f, 18000, shape=body))
    # front posts
    b = Block((-300, 930, 440), (720, 1225, 850), 4.0)
    f = both(shell(b), b.y - 1217, 1)
    f = cut(f, above(b, screen), 7)
    f = cut(f, look(b, glass_), 6)
    f = both(f, -look(b, door) + GAP, 3)
    f = both(f, b.x - 566, 2)
    f = cut(f, np.maximum(above(b, lid) - GAP, -9), 3)
    add("paint", pair(skin(b, f, 6000, shape=body)))
    for o, low_, high, n in ((screen, (-90, 930, -700), (690, 1340, 700), 6000), (back_glass, (-1740, 980, -580), (-960, 1345, 580), 6000)):
        b = Block(low_, high, 4.6)
        d = above(b, o)
        f = body(b, 9)
        add("glass", skin(b, both(both(f, -f - 14, 1), d - 5, 1), n, shape=lambda q: body(q, 9)))
        f = body(b, 3)
        add("rubber", skin(b, both(both(f, -f - 10, 1), np.maximum(d - 6, -d - 24), 4), n, shape=lambda q: body(q, 3)))
    holes = lambda q: np.minimum(np.minimum(look(q, glass_), above(q, screen)), above(q, back_glass) + np.where(q.x > -960, 200, 0))
    cabin(add, body, holes, **ROOM, hip=(-345, 440, 365), rear=(-1000, 480, 1040, 430), wheel=(215, 800, -365), dash=(420, 868), wide=870, tall=590, view=(140, 1165), top=1370)
    # cowl and wipers
    b = Block((440, 900, -720), (760, 1010, 720), 4)
    f = body(b, 14)
    f = both(both(f, -f - 10, 1), np.maximum(-above(b, screen) - 4, -above(b, lid) - 6), 2)
    f = both(f, np.maximum(0.5 * (540 - b.x) - 60, np.abs(b.z) - 628), 1)
    add("trim", skin(b, f, 4000))
    for z0 in (40, 590):
        spots = [np.array([x, 0, z]) for x, z in ((620, z0 - 20), (596, z0 - 300), (560, z0 - 570))]
        for p in spots:
            p[0] -= 150 * (p[2] / 660) ** 2
            p[1] = ROOF(p[0] + 60 * (p[2] / 660) ** 2) + 9
        for a, c in zip(spots[:-1], spots[1:]):
            b = Block(np.minimum(a, c) - 16, np.maximum(a, c) + 16, 3)
            add("trim", skin(b, rod(b.x, b.y, b.z, a, c, 7, 6, flat=False), 600))
    # trunk lid, down between the lights to the seam over the bumper
    lower_edge = F.outline(rounded(across((652, 1200), (652, 906), (474, 902), (510, 855), (459, 750), (285, 717)), [4, 10, 10, 20, 10, 60, 60, 10, 20, 10, 10, 4]))
    b = Block((-2460, 700, -665), (-1650, 1090, 665), 4.6)
    lid_zone = lambda b: np.maximum(above(b, trunk), face(b, lower_edge))
    f = both(shell(b, 24), lid_zone(b) + GAP / 2, 4)
    add("wing", skin(b, f, 24000, shape=body))

    # ---- nose ----
    b = Block((1660, 205, -960), (2325, 850, 960), 4.8)
    f = shell(b, 26)
    f = both(f, np.where(b.y > 600, -above(b, lid) + GAP / 2, -9), 4)
    f = both(f, np.maximum(look(b, seam) * -1 + GAP / 2, 236 - b.y), 4)
    f = cut(f, np.maximum(look(b, f_open), 500 - np.abs(b.z)), 6)
    # a shallow scallop over the side intakes
    f = cut(f, ports(b), 14)
    f = cut(f, lights(b), 5)
    add("paint", skin(b, f, 42000, shape=body))
    # where the front of the car is at a height, pushed back by some
    at = lambda b, deep: NOSE(b.y) - 0.00030 * b.z ** 2 - 330 * (np.abs(b.z) / 1000) ** 4 - deep
    for field, box, deep, n in ((grille, (400, 696, 550), 62, 34000), (mouth, (246, 366, 480), 46, 16000)):
        b = Block((1960, box[0], -box[2]), (2300, box[1], box[2]), 3.0)
        d = face(b, field)
        back = at(b, deep)
        mesh_ = both(both(honeycomb(b.z, b.y, 25 if box[1] > 500 else 20) - 2.8, np.abs(b.x - back) - 7, 1), d - 4, 1)
        if box[1] > 500:
            mesh_ = both(mesh_, 474 - b.y, 1)
        add("trim", skin(b, mesh_, n))
        b = Block((1940, box[0] - 8, -box[2] - 10), (2330, box[1] + 8, box[2] + 10), 5)
        d, q = face(b, field), body(b)
        add("dark", skin(b, both(np.abs(b.x - at(b, deep + 26)) - 6, d - 8, 1), 1800))
        # the wall of the opening
        add("gloss", skin(b, both(both(q + 9, at(b, deep + 20) - b.x, 1), np.maximum(-d - 4, d - 8), 2), 7000))
    # a solid black bar along the bottom of the grille, and two uprights
    b = Block((2020, 404, -550), (2320, 486, 550), 3.6)
    add("trim", skin(b, both(both(b.x - at(b, 22 + 0.35 * np.clip(b.y - 440, 0, None)), at(b, 70) - b.x, 4), np.maximum(face(b, grille) + 3, b.y - 478), 4), 6000))
    b = Block((2060, 470, 250), (2300, 690, 420), 3)
    lean = np.abs(b.z - 338 - 0.10 * (b.y - 470)) - 15
    f = both(both(lean, np.maximum(b.x - at(b, 14), at(b, 66) - b.x), 5), np.maximum(face(b, grille) + 4, 474 - b.y), 2)
    add("gloss", pair(skin(b, f, 2500)))
    f = both(both(np.abs(b.z - 338 - 0.10 * (b.y - 470) + 12) - 2.5, np.abs(b.x - at(b, 14)) - 3, 1), np.maximum(face(b, grille) + 14, 490 - b.y), 1)
    add("chrome", pair(skin(b, f, 900)))
    # side intakes: a black wedge on top, honeycomb under it
    b = Block((1740, 270, 580), (2240, 520, 860), 3.4)
    d = face(b, side_in)
    upper = 398 + 0.05 * (b.z - 700)
    q = body(b)
    wedge = both(both(q + 12 + 0.30 * np.clip(470 - b.y, 0, None), -q - 80, 2), np.maximum(d + 1, upper - b.y), 4)
    wall = both(both(q + 9, -q - 90, 1), np.maximum(-d - 5, d - 7), 2)
    add("trim", pair(skin(b, np.minimum(wedge, wall), 8000)))
    cells = honeycomb(b.z, b.y, 27) - 2.8
    add("trim", pair(skin(b, both(both(cells, np.abs(q + 52) - 6, 1), np.maximum(d - 3, b.y - upper - 4), 1), 7000)))
    add("dark", pair(skin(b, both(np.abs(q + 78) - 5, d - 6, 1), 1500)))
    # headlights: a dark bowl, three lit hooks with a projector in each, and a clear cover
    b = Block((1690, 600, 500), (2190, 742, 930), 3.0)
    d, q = face(b, lamp), body(b)
    add("gloss", pair(skin(b, both(np.minimum(both(np.abs(q + 58) - 4, d - 5, 1), both(both(q + 6, -q - 60, 1), np.maximum(-d - 3, d - 5), 1)), front_of(b), 1), 6000)))
    rows = [((858, 697), (842, 693), (822, 645), (786, 641)), ((772, 690), (756, 686), (734, 638), (700, 635)), ((680, 681), (662, 677), (640, 633), (602, 630))]
    for k in rows:
        k = np.array(k, float)
        z0, z1 = k[:, 0].min() - 16, k[:, 0].max() + 16
        c = Block((1690, 610, z0 - 30), (2190, 712, z1 + 16), 2.4)
        q = body(c)
        flat_ = np.minimum.reduce([rod(0 * c.x, c.y, c.z, (0, s[1], s[0]), (0, e[1], e[0]), 5.5, flat=False) for s, e in zip(k[:-1], k[1:])])
        depth = np.maximum(q + 14, -q - 34)
        add("lamp", pair(skin(c, both(both(flat_, depth, 2), front_of(c), 1), 2600)))
        # a grey step behind each hook, with a round lens in it
        zc, yc = (k[2, 0] + k[3, 0]) / 2 + 4, 667
        cup_ = np.hypot(c.z - zc, c.y - yc)
        plate = both(both(np.abs(c.z - zc - 0.4 * (c.y - yc)) - 27, np.abs(c.y - yc) - 21, 6), np.maximum(q + 22, -q - 52), 2)
        add("chrome", pair(skin(c, both(cut(plate, np.maximum(cup_ - 17, -q - 40), 2), front_of(c), 1), 2200)))
        add("lens", pair(skin(c, both(both(cup_ - 16, np.maximum(q + 24 + 0.02 * cup_ ** 2, -q - 46), 2), front_of(c), 1), 900)))
    q = body(b, 2)
    add("cover", pair(skin(b, both(both(both(q, -q - 5, 1), d + 1, 1), front_of(b), 1), 5000, shape=lambda p: body(p, 2))))
    # splitter
    b = Block((1690, 150, 0), (2380, 248, 960), 4.2)
    reach = NOSE(np.float32(300)) + 32 - 0.00026 * b.z ** 2 - 300 * (b.z / 1000) ** 4
    f = both(both((b.x - reach) * 0.9, b.z - half(b.x, np.float32(240)) - 14, 60), np.maximum(b.y - 236 - 0.02 * (2200 - b.x), 211 - b.y), 6)
    f = both(f, 1748 - b.x, 4)
    f = np.minimum(f, both(both((b.x - reach + 90) * 0.9, b.z - half(b.x, np.float32(240)) + 60, 60), np.maximum(np.abs(b.y - 200) - 34, 1760 - b.x), 8))
    add("trim", pair(skin(b, f, 9000)))
    # side markers
    mark = S.outline(rounded([(1776, 497), (1799, 499), (1826, 366), (1805, 366)], [5, 5, 5, 5]))
    b = Block((1760, 355, 780), (1840, 510, 950), 2.6)
    q = body(b, -2)
    add("amber", pair(skin(b, both(both(q, -q - 8, 1), look(b, mark), 2), 1500)))
    tag(add, 2318, 372, 1)

    # ---- tail ----
    light_ = F.outline(rounded([(474, 903), (652, 900), (760, 874), (796, 830), (772, 792), (710, 752), (458, 749), (502, 855)], [8, 100, 60, 26, 30, 40, 8, 30]))
    recess = F.outline(rounded(across((278, 649), (383, 542), (308, 496)), [30, 30, 30, 30, 30, 30]))
    both_lights = lambda b: np.maximum(np.minimum(face(b, light_), face(b, light_[::-1])), b.x + 2100)
    b = Block((-2460, 236, -960), (-1640, 985, 960), 4.8)
    f = shell(b, 26)
    f = both(f, np.maximum(bumper(b) + GAP / 2, hem(b) + 2 - b.y), 4)
    f = both(f, np.where(b.y > 690, -lid_zone(b) + GAP / 2, -99), 4)
    f = cut(f, np.maximum(look(b, r_open), 500 - np.abs(b.z)), 6)
    f = cut(f, both_lights(b), 5)
    f = cut(f, np.maximum(face(b, recess), b.x + 2200), 16)
    add("paint", skin(b, f, 34000, shape=body))
    # the pocket for the plate
    b = Block((-2450, 470, -410), (-2330, 670, 410), 4)
    d, q = face(b, recess), body(b)
    f = np.minimum(both(np.abs(q + 34) - 4, d - 8, 1), both(both(q + 10, -q - 40, 1), np.maximum(-d - 4, d - 6), 2))
    add("paint", skin(b, f, 6000))
    tag(add, float(TAIL(np.array(574.0))) + 24, 574, -1)
    # lights: a dark case with three bent red bars, all under one clear cover
    b = Block((-2420, 742, 445), (-2080, 912, 815), 2.8)
    d, q = face(b, light_), body(b)
    add("gloss", pair(skin(b, both(np.minimum(both(np.abs(q + 26) - 4, d - 4, 1), both(both(q + 4, -q - 30, 1), np.maximum(-d - 4, d - 4), 1)), b.x + 2090, 1), 7000)))
    for bar in ([(511, 893), (556, 889), (587, 846), (553, 762), (500, 763), (541, 841)], [(589, 886), (636, 882), (667, 840), (629, 761), (582, 763), (621, 836)], [(669, 881), (708, 875), (744, 836), (713, 764), (664, 763), (699, 834)]):
        o = F.outline(rounded(bar, [6, 6, 8, 6, 6, 8]))
        e = face(b, o)
        rim_ = both(both(q + 5, -q - 26, 1), np.maximum(e, -e - 8), 2)
        fill = both(both(q + 13, -q - 24, 1), e + 6, 2)
        add("red", pair(skin(b, rim_, 3000)))
        add("red", pair(skin(b, fill, 1200)))
    q = body(b, 1)
    add("cover", pair(skin(b, both(both(q, -q - 4, 1), np.maximum(d + 1, b.x + 2092), 1), 4000, shape=lambda p: body(p, 1))))
    # the black lower part, stepped in around the middle and the pipes
    b = Block((-2470, 196, -930), (-1700, 560, 930), 4.6)
    a = np.abs(b.z)
    q = body(b, -4)
    f = both(q, np.maximum(b.y - hem(b) + 1, 214 - b.y), 6)
    f = both(f, -q - 150, 2)
    middle = both(np.maximum(a - 312 - 0.62 * np.clip(402 - b.y, 0, None), b.y - 402), -9 - 0 * a, 0)
    f = cut(f, both(middle, -q - 62, 14), 10)
    around = both(np.abs(a - 527) - 122, np.abs(b.y - 292) - 74, 40)
    f = cut(f, both(around, -q - 90, 6), 10)
    f = cut(f, np.maximum(look(b, r_open), 500 - a), 6)
    add("trim", skin(b, f, 26000))
    # a reversing light in the middle and long red reflectors
    b = Block((-2420, 335, -160), (-2290, 390, 160), 3)
    q = body(b, 40)
    add("cover", skin(b, both(both(q, -q - 6, 1), both(np.abs(b.y - 362) - 15, np.abs(b.z) - 138 + 0.5 * (362 - b.y), 5), 2), 900))
    o = F.outline(rounded([(440, 419), (690, 409), (706, 397), (690, 392), (455, 401)], [4, 6, 3, 6, 6]))
    b = Block((-2440, 385, 430), (-2200, 425, 715), 2.6)
    q = body(b, -6)
    add("red", pair(skin(b, both(both(q, -q - 10, 1), face(b, o), 2), 1500)))
    for z in (476, 578):
        x0 = float(TAIL(np.array(300.0))) + 0.00013 * z ** 2 + 270 * (z / 1000) ** 4
        pipe = spin([(39, -140), (39.5, -6), (41, 0), (43, 0), (45, -6), (44, -150)], axis=0, sides=64)
        add("chrome", pair({"pos": pipe["pos"] * [-1, 1, 1] + [x0 + 6, 296, z], "nor": pipe["nor"] * [-1, 1, 1], "tri": pipe["tri"][:, ::-1]}))
        deep_ = spin([(0, -120), (39, -120)], axis=0, sides=48)
        add("dark", pair({"pos": deep_["pos"] * [-1, 1, 1] + [x0 + 6, 296, z], "nor": deep_["nor"] * [-1, 1, 1], "tri": deep_["tri"][:, ::-1]}))
    mark = S.outline(rounded([(-1811, 520), (-1776, 520), (-1796, 389), (-1835, 389)], [4, 4, 4, 4]))
    b = Block((-1845, 380, 840), (-1765, 530, 970), 2.6)
    q = body(b, -2)
    add("red", pair(skin(b, both(both(q, -q - 8, 1), look(b, mark), 2), 1500)))

    # ---- small things ----
    handle(add, half, -555, 792, long=230)
    mirror(add, (236, 1012, 912), size=(64, 60, 104), foot=(56, -72, -150))
    # shark fin on the roof
    b = Block((-1040, 1270, -40), (-840, 1400, 40), 2.2)
    f = both(np.abs(b.z) - 4 - 17 * ramp(1385, 1290, b.y) * ramp(-840, -930, b.x), b.y - 1306 - 62 * ramp(-850, -985, b.x), 5)
    f = both(f, np.maximum(np.abs(b.x + 940) - 92 + 0.35 * np.clip(b.y - 1310, 0, None), -body(b) - 10), 4)
    add("roof", skin(b, f, 2500))
    # floor and axles
    b = Block((-2250, 150, 0), (2050, 320, 860), 14)
    f = both(both(np.abs(b.x + 80) - 2090, b.z - 690, 40), np.abs(b.y - 225) - 45, 24)
    f = np.minimum(f, np.minimum(np.hypot(b.x - AXLE, b.y - 330) - 50, np.hypot(b.x + AXLE, b.y - 330) - 50) + np.where(b.z > 700, 99, 0))
    add("dark", pair(skin(b, f, 4000)))

    done = {k: glue(*v) for k, v in parts.items() if v}
    rubber = {1: tire(255, 40, 19), -1: tire(275, 40, 19)}
    done["wheels"] = glue(*[pair(moved(rubber[s], (s * AXLE, HUB, z))) for s, z in ((1, FRONT_TRACK), (-1, REAR_TRACK))])
    light(done, shadow=f"{out}/mustang-shade.png")
    del done["wheels"]
    write(f"{out}/mustang.glb", done)

    front = 118
    disc, cal = brake(380, front - 58)
    spokes, nuts = zigzag(19, front)
    write(f"{out}/mustang-wheel.glb", light({"tire": rubber[-1], "rim": glue(spokes, barrel(19, 9.5, front)), "chrome": nuts, "disc": disc, "caliper": cal,
                                             "gloss": spin([(0, front - 32), (25, front - 33), (30, front - 37), (31, front - 50)], sides=40)}, ground=-2000))


if __name__ == "__main__":
    mustang(sys.argv[1] if len(sys.argv) > 1 else ".")
