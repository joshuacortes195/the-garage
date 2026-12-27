# a ford f-150 raptor from 2021 on 37 inch tires. x runs toward the front with zero halfway between the axles, y up from the ground, z out to the right. millimetres
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from bits import cup, handle, mirror, tag
from inside import cabin, hollow
from mesh import glue, light, moved, other, pair, skin, spin, write
from solid import Block, Sheet, both, curve, cut, join, ramp, rod, rounded
from wheels import barrel, brake, chunky

AXLE = 1846.5
HUB = 457.0
TRACK = 941.0
GAP = 4.0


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
WIDE = line((2800, 930), (2400, 950), (1850, 968), (1177, 978), (0, 984), (-1200, 984), (-1850, 982), (-2450, 980), (-3000, 968), soft=120)
SIDE = line((440, -90), (520, -52), (600, -20), (650, -8), (700, -10), (840, -30), (880, -34), (940, -26), (958, -4), (1000, 0), (1240, 0), (1330, -10), (1400, -30), (1460, -54), soft=7)
DECK = line((2900, 1190), (2780, 1240), (2720, 1284), (2650, 1318), (2500, 1357), (2300, 1398), (2000, 1448), (1600, 1492), (1240, 1514), (900, 1516), soft=30)
NOSE = line((1500, 2600), (1330, 2690), (1290, 2722), (1255, 2738), (1200, 2742), (900, 2742), (780, 2742), (600, 2742), (400, 2700), soft=12)
TAIL = line((1500, -2962), (1440, -2966), (1200, -2966), (900, -2960), (600, -2950), soft=16)
ROOF = line((1700, 1290), (1370, 1512), (1050, 1722), (760, 1902), (620, 1952), (400, 1982), (0, 2002), (-400, 2010), (-870, 2000), (-1060, 1978), (-1300, 1940), soft=40)


def half(x, y):
    return WIDE(x) + SIDE(y)


def deck(x, z):
    a = np.abs(z)
    # the hood is raised in the middle, with a step down to the fenders. the bed ends flat
    hood = DECK(x) - 26 * (a / 600) ** 2 - 40 * ramp(560, 760, a) - 60 * np.clip((a - 700) / 200, 0, 2) ** 2
    return np.where(x > 0, hood, 1442)


def low(b, inset=0.0):
    a = np.abs(b.z) / 1000
    f = both(np.abs(b.z) - half(b.x, b.y), (b.y - deck(b.x, b.z)) * 0.96, 40)
    f = both(f, (b.x - NOSE(b.y) + 100 * a ** 2 + 680 * a ** 8) * 0.86, 40)
    return both(f, (TAIL(b.y) + 14 * a ** 2 + 150 * a ** 12 - b.x) * 0.95, 60) + inset


# windshield and roof are one long line, bowed across the cab. the back is almost upright
def top(b, inset=0.0):
    bow = (b.z / 700) ** 2
    x = b.x + 130 * bow * ramp(200, 900, b.x)
    tilt = 1 / np.sqrt(1 + ((ROOF(x + 5) - ROOF(x - 5)) / 10) ** 2)
    f = (b.y - ROOF(x) + 24 * (b.z / 500) ** 2 * ramp(700, 100, b.x)) * tilt
    side = np.abs(b.z) - 978 + 0.47 * np.clip(b.y - 1335, -60, None)
    f = both(f, side * 0.905, 60)
    f = np.maximum(f, b.x - 1640)
    return both(f, (-1146 + 0.10 * np.clip(b.y - 1500, 0, None) + 30 * (b.z / 700) ** 2 - b.x), 40) + inset


def body(b, inset=0.0):
    return join(low(b), np.maximum(top(b), 1300 - b.y), 24) + inset


S = Sheet((-3150, 300), (2950, 2100), 5.0)
F = Sheet((-1150, 300), (1150, 2100), 3.5)
U = Sheet((-3150, -1150), (2950, 1150), 6.0)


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


# a drawing from the front, on both sides at once
def two(b, o):
    return np.minimum(face(b, o), face(b, o[::-1]))


def shell(b, thick=22, shape=body):
    f = shape(b)
    return both(f, -f - thick, 1)


# flat wide honeycomb, how far each spot is from the nearest wall
def honeycomb(a, b, size=30.0, squash=0.5):
    b = b / squash
    w, h = size * 3 ** 0.5, size * 1.5
    best = None
    for k in (0, 1):
        u = (a + k * w / 2) % w - w / 2
        v = (b + k * h) % (2 * h) - h
        d = np.maximum(np.abs(u), np.abs(u) / 2 + np.abs(v) * 3 ** 0.5 / 2)
        best = d if best is None else np.minimum(best, d)
    return (w / 2 - best) * 0.75


DOOR_R = rounded([(-46, 1914), (-828, 1910), (-936, 1856), (-985, 1626), (-985, 1377), (-1027, 1210), (-1038, 964), (-1038, 780), (-1020, 640), (-1003, 550), (-40, 550), (-52, 629), (-62, 774), (-50, 858), (-40, 934), (-14, 1311), (-11, 1413)], [4, 60, 60, 300, 200, 200, 300, 100, 60, 20, 10, 60, 100, 30, 100, 200, 60])
DOOR_F = rounded([(-46, 1914), (439, 1896), (636, 1858), (878, 1716), (1049, 1602), (1176, 1509), (1230, 1450), (1246, 1290), (1221, 1111), (1191, 774), (1165, 560), (-40, 550), (-52, 629), (-62, 774), (-50, 858), (-40, 934), (-14, 1311), (-11, 1413)], [4, 200, 100, 200, 200, 80, 60, 100, 200, 300, 20, 10, 60, 100, 30, 100, 200, 60])
GLASS = rounded([(-871, 1470), (-880, 1550), (-866, 1740), (-845, 1840), (-788, 1878), (-150, 1874), (105, 1874), (471, 1857), (607, 1833), (788, 1723), (860, 1660), (979, 1580), (1110, 1455), (1196, 1392), (1201, 1315), (721, 1317), (623, 1340), (456, 1402), (140, 1417), (-114, 1420), (-668, 1423), (-800, 1430)], [40, 60, 200, 30, 30, 300, 300, 200, 80, 100, 200, 200, 80, 20, 20, 60, 60, 80, 200, 200, 100, 60])
# the wide black arches: their outer edge on the body and the opening for the wheel
OUT_F = curve([(1196, 560), (1206, 660), (1238, 841), (1322, 1000), (1507, 1163), (1720, 1230), (1890, 1236), (2069, 1202), (2213, 1119), (2324, 1000), (2394, 925), (2440, 834), (2452, 770), (2380, 640), (1850, 540), (1300, 520)], 300)
OUT_R = curve([(-2560, 600), (-2507, 700), (-2466, 830), (-2390, 989), (-2194, 1163), (-1899, 1246), (-1666, 1206), (-1466, 1072), (-1318, 879), (-1251, 660), (-1240, 560), (-1330, 500), (-1850, 480), (-2450, 500)], 300)
IN_F = curve([(1380, 460), (1407, 563), (1430, 707), (1502, 863), (1620, 990), (1796, 1074), (1934, 1087), (2097, 1042), (2226, 955), (2323, 850), (2372, 740), (2400, 600), (2380, 460), (1850, 300)], 300)
IN_R = curve([(-2420, 460), (-2380, 560), (-2308, 690), (-2208, 905), (-2053, 1062), (-1835, 1111), (-1603, 1078), (-1428, 948), (-1325, 759), (-1288, 604), (-1270, 460), (-1850, 300)], 300)
HOOD = rounded([(2950, 0), (2950, 760), (2488, 806), (2344, 733), (2261, 727), (1553, 762), (1400, 780), (1290, 716), (1330, 0), (1290, -716), (1400, -780), (1553, -762), (2261, -727), (2344, -733), (2488, -806), (2950, -760)], [4, 4, 20, 60, 60, 200, 30, 10, 900, 10, 30, 200, 60, 60, 20, 4])
SCREEN = rounded([(1232, -775), (1372, 0), (1232, 775), (668, 668), (800, 0), (668, -668)], [40, 1500, 40, 60, 1500, 60])
BACK = across((636, 1886), (790, 1480), (790, 1400))

# where the cabin starts and ends
ROOM = {"floor": 640, "belt": 1385, "front": 1130, "back": -1000, "back_top": -1000, "wall": 110}


# six fat spokes that split in two and hook over a flat ring full of bolts
def fang(rim, face, dish=46):
    r = rim * 25.4 / 2
    b = Block((-r - 14, -r - 14, face - 100), (r + 14, r + 14, face + 10), 2.3)
    q, a = np.hypot(b.x, b.y), np.arctan2(b.y, b.x) - np.pi / 2
    a = (a + np.pi / 6) % (np.pi / 3) - np.pi / 6
    p, s = q * np.cos(a), np.abs(q * np.sin(a))
    bar = lambda m, n, w0, w1: rod(p, s, p * 0, (*m, 0), (*n, 0), w0, w1, flat=False)
    u = np.clip((q - 50) / (r - 60), 0, 1)
    front = face - 4 - dish * (1 - u) ** 1.3
    stem = bar((50, 0), (118, 0), 17, 15)
    fork = bar((116, 9), ((r + 4) * np.cos(0.27), (r + 4) * np.sin(0.27)), 13, 8)
    line_ = join(stem, fork, 14)
    # a sharp ridge along each arm, like it was cut from a block
    f = both(line_, np.maximum(b.z - front + 0.55 * np.clip(line_ + 9, 0, None), front - 48 + 14 * u - b.z), 2)
    low_ = face - 4 - dish
    f = join(f, both(q - 58, np.maximum(b.z - low_ - 3, low_ - 50 - b.z), 6), 12)
    n = (np.arctan2(b.y, b.x) - np.pi / 2) % (np.pi / 3) - np.pi / 6
    f = cut(f, np.maximum(np.hypot(q * np.cos(n) - 66, q * np.sin(n)) - 13, low_ - 24 - b.z), 3)
    f = both(f, q - r - 9, 1.5)
    band = both(np.maximum(r - 24 - q, q - r - 9), np.maximum(b.z - face + 3, face - 24 - b.z), 3)
    ends = [np.pi / 2 + k * np.pi / 3 + o for k in range(6) for o in (0.0, 0.42, 0.52, 0.63)]
    bolts = [spin([(0, 5), (4.5, 4.6), (6, 3), (6, -4)], at=((r - 8) * np.cos(k), (r - 8) * np.sin(k), face - 2), sides=6) for k in ends]
    nuts = [spin([(0, 16), (7, 15), (10, 11), (10, -14)], at=(66 * np.cos(k), 66 * np.sin(k), low_ - 12), sides=6) for k in np.pi / 2 + np.pi / 6 + np.arange(6) * np.pi / 3]
    cap = spin([(0, low_ + 20), (32, low_ + 19), (37, low_ + 15), (39, low_ - 10)], sides=64)
    return skin(b, f, 30000), skin(b, band, 12000), glue(*bolts, *nuts), cap


def raptor(out):
    parts = {}
    add = lambda name, *p: parts.setdefault(name, []).extend(p)
    door_r, door_f, glass_, out_f, out_r, in_f, in_r = (S.outline(o) for o in (DOOR_R, DOOR_F, GLASS, OUT_F, OUT_R, IN_F, IN_R))
    lid, screen = U.outline(HOOD), U.outline(SCREEN)
    back_glass = F.outline(rounded(BACK, [30, 40, 4, 4, 40, 30]))
    # the big opening for the grille and both headlights
    mask = F.outline(rounded(across((886, 1262), (909, 1216), (908, 1104), (886, 992), (872, 905), (835, 884), (690, 881), (614, 877), (551, 857)), [4, 30, 60, 60, 30, 30, 60, 30, 20, 20, 30, 60, 30, 30, 60, 60, 30, 4]))
    lamp = F.outline(rounded([(884, 1246), (909, 1214), (908, 1104), (886, 992), (872, 905), (835, 884), (692, 886), (692, 1186), (640, 1212), (612, 1246)], [20, 30, 60, 60, 30, 30, 8, 8, 20, 6]))
    arches = lambda b, k=0: np.minimum(look(b, in_f), look(b, in_r)) + k
    front_of = lambda b: 2240 - b.x
    side_of = lambda b: 560 - np.abs(b.z)

    # ---- cab ----
    for o, x0, x1, hx in ((door_r, -1060, 10, -825), (door_f, -80, 1270, 176)):
        b = Block((x0, 535, 640), (x1, 1930, 1010), 4.6)
        f = both(shell(b), look(b, o) + GAP / 2, 5)
        f = cut(f, look(b, glass_), 5)
        add("paint", pair(skin(b, cut(f, cup(b, half, hx, 1246, wide=96, high=34, deep=22), 4), 22000, shape=body)))
        handle(add, half, hx, 1254, long=275, out=34, key=x1 > 100)
    doors = np.minimum(door_r, door_f)
    # the posts around the doors, the roof edge and the sill under them
    b = Block((-1175, 500, 560), (1330, 2000, 1010), 5.2)
    f = both(shell(b), np.maximum(-look(b, doors) + GAP / 2, np.where(b.y > 1420, -999, b.x - 1230)), 4)
    f = cut(f, look(b, glass_), 5)
    f = cut(f, np.maximum(above(b, screen), 1400 - b.y), 7)
    f = both(f, np.maximum(-1160 - b.x, 556 - b.y), 6)
    f = both(f, np.maximum(b.y - 1900 - np.clip(700 - b.z, 0, 8) * 9, 640 - b.z), 1)
    f = cut(f, np.maximum(above(b, lid) - GAP, 1300 - b.y), 3)
    f = both(f, np.maximum(look(b, door_f) * -1 + GAP / 2, np.where(b.x > 1200, 1405 - b.y, -9)), 2)
    f = cut(f, np.maximum(face(b, back_glass), b.x + 1040), 5)
    add("paint", pair(skin(b, f, 22000, shape=body)))
    # roof
    b = Block((-1175, 1790, -760), (900, 2040, 760), 5.4)
    f = shell(b)
    f = cut(f, above(b, screen), 7)
    f = cut(f, look(b, glass_), 5)
    f = both(f, np.maximum(1902 - b.y, np.abs(b.z) - 706), 2)
    f = cut(f, np.maximum(face(b, back_glass), b.x + 1040), 5)
    # thin channels along both sides
    f = cut(f, np.maximum(np.abs(np.abs(b.z) - 676) - 5, -body(b) - 6), 2)
    add("roof", skin(b, f, 20000, shape=body))
    # the back wall of the cab with its window
    b = Block((-1180, 1380, -920), (-1060, 1930, 920), 5.0)
    f = both(shell(b), np.maximum(b.x + 1085, b.y - 1900), 2)
    f = cut(f, face(b, back_glass), 5)
    add("paint", skin(b, f, 7000, shape=body))
    b = Block((-1190, 1420, -830), (-1040, 1910, 830), 4.4)
    d = face(b, back_glass)
    f = body(b, 9)
    add("glass", skin(b, both(both(f, -f - 14, 1), np.maximum(d - 5, b.x + 1052), 1), 3500, shape=lambda q: body(q, 9)))
    f = body(b, 3)
    ring = np.maximum(d - 6, -d - 26)
    add("rubber", skin(b, both(both(f, -f - 10, 1), np.maximum(ring, b.x + 1056), 4), 6000, shape=lambda q: body(q, 3)))
    # brake light over the back window
    b = Block((-1185, 1900, -260), (-1030, 1980, 260), 3.4)
    q = body(b, -4)
    o = both(np.abs(b.y - 1938) - 22, np.abs(b.z) - 236 + 0.8 * np.clip(b.y - 1930, 0, None), 6)
    add("red", skin(b, both(both(q, -q - 16, 1), np.maximum(o, np.abs(b.z) - 96), 3), 1200))
    add("lens", skin(b, both(both(q, -q - 16, 1), np.maximum(o, 99 - np.abs(b.z)), 3), 1600))
    # windows with a black edge, and the wide black post between the doors
    b = Block((-900, 1290, 660), (1230, 1900, 1010), 4.0)
    d = look(b, glass_)
    f = body(b, 9)
    add("glass", pair(skin(b, both(both(f, -f - 16, 1), d - 6, 1), 7000, shape=lambda q: body(q, 9))))
    f = body(b, 1)
    ring = np.maximum(d - 5, -d - 14)
    lean = 0.094 * (b.y - 1645)
    post = both(both(np.abs(b.x + 10 - lean) - 122, d, 1), -(np.abs(b.x + 29 - lean) - 2.2), 1)
    # and the black corner the mirror grows out of
    corner = both(d, 1000 - b.x + 0.5 * (b.y - 1400), 4)
    add("gloss", pair(skin(b, both(both(f, -f - 10, 1), np.minimum(np.minimum(ring, post), corner), 3), 20000, shape=lambda q: body(q, 1))))
    screen_box = Block((620, 1420, -830), (1420, 1975, 830), 5.0)
    d = above(screen_box, screen)
    f = body(screen_box, 10)
    keep = 1440 - screen_box.y
    add("glass", skin(screen_box, both(both(f, -f - 14, 1), np.maximum(d - 5, keep), 1), 7000, shape=lambda q: body(q, 10)))
    f = body(screen_box, 3)
    add("rubber", skin(screen_box, both(both(f, -f - 10, 1), np.maximum(np.maximum(d - 6, -d - 28), keep), 4), 8000, shape=lambda q: body(q, 3)))
    # dark behind every gap
    b = Block((-2960, 520, 0), (2760, 2010, 960), 20)
    f = body(b, 48)
    f = cut(f, np.maximum(np.minimum(np.hypot(b.x - AXLE, b.y - HUB), np.hypot(b.x + AXLE, b.y - HUB)) - 640, 560 - b.z), 10)
    # room for the grille, the headlights and the tail lights
    f = cut(f, np.maximum(2560 - b.x, b.y - 1252), 5)
    f = cut(f, np.maximum(2180 - b.x, np.maximum(560 - b.z, b.y - 1252)), 5)
    f = cut(f, np.maximum(b.x + 2700, 740 - b.z), 5)
    f = both(f, np.where(b.x > 2000, 800, 560) - b.y, 10)
    f = cut(f, np.maximum(np.maximum(np.abs(b.x + 1145) - 22, 700 - b.y), -9 - 0 * b.z), 2)
    f = hollow(f, b, body, **ROOM)
    add("dark", pair(skin(b, f, 14000)))
    holes = lambda q: np.minimum(np.minimum(look(q, glass_), above(q, screen) + np.where(q.y < 1430, 200, 0)), face(q, back_glass) + np.where(q.x > -980, 200, 0))
    cabin(add, body, holes, **ROOM, hip=(130, 960, 400), rear=(-760, 960, 1400, 560), wheel=(620, 1330, -400), dash=(830, 1400), wide=880, view=(690, 1790), top=1990)

    # ---- hood and nose ----
    b = Block((1270, 1225, -830), (2760, 1540, 830), 5.0)
    f = both(shell(b), above(b, lid) + GAP / 2, 4)
    f = both(f, 1247 - b.y, 3)
    f = cut(f, np.maximum(above(b, screen) - 40, 1400 - b.y), 5)
    # a black air vent in the middle and one on each side
    vents = U.outline(rounded([(1755, -170), (1905, -396), (1985, -400), (2215, -180), (2215, 180), (1985, 400), (1905, 396), (1755, 170)], 12))
    side_v = U.outline(rounded([(2130, 516), (2250, 446), (2440, 330), (2420, 486), (2310, 520)], 10))
    openings = lambda b: np.minimum(above(b, vents), np.minimum(above(b, side_v), above(b, side_v[:, ::-1])))
    f = cut(f, np.maximum(openings(b), 1300 - b.y), 5)
    add("hood", skin(b, f, 34000, shape=body))
    b = Block((1740, 1330, -540), (2460, 1490, 540), 4.0)
    d, q = openings(b), body(b)
    slat = np.abs((b.x + 0.9 * (b.y - 1420)) / 42 % 1 - 0.5) * 42 - 7
    f = np.minimum(np.minimum(both(both(q + 3, -q - 20, 1), np.maximum(d + 2, -d - 14), 3), both(both(slat, np.maximum(q + 8, -q - 26), 2), d + 8, 1)), both(np.maximum(q + 30, -q - 36), d - 6, 1))
    add("trim", skin(b, f, 16000))
    # cowl and wipers
    b = Block((1190, 1420, -800), (1420, 1540, 800), 5)
    f = body(b, 14)
    f = both(both(f, -f - 12, 1), np.maximum(-above(b, screen) - 6, -above(b, lid) - 46), 2)
    add("trim", skin(b, f, 4000))
    for z0 in (40, 690):
        spots = [np.array([1330 - 150 * (z / 700) ** 2, 0, z]) for z in (z0 - 20, z0 - 320, z0 - 640)]
        for k, w in enumerate(spots):
            w[0] -= 14 * k
            w[1] = ROOF(w[0] + 130 * (w[2] / 700) ** 2) + 10
        for a, c in zip(spots[:-1], spots[1:]):
            b = Block(np.minimum(a, c) - 18, np.maximum(a, c) + 18, 3.4)
            add("trim", skin(b, rod(b.x, b.y, b.z, a, c, 8, 7, flat=False), 600))
    # fenders and the painted frame around the grille, all one color
    b = Block((1150, 770, -1010), (2760, 1510, 1010), 5.0)
    f = shell(b, 24)
    f = both(f, np.maximum(-look(b, door_f) + GAP / 2, 1160 - b.x), 4)
    under = np.interp(b.x, [2100, 2160, 2343, 2560, 2700], [812, 813, 823, 812, 806]).astype(np.float32)
    f = both(f, np.where(b.x > 1500, under - b.y, -999), 4)
    f = cut(f, np.where(b.y > 1230, above(b, lid) - GAP / 2, 9), 3)
    f = both(f, np.where(np.abs(b.z) < 700, b.y - 1246, -999), 2)
    f = cut(f, np.maximum(arches(b, -26), side_of(b)), 5)
    f = cut(f, np.maximum(face(b, mask), front_of(b)), 6)
    f = cut(f, np.maximum(above(b, screen) - 6, 1380 - b.y), 5)
    # the air outlet behind the front wheel
    outlet = S.outline(rounded([(1262, 1268), (1292, 1330), (1356, 1372), (1500, 1392), (1716, 1392), (1590, 1376), (1470, 1346), (1386, 1274)], [8, 60, 40, 60, 4, 60, 60, 8]))
    f = cut(f, np.maximum(look(b, outlet) - 1, 700 - np.abs(b.z)), 4)
    add("paint", skin(b, f, 42000, shape=body))
    b = Block((1160, 545, 800), (1420, 800, 1010), 5)
    f = both(shell(b), np.maximum(-look(b, door_f) + GAP / 2, np.maximum(b.y - 795, 560 - b.y)), 4)
    add("paint", pair(skin(b, cut(f, look(b, in_f) - 26, 4), 2500, shape=body)))
    b = Block((1240, 1255, 760), (1730, 1405, 1000), 3.4)
    d, q = look(b, outlet), body(b)
    frame_ = both(both(q - 4, -q - 24, 1), np.maximum(d + 1, -d - 13), 4)
    fins = both(both(np.abs(((b.y + 0.5 * b.x) / 26) % 1 - 0.5) * 26 - 5, np.maximum(q + 6, -q - 24), 2), d + 8, 1)
    add("trim", pair(skin(b, np.minimum(np.minimum(frame_, fins), both(np.maximum(q + 26, -q - 32), d - 4, 1)), 9000)))

    # ---- grille and lights ----
    at = lambda b, deep: 2742 - 100 * (b.z / 1000) ** 2 - 680 * (b.z / 1000) ** 8 - deep
    middle = lambda b: np.maximum(np.abs(b.z) - 686, face(b, mask))
    b = Block((2540, 850, -700), (2760, 1262, 700), 3.8)
    cells = honeycomb(b.z, b.y - 1052, 31) - 4.2
    # the walls between the cells lean back
    mesh_ = both(both(cells, np.abs(b.x - at(b, 44)) - 17, 2), middle(b) - 3, 1)
    mesh_ = both(mesh_, -(np.abs(b.y - 1056) - 44), 1)
    add("trim", skin(b, mesh_, 44000))
    add("dark", skin(b, both(np.abs(b.x - at(b, 92)) - 6, middle(b) - 6, 1), 2500))
    d = middle(b)
    add("trim", skin(b, both(both(b.x - at(b, 8), at(b, 84) - b.x, 2), np.maximum(d - 5, -d - 15 - 16 * ramp(900, 870, b.y)), 4), 14000))
    # the thick bar across the middle, cut into five blocks
    bar = both(np.maximum(b.x - at(b, 4), at(b, 60) - b.x), both(np.abs(b.y - 1056) - 52, np.abs(b.z) - 684, 4), 8)
    for z in (-468, -156, 156, 468):
        bar = cut(bar, np.maximum(np.abs(b.z - z - 0.35 * (b.y - 1056)) - 3.5, at(b, 34) - b.x), 3)
    for z in (-312, 0, 312):
        bar = cut(bar, both(both(np.abs(b.y - 1056) - 20, np.abs(b.z - z) - 92, 10), at(b, 40) - b.x, 3), 5)
    add("trim", skin(b, bar, 16000))
    # three marker lights in the top edge
    b = Block((2660, 1196, -330), (2760, 1246, 330), 3.0)
    for z in (-250, 0, 250):
        o = both(np.abs(b.y - 1222 + 0.03 * np.abs(b.z)) - 11, np.abs(b.z - z) - 58, 8)
        add("trim", skin(b, both(both(b.x - at(b, 2), at(b, 60) - b.x, 2), np.maximum(o - 9, -o), 3), 1800))
        add("marker", skin(b, both(both(b.x - at(b, 8), at(b, 40) - b.x, 3), o + 1, 2), 900))
    b = Block((2180, 870, 590), (2740, 1256, 940), 3.6)
    d, q = face(b, lamp), body(b)
    add("gloss", pair(skin(b, both(np.minimum(both(np.abs(q + 84) - 5, d - 6, 1), both(both(q + 6, -q - 86, 1), np.maximum(-d - 4, d - 6), 1)), front_of(b), 1), 9000)))
    # the light that wraps around like a c
    edge = F.outline(rounded([(696, 1238), (880, 1238), (899, 1212), (898, 1104), (877, 992), (860, 905), (826, 892), (842, 992), (866, 1104), (866, 1180), (848, 1214), (696, 1217)], [4, 20, 20, 60, 60, 12, 8, 60, 60, 24, 16, 4]))
    e = face(b, edge)
    add("lamp", pair(skin(b, both(both(q + 13 + 6 * ramp(-12, 0, e), -q - 40, 2), np.maximum(e, front_of(b)), 5), 7000)))
    mark = both(np.abs(b.y - 1120) - 74, np.abs(b.z - 903 - 0.10 * (b.y - 1120)) - 9, 4)
    add("marker", pair(skin(b, both(both(q + 5, -q - 34, 1), np.maximum(np.maximum(mark, d + 2), front_of(b)), 2), 1200)))
    # two square bowls with a lens in each
    for y0, y1 in ((1074, 1190), (930, 1046)):
        c = Block((2380, y0 - 12, 700), (2720, y1 + 12, 850), 3.0)
        q2 = body(c)
        box = both(np.abs(c.y - (y0 + y1) / 2) - (y1 - y0) / 2, np.abs(c.z - 772) - 56, 14)
        add("chrome", pair(skin(c, both(both(q2 + 16, -q2 - 62, 1), np.maximum(box, -box - 7), 3), 3000)))
        far = np.hypot(c.z - 780, c.y - (y0 + y1) / 2)
        bowl = q2 + 34 + 26 * (1 - np.clip(far / 52, 0, 1) ** 2)
        add("chrome", pair(skin(c, both(np.maximum(bowl, -bowl - 6), box + 6, 2), 2400)))
        add("lens", pair(skin(c, both(far - 27, np.maximum(q2 + 30 + 0.012 * far ** 2, -q2 - 70), 4), 1400)))
    q = body(b, 2)
    add("cover", pair(skin(b, both(both(both(q, -q - 5, 1), d + 1, 1), front_of(b), 1), 5000, shape=lambda p: body(p, 2))))

    # ---- front bumper ----
    a_ = lambda b: np.abs(b.z) / 1000
    nose_b = lambda b: 2806 - 219 * a_(b) ** 2 - 165 * a_(b) ** 8 - 14 * ramp(690, 800, b.y)
    side_b = lambda b: 1042 - 40 * ramp(720, 560, b.y)
    def bumper_(b, inset=0.0):
        f = both((b.x - nose_b(b)) * 0.88, np.abs(b.z) - side_b(b), 60)
        top_ = b.y - np.interp(np.abs(b.z), [0, 560, 620, 900, 1040], [800, 800, 786, 796, 802]).astype(np.float32)
        low__ = np.interp(np.abs(b.z), [0, 640, 700, 900, 1040], [560, 560, 556, 590, 650]).astype(np.float32) - b.y
        return both(f, np.maximum(top_, low__), 14) + inset
    fogs = F.outline(rounded([(900, 764), (704, 758), (752, 652), (872, 664)], [20, 20, 20, 20]))
    pads = F.outline(rounded([(504, 617), (500, 672), (430, 738), (211, 738), (211, 617)], [10, 30, 30, 8, 8]))
    vent_ = F.outline(rounded(across((520, 752), (520, 604)), 14))
    b = Block((2160, 540, -1060), (2830, 815, 1060), 4.8)
    q = bumper_(b)
    f = both(q, -q - 26, 1)
    f = both(f, 2190 - b.x + 0.5 * np.clip(700 - b.y, 0, None), 6)
    f = cut(f, np.maximum(two(b, fogs), 2250 - b.x), 10)
    f = cut(f, np.maximum(face(b, vent_), 2500 - b.x), 8)
    f = cut(f, np.maximum(look(b, in_f) - 10, side_of(b)), 6)
    # a crease where the sides turn into the middle part
    f = f + 9 * ramp(0, 34, b.y - 700 - 0.9 * (np.abs(b.z) - 560)) * ramp(470, 540, np.abs(b.z)) * ramp(700, 640, np.abs(b.z)) * 0.5
    add("bumper", skin(b, f, 34000))
    b = Block((2520, 600, -540), (2830, 765, 540), 3.8)
    q = bumper_(b)
    add("trim", skin(b, both(both(q + 8, -q - 34, 1), two(b, pads) + 2, 9), 9000))
    add("trim", skin(b, both(both(honeycomb(b.z, b.y - 676, 24) - 3.4, np.abs(q + 34) - 9, 1), np.maximum(np.abs(b.z) - 206, face(b, vent_) - 4), 1), 12000))
    add("dark", skin(b, both(np.abs(q + 62) - 6, face(b, vent_) - 8, 1), 1800))
    b = Block((2300, 635, 680), (2760, 775, 930), 3.4)
    d, q = face(b, fogs), bumper_(b)
    add("trim", pair(skin(b, np.minimum(both(np.abs(q + 58) - 5, d - 6, 1), both(both(q + 10, -q - 60, 1), np.maximum(-d - 4, d - 6), 2)), 4000)))
    for z in (764, 850):
        far = both(np.abs(b.y - 711) - 25, np.abs(b.z - z) - 30, 14)
        add("gloss", pair(skin(b, both(both(q + 22, -q - 58, 1), np.maximum(far, -far - 6), 3), 2000)))
        add("lens", pair(skin(b, both(q + 28, np.maximum(far + 5, -q - 44), 4), 1200)))
    # the silver plate across the bottom, with openings for two hooks, and the skid plate that runs back under it
    plate = F.outline(rounded([(662, 648), (508, 640), (474, 604), (-474, 604), (-508, 640), (-662, 648), (-690, 552), (690, 552)], [12, 20, 20, 20, 20, 12, 20, 20]))
    hooks = F.outline(rounded([(470, 540), (426, 596), (318, 592), (290, 540)], [6, 14, 14, 6]))
    b = Block((2380, 535, -720), (2840, 660, 720), 4.2)
    q = bumper_(b, -9)
    f = both(both(q, -q - 24, 1), face(b, plate), 5)
    add("guard", skin(b, cut(f, two(b, hooks), 6), 14000))
    b = Block((2120, 360, -660), (2800, 640, 660), 5.0)
    back_ = 2760 - b.x
    wide_ = 620 - 0.20 * back_
    share = np.abs(b.z) / wide_
    slope = 552 - 0.20 * np.clip(back_, 0, None) - 0.00010 * np.clip(back_, 0, None) ** 2 + 80 * np.clip(share - 0.55, 0, None) ** 2 / 0.2
    ribs = ramp(26, 8, np.abs((np.abs(b.z) + 60) % 160 - 80)) * ramp(2740, 2660, b.x) * ramp(2230, 2330, b.x) * ramp(0.8, 0.6, share)
    f = both(np.abs(b.y - slope - 7 * ribs) - 7, np.maximum(np.abs(b.z) - wide_, np.maximum(b.x - 2784 + 219 * (b.z / 1000) ** 2 + 165 * (b.z / 1000) ** 8, 2180 - b.x)), 6)
    add("frame", skin(b, cut(f, np.maximum(np.abs(np.abs(b.z) - 382) - 84, 2660 - b.x), 8), 12000))
    for w in (1, -1):
        b = Block((2560, 500, min(w * 320, w * 450)), (2840, 600, max(w * 320, w * 450)), 3.4)
        x, z = b.x - 2730, np.abs(b.z) - 382
        ring_ = both(np.hypot(np.maximum(x, 0), z) - 36, np.abs(b.y - 556) - 12, 9)
        f = both(both(ring_, 2600 - b.x, 4), -(np.hypot(x - 4, z) - 17), 6)
        add("gloss", skin(b, f, 2500))
    # black air dam in front of the wheels
    b = Block((2180, 470, 700), (2560, 660, 1000), 5)
    f = both(np.abs(b.z - 960 + 0.55 * (b.x - 2230)) * 0.87 - 8, np.maximum(np.maximum(b.y - 650, 490 - b.y + 0.12 * (b.x - 2200)), np.maximum(b.x - 2520, 2230 - b.x)), 6)
    add("trim", pair(skin(b, f, 2500)))
    tag(add, 2800, 676, 1)

    # ---- bed ----
    b = Block((-2990, 540, 780), (-1130, 1450, 1010), 5.0)
    tail = S.outline(rounded([(-3050, 1330), (-2752, 1322), (-2738, 1262), (-2744, 1150), (-2812, 1030), (-2872, 952), (-3050, 946)], [4, 20, 50, 100, 100, 30, 4]))
    # the shoulder drops into a wide scallop around the light
    scooped = lambda q, inset=0.0: body(q, inset) + 8 * ramp(70, 10, S.read(tail, q.x, q.y))
    f = both(shell(b, 22, scooped), np.maximum(b.x + 1166 - 24 * ramp(1240, 1420, b.y), 788 - b.z), 5)
    f = both(f, np.where(b.x < -1900, 826 - b.y, 566 - b.y), 5)
    f = cut(f, look(b, in_r) - 26, 5)
    f = cut(f, look(b, tail), 5)
    f = both(f, b.y - 1424, 5)
    add("paint", skin(b, f, 26000, shape=scooped))
    fuel = np.hypot(b.x + 1345, b.y - 1194)
    add("paint", other(skin(b, cut(f, np.abs(fuel - 82) - 2, 2), 27000, shape=scooped)))
    # black rails and a flat cover over the bed
    b = Block((-2985, 1405, -960), (-1140, 1475, 960), 6.0)
    q = body(b)
    f = both(both(np.abs(b.z) - half(b.x, np.float32(1424)) + 6, np.maximum(b.y - 1456 - 8 * ramp(900, 860, np.abs(b.z)), 1425 - b.y), 10), np.maximum(-2962 - b.x, b.x + 1172), 8)
    for x0 in (-2350, -1750):
        f = cut(f, np.maximum(np.abs(b.x - x0) - 4, np.maximum(1458 - b.y, np.abs(b.z) - 850)), 3)
    add("trim", skin(b, f, 9000))
    # tail lights: a red frame, clear blocks above and below and a red one between them
    b = Block((-2985, 935, 782), (-2720, 1335, 1000), 3.4)
    d, q = np.maximum(look(b, tail) + 3, 791 - b.z), body(b)
    add("gloss", pair(skin(b, np.minimum(both(np.abs(q + 52) - 5, d, 1), both(both(q + 6, -q - 54, 1), np.maximum(-d - 4, d), 1)), 5000)))
    add("red", pair(skin(b, both(both(q + 3, -q - 30, 2), np.maximum(d, -d - 30), 6), 9000)))
    inner = d + 36
    for y0, y1, kind in ((1200, 1330, "lens"), (1086, 1192, "red"), (930, 1078, "lens")):
        add(kind, pair(skin(b, both(both(q + 9, -q - 40, 2), np.maximum(inner, np.maximum(y0 - b.y, b.y - y1)), 6), 4000)))
    q = body(b, 1)
    add("cover", pair(skin(b, both(both(q, -q - 4, 1), d + 1, 1), 3500, shape=lambda p: body(p, 1))))
    # tailgate, with a wide black panel and a handle over it
    b = Block((-2990, 850, -800), (-2900, 1450, 800), 4.4)
    gate = np.maximum(np.abs(b.z) - 783, np.maximum(864 - b.y, b.y - 1424))
    panel = np.maximum(np.abs(b.z) - 781, np.abs(b.y - 1140) - 132)
    f = both(shell(b, 26), gate, 6)
    f = cut(f, np.maximum(panel, -body(b) - 9), 2)
    grip_ = both(np.abs(b.y - 1366) - 20, np.abs(b.z) - 96, 10)
    f = cut(f, np.maximum(grip_, -body(b) - 24), 5)
    # a long soft step above the panel
    f = f + 5 * ramp(1334, 1318, b.y) * ramp(1280, 1292, b.y) * ramp(620, 560, np.abs(b.z))
    add("paint", skin(b, f, 24000, shape=body))
    q = body(b)
    bars = both(np.abs(b.y - 1146) - 52, np.abs(b.z) - 520, 10)
    f = both(both(q + 6, -q - 16, 1), panel + 2.5, 2)
    f = np.minimum(f, both(both(q - 2, -q - 10, 1), np.maximum(bars, -bars - 14), 5))
    for y in (1040, 1250):
        f = cut(f, np.maximum(np.abs(b.y - y) - 2, -q - 9), 2)
    add("trim", skin(b, f, 16000))
    add("dark", skin(b, both(np.abs(q + 28) - 4, grip_ - 6, 1), 900))
    b = Block((-2990, 1350, -100), (-2930, 1395, 100), 3)
    q = body(b)
    add("paint", skin(b, both(both(q + 1, -q - 12, 1), both(np.abs(b.y - 1374) - 9, np.abs(b.z) - 84, 6), 4), 1800))

    # ---- back bumper ----
    b = Block((-3110, 585, -1060), (-2360, 838, 1060), 5.0)
    a, z = np.abs(b.z) / 1000, np.abs(b.z)
    end = -3090 + 60 * a ** 2 + 90 * a ** 10
    lower = np.interp(z, [0, 330, 420, 520, 800, 900, 1050], [596, 596, 622, 716, 716, 676, 660]).astype(np.float32)
    f = both(both((end - b.x) * 0.95, z - 1000 + 24 * ramp(740, 600, b.y), 50), np.maximum(b.y - 828, lower - b.y), 14)
    f = both(f, np.where(z > 955, -999, b.x + 2700), 4)
    f = both(f, np.where(b.x > -2700, 955 - z, -999), 4)
    f = both(f, b.x + 2388 + 0.42 * (826 - b.y), 6)
    f = cut(f, np.maximum(np.abs(b.x + 2868 - 40 * ramp(700, 640, b.y)) - 2.5, 880 - z), 2)
    f = cut(f, both(both(np.abs(b.z) - 178, np.abs(b.y - 704) - 92, 10), b.x + 3056, 2), 6)
    f = f + 12 * ramp(776, 764, b.y) * ramp(350, 420, z) * ramp(930, 900, z) * (b.x < -2980)
    add("bumper", skin(b, f, 32000))
    b = Block((-2990, 815, -900), (-2900, 872, 900), 5)
    add("trim", skin(b, both(np.abs(b.y - 846) - 18, np.maximum(np.abs(b.x + 2930) - 24, np.abs(b.z) - 860), 4), 1500))
    tag(add, -3072, 712, -1)
    b = Block((-3060, 470, -110), (-2700, 600, 110), 4)
    f = both(both(np.abs(b.y - 536) - 42, np.abs(b.z) - 42, 8), np.maximum(-3046 - b.x, b.x + 2720), 3)
    f = cut(f, both(np.maximum(np.abs(b.y - 536), np.abs(b.z)) - 28, b.x + 2860, 2), 3)
    add("trim", skin(b, f, 3000))
    # two fat black pipes
    turned = lambda p, spot: {"pos": p["pos"] * [-1, 1, 1] + spot, "nor": p["nor"] * [-1, 1, 1], "tri": p["tri"][:, ::-1]}
    pipe = spin([(53, -420), (54, -8), (57, 0), (62, 0), (66, -6), (66, -230), (50, -260), (44, -420)], axis=0, sides=72)
    for w in (1, -1):
        add("gloss", turned(pipe, [-3062, 628, w * 690]))
        add("dark", turned(spin([(0, -240), (54, -240)], axis=0, sides=48), [-3062, 628, w * 690]))

    # ---- arches ----
    for o, i, x0, x1 in ((out_f, in_f, 1170, 2480), (out_r, in_r, -2580, -1220)):
        b = Block((x0, 470, 880), (x1, 1262, 1115), 4.6)
        d, e = look(b, o), look(b, i)
        # rises off the body fast, then rolls over toward the wheel
        away = np.clip(-d, 0, None)
        reach = 984 + 106 * (1 - np.exp(-away / 46)) - 46 * ramp(700, 520, b.y)
        f = both(both(d, (b.z - reach) * 0.55, 10), np.maximum(-e, 930 - b.z), 8)
        f = cut(f, both(b.z - reach + 26, 12 - e, 6), 5)
        f = both(f, (560 if x0 > 0 else 520) - b.y, 8)
        if x0 > 0:
            f = both(f, np.where(b.x > 2100, 806 - b.y, -999), 4)
        else:
            f = both(f, np.where(b.x < -2200, 640 - b.y, -999), 6)
        lights_ = S.outline(rounded([(2353, 960), (2404, 958), (2462, 872), (2424, 852)] if x0 > 0 else [(-2453, 946), (-2350, 946), (-2420, 836), (-2506, 838)], 6))
        g = look(b, lights_)
        add("flare", pair(skin(b, cut(f, np.maximum(g - 1, reach - 9 - b.z), 3), 24000)))
        add("lens" if x0 > 0 else "red", pair(skin(b, both(both(b.z - reach + 3, reach - 14 - b.z, 1), g + 2, 3), 1200)))
        # the dark liner behind it
        b = Block((x0 + 60, 520, 560), (x1 - 60, 1240, 960), 12)
        e = look(b, i)
        add("dark", pair(skin(b, both(both(e - 60, 18 - e, 1), np.maximum(np.abs(b.z - 760) - 190, 560 - b.y), 1), 5000)))

    # ---- small things ----
    mirror(add, (950, 1428, 1122), size=(92, 92, 118), foot=(150, -24, -190), light="marker")
    # the board to step on, held by four arms
    b = Block((-960, 460, 850), (1330, 560, 1100), 5.0)
    f = both(both(np.abs(b.y - 505) - 17, np.abs(b.z - 1000) - 66, 14), np.abs(b.x - 200) - 1105, 14)
    f = f + 1.6 * (np.abs((b.x / 34) % 1 - 0.5) < 0.2) * (b.y > 518) * (np.abs(b.z - 1000) < 46) * (np.abs(((b.x + 1000) % 1050) - 525) < 330)
    for x in (-760, -120, 520, 1140):
        f = np.minimum(f, both(rod(b.x * 0 + x, b.y, b.z, (x, 545, 840), (x, 505, 980), 20, flat=False), np.abs(b.x - x) - 26, 4))
    add("trim", pair(skin(b, f, 12000)))
    # roof lights and the antenna
    b = Block((-1010, 1960, 380), (-820, 2030, 560), 3)
    base = ROOF(b.x) - 24 * (b.z / 500) ** 2
    add("trim", pair(skin(b, both(both(b.y - base - 34 + 0.0022 * (b.x + 910) ** 2, base - 6 - b.y, 2), both(np.abs(b.x + 915) - 80, np.abs(b.z - 470) - 50, 26), 8), 1800)))
    b = Block((1290, 1470, 590), (1330, 1960, 625), 2.6)
    add("trim", skin(b, rod(b.x, b.y, b.z, (1305, 1478, 604), (1305, 1950, 608), 5, 2.6, flat=False), 900))
    # frame, axles and everything dark underneath
    b = Block((-2900, 400, 0), (2300, 640, 900), 14)
    f = both(both(np.abs(b.x + 250) - 2560, np.abs(b.z - 430) - 60, 10), np.abs(b.y - 545) - 60, 10)
    f = np.minimum(f, both(both(np.abs(b.x - 60) - 1040, b.z - 760, 40), np.abs(b.y - 575) - 45, 20))
    f = np.minimum(f, both(both(np.abs(b.x + 2360) - 420, b.z - 520, 40), np.abs(b.y - 560) - 70, 20))
    f = np.minimum(f, np.minimum(np.hypot(b.x - AXLE, b.y - 457) - 46, np.hypot(b.x + AXLE, b.y - 457) - 56) + np.where(b.z > 830, 99, 0))
    f = np.minimum(f, np.sqrt((b.x + AXLE) ** 2 + (b.y - 457) ** 2 + (b.z * 0.9) ** 2) - 170 + np.where(b.y < 410, 99, 0))
    add("dark", pair(skin(b, f, 9000)))

    done = {k: glue(*v) for k, v in parts.items() if v}
    rubber = chunky(318, 76, 17)
    done["wheels"] = glue(*[pair(moved(rubber, (s * AXLE, HUB, TRACK))) for s in (1, -1)])
    light(done, shadow=f"{out}/raptor-shade.png")
    del done["wheels"]
    write(f"{out}/raptor.glb", done)

    front = 108
    disc, cal = brake(350, front - 74)
    spokes, band, bolts, cap = fang(17, front)
    write(f"{out}/raptor-wheel.glb", light({"tire": rubber, "rim": glue(spokes, barrel(17, 8.5, front - 8)), "lip": band, "chrome": bolts, "gloss": cap, "disc": disc, "caliper": cal}, ground=-2000))


if __name__ == "__main__":
    raptor(sys.argv[1] if len(sys.argv) > 1 else ".")
