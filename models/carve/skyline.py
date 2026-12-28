# a nissan skyline gt-r v-spec ii, the r34. x runs toward the front with zero halfway between the axles, y up from the ground, z out to the right. millimetres
import pickle
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from bits import cup, handle, mirror, tag
from inside import cabin, hollow
from mesh import glue, light, moved, other, pair, skin, spin, write
from solid import Block, Sheet, both, curve, cut, join, ramp, rod, rounded
from wheels import barrel, brake, tire

AXLE = 1332.5
HUB = 318.0
TRACK = 742.0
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
WIDE = line((2300, 838), (1900, 860), (1580, 870), (1332, 872), (1050, 852), (800, 844), (0, 842), (-500, 844), (-800, 856), (-1100, 872), (-1332, 878), (-1600, 876), (-1900, 868), (-2300, 850), soft=110)
SIDE = line((150, -30), (240, -20), (350, -6), (450, 0), (700, 0), (820, -8), (900, -22), (1200, -60), soft=50)
CREASE = line((2300, 640), (1900, 700), (1332, 790), (700, 830), (-500, 840), (-1332, 850), (-1900, 850), (-2300, 840), soft=160)
DECK = line((2400, 590), (2300, 650), (2190, 708), (2100, 752), (1933, 806), (1700, 862), (1500, 896), (1332, 916), (1000, 944), (700, 962), (0, 970), (-1000, 985), (-1500, 968), (-1800, 950), (-2050, 930), (-2200, 912), (-2300, 892), soft=40)
NOSE = line((800, 2080), (750, 2140), (712, 2192), (684, 2234), (650, 2246), (600, 2252), (560, 2268), (500, 2280), (440, 2278), (360, 2264), (290, 2246), (240, 2240), (200, 2240), soft=9)
TAIL = line((1000, -2130), (940, -2184), (900, -2200), (815, -2206), (730, -2212), (690, -2216), (668, -2244), (640, -2262), (560, -2264), (450, -2256), (330, -2238), (240, -2215), soft=8)
ROOF = line((1000, 880), (820, 960), (600, 1066), (300, 1213), (170, 1272), (50, 1310), (-200, 1345), (-450, 1357), (-700, 1346), (-850, 1318), (-950, 1284), (-1200, 1166), (-1450, 1040), (-1600, 964), (-1800, 860), soft=50)


FLARE = PchipInterpolator([200, 298, 331, 523, 572, 700], [1840, 1868, 1872, 1812, 1754, 1700])


def half(x, y):
    up = np.clip(y - CREASE(x), -40, None)
    # full arches over all four wheels, fuller at the back
    arch = sum(k * np.exp(-((x - a) / w) ** 2 - ((y - 660) / 170) ** 2) for a, k, w in ((AXLE, 14, 330), (-AXLE, 18, 380)))
    lip = sum(6 * np.exp(-((np.hypot(x - a, y - HUB) - 372) / 18) ** 2) for a in (AXLE, -AXLE)) * ramp(230, 300, y)
    # behind this line the bumper follows the flare, in front of it the side steps in
    step = 11 * ramp(0, 12, x - FLARE(y)) * ramp(2060, 1880, x) * ramp(290, 330, y) * ramp(585, 550, y)
    fold = 4 * ramp(541, 533, y) * ramp(420, 520, y) * ramp(-850, -760, x) * ramp(850, 780, x)
    return WIDE(x) + SIDE(y) + arch + lip - step - fold - 0.30 * (np.sqrt(up ** 2 + 200) + up) / 2 - 0.0030 * np.clip(up, 0, None) ** 2


def deck(x, z):
    a = np.abs(z)
    front = ramp(300, 900, x)
    # the middle of the hood sits a little higher, between two soft folds that spread toward the windshield
    fold = 250 + 0.20 * (2200 - x)
    return DECK(x) - (44 * front + 20) * (a / 800) ** 2 + 9 * front * ramp(fold + 40, fold - 40, a) * ramp(2180, 1900, x)


# side is how wide the car is at a spot. a wider set of fenders brings its own
def low(b, inset=0.0, side=half):
    a = np.abs(b.z) / 1000
    f = both(np.abs(b.z) - side(b.x, b.y), b.y - deck(b.x, b.z), 74)
    # from above the bumper is squarer than the lights over it
    k = ramp(560, 620, b.y)
    bow = (1 - k) * (120 * a ** 2 + 520 * a ** 4) + k * (182 * a ** 2 + 747 * a ** 4)
    f = both(f, (b.x - NOSE(b.y) + bow) * 0.88, 60)
    q = ramp(700, 660, b.y)
    f = both(f, (TAIL(b.y) + (1 - q) * (100 * a ** 2 + 200 * a ** 4) + q * (50 * a ** 2 + 130 * a ** 4) - b.x) * 0.93, 48)
    return f + inset


# windshield, roof and back glass are one long line, bowed across the car
def top(b, inset=0.0):
    bow = (b.z / 660) ** 2
    x = b.x + 80 * bow * ramp(-100, 500, b.x) - 50 * bow * ramp(-700, -1200, b.x)
    tilt = 1 / np.sqrt(1 + ((ROOF(x + 5) - ROOF(x - 5)) / 10) ** 2)
    f = (b.y - ROOF(x) + 26 * (b.z / 560) ** 2 * ramp(300, -100, b.x) * ramp(-1300, -900, b.x)) * tilt
    side = np.abs(b.z) - 742 + 0.514 * np.clip(b.y - 931, -60, None) + 0.00006 * np.clip(-900 - b.x, 0, None) ** 2
    f = both(f, side * 0.89, 46)
    # it ends inside the hood and the trunk
    return both(f, np.maximum(b.x - 980, -1720 - b.x), 20) + inset


def body(b, inset=0.0, side=half):
    return join(low(b, side=side), top(b), 40) + inset


S = Sheet((-2400, 100), (2400, 1450), 4.0)
F = Sheet((-1000, 100), (1000, 1450), 3.0)
U = Sheet((-2400, -1000), (2400, 1000), 5.0)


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


# woven wire: two sets of slanted wires that cross into flat diamonds
def woven(a, b, wide=22.0, tall=10.0, wire=1.5):
    k = 1 / np.hypot(1 / wide, 1 / tall)
    one, two = ((a / wide + s * b / tall) % 1 for s in (1, -1))
    return np.minimum(np.minimum(one, 1 - one), np.minimum(two, 1 - two)) * k - wire


DOOR = rounded([(655, 960), (662, 915), (690, 806), (735, 560), (735, 359), (690, 332), (-342, 330), (-450, 386), (-545, 507), (-590, 640), (-588, 723), (-579, 856), (-594, 960)], [6, 60, 200, 60, 30, 30, 60, 60, 160, 60, 60, 80, 6])
GLASS = rounded([(-1050, 971), (-940, 1115), (-745, 1264), (-600, 1288), (-450, 1296), (-150, 1286), (0, 1269), (120, 1220), (372, 1080), (610, 932), (570, 921), (325, 918), (75, 918), (-550, 943), (-1035, 968)], [8, 300, 90, 200, 300, 300, 200, 200, 200, 8, 14, 200, 300, 400, 8])
ROUND = np.column_stack([np.cos(np.linspace(0, 2 * np.pi, 40, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 40, endpoint=False))]) * 358
FRONT_OPEN = curve(ROUND + [AXLE, HUB], 120)
REAR_OPEN = FRONT_OPEN - [2 * AXLE, 0]
HOOD = rounded([(2146, 0), (2147, 388), (1926, 654), (1687, 689), (1392, 695), (769, 707), (905, 0), (769, -707), (1392, -695), (1687, -689), (1926, -654), (2147, -388)], [900, 24, 60, 200, 300, 20, 900, 20, 300, 200, 60, 24])
SCREEN = rounded([(770, -670), (876, 0), (770, 670), (148, 505), (134, 0), (148, -505)], [40, 1200, 40, 50, 1200, 50])
BACK = rounded([(-940, -509), (-887, 0), (-940, 509), (-1440, 655), (-1500, 594), (-1530, 0), (-1500, -594), (-1440, -655)], [50, 1200, 50, 60, 60, 1200, 60, 60])
TRUNK = rounded([(-1488, -608), (-1530, 0), (-1488, 608), (-1537, 663), (-1856, 549), (-1990, 440), (-2100, 415), (-2400, 412), (-2400, -412), (-2100, -415), (-1990, -440), (-1856, -549), (-1537, -663)], [30, 900, 30, 30, 200, 60, 60, 4, 4, 60, 60, 200, 30])

# where the back bumper starts, along the side and around the corner
TAIL_SEAM = PchipInterpolator([-2300, -2140, -2083, -1595, -1300], [697, 697, 672, 610, 590])


# where the cabin starts and ends
ROOM = {"floor": 215, "belt": 895, "front": 790, "back": -960, "back_top": -1330, "wall": 95}


# the first gt-r wheel: six long spokes that fan out at the hub and lean into the rim
def star(rim, face, dish=30):
    r = rim * 25.4 / 2
    b = Block((-r, -r, face - 96), (r, r, face + 6), 2.2)
    q, a = np.hypot(b.x, b.y), np.arctan2(b.y, b.x) - np.pi / 2
    a = (a + np.pi / 6) % (np.pi / 3) - np.pi / 6
    p, s = q * np.cos(a), np.abs(q * np.sin(a))
    u = np.clip((q - 52) / (r - 66), 0, 1)
    wide = 14 + 20 * (1 - u) ** 2.6 + 9 * ramp(0.86, 1, u)
    front = face - 5 - dish * (1 - u) ** 1.5
    # a soft ridge down the middle, each side falls away
    f = both(both(s - wide, 6 - p, 3), np.maximum(b.z - front + 0.020 * s ** 2, front - 42 + 14 * u - b.z), 5)
    low = face - 5 - dish
    f = join(f, both(q - 60, np.maximum(b.z - low - 2, low - 52 - b.z), 10), 26)
    f = both(f, q - r + 8, 1.5)
    f = join(f, both(np.maximum(r - 17 - q, q - r + 8), np.maximum(b.z - face + 6, face - 40 - b.z), 4), 16)
    f = cut(f, np.maximum(q - 36, low - 14 - b.z), 3)
    # a black cap inside a notched ring
    cap = spin([(0, low + 6), (22, low + 5), (27, low + 1), (28, low - 18)], sides=64)
    ring = spin([(28, low - 6), (28, low + 3), (34, low + 3), (35, low - 14)], sides=12)
    return skin(b, f, 28000), glue(cap, ring)


def skyline(out):
    parts = {}
    # parts you can swap carry the name of their spot in front, like hood:paint
    spot = [""]
    add = lambda name, *p: parts.setdefault(spot[0] + name, []).extend(p)
    door, glass_, f_open, r_open = (S.outline(o) for o in (DOOR, GLASS, FRONT_OPEN, REAR_OPEN))
    lid, screen, back_glass, trunk = (U.outline(o) for o in (HOOD, SCREEN, BACK, TRUNK))
    grille = F.outline(rounded(across((316, 674), (322, 558)), [10, 16, 16, 10]))
    mouth = F.outline(rounded(across((323, 477), (325, 288)), [18, 18, 18, 18]))
    side_in = F.outline(rounded([(704, 407), (474, 411), (477, 338), (718, 332)], [10, 14, 14, 26]))
    around_in = F.outline(rounded([(706, 414), (470, 418), (396, 404), (440, 312), (716, 308)], [10, 40, 40, 30, 20]))
    slot = F.outline(rounded([(703, 261), (482, 261), (380, 209), (690, 211)], [5, 10, 6, 5]))
    fog = F.outline(rounded([(682, 524), (584, 527), (583, 463), (686, 460)], [12, 12, 12, 12]))
    lamp = F.outline(rounded([(757, 668), (738, 722), (702, 742), (654, 746), (520, 726), (391, 706), (394, 628), (410, 611), (560, 608), (748, 612)], [30, 24, 40, 40, 300, 12, 14, 14, 300, 16]))
    front_of = lambda b: 1700 - b.x
    two = lambda b, o: np.minimum(face(b, o), face(b, o[::-1]))
    ports = lambda b: np.maximum(np.minimum(np.minimum(face(b, grille), face(b, mouth)), np.minimum(np.minimum(two(b, side_in), two(b, slot)), two(b, fog))), front_of(b))
    lights = lambda b: np.maximum(two(b, lamp), front_of(b))
    # the fender ends at the headlight and at the bumper line under it
    fender_end = lambda b: np.maximum(616 - b.y, 396 - np.abs(b.z))

    # ---- sides ----
    b = Block((-620, 315, 600), (760, 985, 920), 3.8)
    f = both(shell(b), look(b, door) + GAP / 2, 5)
    f = cut(f, look(b, glass_), 5)
    add("paint", pair(skin(b, cut(f, cup(b, half, -385, 822, wide=84), 4), 20000, shape=body)))
    # front fender, from the door to the headlight
    spot[0] = "nose:"
    b = Block((640, 225, 380), (2190, 990, 920), 4.4)
    f = both(shell(b), np.maximum(-look(b, door) + GAP / 2, 640 - b.x), 4)
    f = both(f, np.where(b.x > 1480, fender_end(b) + GAP / 2, 377 - b.y), 3)
    f = cut(f, np.maximum(above(b, lid) - GAP, 640 - b.y), 5)
    f = cut(f, look(b, f_open), 6)
    f = cut(f, lights(b), 4)
    f = cut(f, look(b, glass_), 5)
    f = cut(f, np.maximum(above(b, screen), 900 - b.y), 5)
    f = cut(f, np.maximum(np.maximum(640 - b.x, b.x - 905), np.maximum(b.z - 660, 900 - b.y)), 2)
    add("paint", pair(skin(b, f, 20000, shape=body)))
    spot[0] = ""
    # back corner, up into the roof post, with a round fuel door on the right side only
    bumper = lambda b: TAIL_SEAM(b.x).astype(np.float32) - b.y
    # the small panel the lights sit in has its own seam around the corner
    corner = lambda b: b.x + 2058 - 124 * ramp(765, 600, np.abs(b.z)) + 26 * ramp(860, 930, b.y)
    b = Block((-2110, 230, 360), (-425, 1300, 920), 4.8)
    f = both(shell(b), np.maximum(-look(b, door) + GAP / 2, np.where(b.x < -1500, np.maximum(bumper(b), -corner(b)) + GAP / 2, 378 - b.y)), 4)
    f = cut(f, look(b, glass_), 6)
    f = cut(f, np.maximum(above(b, trunk) - GAP, 850 - b.y), 5)
    f = cut(f, np.maximum(above(b, back_glass), 940 - b.y), 6)
    f = cut(f, look(b, r_open), 6)
    f = both(f, 372 - b.z, 1)
    add("paint", other(skin(b, f, 26000, shape=body)))
    fuel = S.outline(rounded([(-1778, 902), (-1640, 900), (-1582, 800), (-1603, 733), (-1755, 740), (-1813, 850)], [30, 40, 40, 30, 30, 40]))
    add("paint", skin(b, cut(f, np.abs(look(b, fuel)) - 1.4, 1.5), 27000, shape=body))
    # sills, a little fuller than the doors over them
    wide_ = lambda q, inset=0.0: body(q, inset) - 7 * ramp(392, 372, q.y)
    b = Block((-1010, 205, 600), (1060, 392, 930), 4.0)
    f = shell(b, 26, wide_)
    f = both(f, np.maximum(look(b, door) * -1 + GAP / 2, np.where(b.x > 0, b.y - 374, b.y - 377)), 2)
    f = both(f, 232 - b.y, 8)
    f = cut(f, np.minimum(look(b, f_open), look(b, r_open)), 6)
    add("paint", pair(skin(b, f, 12000, shape=wide_)))
    b = Block((-1010, 190, 560), (1060, 262, 900), 5)
    f = both(both(wide_(b, 24), np.abs(b.y - 226) - 24, 6), np.maximum(580 - b.z, -np.minimum(look(b, f_open), look(b, r_open)) + 4), 3)
    add("trim", pair(skin(b, f, 2500)))
    # windows with a black edge, and the post behind the door glass
    b = Block((-1070, 905, 480), (630, 1312, 800), 3.2)
    d = look(b, glass_)
    f = body(b, 8)
    add("glass", pair(skin(b, both(both(f, -f - 16, 1), d - 6, 1), 7000, shape=lambda q: body(q, 8))))
    f = body(b, 1)
    ring = np.maximum(d - 5, -d - 14)
    post = both(np.abs(b.x + 444 + 0.198 * (b.y - 1262)) * 0.98 - 31 - 4 * ramp(1262, 943, b.y), d, 1)
    add("gloss", pair(skin(b, both(both(f, -f - 10, 1), np.minimum(ring, post), 3), 16000, shape=lambda q: body(q, 1))))
    # dark behind every gap
    b = Block((-2260, 180, 0), (2280, 1370, 890), 16)
    f = body(b, 42)
    f = cut(f, np.maximum(np.minimum(np.hypot(b.x - AXLE, b.y - HUB), np.hypot(b.x + AXLE, b.y - HUB)) - 368, 560 - b.z), 10)
    # room for the grille, the headlights and the round lights
    f = cut(f, np.maximum(2060 - b.x, b.y - 690), 5)
    f = cut(f, np.maximum(1690 - b.x, np.maximum(380 - b.z, b.y - 750)), 5)
    f = cut(f, np.maximum(1960 - b.x, b.y - 450), 5)
    f = cut(f, np.maximum(b.x + 2060, np.maximum(340 - b.z, 720 - b.y)), 5)
    f = cut(f, np.maximum(b.x + 2000, b.y - 440), 5)
    f = both(f, np.where(b.x < -1600, 330, 215) - b.y, 10)
    f = hollow(f, b, body, **ROOM)
    add("dark", pair(skin(b, f, 12000)))

    # ---- hood, roof and back ----
    spot[0] = "hood:"
    b = Block((740, 640, -730), (2170, 1000, 730), 4.4)
    # one small sunken scoop on the left, it feeds air to the turbos
    duct = U.outline(rounded([(1374, -379), (1379, -303), (1455, -321), (1530, -326), (1464, -362)], [5, 5, 60, 5, 60]))
    f = both(shell(b), above(b, lid) + GAP / 2, 4)
    f = both(f, 640 - b.y, 2)
    f = cut(f, above(b, duct), 4)
    add("hood", skin(b, f, 28000, shape=body))
    b = Block((1355, 800, -395), (1550, 930, -290), 2.4)
    d, q = above(b, duct), body(b)
    sunk = 34 * ramp(1530, 1385, b.x) + 4
    add("trim", skin(b, both(np.maximum(q + sunk, -q - sunk - 6), d - 5, 1), 1500))
    spot[0] = ""
    b = Block((-1010, 980, -640), (330, 1385, 640), 4.6)
    f = shell(b)
    f = cut(f, above(b, screen), 7)
    f = cut(f, above(b, back_glass), 7)
    f = cut(f, look(b, glass_), 6)
    # the roof ends where the back corner and the front post start
    f = both(f, np.where(b.x < -460, -9, 1235 - b.y), 1)
    f = cut(f, np.maximum(np.maximum(b.x + 470, 372 - np.abs(b.z)), b.y - 1300), 1)
    add("roof", skin(b, f, 18000, shape=body))
    # front posts
    b = Block((-120, 905, 420), (830, 1245, 800), 3.8)
    f = both(shell(b), b.y - 1238, 1)
    f = cut(f, above(b, screen), 7)
    f = cut(f, look(b, glass_), 6)
    f = both(f, np.maximum(-look(b, door) + GAP, b.x - 640), 3)
    f = cut(f, above(b, lid) - GAP, 3)
    add("paint", pair(skin(b, f, 6000, shape=body)))
    for o, low_, high, n in ((screen, (100, 920, -700), (900, 1340, 700), 6000), (back_glass, (-1550, 950, -680), (-870, 1345, 680), 6000)):
        b = Block(low_, high, 4.6)
        d = above(b, o)
        f = body(b, 9)
        add("glass", skin(b, both(both(f, -f - 14, 1), d - 5, 1), n, shape=lambda q: body(q, 9)))
        f = body(b, 3)
        add("rubber", skin(b, both(both(f, -f - 10, 1), np.maximum(d - 6, -d - 24), 4), n, shape=lambda q: body(q, 3)))
    holes = lambda q: np.minimum(np.minimum(look(q, glass_), above(q, screen)), above(q, back_glass) + np.where(q.x > -860, 200, 0))
    # the driver sits on the right
    cabin(add, body, holes, **ROOM, hip=(-290, 420, 345), rear=(-900, 460, 1000, 430), wheel=(290, 780, 345), dash=(480, 850), wide=820, tall=600, view=(230, 1150), top=1385)
    # cowl and wipers
    b = Block((640, 880, -720), (930, 990, 720), 4)
    f = body(b, 14)
    f = both(both(f, -f - 10, 1), np.maximum(-above(b, screen) - 4, -above(b, lid) - 6), 2)
    f = both(f, np.maximum(740 - b.x - 60, np.abs(b.z) - 660), 1)
    add("trim", skin(b, f, 4000))
    for z0 in (-20, 560):
        spots = [np.array([x, 0, z]) for x, z in ((848, z0 - 10), (826, z0 - 280), (796, z0 - 540))]
        for p in spots:
            p[0] -= 90 * (p[2] / 660) ** 2
            p[1] = ROOF(p[0] + 80 * (p[2] / 660) ** 2) + 9
        for a, c in zip(spots[:-1], spots[1:]):
            b = Block(np.minimum(a, c) - 16, np.maximum(a, c) + 16, 3)
            add("trim", skin(b, rod(b.x, b.y, b.z, a, c, 7, 6, flat=False), 600))
    # trunk lid, down between the round lights
    lower_edge = F.outline(rounded(across((690, 1200), (690, 905), (420, 893), (352, 862), (319, 800), (312, 723)), [4, 10, 40, 40, 40, 6, 6, 40, 40, 40, 10, 4]))
    b = Block((-2260, 700, -680), (-1470, 1040, 680), 4.4)
    lid_zone = lambda b: np.maximum(above(b, trunk), face(b, lower_edge))
    f = both(shell(b, 24), lid_zone(b) + GAP / 2, 4)
    # a shallow bed the brake light lies in
    brake_light = both(np.abs(b.y - 893) - 15, np.abs(b.z) - 92, 8)
    f = cut(f, np.maximum(brake_light, np.maximum(b.x + 2120, -body(b) - 9)), 2)
    f = cut(f, np.maximum(np.maximum(np.hypot(b.y - 822, b.z - 205) - 14, b.x + 2150), -body(b) - 40), 2)
    add("paint", skin(b, f, 20000, shape=body))
    b = Block((-2230, 870, -110), (-2120, 916, 110), 2.4)
    q = body(b, 1)
    add("red", skin(b, both(both(q, -q - 12, 1), both(np.abs(b.y - 893) - 13, np.abs(b.z) - 90, 7), 2), 1500))
    lock = spin([(0, 3), (8, 3), (11, 2), (12, -14)], axis=0, sides=32)
    add("chrome", {"pos": lock["pos"] * [-1, 1, 1] + [-2200, 822, 205], "nor": lock["nor"] * [-1, 1, 1], "tri": lock["tri"][:, ::-1]})

    # ---- nose ----
    spot[0] = "nose:"
    b = Block((1480, 190, -900), (2310, 730, 900), 4.4)
    f = shell(b, 26)
    f = both(f, -above(b, lid) * np.where(b.y > 640, 1, 0) + GAP / 2 - np.where(b.y > 640, 0, 9), 4)
    f = both(f, -fender_end(b) + GAP / 2, 4)
    f = both(f, 202 - b.y, 4)
    f = cut(f, np.maximum(look(b, f_open), 480 - np.abs(b.z)), 6)
    # the lip under the bumper is its own piece
    f = cut(f, np.maximum(np.abs(b.y - 272 - 0.02 * np.abs(b.z) * ramp(500, 900, np.abs(b.z))) - 1.4, -body(b) - 5), 1.5)
    # a shallow scoop around the side intakes
    f = cut(f, np.maximum(two(b, around_in), np.maximum(front_of(b), -body(b) - 12)), 14)
    f = cut(f, ports(b), 12)
    f = cut(f, lights(b), 5)
    add("paint", skin(b, f, 46000, shape=body))
    for field, low_, high, deep, n in ((grille, 545, 685, 60, 30000), (mouth, 275, 490, 78, 40000)):
        spot[0] = "nose:" if field is mouth else ""
        b = Block((2090, low_, -340), (2300, high, 340), 2.6)
        d, q = face(b, field), body(b)
        wire = both(both(woven(b.z, b.y), np.abs(q + deep) - 3, 1), d - 4, 1)
        add("trim", skin(b, wire, n))
        b = Block((2060, low_ - 8, -350), (2310, high + 8, 350), 5)
        d, q = face(b, field), body(b)
        add("dark", skin(b, both(np.abs(q + deep + 34) - 6, d - 8, 1), 1800))
        # the painted wall of the opening
        add("paint", skin(b, both(both(q + 8, -q - deep - 30, 1), np.maximum(-d - 4, d - 10), 2), 7000))
    # side intakes and the low slots, wire behind both
    for field, box, deep in ((side_in, ((1880, 325, 460), (2280, 420, 730)), 40), (slot, ((1860, 200, 365), (2270, 275, 720)), 34)):
        b = Block(*box, 2.8)
        d, q = face(b, field), body(b)
        add("trim", pair(skin(b, both(both(woven(b.z, b.y, 14, 9, 1.4), np.abs(q + deep) - 3, 1), d - 3, 1), 9000)))
        add("dark", pair(skin(b, both(np.abs(q + deep + 22) - 5, d - 6, 1), 1500)))
        add("paint" if deep == 40 else "trim", pair(skin(b, both(both(q + 9, -q - deep - 20, 1), np.maximum(-d - 4, d - 7), 2), 4000)))
    # fog lamps, ribbed glass in a dark bowl
    b = Block((1980, 445, 565), (2240, 542, 705), 2.6)
    d, q = face(b, fog), body(b)
    add("gloss", pair(skin(b, both(both(q + 5, -q - 40, 1), np.maximum(d + 1, -d - 6), 2), 3000)))
    add("chrome", pair(skin(b, both(np.abs(q + 34) - 4, d + 3, 1), 900)))
    add("lens", pair(skin(b, both(both(q + 9, -q - 15, 1), d + 6, 2), 1500)))
    spot[0] = ""
    # headlights: a dark bowl, a small corner light, a wide one and a round one, and a clear cover
    b = Block((1690, 596, 375), (2250, 755, 800), 3.0)
    d, q = face(b, lamp), body(b)
    add("gloss", pair(skin(b, both(np.minimum(both(np.abs(q + 74) - 4, d - 5, 1), both(both(q + 6, -q - 76, 1), np.maximum(-d - 3, d - 5), 1)), front_of(b), 1), 7000)))
    for z, y, r, kind in ((702, 678, 24, "corner"), (627, 677, 42, "lens"), (500, 666, 38, "lens")):
        c = Block((1740, y - r - 12, z - r - 12), (2250, y + r + 12, z + r + 12), 2.2)
        q = body(c)
        far = np.hypot(c.z - z, c.y - y)
        # a shiny bowl, deeper in the middle
        bowl = q + 26 + 34 * (1 - np.clip(far / r, 0, 1) ** 2)
        add("chrome", pair(skin(c, both(both(np.maximum(bowl, -bowl - 5), far - r - 3, 2), front_of(c), 1), 2600)))
        glow = both(far - r * (0.4 if kind == "lens" else 0.6), np.maximum(q + 22 + 0.012 * far ** 2, -q - 50), 3)
        add("lens", pair(skin(c, both(glow, front_of(c), 1), 1200)))
        hoop = both(np.abs(far - r - 4) - 3, np.maximum(q + 20, -q - 40), 2)
        add("chrome" if kind == "lens" else "gloss", pair(skin(c, both(hoop, front_of(c), 1), 1500)))
    q = body(b, 2)
    add("cover", pair(skin(b, both(both(both(q, -q - 5, 1), d + 1, 1), front_of(b), 1), 5000, shape=lambda p: body(p, 2))))
    # the carbon splitter
    spot[0] = "nose:"
    b = Block((1660, 145, -900), (2330, 215, 900), 4.0)
    a = np.abs(b.z) / 1000
    reach = 2262 - 120 * a ** 2 - 520 * a ** 4
    f = both(both((b.x - reach) * 0.88, np.abs(b.z) - half(b.x, np.float32(240)) - 6, 60), np.abs(b.y - 182 + 0.012 * (b.x - 1900)) - 13, 6)
    f = np.minimum(f, both(both((b.x - reach + 34) * 0.88, np.abs(b.z) - half(b.x, np.float32(240)) + 26, 60), np.abs(b.y - 198) - 12, 3))
    f = both(f, 1690 - b.x, 4)
    add("gloss", skin(b, cut(f, np.maximum(look(b, f_open), 480 - np.abs(b.z)), 4), 10000))
    tag(add, 2292, 392, 1)
    spot[0] = ""

    # ---- tail ----
    # the panel the round lights sit in, between the trunk and the back corner
    tail_two = lambda b: np.minimum(np.hypot(np.abs(b.z) - 623, b.y - 818) - 85, np.hypot(np.abs(b.z) - 442, b.y - 805) - 75)
    b = Block((-2260, 680, -860), (-1880, 960, 860), 3.8)
    f = both(shell(b, 24), np.maximum(corner(b), bumper(b)) + GAP / 2, 4)
    f = both(f, -lid_zone(b) + GAP / 2, 4)
    f = cut(f, tail_two(b), 5)
    add("paint", skin(b, f, 24000, shape=body))
    for z, y, r, middle in ((623, 818, 83, "red"), (442, 805, 73, "amber")):
        b = Block((-2260, y - r - 8, z - r - 8), (-2020, y + r + 8, z + r + 8), 2.4)
        q, far = body(b), np.hypot(b.z - z, b.y - y)
        add("gloss", pair(skin(b, both(np.minimum(both(np.abs(q + 44) - 4, far - r + 1, 1), both(both(q + 1, -q - 46, 1), np.abs(far - r + 2) - 2.5, 1)), b.x + 2030, 1), 4000)))
        # an outer ring, a step down, then a round middle that bulges out
        outer = both(both(q - 3 + 0.004 * (far - r * 0.75) ** 2, -q - 14, 1), np.abs(far - r * 0.755) - r * 0.205, 4)
        add("red", pair(skin(b, outer, 5000)))
        lens_ = both(np.maximum(q + 2 + 0.006 * far ** 2 * (60 / r) ** 2, -q - 20), far - r * 0.50, 3)
        add(middle, pair(skin(b, lens_, 2400)))
        add("chrome", pair(skin(b, both(np.abs(q + 26) - 3, far - r + 4, 1), 900)))
    # the bumper, cut away in the middle under the plate
    under = F.outline(rounded(across((640, 421), (655, 322), (700, 100)), [40, 24, 4, 4, 24, 40]))
    hem = lambda b: np.where(np.abs(b.z) > 640, 318 + 16 * ramp(700, 860, np.abs(b.z)) - 52 * ramp(-2020, -1780, b.x), 330)
    b = Block((-2290, 225, -900), (-1480, 715, 900), 4.4)
    f = shell(b, 28)
    f = both(f, -bumper(b) + GAP / 2, 4)
    f = both(f, hem(b) - b.y, 6)
    f = cut(f, np.maximum(look(b, r_open), 480 - np.abs(b.z)), 6)
    f = cut(f, np.maximum(face(b, under), b.x + 1900), 10)
    # pockets for the plate and the two lamps beside it
    pocket = F.outline(rounded(across((306, 574), (302, 494), (182, 488), (178, 390)), [10, 10, 8, 14, 14, 8, 10, 10]))
    f = cut(f, np.maximum(face(b, pocket), np.maximum(-body(b) - 16, b.x + 2000)), 6)
    add("paint", skin(b, f, 34000, shape=body))
    b = Block((-2280, 490, 170), (-2190, 580, 312), 2.6)
    q = body(b, 6)
    o = both(np.abs(b.y - 534) - 32, np.abs(b.z - 242) - 56, 8)
    glass_box = skin(b, both(both(q, -q - 12, 1), o, 3), 1500)
    add("red", glass_box)
    add("lens", other(glass_box))
    tag(add, float(TAIL(np.array(485.0))) + 10, 485, -1)
    # the dark tray under the back, with fins
    b = Block((-2240, 190, -650), (-1600, 440, 650), 4.6)
    slope = 215 + 0.30 * np.clip(-1700 - b.x, 0, None)
    f = both(np.abs(b.y - slope) - 6, np.maximum(np.abs(b.z) - 630, np.maximum(-2212 - b.x, b.x + 1620)), 4)
    for z in (-330, -160, 160, 330, 560):
        f = np.minimum(f, both(np.abs(b.z - z) - 4, np.maximum(np.maximum(b.y - slope, slope - 26 * ramp(-1660, -1900, b.x) - b.y), np.maximum(-2190 - b.x, b.x + 1650)), 3))
    add("gloss", skin(b, f, 9000))
    b = Block((-2215, 300, -760), (-1850, 470, 760), 5)
    add("dark", skin(b, both(both(body(b, 70), -body(b, 70) - 8, 1), np.abs(b.z) - 740, 1), 1800))
    # one big pipe on the left, and a muffler behind it
    back = lambda p, at: {"pos": p["pos"] * [-1, 1, 1] + at, "nor": p["nor"] * [-1, 1, 1], "tri": p["tri"][:, ::-1]}
    pipe = spin([(48, -260), (49, -60), (56, -50), (56, 0), (58, 3), (61, 0), (61, -56), (54, -66), (54, -260)], axis=0, sides=72)
    add("chrome", back(pipe, [-2232, 300, -483]))
    add("dark", back(spin([(0, -190), (49, -190)], axis=0, sides=48), [-2232, 300, -483]))
    b = Block((-2020, 215, -700), (-1640, 410, -260), 6)
    add("chrome", skin(b, both(both(np.hypot((b.y - 312) * 1.1, np.clip(np.abs(b.z + 480) - 120, 0, None)) - 80, np.abs(b.x + 1830) - 165, 20), -999 + 0 * b.x, 0), 3000))

    # ---- the wing ----
    spot[0] = "wing:"
    # two feet that sweep back, then a thin curved blade with a black insert and a rounded plate on each end
    b = Block((-2200, 880, 360), (-1830, 1150, 480), 3.0)
    up = np.clip((b.y - 925) / 190, 0, 1)
    ahead, behind = -1846 - 116 * up ** 0.7, -2030 - 105 * up ** 0.8
    blade_foot = both(both(b.x - ahead, behind - b.x, 20), np.abs(b.z - 420 - 6 * up) - 21 + 5 * up - 26 * ramp(950, 925, b.y) ** 2, 12)
    f = both(blade_foot, np.maximum(-body(b) - 6, b.y - 1128), 3)
    add("wing", pair(skin(b, f, 5000)))
    # height of the blade's middle line at a spot, and how thick it is there
    middle_ = lambda x: 1118 + 34 * np.clip((-1950 - x) / 245, 0, 1) ** 1.6
    thick = lambda x: 4 + 15 * np.sqrt(np.clip((-1948 - x) / 60, 0, 1)) * np.clip((x + 2230) / 200, 0.12, 1)
    b = Block((-2215, 1080, -672), (-1935, 1190, 672), 3.6)
    q = both((np.abs(b.y - middle_(b.x)) - thick(b.x)) * 0.93, np.maximum(b.x + 1950, -2196 - b.x), 5)
    insert = both(np.abs(b.x + 2145) - 36, np.abs(b.z) - 640, 4)
    wing_ = both(q, np.abs(b.z) - 664, 2)
    add("wing", skin(b, cut(wing_, np.maximum(insert, middle_(b.x) - b.y), 2), 12000))
    add("gloss", skin(b, both(both(q - 1, insert + 1.5, 1), middle_(b.x) - 2 - b.y, 1), 6000))
    plate_ = S.outline(rounded([(-1925, 1126), (-1990, 1150), (-2205, 1184), (-2222, 1150), (-2160, 1092), (-2080, 1074), (-1980, 1088)], [16, 120, 16, 24, 60, 60, 60]))
    b = Block((-2235, 1060, 650), (-1910, 1200, 700), 2.4)
    add("wing", pair(skin(b, both(look(b, plate_), np.abs(b.z - 672) - 10, 7), 4000)))
    add("chrome", pair(moved(spin([(0, 3), (6, 2.6), (7, 0)], sides=24), (-2060, 1122, 682))))

    # ---- small things ----
    spot[0] = ""
    handle(add, half, -385, 822, long=190)
    mirror(add, (440, 975, 872), size=(62, 58, 100), foot=(50, -50, -140), light=None)
    spot[0] = "nose:"
    b = Block((800, 670, 800), (920, 745, 900), 2.4)
    q = body(b, -4)
    add("lens", pair(skin(b, both(both(q, -q - 12, 1), both(np.abs(b.x - 859) - 34, np.abs(b.y - 710) - 17, 7), 3), 1200)))
    spot[0] = ""
    # floor and axles
    b = Block((-2000, 150, 0), (1950, 320, 860), 14)
    f = both(both(np.abs(b.x) - 1900, b.z - 640, 40), np.abs(b.y - 220) - 40, 24)
    f = np.minimum(f, np.minimum(np.hypot(b.x - AXLE, b.y - 310) - 48, np.hypot(b.x + AXLE, b.y - 310) - 48) + np.where(b.z > 660, 99, 0))
    f = both(f, -1650 - b.x, 4)
    add("dark", pair(skin(b, f, 4000)))

    done = {k: glue(*v) for k, v in parts.items() if v}
    rubber = tire(245, 40, 18)
    done["wheels"] = glue(*[pair(moved(rubber, (s * AXLE, HUB, TRACK))) for s in (1, -1)])
    # the other front ends, hoods and wings get their shading next to this body
    with open(f"{out}/skyline.pkl", "wb") as f_:
        pickle.dump(done, f_)
    light(done, shadow=f"{out}/skyline-shade.png")
    del done["wheels"]
    write(f"{out}/skyline.glb", done)

    front = 112
    disc, cal = brake(324, front - 56)
    spokes, middle = star(18, front)
    write(f"{out}/skyline-wheel.glb", light({"tire": rubber, "rim": glue(spokes, barrel(18, 9, front)), "gloss": middle, "disc": disc, "caliper": cal}, ground=-2000))


if __name__ == "__main__":
    skyline(sys.argv[1] if len(sys.argv) > 1 else ".")
