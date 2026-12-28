# a porsche 911 turbo s, the 992 from 2026: the carrera's roof and doors with wider hips, side intakes, a wing and its own bumpers. x runs toward the front with zero halfway between the axles, y up from the ground, z out to the right. millimetres
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from bits import handle, mirror, tag
from inside import cabin, hollow
from mesh import glue, light, moved, other, pair, skin, spin, write
from solid import Block, Sheet, both, curve, cut, join, ramp, rod, rounded
from wheels import barrel, brake, tire

AXLE = 1225.0
HUB = 356.0
HUB_F = 343.0
TRACK = 772.0
GAP = 3.0
# the front wheels are an inch smaller
FRONT = 0.965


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
WIDE = line((2300, 700), (2050, 806), (1849, 862), (1619, 893), (1422, 904), (1225, 906), (1000, 894), (800, 868), (625, 850), (300, 840), (0, 838), (-300, 843), (-533, 856), (-800, 886), (-1000, 908), (-1225, 918), (-1500, 914), (-1700, 900), (-1900, 868), (-2100, 812), (-2400, 690), soft=110)
SIDE = line((150, -20), (220, -9), (300, -3), (420, 0), (560, 0), (700, -4), soft=60)
DECK = line((2330, 380), (2175, 448), (2085, 500), (1990, 548), (1869, 604), (1720, 664), (1510, 732), (1225, 800), (1000, 836), (800, 856), (500, 870), (0, 880), (-500, 900), (-900, 930), (-1225, 940), (-1600, 896), (-1860, 846), (-2050, 800), (-2200, 762), soft=70)
RISE = line((2300, -60), (2060, -40), (1849, -6), (1650, 30), (1466, 72), (1225, 54), (1000, 22), (700, 0), (300, -8), (-300, -8), (-700, -20), (-1225, -100), (-1600, -106), (-1866, -100), (-2300, -90), soft=110)
NOSE = line((700, 1980), (560, 2092), (500, 2142), (450, 2168), (400, 2178), (330, 2182), (250, 2180), (180, 2172), soft=20)
TAIL = line((900, -2070), (810, -2146), (772, -2168), (740, -2166), (700, -2186), (640, -2212), (540, -2234), (400, -2238), (300, -2230), (200, -2186), soft=16)
ROOF = line((1000, 780), (870, 858), (694, 975), (515, 1077), (335, 1163), (150, 1230), (-24, 1266), (-200, 1281), (-382, 1284), (-560, 1277), (-740, 1257), (-920, 1219), (-1097, 1172), (-1275, 1118), (-1452, 1061), (-1630, 1004), (-1807, 944), (-1985, 876), (-2110, 818), (-2230, 760), soft=70)


# a rounded meeting of two shapes, with a fillet that can change along the car
def melt(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


# the arches swell out around the wheels, most right at their edge
def flare(x, y):
    f = np.hypot(x - AXLE, y - HUB_F) - 372
    r = np.hypot(x + AXLE, y - HUB) - 386
    front_ = 31 * np.exp(-(np.maximum(f, 0) / np.where(x > AXLE, 170, 125)) ** 2)
    back_ = 36 * np.exp(-(np.maximum(r, 0) / np.where(x < -AXLE, 260, 165)) ** 2)
    return (front_ + back_) * ramp(150, 330, y) * ramp(900, 700, y)


# the doors pinch in down low, then kick back out into the sill
def waist(x, y):
    along = ramp(-760, -420, x) * ramp(860, 560, x)
    return along * (-24 * np.exp(-((y - 432) / 118) ** 2) + 17 * np.exp(-((y - 262) / 46) ** 2) + 5 * np.exp(-((y - 690) / 60) ** 2))


def half(x, y):
    return WIDE(x) + SIDE(y) - 0.00105 * np.clip(y - 560, 0, None) ** 2 + flare(x, y) + waist(x, y)


def deck(x, z):
    a = np.abs(z)
    return DECK(x) + RISE(x) * (a / 800) ** 2.4


def low(b, inset=0.0):
    a = np.abs(b.z) / 1000
    f = both(np.abs(b.z) - half(b.x, b.y), b.y - deck(b.x, b.z), 105)
    f = both(f, (b.x - NOSE(b.y) + 490 * a ** 2 + 110 * a ** 6) * 0.86, 60)
    f = both(f, (TAIL(b.y) + (300 * a ** 2 + 420 * a ** 4) * (1 + 0.38 * ramp(560, 700, b.y)) - b.x) * 0.86, 40)
    return f + inset


# windshield, roof and the long back are one line, bowed across the car
def top(b, inset=0.0):
    a = np.abs(b.z)
    x = b.x + 390 * (a / 690) ** 2.2 * ramp(0, 900, b.x) - 60 * (a / 600) ** 2 * ramp(-900, -1600, b.x)
    tilt = 1 / np.sqrt(1 + ((ROOF(x + 5) - ROOF(x - 5)) / 10) ** 2)
    f = (b.y - ROOF(x) + 58 * (a / 560) ** 2.4) * tilt
    side = a - 700 + 0.46 * np.clip(b.y - 868, -60, None) + 100 * np.clip((-700 - b.x) / 1000, 0, 1.4) ** 1.5
    f = both(f, side * 0.9, 85)
    # it ends inside the hood and the tail
    return both(f, np.maximum(b.x - 880, -2120 - b.x), 20) + inset


def body(b, inset=0.0):
    return melt(low(b), top(b), 60 + 110 * ramp(-300, -1200, b.x)) + inset


S = Sheet((-2400, 100), (2400, 1300), 4.0)
F = Sheet((-1050, 100), (1050, 1300), 3.0)
U = Sheet((-2400, -1050), (2400, 1050), 5.0)


# reads a drawing made from the side, from the front and from above
def look(b, field):
    if b.x.ndim < 3:
        return S.read(field, b.x, b.y)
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


# the same for one drawn from above, where the first and last spots sit on the middle line
def around(*right):
    return list(right) + [(x, -z) for x, z in right[-2:0:-1]]


def shell(b, thick=20, shape=body):
    f = shape(b)
    return both(f, -f - thick, 1)


# a honeycomb of thin walls
def comb(u, v, size=34.0, wall=1.6):
    w, h = size, size * np.sqrt(3)
    best = None
    for du, dv in ((0, 0), (w / 2, h / 2)):
        p, q = np.abs((u + du + w / 2) % w - w / 2), np.abs((v + dv + h / 2) % h - h / 2)
        d = np.maximum(p, p * 0.5 + q * 0.866)
        best = d if best is None else np.minimum(best, d)
    return size / 2 - best - wall


DOOR = rounded([(-548, 905), (-548, 880), (-596, 815), (-616, 738), (-600, 640), (-548, 515), (-462, 405), (-380, 338), (-290, 299), (-100, 281), (225, 275), (628, 269), (642, 430), (660, 590), (668, 715), (652, 812), (614, 866), (600, 905)], [4, 40, 120, 200, 300, 400, 300, 200, 200, 500, 900, 8, 500, 500, 200, 120, 30, 4])
GLASS = rounded([(-1202, 962), (-1178, 986), (-1106, 1020), (-943, 1084), (-778, 1130), (-600, 1170), (-446, 1196), (-279, 1208), (-111, 1206), (10, 1177), (130, 1123), (253, 1050), (374, 958), (464, 874), (222, 878), (-189, 888), (-500, 893), (-679, 899), (-925, 910), (-1093, 926), (-1180, 942)], [16, 60, 200, 400, 600, 600, 500, 500, 400, 400, 400, 500, 600, 10, 700, 900, 900, 900, 700, 200, 24])
SPIN = np.linspace(0, 2 * np.pi, 40, endpoint=False)
# the intake behind the door, wide at the top and closing in toward the sill
GILL = rounded([(-948, 786), (-930, 806), (-884, 800), (-838, 748), (-786, 650), (-712, 556), (-722, 540), (-790, 566), (-862, 644), (-926, 744)], [14, 14, 40, 120, 200, 12, 10, 80, 200, 60])
FRONT_OPEN = curve(np.column_stack([np.cos(SPIN) * 368, np.sin(SPIN) * 366]) + [AXLE - 2, HUB_F], 120)
REAR_OPEN = curve(np.column_stack([np.cos(SPIN) * 382, np.sin(SPIN) * 379]) + [-AXLE, HUB], 120)
HOOD = rounded(around((1983, 0), (1977, 240), (1960, 358), (1850, 408), (1650, 452), (1431, 505), (1164, 560), (930, 600), (780, 600), (780, 0)), [900, 400, 26, 200, 500, 500, 500, 200, 4, 4, 4, 200, 500, 500, 500, 200, 26, 400])
SCREEN = rounded(around((224, 0), (196, 240), (163, 370), (138, 526), (303, 584), (432, 617), (588, 662), (650, 625), (712, 490), (802, 285), (836, 120), (838, 0)), [900, 500, 200, 40, 600, 600, 40, 60, 300, 400, 500, 900, 500, 400, 300, 60, 40, 600, 600, 40, 200, 500])
BACK = rounded(around((-944, 0), (-932, 400), (-952, 474), (-1127, 486), (-1328, 500), (-1626, 510), (-1782, 520), (-1862, 505), (-1925, 420), (-1978, 200), (-1990, 0)), [900, 200, 40, 500, 500, 500, 300, 60, 160, 500, 900, 500, 160, 60, 300, 500, 500, 500, 40, 200])
LAMP = curve(np.array([(1583, 822), (1512, 790), (1414, 710), (1366, 622), (1408, 552), (1540, 522), (1669, 527), (1784, 560), (1847, 636), (1816, 700), (1742, 764), (1660, 812)], float), 160)
# the seam over the front bumper: how high it is, by distance from the middle
SMILE = PchipInterpolator([0, 245, 354, 614, 760, 846, 1000], [550, 552, 558, 571, 579, 586, 600])
# where the paint of the back bumper ends, by distance from the middle
HEM = PchipInterpolator([0, 330, 480, 640, 760, 830, 880, 1000], [428, 428, 446, 452, 448, 420, 300, 262])

ROOM = {"floor": 205, "belt": 862, "front": 700, "back": -960, "back_top": -1150, "wall": 85}


# ten pairs of thin spokes that open toward the rim and nearly touch their neighbors, held on by one big nut
def spokes(rim, face, n=10, dish=46):
    r = rim * 25.4 / 2
    b = Block((-r, -r, face - 104), (r, r, face + 4), 2.0)
    q, a = np.hypot(b.x, b.y), np.arctan2(b.y, b.x) - np.pi / 2
    a = (a + np.pi / n) % (2 * np.pi / n) - np.pi / n
    u = np.clip((q - 52) / (r - 66), 0, 1)
    front = face - 5 - dish * (1 - u) ** 1.7
    arm = np.abs(np.abs(q * np.sin(a)) - 0.158 * q * ramp(0.10, 1.0, u)) - (5.2 + 2.4 * (1 - u))
    f = both(both(arm, np.maximum(b.z - front, front - 34 + 8 * u - b.z), 4), q - r + 8, 1.5)
    # short webs tie each pair together halfway
    web = both(np.maximum(np.abs(q - r * 0.60) - 5, np.abs(q * np.sin(a)) - 0.158 * q), np.maximum(b.z - front + 5, front - 26 - b.z), 3)
    f = join(f, web, 9)
    low_ = face - 5 - dish
    f = join(f, both(q - 62, np.maximum(b.z - low_ - 1, low_ - 58 - b.z), 8), 14)
    f = cut(f, np.maximum(q - 43, low_ - 8 - b.z), 3)
    # the nut: a ring with six flats and a dark middle
    six = np.max([b.x * np.cos(t) + b.y * np.sin(t) for t in np.arange(6) * np.pi / 3], axis=0)
    nut = both(both(six - 34, q - 37, 1), np.maximum(b.z - low_ - 9, low_ - 30 - b.z), 2)
    nut = cut(nut, np.maximum(q - 24, low_ + 1 - b.z), 1.5)
    cap = spin([(0, low_ + 6), (19, low_ + 5), (23, low_ + 2), (23.6, low_ - 6)], sides=64)
    hoop = spin([(r - 20, face - 18), (r - 18, face - 7), (r - 12, face - 4), (r + 2, face - 2), (r + 9, face + 2), (r + 16, face + 2.5), (r + 19, face - 1), (r + 19, face - 7)], sides=192)
    return skin(b, f, 52000), glue(skin(b, nut, 6000), hoop), cap


def turbos(out):
    parts = {}
    add = lambda name, *p: parts.setdefault(name, []).extend(p)
    door, glass_, f_open, r_open = (S.outline(o) for o in (DOOR, GLASS, FRONT_OPEN, REAR_OPEN))
    lid, screen, back, lamp = (U.outline(o) for o in (HOOD, SCREEN, BACK, LAMP))
    intake = F.outline(rounded([(838, 420), (776, 474), (620, 486), (476, 480), (424, 452), (440, 346), (476, 262), (586, 244), (700, 246), (786, 264), (830, 330)], [30, 40, 300, 60, 30, 200, 40, 200, 200, 40, 60]))
    middle = F.outline(rounded(across((318, 394), (346, 330), (338, 254), (180, 256)), [14, 60, 10, 300, 300, 10, 60, 14]))
    slit = F.outline(rounded([(300, 380), (290, 380), (290, 370), (300, 370)], [2, 2, 2, 2]))
    band = F.outline(rounded(across((186, 782), (589, 764), (704, 756), (812, 760), (776, 706), (745, 690), (585, 698), (314, 709)), [900, 600, 200, 6, 30, 40, 300, 900, 900, 300, 40, 30, 6, 200, 600, 900]))
    marker = F.outline(rounded([(604, 492), (612, 514), (800, 502), (822, 474), (700, 474), (612, 474)], [5, 5, 5, 5, 200, 5]))
    scoop = F.outline(rounded([(560, 590), (660, 600), (772, 588), (812, 545), (836, 450), (842, 300), (846, 240), (600, 240), (540, 360), (500, 500)], [80, 80, 60, 80, 200, 200, 10, 10, 100, 100]))
    signal = S.outline(rounded([(1414, 625), (1546, 627), (1634, 598), (1646, 581), (1568, 584), (1446, 592)], [4, 60, 30, 4, 60, 4]))
    fuel = S.outline(curve(np.column_stack([np.cos(SPIN) * 84, np.sin(SPIN) * 56]) + [916, 789], 100))
    two = lambda b, o: np.minimum(face(b, o), face(b, o[::-1]))
    lights = lambda b: np.maximum(np.minimum(above(b, lamp), above(b, lamp[:, ::-1])), 500 - b.y)
    signals = lambda b: np.maximum(look(b, signal), 760 - np.abs(b.z))
    openings = lambda b: np.maximum(np.minimum(np.minimum(face(b, middle), two(b, intake)), two(b, slit)), 1640 - b.x)
    strip = lambda b: np.maximum(face(b, band), b.x + 1640)
    markers = lambda b: np.maximum(two(b, marker), b.x + 1700)
    seam = lambda b: b.y - SMILE(np.abs(b.z)).astype(np.float32)
    gill = S.outline(GILL) - 17
    wheels_ = lambda b: np.maximum(np.minimum(look(b, f_open), look(b, r_open)), 480 - np.abs(b.z))
    # the back bumper sinks in around the markers
    tail = lambda q, inset=0.0: body(q, inset) + 13 * ramp(6, -34, two(q, scoop)) * ramp(-1700, -1800, q.x)

    # ---- sides ----
    b = Block((-630, 255, 560), (690, 920, 900), 4.0)
    f = both(shell(b, 26), look(b, door) + GAP / 2, 5)
    f = cut(f, look(b, glass_), 5)
    f = cut(f, np.maximum(above(b, screen), 800 - b.y), 5)
    w = half(b.x, b.y)
    cup = (np.sqrt(((b.x + 430) / 104) ** 2 + ((b.y - 704) / 30) ** 2 + ((b.z - w - 4) / 20) ** 2) - 1) * 15
    add("paint", pair(skin(b, cut(f, cup, 4), 26000, shape=body)))
    # front fender, up to the hood and down to the bumper
    b = Block((560, 235, 330), (2000, 920, 930), 4.4)
    f = both(shell(b), np.maximum(-look(b, door) + GAP / 2, 560 - b.x), 4)
    f = both(f, np.maximum(np.where(b.x > 1225, -seam(b) + GAP / 2, 262 - b.y), 560 - b.x), 3)
    f = cut(f, np.maximum(above(b, lid) - GAP, 480 - b.y), 5)
    f = cut(f, look(b, f_open), 6)
    f = cut(f, np.minimum(lights(b), signals(b)), 4)
    f = cut(f, look(b, glass_), 5)
    f = cut(f, np.maximum(above(b, screen), 800 - b.y), 5)
    add("paint", other(skin(b, f, 30000, shape=body)))
    add("paint", skin(b, cut(f, np.abs(look(b, fuel)) - 1.4, 1.5), 31000, shape=body))
    # the whole back quarter, from the door up into the roof post
    b = Block((-1960, 235, 380), (-300, 1240, 950), 5.0)
    f = both(shell(b), np.maximum(-look(b, door) + GAP / 2, 262 - b.y), 4)
    f = both(f, np.where(b.y < 900, b.x + np.where(b.y < 560, 280, 520), -999), 1)
    f = both(f, np.where(b.y > 1000, b.x + 560, -999), 1)
    f = cut(f, look(b, glass_), 6)
    f = cut(f, np.maximum(above(b, back), 850 - b.y), 6)
    f = cut(f, wheels_(b), 6)
    f = both(f, 748 - b.y - 500 * (b.x > -1225), 3)
    f = both(f, np.maximum(-1858 - b.x + GAP / 2, 380 - b.z), 3)
    # the skin dips in ahead of the intake, so air can find it
    f = cut(f, np.maximum(look(b, gill), 620 - b.z), 9)
    add("paint", pair(skin(b, f, 50000, shape=body)))
    b = Block((-990, 500, 600), (-670, 845, 980), 3.2)
    d, q = look(b, gill), body(b)
    add("gloss", pair(skin(b, both(both(q + 5, -q - 70, 1), np.maximum(-d - 5, d - 2), 3), 9000)))
    # two blades standing in it, and the dark behind them
    lean = (b.x + 838) * 0.80 + (b.y - 680) * 0.60
    vane = both(np.minimum(np.abs(lean + 14) - 3, np.abs(lean - 22) - 3), np.maximum(q + 18, -q - 64), 3)
    add("gloss", pair(skin(b, both(vane, d - 1, 1), 5000)))
    add("dark", pair(skin(b, both(np.abs(q + 74) - 6, d - 5, 1), 1600)))
    # sills with a rounded edge, dark underneath
    b = Block((-880, 150, 560), (880, 300, 960), 4.2)
    f = both(shell(b, 26), np.maximum(-look(b, door) + GAP / 2, 196 - b.y), 3)
    f = cut(f, wheels_(b), 6)
    ledge = both(both(np.abs(b.y - 205) - 13, b.z - half(b.x, np.float32(300)) - 12 * ramp(800, 600, np.abs(b.x)), 9), np.maximum(740 - b.z, 5 - np.minimum(look(b, f_open), look(b, r_open))), 5)
    add("paint", pair(skin(b, join(f, ledge, 14), 16000)))
    f = both(both(body(b, 14), np.abs(b.y - 178) - 16, 5), np.maximum(620 - b.z, 6 - np.minimum(look(b, f_open), look(b, r_open))), 4)
    add("trim", pair(skin(b, f, 5000)))
    # side windows with a black edge and a post at the back of the door
    b = Block((-1220, 855, 480), (520, 1230, 800), 3.4)
    d = look(b, glass_)
    f = body(b, 7)
    add("glass", pair(skin(b, both(both(f, -f - 16, 1), d - 6, 1), 11000, shape=lambda q: body(q, 7))))
    f = body(b, 1)
    ring = np.maximum(d - 5, -d - 13)
    post = both(np.abs(b.x + 503 + 0.38 * (b.y - 896)) * 0.93 - 14, d, 1)
    add("gloss", pair(skin(b, both(both(f, -f - 10, 1), np.minimum(ring, post), 3), 20000, shape=lambda q: body(q, 1))))
    # dark behind every gap
    b = Block((-2230, 165, 0), (2170, 1290, 940), 16)
    f = body(b, 44)
    f = cut(f, np.maximum(np.minimum(np.hypot(b.x - AXLE + 20, b.y - HUB_F), np.hypot(b.x + AXLE, b.y - HUB)) - 398, 540 - b.z), 10)
    f = cut(f, np.maximum(1780 - b.x, b.y - 480), 5)
    f = cut(f, np.maximum(np.maximum(1330 - b.x, 480 - b.z), 520 - b.y), 5)
    f = cut(f, np.maximum(b.x + 1560, np.abs(b.y - 730) - 70), 5)
    f = cut(f, np.maximum(b.x + 1700, b.y - 470), 5)
    f = cut(f, np.maximum(above(b, back) - 40, 860 - b.y), 5)
    f = both(f, np.where(b.x < -1700, 250, 185) - b.y, 10)
    f = hollow(f, b, body, **ROOM)
    add("dark", pair(skin(b, f, 14000)))

    # ---- hood, roof and back ----
    # two soft folds run down the hood and close in on the badge
    def bonnet(q, inset=0.0):
        a = np.abs(q.z)
        fold = 175 + 0.13 * (1980 - q.x)
        return body(q, inset) + 7 * ramp(fold + 60, fold - 16, a) * ramp(1985, 1700, q.x)
    b = Block((700, 480, -630), (2020, 930, 630), 4.6)
    f = both(shell(b, 20, bonnet), above(b, lid) + GAP / 2, 4)
    f = both(f, -seam(b) - 2, 2)
    f = cut(f, np.maximum(above(b, screen), 800 - b.y), 5)
    add("hood", skin(b, f, 36000, shape=bonnet))
    b = Block((-1000, 1000, -700), (330, 1320, 700), 4.8)
    f = shell(b)
    f = cut(f, above(b, screen), 7)
    f = cut(f, above(b, back), 7)
    f = cut(f, look(b, glass_), 6)
    # the roof panel sits between the rails over the doors
    rail = 505 - 0.00010 * (b.x + 350) ** 2
    add("roof", skin(b, both(both(f, np.abs(b.z) - rail + GAP / 2, 2), 1100 - b.y, 1), 20000, shape=body))
    f = both(both(f, rail + GAP / 2 - np.abs(b.z), 2), np.maximum(-565 - b.x, 1090 - b.y), 1)
    add("paint", skin(b, f, 14000, shape=body))
    b = Block((20, 800, 440), (720, 1250, 860), 4.0)
    f = both(shell(b), b.y - 1093, 1)
    f = cut(f, above(b, screen), 7)
    f = cut(f, look(b, glass_), 6)
    f = both(f, np.maximum(-look(b, door) + GAP, np.maximum(b.x - 640, 856 - b.y)), 3)
    add("paint", pair(skin(b, f, 8000, shape=body)))
    for o, low_c, high_c, n in ((screen, (60, 800, -740), (860, 1290, 740), 8000), (back, (-1690, 880, -540), (-900, 1290, 540), 8000)):
        b = Block(low_c, high_c, 4.6)
        d = above(b, o)
        end = np.where(b.x < 0, -1640 - b.x, 806 - b.y)
        f = body(b, 7)
        add("glass", skin(b, both(both(f, -f - 14, 1), np.maximum(d - 5, end), 1), n, shape=lambda q: body(q, 7)))
        f = body(b, 2)
        add("rubber", skin(b, both(both(f, -f - 10, 1), np.maximum(np.maximum(d - 6, -d - 18), end), 4), n, shape=lambda q: body(q, 2)))
    # the grille under the glass: slats that run front to back, a red light in the middle
    b = Block((-2010, 780, -540), (-1600, 1080, 540), 3.2)
    d, q = above(b, back), body(b)
    az = np.abs(b.z)
    zone = np.maximum(d + 3, b.x + 1652)
    fin = np.abs((az / 50) % 1 - 0.5) * 50 - 7
    # the slats fade out before they reach the back edge
    slats = both(np.maximum(fin, 24 - az), np.maximum(q - 6, -q - 34), 4)
    frame_ = np.maximum(both(q, -q - 26, 2), np.minimum(np.minimum(-d - 16, 1690 + b.x), b.x + 1866 + 0.00022 * b.z ** 2))
    add("trim", skin(b, both(np.minimum(slats, frame_), zone, 1), 46000))
    add("dark", skin(b, both(np.abs(q + 40) - 5, zone, 1), 3000))
    add("red", skin(b, both(both(both(q - 3, -q - 20, 2), az - 15, 3), np.abs(b.x + 1758) - 92, 3), 2500))
    holes = lambda q: np.minimum(np.minimum(look(q, glass_), above(q, screen)), above(q, back) + np.where(q.x > -900, 200, 0))
    cabin(add, body, holes, **ROOM, hip=(-300, 300, -355), rear=(-880, 420, 1000, 380), wheel=(260, 725, -355), dash=(440, 800), wide=790, tall=560, view=(205, 1075), top=1300, stick=False)
    # wipers
    for z0 in (30, 530):
        spots = [np.array([x, 0, z]) for x, z in ((792, z0 - 10), (784, z0 - 250), (752, z0 - 480))]
        for s in spots:
            s[0] -= 0.00042 * s[2] ** 2
            v = np.linspace(780, 1000, 240, dtype=np.float32)
            g = body(type("P", (), {"x": np.full(240, s[0], np.float32), "y": v, "z": np.full(240, s[2], np.float32)}))
            s[1] = float(np.interp(0, g, v)) + 8
        for a, c in zip(spots[:-1], spots[1:]):
            b = Block(np.minimum(a, c) - 16, np.maximum(a, c) + 16, 3)
            add("trim", skin(b, rod(b.x, b.y, b.z, a, c, 7, 6, flat=False), 600))

    # ---- nose ----
    b = Block((1190, 180, -930), (2210, 640, 930), 4.6)
    f = shell(b, 26)
    f = both(f, np.maximum(seam(b) + GAP / 2, 212 + 14 * ramp(480, 330, np.abs(b.z)) - b.y), 4)
    f = both(f, np.where(b.y > 480, -above(b, lid), -9) + GAP / 2, 3)
    f = cut(f, wheels_(b), 6)
    f = cut(f, openings(b), 8)
    f = cut(f, np.minimum(lights(b), signals(b)), 4)
    add("paint", skin(b, f, 60000, shape=body))
    # corner intakes: flat fins over a radiator, the middle one is plain and dark
    b = Block((1640, 212, 405), (2190, 500, 862), 2.8)
    d, q = face(b, intake), body(b)
    add("gloss", pair(skin(b, both(both(q + 6, -q - 60, 1), np.maximum(-d - 6, d - 1), 3), 7000)))
    # upright flaps that open and close, each one a soft pillow
    v = ((b.z - 446 + 0.22 * (b.y - 350)) / 62) % 1 - 0.5
    flap = both(np.abs(v) * 62 - 28, np.abs(q + 26 + 60 * v ** 2) - 7, 5)
    add("trim", pair(skin(b, both(flap, d - 3, 1), 16000)))
    b = Block((1590, 208, 395), (2190, 506, 868), 5)
    d, q = face(b, intake), body(b)
    add("dark", pair(skin(b, both(np.abs(q + 74) - 6, d - 6, 1), 1800)))
    b = Block((1900, 235, 0), (2210, 410, 430), 3.2)
    d, q = face(b, middle), body(b)
    e = face(b, slit)
    add("trim", pair(skin(b, both(both(q + 8, -q - 70, 1), np.maximum(-d - 6, d - 1), 3), 5000)))
    bars = both(np.abs((b.y / 34) % 1 - 0.5) * 34 - 4, np.abs(q + 58) - 9, 2)
    add("trim", pair(skin(b, both(bars, np.minimum(d, e) - 3, 1), 9000)))
    b = Block((1860, 230, 0), (2210, 415, 435), 5)
    d, q = np.minimum(face(b, middle), face(b, slit)), body(b)
    add("dark", pair(skin(b, both(np.abs(q + 84) - 6, d - 6, 1), 1800)))
    # round headlights: a dark bowl, a bright ring, four light bars and a clear cover
    b = Block((1330, 480, 490), (1880, 850, 860), 3.0)
    d, q = above(b, lamp), body(b)
    add("gloss", pair(skin(b, np.minimum(both(np.abs(q + 70) - 4, d - 5, 1), both(both(q + 5, -q - 72, 1), np.maximum(-d - 4, d - 5), 1)), 8000)))
    add("gloss", pair(skin(b, both(both(np.abs(d + 14) - 3, np.maximum(q + 12, -q - 40), 3), d + 6, 1), 7000)))
    # lengthwise and across, as seen on the slope of the lamp
    u, v = (b.x - 1606) / 240, (b.z - 668) / 150
    dash_ = None
    for u0, v0 in ((0.22, 0.42), (0.22, -0.42), (-0.24, 0.42), (-0.24, -0.42)):
        one = both(np.abs(u - u0 + 0.25 * v0 * (v - v0)) * 240 - 7, np.abs(v - v0) * 150 - 34, 5)
        dash_ = one if dash_ is None else np.minimum(dash_, one)
    add("led", pair(skin(b, both(both(dash_, np.maximum(q + 16, -q - 40), 4), d + 24, 2), 8000)))
    far = np.hypot(u * 240, v * 150)
    bowl = q + 34 + 26 * (1 - np.clip(far / 60, 0, 1) ** 2)
    add("gloss", pair(skin(b, both(np.maximum(bowl, -bowl - 6), d + 22, 2), 7000)))
    # a round glass eye in the middle
    add("eye", pair(skin(b, both(both(q + 20 + 18 * (np.clip(far / 34, 0, 1.4) ** 2), -q - 60, 1), far - 34, 2), 6000)))
    q = body(b, 1)
    add("cover", pair(skin(b, both(both(q, -q - 7, 1), d + 1, 1), 9000, shape=lambda p: body(p, 1))))
    # the slim turn lights beside them
    b = Block((1390, 565, 760), (1670, 645, 920), 2.6)
    d, q = signals(b), body(b)
    add("gloss", pair(skin(b, both(both(q + 1, -q - 14, 2), d + 2, 2), 3000)))
    add("gloss", pair(skin(b, both(both(q + 2, -q - 20, 1), np.maximum(-d - 3, d - 2), 1), 2500)))
    # the black lip under the nose
    b = Block((1480, 165, -900), (2220, 262, 900), 4.2)
    a = np.abs(b.z) / 1000
    reach = (b.x - 2196 + 490 * a ** 2 + 110 * a ** 6) * 0.86
    level = 205 + 14 * ramp(0.48, 0.33, a) + 8 * ramp(0.76, 0.86, a)
    f = both(both(reach, np.abs(b.z) - half(b.x, np.float32(260)) + 2, 60), np.abs(b.y - level + 8) - 14, 6)
    f = both(f, 1560 - b.x, 4)
    add("trim", skin(b, cut(f, np.maximum(look(b, f_open), 480 - np.abs(b.z)), 4), 12000))
    # a plain badge on the hood, and the plate
    v = np.linspace(480, 660, 240, dtype=np.float32)
    y0 = float(np.interp(0, bonnet(type("P", (), {"x": np.full(240, 1915, np.float32), "y": v, "z": np.zeros(240, np.float32)})), v))
    tilt = 1.12
    c_, s_ = np.cos(tilt), np.sin(tilt)
    turn = lambda v: np.column_stack([v[:, 0] * c_ - v[:, 1] * s_, v[:, 0] * s_ + v[:, 1] * c_, v[:, 2]])
    for name, profile in (("gloss", [(0, 3.4), (22, 3), (23, -8)]), ("chrome", [(22, 2), (23, 4), (28, 3), (31, -10)])):
        badge = spin(profile, axis=0, sides=64)
        add(name, {"pos": turn(badge["pos"]) + [1915, y0 + 1, 0], "nor": turn(badge["nor"]), "tri": badge["tri"]})
    tag(add, 2192, 452, 1)

    # ---- tail ----
    # lid between the grille and the light, with a sharp back edge
    b = Block((-2220, 740, -720), (-1840, 960, 720), 4.4)
    edge = np.abs(b.z) - 684
    f = both(shell(b, 22), np.maximum(b.x + 1858 + GAP / 2, np.maximum(edge, 786 - 30 * (b.z / 700) ** 2 - b.y)), 3)
    f = cut(f, above(b, back), 6)
    add("paint", skin(b, f, 20000, shape=body))
    # one thin red line across the whole back, in a black band with a grey strip under it
    b = Block((-2220, 670, -850), (-1600, 800, 850), 3.4)
    d, q = strip(b), body(b)
    az = np.abs(b.z)
    y_ = 757 - 14 * (az / 700) ** 2
    line_ = both(both(np.abs(b.y - y_) - 7, np.maximum(q + 2, -q - 26), 3), np.maximum(d + 4, az - 745), 3)
    add("red", skin(b, line_, 16000))
    add("gloss", skin(b, np.minimum(both(np.abs(q + 34) - 5, d - 3, 1), both(both(q + 2, -q - 36, 1), np.maximum(-d - 5, d - 3), 2)), 16000))
    low_line = both(both(np.abs(b.y - 716 + 8 * (az / 700) ** 2) - 6, np.maximum(q + 4, -q - 24), 3), np.maximum(d + 4, az - 760), 3)
    add("frame", skin(b, low_line, 9000))
    # bumper
    b = Block((-2280, 225, -950), (-1180, 800, 950), 4.8)
    f = tail(b)
    f = both(f, -f - 28, 1)
    f = both(f, b.y - 748 + GAP / 2, 3)
    f = cut(f, np.minimum(strip(b), markers(b)), 4)
    f = cut(f, wheels_(b), 6)
    f = both(f, np.maximum(HEM(np.abs(b.z)).astype(np.float32) - b.y, b.x + 1225), 5)
    add("paint", skin(b, f, 56000, shape=tail))
    c = Block((-2200, 460, 590), (-1840, 524, 840), 2.6)
    q, d = tail(c), markers(c)
    add("red", pair(skin(c, both(both(q + 1, -q - 14, 2), d + 2, 2), 3000)))
    tag(add, -2256, 548, -1)
    # the black part under it. on each side two square pipes share one frame, pinched in the middle
    pipe = lambda az, y, grow: np.minimum(*[both(np.abs(az - 590 - s) - 47 - grow, np.abs(y - 352) - 40 - grow, 22) for s in (-44, 44)])
    b = Block((-2290, 200, -900), (-1640, 462, 900), 4.0)
    q, az = body(b, 5), np.abs(b.z)
    f = both(both(q, -q - 26, 1), np.maximum(b.y - HEM(az).astype(np.float32) + 3, 236 + 26 * ramp(560, 860, az) - b.y), 6)
    f = cut(f, wheels_(b), 6)
    f = cut(f, pipe(az, b.y, 13), 10)
    # two deep tunnels in the middle with a post between them, and fins that run back through them
    tunnel = both(both(az - 372, 26 - az, 14), np.maximum(262 - b.y, b.y - 392 + 0.05 * az), 22)
    f = cut(f, np.maximum(tunnel, -q - 22), 10)
    ribs = both(np.abs(((az - 60) / 62) % 1 - 0.5) * 62 - 3, np.maximum(tunnel - 2, np.abs(q + 14) - 9), 2)
    f = join(f, ribs, 4)
    # slots beside the pipes
    f = cut(f, np.maximum(both(np.abs(((az - 726) / 26) % 1 - 0.5) * 26 - 7, np.maximum(np.abs(az - 765) - 39, np.abs(b.y - 372) - 34), 4), -q - 9), 3)
    add("trim", skin(b, f, 52000))
    b = Block((-2180, 225, -840), (-1660, 450, 840), 6)
    q = body(b, 96)
    add("dark", skin(b, cut(both(both(q, -q - 10, 1), np.abs(b.z) - 800, 1), wheels_(b), 6), 3000))
    b = Block((-2190, 292, 482), (-1960, 412, 698), 2.2)
    f = pipe(b.z, b.y, 0)
    back_ = -2122 + 0.40 * (b.z - 590)
    add("pipe", pair(skin(b, both(both(f, -f - 4.5, 2.5), np.maximum(back_ - b.x, b.x + 1975), 2), 12000)))
    # a round tube inside each half, set back
    for z in (546, 634):
        add("pipe", pair({**spin([(33, -2072), (36, -2076), (38, -2072), (38, -1970)], axis=0, sides=64, at=(0, 352, z))}))
        add("dark", pair(spin([(0, -2046), (33, -2046)], axis=0, sides=32, at=(0, 352, z))))
    add("dark", pair(skin(b, both(np.maximum(f + 3, 30 - np.minimum(np.hypot(b.y - 352, b.z - 546), np.hypot(b.y - 352, b.z - 634))), np.abs(b.x + 2064) - 5, 1), 1500)))
    # the wing, up on two posts, with its ends swept down and forward
    b = Block((-2160, 840, -760), (-1740, 1060, 760), 3.2)
    az = np.abs(b.z)
    s = az / 700
    lead, trail = -1822 - 40 * s ** 2 - 90 * s ** 6, -2098 + 34 * s ** 2 + 40 * s ** 6
    mid = np.clip((b.x - trail) / (lead - trail), 0, 1)
    height = 974 - 30 * s ** 2.4 - 26 * mid + 22 * (1 - mid) ** 3
    thick = 3 + 17 * np.clip(np.sin(np.pi * mid ** 0.62), 0, 1) ** 0.9
    blade = both(both(np.abs(b.y - height) - thick, np.maximum(trail - b.x, b.x - lead), 5), az - 716, 14)
    add("wing", skin(b, blade * 0.9, 46000))
    for w in (1, -1):
        c = Block((-2010, 800, w * 452 - 30), (-1860, 975, w * 452 + 30), 2.6)
        post = both(both(np.abs(c.x + 1935 + 0.28 * (c.y - 950)) - 46 + 0.12 * np.abs(c.y - 890), np.abs(c.z - w * 452) - 8, 7), c.y - 962, 2)
        add("trim", skin(c, post, 3500))
    # the lip that lifts under it
    b = Block((-2120, 830, -640), (-1880, 940, 640), 3.4)
    az = np.abs(b.z)
    lift = 902 - 34 * (az / 620) ** 2.2 + 0.10 * (-1960 - b.x)
    f = both(both(np.abs(b.y - lift + 14) - 14, np.maximum(-2078 + 70 * (az / 620) ** 2 - b.x, b.x + 1925), 8), az - 606, 14)
    add("paint", skin(b, f, 16000))

    # ---- small things ----
    handle(add, half, -430, 706, long=214, out=9, key=False)
    mirror(add, (404, 926, 880), size=(78, 58, 116), foot=(60, -104, -120), color="paint", light="amber")
    b = Block((-1800, 140, 0), (1800, 310, 840), 14)
    f = both(both(np.abs(b.x) - 1780, b.z - 600, 40), np.abs(b.y - 205) - 40, 24)
    f = np.minimum(f, np.minimum(np.hypot(b.x - AXLE, b.y - 315) - 48, np.hypot(b.x + AXLE, b.y - 315) - 48) + np.where(b.z > 690, 99, 0))
    add("dark", pair(skin(b, f, 4000)))

    done = {k: glue(*v) for k, v in parts.items() if v}
    rubber = tire(320, 29, 21)
    small = {**rubber, "pos": rubber["pos"] * FRONT}
    done["wheels"] = glue(pair(moved(small, (AXLE, HUB_F, TRACK))), pair(moved(rubber, (-AXLE, HUB, TRACK))))
    light(done, shadow=f"{out}/turbos-shade.png")
    del done["wheels"]
    write(f"{out}/turbos.glb", done)

    front = 126
    disc, cal = brake(420, front - 78)
    arms, bright, hub = spokes(21, front)
    write(f"{out}/turbos-wheel.glb", light({"tire": rubber, "rim": glue(arms, barrel(21, 12, front)), "lip": bright, "gloss": hub, "disc": disc, "caliper": cal}, ground=-2000))


if __name__ == "__main__":
    turbos(sys.argv[1] if len(sys.argv) > 1 else ".")
