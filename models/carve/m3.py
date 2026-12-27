# a bmw m3 competition, the g80 from 2025. x runs toward the front with zero halfway between the axles, y up from the ground, z out to the right. millimetres
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from bits import handle, mirror, tag
from inside import cabin, hollow
from mesh import glue, light, moved, other, pair, skin, spin, write
from solid import Block, Sheet, both, curve, cut, join, ramp, rod, rounded
from wheels import barrel, brake, tire

AXLE = 1428.5
HUB = 333.0
TRACK = 787.0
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
WIDE = line((2300, 830), (1900, 880), (1650, 892), (1430, 893), (1200, 890), (980, 886), (780, 876), (500, 872), (0, 872), (-500, 872), (-850, 872), (-1100, 868), (-1430, 854), (-1700, 842), (-2000, 822), (-2450, 780), soft=90)
SIDE = line((150, -60), (230, -26), (290, -14), (360, -6), (500, 0), (780, 0), (850, -4), (1200, -20), soft=50)
CREASE = line((2300, 640), (1900, 690), (1430, 770), (900, 800), (0, 808), (-900, 815), (-1430, 805), (-1900, 790), (-2400, 770), soft=160)
DECK = line((2400, 600), (2280, 670), (2190, 735), (2100, 780), (1900, 855), (1700, 905), (1428, 955), (1100, 992), (760, 1014), (0, 1020), (-1400, 1030), (-1850, 1060), (-2100, 1050), (-2230, 1040), (-2320, 960), soft=40)
NOSE = line((850, 2060), (780, 2140), (720, 2205), (680, 2235), (600, 2252), (400, 2258), (300, 2264), (240, 2272), (190, 2270), soft=10)
TAIL = line((1100, -2150), (1040, -2222), (1000, -2262), (900, -2322), (800, -2335), (700, -2335), (640, -2365), (560, -2402), (480, -2420), (400, -2415), (300, -2400), (200, -2350), soft=10)
ROOF = line((1100, 860), (860, 992), (600, 1128), (400, 1228), (180, 1320), (50, 1357), (-100, 1388), (-300, 1410), (-500, 1413), (-750, 1402), (-1000, 1373), (-1250, 1317), (-1600, 1200), (-1960, 1062), (-2150, 980), soft=60)


def half(x, y):
    up = np.clip(y - CREASE(x), -40, None)
    # the wide arches swell out low and fade before the shoulder line. the back one starts sharply behind the door
    fade = lambda tall: np.exp(-((np.maximum(y, 480) - 560) / tall) ** 2)
    front = 46 * np.exp(-((x - AXLE) / 470) ** 2) * fade(230)
    rear = 90 * np.exp(-((x + AXLE) / np.where(x > -AXLE, 340, 580)) ** 2) * fade(210)
    corner = 22 * ramp(-1850, -2200, x) * ramp(800, 540, y)
    return WIDE(x) + SIDE(y) + front + rear + corner - 0.30 * (np.sqrt(up ** 2 + 200) + up) / 2 - 0.0012 * np.clip(up, 0, None) ** 2


def deck(x, z):
    a = np.abs(z)
    front = ramp(300, 900, x)
    return DECK(x) - (60 * front + 40 + 60 * ramp(-1750, -2150, x)) * (a / 800) ** 2


def low(b, inset=0.0):
    a = np.abs(b.z) / 1000
    f = both(np.abs(b.z) - half(b.x, b.y), b.y - deck(b.x, b.z), 74)
    k = ramp(450, 680, b.y)
    bow = (1 - k) * (90 * a ** 2 + 360 * a ** 4 + 260 * a ** 8) + k * (330 * a ** 2 + 560 * a ** 4)
    f = both(f, (b.x - NOSE(b.y) + bow) * 0.9, 50)
    f = both(f, (TAIL(b.y) + 100 * a ** 2 + (345 - 130 * ramp(800, 660, b.y)) * a ** 4 - b.x) * 0.93, 48)
    return f + inset


# windshield, roof and back glass are one long line, bowed across the car
def top(b, inset=0.0):
    bow = (b.z / 660) ** 2
    x = b.x + 130 * bow * ramp(-100, 500, b.x) - 90 * bow * ramp(-800, -1400, b.x)
    tilt = 1 / np.sqrt(1 + ((ROOF(x + 5) - ROOF(x - 5)) / 10) ** 2)
    f = (b.y - ROOF(x) + 30 * (b.z / 560) ** 2) * tilt
    side = np.abs(b.z) - 806 + 0.54 * np.clip(b.y - 958, -60, None) + 0.00010 * np.clip(-1000 - b.x, 0, None) ** 2
    f = both(f, side * 0.88, 60)
    # it ends inside the hood and the trunk
    return both(f, np.maximum(b.x - 980, -2180 - b.x), 20) + inset


def body(b, inset=0.0):
    return join(low(b), top(b), 40) + inset


S = Sheet((-2500, 100), (2400, 1500), 4.0)
F = Sheet((-1050, 100), (1050, 1500), 3.0)
U = Sheet((-2500, -1050), (2400, 1050), 5.0)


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


# a honeycomb of thin walls
def comb(u, v, size=34.0, wall=1.6):
    w, h = size, size * np.sqrt(3)
    best = None
    for du, dv in ((0, 0), (w / 2, h / 2)):
        p, q = np.abs((u + du + w / 2) % w - w / 2), np.abs((v + dv + h / 2) % h - h / 2)
        d = np.maximum(p, p * 0.5 + q * 0.866)
        best = d if best is None else np.minimum(best, d)
    return size / 2 - best - wall


DOOR_R = rounded([(-1300, 1000), (-1222, 868), (-1203, 745), (-1147, 603), (-1052, 470), (-960, 362), (-905, 320), (-829, 304), (-324, 296), (-338, 490), (-352, 722), (-376, 880), (-398, 1000)], [6, 90, 120, 300, 200, 90, 80, 90, 10, 300, 300, 120, 6])
DOOR_F = rounded([(-398, 1000), (-376, 880), (-352, 722), (-338, 490), (-324, 296), (141, 282), (724, 273), (742, 520), (745, 740), (720, 868), (660, 960), (640, 1000)], [6, 120, 300, 300, 10, 900, 14, 300, 200, 120, 40, 6])
GLASS = rounded([(-1330, 978), (-1404, 992), (-1490, 1052), (-1497, 1100), (-1445, 1156), (-1230, 1247), (-971, 1312), (-720, 1336), (-476, 1340), (-206, 1331), (10, 1290), (225, 1196), (450, 1062), (704, 904), (550, 914), (176, 935), (-390, 957), (-816, 968)], [30, 40, 40, 40, 90, 500, 500, 500, 500, 300, 300, 400, 400, 8, 60, 600, 900, 900])
SPOKE = np.linspace(0, 2 * np.pi, 40, endpoint=False)
FRONT_OPEN = curve(np.column_stack([np.cos(SPOKE) * 370, np.sin(SPOKE) * 361]) + [AXLE - 2, HUB], 120)
REAR_OPEN = curve(np.column_stack([np.cos(SPOKE) * 356, np.sin(SPOKE) * 345]) + [-AXLE, HUB], 120)
HOOD = rounded([(2152, 0), (2146, 90), (2135, 194), (2123, 335), (2121, 409), (2103, 482), (2060, 562), (1957, 650), (1854, 742), (1702, 790), (1500, 833), (1250, 851), (990, 840), (850, 786), (712, 714), (870, 440), (1010, 0)] + [(870, -440), (712, -714), (850, -786), (990, -840), (1250, -851), (1500, -833), (1702, -790), (1854, -742), (1957, -650), (2060, -562), (2103, -482), (2121, -409), (2123, -335), (2135, -194), (2146, -90)],
               [60, 60, 200, 30, 60, 60, 20, 100, 20, 200, 300, 300, 200, 60, 20, 300, 900] + [300, 20, 60, 200, 300, 300, 200, 20, 100, 20, 60, 60, 30, 200, 60])
SCREEN = rounded([(990, 0), (965, 230), (850, 480), (672, 724), (445, 664), (108, 578), (147, 330), (172, 0)] + [(147, -330), (108, -578), (445, -664), (672, -724), (850, -480), (965, -230)], [900, 600, 400, 36, 900, 40, 600, 1200] + [600, 40, 900, 36, 400, 600])
BACK = rounded([(-1296, 0), (-1262, 330), (-1218, 496), (-1425, 562), (-1862, 580), (-1985, 330), (-2032, 0)] + [(-1985, -330), (-1862, -580), (-1425, -562), (-1218, -496), (-1262, -330)], [900, 500, 50, 400, 50, 500, 900] + [500, 50, 400, 50, 500])
TRUNK = rounded([(-2046, 0), (-2000, 330), (-1878, 583), (-2065, 556), (-2211, 549), (-2500, 549), (-2500, -549), (-2211, -549), (-2065, -556), (-1878, -583), (-2000, -330)], [900, 500, 20, 200, 100, 4, 4, 100, 200, 20, 500])

# where the back bumper starts, along the side and around the corner
TAIL_SEAM = PchipInterpolator([-2500, -2150, -2072, -1927, -1702, -1500], [782, 780, 712, 663, 614, 590])
# where the paint of the back bumper ends and the black part under it begins, by distance from the middle
TAIL_HEM = PchipInterpolator([0, 360, 492, 566, 660, 760, 900, 1050], [437, 428, 440, 408, 330, 318, 306, 300])

# where the cabin starts and ends
ROOM = {"floor": 215, "belt": 905, "front": 800, "back": -1330, "back_top": -1560, "wall": 95}


# five arms with a slot down each one, opening into a y, and a deep v between every two arms. bright faces over a dark body
def arms(rim, face, dish=46):
    r = rim * 25.4 / 2
    b = Block((-r, -r, face - 108), (r, r, face + 6), 2.0)
    q, a = np.hypot(b.x, b.y), np.arctan2(b.y, b.x) - np.pi / 2
    a = (a + np.pi / 5) % (2 * np.pi / 5) - np.pi / 5
    p, s = q * np.cos(a), np.abs(q * np.sin(a))
    spot = lambda far, deg: (far * r * np.cos(np.radians(deg)), far * r * np.sin(np.radians(deg)))
    bar = lambda m, n, w0, w1: rod(p, s, p * 0, (*m, 0), (*n, 0), w0, w1, flat=False)
    end = (r * 0.56, r * 0.052)
    face_ = join(bar((r * 0.21, r * 0.036), end, 4.2, 4.6), bar((r * 0.56, 0), end, 4.6, 4.6), 2)
    face_ = join(face_, bar(end, spot(0.97, 16.4), 4.6, 5.2), 3)
    # the land gets wider just before it meets the rim
    face_ = join(face_, bar(spot(0.80, 15.0), spot(0.97, 15.8), 6.4, 8.4), 4)
    vee = join(bar(spot(0.43, 27.5), spot(0.97, 20.6), 4.8, 4.8), bar(spot(0.43, 27.5), spot(0.42, 36), 4.8, 4.8), 3)
    face_ = np.minimum(face_, vee)
    solid = join(join(bar((r * 0.16, 0), (r * 0.56, 0), r * 0.075, r * 0.075), bar(end, spot(0.98, 17.8), 10, 11), 6), bar(spot(0.43, 28), spot(0.98, 19.6), 9, 9), 8)
    solid = join(solid, bar(spot(0.40, 30), spot(0.40, 36), 12, 12), 8)
    u = np.clip((q - 50) / (r - 66), 0, 1)
    front = face - 5 - dish * (1 - u) ** 1.3
    low_ = face - 5 - dish
    f = both(solid, np.maximum(b.z - front + 5, front - 50 + 14 * u - b.z), 4)
    f = join(f, both(q - 78, np.maximum(b.z - low_ + 7, low_ - 52 - b.z), 8), 10)
    # the dark slot down each arm
    f = cut(f, np.maximum(bar((r * 0.24, 0), (r * 0.51, 0), 5, 6), front - 14 - b.z), 2)
    f = both(f, q - r + 8, 1.5)
    n = (np.arctan2(b.y, b.x) - np.pi / 2) % (2 * np.pi / 5) - np.pi / 5
    f = cut(f, np.maximum(np.hypot(q * np.cos(n) - 58, q * np.sin(n)) - 13, low_ - 22 - b.z), 3)
    ends = np.pi / 2 + np.pi / 5 + np.arange(5) * 2 * np.pi / 5
    bolts = [spin([(0, 7), (6, 6), (9, 3), (10, -18)], at=(58 * np.cos(k), 58 * np.sin(k), low_ - 14), sides=6) for k in ends]
    cap = spin([(0, low_ + 4), (26, low_ + 3.4), (34, low_ + 1), (35, low_ - 12)], sides=64)
    bright = both(both(face_, np.maximum(b.z - front, front - 9 - b.z), 1.2), q - r + 9, 1)
    hoop = spin([(r - 17, face - 12), (r - 15, face - 2), (r - 8, face + 1.5), (r + 8, face + 1.5), (r + 11, face - 1)], sides=160)
    return skin(b, f, 30000), glue(skin(b, bright, 26000), hoop), glue(cap, *bolts)


def m3(out):
    parts = {}
    add = lambda name, *p: parts.setdefault(name, []).extend(p)
    door_r, door_f, glass_, f_open, r_open = (S.outline(o) for o in (DOOR_R, DOOR_F, GLASS, FRONT_OPEN, REAR_OPEN))
    lid, screen, back_glass, trunk = (U.outline(o) for o in (HOOD, SCREEN, BACK, TRUNK))
    kidney = F.outline(rounded([(36, 614), (43, 660), (72, 688), (138, 697), (243, 695), (286, 684), (320, 610), (345, 500), (333, 412), (300, 288), (276, 266), (162, 259), (94, 268), (63, 324), (41, 444)], [60, 40, 24, 60, 60, 30, 120, 60, 200, 30, 24, 100, 34, 100, 200]))
    intake = F.outline(rounded([(622, 413), (374, 403), (338, 338), (310, 243), (532, 247), (584, 260), (664, 288), (674, 303), (656, 350)], [10, 10, 200, 10, 100, 60, 16, 10, 60]))
    lamp = F.outline(rounded([(858, 713), (819, 737), (784, 744), (726, 743), (648, 726), (562, 703), (466, 678), (411, 654), (401, 641), (443, 614), (510, 596), (628, 602), (728, 615), (788, 637), (832, 676)], [8, 80, 80, 80, 300, 300, 300, 30, 12, 60, 80, 300, 200, 100, 60]))
    slit = S.outline(rounded([(1962, 494), (1990, 440), (1986, 372), (1970, 300), (1936, 238), (1914, 240), (1944, 306), (1958, 376), (1962, 440)], [3, 60, 100, 100, 4, 4, 100, 100, 60]))
    gill = S.outline(rounded([(783, 784), (838, 781), (893, 759), (990, 671), (954, 568)], [6, 30, 60, 24, 5]))
    front_of = lambda b: 1640 - b.x
    two = lambda b, o: np.minimum(face(b, o), face(b, o[::-1]))
    lights = lambda b: np.maximum(two(b, lamp), front_of(b))
    # a step under the headlights, the bumper falls back below it and comes out again lower down
    under = lambda q: 30 * ramp(545, 531, q.y) * ramp(385, 520, q.y) * ramp(345, 372, np.abs(q.z)) * ramp(800, 752, np.abs(q.z)) * ramp(1850, 1960, q.x)
    nose = lambda q, inset=0.0: body(q, inset) + under(q)
    openings = lambda b: np.maximum(np.minimum(np.minimum(two(b, kidney), two(b, intake)), np.maximum(look(b, slit), 760 - np.abs(b.z))), 1880 - b.x)
    # the front fender ends at the wheel, along a line from the arch to the back tip of the headlight
    fender_end = lambda b: b.x - 1664 - 0.55 * (b.y - 700)

    # ---- sides ----
    for d_, x0, x1, hx, hy in ((door_f, -410, 760, -165, 828), (door_r, -1320, -315, -1123, 878)):
        b = Block((x0, 260, 600), (x1, 1015, 930), 4.0)
        f = both(shell(b, 26), look(b, d_) + GAP / 2, 5)
        f = cut(f, look(b, glass_), 5)
        # the door stops at the windshield too
        f = cut(f, np.maximum(above(b, screen), 900 - b.y), 5)
        w = half(b.x, b.y)
        # a round scoop behind each handle
        scoop = (np.sqrt(((b.x - hx) / 66) ** 2 + ((b.y - hy) / 46) ** 2 + ((b.z - w - 4) / 17) ** 2) - 1) * 16
        add("paint", pair(skin(b, cut(f, scoop, 4), 20000, shape=body)))
    # front fender
    b = Block((640, 235, 380), (1960, 1000, 960), 4.6)
    f = both(shell(b), np.maximum(-look(b, door_f) + GAP / 2, 640 - b.x), 4)
    f = both(f, np.maximum(fender_end(b) + GAP / 2, 258 - b.y), 3)
    f = cut(f, np.maximum(above(b, lid) - GAP, 640 - b.y), 5)
    f = cut(f, look(b, f_open), 6)
    f = cut(f, lights(b), 4)
    f = cut(f, look(b, glass_), 5)
    f = cut(f, look(b, gill), 6)
    f = cut(f, np.maximum(above(b, screen), 900 - b.y), 5)
    f = cut(f, np.maximum(np.maximum(640 - b.x, b.x - 905), np.maximum(b.z - 716 - 0.5 * np.clip(b.x - 690, 0, None), 905 - b.y)), 2)
    add("paint", pair(skin(b, f, 24000, shape=body)))
    # the black vent in it, with two bars
    b = Block((770, 555, 780), (1000, 795, 925), 2.6)
    d, q = look(b, gill), body(b)
    wall = both(both(q + 3, -q - 42, 1), np.maximum(-d - 5, d - 2), 2)
    slope = b.y - 700 + 0.30 * (b.x - 880)
    bars = both(both(np.minimum(np.abs(slope) - 5, np.abs(slope + 42) - 5), np.maximum(q + 7, -q - 30), 3), d - 3, 1)
    add("gloss", pair(skin(b, np.minimum(np.minimum(wall, bars), both(np.abs(q + 38) - 4, d - 3, 1)), 9000)))
    # back corner, up into the roof post, with a fuel door on the right side only
    bumper = lambda b: TAIL_SEAM(b.x).astype(np.float32) - b.y
    tail_lamp = F.outline(rounded([(900, 922), (846, 884), (797, 790), (762, 765), (697, 766), (521, 774), (322, 777), (314, 784), (314, 804), (322, 809), (548, 822), (560, 872), (724, 884), (738, 903), (780, 924)], [4, 60, 60, 30, 60, 300, 6, 5, 5, 6, 8, 8, 10, 20, 40]))
    rear_lights = lambda b: np.maximum(two(b, tail_lamp), b.x + 2030 + 0.35 * (np.abs(b.z) - 780) + 0.55 * (b.y - 850))
    b = Block((-2300, 235, 360), (-840, 1360, 960), 5.0)
    f = both(shell(b), np.maximum(-look(b, door_r) + GAP / 2, np.where(b.x < -1500, bumper(b) + GAP / 2, 300 - b.y)), 4)
    f = both(f, np.where(b.y < 990, b.x + 905, -999), 1)
    f = cut(f, look(b, glass_), 6)
    f = cut(f, np.maximum(above(b, trunk) - GAP, 850 - b.y), 5)
    f = cut(f, np.maximum(above(b, back_glass), 940 - b.y), 6)
    f = cut(f, look(b, r_open), 6)
    f = cut(f, rear_lights(b), 4)
    f = both(f, np.where(b.x < -2150, 552, 420) - b.z, 1)
    add("paint", other(skin(b, f, 30000, shape=body)))
    fuel = S.outline(rounded([(-1540, 966), (-1714, 977), (-1790, 962), (-1806, 878), (-1786, 852), (-1596, 837), (-1557, 852), (-1530, 930)], [30, 60, 30, 40, 24, 24, 40, 40]))
    add("paint", skin(b, cut(f, np.abs(look(b, fuel)) - 1.4, 1.5), 31000, shape=body))
    # sills, then the black skirt with a blade along it
    b = Block((-1090, 238, 600), (1080, 385, 940), 4.2)
    f = shell(b, 26)
    f = both(f, np.maximum(np.minimum(look(b, door_f), look(b, door_r)) * -1 + GAP / 2, np.where(b.x > 0, b.y - 330, b.y - 359)), 2)
    f = both(f, 250 - b.y, 4)
    f = both(f, np.where(b.x > 735, b.y - 256, -99), 1)
    f = cut(f, np.minimum(look(b, f_open), look(b, r_open)), 6)
    add("paint", pair(skin(b, f, 14000, shape=body)))
    b = Block((-1090, 150, 600), (1080, 262, 960), 4.2)
    wheels_ = np.minimum(look(b, f_open), look(b, r_open))
    f = both(both(body(b, 10) - 0.10 * np.clip(250 - b.y, 0, None), np.abs(b.y - 210) - 40, 6), np.maximum(640 - b.z, -wheels_ + 4), 3)
    blade = both(both(np.abs(b.y - 186 - 0.03 * (b.z - 860)) - 7, b.z - half(b.x, np.float32(300)) - 34 * ramp(-960, -700, b.x) * ramp(1010, 800, b.x), 5), np.maximum(700 - b.z, np.abs(b.x) - 1010), 5)
    add("gloss", pair(skin(b, join(f, both(blade, -wheels_ + 6, 2), 6), 9000)))
    # windows with a black edge, the post between the doors and the thin bar in the back door
    b = Block((-1515, 890, 470), (725, 1360, 860), 3.4)
    d = look(b, glass_)
    f = body(b, 8)
    add("glass", pair(skin(b, both(both(f, -f - 16, 1), d - 6, 1), 9000, shape=lambda q: body(q, 8))))
    f = body(b, 1)
    ring = np.maximum(d - 5, -d - 19)
    lean = b.x + 360 + 0.35 * (b.y - 970)
    post = both(np.abs(lean) * 0.94 - np.interp(b.y, [960, 1320], [92, 60]), d, 1)
    # the seam between the two doors runs up through the post
    post = cut(post, np.abs(lean - 6) - 2.4, 1)
    thin = both(np.abs(b.x + 963 + 0.43 * (b.y - 992)) * 0.92 - 15, d, 1)
    add("gloss", pair(skin(b, both(both(f, -f - 10, 1), np.minimum(np.minimum(ring, post), thin), 3), 20000, shape=lambda q: body(q, 1))))
    # dark behind every gap
    b = Block((-2420, 180, 0), (2270, 1430, 950), 16)
    f = body(b, 42)
    f = cut(f, np.maximum(np.minimum(np.hypot(b.x - AXLE, b.y - HUB), np.hypot(b.x + AXLE, b.y - HUB)) - 372, 560 - b.z), 10)
    f = cut(f, np.maximum(2040 - b.x, b.y - 706), 5)
    f = cut(f, np.maximum(1650 - b.x, np.maximum(380 - b.z, b.y - 760)), 5)
    f = cut(f, np.maximum(b.x + 1960, np.maximum(300 - b.z, 730 - b.y)), 5)
    f = cut(f, np.maximum(b.x + 2100, b.y - 460), 5)
    f = both(f, np.where(b.x < -1700, 330, 215) - b.y, 10)
    f = hollow(f, b, body, **ROOM)
    add("dark", pair(skin(b, f, 14000)))

    # ---- hood, roof and back ----
    # two long folds run from the windshield to the nose, with a flat dip outside each one
    def bonnet(q, inset=0.0):
        a = np.abs(q.z)
        ridge = 78 + 0.10 * (2150 - q.x)
        rise = 9 * ramp(ridge + 34, ridge, a) * ramp(2150, 2080, q.x) * ramp(1150, 1600, q.x)
        dip = 7 * ramp(150, 175, a) * ramp(330, 300, a) * ramp(2095, 2070, q.x) * ramp(1560, 1900, q.x)
        return body(q, inset) - rise + dip
    b = Block((750, 640, -880), (2180, 1030, 880), 4.8)
    f = both(shell(b, 20, bonnet), above(b, lid) + GAP / 2, 4)
    f = both(f, 640 - b.y, 2)
    f = cut(f, lights(b), 4)
    f = cut(f, np.maximum(above(b, screen), 900 - b.y), 5)
    add("hood", skin(b, f, 36000, shape=bonnet))
    b = Block((-1340, 1000, -680), (330, 1440, 680), 4.8)
    f = shell(b)
    f = cut(f, above(b, screen), 7)
    f = cut(f, above(b, back_glass), 7)
    f = cut(f, look(b, glass_), 6)
    # the roof panel sits between two rails, with a thin joint along each side
    rail = 520
    panel = both(both(f, np.abs(b.z) - rail + GAP / 2, 2), np.where(b.x < 0, -9, 1300 - b.y), 1)
    add("roof", skin(b, panel, 18000, shape=body))
    f = both(both(f, rail + GAP / 2 - np.abs(b.z), 2), np.maximum(-845 - b.x, 1238 - b.y), 1)
    add("paint", skin(b, f, 14000, shape=body))
    b = Block((-60, 890, 440), (850, 1290, 850), 4.0)
    f = both(shell(b), b.y - 1241, 1)
    f = cut(f, above(b, screen), 7)
    f = cut(f, look(b, glass_), 6)
    f = both(f, np.maximum(-look(b, door_f) + GAP, b.x - 640), 3)
    f = cut(f, above(b, lid) - GAP, 3)
    add("paint", pair(skin(b, f, 8000, shape=body)))
    for o, low_, high, n in ((screen, (90, 900, -760), (1000, 1380, 760), 6000), (back_glass, (-2050, 960, -620), (-1200, 1360, 620), 6000)):
        b = Block(low_, high, 4.8)
        d = above(b, o)
        f = body(b, 9)
        add("glass", skin(b, both(both(f, -f - 14, 1), d - 5, 1), n, shape=lambda q: body(q, 9)))
        f = body(b, 3)
        add("rubber", skin(b, both(both(f, -f - 10, 1), np.maximum(d - 6, -d - 26), 4), n, shape=lambda q: body(q, 3)))
    holes = lambda q: np.minimum(np.minimum(look(q, glass_), above(q, screen)), above(q, back_glass) + np.where(q.x > -1100, 200, 0))
    cabin(add, body, holes, **ROOM, hip=(-420, 420, -365), rear=(-1130, 460, 1080, 440), wheel=(255, 800, -365), dash=(460, 880), wide=850, tall=620, view=(150, 1235), top=1440, stick=False)
    # cowl and wipers
    b = Block((640, 880, -780), (1040, 1010, 780), 4)
    f = body(b, 14)
    f = both(both(f, -f - 10, 1), np.maximum(-above(b, screen) - 4, -above(b, lid) - 6), 2)
    f = both(f, np.maximum(680 - b.x, np.abs(b.z) - 745), 1)
    add("trim", skin(b, f, 4000))
    for z0 in (60, 640):
        spots = [np.array([x, 0, z]) for x, z in ((925, z0 - 20), (905, z0 - 300), (870, z0 - 580))]
        for p in spots:
            bow = (p[2] / 660) ** 2
            p[0] -= 120 * bow
            p[1] = ROOF(p[0] + 130 * bow) - 30 * (p[2] / 560) ** 2 + 9
        for a, c in zip(spots[:-1], spots[1:]):
            b = Block(np.minimum(a, c) - 16, np.maximum(a, c) + 16, 3)
            add("trim", skin(b, rod(b.x, b.y, b.z, a, c, 7, 6, flat=False), 600))
    # the fin on the roof
    b = Block((-1200, 1330, -40), (-1010, 1440, 40), 2.8)
    u = np.clip((-1030 - b.x) / 140, 0, 1)
    fin = both(both(np.abs(b.z) - 27 * (1 - 0.72 * np.clip((b.y - 1362) / 58, 0, 1)) * np.sqrt(np.clip(u * 1.6, 0, 1)) - 1, b.y - 1372 - 50 * u ** 0.8, 6), np.maximum(-1172 - b.x + 0.25 * (b.y - 1360), b.x + 1030), 5)
    add("roof", skin(b, both(fin, -body(b) - 6, 1), 3000))
    # trunk lid, down to its rounded bottom corners
    lower_edge = F.outline(rounded(across((640, 1200), (556, 1000), (550, 918), (552, 813), (534, 750), (508, 672), (462, 632), (325, 613)), [4, 60, 60, 60, 60, 60, 60, 200, 200, 60, 60, 60, 60, 60, 60, 4]))
    lid_zone = lambda b: np.maximum(above(b, trunk), face(b, lower_edge))
    pocket = F.outline(rounded(across((262, 852), (246, 700)), [14, 20, 20, 14]))
    b = Block((-2400, 600, -600), (-1860, 1100, 600), 4.4)
    f = both(shell(b, 24), lid_zone(b) + GAP / 2, 4)
    f = cut(f, np.maximum(face(b, pocket), np.maximum(-body(b) - 16, b.x + 2100)), 6)
    f = cut(f, rear_lights(b), 3)
    add("paint", skin(b, f, 24000, shape=body))
    # a thin black lip along the edge of the trunk
    b = Block((-2290, 950, -590), (-2090, 1080, 590), 3.0)
    q = body(b)
    edge_ = b.x + 2196 - 58 * (b.z / 580) ** 2
    lip = both(both(q - 3 - 16 * ramp(30, -40, edge_), -q - 4, 2), np.maximum(edge_ - 22, np.abs(b.z) - 572), 5)
    add("gloss", skin(b, both(lip, 975 - b.y, 3), 9000))
    # plain round badges, no maker's mark on them
    x, y, way = float(TAIL(np.array(930.0))) - 1, 930, -1
    for name, profile in (("gloss", [(0, 3.4), (29, 3), (30, -8)]), ("chrome", [(29, 2), (30, 4), (36, 3), (39, -10)])):
        badge = spin(profile, axis=0, sides=64)
        add(name, {"pos": badge["pos"] * [way, 1, 1] + [x, y, 0], "nor": badge["nor"] * [way, 1, 1], "tri": badge["tri"][:, ::-1]})

    # ---- nose ----
    b = Block((1560, 190, -960), (2310, 780, 960), 4.6)
    f = shell(b, 26, nose)
    f = both(f, -above(b, lid) * np.where(b.y > 640, 1, 0) + GAP / 2 - np.where(b.y > 640, 0, 9), 4)
    f = both(f, np.where(np.abs(b.z) > 640, -fender_end(b) + GAP / 2, -9), 4)
    # the paint ends on a line that climbs toward the wheels
    hem = 204 + 42 * ramp(560, 760, np.abs(b.z))
    f = both(f, hem - b.y, 5)
    f = cut(f, np.maximum(look(b, f_open), 480 - np.abs(b.z)), 6)
    f = cut(f, openings(b), 7)
    f = cut(f, lights(b), 5)
    add("paint", skin(b, f, 56000, shape=nose))
    # the two tall grilles: a black frame, flat double bars and dark behind
    b = Block((2100, 250, 28), (2300, 706, 355), 2.6)
    d, q = face(b, kidney), body(b)
    add("gloss", pair(skin(b, both(both(q + 1, -q - 60, 1), np.maximum(-d - 9, d - 1), 3), 12000)))
    k = (b.y - 268) % 53 - 26.5
    slats = both(both(np.minimum(np.abs(k - 8) - 3.4, np.abs(k + 8) - 3.4), np.maximum(q + 16 + 0.02 * np.abs(b.z - 190), -q - 44), 3), d - 2, 1)
    add("trim", pair(skin(b, slats, 22000)))
    b = Block((2060, 245, 20), (2310, 712, 362), 5)
    d, q = face(b, kidney), body(b)
    add("dark", pair(skin(b, both(np.abs(q + 70) - 6, d - 6, 1), 1800)))
    # honeycomb in the corner intakes
    b = Block((1960, 235, 300), (2290, 425, 690), 2.8)
    d, q = face(b, intake), body(b)
    add("trim", pair(skin(b, both(both(comb(b.z, b.y, 34.0, 2.2), np.abs(q + 28) - 8, 1.5), d - 3, 1), 26000)))
    add("trim", pair(skin(b, both(both(q + 10, -q - 44, 1), np.maximum(-d - 3, d - 7), 2), 6000)))
    b = Block((1930, 225, 290), (2300, 435, 700), 5)
    d, q = face(b, intake), body(b)
    add("dark", pair(skin(b, both(np.abs(q + 58) - 6, d - 6, 1), 1800)))
    # the tall slits beside them
    b = Block((1890, 222, 740), (2030, 510, 940), 2.6)
    d, q = look(b, slit), body(b)
    add("trim", pair(skin(b, np.minimum(both(np.abs(q + 46) - 5, d - 5, 1), both(both(q + 5, -q - 50, 1), np.maximum(-d - 2, d - 5), 1)), 3500)))
    # headlights: a dark bowl, two slanted light arrows, a lens beside each, and a clear cover
    b = Block((1640, 585, 385), (2230, 758, 880), 3.2)
    d, q = face(b, lamp), body(b)
    add("gloss", pair(skin(b, both(np.minimum(both(np.abs(q + 66) - 4, d - 5, 1), both(both(q + 6, -q - 68, 1), np.maximum(-d - 4, d - 5), 1)), front_of(b), 1), 8000)))
    marks = None
    for z in (560, 700):
        # each arrow leans outward at the top and has a short foot along the bottom
        run = z + 0.62 * (b.y - 640)
        one = both(np.abs(b.z - run) - 5.5, np.maximum(b.y - 722, 616 - b.y), 3)
        two_ = both(np.abs(b.z - run - 20) - 2.6, np.maximum(b.y - 706, 616 - b.y), 3)
        one = np.minimum(one, two_)
        marks = one if marks is None else np.minimum(marks, one)
    add("lens", pair(skin(b, both(both(both(marks, np.maximum(q + 16, -q - 34), 3), d + 9, 2), front_of(b), 1), 5000)))
    for z, y in ((500, 645), (628, 662)):
        c = Block((1700, y - 38, z - 46), (2220, y + 38, z + 46), 2.4)
        q_, far = body(c), np.hypot((c.z - z) * 0.8, c.y - y)
        bowl = q_ + 30 + 24 * (1 - np.clip(far / 26, 0, 1) ** 2)
        add("chrome", pair(skin(c, both(both(np.maximum(bowl, -bowl - 5), far - 27, 2), face(c, lamp) + 8, 1), 2200)))
        add("lens", pair(skin(c, both(both(far - 10, np.maximum(q_ + 30 + 0.014 * far ** 2, -q_ - 54), 3), face(c, lamp) + 8, 1), 1200)))
    brow = both(both(np.abs(d + 12) - 3, np.maximum(q + 14, -q - 40), 2), 655 - b.y, 2)
    add("chrome", pair(skin(b, both(brow, front_of(b), 1), 3500)))
    q = body(b, 2)
    add("cover", pair(skin(b, both(both(both(q, -q - 5, 1), d + 1, 1), front_of(b), 1), 6000, shape=lambda p: body(p, 2))))
    # the black splitter, with a small winglet at each corner
    b = Block((1700, 140, -1000), (2330, 262, 1000), 4.4)
    a = np.abs(b.z) / 1000
    reach = 2268 - 90 * a ** 2 - 360 * a ** 4 - 260 * a ** 8
    line_y = 196 + 40 * ramp(560, 760, np.abs(b.z))
    f = both(both((b.x - reach + 26) * 0.88, np.abs(b.z) - half(b.x, np.float32(300)) + 16, 60), np.abs(b.y - line_y + 20) - 26, 7)
    wing_ = both(both(np.abs(b.y - line_y + 34 - 0.16 * (2050 - b.x) * ramp(700, 900, np.abs(b.z))) - 6, np.abs(b.z) - half(b.x, np.float32(300)) - 22, 8), np.maximum(660 - np.abs(b.z), np.maximum((b.x - reach) * 0.88 - 16, 1840 - b.x)), 6)
    f = both(join(f, wing_, 6), 1760 - b.x, 4)
    add("gloss", skin(b, cut(f, np.maximum(look(b, f_open), 480 - np.abs(b.z)), 4), 14000))
    tilt = 0.80
    c_, s_ = np.cos(tilt), np.sin(tilt)
    turn = lambda v: np.column_stack([v[:, 0] * c_ - v[:, 1] * s_, v[:, 0] * s_ + v[:, 1] * c_, v[:, 2]])
    spot = Block((2150, 722, -2), (2260, 730, 2), 2)
    x_ = float(np.interp(0, -body(spot)[::-1, 2, 1], np.broadcast_to(spot.x, spot.shape if hasattr(spot, "shape") else body(spot).shape)[::-1, 2, 1]))
    for name, profile in (("gloss", [(0, 3.4), (31, 3), (32, -8)]), ("chrome", [(31, 2), (32, 4), (38, 3), (41, -10)])):
        badge = spin(profile, axis=0, sides=64)
        add(name, {"pos": turn(badge["pos"]) + [x_ + 1, 726, 0], "nor": turn(badge["nor"]), "tri": badge["tri"]})
    tag(add, 2272, 430, 1)

    # ---- tail ----
    b = Block((-2430, 730, 295), (-1940, 935, 905), 3.0)
    q, d = body(b), rear_lights(b)
    # clear red in front, a black bowl behind. the lit part is a flat hook along the bottom and up the outer end
    block_ = np.maximum(b.y - 829 - 60 * ramp(660, 735, b.z) - 60 * ramp(720, 775, b.z), -999)
    add("red", pair(skin(b, both(both(q - 9 * ramp(560, 800, b.z), -q - 16, 2), np.maximum(d + 2, block_), 5), 9000)))
    add("gloss", pair(skin(b, both(both(q + 2, -q - 18, 1), np.maximum(d + 2, -block_ + 2), 2), 5000)))
    strip = both(both(np.abs(b.y - 850) - 9, np.abs(b.z - 632) - 62, 4), np.maximum(q - 1, -q - 14), 2)
    add("amber", pair(skin(b, strip, 1500)))
    add("dark", pair(skin(b, both(np.abs(q + 26) - 4, d - 5, 1), 1800)))
    # bumper
    b = Block((-2450, 280, -960), (-1500, 800, 960), 4.8)
    f = shell(b, 28)
    f = both(f, -bumper(b) + GAP / 2, 4)
    f = both(f, -lid_zone(b) + GAP / 2, 4)
    f = cut(f, rear_lights(b), 4)
    f = cut(f, np.maximum(look(b, r_open), 480 - np.abs(b.z)), 6)
    f = both(f, TAIL_HEM(np.abs(b.z)).astype(np.float32) - b.y, 5)
    # a slot down each corner with a red marker in it
    line_z = 770 + 0.24 * (568 - b.y)
    mark = both(np.abs(np.abs(b.z) - line_z) - 7, np.abs(b.y - 470) - 104, 4)
    f = cut(f, np.maximum(mark - 2, np.maximum(-body(b) - 9, b.x + 2000)), 3)
    add("paint", skin(b, f, 44000, shape=body))
    c = Block((-2300, 355, 750), (-2100, 585, 835), 2.4)
    q = body(c, 3)
    mark = both(np.abs(c.z - 770 - 0.24 * (568 - c.y)) - 7, np.abs(c.y - 470) - 104, 4)
    add("red", pair(skin(c, both(both(q, -q - 8, 1), mark, 2), 2500)))
    tag(add, float(TAIL(np.array(776.0))) + 8, 776, -1)
    # the black part under it: a tray with four fins, two pairs of pipes, and a winglet at each corner
    b = Block((-2460, 190, -940), (-1780, 445, 940), 4.6)
    q = body(b, 9)
    az = np.abs(b.z)
    skirt = both(both(q, -q - 20, 1), np.maximum(b.y - TAIL_HEM(az).astype(np.float32) + 3, 246 + 40 * ramp(420, 200, az) - b.y), 4)
    tunnel = both(both(az - 446, 190 - az, 30), np.maximum(b.y - 372, b.x + 2200), 30)
    skirt = cut(skirt, tunnel, 8)
    fins = both(both(np.minimum(np.abs(az - 186) - 5, np.abs(az - 462) - 5), np.maximum(q - 26 * ramp(380, 270, b.y), -q - 170), 3), np.maximum(b.y - 398, 214 - b.y), 4)
    f = np.minimum(skirt, fins)
    wing_ = both(both(np.abs(b.y - 292 - 0.05 * (b.x + 2150)) - 6, q - 26, 6), np.maximum(560 - az, np.maximum(b.x + 1890, -q - 30)), 6)
    f = np.minimum(f, wing_)
    f = cut(f, np.maximum(look(b, r_open), 480 - az), 4)
    add("gloss", skin(b, f, 26000))
    b = Block((-2300, 205, -640), (-1700, 420, 640), 6)
    slope = 214 + 0.24 * np.clip(-1760 - b.x, 0, None)
    add("dark", skin(b, both(np.abs(b.y - slope) - 7, np.maximum(np.abs(b.z) - 620, np.maximum(-2270 - b.x, b.x + 1720)), 4), 2500))
    b = Block((-2300, 230, -760), (-1950, 470, 760), 6)
    add("dark", skin(b, both(both(body(b, 110), -body(b, 110) - 10, 1), np.abs(b.z) - 740, 1), 2000))
    back = lambda p, at: {"pos": p["pos"] * [-1, 1, 1] + at, "nor": p["nor"] * [-1, 1, 1], "tri": p["tri"][:, ::-1]}
    pipe = spin([(43, -250), (44, -50), (45, 0), (47, 3), (50, 0), (50, -60), (48, -250)], axis=0, sides=72)
    for z in (262, 366):
        for w in (1, -1):
            add("frame", back(pipe, [-2372 + 10 * (z > 300), 292, w * z]))
            add("dark", back(spin([(0, -170), (44, -170)], axis=0, sides=48), [-2372, 292, w * z]))

    # ---- small things ----
    for x, y in ((-165, 830), (-1123, 880)):
        handle(add, half, x, y, long=196, key=False)
    mirror(add, (392, 1028, 862), size=(72, 58, 118), foot=(120, -64, -120), light="amber", color="gloss")
    # floor and axles
    b = Block((-2100, 150, 0), (2000, 320, 860), 14)
    f = both(both(np.abs(b.x) - 1990, b.z - 660, 40), np.abs(b.y - 220) - 40, 24)
    f = np.minimum(f, np.minimum(np.hypot(b.x - AXLE, b.y - 320) - 48, np.hypot(b.x + AXLE, b.y - 320) - 48) + np.where(b.z > 700, 99, 0))
    f = both(f, -1720 - b.x, 4)
    add("dark", pair(skin(b, f, 4000)))

    done = {k: glue(*v) for k, v in parts.items() if v}
    rubber = tire(285, 30, 20)
    done["wheels"] = glue(*[pair(moved(rubber, (s * AXLE, HUB, TRACK))) for s in (1, -1)])
    light(done, shadow=f"{out}/m3-shade.png")
    del done["wheels"]
    write(f"{out}/m3.glb", done)

    front = 122
    disc, cal = brake(380, front - 74)
    spokes, bright, middle = arms(20, front)
    write(f"{out}/m3-wheel.glb", light({"tire": rubber, "rim": glue(spokes, barrel(20, 9.5, front)), "lip": bright, "gloss": middle, "disc": disc, "caliper": cal}, ground=-2000))


if __name__ == "__main__":
    m3(sys.argv[1] if len(sys.argv) > 1 else ".")
