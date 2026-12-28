# a chevrolet corvette stingray, the c8 with its engine in the middle. x runs toward the front with zero halfway between the axles, y up from the ground, z out to the right. millimetres
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from bits import mirror, tag
from inside import cabin, hollow
from mesh import glue, light, moved, other, pair, skin, spin, write
from swell import arch
from solid import Block, Sheet, both, curve, cut, join, ramp, rod, rounded
from wheels import barrel, brake, tire, twin

AXLE = 1361.0
HUB = 340.0
HUB_F = 322.0
TRACK = 780.0
GAP = 3.0
# the front wheels are an inch smaller
FRONT = 0.947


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
WIDE = line((2300, 900), (1950, 942), (1650, 952), (1361, 952), (1100, 935), (880, 905), (500, 886), (0, 882), (-400, 888), (-600, 900), (-800, 918), (-1100, 948), (-1361, 962), (-1600, 945), (-1800, 908), (-2000, 862), (-2300, 800), soft=80)
SIDE = line((150, -26), (230, -12), (330, -3), (450, 0), (620, 0), (720, -6), (1000, -30), soft=50)
CREASE = line((2300, 560), (1900, 620), (1361, 690), (900, 650), (400, 610), (0, 610), (-500, 650), (-900, 720), (-1361, 770), (-1700, 760), (-2100, 740), soft=140)
DECK = line((2400, 330), (2330, 430), (2250, 500), (2150, 556), (2000, 625), (1800, 706), (1600, 773), (1400, 824), (1200, 850), (900, 870), (400, 880), (0, 890), (-400, 930), (-700, 962), (-1000, 985), (-1400, 1000), (-1700, 985), (-1900, 955), (-2050, 915), (-2200, 865), soft=50)
RISE = line((2400, -60), (2100, -34), (1900, -8), (1686, 16), (1361, 4), (1100, -30), (860, -66), (400, -90), (0, -90), (-400, -95), (-700, -75), (-1000, -55), (-1400, -45), (-1750, -40), (-2100, -40), soft=100)
NOSE = line((900, 2120), (600, 2240), (500, 2290), (462, 2318), (440, 2322), (405, 2290), (300, 2275), (230, 2290), (180, 2290), soft=10)
TAIL = line((1000, -2150), (900, -2170), (800, -2148), (700, -2140), (560, -2146), (480, -2135), (350, -2110), (200, -2060), soft=14)
ROOF = line((1400, 800), (1310, 846), (1013, 972), (773, 1062), (577, 1130), (447, 1178), (300, 1218), (170, 1232), (-40, 1236), (-257, 1224), (-420, 1200), (-593, 1173), (-824, 1138), (-1244, 1082), (-1684, 1020), (-2080, 940), (-2250, 890), soft=60)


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


# the boomerang behind the door, and the area in front of it that sinks in to feed the engine
BLADE_IN = [(42, 773), (-221, 709), (-396, 655), (-519, 599), (-584, 537), (-603, 493), (-563, 422)]
BLADE_OUT = [(60, 781), (-29, 788), (-96, 787), (-300, 742), (-490, 683), (-645, 602), (-783, 521), (-694, 450), (-556, 416)]
BLADE = S.outline(rounded(BLADE_OUT + BLADE_IN[::-1][1:], [4, 20, 60, 200, 200, 200, 14, 80, 4, 40, 40, 100, 200, 200, 4]))
DISH = S.outline(BLADE_IN + [(-540, 380), (700, 330), (700, 773)])
RIDGE = line((-1200, 416), (-556, 416), (-300, 396), (50, 372), (350, 354), (620, 340), (900, 326), (1200, 320), soft=80)


def sculpt(b):
    r = RIDGE(b.x)
    # the door leans in above a ridge low on its side
    f = 20 * np.exp(-((b.y - r - 105) / 88) ** 2) * ramp(-760, -420, b.x) * ramp(1010, 780, b.x)
    f = f + 9 * ramp(r - 10, r - 120, b.y) * ramp(-960, -700, b.x) * ramp(1010, 850, b.x)
    return f + 84 * ramp(260, -600, b.x) ** 1.2 * ramp(4, -26, look(b, DISH)) * ramp(r - 8, r + 130, b.y)


def half(x, y):
    up = np.clip(y - CREASE(x), -40, None)
    fade = lambda tall: np.exp(-((np.maximum(y, 480) - 480) / tall) ** 2)
    return WIDE(x) + SIDE(y) - 0.34 * (np.sqrt(up ** 2 + 400) + up) / 2 - 0.0009 * np.clip(up, 0, None) ** 2 + arch(x, y, AXLE, HUB_F, 356, 10, 60, 80) + arch(x, y, -AXLE, HUB, 376, 9, 70, 90)


def deck(x, z):
    a = np.abs(z)
    return DECK(x) + RISE(x) * (a / 800) ** 2


def low(b, inset=0.0, dish=True):
    a = np.abs(b.z) / 1000
    side = np.abs(b.z) - half(b.x, b.y)
    f = both(side + (sculpt(b) if dish else 0), b.y - deck(b.x, b.z), 44)
    # the edge along the nose climbs toward the wheels
    f = both(f, (b.x - NOSE(b.y - 142 * a ** 2) + 430 * a ** 2) * 0.88, 30)
    f = both(f, (TAIL(b.y) + 180 * a ** 2 + 90 * a ** 8 - b.x) * 0.95, 48)
    return f + inset


# windshield, roof and the long back are one line, bowed across the car
def top(b, inset=0.0):
    a = np.abs(b.z)
    bow = (b.z / 800) ** 2
    x = b.x + 330 * bow * ramp(100, 900, b.x)
    tilt = 1 / np.sqrt(1 + ((ROOF(x + 5) - ROOF(x - 5)) / 10) ** 2)
    f = (b.y - ROOF(x) + 40 * (b.z / 560) ** 2) * tilt
    wide = 700 + 150 * ramp(300, 1000, b.x) + 60 * ramp(-500, -1500, b.x)
    side = a - wide + 0.62 * np.clip(b.y - 860, -80, None)
    f = both(f, side * 0.85, 60)
    # it ends inside the hood and the tail
    return both(f, np.maximum(b.x - 1330, -2080 - b.x), 20) + inset


def body(b, inset=0.0):
    return join(low(b), top(b), 60) + inset


# the same without the dish in the doors
def plain(b, inset=0.0):
    return join(low(b, dish=False), top(b), 60) + inset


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


DOOR = rounded([(-385, 985), (-363, 866), (-425, 720), (-442, 590), (-402, 480), (-291, 365), (-178, 293), (-60, 260), (265, 229), (862, 192), (905, 325), (940, 480), (952, 616), (912, 712), (862, 800), (852, 870)], [4, 60, 200, 200, 200, 300, 100, 200, 900, 14, 300, 400, 200, 200, 40, 4])
GLASS = rounded([(-606, 1040), (-560, 1072), (-500, 1090), (-357, 1106), (-140, 1114), (59, 1114), (208, 1106), (330, 1081), (466, 1034), (627, 966), (776, 884), (848, 834), (705, 832), (409, 836), (117, 855), (-188, 892), (-384, 922), (-484, 965)], [14, 40, 80, 400, 500, 500, 300, 300, 400, 400, 200, 8, 200, 500, 700, 600, 200, 90])
SPIN = np.linspace(0, 2 * np.pi, 40, endpoint=False)
FRONT_OPEN = curve(np.column_stack([np.cos(SPIN) * 374, np.sin(SPIN) * 352]) + [AXLE + 14, HUB_F], 120)
REAR_OPEN = curve(np.column_stack([np.cos(SPIN) * 388, np.sin(SPIN) * 372]) + [-AXLE - 2, HUB], 120)
HOOD = rounded(around((2092, 0), (2074, 150), (2052, 282), (2008, 410), (1930, 470), (1810, 525), (1629, 575), (1400, 588), (1180, 588), (1180, 0)), [300, 300, 200, 90, 100, 300, 500, 500, 4, 4, 4, 500, 500, 300, 100, 90, 200, 300])
SCREEN = rounded(around((442, 0), (424, 260), (322, 538), (563, 634), (756, 682), (950, 770), (1100, 772), (1262, 580), (1335, 300), (1358, 0)), [900, 500, 40, 900, 600, 60, 120, 300, 500, 900, 500, 300, 120, 60, 600, 900, 40, 500])
PANEL = rounded(around((382, 0), (364, 255), (268, 545), (-335, 560), (-285, 480), (-200, 170), (-186, 0)), [900, 500, 14, 14, 60, 300, 900, 300, 60, 14, 14, 500])
LID = rounded(around((-560, 0), (-590, 470), (-1000, 640), (-1600, 672), (-1900, 640), (-2036, 440), (-2076, 0)), [900, 60, 300, 400, 160, 200, 900, 200, 160, 400, 300, 60])
BACK = rounded(around((-800, 0), (-780, 300), (-640, 410), (-584, 505), (-1000, 570), (-1330, 532), (-1600, 436), (-1725, 300), (-1762, 0)), [900, 60, 60, 24, 500, 200, 200, 60, 900, 60, 200, 200, 500, 24, 60, 60])
PANE = rounded(around((-812, 0), (-796, 290), (-690, 392), (-1540, 400), (-1700, 286), (-1738, 0)), [900, 80, 20, 60, 60, 900, 60, 60, 20, 80])
LAMP = rounded([(1560, 912), (1620, 885), (1672, 822), (1735, 758), (1821, 662), (1933, 553), (2043, 476), (2118, 420), (2082, 536), (2015, 702), (1946, 814), (1880, 890), (1804, 940), (1676, 960)], [10, 60, 60, 300, 400, 400, 300, 5, 300, 400, 200, 100, 200, 60])
# the lower edge of the headlights, where they fold over the side
BROW = PchipInterpolator([1500, 1568, 1741, 1887, 1956, 2114, 2300], [760, 746, 696, 652, 622, 560, 500])
# where the paint of the back bumper ends and the black part under it begins, by distance from the middle
HEM = PchipInterpolator([0, 235, 380, 560, 800, 836, 858, 874, 886, 900, 1050], [548, 537, 509, 498, 486, 470, 410, 345, 285, 226, 200])
SKIRT = PchipInterpolator([-1100, -540, -290, 270, 900, 1100], [172, 158, 222, 210, 176, 172])

ROOM = {"floor": 190, "belt": 800, "front": 1000, "back": -470, "back_top": -540, "wall": 90}


def c8(out):
    parts = {}
    add = lambda name, *p: parts.setdefault(name, []).extend(p)
    door, glass_, f_open, r_open = (S.outline(o) for o in (DOOR, GLASS, FRONT_OPEN, REAR_OPEN))
    lid, screen, panel, hatch, back, pane, lamp = (U.outline(o) for o in (HOOD, SCREEN, PANEL, LID, BACK, PANE, LAMP))
    grille = F.outline(rounded(across((428, 452), (455, 364), (512, 284), (482, 262), (343, 222), (198, 213)), [30, 120, 20, 60, 100, 400, 400, 100, 60, 20, 120, 30]))
    intake = F.outline(rounded([(918, 262), (910, 325), (894, 405), (882, 456), (852, 481), (812, 481), (692, 472), (518, 459), (562, 395), (608, 312), (660, 268), (723, 253), (867, 240)], [10, 60, 60, 24, 24, 60, 300, 10, 200, 100, 50, 60, 100]))
    tail_lamp = F.outline(rounded([(392, 842), (655, 868), (803, 872), (845, 852), (905, 812), (876, 782), (850, 752), (700, 746), (374, 741), (440, 795)], [6, 300, 16, 60, 6, 60, 24, 300, 6, 10]))
    vent = F.outline(rounded([(694, 710), (838, 712), (850, 627), (858, 538), (814, 543), (705, 577), (665, 598), (686, 652)], [12, 14, 200, 8, 60, 100, 16, 60]))
    recess = F.outline(rounded(across((318, 806), (215, 596)), [14, 20, 20, 14]))
    mouth = S.outline(rounded([(-330, 685), (-396, 660), (-519, 604), (-589, 539), (-609, 493), (-560, 412), (-520, 432), (-512, 515), (-466, 600)], [10, 100, 60, 40, 40, 10, 30, 60, 100]))
    two = lambda b, o: np.minimum(face(b, o), face(b, o[::-1]))
    lights = lambda b: np.maximum(np.minimum(above(b, lamp), above(b, lamp[:, ::-1])), BROW(b.x).astype(np.float32) - b.y + 0.8 * body(b))
    openings = lambda b: np.maximum(np.minimum(face(b, grille), two(b, intake)), 1840 - b.x)
    rear_lights = lambda b: np.maximum(two(b, tail_lamp), b.x + 1725)
    vents = lambda b: np.maximum(two(b, vent), b.x + 1880)
    # the front bumper starts at the wheel and runs up to the headlight, then goes on from its other end to the hood
    bumper = lambda b: b.x - np.where(np.abs(b.z) > 912 - 0.882 * (b.x - 1560), 1704 + 0.34 * (b.y - 650), 2070 - 0.10 * np.abs(b.z))

    # ---- sides ----
    b = Block((-460, 170, 560), (970, 1000, 950), 4.0)
    f = both(shell(b, 26), look(b, door) + GAP / 2, 5)
    f = cut(f, look(b, glass_), 5)
    f = cut(f, look(b, BLADE) - 2, 3)
    f = cut(f, look(b, mouth), 5)
    # the door stops at the windshield too
    f = cut(f, np.maximum(above(b, screen), 760 - b.y), 5)
    add("paint", pair(skin(b, f, 34000, shape=body)))
    # front fender, up to the hood
    b = Block((820, 150, 380), (2110, 900, 970), 4.6)
    f = both(shell(b), np.maximum(-look(b, door) + GAP / 2, 820 - b.x), 4)
    f = both(f, np.maximum(bumper(b) + GAP / 2, 156 - b.y), 3)
    f = cut(f, np.maximum(above(b, lid) - GAP, 500 - b.y), 5)
    f = cut(f, look(b, f_open), 6)
    f = cut(f, lights(b), 4)
    f = cut(f, look(b, glass_), 5)
    f = cut(f, np.maximum(above(b, screen), 760 - b.y), 5)
    add("paint", pair(skin(b, f, 34000, shape=body)))
    # back corner with the shoulder over the wheel
    b = Block((-2180, 160, 330), (-120, 1130, 980), 5.0)
    f = both(shell(b), np.maximum(-look(b, door) + GAP / 2, np.where(b.x < -1500, HEM(np.abs(b.z)).astype(np.float32), SKIRT(np.clip(b.x, -1100, 1100)).astype(np.float32)) - b.y), 4)
    f = both(f, np.maximum(np.where(b.y < 930, b.x + np.where(b.y < 560, 140, 380), -999), b.y - 1042), 1)
    f = cut(f, look(b, glass_), 6)
    f = cut(f, np.maximum(above(b, hatch) - GAP, 850 - b.y), 5)
    f = cut(f, look(b, r_open), 6)
    f = cut(f, look(b, BLADE) - 2, 3)
    f = cut(f, look(b, mouth), 5)
    f = cut(f, np.minimum(rear_lights(b), vents(b)), 4)
    # a seam from the wheel up to the light, where the bumper starts
    seam = np.abs(b.x + 1543 + 0.86 * (b.y - 690)) - 1.4
    f = cut(f, np.maximum(seam, np.maximum(690 - b.y, np.maximum(b.y - 925, -body(b) - 5))), 1)
    f = both(f, 426 - b.z + 60 * ramp(-1950, -2050, b.x), 1)
    add("paint", pair(skin(b, f, 52000, shape=body)))
    # the dark mouth behind the blade, then the blade
    b = Block((-660, 310, 640), (740, 800, 960), 6.0)
    q = plain(b)
    add("dark", pair(skin(b, both(both(q + 128, -q - 142, 1), look(b, DISH) - 26, 1), 2500)))
    b = Block((-640, 390, 640), (-280, 720, 960), 4.0)
    q = plain(b)
    wall = both(np.maximum(look(b, BLADE), -look(b, BLADE) - 9), np.maximum(q + 8, -q - 150), 1)
    add("dark", pair(skin(b, wall, 5000)))
    b = Block((-810, 395, 700), (80, 805, 960), 3.0)
    q, d = plain(b), look(b, BLADE)
    add("flare", pair(skin(b, both(both(q - 5 * ramp(0, -30, d), -q - 46, 2), d + 1, 5), 22000, shape=lambda p: plain(p, -5))))
    # painted sill behind the door, then the black skirt under it
    b = Block((-1080, 140, 560), (1080, 300, 960), 4.2)
    wheels_ = np.minimum(look(b, f_open), look(b, r_open))
    edge = SKIRT(b.x).astype(np.float32)
    f = both(shell(b, 26), np.maximum(-look(b, door) + GAP / 2, edge - b.y), 2)
    f = cut(f, wheels_, 6)
    f = both(f, np.maximum(-b.x - 1070, b.x - 1070), 1)
    add("paint", pair(skin(b, f, 14000, shape=body)))
    f = both(both(body(b, 9), np.abs(b.y - (edge + 120) / 2) - (edge - 120) / 2, 5), np.maximum(620 - b.z, np.maximum(-500 - b.x, 4 - look(b, f_open))), 4)
    lip = both(both(np.abs(b.y - 152 - 0.02 * (b.x - 200)) - 6, b.z - half(b.x, np.float32(300)) - 8 * ramp(-500, -200, b.x), 5), np.maximum(700 - b.z, np.maximum(-480 - b.x, b.x - 985)), 5)
    add("gloss", pair(skin(b, np.minimum(f, lip), 10000)))
    # side windows with a black edge, and the post behind the door
    b = Block((-620, 810, 470), (870, 1130, 860), 3.4)
    d = look(b, glass_)
    f = body(b, 7)
    add("glass", pair(skin(b, both(both(f, -f - 16, 1), d - 6, 1), 9000, shape=lambda q: body(q, 7))))
    f = body(b, 1)
    ring = np.maximum(d - 5, -d - 17)
    post = both(np.abs(b.x + 392 + 0.12 * (b.y - 950)) - 13, d, 1)
    sail = np.maximum(b.x - 850, 690 + 0.5 * (870 - b.y) - b.x)
    add("gloss", pair(skin(b, both(both(f, -f - 10, 1), np.minimum(np.minimum(ring, post), np.maximum(sail, d)), 3), 18000, shape=lambda q: body(q, 1))))
    # dark behind every gap
    b = Block((-2120, 150, 0), (2290, 1250, 960), 16)
    f = plain(b, 44)
    f = cut(f, np.maximum(np.minimum(np.hypot(b.x - AXLE, b.y - HUB_F), np.hypot(b.x + AXLE, b.y - HUB)) - 385, 560 - b.z), 10)
    f = cut(f, np.maximum(1980 - b.x, b.y - 500), 5)
    f = cut(f, np.maximum(np.maximum(1540 - b.x, 440 - b.z), np.maximum(b.y - 800, 180 - b.y)), 5)
    f = cut(f, np.maximum(look(b, DISH) - 12, 690 - b.z), 5)
    f = cut(f, np.maximum(b.x + 1900, np.maximum(320 - b.z, np.abs(b.y - 700) - 180)), 5)
    f = cut(f, np.maximum(b.x + 1950, b.y - 520), 5)
    f = cut(f, np.maximum(above(b, back) - 40, 880 - b.y), 5)
    f = both(f, np.where(b.x < -1700, 260, 165) - b.y, 10)
    f = hollow(f, b, body, **ROOM)
    add("dark", pair(skin(b, f, 14000)))

    # ---- hood, roof and hatch ----
    # the middle of the hood is a little higher, between two folds that close in on the nose
    def bonnet(q, inset=0.0):
        a = np.abs(q.z)
        fold = 120 + 0.30 * (2080 - q.x)
        return body(q, inset) - 8 * ramp(fold + 60, fold - 10, a) * ramp(2085, 1960, q.x) + 5 * ramp(fold + 20, fold + 90, a) * ramp(fold + 260, fold + 120, a) * ramp(2060, 1940, q.x)
    b = Block((1080, 520, -620), (2130, 890, 620), 4.8)
    f = both(shell(b, 20, bonnet), above(b, lid) + GAP / 2, 4)
    f = cut(f, np.maximum(above(b, screen), 760 - b.y), 5)
    add("hood", skin(b, f, 30000, shape=bonnet))
    b = Block((-880, 900, -700), (460, 1270, 700), 4.8)
    f = shell(b)
    f = cut(f, above(b, screen), 7)
    f = cut(f, look(b, glass_), 6)
    f = cut(f, np.maximum(above(b, back), 880 - b.y), 6)
    keep = np.maximum(above(b, panel) + GAP / 2, -look(b, glass_) - 900)
    add("roof", skin(b, both(both(f, keep, 3), 1112 - b.y, 1), 22000, shape=body))
    rest = both(both(f, -above(b, panel) + GAP / 2, 3), np.maximum(-above(b, hatch) + GAP / 2, 1040 - b.y), 1)
    rest = both(rest, np.where((np.abs(b.z) > 566) & (b.x > -380), 99, -99), 1)
    add("paint", skin(b, rest, 22000, shape=body))
    # windshield posts
    b = Block((260, 780, 480), (1180, 1150, 860), 4.0)
    f = shell(b)
    f = cut(f, above(b, screen), 7)
    f = cut(f, look(b, glass_), 6)
    f = cut(f, np.maximum(above(b, panel) - GAP, 1100 - b.y), 3)
    f = both(f, np.maximum(-look(b, door) + GAP, b.x - 900), 3)
    add("paint", pair(skin(b, f, 9000, shape=body)))
    b = Block((250, 780, -800), (1370, 1270, 800), 4.8)
    d = above(b, screen)
    f = body(b, 8)
    add("glass", skin(b, both(both(f, -f - 14, 1), np.maximum(d - 5, 790 - b.y), 1), 9000, shape=lambda q: body(q, 8)))
    f = body(b, 3)
    add("rubber", skin(b, both(both(f, -f - 10, 1), np.maximum(np.maximum(d - 6, -d - 24 - 60 * ramp(1000, 1200, b.x)), 780 - b.y), 4), 9000, shape=lambda q: body(q, 3)))
    # hatch lid with its black panel, glass in the middle and slats down both sides
    b = Block((-2110, 840, -700), (-540, 1240, 700), 4.8)
    f = both(shell(b, 22), above(b, hatch) + GAP / 2, 4)
    f = cut(f, above(b, back), 6)
    f = cut(f, look(b, glass_), 6)
    add("paint", skin(b, f, 40000, shape=body))
    d, p_ = above(b, back), above(b, pane)
    f = body(b, 6)
    add("glass", skin(b, both(both(f, -f - 14, 1), p_ - 2, 1), 8000, shape=lambda q: body(q, 6)))
    c = Block((-1780, 900, -600), (-560, 1240, 600), 3.4)
    d, p_, q = above(c, back), above(c, pane), body(c, 4)
    frame_ = np.maximum(np.maximum(d + 2, -p_), np.minimum(-d - 14, p_ - 14))
    slat = np.abs(((c.x - 0.5 * np.abs(c.z)) / 62) % 1 - 0.5) * 62 - 13
    black = both(np.minimum(both(q, -q - 14, 1) + np.where(frame_ < 0, 0, 99), both(q + 6 + 14 * (((c.x - 0.5 * np.abs(c.z)) / 62) % 1), -q - 34, 1) + np.where(slat < 0, 0, 99)), np.maximum(d + 2, -p_), 1)
    add("gloss", skin(c, black, 40000))
    # what you can make out of the engine under the glass
    b = Block((-1620, 640, -420), (-760, 900, 420), 7)
    az = np.abs(b.z)
    cover = both(both(b.y - 850 + 0.10 * (-760 - b.x), az - 300, 40), np.abs(b.x + 1180) - 380, 40)
    ribs = 9 * (np.abs((b.x / 70) % 1 - 0.5) < 0.2) * (az > 90) * (az < 250)
    add("dash", skin(b, cover + ribs, 5000))
    holes = lambda q: np.minimum(np.minimum(look(q, glass_), above(q, screen)), above(q, back) + np.where(q.x > -560, 200, 0))
    cabin(add, body, holes, **ROOM, hip=(-90, 255, -355), wheel=(430, 660, -355), dash=(620, 730), wide=840, tall=530, view=(420, 1090), top=1250, stick=False)
    # wipers
    for z0 in (40, 560):
        spots = [np.array([x, 0, z]) for x, z in ((1268, z0 - 10), (1262, z0 - 260), (1236, z0 - 500))]
        for s in spots:
            line_x = np.linspace(s[1] + 760, 960, 200)
            v = body(type("P", (), {"x": np.full(200, s[0] - 0.00016 * s[2] ** 2, np.float32), "y": line_x.astype(np.float32), "z": np.full(200, s[2], np.float32)}))
            s[0] -= 0.00016 * s[2] ** 2
            s[1] = float(np.interp(0, v, line_x)) + 8
        for a, c in zip(spots[:-1], spots[1:]):
            b = Block(np.minimum(a, c) - 16, np.maximum(a, c) + 16, 3)
            add("trim", skin(b, rod(b.x, b.y, b.z, a, c, 7, 6, flat=False), 600))

    # ---- nose ----
    b = Block((1660, 150, -970), (2360, 760, 970), 4.6)
    f = shell(b, 26)
    f = both(f, np.where(b.y > 540, -above(b, lid), -9) + GAP / 2, 4)
    f = both(f, -bumper(b) + GAP / 2, 4)
    hem = 182 + 30 * ramp(420, 300, np.abs(b.z))
    f = both(f, hem - b.y, 4)
    f = cut(f, np.maximum(look(b, f_open), 480 - np.abs(b.z)), 6)
    f = cut(f, openings(b), 7)
    f = cut(f, lights(b), 5)
    add("paint", skin(b, f, 60000, shape=body))
    # the wide middle grille: a black frame, two bars and mesh behind
    b = Block((1980, 200, 0), (2340, 470, 540), 3.0)
    d, q = face(b, grille), body(b)
    add("gloss", pair(skin(b, both(both(q + 2, -q - 60, 1), np.maximum(-d - 8, d - 1), 3), 9000)))
    bars = both(np.minimum(np.abs(b.y - 392 - 0.05 * b.z) - 6, np.abs(b.y - 268 + 0.02 * b.z) - 6), np.maximum(q + 14, -q - 60), 4)
    add("gloss", pair(skin(b, both(bars, d - 1, 1), 7000)))
    add("trim", pair(skin(b, both(both(comb(b.z, b.y, 36.0, 2.4), np.abs(q + 46) - 8, 1.5), d - 3, 1), 26000)))
    b = Block((1900, 195, 0), (2340, 475, 545), 5)
    d, q = face(b, grille), body(b)
    add("dark", pair(skin(b, both(np.abs(q + 82) - 6, d - 6, 1), 1800)))
    # the corner intakes, each with a blade across it that sticks out at the inner end
    b = Block((1760, 230, 470), (2290, 495, 950), 3.0)
    d, q = np.maximum(face(b, intake), 1846 - b.x), body(b)
    add("gloss", pair(skin(b, both(both(q + 3, -q - 60, 1), np.maximum(-d - 8, d - 1), 3), 9000)))
    add("trim", pair(skin(b, both(both(comb(b.z, b.y, 34.0, 2.2), np.abs(q + 50) - 8, 1.5), d - 3, 1), 24000)))
    y_ = 382 + 0.12 * (b.z - 500)
    wing_ = both(both(np.abs(b.y - y_) - 13 * ramp(900, 640, b.z) - 4, np.maximum(q - 6 * ramp(620, 520, b.z), -q - 54), 5), np.maximum(488 - b.z - 0.4 * (b.y - y_), b.z - 905), 4)
    add("gloss", pair(skin(b, both(wing_, d - 60 * ramp(600, 540, b.z), 2), 7000)))
    b = Block((1700, 225, 460), (2290, 500, 960), 5)
    d, q = face(b, intake), body(b)
    add("dark", pair(skin(b, both(np.abs(q + 84) - 6, d - 6, 1), 1800)))
    # headlights: a dark bowl, a row of lenses, a slim light line along the front edge and a clear cover
    b = Block((1540, 535, 400), (2140, 800, 965), 3.4)
    d, q = lights(b), body(b)
    add("gloss", pair(skin(b, both(np.minimum(both(np.abs(q + 62) - 4, d - 5, 1), both(both(q + 5, -q - 64, 1), np.maximum(-d - 4, d - 5), 1)), d - 4, 1), 9000)))
    add("lens", pair(skin(b, both(both(np.abs(b.z - 868 + 0.86 * (b.x - 1800)) - 5, np.maximum(q + 14, -q - 32), 3), d + 10, 2), 3000)))
    add("amber", pair(skin(b, both(both(np.abs(d + 14) - 5, np.maximum(q + 14, -q - 30), 3), b.x - 1720, 2), 1500)))
    for x, z in ((1800, 790), (1880, 694), (1960, 606)):
        c = Block((x - 50, 540, z - 50), (x + 50, 790, z + 50), 2.6)
        q_, far = body(c), np.hypot(c.x - x, (c.z - z))
        bowl = q_ + 30 + 20 * (1 - np.clip(far / 30, 0, 1) ** 2)
        add("chrome", pair(skin(c, both(both(np.maximum(bowl, -bowl - 5), far - 31, 2), above(c, lamp) + 8, 1), 2200)))
        add("lens", pair(skin(c, both(both(far - 15, np.maximum(q_ + 28 + 0.014 * far ** 2, -q_ - 54), 3), above(c, lamp) + 8, 1), 1400)))
    q = body(b, 2)
    add("cover", pair(skin(b, both(both(q, -q - 7, 1), d + 1, 1), 9000, shape=lambda p: body(p, 2))))
    # the black tray under the nose
    b = Block((1660, 110, -1000), (2360, 235, 1000), 4.4)
    a = np.abs(b.z) / 1000
    reach = (b.x - 2306 + 400 * a ** 2) * 0.88
    level = 166 + 26 * ramp(0.42, 0.28, a)
    f = both(both(reach, np.abs(b.z) - half(b.x, np.float32(260)) + 6, 50), np.abs(b.y - level + 16) - 18, 6)
    blade = both(both(both(reach - 16, np.abs(b.z) - half(b.x, np.float32(260)) - 6, 50), np.abs(b.y - 140) - 6, 5), 1720 - b.x, 4)
    f = both(np.minimum(f, blade), 1700 - b.x, 4)
    add("gloss", skin(b, cut(f, np.maximum(look(b, f_open), 480 - np.abs(b.z)), 4), 14000))
    # a plain badge on the nose, and one plate
    v = np.linspace(480, 640, 200, dtype=np.float32)
    y0 = float(np.interp(0, body(type("P", (), {"x": np.full(200, 2150, np.float32), "y": v, "z": np.zeros(200, np.float32)})), v))
    tilt = 1.10
    c_, s_ = np.cos(tilt), np.sin(tilt)
    turn = lambda v: np.column_stack([v[:, 0] * c_ - v[:, 1] * s_, v[:, 0] * s_ + v[:, 1] * c_, v[:, 2]])
    for name, profile in (("gloss", [(0, 3.4), (27, 3), (28, -8)]), ("chrome", [(27, 2), (28, 4), (34, 3), (37, -10)])):
        badge = spin(profile, axis=0, sides=64)
        add(name, {"pos": turn(badge["pos"]) + [2150, y0 + 1, 0], "nor": turn(badge["nor"]), "tri": badge["tri"]})
    tag(add, 2306, 332, 1)

    # ---- tail ----
    b = Block((-2180, 725, 350), (-1700, 890, 930), 3.0)
    q, d = body(b), rear_lights(b)
    # two hooks of red light in each lamp, over a dark bowl
    def hook(z0, z1):
        low_ = both(np.abs(b.y - 768 - 0.004 * (b.z - z0)) - 12, np.maximum(z0 - b.z, b.z - z1 + 34), 3)
        up = both(np.abs(b.z - z1 + 0.9 * np.abs(b.y - 806)) - 15, np.abs(b.y - 806) - 46, 3)
        mid = both(np.abs(b.y - 802) - 9, np.maximum(z0 + 30 - b.z, b.z - z1 + 26), 3)
        return np.minimum(np.minimum(low_, up), mid)
    hooks = np.minimum(hook(415, 625), hook(622, 838))
    add("red", pair(skin(b, both(both(hooks, np.maximum(q + 9, -q - 26), 3), d + 6, 1), 14000)))
    add("gloss", pair(skin(b, np.minimum(both(np.abs(q + 32) - 4, d - 4, 1), both(both(q + 3, -q - 34, 1), np.maximum(-d - 7, d - 3), 2)), 7000)))
    add("cover", pair(skin(b, both(both(q + 2, -q - 7, 1), d + 1, 1), 6000)))
    # bumper, with the pocket for the plate
    b = Block((-2200, 215, -960), (-1560, 1000, 960), 4.8)
    hollow_ = 18 * ramp(4, -14, face(b, recess)) * ramp(-1900, -2000, b.x)
    f = body(b) + hollow_
    f = both(f, -f - 28, 1)
    f = both(f, np.where(b.y > 830, -above(b, hatch), -9) + GAP / 2, 4)
    f = both(f, np.abs(b.z) - 430 - 60 * ramp(-1950, -2050, b.x), 1)
    f = cut(f, np.minimum(rear_lights(b), vents(b)), 4)
    f = both(f, HEM(np.abs(b.z)).astype(np.float32) - b.y, 5)
    f = cut(f, np.maximum(both(np.abs(b.y - 893) - 11, np.abs(b.z) - 296, 8), np.maximum(-body(b) - 14, b.x + 1950)), 3)
    add("paint", skin(b, f, 40000))
    add("red", skin(c := Block((-2190, 870, -310), (-2020, 916, 310), 3.0), both(both(np.abs(c.y - 893) - 9, np.abs(c.z) - 292, 8), np.maximum(body(c) + 4, -body(c) - 16), 2), 3000))
    tag(add, -2134, 700, -1)
    # vents under the lights
    b = Block((-2130, 525, 650), (-1880, 725, 880), 2.8)
    d, q = vents(b), body(b)
    add("trim", pair(skin(b, both(both(comb(b.z + 0.3 * b.y, b.y, 32.0, 2.4), np.abs(q + 26) - 8, 1.5), d - 3, 1), 14000)))
    add("trim", pair(skin(b, both(both(q + 8, -q - 44, 1), np.maximum(-d - 3, d - 6), 2), 4000)))
    b = Block((-2140, 520, 640), (-1860, 730, 890), 5)
    add("dark", pair(skin(b, both(np.abs(body(b) + 56) - 6, vents(b) - 6, 1), 1500)))
    # the wing: two raised blades that drop to the lid in the middle and to the shoulders at the ends
    b = Block((-2140, 850, 240), (-1600, 1060, 860), 3.4)
    a = b.z / 1000
    way = b.x + 2106 - 190 * a ** 2 - 100 * a ** 8
    base = deck(b.x, b.z)
    up = 70 * ramp(300, 400, b.z) * ramp(842, 770, b.z)
    chord = 190 + 60 * ramp(620, 820, b.z)
    rise = up * (0.55 + 0.45 * ramp(chord, 20, way)) + 10
    f = both(both(np.abs(b.y - base - rise) - 11, np.maximum(-way, way - chord), 8), np.maximum(262 - b.z, b.z - 826), 8)
    add("wing", pair(skin(b, f, 16000)))
    # the black part under the bumper: a tray with fins and a flat center
    b = Block((-2200, 150, -930), (-1740, 556, 930), 4.6)
    q = body(b, 8)
    az = np.abs(b.z)
    skirt = both(both(q, -q - 22, 1), np.maximum(b.y - HEM(az).astype(np.float32) + 3, 204 + 30 * ramp(520, 640, az) - b.y), 4)
    # openings for the pipes
    pipes = both(np.abs(az - 735) - 116, np.abs(b.y - 330) - 60, 26)
    skirt = cut(skirt, np.maximum(pipes, b.x + 1850), 6)
    crease = both(np.abs(b.y - 432 + 0.05 * az) - 5, np.maximum(q - 10, -q - 20), 4)
    skirt = np.minimum(skirt, both(crease, az - 850, 3))
    fins = both(both(np.minimum(np.abs(az - 150) - 5, np.minimum(np.abs(az - 330) - 5, np.abs(az - 540) - 5)), np.maximum(q - 4 + 0.30 * np.clip(250 - b.y, 0, None), -q - 190), 3), np.maximum(b.y - 330, 178 - b.y), 4)
    tray = both(np.abs(b.y - 190 - 0.22 * (-1740 - b.x)) - 6, np.maximum(q + 10, az - 640), 5)
    add("gloss", skin(b, cut(np.minimum(np.minimum(skirt, fins), tray), np.maximum(look(b, r_open), 480 - az), 4), 34000))
    b = Block((-2100, 200, -870), (-1760, 520, 870), 6)
    q = body(b, 130)
    add("dark", skin(b, both(both(q, -q - 10, 1), np.abs(b.z) - 850, 1), 2500))
    # four square pipes
    for z in (682, 788):
        b = Block((-2130, 270, z - 60), (-1880, 392, z + 60), 2.6)
        end = -2016 + 0.42 * (z - 682)
        r_ = np.maximum(np.abs(b.y - 330), np.abs(b.z - z))
        box = both(np.abs(b.y - 330) - 43, np.abs(b.z - z) - 45, 16)
        add("frame", pair(skin(b, both(both(box, -box - 4, 1), np.maximum(end - b.x + 0.12 * (b.y - 330), b.x + 1890), 2), 6000)))
        add("dark", pair(skin(b, both(box + 3, np.abs(b.x + 1960) - 5, 1), 600)))

    # ---- small things ----
    mirror(add, (716, 920, 898), size=(62, 54, 104), foot=(84, -112, -124), color="gloss", light="amber")
    b = Block((-1900, 130, 0), (1900, 300, 860), 14)
    f = both(both(np.abs(b.x) - 1880, b.z - 620, 40), np.abs(b.y - 195) - 40, 24)
    f = np.minimum(f, np.minimum(np.hypot(b.x - AXLE, b.y - 305) - 48, np.hypot(b.x + AXLE, b.y - 305) - 48) + np.where(b.z > 700, 99, 0))
    f = both(f, -1750 - b.x, 4)
    add("dark", pair(skin(b, f, 4000)))

    done = {k: glue(*v) for k, v in parts.items() if v}
    rubber = tire(305, 30, 20)
    small = {**rubber, "pos": rubber["pos"] * FRONT}
    done["wheels"] = glue(pair(moved(small, (AXLE, HUB_F, TRACK))), pair(moved(rubber, (-AXLE, HUB, TRACK))))
    light(done, shadow=f"{out}/c8-shade.png")
    del done["wheels"]
    write(f"{out}/c8.glb", done)

    front = 126
    disc, cal = brake(350, front - 74)
    spokes = twin(20, front, n=5, spread=0.165, bar=14.5, dish=44, hub=66, turn=np.pi / 2)
    write(f"{out}/c8-wheel.glb", light({"tire": rubber, "rim": glue(spokes, barrel(20, 11, front)), "disc": disc, "caliper": cal}, ground=-2000))


if __name__ == "__main__":
    c8(sys.argv[1] if len(sys.argv) > 1 else ".")
