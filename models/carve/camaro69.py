# a 1969 chevrolet camaro. x runs toward the front with zero halfway between the axles, y up from the ground, z out to the right. millimetres
import sys

import numpy as np

from challenger import line
from bits import tag
from inside import cabin, hollow
from mesh import brick, glue, light, moved, pair, skin, spin, write
from solid import Block, Sheet, both, curve, cut, join, ramp, rod, rounded
from wheels import brake, five, tire

AXLE = 1371.5
HUB = 322.0
TRACK = 757.0
GAP = 3.0

# ---- the shape of the body, all read off the photos ----
WIDE = line((2260, 880), (1800, 924), (1371, 938), (600, 926), (-200, 916), (-800, 926), (-1371, 940), (-2000, 924), (-2470, 872), soft=160)
SIDE = line((240, -120), (285, -92), (345, -66), (500, -22), (640, 0), (720, 2), (800, 0), (1200, -30), soft=50)
CREASE = line((2260, 735), (1800, 770), (1371, 782), (600, 770), (-300, 752), (-750, 752), (-1100, 800), (-1500, 806), (-2470, 760), soft=160)
DECK = line((2320, 700), (2260, 752), (2210, 788), (2090, 846), (1872, 900), (1600, 938), (1212, 965), (669, 990), (400, 978), (-200, 950), (-650, 950), (-1038, 984), (-1736, 990), (-2200, 962), (-2400, 905), (-2500, 860), soft=40)
NOSE = line((950, 2060), (880, 2140), (820, 2214), (775, 2248), (735, 2255), (600, 2238), (500, 2206), (420, 2160), (300, 2060), soft=14)
TAIL = line((1010, -2340), (930, -2388), (846, -2410), (730, -2440), (600, -2444), (500, -2408), (400, -2300), (300, -2160), soft=18)
ROOF = line((840, 890), (690, 972), (480, 1118), (276, 1246), (120, 1278), (-150, 1296), (-450, 1301), (-700, 1290), (-960, 1238), (-1230, 1152), (-1550, 1032), (-1720, 965), (-1880, 910), soft=40)


def half(x, y):
    up = np.clip(y - CREASE(x), -60, None)
    return WIDE(x) + SIDE(y) - 0.42 * (np.sqrt(up ** 2 + 400) + up) / 2 - 0.0004 * np.clip(up, 0, None) ** 2


def deck(x, z):
    a = np.abs(z)
    front = ramp(500, 900, x)
    # a soft ridge runs down the middle of the hood
    return DECK(x) - (26 * front + 12) * (a / 800) ** 2 + front * (12 * ramp(330, 0, a) + 6 * ramp(60, 0, a))


# the front comes to a slight point in the middle
def point(z):
    return 0.055 * (np.sqrt(z ** 2 + 900) - 30) + 0.00003 * z ** 2


def low(b, inset=0.0):
    f = both(np.abs(b.z) - half(b.x, b.y), b.y - deck(b.x, b.z), 110)
    f = both(f, b.x - NOSE(b.y) + point(b.z), 70)
    f = both(f, TAIL(b.y) + 0.00008 * b.z ** 2 - b.x, 110)
    return f + inset


def top(b, inset=0.0):
    x = b.x + 120 * (b.z / 700) ** 2 * ramp(-100, 500, b.x) - 60 * (b.z / 700) ** 2 * ramp(-700, -1300, b.x)
    lean = 1 / np.sqrt(1 + ((ROOF(x + 5) - ROOF(x - 5)) / 10) ** 2)
    f = (b.y - ROOF(x) + 24 * (b.z / 560) ** 2 * ramp(500, 0, b.x) * ramp(-1300, -900, b.x)) * lean
    side = np.abs(b.z) - 792 + 0.60 * np.clip(b.y - 930, 0, None) + 0.00005 * np.clip(-900 - b.x, 0, None) ** 2
    f = both(f, side * 0.86, 80)
    return both(f, np.maximum(b.x - 790, -1800 - b.x), 20) + inset


# the lower edge climbs toward both ends
def hem(x):
    return 322 + 0.20 * np.clip(x - 1775, 0, None) + 0.14 * np.clip(-1785 - x, 0, None)


def body(b, inset=0.0):
    return join(low(b), top(b), 40) + inset


S = Sheet((-2600, 180), (2400, 1400), 4.0)
F = Sheet((-1000, 250), (1000, 1100), 3.0)
U = Sheet((-2600, -1000), (2400, 1000), 5.0)


def look(b, field):
    x, y = np.broadcast_arrays(b.x[:, :, 0], b.y[:, :, 0])
    return S.read(field, x, y)[:, :, None]


def face(b, field):
    return F.read(field, *np.broadcast_arrays(b.z[0], b.y[0]))[None]


def above(b, field):
    x, z = np.broadcast_arrays(b.x[:, 0, :], b.z[:, 0, :])
    return U.read(field, x, z)[:, None, :]


def shell(b, thick=20):
    f = body(b)
    return both(f, -f - thick, 1)


DOOR = rounded([(470, 940), (624, 700), (590, 346), (-670, 346), (-672, 942)], [16, 160, 40, 40, 8])
GLASS = rounded([(446, 946), (140, 1220), (-300, 1244), (-690, 1226), (-1052, 992), (-660, 942)], [16, 80, 300, 90, 30, 40])
ARCH = np.array([(414 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.9, 318 + 322 * np.sin(t)) for t in np.linspace(0, np.pi, 40)])
FRONT_ARCH = np.vstack([[(AXLE + 414, 180)], ARCH + [AXLE, 0], [(AXLE - 414, 180)]])
REAR_ARCH = np.vstack([[(-AXLE + 414, 180)], ARCH * [1, 1] + [-AXLE, 0], [(-AXLE - 414, 180)]])


# where the cabin starts and ends
ROOM = {"floor": 265, "belt": 930, "front": 600, "back": -1140, "back_top": -1540, "wall": 85}


def camaro69(out):
    names = ("paint", "roof", "stripe", "gloss", "trim", "glass", "dark", "chrome", "red", "amber", "lens", "plate", "frame")
    parts = {k: [] for k in names}
    add = lambda name, *p: parts.setdefault(name, []).extend(p)
    door, glass_, f_arch, r_arch = (S.outline(o) for o in (DOOR, GLASS, FRONT_ARCH, REAR_ARCH))
    lid = U.outline(rounded([(2070, -640), (2095, 0), (2070, 640), (1300, 716), (720, 716), (640, 640), (700, 0), (640, -640), (720, -716), (1300, -716)], [40, 900, 40, 300, 60, 60, 900, 60, 60, 300]))
    trunk = U.outline(rounded([(-1760, -640), (-1790, 0), (-1760, 640), (-2300, 690), (-2520, 690), (-2520, -690), (-2300, -690)], [60, 900, 60, 200, 4, 4, 200]))
    screen = U.outline(rounded([(640, -650), (715, 0), (640, 650), (190, 520), (226, 0), (190, -520)], [60, 900, 60, 60, 900, 60]))
    back_glass = U.outline(rounded([(-960, -500), (-935, 0), (-960, 500), (-1560, 640), (-1640, 0), (-1560, -640)], [70, 900, 70, 80, 900, 80]))

    # ---- sides ----
    b = Block((-690, 335, 680), (650, 955, 950), 4.0)
    f = both(shell(b), look(b, door) + GAP, 5)
    f = cut(f, look(b, glass_), 5)
    add("paint", pair(skin(b, f, 14000, shape=body)))
    fender = S.outline(rounded([(474, 1000), (474, 938), (629, 700), (594, 340), (594, 250), (2300, 250), (2300, 1000)], [4, 16, 160, 40, 4, 4, 4]))
    front_edge = 2150
    b = Block((465, 250, 520), (front_edge, 1010, 950), 4.5)
    f = both(shell(b), look(b, fender) + GAP / 2, 4)
    f = cut(f, np.maximum(above(b, lid) - GAP, 800 - b.y), 5)
    f = cut(f, np.maximum(above(b, screen) - 10, 930 - b.y), 4)
    f = cut(f, look(b, f_arch), 5)
    f = both(f, np.where(np.abs(b.x - AXLE) > 370, hem(b.x) - b.y, -9), 2)
    add("paint", pair(skin(b, f, 16000, shape=body)))
    quarter = S.outline(rounded([(-676, 944), (-674, 250), (-2370, 250), (-2370, 1300), (-900, 1300), (-1052, 992)], [8, 4, 4, 4, 4, 30]))
    b = Block((-2375, 250, 0), (-660, 1240, 950), 4.8)
    f = both(shell(b), look(b, quarter) + GAP / 2, 4)
    f = cut(f, look(b, glass_), 6)
    f = cut(f, np.maximum(above(b, trunk) - GAP, 880 - b.y), 5)
    f = cut(f, np.maximum(above(b, back_glass), 940 - b.y), 6)
    f = cut(f, look(b, r_arch), 5)
    f = both(f, np.where(np.abs(b.x + AXLE) > 370, hem(b.x) - b.y, -9), 2)
    add("paint", pair(skin(b, f, 22000, shape=body)))
    # sills with a bright strip
    b = Block((-970, 268, 700), (970, 350, 930), 4)
    f = both(body(b, 4), np.maximum(np.maximum(b.y - 342, 280 - b.y), np.maximum(np.abs(b.x) - 962, 740 - b.z)), 5)
    add("paint", pair(skin(b, f, 2500)))
    b = Block((-970, 308, 780), (970, 342, 930), 3)
    f = both(both(body(b, -5), np.abs(b.y - 325) - 9, 6), np.maximum(-body(b, -5) - 12, np.abs(b.x) - 962), 2)
    add("chrome", pair(skin(b, f, 3500)))
    # bright lips on the wheel openings
    for x, d_ in ((AXLE, f_arch), (-AXLE, r_arch)):
        b = Block((x - 440, 315, 840), (x + 440, 662, 960), 3.2)
        f = both(both(body(b, -4), np.maximum(-body(b, -4) - 14, 322 - b.y), 1), np.abs(look(b, d_) - 6) - 7, 5)
        add("chrome", pair(skin(b, f, 5000)))
    # windows
    b = Block((-1075, 930, 540), (470, 1260, 860), 3.4)
    d = look(b, glass_)
    f = body(b, 8)
    add("glass", pair(skin(b, both(both(f, -f - 16, 1), d - 6, 1), 6000, shape=lambda q: body(q, 8))))
    f = body(b, -2)
    ring = np.maximum(d - 7, -d - 6)
    post = both(np.abs(b.x + 655 - 0.03 * (b.y - 940)) - 9, d, 1)
    add("chrome", pair(skin(b, both(both(f, -f - 14, 1), np.minimum(ring, post), 4), 14000)))
    # dark behind every gap
    b = Block((-2380, 260, 0), (2160, 1290, 920), 18)
    f = body(b, 40)
    f = cut(f, np.maximum(np.minimum(np.hypot(b.x - AXLE, (b.y - HUB)), np.hypot(b.x + AXLE, b.y - HUB)) - 420, 520 - b.z), 10)
    f = cut(f, np.maximum(2050 - b.x, np.abs(b.y - 670) - 130), 5)
    f = both(f, hem(b.x) - 34 - b.y, 10)
    f = hollow(f, b, body, **ROOM)
    add("dark", pair(skin(b, f, 8000)))

    # ---- hood, roof, trunk ----
    b = Block((625, 780, -735), (2110, 1040, 735), 5.0)
    f = both(shell(b), np.maximum(above(b, lid) + GAP / 2, 790 - b.y), 4)
    f = cut(f, above(b, screen) - 8, 4)
    add("paint", skin(b, f, 20000, shape=body))
    b = Block((-1080, 960, -720), (420, 1315, 720), 5.0)
    f = shell(b)
    f = cut(f, above(b, screen), 7)
    f = cut(f, above(b, back_glass), 7)
    f = cut(f, look(b, glass_), 6)
    f = both(f, np.maximum(-look(b, quarter) + GAP / 2, 1186 - 230 * ramp(-560, -620, b.x) - b.y), 3)
    add("roof", skin(b, f, 16000, shape=body))
    b = Block((130, 925, 480), (720, 1260, 850), 4.0)
    f = shell(b)
    f = cut(f, above(b, screen), 7)
    f = cut(f, look(b, glass_), 6)
    f = both(f, b.y - 1186 + GAP / 2, 2)
    f = both(f, np.maximum(-look(b, door) + GAP, look(b, fender) * -1 + GAP / 2), 3)
    add("paint", pair(skin(b, f, 5000, shape=body)))
    for o, lo, hi in ((screen, (170, 900, -700), (740, 1290, 700)), (back_glass, (-1665, 920, -680), (-910, 1280, 680))):
        b = Block(lo, hi, 4.6)
        d = above(b, o)
        f = body(b, 9)
        add("glass", skin(b, both(both(f, -f - 14, 1), d - 5, 1), 5000, shape=lambda q: body(q, 9)))
        f = body(b, -3)
        add("chrome", skin(b, both(both(f, -f - 16, 1), np.maximum(d - 8, -d - 9), 5), 9000))
    holes = lambda q: np.minimum(np.minimum(look(q, glass_), above(q, screen)), above(q, back_glass) + np.where(q.x > -880, 200, 0))
    cabin(add, body, holes, **ROOM, hip=(-330, 455, 345), rear=(-930, 470, 1080, 440), wheel=(170, 800, -345), dash=(340, 890), wide=900, old=True, seat_wide=500, tall=540, head=False, view=(310, 1178), top=1310)
    # a thin antenna on the right fender
    add("chrome", spin([(0, 800), (2.4, 799), (1.6, 790), (2.2, 40), (9, 22), (13, 4), (15, -8)], axis=1, at=(735, float(deck(np.array(735.0), 700.0)) - 14, 700), sides=16))
    # wipers and the vents in front of the glass
    for z0 in (60, 560):
        spots = [np.array([x, 0, z]) for x, z in ((668, z0 - 20), (640, z0 - 230), (612, z0 - 440))]
        for p in spots:
            p[1] = ROOF(p[0] + 120 * (p[2] / 700) ** 2) + 10
        for a, c in zip(spots[:-1], spots[1:]):
            b = Block(np.minimum(a, c) - 14, np.maximum(a, c) + 14, 3)
            add("chrome", skin(b, rod(b.x, b.y, b.z, a, c, 5, 4.5, flat=False), 600))
    b = Block((-2420, 860, -700), (-1740, 1010, 700), 5)
    f = both(shell(b), np.maximum(above(b, trunk) + GAP / 2, 890 - b.y), 4)
    add("paint", skin(b, f, 9000, shape=body))
    # lip spoiler that stands on the trunk and the corners
    b = Block((-2480, 880, 0), (-1980, 1010, 880), 4)
    w = half(b.x, np.minimum(b.y, 900)) - 6
    rise = 986 - 0.00001 * b.z ** 2 - 26 * ramp(700, 880, b.z)
    f = both(both(b.y - rise, -2452 + 0.00008 * b.z ** 2 - 0.35 * (b.y - 986) - b.x, 12), b.z - w, 40)
    f = both(f, np.maximum(b.x + 2060 + 1.1 * (b.y - 986) - 0, np.where(b.x < -2395, 906 - b.y, -9)), 8)
    f = both(f, (rise - 26 - 0.18 * np.clip(b.x + 2452, 0, None) - b.y), 6)
    add("paint", pair(skin(b, f, 8000)))
    # two stripes over the hood and the trunk
    b = Block((640, 780, 90), (2110, 1040, 420), 4)
    f = body(b, -1.0)
    f = both(both(f, -f - 9, 1), np.maximum(np.maximum(above(b, lid) + 5, 792 - b.y), np.maximum(96 - b.z, b.z - 392)), 1)
    f = cut(f, above(b, screen) - 12, 1)
    add("stripe", pair(skin(b, f, 9000, shape=lambda q: body(q, -1.0))))
    b = Block((-2110, 900, 90), (-1740, 1010, 420), 4)
    f = body(b, -1.0)
    f = both(both(f, -f - 9, 1), np.maximum(above(b, trunk) + 5, np.maximum(96 - b.z, b.z - 392)), 1)
    add("stripe", pair(skin(b, f, 3000, shape=lambda q: body(q, -1.0))))
    b = Block((-2480, 890, 90), (-2030, 1000, 420), 4)
    rise = 987 - 0.00001 * b.z ** 2
    f = both(both(b.y - rise, rise - 4 - b.y, 0), np.maximum(np.maximum(96 - b.z, b.z - 392), np.maximum(-2440 - b.x, b.x + 2066)), 1)
    add("stripe", pair(skin(b, f, 1200)))

    # ---- nose ----
    mouth = F.outline(rounded([(-846, 762), (0, 772), (846, 762), (850, 620), (800, 566), (0, 558), (-800, 566), (-850, 620)], [34, 900, 34, 60, 50, 900, 50, 60]))
    b = Block((1900, 320, -900), (2270, 930, 900), 4.8)
    f = shell(b, 24)
    f = both(f, np.maximum(front_edge + GAP / 2 - b.x - 9999 * (np.abs(b.z) < 660), np.where(np.abs(b.z) < 720, above(b, lid) * -1 + GAP / 2, -9)), 4)
    f = both(f, np.maximum(hem(b.x) - b.y, 2000 - b.x), 4)
    f = cut(f, np.maximum(face(b, mouth), 2030 - b.x), 12)
    add("paint", skin(b, f, 26000, shape=body))
    # the painted walls inside the opening
    b = Block((2040, 545, -870), (2262, 785, 870), 4.5)
    d = face(b, mouth)
    deep = NOSE(b.y) - point(b.z)
    f = both(np.maximum(-d - 4, d - 9), np.maximum(b.x - deep + 8, deep - 150 - b.x), 3)
    add("paint", skin(b, f, 9000))
    b = Block((2030, 545, -870), (2160, 785, 870), 5)
    f = both(np.abs(b.x - 2255 + point(b.z) + 142) - 6, d := face(b, mouth) - 6, 1)
    f = both(f, 690 - np.abs(b.z), 1)
    add("paint", skin(b, f, 2500))
    # egg crate grille, pointed in the middle
    net = F.outline(rounded([(-700, 748), (0, 760), (700, 748), (640, 590), (0, 570), (-640, 590)], [20, 900, 20, 30, 900, 30]))
    b = Block((2090, 560, -710), (2240, 770, 710), 3.2)
    at = 2255 - point(b.z) * 1.6 - 74
    level = b.y + 0.010 * np.abs(b.z)
    bars = np.minimum(np.abs((level / 23) % 1 - 0.5) * 23 - 2.6, np.abs((b.z / 62) % 1 - 0.5) * 62 - 2.4 + 3 * ramp(at - 6, at, b.x))
    f = both(both(bars, np.abs(b.x - at + 12) - 14, 1), face(b, net), 1)
    add("trim", skin(b, f, 34000))
    b = Block((2060, 560, -710), (2200, 770, 710), 5)
    add("dark", skin(b, both(np.abs(b.x - 2255 + point(b.z) * 1.6 + 112) - 6, face(b, net) - 2, 1), 1500))
    b = Block((2100, 555, -715), (2240, 775, 715), 3.2)
    at = 2255 - point(b.z) * 1.6 - 70
    d = face(b, net)
    add("chrome", skin(b, both(np.maximum(d - 4, -d - 5), np.abs(b.x - at) - 8, 4), 7000))
    # round headlights with bright rings
    for s in (1, -1):
        at = (2255 - float(point(np.array(576.0))) - 46, 672, s * 576)
        add("chrome", moved(spin([(92, -4), (95, 9), (101, 14), (108, 11), (113, 0), (114, -60)], axis=0, sides=96), at))
        # a silver bowl with a bulb in it, behind ribbed glass
        add("chrome", moved(spin([(0, -52), (20, -50), (48, -40), (72, -24), (90, -8)], axis=0, sides=72, crisp=0.7), at))
        add("lens", moved(spin([(0, -20), (9, -22), (15, -30), (17, -50)], axis=0, sides=32, crisp=0.7), at))
        add("beam", moved(spin([(0, 16), (24, 15), (48, 10.5), (70, 4), (88, -5), (93, -8)], axis=0, sides=72, crisp=0.8), at))
    # bumper: a slim chrome blade that wraps the corners
    b = Block((1960, 455, 0), (2350, 580, 930), 4)
    lead = 2300 - point(b.z) - 0.0016 * (b.y - 515) ** 2
    f = both(both(b.x - lead, b.z - 896, 170), np.maximum(np.abs(b.y - 515) - 41, -9), 16)
    f = both(f, -both(b.x - lead + 16, b.z - 880, 160), 3)
    f = both(f, 2000 - b.x, 8)
    add("chrome", pair(skin(b, f, 12000)))
    # parking lights below it
    for s in (1, -1):
        x = float(NOSE(np.array(440.0))) - 18
        at = (x, 436, s * 305)
        add("paint", moved(spin([(54, 6), (58, 14), (64, 12), (68, 0), (70, -60)], axis=0, sides=64), at))
        add("lens", moved(spin([(0, 13), (30, 11), (50, 5), (55, 0)], axis=0, sides=48), at))
    tag(add, 2206, 410, 1)
    # side markers
    b = Block((1960, 595, 800), (2110, 660, 960), 2.8)
    f = body(b, -3)
    add("amber", pair(skin(b, both(both(f, -f - 8, 1), both(np.abs(b.y - 626) - 14, np.abs(b.x - 2030) - 48, 6), 2), 1200)))
    b = Block((-2340, 595, 780), (-2210, 660, 960), 2.8)
    f = body(b, -3)
    add("red", pair(skin(b, both(both(f, -f - 8, 1), both(np.abs(b.y - 626) - 14, np.abs(b.x + 2275) - 44, 6), 2), 1200)))

    # ---- tail ----
    b = Block((-2460, 330, -900), (-2200, 960, 900), 4.8)
    f = shell(b, 24)
    f = both(f, b.y - 930, 1)
    f = both(f, np.maximum(b.x + 2370 + GAP / 2, hem(b.x) - b.y), 4)
    for s in (1, -1):
        o = F.outline(rounded([(s * 272, 748), (s * 796, 748), (s * 806, 664), (s * 272, 664)][::s], 14))
        f = cut(f, np.maximum(face(b, o), -body(b) - 16), 4)
        c = Block((-2460, 650, min(s * 262, s * 816)), (-2240, 762, max(s * 262, s * 816)), 2.8)
        q, d = body(c, 6), face(c, o)
        third = np.minimum(np.abs(np.abs(c.z) - 446), np.abs(np.abs(c.z) - 620))
        add("red", skin(c, both(both(q, -q - 12, 1), np.maximum(d + 2, 3 - third), 2), 6000))
        q = body(c, -3)
        add("chrome", skin(c, both(both(q, -q - 14, 1), np.minimum(np.maximum(d - 5, -d - 3), np.maximum(third - 2.6, d)), 3), 7000))
        q = body(c, 4)
        add("frame", skin(c, both(both(q, -q - 8, 1), both(np.abs(np.abs(c.z) - 533) - 32, np.abs(c.y - 706) - 17, 5), 2), 900))
    add("paint", skin(b, f, 18000, shape=body))
    b = Block((-2540, 545, 0), (-2180, 668, 930), 4)
    lead = -2492 + 0.00008 * b.z ** 2 + 0.0014 * (b.y - 607) ** 2
    f = both(both(lead - b.x, b.z - 900, 150), np.abs(b.y - 607) - 43, 18)
    f = both(f, -both(lead + 16 - b.x, b.z - 884, 140), 3)
    f = both(f, b.x + 2230, 8)
    add("chrome", pair(skin(b, f, 11000)))
    b = Block((-2540, 425, 225), (-2380, 625, 285), 3)
    f = rod(b.x, b.y, b.z, (-2502, 596, 255), (-2440, 452, 255), 17, 15, flat=False)
    add("chrome", pair(skin(b, f, 1500)))
    tag(add, float(TAIL(np.array(480.0))) - 10, 480, -1)
    for s in (1, -1):
        add("chrome", moved({**(p := spin([(24, -90), (25, -8), (29, 0), (31, -4), (31, -160)], axis=0, sides=40)), "pos": p["pos"] * [-1, 1, 1], "nor": p["nor"] * [-1, 1, 1], "tri": p["tri"][:, ::-1]}, (-2250, 336, s * 560)))

    # ---- small things ----
    # four slanted slots ahead of each back wheel
    for i in range(4):
        x0, x1, y0, y1 = -872 - i * 36, -824 - i * 36, 606 - i * 0, 424
        b = Block((x0 - 80, 410, 860), (x1 + 80, 622, 960), 2.8)
        q = body(b, -2)
        slant = np.abs(b.x - (x0 + x1) / 2 + 34 + 0.38 * (b.y - 515)) - 8
        f = both(both(q, -q - 8, 1), np.maximum(slant, np.maximum(b.y - y0, y1 + i * 12 - b.y)), 3)
        add("trim", pair(skin(b, f, 1200)))
    b = Block((-660, 780, 830), (-430, 850, 980), 2.6)
    w = half(b.x, b.y)
    f = both(both(np.abs(b.y - 822) - 9, np.abs(b.z - w - 30) - 8, 7), np.maximum(-560 - b.x, b.x + 452), 8)
    f = np.minimum(f, both(both(np.abs(b.y - 820) - 17, np.abs(b.x + 588) - 38, 16), np.maximum(w - 3 - b.z, b.z - w - 32), 10))
    add("chrome", pair(skin(b, f, 3500)))
    b = Block((290, 930, 760), (460, 1100, 1010), 3)
    f = both(np.sqrt((b.y - 1036) ** 2 + ((b.z - 930) / 1.18) ** 2) - 56, np.abs(b.x - 372 + 0.004 * ((b.y - 1036) ** 2 + (b.z - 930) ** 2)) - 15, 14)
    f = join(f, rod(b.x, b.y, b.z, (400, 936, 790), (380, 1000, 890), 11, 9, flat=False), 10)
    add("chrome", pair(skin(b, f, 4000)))
    b = Block((350, 980, 870), (366, 1092, 990), 2.6)
    add("mirror", pair(skin(b, both(np.sqrt((b.y - 1036) ** 2 + ((b.z - 930) / 1.18) ** 2) - 48, np.abs(b.x - 357 + 0.004 * ((b.y - 1036) ** 2 + (b.z - 930) ** 2)) - 1.5, 1), 900)))
    # floor and axles
    b = Block((-2100, 190, 0), (2050, 330, 760), 14)
    f = both(both(np.abs(b.x) - 1840, b.z - 640, 40), np.abs(b.y - 268) - 44, 24)
    f = np.minimum(f, np.minimum(np.hypot(b.x - AXLE, b.y - 300) - 44, np.hypot(b.x + AXLE, b.y - 300) - 44) + np.where(b.z > 680, 99, 0))
    add("dark", pair(skin(b, f, 4000)))

    done = {k: glue(*v) for k, v in parts.items() if v}
    rubber = tire(225, 60, 15)
    done["wheels"] = glue(*[pair(moved(rubber, (x, HUB, TRACK))) for x in (AXLE, -AXLE)])
    light(done, shadow=f"{out}/camaro69-shade.png")
    del done["wheels"]
    write(f"{out}/camaro69.glb", done)
    spokes, lip = five(15, 7, 96)
    disc, cal = brake(280, 20)
    write(f"{out}/camaro69-wheel.glb", light({"tire": rubber, "rim": spokes, "lip": lip, "disc": disc, "caliper": cal}, ground=-2000))


if __name__ == "__main__":
    camaro69(sys.argv[1] if len(sys.argv) > 1 else ".")
