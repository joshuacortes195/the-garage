# a mercedes-amg g 63. x runs toward the front with zero halfway between the axles, y up from the ground, z out to the right. millimetres
import sys

import numpy as np

from bits import mirror, tag
from inside import cabin as inside, hollow
from mesh import brick, glue, light, moved, other, pair, skin, spin, write
from solid import Block, Sheet, both, cut, curve, join, ramp, rod, rounded
from wheels import barrel, brake, tire, twin

AXLE = 1445.0
GAP = 2.6


# ---- the shape of the body, one flat rule per side ----

# half the width at any height. it leans in above the crease under the windows
def half(x, y):
    lean = 0.168 * np.clip(y - 1178, 0, None)
    return 924 + 5 * ramp(797, 806, y) + 6 * ramp(1160, 1169, y) - lean - 0.02 * np.clip(700 - y, 0, None) - 0.00013 * np.clip(x - 1500, 0, None) ** 2


# the windshield leans back and bows out a little
def shield(y, z):
    return 706 - 0.546 * (y - 1310) + 26 * (1 - (z / 800) ** 2)


def nose(z):
    return 2088 - 0.00020 * z ** 2


def rear(y):
    return -2142 + 0.125 * np.clip(y - 1178, 0, None) + 5 * ramp(1160, 1169, y) * -1


# the flat tops of the fenders, and the raised hood between them
def shelf(x):
    return 1150 - 0.083 * (x - 800)


def hood(x, z):
    a = np.abs(z)
    center = 16 * ramp(560, 380, a) * ramp(1960, 1700, x)
    return shelf(x) + 34 + 14 * ramp(735, 420, a) + center - 46 * ramp(1880, 2040, x) ** 2


# everything above the belt line, without the roof
def cabin(b, inset=0.0):
    f = both(np.abs(b.z) - half(b.x, b.y), b.x - shield(b.y, b.z), 90)
    f = both(f, rear(b.y) - b.x, 150)
    return both(f, b.y - 1888, 20) + inset


# below it, out to the front face
def lower(b, inset=0.0):
    f = both(np.abs(b.z) - half(b.x, b.y), b.x - nose(b.z), 120)
    f = both(f, rear(b.y) - b.x, 150)
    f = both(f, b.y - np.where(b.x > 760, shelf(b.x), 1220), 26)
    return f + inset


def body(b, inset=0.0):
    return np.minimum(np.where(b.y > 1120, cabin(b), 1e3), lower(b)) + inset


S = Sheet((-2300, 250), (2300, 2050), 4.0)


def look(b, sheet, field):
    x, y = np.broadcast_arrays(b.x[:, :, 0], b.y[:, :, 0])
    return sheet.read(field, x, y)[:, :, None]


# a piece of the side: the body's skin inside an outline, with holes where the glass goes
def panel(outline, holes=(), step=4.0, thick=18, count=15000, solid=body, z=(700, 965)):
    o = np.asarray(outline)
    b = Block((o[:, 0].min() - 8, o[:, 1].min() - 8, z[0]), (o[:, 0].max() + 8, o[:, 1].max() + 8, z[1]), step)
    f = solid(b)
    f = both(f, -f - thick, 1.0)
    f = both(f, look(b, S, S.outline(o)) + GAP, 5.0)
    for h in holes:
        f = cut(f, look(b, S, S.outline(h)), 9.0)
    return skin(b, f, count, shape=solid)


# a flat bar lying on the side, with soft edges
def bar(x0, x1, y, h, out=9, back=6, soft=4, step=2.4, count=3000):
    b = Block((x0 - 5, y - h - 5, 880), (x1 + 5, y + h + 5, 960), step)
    f = both(both(np.maximum(x0 - b.x, b.x - x1), np.abs(b.y - y) - h, 3), np.abs(b.z - half(b.x, b.y) - (out - back) / 2) - (out + back) / 2, soft)
    return skin(b, f, count)


REAR_DOOR = rounded([(-1113, 1812), (-298, 1812), (-298, 536), (-846, 536), (-1113, 985)], [70, 60, 45, 60, 60])
FRONT_DOOR = rounded([(-250, 1812), (352, 1812), (704, 1196), (704, 536), (-250, 536)], [60, 90, 120, 45, 60])
QUARTER_GLASS = rounded([(-1846, 1768), (-1200, 1768), (-1200, 1286), (-1900, 1286)], [70, 60, 80, 80])
REAR_GLASS = rounded([(-1004, 1762), (-362, 1762), (-362, 1276), (-1004, 1276)], [70, 70, 75, 75])
FRONT_GLASS = rounded([(-160, 1758), (322, 1758), (600, 1276), (-160, 1276)], [70, 85, 50, 75])
REAR_ARCH = rounded([(-1960, 380), (-1905, 640), (-1770, 886), (-1230, 902), (-1090, 720), (-925, 470), (-900, 380)], [5, 60, 130, 130, 120, 40, 5])
FRONT_ARCH = rounded([(800, 380), (840, 500), (1040, 800), (1150, 868), (1560, 868), (1740, 740), (1880, 380)], [5, 40, 130, 110, 140, 120, 5])


# where the cabin starts and ends
ROOM = {"floor": 640, "belt": 1165, "front": 690, "back": -2070, "back_top": -2070, "wall": 80}


def grown(outline, by):
    # pushes an outline outward from its middle, following its own direction
    p = np.asarray(outline)
    d = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    s = np.sign(((p - p.mean(axis=0)) * n).sum())
    return p + n * s * by


def g63(out):
    parts = {k: [] for k in ("paint", "roof", "gloss", "trim", "glass", "dark", "chrome", "red", "amber", "lamp", "tire", "rim", "disc", "caliper", "rubber", "flare", "plate", "bumper")}
    add = lambda name, *p: parts.setdefault(name, []).extend(p)

    # ---- sides ----
    rear_arch, front_arch = S.outline(REAR_ARCH), S.outline(FRONT_ARCH)
    add("paint", pair(panel(REAR_DOOR, [REAR_GLASS])), pair(panel(FRONT_DOOR, [FRONT_GLASS])))
    # the back corner, from the door to the rear, around the wheel
    quarter = np.array([(-2160, 1892), (-1117, 1892), (-1117, 975), (-850, 527), (-840, 505), (-2160, 505)])
    b = Block((-2160, 500, 470), (-830, 1896, 960), 5.0)
    f = body(b)
    f = both(f, -f - 20, 1.0)
    f = both(f, look(b, S, S.outline(quarter)) + GAP / 2, 4)
    for h in (S.outline(QUARTER_GLASS), rear_arch):
        f = cut(f, look(b, S, h), 9)
    # room for the tail light, and the edge where the back door starts
    f = cut(f, np.maximum(np.maximum(np.abs(b.y - 768) - 57, 590 - b.z), b.x + 1985), 5)
    f = cut(f, np.maximum(b.z - 592 + 0.14 * np.clip(b.y - 1178, 0, None), b.x + 2000), 4)
    add("paint", pair(skin(b, f, 18000, shape=body)))
    # the frame between and above the doors, down to the sill
    pillar = np.array([(-1113, 1892), (380, 1892), (740, 1240), (752, 1150), (752, 500), (-840, 500), (-850, 527), (-860, 545), (-1113, 985)])
    b = Block((-1120, 495, 700), (770, 1896, 960), 5.0)
    f = body(b)
    f = both(f, -f - 20, 1.0)
    f = both(f, look(b, S, S.outline(pillar)) + GAP / 2, 4)
    for h in (REAR_DOOR, FRONT_DOOR):
        f = cut(f, look(b, S, S.outline(h)) - GAP, 4)
    add("paint", pair(skin(b, f, 16000, shape=body)))
    # dark behind every gap
    b = Block((-2110, 380, 0), (2050, 1880, 940), 16)
    f = np.minimum(np.where(b.y > 1120, cabin(b, 34), 1e3), lower(b, 34))
    wells = np.minimum(np.hypot(b.x + AXLE, b.y - 440), np.hypot(b.x - AXLE, b.y - 420)) - 470
    f = cut(f, np.maximum(wells, 560 - b.z), 10)
    f = both(f, 430 - b.y, 10)
    f = hollow(f, b, body, **ROOM)
    add("dark", pair(skin(b, f, 9000)))

    # windows: tinted glass a little inside the frames, with a rubber edge
    for o in (QUARTER_GLASS, REAR_GLASS, FRONT_GLASS):
        g = np.asarray(o)
        b = Block((g[:, 0].min() - 12, g[:, 1].min() - 12, 790), (g[:, 0].max() + 12, g[:, 1].max() + 12, 935), 4)
        f = cabin(b, 9)
        d = look(b, S, S.outline(o))
        add("glass", pair(skin(b, both(both(f, -f - 22, 1), d - 6, 1), 6000, shape=lambda q: cabin(q, 9))))
        f = cabin(b, 3)
        add("rubber", pair(skin(b, both(both(f, -f - 14, 1), np.maximum(d - 5, -d - 15), 4), 2200)))
    # vent slot in the back corner
    b = Block((-2020, 1315, 800), (-1880, 1775, 930), 3)
    f = cabin(b, -3)
    f = both(both(f, -f - 12, 1), rod(b.x, b.y, b.z * 0, (-1984, 1345, 0), (-1916, 1742, 0), 11.5, flat=False), 3)
    add("trim", pair(skin(b, f, 2500)))

    # fender: from the door to the front corner, with the flat top
    b = Block((690, 480, 560), (2100, 1170, 960), 5.0)
    f = lower(b)
    f = both(f, -f - 20, 1.0)
    f = both(f, 756 + GAP / 2 - b.x, 3)
    f = both(f, 742 - b.z, 4)
    f = cut(f, look(b, S, front_arch), 9)
    f = both(f, (b.x - b.z - 1060) * 0.7 + GAP / 2, 4)
    f = both(f, np.where(b.x > 1700, 690, 480) - b.y, 4)
    add("paint", pair(skin(b, f, 9000, shape=lower)))

    # ---- front ----
    F = Sheet((-960, 600), (960, 1200), 3.0)
    face = lambda b, d: F.read(d, *np.broadcast_arrays(b.z[0], b.y[0]))[None]
    grille = F.outline(rounded([(-442, 1018), (442, 1018), (424, 770), (-424, 770)], [42, 42, 60, 60]))
    lamps = [F.outline(curve([(s * 616 + 112 * np.cos(t), 912 + 112 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 24, endpoint=False)], 90)) for s in (1, -1)]
    b = Block((1880, 684, -930), (2110, 1066, 930), 4.0)
    base = lower(b)
    f = both(base, -base - 26, 1.0)
    f = both(f, (1060 - b.x + np.abs(b.z)) * 0.7 + GAP / 2, 3)
    f = both(f, np.maximum(690 - b.y, b.y - 1052 + 30 * ramp(700, 820, np.abs(b.z))), 14)
    # each headlight sits in a shallow squarish dish
    dish = F.outline(rounded([(486, 1012), (770, 1030), (792, 800), (640, 752), (492, 778)], [36, 50, 70, 60, 40]))
    for d in (dish, dish[::-1]):
        f = cut(f, np.maximum(face(b, d) * 0.35, -base - 15), 14)
    f = cut(f, face(b, grille), 12)
    for d in lamps:
        f = cut(f, face(b, d), 6)
    # seams beside the grille panel
    f = cut(f, np.maximum(np.abs(np.abs(b.z) - 462) - 2.2, -base - 9), 1)
    add("paint", skin(b, f, 26000, shape=lower))
    # grille: a dark hole, upright chrome slats, a frame and a plain round badge
    b = Block((2000, 760, -450), (2100, 1026, 450), 4)
    add("dark", skin(b, both(both(lower(b, 46), -lower(b, 46) - 12, 1), face(b, grille) - 10, 2), 3000))
    b = Block((1990, 758, -452), (2100, 1028, 452), 3.2)
    q = lower(b, 5)
    d = face(b, grille)
    add("gloss", skin(b, both(both(q, -q - 26, 2), np.maximum(d - 1, -d - 12), 4), 9000))
    slats = []
    for i in range(16):
        z = (i - 7.5) * 53.5
        b = Block((1985, 770, z - 12), (2100, 1018, z + 12), 2.4)
        q = lower(b, 8)
        f = both(both(q, -q - 34, 2), np.abs(b.z - z) - 3.2 - 4.4 * ramp(-20, 0, q), 3)
        f = both(f, F.read(grille, *np.broadcast_arrays(b.z[0], b.y[0]))[None] + 8, 2)
        slats.append(skin(b, f, 1100))
    add("chrome", *slats)
    add("gloss", moved(spin([(0, 14), (74, 11), (84, 8), (88, 2), (88, -20)], axis=0, sides=72, crisp=0.8), (2093, 893, 0)))
    add("chrome", moved(spin([(84, 9), (87, 14), (94, 14), (98, 8), (98, -20)], axis=0, sides=72), (2093, 893, 0)))
    # headlights: a glowing ring around a dark middle with a projector in it
    for s in (1, -1):
        at = (float(nose(616.0)) - 6, 912, s * 616)
        add("gloss", moved(spin([(0, -46), (60, -44), (86, -30), (90, -6), (90, -4)], axis=0, sides=72), at))
        add("lamp", moved(spin([(91, -8), (92, 2), (97, 5), (102, 2), (103, -8)], axis=0, sides=72), at))
        add("chrome", moved(spin([(103, -12), (104, 5), (109, 6), (111, 0), (111, -20)], axis=0, sides=72), at))
        add("chrome", moved(spin([(24, -30), (30, -22), (36, -34), (44, -36), (46, -44)], axis=0, sides=48, crisp=0.7), (at[0], at[1] - 4, at[2])))
        add("cover", moved(spin([(0, 13), (34, 12), (66, 9), (92, 5), (102, 2)], axis=0, sides=72, crisp=0.7), at))
        add("lens", moved(spin([(0, -12), (18, -14), (30, -22), (33, -34)], axis=0, sides=48, crisp=0.7), (at[0], at[1] - 4, at[2])))
        for y in (30, -30):
            b = Block((at[0] - 44, 912 + y - 9, at[2] - 80), (at[0] - 14, 912 + y + 9, at[2] + 80), 2.4)
            add("chrome", skin(b, both(both(np.abs(b.y - 912 - y) - 4, np.abs(b.z - at[2]) - np.sqrt(82 ** 2 - y ** 2) + 6, 2), np.abs(b.x - at[0] + 30) - 8, 2), 500))
    # turn signals standing on the fenders
    b = Block((1690, 1050, 640), (1980, 1150, 880), 3.2)
    u = (b.x - 1850)
    low = both(both(np.abs(u) - 112 + 0.9 * np.clip(b.y - 1066, 0, None), np.abs(b.z - 806) - 62 + 0.5 * np.clip(b.y - 1066, 0, None), 14), b.y - 1086, 4)
    add("gloss", pair(skin(b, both(low, 1056 - b.y), 2500)))
    top_ = both(both(np.abs(u + 6) - 88 + 1.5 * np.clip(b.y - 1084, 0, None), np.abs(b.z - 806) - 48 + 0.6 * np.clip(b.y - 1084, 0, None), 10), np.maximum(b.y - 1121, 1082 - b.y), 6)
    top_ = top_ + 1.2 * (np.abs((b.y / 7) % 1 - 0.5) < 0.2)
    add("amber", pair(skin(b, top_, 4000)))

    # hood
    b = Block((770, 1000, -745), (2060, 1225, 745), 5.0)
    f = both(b.y - hood(b.x, b.z), np.abs(b.z) - 735 + 0.02 * np.clip(b.x - 1500, 0, None), 24)
    f = both(f, b.x - 2046 + 0.00012 * b.z ** 2, 50)
    f = both(f, -f - 22, 1.0)
    f = both(f, np.maximum(shelf(b.x) - 6 - b.y - 40 * ramp(1960, 2040, b.x), 812 + 0.00004 * b.z ** 2 - b.x), 3)
    add("paint", skin(b, f, 14000, shape=lambda q: q.y - hood(q.x, q.z)))
    # the vent strip at its back
    b = Block((800, 1180, -330), (870, 1230, 330), 3)
    add("trim", skin(b, both(both(np.abs(b.y - hood(b.x, b.z)) - 2.4, np.abs(b.x - 842) - 9, 2), np.abs(b.z) - 300, 4), 900))

    # ---- windshield ----
    W = Sheet((-900, 1100), (900, 1900), 4.0)
    wind = W.outline(rounded([(-660, 1792), (660, 1792), (722, 1296), (-722, 1296)], [60, 60, 70, 70]))
    seen = lambda b, d: W.read(d, *np.broadcast_arrays(b.z[0], b.y[0]))[None]
    b = Block((330, 1140, -910), (830, 1896, 910), 6.0)
    f = cabin(b)
    f = both(f, -f - 24, 1.0)
    f = both(f, (740 - 0.55 * (b.y - 1240) - 98) - b.x, 2)
    f = both(f, np.where(b.y < 1240, np.abs(b.z) - 1000, -9), 1)
    f = cut(f, seen(b, wind), 9)
    f = both(f, 1150 - b.y, 3)
    add("paint", skin(b, f, 8000, shape=cabin))
    b = Block((360, 1280, -740), (720, 1806, 740), 5.0)
    # sits a little under its black band so the two never fight
    f = cabin(b, 13)
    d = seen(b, wind)
    add("glass", skin(b, both(both(f, -f - 16, 1), d - 5, 1), 5000, shape=lambda q: cabin(q, 13)))
    # black band along the edge of the glass
    f = cabin(b, 3.4)
    add("rubber", skin(b, both(both(f, -f - 12, 1), np.maximum(d - 5, -d - 34), 6), 5000, shape=lambda q: cabin(q, 3.4)))
    # dark strip up each front post
    way = [(740, 1166), (628, 1372), (502, 1604), (374, 1838)]
    b = Block((400, 1150, 780), (850, 1860, 950), 4.0)
    f = None
    for (x0, y0), (x1, y1) in zip(way[:-1], way[1:]):
        g = rod(b.x, b.y, b.z * 0, (x0, y0, 0), (x1, y1, 0), 15, flat=False)
        f = g if f is None else np.minimum(f, g)
    add("trim", pair(skin(b, both(f, np.abs(cabin(b) - 1) - 13, 6), 3000)))
    side_glass = [S.outline(o) for o in (QUARTER_GLASS, REAR_GLASS, FRONT_GLASS)]

    def holes(q):
        d = np.min([look(q, S, o) for o in side_glass], axis=0)
        d = np.minimum(d, seen(q, wind) + np.where(q.x < 250, 500, 0))
        return np.minimum(d, both(np.maximum(1276 - q.y, q.y - 1776), np.abs(q.z) - 545 + 0.14 * (q.y - 1178), 60) + np.where(q.x > -1900, 500, 0))
    inside(add, body, holes, **ROOM, hip=(-150, 980, 380), rear=(-930, 990, 1250, 560), wheel=(290, 1195, -380), dash=(470, 1258), wide=930, view=(440, 1735), top=1890)
    # wipers
    for z0 in (-60, 500):
        p, q = np.array([float(shield(1322, z0)) + 26, 1322, z0]), np.array([float(shield(1372, z0 - 420)) + 24, 1372, z0 - 420])
        for a, c, r in ((p, q, 7), ((p[0] + 34, 1228, z0 + 26), (p[0] + 20, 1330, z0 - 60), 11), ((p[0] + 20, 1330, z0 - 60), (p + q) / 2 + [8, 0, 0], 7)):
            a, c = np.array(a, float), np.array(c, float)
            lo, hi = np.minimum(a, c) - 18, np.maximum(a, c) + 18
            b = Block(lo, hi, 3.2)
            add("trim", skin(b, rod(b.x, b.y, b.z, a, c, r, r * 0.8, flat=False), 700))

    # ---- roof ----
    b = Block((-2100, 1855, 0), (460, 1990, 870), 5.5)
    crown = 1971 - 34 * (b.z / 830) ** 2 - 22 * ramp(-1500, -2090, b.x) - 16 * ramp(-100, 430, b.x)
    f = both(both(np.abs(b.z) - 836, np.maximum(-2078 - b.x, b.x - 438 + 0.00006 * b.z ** 2), 90), b.y - crown, 95)
    f = both(f, 1884 - b.y, 3)
    half_roof = skin(b, f, 7000)
    add("roof", pair(half_roof))
    b = Block((-2110, 1846, 0), (470, 1900, 880), 4.5)
    f = both(both(np.abs(b.z) - 847, np.maximum(-2090 - b.x, b.x - 450 + 0.00006 * b.z ** 2), 90), np.abs(b.y - 1874) - 11, 8)
    add("trim", pair(skin(b, f, 5000)))

    # ---- back ----
    b = Block((-2170, 690, -620), (-1960, 1890, 620), 5.0)
    base = both(rear(b.y) - b.x, np.abs(b.z) - 592 + 0.14 * np.clip(b.y - 1178, 0, None), 5)
    f = both(base, b.x - rear(b.y) - 22, 1)
    f = both(f, np.maximum(700 - b.y, b.y - 1884), 5)
    window = both(np.maximum(1276 - b.y, b.y - 1776), np.abs(b.z) - 545 + 0.14 * (b.y - 1178), 60)
    f = cut(f, window, 9)
    add("paint", skin(b, f, 7000, shape=lambda q: rear(q.y) - q.x))
    b = Block((-2170, 1260, -580), (-1990, 1792, 580), 5.0)
    e = rear(b.y) - b.x + 8
    window = both(np.maximum(1276 - b.y, b.y - 1776), np.abs(b.z) - 545 + 0.14 * (b.y - 1178), 60)
    add("glass", skin(b, both(both(e, -e - 24, 1), window - 5, 1), 1500, shape=lambda q: rear(q.y) - q.x + 8))
    # third brake light
    b = Block((-2120, 1790, -240), (-2030, 1850, 240), 3)
    shell = both(both(np.abs(b.z) - 205 - 0.8 * (1836 - b.y), np.abs(b.y - 1816) - 19, 6), rear(b.y) - b.x - 14, 4)
    add("trim", skin(b, both(shell, b.x - rear(b.y) - 4), 1800))
    b = Block((-2120, 1795, -210), (-2050, 1830, 210), 3)
    add("red", skin(b, both(both(np.abs(b.z) - 186, np.abs(b.y - 1812) - 9, 4), np.abs(b.x - rear(b.y) + 14) - 4, 2), 700))
    # tail lights
    b = Block((-2170, 705, 580), (-1970, 830, 935), 3.2)
    q = body(b, 2)
    box = both(np.abs(b.y - 768) - 50, 598 - b.z, 14)
    f = both(both(q, -q - 30, 1), both(box, b.x + 1992, 14), 5)
    add("gloss", pair(skin(b, f, 6000)))
    q = body(b, -2)
    ring = both(np.abs(b.y - 768) - 37, np.maximum(616 - b.z, b.x + 2022), 14)
    f = both(both(q, -q - 9, 1), np.maximum(ring, -ring - 17), 4)
    add("red", pair(skin(b, f, 7000)))
    # spare wheel cover with a dark tire band behind it
    spare = (-2160, 1150, -150)
    add("paint", moved(spin([(0, 300), (268, 300), (290, 296), (352, 262), (366, 248), (370, 232), (370, 196)], axis=0, sides=120, crisp=0.86), (0, 0, 0)))
    cover = parts["paint"].pop()
    add("paint", {"pos": cover["pos"] * [-1, 1, 1] + spare, "nor": cover["nor"] * [-1, 1, 1], "tri": cover["tri"][:, ::-1]})
    band = spin([(371, 200), (374, 192), (374, 120), (368, 60), (340, 30), (0, 30)], axis=0, sides=120, crisp=0.8)
    add("gloss", {"pos": band["pos"] * [-1, 1, 1] + spare, "nor": band["nor"] * [-1, 1, 1], "tri": band["tri"][:, ::-1]})
    b = Block((-2478, 1100, -240), (-2450, 1200, 160), 3)
    f = both(both(np.minimum(np.hypot(b.y - 1150, b.z + 180) - 44, both(np.abs(b.y - 1150) - 38, np.maximum(-180 - b.z, b.z - 130), 3)), np.abs(b.x + 2464) - 6, 2), -9, 0)
    add("gloss", skin(b, f, 6000))

    # handles on all the doors
    def handle(x0, x1, y):
        b = Block((x0 - 6, y - 30, 900), (x1 + 6, y + 30, 1000), 2.6)
        w = half(b.x, b.y)
        grab = both(np.abs(b.y - y) - 13, np.abs(b.z - w - 34) - 9, 7)
        grab = both(grab, np.maximum(x0 - b.x, b.x - x1), 6)
        feet = both(both(np.minimum(np.abs(b.x - x0 - 34) - 33, np.abs(b.x - x1 + 18) - 17), np.abs(b.y - y) - 18, 5), np.maximum(w - 3 - b.z, b.z - w - 44), 6)
        return skin(b, np.minimum(grab, feet), 4000)
    add("trim", pair(handle(-1080, -872, 1008)), pair(handle(-212, -6, 1006)))
    b = Block((-2215, 975, 330), (-2130, 1050, 560), 2.6)
    f = both(both(np.abs(b.y - 1014) - 13, np.abs(b.x + 2180) - 9, 7), np.abs(b.z - 444) - 98, 6)
    f = np.minimum(f, both(both(np.minimum(np.abs(b.z - 522) - 24, np.abs(b.z - 362) - 18), np.abs(b.y - 1014) - 17, 5), np.maximum(-2188 - b.x, b.x + 2138), 5))
    add("trim", skin(b, f, 3500))
    # the black strip along the side, in pieces
    for x0, x1 in ((-1975, -1168), (-838, -340), (32, 660), (738, 832), (934, 1830)):
        add("trim", pair(bar(x0, x1, 1004, 12.5)))
    # hinges
    for x in (-274, 728):
        for y in (1096, 742):
            b = Block((x - 36, y - 46, 905), (x + 14, y + 46, 960), 2.4)
            r = np.hypot(b.x - x + 24, b.z - half(b.x, b.y) - 5)
            add("paint", pair(skin(b, both(both(r - 9.5, np.abs(b.y - y) - 38, 3), -9 + 0 * b.x), 1200)))
    # fuel door: only its seam shows
    door = S.outline(rounded([(-1590, 1236), (-1322, 1236), (-1322, 1076), (-1590, 1076)], 38))
    b = Block((-1600, 1066, 920), (-1312, 1246, 938), 1.5)
    add("dark", pair(skin(b, both(np.abs(look(b, S, door)) - 1.8, np.abs(body(b)) - 1.4, 0.3), 5000)))

    # ---- wheel arches, sills and steps ----
    for field, x0, x1, ybase in ((rear_arch, -1935, -880, 500), (front_arch, 790, 1870, 500)):
        b = Block((x0 - 40, ybase - 20, 860), (x1 + 40, 1000, 1000), 4.5)
        d = look(b, S, field)
        w = 992 - 0.10 * np.clip(d, 0, None) - 34 * ramp(20, 66, d)
        f = both(both(np.maximum(-d - 0.5, d - 72), b.z - w, 14), np.maximum(870 - b.z, ybase - b.y), 4)
        add("flare", pair(skin(b, f, 9000)))
    b = Block((-890, 380, 760), (830, 520, 1015), 4.0)
    top_step = both(both(np.abs(b.y - 452) - 38, b.z - 990, 26), np.maximum(np.maximum(-868 - b.x, b.x - 800), 770 - b.z), 10)
    ribs = np.maximum(np.maximum(np.abs((b.z / 24) % 1 - 0.5) * 24 - 5, 487 - b.y), np.maximum(-840 - b.x, b.x - 772))
    add("trim", pair(skin(b, cut(top_step, np.maximum(ribs, 905 - b.z), 2), 7000)))
    for y in (466, 432):
        add("chrome", pair(brick((-850, y - 5, 978), (784, y + 5, 994), 3)))
    b = Block((-900, 480, 840), (840, 535, 935), 5)
    add("trim", pair(skin(b, both(both(b.z - 921, 850 - b.z, 4), np.maximum(np.abs(b.y - 508) - 20, np.maximum(-880 - b.x, b.x - 820)), 6), 900)))
    # two tailpipes in front of each back wheel
    for x in (-700, -590):
        p = spin([(37, -90), (39, -10), (42, 0), (46, -2), (47, -14), (47, -160)], sides=48)
        add("chrome", pair(moved(p, (x, 356, 905))))
        add("dark", pair(moved(spin([(0, -40), (38, -40)], sides=32), (x, 356, 905))))
    # everything under the car
    b = Block((-2060, 250, 0), (2060, 470, 800), 14)
    f = both(both(np.abs(b.x) - 2000, np.abs(b.z) - 640, 30), np.abs(b.y - 400) - 60, 30)
    f = np.minimum(f, both(np.abs(b.x) - 700, np.maximum(np.abs(b.z) - 760, np.abs(b.y - 400) - 60), 30))
    f = np.minimum(f, np.minimum(np.hypot(b.x + AXLE, b.y - 372) - 58, np.hypot(b.x - AXLE, b.y - 372) - 58))
    add("dark", pair(skin(b, f, 5000)))

    # ---- bumpers ----
    P = Sheet((-1020, 380), (1020, 720), 3.0)
    ahead = lambda b, d: P.read(d, *np.broadcast_arrays(b.z[0], b.y[0]))[None]
    b = Block((1780, 385, 0), (2330, 712, 1010), 5.0)
    front_ = 2286 - 0.00012 * b.z ** 2 - 150 * ramp(640, 1000, b.z) - 60 * ramp(500, 400, b.y)
    f = both(b.x - front_, np.abs(b.z) - 975 + 0.05 * np.clip(b.y - 560, 0, None), 130)
    f = both(f, np.maximum(b.y - 694 + 0.06 * np.clip(2286 - b.x, 0, 200), 398 - b.y + 40 * ramp(2050, 1850, b.x)), 26)
    f = both(f, np.maximum(1792 - b.x, look(b, S, front_arch) * -1), 6)
    vent = P.outline(rounded([(498, 634), (930, 634), (908, 476), (556, 466), (498, 520)], [22, 26, 30, 40, 30]))
    hole = P.outline(rounded([(-345, 606), (345, 606), (330, 478), (-330, 478)], [18, 18, 26, 26]))
    f = cut(f, np.maximum(ahead(b, vent), front_ - 130 - b.x), 12)
    f = cut(f, np.maximum(ahead(b, hole), front_ - 60 - b.x), 8)
    # the seams of the upright blocks beside the plate
    f = cut(f, np.maximum(np.minimum(np.abs(b.z - 382), np.abs(b.z - 474)) - 2.0, front_ - 10 - b.x), 1)
    add("bumper", pair(skin(b, f, 14000)))
    # three fins in each side vent
    for z in (610, 700, 790):
        b = Block((2020, 462, z - 40), (2290, 640, z + 40), 3.2)
        fr = 2286 - 0.00012 * b.z ** 2 - 150 * ramp(640, 1000, b.z)
        f = both(both(np.abs(b.z - z - 0.12 * (b.x - 2200)) - 11, b.x - fr + 16, 10), np.maximum(fr - 150 - b.x, ahead(b, vent) - 4), 3)
        add("gloss", pair(skin(b, f, 1500)))
    # mesh in the middle
    b = Block((2212, 470, -350), (2262, 612, 350), 2.6)
    u, v = b.z / 30, b.y / 17.3
    a = np.minimum(np.hypot((u % 1 - 0.5) * 30, (v % 2 - 1) * 17.3), np.hypot(((u + 0.5) % 1 - 0.5) * 30, ((v + 1) % 2 - 1) * 17.3))
    f = both(both(11.2 - a, np.abs(b.x - 2238 + 0.00012 * b.z ** 2) - 5, 1), ahead(b, hole) - 3, 1)
    add("trim", skin(b, f, 14000))
    b = Block((2200, 470, -350), (2222, 612, 350), 5)
    add("dark", skin(b, both(np.abs(b.x - 2210) - 5, ahead(b, hole) - 4, 1), 500))
    tag(add, 2302, 618, 1)
    # rear bumper: painted ends and a dark step
    b = Block((-2320, 430, 0), (-1880, 712, 1000), 5.0)
    back = -2262 + 0.00012 * b.z ** 2 + 90 * ramp(700, 980, b.z)
    f = both(back - b.x, np.abs(b.z) - 962, 130)
    f = both(f, np.maximum(b.y - 696, 500 - 46 * ramp(500, 700, b.z) - b.y), 28)
    f = both(f, np.maximum(b.x + 1895, -look(b, S, rear_arch)), 6)
    f = cut(f, np.maximum(np.minimum(np.abs(b.z - 398) - 40, 99), back + 6 - b.x), 3)
    add("paint", pair(skin(b, f, 14000)))
    b = Block((-2290, 520, 350), (-2230, 704, 446), 3)
    add("gloss", pair(skin(b, both(both(np.abs(b.z - 398) - 38, np.abs(b.x + 2240) - 14, 4), np.abs(b.y - 610) - 88, 8), 1200)))
    b = Block((-2260, 640, 560), (-2150, 666, 840), 3)
    bk = -2262 + 0.00012 * b.z ** 2 + 90 * ramp(700, 980, b.z)
    add("red", pair(skin(b, both(both(np.abs(b.y - 652) - 9, np.abs(b.z - 690) - 118, 4), np.abs(b.x - bk) - 3, 2), 900)))
    b = Block((-2250, 420, 0), (-1900, 510, 700), 6)
    add("trim", pair(skin(b, both(both(-2225 - b.x, np.abs(b.z) - 640 + 0.8 * (500 - b.y), 20), np.maximum(np.abs(b.y - 470) - 36, b.x + 1930), 14), 1800)))
    tag(add, -2277, 604, -1)

    # ---- mirrors ----
    mirror(add, (700, 1354, 1072), (84, 76, 120), foot=(6, -150, -150), color="gloss")

    done = {k: glue(*v) for k, v in parts.items() if v}
    # the wheels are in the way of the light too, but they live in their own file so they can be swapped
    done["wheels"] = glue(*[pair(moved(tire(295, 40, 22), (x, 397, 848))) for x in (AXLE, -AXLE)])
    light(done, shadow=f"{out}/g63-shade.png")
    del done["wheels"]
    write(f"{out}/g63.glb", done)

    # one wheel, 22 inch with a 295/40 tire
    face = 118
    disc, cal = brake(400, face - 62)
    write(f"{out}/g63-wheel.glb", light({"tire": tire(295, 40, 22), "rim": glue(twin(22, face, n=7, spread=0.165, bar=14, dish=36, hub=84), barrel(22, 10, face)), "disc": disc, "caliper": cal,
                                         "chrome": spin([(0, 84), (26, 83), (33, 80), (35, 74)], sides=40)}, ground=-2000))


if __name__ == "__main__":
    g63(sys.argv[1])
