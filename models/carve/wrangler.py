# a two door jeep wrangler rubicon with the hard top. x runs toward the front with zero halfway between the axles, y up from the ground, z out to the right. millimetres
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

from bits import mirror, tag
from inside import cabin as inside, hollow
from mesh import brick, glue, light, moved, other, pair, skin, spin, write
from solid import Block, Sheet, both, curve, cut, join, ramp, rod, rounded
from wheels import barrel, brake, chunky, fork

AXLE = 1229.5
TRACK = 799.0
GAP = 3.0
BELT = 1232.0


# ---- the shape of the body ----

# half the width at any spot. straight sides, a lean above the belt, and narrower toward the grille
def half(x, y):
    return 780 - 5 * ramp(BELT - 5, BELT + 4, y) - 0.108 * np.clip(y - BELT, 0, None) - 0.12 * np.clip(x - 330, 0, None) - 0.02 * np.clip(760 - y, 0, None)


def shield(y, z):
    return 326 - 0.672 * (y - 1310) + 14 * (1 - (z / 750) ** 2)


def rear(y):
    return -1870 + 14 * ramp(BELT - 5, BELT + 4, y) + 0.18 * np.clip(y - BELT, 0, None)


def crown(x, z):
    return 1846 - 26 * (z / 700) ** 2 - 22 * ramp(-500, 40, x) - 10 * ramp(-1500, -1780, x)


# the grille leans back above the headlights
def nose(y, z):
    return 1655 - 0.16 * np.clip(y - 985, 0, None) - 0.00007 * z ** 2


TOP = PchipInterpolator([300, 440, 578, 900, 1322, 1500, 1590, 1680], [1262, 1258, 1254, 1240, 1204, 1172, 1140, 1100])


def hood(x, z):
    a = np.abs(z)
    return TOP(np.clip(x, 300, 1680)).astype(np.float32) - 20 * (a / 650) ** 2 + 20 * ramp(500 - 0.14 * (x - 600), 420 - 0.14 * (x - 600), a) * ramp(1420, 1230, x)


def cabin(b, inset=0.0):
    f = both(np.abs(b.z) - half(b.x, b.y), b.x - shield(b.y, b.z), 70)
    f = both(f, rear(b.y) - b.x, 90)
    return both(f, b.y - crown(b.x, b.z), 90) + inset


def tub(b, inset=0.0):
    f = both(np.abs(b.z) - half(b.x, b.y), rear(b.y) - b.x, 90)
    return both(f, b.y - BELT - 34 * ramp(280, 320, b.x), 8) + inset


def body(b, inset=0.0):
    return np.minimum(np.where(b.y > BELT - 40, cabin(b), 1e3), tub(b)) + inset


S = Sheet((-2300, 250), (2100, 1950), 4.0)
F = Sheet((-1000, 350), (1000, 1950), 3.0)


def look(b, field):
    x, y = np.broadcast_arrays(b.x[:, :, 0], b.y[:, :, 0])
    return S.read(field, x, y)[:, :, None]


def face(b, field):
    return F.read(field, *np.broadcast_arrays(b.z[0], b.y[0]))[None]


DOOR = rounded([(-629, 1738), (28, 1738), (296, 1322), (303, 1240), (303, 606), (-470, 606), (-629, 790)], [40, 60, 60, 60, 40, 130, 130])
DOOR_GLASS = rounded([(-545, 1694), (-62, 1694), (176, 1300), (-545, 1300)], [50, 60, 45, 45])
SIDE_GLASS = rounded([(-722, 1708), (-1648, 1708), (-1694, 1300), (-722, 1300)], [45, 60, 60, 45])
REAR_ARCH = rounded([(-1700, 480), (-1649, 753), (-1535, 915), (-1420, 1007), (-1010, 1007), (-900, 930), (-796, 742), (-700, 480)], [5, 60, 60, 80, 110, 80, 60, 5])
REAR_FLARE = rounded([(-595, 579), (-645, 704), (-815, 969), (-950, 1087), (-1450, 1087), (-1592, 969), (-1744, 753), (-1649, 753), (-1535, 915), (-1420, 1007), (-1010, 1007), (-900, 930), (-796, 742), (-720, 579)], [8, 60, 90, 110, 110, 70, 10, 10, 60, 80, 110, 80, 60, 8])
FRONT_FLARE = rounded([(485, 564), (625, 780), (790, 990), (900, 1080), (1042, 1113), (1383, 1106), (1554, 1052), (1650, 985), (1636, 872), (1530, 872), (1512, 940), (1421, 1008), (1099, 1015), (960, 1000), (850, 915), (682, 704), (660, 564)], [8, 60, 80, 90, 90, 110, 60, 28, 12, 20, 60, 60, 60, 70, 60, 50, 8])


# where the cabin starts and ends
ROOM = {"floor": 640, "belt": 1225, "front": 300, "back": -1815, "back_top": -1815, "wall": 62}


def panel(outline, holes=(), step=4.0, thick=18, count=15000, z=(660, 800), shape=body):
    o = np.asarray(outline)
    b = Block((o[:, 0].min() - 8, o[:, 1].min() - 8, z[0]), (o[:, 0].max() + 8, o[:, 1].max() + 8, z[1]), step)
    f = shape(b)
    f = both(f, -f - thick, 1.0)
    f = both(f, look(b, S.outline(o)) + GAP, 5.0)
    for h in holes:
        f = cut(f, look(b, S.outline(h)), 9.0)
    return skin(b, f, count, shape=shape)


# a plain rounded box carved with soft edges
def lump(low, high, r=6, step=2.6, count=900):
    b = Block(np.asarray(low) - 5, np.asarray(high) + 5, step)
    f = None
    for v, lo, hi in zip((b.x, b.y, b.z), low, high):
        g = np.abs(v - (lo + hi) / 2) - (hi - lo) / 2
        f = g if f is None else both(f, g, r * 3)
    return skin(b, f, count)


def wrangler(out):
    names = ("paint", "roof", "flare", "bumper", "gloss", "trim", "glass", "dark", "chrome", "frame", "red", "amber", "lamp", "rubber", "plate", "tow")
    parts = {k: [] for k in names}
    add = lambda name, *p: parts.setdefault(name, []).extend(p)

    # ---- sides ----
    add("paint", pair(panel(DOOR, [DOOR_GLASS])))
    # the back corner of the tub, around the wheel
    b = Block((-1880, 585, 540), (-625, 1240, 790), 4.5)
    f = tub(b)
    f = both(f, -f - 20, 1)
    f = both(f, np.maximum(b.x + 632 + GAP / 2, 596 - b.y), 4)
    f = cut(f, look(b, S.outline(DOOR)) - GAP / 2, 3)
    f = cut(f, look(b, S.outline(REAR_ARCH)), 6)
    f = cut(f, np.maximum(b.z - 562, b.x + 1840), 3)
    add("paint", pair(skin(b, f, 15000, shape=tub)))
    # under the doors, and the piece ahead of them
    b = Block((-640, 540, 700), (900, 610, 800), 4)
    f = both(both(tub(b, 3), -tub(b, 3) - 40, 1), np.maximum(np.maximum(-500 - b.x, b.x - 480), np.maximum(556 - b.y, b.y - 603)), 5)
    add("paint", pair(skin(b, f, 2500, shape=lambda q: tub(q, 3))))
    cowl = rounded([(306, 596), (306, 1300), (574, 1300), (574, 1111), (880, 1107), (880, 1010), (500, 596)], [4, 4, 4, 6, 6, 40, 40])
    vent = rounded([(792, 1036), (700, 1034), (636, 905), (668, 892)], [8, 14, 12, 10])
    b = Block((300, 590, 640), (890, 1275, 800), 4)
    f = tub(b)
    f = both(f, -f - 18, 1)
    f = both(f, look(b, S.outline(cowl)) + GAP / 2, 4)
    f = cut(f, look(b, S.outline(vent)), 8)
    add("paint", pair(skin(b, f, 9000, shape=tub)))
    b = Block((625, 880, 660), (805, 1045, 770), 2.6)
    q, d = tub(b, 3), look(b, S.outline(vent))
    mesh = np.abs(((b.x + 0.5 * b.y) / 15) % 1 - 0.5) * 15 - 3
    mesh = np.minimum(mesh, np.abs(((b.x * 0.4 - b.y) / 15) % 1 - 0.5) * 15 - 3)
    add("trim", pair(skin(b, both(both(q, -q - 14, 1), np.maximum(d - 2, np.minimum(-d - 8, np.maximum(mesh, 6 + q * 1.0 + 0))), 1.5), 6000)))
    add("dark", pair(skin(b, both(both(q + 16, -q - 22, 1), d - 3, 1), 500)))
    # dark behind every gap
    b = Block((-1860, 520, 0), (640, 1860, 790), 16)
    f = np.minimum(np.where(b.y > BELT - 40, cabin(b, 34), 1e3), both(tub(b, 34), b.x - 560, 5))
    f = cut(f, np.maximum(np.hypot(b.x + AXLE, b.y - 470) - 470, 520 - b.z), 10)
    f = both(f, 540 - b.y, 10)
    f = hollow(f, b, body, **ROOM)
    add("dark", pair(skin(b, f, 9000)))
    # the engine bay sides under the hood
    b = Block((560, 520, 0), (1640, 1180, 720), 14)
    f = both(np.abs(b.z) - half(b.x, b.y) + 24 + 70 * ramp(1100, 900, b.y), np.maximum(b.x - 1570, 540 - b.x), 10)
    f = both(f, np.maximum(b.y - hood(b.x, b.z) + 40, 560 - b.y), 10)
    add("dark", pair(skin(b, f, 4000)))

    # windows, a little inside with a rubber edge
    for o in (DOOR_GLASS, SIDE_GLASS):
        g = np.asarray(o)
        b = Block((g[:, 0].min() - 12, g[:, 1].min() - 12, 650), (g[:, 0].max() + 12, g[:, 1].max() + 12, 790), 4)
        d = look(b, S.outline(o))
        f = cabin(b, 11)
        add("glass", pair(skin(b, both(both(f, -f - 20, 1), d - 6, 1), 5000, shape=lambda q: cabin(q, 11))))
        f = cabin(b, 3)
        add("rubber", pair(skin(b, both(both(f, -f - 14, 1), np.maximum(d - 5, -d - 13), 4), 2400)))

    # ---- hard top ----
    window = F.outline(rounded([(-622, 1236), (622, 1236), (572, 1752), (-572, 1752)], [30, 30, 60, 60]))
    b = Block((-1880, BELT + 2, 0), (60, 1856, 790), 5.0)
    f = cabin(b)
    f = both(f, -f - 22, 1)
    f = both(f, BELT + 5 - b.y, 4)
    f = both(f, (b.x - shield(b.y, b.z) + 62) * 0.8, 4)
    f = cut(f, look(b, S.outline(DOOR)) - GAP, 4)
    # it stops at the door's front edge, the windshield frame carries on from there
    f = both(f, np.where(b.y < 1738, b.x + 600, -9), 1)
    f = cut(f, look(b, S.outline(SIDE_GLASS)), 9)
    f = cut(f, np.maximum(face(b, window), b.x + 1690), 6)
    # the seam between the front panels and the back shell, and the one down the middle
    f = cut(f, np.maximum(np.abs(b.x + 640) - 2.2, -cabin(b) - 9), 1)
    f = cut(f, np.maximum(np.maximum(np.abs(b.z) - 2.2, -cabin(b) - 9), -640 - b.x), 1)
    add("roof", pair(skin(b, f, 24000, shape=cabin)))
    # rain edge above the doors
    b = Block((-1770, 1738, 690), (40, 1772, 760), 3)
    f = both(both(np.abs(b.z - half(b.x, b.y) - 3) - 7, np.abs(b.y - 1754) - 7, 5), np.maximum(-1745 - b.x, b.x - 20), 6)
    add("roof", pair(skin(b, f, 1800)))
    # back glass with its two hinges
    b = Block((-1880, 1215, -640), (-1720, 1765, 640), 5)
    q = rear(b.y) - b.x + 4
    d = face(b, window)
    add("glass", skin(b, both(both(q, -q - 14, 1), d + 5, 1), 3000, shape=lambda p: rear(p.y) - p.x + 4))
    b = Block((-1880, 1215, -640), (-1720, 1765, 640), 4)
    q = rear(b.y) - b.x + 1
    add("rubber", skin(b, both(both(q, -q - 10, 1), np.maximum(d_ := face(b, window) + 4, -d_ - 26), 3), 4000))
    for s in (1, -1):
        b = Block((-1830, 1640, s * 392 - 50), (-1730, 1800, s * 392 + 50), 3)
        r = rear(b.y) - 12
        f = both(both(np.abs(b.z - s * 392) - 38 + 0.13 * np.clip(1790 - b.y, 0, None), np.abs(b.x - r) - 13, 6), np.maximum(1652 - b.y, b.y - 1792), 10)
        add("trim", skin(b, f, 1500))

    # ---- windshield ----
    pane = F.outline(rounded([(-660, 1738), (660, 1738), (722, 1312), (-722, 1312)], [60, 60, 60, 60]))
    b = Block((-60, 1266, -790), (400, 1810, 790), 5.0)
    f = cabin(b)
    f = both(f, -f - 26, 1)
    f = both(f, np.maximum(shield(b.y, b.z) - 58 - b.x, np.maximum(1272 - b.y, b.y - 1790)), 5)
    f = cut(f, look(b, S.outline(DOOR)) - GAP, 4)
    f = cut(f, face(b, pane), 8)
    add("paint", skin(b, f, 12000, shape=cabin))
    b = Block((-40, 1290, -740), (380, 1760, 740), 5.0)
    d = face(b, pane)
    f = cabin(b, 13)
    add("glass", skin(b, both(both(f, -f - 14, 1), d - 5, 1), 4000, shape=lambda q: cabin(q, 13)))
    f = cabin(b, 4)
    add("rubber", skin(b, both(both(f, -f - 11, 1), np.maximum(d - 5, -d - 30), 5), 5000, shape=lambda q: cabin(q, 4)))
    side_glass = [S.outline(o) for o in (DOOR_GLASS, SIDE_GLASS)]

    def holes(q):
        d = np.minimum(look(q, side_glass[0]), look(q, side_glass[1]))
        d = np.minimum(d, face(q, pane) + np.where(q.x < -120, 500, 0))
        return np.minimum(d, face(q, window) + np.where(q.x > -1690, 500, 0))
    inside(add, body, holes, **ROOM, hip=(-430, 960, 330), rear=(-1200, 930, 900, 520), wheel=(20, 1210, -330), dash=(180, 1284), wide=800, tall=620, view=(20, 1690), top=1850)
    # the padded bars over the seats
    for a, c in (((-670, 1230, 640), (-710, 1765, 560)), ((-710, 1765, 560), (-60, 1745, 545)), ((-60, 1745, 545), (200, 1330, 640)), ((-710, 1765, 560), (-1700, 1240, 600))):
        a, c = np.array(a, float), np.array(c, float)
        b = Block(np.minimum(a, c) - 50, np.maximum(a, c) + 50, 7)
        add("dash", pair(skin(b, rod(b.x, b.y, b.z, a, c, 34, flat=False), 1500)))
    b = Block((-760, 1715, -570), (-660, 1815, 570), 7)
    add("dash", skin(b, rod(b.x, b.y, b.z, (-710, 1765, -560), (-710, 1765, 560), 34, flat=False), 1500))
    # wipers
    for z0 in (140, 640):
        p, q = np.array([shield(1345, z0 - 300) + 14, 1345, z0 - 300.0]), np.array([shield(1326, z0 - 640) + 14, 1326, z0 - 640.0])
        for a, c, r in ((p, q, 6), (np.array([372, 1286, z0 - 60.0]), (p + q) / 2 + [8, 0, 60], 8)):
            b = Block(np.minimum(a, c) - 16, np.maximum(a, c) + 16, 3)
            add("trim", skin(b, rod(b.x, b.y, b.z, a, c, r, r * 0.8, flat=False), 700))
    # cowl under the glass
    b = Block((290, 1225, -770), (590, 1290, 770), 4.5)
    f = both(np.abs(b.z) - half(b.x, b.y) + 1, np.maximum(306 - b.x, b.x - 572), 6)
    f = both(f, np.maximum(b.y - hood(b.x, b.z) - 2, 1230 - b.y), 24)
    add("paint", skin(b, f, 5000))
    b = Block((375, 1235, -430), (520, 1295, 430), 3)
    f = both(both(np.abs(b.x - 450) - 52, np.abs(b.z) - 400, 20), np.abs(b.y - hood(b.x, b.z) - 1) - 4, 2)
    f = cut(f, np.maximum(np.maximum(np.abs((b.z / 26) % 1 - 0.5) * 26 - 7, np.abs(b.x - 450) - 40), 9 - 9 - np.abs(b.z) * 0), 1)
    add("trim", skin(b, f, 9000))

    # ---- hood ----
    b = Block((565, 1095, -770), (1650, 1290, 770), 5.0)
    f = both(b.y - hood(b.x, b.z), np.abs(b.z) - half(b.x, b.y) - 1, 80)
    f = both(f, b.x - 1625 + 0.00010 * b.z ** 2, 60)
    f = both(f, -f - 22, 1)
    f = both(f, np.maximum(1112 + 10 * ramp(1560, 1600, b.x) - b.y, 577 - b.x), 4)
    # two vents near the back
    slots = np.maximum(np.abs(np.abs(b.z) - 325) - 70, np.abs(b.x - 860 + 0.35 * (np.abs(b.z) - 325)) - 52)
    f = cut(f, both(slots, b.y * 0 - 9, 0), 8)
    add("paint", skin(b, f, 20000, shape=lambda q: np.maximum(q.y - hood(q.x, q.z), np.abs(q.z) - half(q.x, q.y) - 1)))
    b = Block((780, 1190, 230), (950, 1290, 420), 3)
    under = b.y - hood(b.x, b.z) + 10
    d = np.maximum(np.abs(b.z - 325) - 76, np.abs(b.x - 860 + 0.35 * (b.z - 325)) - 58)
    fins = np.maximum(np.abs(((b.x + 0.35 * b.z) / 22) % 1 - 0.5) * 22 - 4, under)
    f = both(np.minimum(np.maximum(fins, -under - 14), np.maximum(under + 14, -under - 22)), d, 2)
    add("trim", pair(skin(b, f, 5000)))
    # latches on both sides
    for s in (1, -1):
        w = float(half(1330, 1120))
        add("rubber", lump((1290, 1086, s * (w + 8) - 12), (1330, 1160, s * (w + 8) + 12), 5))

    # ---- grille ----
    edge = F.outline(rounded([(-570, 1124), (570, 1124), (628, 1040), (616, 890), (492, 765), (-492, 765), (-616, 890), (-628, 1040)], [50, 50, 90, 120, 60, 60, 120, 90]))
    slot = [F.outline(rounded([(z - 46, 1082), (z + 46, 1082), (z + 46, 806), (z - 46, 806)], 22)) for z in np.arange(-3, 4) * 112.5]
    ring = [F.outline(curve([(s * 478 + 113 * np.cos(t), 1000 + 113 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 24, endpoint=False)], 90)) for s in (1, -1)]
    b = Block((1520, 755, -640), (1668, 1134, 640), 4.0)
    base = b.x - nose(b.y, b.z)
    f = both(base, face(b, edge), 34)
    f = both(f, -base - 70, 1)
    for d in slot:
        f = cut(f, face(b, d), 6)
    for d in ring:
        f = cut(f, face(b, d), 8)
    # finned pockets under the headlights
    nook = F.outline(rounded([(394, 884), (520, 884), (500, 846), (452, 812), (394, 808)], [4, 16, 30, 20, 8]))
    nooks = np.minimum(face(b, nook), face(b, nook[::-1]))
    f = cut(f, np.maximum(nooks, -np.hypot(np.abs(b.z) - 478, b.y - 1000) + 116), 6)
    add("paint", skin(b, f, 24000, shape=lambda q: q.x - nose(q.y, q.z)))
    b = Block((1610, 800, 385), (1668, 900, 530), 2.6)
    fins = np.abs((b.y / 13) % 1 - 0.5) * 13 - 3.4
    add("trim", pair(skin(b, both(both(fins, np.abs(b.x - nose(b.y, b.z) + 16) - 9, 1), np.maximum(face(b, nook), 114 - np.hypot(b.z - 478, b.y - 1000)), 1), 2500)))
    add("dark", lump((1560, 790, -590), (1585, 1100, 590), 4, 5, 500))
    for i, d in enumerate(slot):
        z = (i - 3) * 112.5
        b = Block((1590, 798, z - 54), (1668, 1090, z + 54), 2.6)
        q, e = b.x - nose(b.y, b.z), face(b, d)
        # the outer frames give way to the headlights
        near = np.hypot(np.abs(b.z) - 478, b.y - 1000) - 119
        add("frame", skin(b, both(both(q - 3, -q - 26, 2), np.maximum(np.maximum(e - 1, -e - 8), -near), 3), 3500))
        u, v = (b.z - z) / 37, b.y / 24
        comb = np.minimum(np.abs((v % 1) - 0.5) * 24, np.where((np.floor(v + 0.5) % 2) == 0, np.abs(((u + 0.5) % 1) - 0.5), np.abs((u % 1) - 0.5)) * 37)
        add("trim", skin(b, both(both(comb - 3, np.abs(q + 22) - 5, 1), np.maximum(e + 4, -near), 1), 3000))
    # headlights
    for s in (1, -1):
        at = (float(nose(1000, 478)) - 4, 1000, s * 478)
        add("frame", moved(spin([(94, -14), (96, 5), (101, 9), (108, 8), (114, 1), (114, -24)], axis=0, sides=96), at))
        add("gloss", moved(spin([(0, -44), (60, -42), (84, -30), (92, -8), (94, -4)], axis=0, sides=72), at))
        add("lamp", moved(spin([(80, -20), (82, -12), (88, -8), (92, -10)], axis=0, sides=72), at))
        add("cover", moved(spin([(0, 16), (30, 15), (60, 11), (82, 5), (93, 0)], axis=0, sides=72, crisp=0.7), at))
        for y in (30, -30):
            for z in (-34, 34):
                add("chrome", moved(spin([(0, -14), (13, -16), (20, -23), (25, -32), (28, -42)], axis=0, sides=36, crisp=0.7), (at[0], at[1] + y, at[2] + z)))
        add("chrome", lump((at[0] - 40, 996, at[2] - 78), (at[0] - 14, 1004, at[2] + 78), 2, 2.4, 500))

    # ---- fenders ----
    for o, inner, top in ((FRONT_FLARE, 560, 1113), (REAR_FLARE, 740, 1087)):
        g = np.asarray(o)
        b = Block((g[:, 0].min() - 8, g[:, 1].min() - 8, inner), (g[:, 0].max() + 8, top + 8, 950), 4.0)
        d = look(b, S.outline(o))
        # the outside edge rolls over, and the front corner is cut back a little
        reach = 938 - 16 * ramp(900, 560, b.y) - (34 * ramp(1440, 1660, b.x) if inner < 700 else 0)
        f = both(both(d, b.z - reach, 42), np.maximum(half(b.x, b.y) - 30 - b.z, 0 * b.x - 9) if inner > 700 else 600 + 0 * b.x - b.z, 2)
        # hollow underneath
        f = cut(f, np.maximum(d + 24, b.z - reach + 26) + np.where(b.y > top - 60, 99, 0), 4) if inner > 700 else f
        add("flare", pair(skin(b, f, 13000)))
    # light strip and turn signal in the front of each fender
    b = Block((1560, 895, 670), (1680, 990, 945), 3)
    front = 1652 - 0.10 * np.clip(b.y - 930, 0, None) - 16 * ramp(870, 930, b.z)
    box = both(np.abs(b.y - 940) - 32, np.abs(b.z - 806) - 112, 16)
    f = both(both(box, b.x - front, 5), front - 40 - b.x, 1)
    add("lamp", pair(skin(b, both(f, b.z - 884, 1), 2500)))
    add("amber", pair(skin(b, both(both(f, 888 - b.z, 1), b.z - 930, 6), 1500)))
    b = Block((1555, 885, 660), (1665, 1000, 940), 3)
    f = both(both(np.abs(b.y - 940) - 42, np.abs(b.z - 806) - 122, 20), np.abs(b.x - 1636) - 10, 3)
    add("gloss", pair(skin(b, f, 1500)))

    # ---- front bumper ----
    shape = F.outline(rounded([(-846, 742), (-700, 768), (-420, 770), (-290, 748), (290, 748), (420, 770), (700, 768), (846, 742), (846, 650), (760, 566), (600, 528), (420, 516), (290, 526), (-290, 526), (-420, 516), (-600, 528), (-760, 566), (-846, 650)], [40, 50, 40, 40, 40, 40, 50, 40, 50, 70, 60, 40, 40, 40, 40, 60, 70, 50]))
    b = Block((1720, 505, -860), (2020, 780, 860), 4.5)
    a = np.abs(b.z)
    ahead = 2006 - 26 * ramp(270, 330, a) + 14 * ramp(330, 420, a) - 0.00012 * np.clip(a - 420, 0, None) ** 2 - 70 * ramp(720, 860, a) - 0.12 * np.abs(b.y - 660)
    f = both(face(b, shape), b.x - ahead, 40)
    f = both(f, np.maximum(1840 - 60 * ramp(500, 300, a) - b.x, -9), 10)
    pocket = F.outline(rounded([(446, 700), (740, 690), (770, 640), (700, 590), (500, 578), (440, 620)], [24, 24, 24, 40, 40, 30]))
    d = np.minimum(face(b, pocket), face(b, pocket[::-1]))
    f = cut(f, np.maximum(d, ahead - 34 - b.x), 14)
    add("bumper", skin(b, f, 24000))
    b = Block((1900, 575, 430), (1985, 705, 780), 2.8)
    ah = 1994 - 0.00012 * np.clip(b.z - 420, 0, None) ** 2 - 70 * ramp(720, 860, b.z) - 0.12 * np.abs(b.y - 660) - 30
    grid = np.minimum(np.abs((b.z / 16) % 1 - 0.5) * 16, np.abs((b.y / 16) % 1 - 0.5) * 16) - 2.4
    f = both(both(np.minimum(grid, 550 - 0 * b.z), np.abs(b.x - ah) - 5, 1), np.maximum(face(b, pocket) - 2, 592 - b.z), 1)
    add("trim", pair(skin(b, f, 5000)))
    add("gloss", pair(moved(spin([(52, -4), (55, 8), (60, 9), (62, 4), (62, -20)], axis=0, sides=64), (1962, 636, 535))))
    add("chrome", pair(moved(spin([(0, -8), (12, -8), (30, -18), (44, -10), (50, 2), (53, 2)], axis=0, sides=48, crisp=0.7), (1964, 636, 535))))
    # red hooks on top
    for s in (1, -1):
        b = Block((1880, 725, s * 385 - 22), (2012, 810, s * 385 + 22), 2.6)
        q = np.hypot((b.x - 1945) / 1.15, b.y - 744)
        f = both(np.maximum(np.abs(q - 38) - 11, 735 - b.y), np.abs(b.z - s * 385) - 13, 8)
        add("tow", skin(b, f, 2200))
    # skid plate under it, and a plain plate
    b = Block((1640, 380, -540), (1990, 540, 540), 5)
    f = both(both(np.abs(b.z) - 520 + 0.35 * np.clip(520 - b.y, 0, None), b.x - 1950 + 0.5 * np.clip(520 - b.y, 0, None), 40), np.maximum(395 - b.y, np.maximum(b.y - 532, 1650 - b.x)), 14)
    add("trim", skin(b, f, 4000))
    tag(add, 2014, 640, 1)

    # ---- back ----
    gate = F.outline(rounded([(-560, 1222), (560, 1222), (560, 640), (520, 604), (-520, 604), (-560, 640)], [16, 16, 40, 40, 40, 40]))
    b = Block((-1890, 560, -620), (-1820, 1240, 620), 4.5)
    base = rear(b.y) - b.x
    f = both(base, -base - 20, 1)
    g = both(f, face(b, gate) + GAP / 2, 4)
    add("paint", skin(b, g, 9000, shape=lambda q: rear(q.y) - q.x))
    rest = both(both(f, -face(b, gate) + GAP / 2, 4), np.maximum(np.abs(b.z) - 566, 575 - b.y), 1)
    add("paint", skin(b, rest, 3000, shape=lambda q: rear(q.y) - q.x))
    # hinges, handle, and the arm that carries the spare
    for y in (1128, 868):
        add("paint", lump((-1902, y - 26, -596), (-1866, y + 26, -380), 8, 3, 1500))
        add("paint", moved(spin([(0, 34), (12, 34), (14, 32), (14, -32), (12, -34), (0, -34)], axis=1, sides=32), (-1894, y, -578)))
    add("gloss", lump((-1908, 960, 440), (-1868, 1150, 488), 12, 3, 1500))
    b = Block((-2090, 880, -210), (-1860, 1210, 210), 5)
    r = np.hypot(b.y - 1045, b.z)
    f = join(both(r - 95, np.abs(b.x + 1970) - 100, 10), both(both(np.abs(b.z) - 190, np.abs(b.y - 1045) - 140, 50), np.abs(b.x + 1885) - 16, 8), 40)
    add("dark", skin(b, f, 3500))
    # third brake light on a stalk above the spare
    add("trim", lump((-2085, 1488, -84), (-1868, 1504, 84), 6, 4, 900), lump((-2100, 1486, -84), (-2060, 1522, 84), 6, 3, 1000))
    add("red", lump((-2105, 1492, -74), (-2094, 1517, 74), 3, 2.4, 500))
    # tail lights: a square block with cut-in sides that sticks out of the corner
    b = Block((-1950, 950, 610), (-1790, 1180, 830), 3)
    u, v = b.z - 716, b.y - 1064
    waist = 14 * ramp(62, 20, np.abs(v))
    box = both(np.abs(u) - 88, np.abs(v) - 100, 26)
    shell = both(both(box, -1926 - b.x, 14), b.x + 1806, 4)
    add("trim", pair(skin(b, shell, 4500)))
    lens = both(both(both(np.abs(u + 6) - 74 + waist, np.abs(v) - 90, 18), -1938 - b.x, 8), b.x + 1915, 1)
    hole = both(np.abs(u + 6) - 34, np.abs(v) - 34, 12)
    add("red", pair(skin(b, cut(lens, hole, 3), 6000)))
    add("chrome", pair(lump((-1933, 1040, 682), (-1915, 1088, 738), 4, 2.4, 700)))
    # rear bumper
    shape = F.outline(rounded([(-876, 724), (-560, 742), (-430, 742), (-330, 690), (330, 690), (430, 742), (560, 742), (876, 724), (876, 560), (800, 486), (420, 500), (330, 540), (-330, 540), (-420, 500), (-800, 486), (-876, 560)], [40, 50, 60, 50, 50, 60, 50, 40, 60, 60, 60, 50, 50, 60, 60, 60]))
    b = Block((-2100, 475, -890), (-1690, 755, 890), 4.5)
    a = np.abs(b.z)
    back = -2070 + 40 * ramp(420, 320, a) + 70 * ramp(700, 890, a) + 0.10 * np.abs(b.y - 610)
    f = both(face(b, shape), back - b.x, 40)
    f = both(f, np.maximum(b.x + 1875 - 130 * ramp(740, 800, a), -look(b, S.outline(REAR_ARCH)) - 0), 8)
    d = np.minimum(*(face(b, F.outline(rounded([(s * 470, 700), (s * 790, 690), (s * 790, 590), (s * 740, 556), (s * 470, 566)][::s], 30))) for s in (1, -1)))
    f = cut(f, np.maximum(d, back + 10 - b.x), 10)
    add("bumper", skin(b, f, 20000))
    add("red", pair(lump((-2066, 600, 620), (-2040, 668, 728), 5, 2.8, 900)))
    tag(add, -2046, 622, -1)
    b = Block((-2120, 470, 440), (-1960, 530, 580), 2.8)
    q = np.hypot((b.x + 2050) / 1.1, (b.z - 510) / 0.95)
    add("tow", skin(b, both(np.abs(q - 40) - 11, np.abs(b.y - 498) - 12, 8), 2500))

    # ---- small things on the sides ----
    b = Block((-600, 1060, 760), (-325, 1140, 840), 2.6)
    w = half(b.x, b.y)
    f = both(both(np.abs(b.y - 1106) - 14, np.abs(b.z - w - 34) - 10, 8), np.maximum(-582 - b.x, b.x + 352), 7)
    f = np.minimum(f, both(both(np.minimum(np.abs(b.x + 552) - 26, np.abs(b.x + 376) - 20), np.abs(b.y - 1106) - 18, 6), np.maximum(w - 3 - b.z, b.z - w - 42), 6))
    add("gloss", pair(skin(b, f, 4000)))
    for y in (1086, 770):
        # strap hinges that sit on top of the panel
        for s in (1, -1):
            w = 780 - (0 if y > 760 else 0)
            add("paint", lump((160, y - 26, s * (w + 6) - 9), (296, y + 26, s * (w + 6) + 9), 5, 2.6, 1200), lump((312, y - 30, s * (w + 5) - 9), (362, y + 30, s * (w + 5) + 9), 5, 2.6, 900))
            add("paint", moved(spin([(0, 34), (11, 34), (13, 32), (13, -32), (11, -34), (0, -34)], axis=1, sides=32), (304, y, s * (w + 12))))
    # fuel door, only on the left
    cap = spin([(0, 9), (58, 9), (64, 6), (68, 10), (80, 10), (84, 6), (84, -6)], axis=2, sides=72, crisp=0.8)
    cap["pos"] = cap["pos"] + [-1675, 1066, float(half(-1675, 1066))]
    add("trim", other(cap))
    # mirrors
    mirror(add, (148, 1366, 888), (70, 94, 88), foot=(30, -112, -120), color="trim", light=None)
    # steps
    b = Block((-700, 430, 640), (720, 570, 930), 4.5)
    f = both(both(np.abs(b.y - 506 - 14 * ramp(560, 690, np.abs(b.x))) - 38, b.z - 905 + 70 * ramp(600, 690, np.abs(b.x)), 30), np.maximum(np.abs(b.x) - 682, 650 - b.z), 14)
    f = cut(f, np.maximum(np.maximum(np.abs((b.z / 22) % 1 - 0.5) * 22 - 4, 538 - b.y), np.maximum(np.abs(b.x) - 540, np.abs(b.z - 845) - 40)), 2)
    add("trim", pair(skin(b, f, 8000)))

    # ---- underneath ----
    b = Block((-1900, 300, 0), (1700, 620, 640), 13)
    f = both(np.abs(b.x + 100) - 1760, both(np.abs(b.z - 430) - 50, np.abs(b.y - 520) - 60, 12), 14)
    f = np.minimum(f, both(np.abs(b.x) - 620, np.maximum(b.z - 520, np.abs(b.y - 480) - 70), 30))
    for x in (AXLE, -AXLE):
        f = np.minimum(f, np.maximum(np.hypot(b.x - x, b.y - 415) - 46, b.z - 640))
        f = join(f, np.sqrt((b.x - x) ** 2 + (b.y - 415) ** 2 + (b.z - 60) ** 2) - 130, 50)
    add("dark", pair(skin(b, f, 6000)))
    for x in (AXLE - 120, -AXLE - 130):
        b = Block((x - 60, 380, 480), (x + 60, 900, 600), 4)
        add("tow", pair(skin(b, rod(b.x, b.y, b.z, (x, 400, 550), (x + 20, 880, 520), 26), 900)))
    b = Block((-2060, 380, -640), (-1700, 520, -420), 4)
    pipe = rod(b.x, b.y, b.z, (-1720, 452, -470), (-2030, 440, -500), 38)
    add("chrome", skin(b, cut(pipe, rod(b.x, b.y, b.z, (-1900, 445, -487), (-2050, 439, -502), 33), 1), 2500))

    done = {k: glue(*v) for k, v in parts.items() if v}
    rubber = chunky(285, 70, 17)
    # the wheels and the spare shade the body too, but they live in their own file so they can be swapped
    turned = {"pos": rubber["pos"][:, [2, 1, 0]] * [-1, 1, 1] + [-2106, 1045, 0], "nor": rubber["nor"][:, [2, 1, 0]] * [-1, 1, 1], "tri": rubber["tri"]}
    done["wheels"] = glue(turned, *[pair(moved(rubber, (x, 412, TRACK))) for x in (AXLE, -AXLE)])
    light(done, shadow=f"{out}/wrangler-shade.png")
    del done["wheels"]
    write(f"{out}/wrangler.glb", done)

    front = 86
    rim, lip, nuts = fork(17, front)
    disc, cal = brake(330, front - 70)
    write(f"{out}/wrangler-wheel.glb", light({"tire": rubber, "rim": glue(rim, barrel(17, 7.5, front)), "lip": lip, "chrome": nuts, "disc": disc, "caliper": cal,
                                              "gloss": spin([(0, front - 22), (30, front - 23), (34, front - 27), (35, front - 40)], sides=40)}, ground=-2000))


if __name__ == "__main__":
    wrangler(sys.argv[1] if len(sys.argv) > 1 else ".")
