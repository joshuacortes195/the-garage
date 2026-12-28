# other front ends, hoods and wings for the skyline. carve skyline.py first, these get shaded next to its body
import pickle
import sys

import numpy as np

from mesh import glue, light, pair, skin, write
from skyline import AXLE, DOOR, F, FRONT_OPEN, GAP, GLASS, HOOD, HUB, S, SCREEN, U, above, across, body, face, half, look, shell, woven
from solid import Block, both, cut, join, ramp, rounded

# spots along the hood where each slat ends and lets the hot air out
SLATS = (1700, 1565, 1430, 1295, 1160)


# the wide fenders: 15 mm more on each side, all of it around the wheel
def wide(x, y):
    return half(x, y) + 16 * np.exp(-((x - AXLE - 20) / 340) ** 2) * ramp(690, 880, x) * ramp(940, 740, y)


def fat(b, inset=0.0):
    return body(b, inset, side=wide)


# a front end in the style of the z-tune: big stepped intakes with a blade across them, a vent ahead of each wheel, and the intercooler out in the open
def nose(add):
    door, glass_, f_open = (S.outline(o) for o in (DOOR, GLASS, FRONT_OPEN))
    lid, screen = (U.outline(o) for o in (HOOD, SCREEN))
    grille = F.outline(rounded(across((316, 674), (322, 558)), [10, 16, 16, 10]))
    # a small notch in the middle, where a plate would bolt on
    mouth = F.outline(rounded([(327, 472), (330, 288), (-330, 288), (-327, 472), (-140, 472), (-122, 458), (122, 458), (140, 472)], [16, 30, 30, 16, 6, 6, 6, 6]))
    scoop = F.outline(rounded([(742, 420), (420, 400), (374, 388), (400, 300), (446, 222), (694, 206)], [6, 60, 30, 60, 26, 6]))
    blade = F.outline(rounded([(780, 356), (340, 328), (340, 268), (780, 296)], 4))
    upper = F.outline(rounded([(668, 404), (440, 390), (436, 332), (664, 356)], [16, 14, 14, 16]))
    lower = F.outline(rounded([(642, 285), (436, 266), (436, 234), (638, 247)], [14, 10, 10, 10]))
    fog = F.outline(rounded([(682, 524), (584, 527), (583, 463), (686, 460)], [12, 12, 12, 12]))
    lamp = F.outline(rounded([(757, 668), (738, 722), (702, 742), (654, 746), (520, 726), (391, 706), (394, 628), (410, 611), (560, 608), (748, 612)], [30, 24, 40, 40, 300, 12, 14, 14, 300, 16]))
    gill = S.outline(rounded([(1764, 346), (1848, 350), (1800, 446), (1722, 538), (1696, 538), (1722, 440)], [10, 16, 160, 12, 10, 160]))
    front_of = lambda b: 1700 - b.x
    two = lambda b, o: np.minimum(face(b, o), face(b, o[::-1]))
    fender_end = lambda b: np.maximum(616 - b.y, 396 - np.abs(b.z))
    side_of = lambda b: 560 - np.abs(b.z)
    # the intakes sit in a step that gets deeper toward the wheels, the blade stands out of it
    deep = lambda b: 8 + 58 * ramp(385, 700, np.abs(b.z))

    def shape(b, inset=0.0):
        q = fat(b)
        step = np.maximum(np.maximum(two(b, scoop), front_of(b)), -q - deep(b))
        step = cut(step, np.maximum(two(b, blade), q + 0.30 * deep(b)), 6)
        q = cut(q, step, 9)
        return cut(q, np.maximum(np.maximum(look(b, gill) - 13, side_of(b)), -q - 8), 8) + inset

    # front fender, from the door to the headlight
    b = Block((640, 225, 380), (2190, 990, 940), 4.4)
    f = both(shell(b, shape=fat), np.maximum(-look(b, door) + GAP / 2, 640 - b.x), 4)
    f = both(f, np.where(b.x > 1480, fender_end(b) + GAP / 2, 377 - b.y), 3)
    f = cut(f, np.maximum(above(b, lid) - GAP, 640 - b.y), 5)
    f = cut(f, look(b, f_open), 6)
    f = cut(f, np.maximum(two(b, lamp), front_of(b)), 4)
    f = cut(f, look(b, glass_), 5)
    f = cut(f, np.maximum(above(b, screen), 900 - b.y), 5)
    f = cut(f, np.maximum(np.maximum(640 - b.x, b.x - 905), np.maximum(b.z - 660, 900 - b.y)), 2)
    add("paint", pair(skin(b, f, 20000, shape=fat)))
    b = Block((800, 670, 800), (920, 745, 910), 2.4)
    q = fat(b, -4)
    add("lens", pair(skin(b, both(both(q, -q - 12, 1), both(np.abs(b.x - 859) - 34, np.abs(b.y - 710) - 17, 7), 3), 1200)))

    # the bumper
    b = Block((1480, 190, -920), (2310, 730, 920), 4.2)
    f = shell(b, 24, shape)
    f = both(f, -above(b, lid) * np.where(b.y > 640, 1, 0) + GAP / 2 - np.where(b.y > 640, 0, 9), 4)
    f = both(f, -fender_end(b) + GAP / 2, 4)
    f = both(f, 202 - b.y, 5)
    f = cut(f, np.maximum(look(b, f_open), 480 - np.abs(b.z)), 6)
    f = cut(f, np.maximum(np.minimum(np.minimum(face(b, grille), face(b, mouth)), np.minimum(np.minimum(two(b, upper), two(b, lower)), two(b, fog))), front_of(b)), 9)
    f = cut(f, np.maximum(two(b, lamp), front_of(b)), 5)
    f = cut(f, np.maximum(look(b, gill), side_of(b)), 5)
    add("paint", skin(b, f, 60000, shape=fat))
    # wire and walls inside the intakes
    for field, box in ((upper, ((1850, 322, 425), (2240, 414, 680))), (lower, ((1850, 226, 425), (2240, 294, 652)))):
        b = Block(*box, 2.8)
        d, q = face(b, field), fat(b)
        back = q + deep(b) + 34
        add("trim", pair(skin(b, both(both(woven(b.z, b.y, 14, 9, 1.4), np.abs(back) - 3, 1), d - 3, 1), 9000)))
        add("dark", pair(skin(b, both(np.abs(back + 22) - 5, d - 6, 1), 1500)))
        add("paint", pair(skin(b, both(both(q + deep(b) + 6, -back - 16, 1), np.maximum(-d - 4, d - 7), 2), 4000)))
    b = Block((1660, 330, 700), (1880, 556, 930), 2.8)
    d, q = look(b, gill), fat(b)
    add("trim", pair(skin(b, both(both(woven(b.x * 0.9, b.y, 14, 9, 1.4), np.abs(q + 26) - 3, 1), d - 3, 1), 8000)))
    add("dark", pair(skin(b, both(np.abs(q + 37) - 3, d - 4, 1), 1500)))
    # fog lamps, ribbed glass in a dark bowl
    b = Block((1980, 445, 565), (2240, 542, 705), 2.6)
    d, q = face(b, fog), fat(b)
    add("gloss", pair(skin(b, both(both(q + 5, -q - 40, 1), np.maximum(d + 1, -d - 6), 2), 3000)))
    add("chrome", pair(skin(b, both(np.abs(q + 34) - 4, d + 3, 1), 900)))
    add("lens", pair(skin(b, both(both(q + 9, -q - 15, 1), d + 6, 2), 1500)))
    # the painted wall of the middle opening, and the intercooler behind it: flat tubes between two tanks
    b = Block((2060, 262, -350), (2310, 500, 350), 4)
    d, q = face(b, mouth), fat(b)
    add("paint", skin(b, both(both(q + 8, -q - 88, 1), np.maximum(-d - 4, d - 10), 2), 7000))
    b = Block((2095, 268, -350), (2165, 492, 350), 2.4)
    rows = np.abs((b.y - 280) % 13 - 6.5) - 3.2
    tubes = both(both(rows, np.abs(b.x - 2130) - 18, 2.5), np.maximum(np.abs(b.z) - 292, np.abs(b.y - 380) - 100), 1)
    add("frame", skin(b, tubes, 26000))
    tanks = both(both(np.abs(np.abs(b.z) - 312) - 24, np.abs(b.x - 2130) - 26, 14), np.abs(b.y - 380) - 104, 14)
    add("frame", skin(b, tanks, 5000))
    # the thin folded fins between the tubes
    fins = b.x - 2141 + 5 * np.abs((b.z / 7) % 2 - 1)
    add("fin", skin(b, both(both(fins, 2126 - b.x, 1), np.maximum(np.abs(b.z) - 290, np.abs(b.y - 380) - 98), 1), 30000))
    # a carbon splitter in two layers
    b = Block((1660, 145, -920), (2340, 222, 920), 3.8)
    a = np.abs(b.z) / 1000
    reach = 2272 - 120 * a ** 2 - 520 * a ** 4
    out = np.abs(b.z) - wide(b.x, np.float32(240))
    f = both(both((b.x - reach) * 0.88, out - 8, 60), np.abs(b.y - 180 + 0.012 * (b.x - 1900)) - 9, 5)
    f = np.minimum(f, both(both((b.x - reach + 26) * 0.88, out + 16, 60), np.abs(b.y - 200) - 9, 4))
    f = both(f, 1690 - b.x, 4)
    add("carbon", skin(b, cut(f, np.maximum(look(b, f_open), 480 - np.abs(b.z)), 4), 12000))


# a vented hood: five slats, each one lifts toward the back and leaves a gap for hot air
def hood(add):
    lid = U.outline(HOOD)

    def lift(b):
        tall, start = 0.0 * b.x, 1885
        for end in SLATS:
            u = np.clip((start - b.x) / (start - end), 0, 1)
            tall = np.where((b.x <= start) & (b.x > end), (3 if start < 1885 else 0) + (19 if start < 1885 else 22) * u ** 1.2, tall)
            start = end
        return tall
    across_ = lambda b: 296 + 0.03 * (1885 - b.x)

    b = Block((740, 640, -730), (2170, 1020, 730), 3.9)
    q, tall = body(b), lift(b)
    side = np.abs(b.z) - across_(b)
    f = q - tall * ramp(5, -5, side)
    f = both(f, -q - 20, 1)
    f = both(f, above(b, lid) + GAP / 2, 4)
    f = both(f, 640 - b.y, 2)
    for end in SLATS:
        f = cut(f, np.maximum(np.maximum(0.5 - q, q - tall + 5), np.maximum(np.abs(b.x - end - 20) - 26, side + 12)), 1.5)
    # a groove outside the slats, so the raised part has an edge
    f = cut(f, np.maximum(np.maximum(np.abs(side - 9) - 3, -q - 3), np.maximum(b.x - 1885, 1160 - b.x)), 4)
    add("hood", skin(b, f, 60000, shape=body))


# a big carbon wing on two cut out stands, 1,600 mm wide
def wing(add):
    lead = lambda b: -1905 + 26 * ramp(400, 270, np.abs(b.z))
    b = Block((-2215, 1185, -802), (-1865, 1310, 802), 3.4)
    t = np.clip((lead(b) - b.x) / (lead(b) + 2190), 0, 1)
    # the middle third rides higher at the front, so it meets the air coming off the roof
    mid = 1222 + 36 * t ** 1.7 + 20 * ramp(400, 270, np.abs(b.z)) * (1 - t) ** 1.2
    thick = 1.6 + 26 * np.sqrt(t + 0.004) * (1 - t) ** 1.15
    f = both((np.abs(b.y - mid) - thick) * 0.92, np.maximum(b.x - lead(b), -2190 - b.x), 4)
    # a small lip standing on the back edge
    f = np.minimum(f, both(np.abs(b.x + 2187) - 2.2, np.abs(b.y - mid - 6) - 8, 1))
    add("carbon", skin(b, both(f, np.abs(b.z) - 797, 1), 26000))
    plate = S.outline(rounded([(-1872, 1262), (-2212, 1292), (-2212, 1240), (-2180, 1096), (-1985, 1096), (-1884, 1210)], [10, 10, 20, 24, 40, 30]))
    b = Block((-2225, 1085, 790), (-1860, 1302, 812), 1.9)
    add("carbon", pair(skin(b, both(look(b, plate), np.abs(b.z - 800) - 3.4, 2), 5000)))
    # the stands: a tall letter a with a bar across, on a foot that follows the trunk
    legs = S.outline(rounded([(-1868, 900), (-1908, 900), (-1992, 1128), (-2032, 1128), (-2072, 900), (-2112, 900), (-2084, 1150), (-2084, 1232), (-1966, 1232), (-1966, 1150)], [2, 2, 14, 14, 2, 2, 30, 8, 8, 30]))
    b = Block((-2135, 895, 385), (-1840, 1240, 475), 2.6)
    q = body(b)
    d = look(b, legs)
    d = np.minimum(d, np.maximum(np.abs(b.y - 1030) - 9, np.abs(b.x + 2005) - 68))
    # slots near the top set the angle
    for y in (1172, 1200):
        d = np.maximum(d, -(np.hypot(np.clip(np.abs(b.x + 2025) - 26, 0, None), b.y - y) - 6))
    up = both(np.maximum(d, -q - 2), np.abs(b.z - 430) - 4.5, 2)
    foot = both(both(np.abs(q - 2) - 5, np.abs(b.z - 430) - 30, 3), np.abs(b.x + 1990) - 134, 3)
    for x in (-1880, -2100):
        for z in (410, 450):
            foot = np.minimum(foot, both(np.hypot(b.x - x, b.z - z) - 7, np.abs(q - 8) - 4, 1.5))
    add("trim", pair(skin(b, join(up, foot, 5), 14000)))


KIT = {"nose": ("skyline-ztune", nose), "hood": ("skyline-vented", hood), "wing": ("skyline-gtwing", wing)}

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    with open(f"{out}/skyline.pkl", "rb") as f:
        whole = pickle.load(f)
    for spot in sys.argv[2:] or KIT:
        name, build = KIT[spot]
        new = {}
        build(lambda part, *p: new.setdefault(part, []).extend(p))
        new = {k: glue(*v) for k, v in new.items()}
        # the rest of the car stands around it, minus the part it takes the place of
        around = {f"car {k}": v for k, v in whole.items() if not k.startswith(spot + ":") and k not in ("glass", "cover", "beam")}
        light({**around, **new}, floor=f"{out}/skyline-shade.png", only=new)
        write(f"{out}/{name}.glb", new)
