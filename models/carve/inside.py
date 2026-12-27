# the inside of a car: seats, dash, wheel, doors, carpet and headliner, fitted to whatever body it's given. millimetres
import numpy as np

from mesh import glue, moved, other, skin, spin
from solid import Block, both, cut, join, ramp, rod


# a box with round edges, as a distance
def soft(u, v, w, half, r):
    a, b, c = (np.abs(q) - h + r for q, h in zip((u, v, w), half))
    out = np.sqrt(np.clip(a, 0, None) ** 2 + np.clip(b, 0, None) ** 2 + np.clip(c, 0, None) ** 2)
    return out + np.minimum(np.maximum(a, np.maximum(b, c)), 0) - r


# one seat, hip at zero, facing forward. old ones have a low back and no headrest
def seat(wide=530, long=500, tall=640, lean=20, head=True, bolster=42, pleat=58, step=4.4):
    b = Block((-560, -210, -wide / 2 - 30), (long + 30, tall + 330, wide / 2 + 30), step)
    z = np.abs(b.z)
    edge = ramp(wide / 2 - 135, wide / 2 - 50, z)
    # stitched channels across the middle, and a seam where the side cushions start
    seam = lambda q, size: 5 * np.exp(-((np.abs((q / size) % 1 - 0.5) * size) / 5.5) ** 2)
    middle = ramp(wide / 2 - 118, wide / 2 - 132, z)
    piping = 7 * np.exp(-((z - wide / 2 + 124) / 6) ** 2)
    # cushion: a little higher in front, with raised sides
    top = -4 + 26 * ramp(60, long - 60, b.x) + bolster * edge * ramp(long, long - 160, b.x) - seam(b.x + 20, pleat * 1.25) * middle - piping
    f = both(soft(b.x - long / 2 + 40, b.y + 90, b.z, (long / 2 + 40, 130, wide / 2), 46), b.y - top, 34)
    # back: leaned over, narrower at the top
    c, s = np.cos(np.radians(lean)), np.sin(np.radians(lean))
    u, v = b.x * c + b.y * s, -b.x * s + b.y * c
    w = wide / 2 * (1 - 0.20 * ramp(tall * 0.55, tall, v))
    front = -6 + bolster * 1.25 * ramp(w - 130, w - 45, z) * ramp(tall, tall * 0.7, v) + 16 * np.exp(-((v - 170) / 130) ** 2) - seam(v, pleat * 1.25) * middle * ramp(tall - 90, tall - 120, v) - piping * ramp(tall - 40, tall - 90, v)
    back = both(soft(u + 70, v - tall / 2 + 30, b.z * (wide / 2 / w), (130, tall / 2 + 30, wide / 2), 50), u - front, 34)
    f = join(f, back, 12)
    if head:
        f = join(f, soft(u + 58, v - tall - 108, b.z, (52, 88, 128), 40), 6)
        f = np.minimum(f, np.maximum(np.hypot(u + 62, z - 52) - 7, np.abs(v - tall) - 60))
    return skin(b, f, 26000)


# a wide back seat for two or three
def bench(wide=1160, tall=520, lean=24, step=6.0):
    b = Block((-440, -190, -wide / 2 - 20), (500, tall + 60, wide / 2 + 20), step)
    z = np.abs(b.z)
    seam = lambda q, size: 6 * np.exp(-((np.abs((q / size) % 1 - 0.5) * size) / 8) ** 2)
    dip = -26 * np.exp(-((z - wide / 4) / 170) ** 2) - 9 * np.exp(-(z / 9) ** 2)
    f = both(soft(b.x - 220, b.y + 80, b.z, (260, 120, wide / 2), 50), b.y - 14 - dip + seam(b.x, 76), 30)
    c, s = np.cos(np.radians(lean)), np.sin(np.radians(lean))
    u, v = b.x * c + b.y * s, -b.x * s + b.y * c
    back = both(soft(u + 60, v - tall / 2, b.z, (100, tall / 2, wide / 2), 50), u - 16 - dip + seam(v, 76), 30)
    return skin(b, join(f, back, 10), 16000)


# the steering wheel, facing the driver
def helm(r=182, tube=15.5, tilt=24, old=False):
    a, t = np.meshgrid(np.linspace(0, 2 * np.pi, 97), np.linspace(0, 2 * np.pi, 17), indexing="ij")
    # thumb grips on the newer ones
    fat = tube * (1 + (0 if old else 0.16) * (np.exp(-((np.abs(np.sin(a)) - 0.35) / 0.18) ** 2)))
    ring = np.stack([-fat * np.sin(t), (r + fat * np.cos(t)) * np.sin(a), (r + fat * np.cos(t)) * np.cos(a)], -1).reshape(-1, 3)
    n = np.stack([-np.sin(t), np.cos(t) * np.sin(a), np.cos(t) * np.cos(a)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(96), np.arange(16), indexing="ij")
    k = (i * 17 + j).ravel()
    tri = np.concatenate([np.stack([k, k + 17, k + 18], 1), np.stack([k, k + 18, k + 1], 1)])
    rim = {"pos": ring, "nor": n, "tri": tri}
    p = ring[tri]
    if (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * n[tri[:, 0]]).sum() < 0:
        rim["tri"] = tri[:, ::-1]
    b = Block((-20, -r, -r), (90, r, r), 3.2)
    q = np.hypot(b.y, b.z)
    if old:
        arm = both(np.minimum(np.abs(b.y + 8) - 15, np.abs(b.z) - 1e3), q - r, 4)
        f = join(both(arm, np.abs(b.x - 20 + 0.1 * q) - 5, 3), both(q - 62, np.abs(b.x - 16) - 26, 14), 14)
    else:
        arm = np.minimum(np.maximum(np.abs(b.y + 6) - 21, -99), np.maximum(np.abs(b.z) - 24, b.y))
        f = join(both(both(arm, q - r, 4), np.abs(b.x - 26 + 0.10 * q) - 9, 6), both(soft(b.x - 18, b.y + 8, b.z, (28, 62, 78), 22), q - 90, 10), 16)
        # button pads and the line around the horn
        f = cut(f, np.maximum(np.abs(soft(0 * b.x, b.y + 8, b.z, (28, 50, 64), 20)) - 1.6, b.x + 5), 1)
    f = np.minimum(f, np.maximum(np.hypot(b.y, b.z) - 34, 20 - b.x))
    middle = skin(b, f, 9000)
    c, s = np.cos(np.radians(-tilt)), np.sin(np.radians(-tilt))
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    for m in (rim, middle):
        m["pos"], m["nor"] = m["pos"] @ turn.T, m["nor"] @ turn.T
    return rim, middle


# takes the cabin out of the dark block that fills the car
def hollow(f, b, body, floor, belt, front, back, back_top, wall=90, **_):
    room = np.maximum(np.maximum(floor - b.y, body(b, wall)), np.maximum(b.x - front, back - b.x))
    room = np.minimum(room, np.maximum(belt - b.y, back_top - b.x))
    return cut(f, room, 6)


# everything you see through the windows. holes says how far a spot is from the edge of the nearest window
def cabin(add, body, holes, *, floor, belt, front, back, back_top, wall=90, hip, rear=None, wheel, dash, wide, old=False, seat_wide=530, tall=640, head=True, view=None, top=1450, stick=True):
    hx, hy, hz = hip
    wx, wy, wz = wheel
    dx, dy = dash
    # carpet, and the walls of the doors with an armrest and a pocket
    b = Block((back - 20, floor - 20, 0), (front + 20, floor + 30, wide + 20), 10)
    hump = 95 * ramp(170, 90, b.z)
    f = both(body(b, wall - 4), np.maximum(b.y - floor - 6, floor - 14 - b.y), 2)
    p = skin(b, f, 2500)
    add("carpet", p, other(p))
    b = Block((back - 10, floor + 40, wide - 330), (front + 10, belt + 10, wide + 30), 6.0)
    deep = -body(b) - wall
    along = np.maximum(b.x - front + 10, hx - 120 - b.x)
    arm = both(both(deep - 58, np.abs(b.y - belt + 205) - 24, 22), np.maximum(b.x - dx + 90, hx - 60 - b.x), 30)
    pad = both(deep - 24 + 10 * ramp(belt - 90, belt - 10, b.y), belt - 105 - b.y, 16)
    pocket = both(both(deep - 34, np.abs(b.y - floor - 150) - 62, 22), np.maximum(b.x - dx + 60, hx + 40 - b.x), 40)
    f = both(join(join(join(deep - 8, arm, 16), pad, 10), pocket, 14), -deep - 12, 1)
    f = both(f, np.maximum(along, b.y - belt + 4), 4)
    p = skin(b, f, 12000)
    add("dash", p, other(p))
    r = np.hypot(b.x - dx + 170, b.y - floor - 160)
    p = skin(b, both(np.abs(deep - 33) - 5, both(np.abs(b.y - belt + 128) - 8, np.abs(b.x - dx + 190) - 62, 8), 3), 700)
    add("frame", p, other(p))

    # seats
    s = moved(seat(seat_wide, tall=tall, head=head, bolster=20 if old else 42), (hx, hy, hz))
    add("seat", s, other(s))
    if rear:
        add("seat", moved(bench(rear[2], tall=rear[3] if len(rear) > 3 else 520), (rear[0], rear[1], 0)))
    # the middle: console, shifter and a lid to lean on
    b = Block((hx - 140, floor, -120), (front, dy - 60, 120), 5)
    rise = floor + (170 if old else 250) + 40 * ramp(hx + 260, hx + 120, b.x) + (dy - 170 - floor - 250) * ramp(dx - 130, dx + 60, b.x)
    f = both(soft(0 * b.x, 0 * b.y, b.z, (1, 1, 96), 1), np.maximum(b.y - rise, np.maximum(hx - 120 - b.x, b.x - front + 10)), 26)
    f = cut(f, np.maximum(np.maximum(np.hypot(b.x - hx - 330, np.abs(b.z) - 0) - 36, -9 - 0 * b.y), rise - 50 - b.y), 5)
    f = cut(f, np.maximum(np.abs(b.x - hx - 118) - 1.8, rise - 12 - b.y), 1)
    add("dash", skin(b, f, 9000))
    sx, sy = hx + 440, floor + (170 if old else 250)
    if stick:
        b = Block((sx - 90, sy - 20, -60), (sx + 90, sy + 190, 60), 3)
        add("seat", skin(b, both(np.hypot(b.x - sx, b.z) - 52 + 0.62 * np.clip(b.y - sy, 0, 60), np.maximum(b.y - sy - 62, sy - 10 - b.y), 10), 1200))
        add("chrome", skin(b, np.minimum(rod(b.x, b.y, b.z, (sx, sy, 0), (sx - 14, sy + 130, 0), 6), np.sqrt((b.x - sx + 16) ** 2 + ((b.y - sy - 150) / 1.15) ** 2 + b.z ** 2) - 25), 1800))
    else:
        # automatics get a stubby switch instead of a stick
        b = Block((sx - 50, sy - 20, -40), (sx + 50, sy + 70, 40), 3)
        add("gloss", skin(b, soft(b.x - sx, b.y - sy - 14, b.z, (24, 30, 17), 9), 900))

    # dash: a long pad under the windshield with a hood over the gauges
    b = Block((dx - 130, dy - 330, -wide), (front + 230, dy + 95, wide), 6.0)
    face = dx + 14 * ramp(dy - 40, dy - 200, b.y) + 50 * ramp(dy - 200, dy - 320, b.y) + 0.00006 * b.z ** 2
    lid = dy + 0.05 * (b.x - dx) - 18 * (b.z / wide) ** 2
    f = both(both(face - b.x, b.y - lid, 40), dy - 310 - b.y, 60)
    hood = both(both(np.abs(b.z - wz) - 185, b.y - dy - 52 + 0.0011 * (b.z - wz) ** 2, 40), np.maximum(dx - 62 - b.x, b.x - dx - 260), 24)
    hood = both(hood, dy - 170 - b.y, 20)
    f = join(f, hood, 26)
    # deep behind the hood's edge
    f = cut(f, both(both(np.abs(b.z - wz) - 162, np.abs(b.y - dy + 62) - 82, 40), b.x - dx - 18, 6), 6)
    # a crease the whole way across, and the glove box door
    f = cut(f, np.maximum(np.abs(b.y - dy + 128) - 2.2, face + 7 - b.x), 2)
    box = np.maximum(np.abs(np.abs(b.z + wz) - 190), np.abs(b.y - dy + 205) - 62)
    f = cut(f, np.maximum(np.maximum(np.minimum(np.abs(np.abs(b.z + wz) - 190), np.abs(np.abs(b.y - dy + 210) - 66)) - 1.8, np.maximum(np.abs(b.z + wz) - 192, np.abs(b.y - dy + 210) - 68)), face + 6 - b.x), 1)
    # air vents
    vents = [(-wz + 170, 58), (wz - 250 if abs(wz) + 250 < wide - 40 else wz - 215, 46), (-wz - 210, 52)]
    for z0, w in vents:
        hole = both(np.abs(b.z - z0) - w, np.abs(b.y - dy + 72) - 27, 10)
        f = cut(f, np.maximum(hole, b.x - face - 40), 3)
    f = both(f, body(b, 30), 8)
    add("dash", skin(b, f, 34000))
    for z0, w in vents:
        c = Block((dx - 20, dy - 108, z0 - w - 12), (dx + 90, dy - 36, z0 + w + 12), 2.6)
        fc = dx + 14 * ramp(dy - 40, dy - 200, c.y) + 0.00006 * c.z ** 2
        hole = both(np.abs(c.z - z0) - w, np.abs(c.y - dy + 72) - 27, 10)
        add("frame", skin(c, both(np.maximum(hole - 3, -hole - 3), np.abs(c.x - fc) - 3, 2), 900))
        fins = np.abs(((c.y - 0.3 * (c.x - fc)) / 13) % 1 - 0.5) * 13 - 1.6
        add("dash", skin(c, both(both(fins, hole + 2, 1), np.abs(c.x - fc - 14) - 9, 1), 1200))
    # gauges glow behind the wheel
    for z0 in (wz - 82, wz + 82):
        add("gauge", moved({**(g := spin([(0, 0), (66, 0)], axis=0, sides=48)), "pos": g["pos"] * [-1, 1, 1], "nor": g["nor"] * [-1, 1, 1], "tri": g["tri"][:, ::-1]}, (dx + 12, dy - 62, z0)))
        add("chrome", moved({**(g := spin([(65, 0), (68, 7), (72, 6), (74, -4)], axis=0, sides=48)), "pos": g["pos"] * [-1, 1, 1], "nor": g["nor"] * [-1, 1, 1], "tri": g["tri"][:, ::-1]}, (dx + 12, dy - 62, z0)))
    # a screen in the middle on new cars, a radio on old ones
    b = Block((dx - 30, dy - 190, -150), (dx + 60, dy + 30, 150), 3)
    tall_ = 34 if old else 76
    f = soft(b.x - dx + 2, b.y - dy + 84, b.z, (11, tall_, 108 if old else 132), 9)
    add("gloss", skin(b, f, 1800))
    add("screen", skin(b, soft(b.x - dx + 11, b.y - dy + 84, b.z, (3.4, tall_ - 8, 98 if old else 122), 3), 500))
    for i in (-1, 0, 1):
        add("frame", moved({**(g := spin([(0, 16), (17, 15), (20, 11), (21, 0)], axis=0, sides=32)), "pos": g["pos"] * [-1, 1, 1], "nor": g["nor"] * [-1, 1, 1], "tri": g["tri"][:, ::-1]}, (dx + 8, dy - 196, i * 62)))
    rim, mid = helm(200 if old else 182, 12 if old else 15.5, old=old)
    add("seat", moved(rim, wheel))
    add("dash", moved(mid, wheel))
    b = Block((wx, dy - 190, wz - 60), (dx + 60, wy + 20, wz + 60), 4)
    add("dash", skin(b, rod(b.x, b.y, b.z, (wx + 40, wy - 18, wz), (dx + 40, wy - 18 - 0.44 * (dx - wx), wz), 34, 42), 900))

    # the mirror on the windshield
    if view:
        vx, vy = view
        b = Block((vx - 30, vy - 45, -130), (vx + 60, vy + 60, 130), 3)
        f = np.minimum(soft(b.x - vx, b.y - vy, b.z, (13, 32, 118), 12), rod(b.x, b.y, b.z, (vx + 8, vy, 0), (vx + 48, vy + 52, 0), 9))
        add("dash", skin(b, f, 1500))
        add("mirror", skin(b, soft(b.x - vx + 13, b.y - vy, b.z, (2, 26, 111), 2), 400))

    # headliner and the inside of the posts, with room for the windows
    b = Block((back_top, belt + 4, 0), (front + 160, top, wide + 60), 8.0)
    q = body(b)
    f = both(both(q + 25, -q - 36, 1), 14 - holes(b), 3)
    f = both(f, np.maximum(belt + 8 - b.y, back_top + 10 - b.x), 2)
    p = skin(b, f, 14000)
    add("liner", p, other(p))
