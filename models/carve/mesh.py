# turns carved blocks into light meshes, and writes named parts into one file. millimetres in, metres out
import os
import json
import struct

import fast_simplification
import numpy as np
from scipy import ndimage
from skimage import measure

from sharp import facing, split as part, straighten


# the skin of a carved block, thinned out to about count triangles, with every corner facing the right way
# with a shape given, corners lying on it take their direction straight from it, so big panels reflect cleanly
def skin(block, field, count, blur=0.5, shape=None):
    field = ndimage.gaussian_filter(field.astype(np.float32), min(blur, 0.3))
    count = int(count * 1.25)
    v, f, _, _ = measure.marching_cubes(field, 0.0)
    v, f = straighten(v, f, 1.0), f.astype(np.int32)
    for push in (2, 3, 4, 5, 7):
        if len(f) > count * 1.02:
            v, f = fast_simplification.simplify(v, f, target_count=count, agg=push)
    v = v.astype(np.float32) * block.step + block.low
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    f = f[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-5]
    g = [np.gradient(field, block.step, axis=k).astype(np.float32) for k in range(3)]
    n = np.stack([block.read(q, v) for q in g], axis=1)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    if shape is not None:
        v = settle(v, f, shape)
    v, n, f = part(v, f.astype(np.int64), n, 38)
    p = {"pos": v, "nor": n, "tri": f}
    return p if shape is None else finer(flush(p, shape), shape)


# every corner of a triangle that lies on the panel lands exactly on it, the ones along its rim too
def settle(v, f, shape):
    v = v.astype(np.float64)
    face, _ = facing(v, f)
    mid = v[f].mean(axis=1)
    g, l = slope(mid, shape)
    flat = (np.abs(shape(Dots(mid))) < 3.5) & ((g / l * face).sum(axis=1) > 0.8)
    on = np.zeros(len(v), bool)
    on[f[flat]] = True
    for _ in range(2):
        g, l = slope(v[on], shape)
        v[on] -= g / l ** 2 * np.clip(shape(Dots(v[on])), -4, 4)[:, None]
    return v


# which way a shape faces at a few spots
def slope(v, shape, e=5.0):
    g = np.stack([shape(Dots(v + e * k)) - shape(Dots(v - e * k)) for k in np.eye(3)], axis=1) / (2 * e)
    return g, np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)


# a triangle that lies on the panel is lit like the panel all the way to its edge, even next to a rounded rim
def flush(p, shape):
    v, n, f = p["pos"], p["nor"], p["tri"]
    face = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-9)
    mid = v[f].mean(axis=1)
    g, l = slope(mid, shape)
    flat = (np.abs(shape(Dots(mid))) < 1.5) & ((g / l * face).sum(axis=1) > 0.8)
    g, l = slope(v, shape)
    own = g / l
    t, k = np.nonzero(flat[:, None] & ((n * own).sum(axis=1)[f] < 0.99995))
    old = f[t, k]
    f = f.copy()
    f[t, k] = len(v) + np.arange(len(t))
    return {"pos": np.concatenate([v, v[old]]), "nor": np.concatenate([n, own[old]]), "tri": f}


class Dots:
    def __init__(self, p):
        self.x, self.y, self.z = p.astype(np.float64).T


# puts a new corner in the middle of every edge that cut picks, and rebuilds the triangles around it.
# gives back the new triangles and which two corners each new one sits between
def split(f, pairs, back, cut, count):
    name = np.full(len(pairs), -1)
    name[cut] = count + np.arange(cut.sum())
    s = name[back.reshape(-1)].reshape(3, -1).T
    out = [f[(s < 0).all(axis=1)]]
    # turn each triangle so its cut edges come first, then there are only three cases
    k = (s >= 0).sum(axis=1)
    for i in range(3):
        r = [i, (i + 1) % 3, (i + 2) % 3]
        one = (k == 1) & (s[:, i] >= 0)
        x, y, z = f[one][:, r].T
        u = s[one][:, i]
        out += [np.stack([x, u, z], 1), np.stack([u, y, z], 1)]
        two = (k == 2) & (s[:, r[2]] < 0)
        x, y, z = f[two][:, r].T
        u, w = s[two][:, r[0]], s[two][:, r[1]]
        out += [np.stack([u, y, w], 1), np.stack([x, u, w], 1), np.stack([x, w, z], 1)]
    three = k == 3
    x, y, z = f[three].T
    u, w, o = s[three].T
    out += [np.stack([x, u, o], 1), np.stack([u, y, w], 1), np.stack([o, w, z], 1), np.stack([u, w, o], 1)]
    return np.concatenate(out), pairs[cut].T


def edges(f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0, return_inverse=True)


# cuts long triangles up, so shading and creases don't smear across a whole door. new corners land on the shape
def finer(p, shape, long=85.0):
    v, n, f = p["pos"], p["nor"], p["tri"]
    for _ in range(7):
        pairs, back = edges(f)
        cut = np.linalg.norm(v[pairs[:, 0]] - v[pairs[:, 1]], axis=1) > long
        if not cut.any():
            break
        f, (a, b) = split(f, pairs, back, cut, len(v))
        q, m = (v[a] + v[b]) / 2, n[a] + n[b]
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)
        g, l = slope(q, shape)
        on = (np.abs(shape(Dots(q))) < 4) & ((g / l * m).sum(axis=1) > 0.95)
        q[on] -= (g / l ** 2 * shape(Dots(q))[:, None])[on]
        v, n = np.concatenate([v, q]), np.concatenate([n, np.where(on[:, None], g / l, m)])
    return {"pos": v, "nor": n, "tri": f}


# a plain box with rounded edges, for bars and strips
def brick(low, high, r, m=2):
    low, high = np.asarray(low, float), np.asarray(high, float)
    r = min(r, (high - low).min() / 2 - 1e-3)
    w = np.concatenate([np.linspace(-1, 0, m + 1), np.linspace(0, 1, m + 1)])
    side = np.concatenate([-np.ones(m + 1), np.ones(m + 1)])
    pos, nor, tri, base = [], [], [], 0
    k = len(w)
    for axis in range(3):
        for s in (-1, 1):
            a, b = [(1, 2), (2, 0), (0, 1)][axis]
            i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
            n, c = np.zeros((k, k, 3)), np.zeros((k, k, 3))
            n[..., axis], n[..., a], n[..., b] = s, w[i], w[j]
            n /= np.linalg.norm(n, axis=2, keepdims=True)
            c[..., axis], c[..., a], c[..., b] = s, side[i], side[j]
            pos.append(((low + high) / 2 + c * ((high - low) / 2 - r) + n * r).reshape(-1, 3))
            nor.append(n.reshape(-1, 3))
            q = lambda x, y: base + x * k + y
            i, j = i[:-1, :-1], j[:-1, :-1]
            f = np.concatenate([np.stack([q(i, j), q(i + 1, j), q(i + 1, j + 1)], -1).reshape(-1, 3), np.stack([q(i, j), q(i + 1, j + 1), q(i, j + 1)], -1).reshape(-1, 3)])
            tri.append(f if s > 0 else f[:, ::-1])
            base += k * k
    return {"pos": np.concatenate(pos), "nor": np.concatenate(nor), "tri": np.concatenate(tri)}

# where a triangle turns far away from its corners' directions, it gets its own corners, so sharp edges stay sharp
def tidy(p, limit=0.8):
    v, n, f = p["pos"], p["nor"], p["tri"]
    face = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-9)
    off = (n[f] * face[:, None]).sum(axis=2) < limit
    t, k = np.nonzero(off)
    new = len(v) + np.arange(len(t))
    f = f.copy()
    old = f[t, k]
    f[t, k] = new
    return {"pos": np.concatenate([v, v[old]]), "nor": np.concatenate([n, face[t]]), "tri": f}


# a shape spun around an axis. profile is (radius, along) pairs, from the middle of the front face outward and then back.
# corners between flat pieces stay crisp
def spin(profile, axis=2, at=(0, 0, 0), sides=96, crisp=0.5):
    p = np.asarray(profile, float)
    d = np.diff(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    side = np.column_stack([-d[:, 1], d[:, 0]])
    a = np.linspace(0, 2 * np.pi, sides + 1)
    pos, nor, tri, base = [], [], [], 0
    for i in range(len(p) - 1):
        n0 = side[i - 1] + side[i] if i and side[i - 1] @ side[i] > crisp else side[i]
        n1 = side[i + 1] + side[i] if i < len(side) - 1 and side[i + 1] @ side[i] > crisp else side[i]
        for q, n in ((p[i], n0), (p[i + 1], n1)):
            n = n / np.linalg.norm(n)
            pos.append(np.column_stack([q[0] * np.cos(a), q[0] * np.sin(a), np.full(len(a), q[1])]))
            nor.append(np.column_stack([n[0] * np.cos(a), n[0] * np.sin(a), np.full(len(a), n[1])]))
        k = np.arange(sides)
        lo, hi = base + k, base + sides + 1 + k
        tri.append(np.concatenate([np.stack([lo, lo + 1, hi], 1), np.stack([hi, lo + 1, hi + 1], 1)]))
        base += 2 * (sides + 1)
    pos, nor, tri = np.concatenate(pos), np.concatenate(nor), np.concatenate(tri)
    c = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    turn = (c * nor[tri].sum(axis=1)).sum(axis=1) < 0
    tri[turn] = tri[turn][:, ::-1]
    order = {2: (0, 1, 2), 0: (2, 0, 1), 1: (1, 2, 0)}[axis]
    return {"pos": pos[:, order] + np.asarray(at, float), "nor": nor[:, order], "tri": tri}


def glue(*parts):
    out, base = {k: [] for k in ("pos", "nor", "tri")}, 0
    for p in parts:
        out["pos"].append(p["pos"])
        out["nor"].append(p["nor"])
        out["tri"].append(np.asarray(p["tri"]) + base)
        base += len(p["pos"])
    return {k: np.concatenate(v) for k, v in out.items()}


# the same part on the other side of the car, or both together
def other(p):
    s = np.array([1, 1, -1.0])
    return {"pos": p["pos"] * s, "nor": p["nor"] * s, "tri": np.asarray(p["tri"])[:, ::-1]}


def pair(p):
    return glue(p, other(p))


def moved(p, by):
    return {**p, "pos": p["pos"] + np.asarray(by, float)}


# directions spread evenly over a half ball, more of them straight up, like light falling on a surface
def fan(count, seed=0):
    k = np.arange(count) + 0.5
    r, t = np.sqrt(k / count), k * 2.399963 + seed
    return np.column_stack([r * np.cos(t), r * np.sin(t), np.sqrt(1 - r * r)]).astype(np.float32)


# turns the fan so it points along each direction
def around(n, d):
    s = np.where(n[:, 2] >= 0, 1.0, -1.0)
    a = -1 / (s + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    u = np.column_stack([1 + s * n[:, 0] ** 2 * a, s * b, -s * n[:, 0]])
    w = np.column_stack([b, s + n[:, 1] ** 2 * a, -n[:, 1]])
    return (u[:, None] * d[None, :, :1] + w[:, None] * d[None, :, 1:2] + n[:, None] * d[None, :, 2:]).astype(np.float32)


# the glass lets light in, so it never blocks
CLEAR = ("glass", "cover", "beam")
# how much floor the shadow picture covers, and its size
SHADE = (3600.0, 2200.0, 720, 440)


# real shading: follows rays of light from every spot on the car and counts how many get out.
# with shadow set, also works out the shadow on the floor and saves it there. floor reads one that's already saved,
# and only picks which parts get shaded, the rest just stand in the way
def light(parts, ground=0.0, rays=160, shadow=None, floor=None, only=None):
    # fewer rays for a quick look
    rays = int(os.environ.get("RAYS", rays))
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh
    scene = rtcore_scene.EmbreeScene()
    TriangleMesh(scene, np.concatenate([p["pos"][p["tri"]] for k, p in parts.items() if k not in CLEAR]).astype(np.float32))
    lit = None
    if shadow:
        lx, lz, w, h = SHADE
        x, z = np.meshgrid((np.arange(w) + 0.5) / w * 2 * lx - lx, (np.arange(h) + 0.5) / h * 2 * lz - lz)
        spots = np.column_stack([x.ravel(), np.full(x.size, ground + 0.5), z.ravel()]).astype(np.float32)
        up = np.zeros_like(spots)
        up[:, 1] = 1
        lit = trace(scene, spots, up, fan(rays * 2), None).reshape(h, w)
        lit = ndimage.gaussian_filter(lit, 1.0)
        from PIL import Image
        # it fades to plain floor before the picture ends
        edge = np.minimum(np.minimum(x + lx, lx - x), np.minimum(z + lz, lz - z)) / 500
        Image.fromarray(np.uint8(np.round((1 + (lit - 1) * np.clip(edge, 0, 1)) * 255))).save(shadow, optimize=True)
    if floor:
        from PIL import Image
        lit = np.asarray(Image.open(floor), np.float32) / 255
    def look(v, n):
        # triangles often share a spot, each one only gets traced once
        v = v.astype(np.float32)
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        key = np.round(np.column_stack([v * 4, n * 50])).astype(np.int32)
        _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
        return trace(scene, v[first] + n[first].astype(np.float32) * 2.5, n[first], fan(rays), (ground, lit))[back.reshape(-1)]
    for name, p in parts.items():
        if only is not None and name not in only:
            continue
        v, n, f = p["pos"], p["nor"], np.asarray(p["tri"])
        # a big flat face only has corners at its dark edges, so it gets some in the middle first
        for _ in range(6):
            pairs, back = edges(f)
            cut = np.linalg.norm(v[pairs[:, 0]] - v[pairs[:, 1]], axis=1) > 60
            if name in ("dark", "carpet", "wheels") or not cut.any():
                break
            f, (a, b) = split(f, pairs, back, cut, len(v))
            m = n[a] + n[b]
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)
            v, n = np.concatenate([v, (v[a] + v[b]) / 2]), np.concatenate([n, m])
        ao = look(v, n)
        # where the light changes fast along an edge, add a corner and look again, so shadows don't come out as spikes
        for _ in range(8):
            pairs, back = edges(f)
            cut = (np.abs(ao[pairs[:, 0]] - ao[pairs[:, 1]]) > 0.14) & (np.linalg.norm(v[pairs[:, 0]] - v[pairs[:, 1]], axis=1) > 9)
            if name in ("dark", "carpet") or not cut.any():
                break
            f, (a, b) = split(f, pairs, back, cut, len(v))
            q, m = (v[a] + v[b]) / 2, n[a] + n[b]
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)
            v, n, ao = np.concatenate([v, q]), np.concatenate([n, m]), np.concatenate([ao, look(q, m)])
        p.update(pos=v, nor=n, tri=f, ao=ao)
    return parts


def trace(scene, at, nor, d, floor, chunk=12000):
    out = np.zeros(len(at), np.float32)
    for i in range(0, len(at), chunk):
        o = np.repeat(at[i:i + chunk], len(d), axis=0)
        w = around(nor[i:i + chunk], d).reshape(-1, 3)
        hit = scene.run(o, w, query="DISTANCE")
        # something far away blocks less than something close
        seen = np.where(hit > 1e6, 1.0, np.clip((hit - 500) / 3500, 0, 1) ** 1.5)
        if floor is not None:
            # rays that reach the floor bring back what the floor bounces, less under the car
            y = np.where(w[:, 1] < -1e-3, (o[:, 1] - floor[0]) / np.maximum(-w[:, 1], 1e-3), 1e9)
            down = y < hit
            bounce = np.full(len(o), 0.9, np.float32)
            if floor[1] is not None:
                q = o + w * np.minimum(y, 9e4)[:, None]
                lx, lz, fw, fh = SHADE
                a, b = ((q[:, 0] + lx) / 2 / lx * fw).astype(int), ((q[:, 2] + lz) / 2 / lz * fh).astype(int)
                on = (a >= 0) & (a < fw) & (b >= 0) & (b < fh)
                bounce[on] = 0.9 * floor[1][b[on], a[on]]
            seen = np.where(down, bounce, seen)
        out[i:i + chunk] = seen.reshape(-1, len(d)).mean(axis=1)
    return out


def write(path, parts):
    blob, views, accessors, meshes, nodes, mats = bytearray(), [], [], [], [], []

    def put(data, kind, comp, count, norm=False, stride=None, target=34962, **more):
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target, **({"byteStride": stride} if stride else {})})
        blob.extend(data)
        accessors.append({"bufferView": len(views) - 1, "componentType": comp, "count": count, "type": kind, **({"normalized": True} if norm else {}), **more})
        return len(accessors) - 1
    pad = lambda a: np.column_stack([a, np.zeros(len(a), a.dtype)])
    for name, p in parts.items():
        v = p["pos"] * 0.001
        mid = (v.max(axis=0) + v.min(axis=0)) / 2
        half = np.abs(v - mid).max()
        q = np.round((v - mid) / half * 32767).astype(np.int16)
        n = p["nor"] / np.maximum(np.linalg.norm(p["nor"], axis=1, keepdims=True), 1e-9)
        ao = np.round(np.clip(p.get("ao", np.ones(len(q))), 0, 1) * 255).astype(np.uint8)
        idx = np.asarray(p["tri"]).astype(np.uint16 if len(q) < 65536 else np.uint32)
        # directions keep 16 bits, a big flat door shows every step in its reflections
        at = {"POSITION": put(pad(q).tobytes(), "VEC3", 5122, len(q), True, 8, min=q.min(axis=0).tolist(), max=q.max(axis=0).tolist()),
              "NORMAL": put(pad(np.round(n * 32767).astype(np.int16)).tobytes(), "VEC3", 5122, len(q), True, 8),
              "COLOR_0": put(np.column_stack([ao, ao, ao, np.full(len(ao), 255, np.uint8)]).tobytes(), "VEC4", 5121, len(q), True, 4)}
        tri = put(idx.tobytes(), "SCALAR", 5123 if idx.dtype == np.uint16 else 5125, idx.size, target=34963)
        mats.append({"name": name, "pbrMetallicRoughness": {}})
        meshes.append({"name": name, "primitives": [{"attributes": at, "indices": tri, "material": len(mats) - 1}]})
        nodes.append({"name": name, "mesh": len(meshes) - 1, "translation": mid.tolist(), "scale": [float(half)] * 3})
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes, "materials": mats, "accessors": accessors, "bufferViews": views,
           "buffers": [{"byteLength": len(blob) + (-len(blob) % 4)}], "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"]}
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob.extend(b"\0" * (-len(blob) % 4))
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    print(path.split("/")[-1], sum(len(p["tri"]) for p in parts.values()), "triangles", (28 + len(text) + len(blob)) // 1024, "KB")
