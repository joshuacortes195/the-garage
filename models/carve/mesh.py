# turns carved blocks into light meshes, and writes named parts into one file. millimetres in, metres out
import json
import struct

import fast_simplification
import numpy as np
from scipy import ndimage
from skimage import measure


# the skin of a carved block, thinned out to about count triangles, with every corner facing the right way
# with a shape given, corners lying on it take their direction straight from it, so big panels reflect cleanly
def skin(block, field, count, blur=0.5, shape=None):
    field = ndimage.gaussian_filter(field.astype(np.float32), blur)
    v, f, _, _ = measure.marching_cubes(field, 0.0)
    v, f = v.astype(np.float32), f.astype(np.int32)
    for push in (2, 3, 4, 5, 7):
        if len(f) > count * 1.02:
            v, f = fast_simplification.simplify(v, f, target_count=count, agg=push)
    v = v.astype(np.float32) * block.step + block.low
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    f = f[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-5]
    g = [np.gradient(field, block.step, axis=k).astype(np.float32) for k in range(3)]
    for _ in range(3):
        n = np.stack([block.read(q, v) for q in g], axis=1)
        l = np.linalg.norm(n, axis=1, keepdims=True)
        v = v - n / np.maximum(l, 0.2) ** 2 * np.clip(block.read(field, v), -block.step, block.step)[:, None]
    n = np.stack([block.read(q, v) for q in g], axis=1)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    if shape is not None:
        v, n = exact(v, n, shape)
        return finer(tidy(flush({"pos": v, "nor": n, "tri": f.astype(np.int64)}, shape)), shape)
    return tidy({"pos": v, "nor": n, "tri": f.astype(np.int64)})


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
    flat = (np.abs(shape(Dots(mid))) < 1.5) & ((g / l * face).sum(axis=1) > 0.985)
    g, l = slope(v, shape)
    own = g / l
    t, k = np.nonzero(flat[:, None] & ((n * own).sum(axis=1)[f] < 0.9995))
    old = f[t, k]
    f = f.copy()
    f[t, k] = len(v) + np.arange(len(t))
    return {"pos": np.concatenate([v, v[old]]), "nor": np.concatenate([n, own[old]]), "tri": f}


class Dots:
    def __init__(self, p):
        self.x, self.y, self.z = p.astype(np.float64).T


def exact(v, n, shape, near=2.0, e=5.0):
    v = v.astype(np.float64)
    g, l = slope(v, shape, e)
    on = (np.abs(shape(Dots(v))) < near) & ((g / l * n).sum(axis=1) > 0.8)
    v[on] -= (g / l ** 2 * shape(Dots(v))[:, None])[on]
    n = np.where(on[:, None], g / l, n)
    return v, n


# cuts long triangles up, so shading and creases don't smear across a whole door. new corners land on the shape
def finer(p, shape, long=85.0):
    v, n, f = p["pos"], p["nor"], p["tri"]
    for _ in range(7):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        pairs, back = np.unique(e, axis=0, return_inverse=True)
        cut = np.linalg.norm(v[pairs[:, 0]] - v[pairs[:, 1]], axis=1) > long
        if not cut.any():
            break
        name = np.full(len(pairs), -1)
        name[cut] = len(v) + np.arange(cut.sum())
        a, b = pairs[cut].T
        q, m = (v[a] + v[b]) / 2, n[a] + n[b]
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)
        g, l = slope(q, shape)
        on = (np.abs(shape(Dots(q))) < 4) & ((g / l * m).sum(axis=1) > 0.95)
        q[on] -= (g / l ** 2 * shape(Dots(q))[:, None])[on]
        v, n = np.concatenate([v, q]), np.concatenate([n, np.where(on[:, None], g / l, m)])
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
        f = np.concatenate(out)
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


# soft shading: how crowded the space around every spot is, near and further out, looking at the whole car at once
def light(parts, step=25.0, ground=0.0):
    low = np.min([p["pos"].min(axis=0) for p in parts.values()], axis=0) - 600
    high = np.max([p["pos"].max(axis=0) for p in parts.values()], axis=0) + 600
    shape = np.ceil((high - low) / step).astype(int) + 1
    full = np.zeros(shape, np.float32)
    rng = np.random.default_rng(3)
    for p in parts.values():
        a, b, c = (p["pos"][p["tri"][:, k]] for k in range(3))
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        # enough dots on every triangle that no cube gets skipped
        many = np.maximum(1, np.ceil(area / (step * step) * 5)).astype(int)
        i = np.repeat(np.arange(len(a)), many)
        u, v = rng.random(len(i)), rng.random(len(i))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        q = a[i] + (b[i] - a[i]) * u[:, None] + (c[i] - a[i]) * v[:, None]
        full[tuple(((q - low) / step + 0.5).astype(int).T)] = 1
    # the ground blocks light too, unless it's too far down to matter
    g = int(np.floor((ground - low[1]) / step + 0.5))
    if g >= 0:
        full[:, max(g - 1, 0):g + 1, :] = 1
    looks = []
    for far, weight in ((45, 0.55), (110, 0.6), (240, 0.6), (480, 0.5)):
        s = far * 0.55
        blur = ndimage.gaussian_filter(full, s / step, mode="constant")
        # what a lone flat sheet would already give at that distance
        flat = np.exp(-0.5 * (far / s) ** 2) / (s / step * np.sqrt(2 * np.pi)) * 1.25
        looks.append((far, weight, blur, flat))
    for p in parts.values():
        open_ = np.ones(len(p["pos"]))
        for far, weight, blur, flat in looks:
            at = (p["pos"] + p["nor"] * far - low) / step
            seen = ndimage.map_coordinates(blur, at.T, order=1, mode="constant")
            open_ *= 1 - weight * np.clip((seen - flat) * 2.6, 0, 1)
        p["ao"] = np.clip(open_, 0, 1)
    return parts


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
