# keeps edges crisp. a carved block only knows its shape on a grid, so every edge comes out chewed and soft.
# this finds the flat and round faces again, pulls the edges between them straight, and lets each side of an edge face its own way
import numpy as np
from scipy import sparse


def facing(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    l = np.linalg.norm(n, axis=1)
    return n / np.maximum(l, 1e-12)[:, None], l / 2


# which triangles share an edge, as pairs
def beside(f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1).astype(np.int64)
    key, who = e[:, 0] * (f.max() + 1) + e[:, 1], np.tile(np.arange(len(f)), 3)
    o = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[o][1:] == key[o][:-1])
    a, b = who[o][same], who[o][same + 1]
    return np.concatenate([a, b]), np.concatenate([b, a])


# straightens a fresh mesh. step is how big the cubes were, reach how far a corner may move, in cubes
def straighten(v, f, step, rounds=14, reach=1.3, close=0.36):
    v = v.astype(np.float64)
    a, b = beside(f)
    n, area = facing(v, f)
    first = n.copy()
    for _ in range(rounds):
        # neighbors that face about the same way pull a triangle along, ones around a corner don't
        w = area[b] * np.exp(-((n[a] - n[b]) ** 2).sum(axis=1) / (2 * close ** 2))
        s = n * area[:, None] + np.stack([np.bincount(a, w * n[b, k], len(f)) for k in range(3)], axis=1)
        n = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-12)
    # never let one turn all the way around
    n = np.where((n * first).sum(axis=1, keepdims=True) > 0.2, n, first)
    start, who, corner = v.copy(), np.repeat(np.arange(len(f)), 3), f.ravel()
    many = np.maximum(np.bincount(corner, minlength=len(v)), 1)[:, None]
    for _ in range(24):
        # each corner slides until it lies on all the faces around it
        mid = v[f].mean(axis=1)
        off = ((mid[who] - v[corner]) * n[who]).sum(axis=1)[:, None] * n[who]
        v = v + np.stack([np.bincount(corner, off[:, k], len(v)) for k in range(3)], axis=1) / many
        d = v - start
        l = np.linalg.norm(d, axis=1, keepdims=True)
        v = start + d * np.minimum(1, reach * step / np.maximum(l, 1e-12))
    return iron(v, f, n, step).astype(np.float32)


# runs along every sharp edge and takes the little stair steps out of it, without making it any shorter
def iron(v, f, n, step, angle=34, rounds=220, most=1.6):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1).astype(np.int64)
    key, who = e[:, 0] * (int(f.max()) + 1) + e[:, 1], np.tile(np.arange(len(f)), 3)
    o = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[o][1:] == key[o][:-1])
    one, two = who[o][same], who[o][same + 1]
    line = e[o][same][(n[one] * n[two]).sum(axis=1) < np.cos(np.radians(angle))]
    if not len(line):
        return v
    count = len(v)
    mean = lambda a, b, q: np.stack([np.bincount(a, q[b, k], count) for k in range(3)], axis=1) / np.maximum(np.bincount(a, minlength=count), 1)[:, None]
    # only the spots on an edge take part
    spots, back = np.unique(line, return_inverse=True)
    back = back.reshape(-1, 2)
    a, b = np.concatenate([back[:, 0], back[:, 1]]), np.concatenate([back[:, 1], back[:, 0]])
    many = np.bincount(a, minlength=len(spots))
    on = many >= 2
    walk = sparse.csr_matrix((1.0 / many[a], (a, b)), shape=(len(spots), len(spots)))
    first = v[spots]
    p = first.copy()
    for i in range(rounds):
        # a step in, then a slightly bigger step back out, so round corners keep their size
        for k in (0.6, -0.615):
            p = p + k * on[:, None] * (walk @ p - p)
        d = p - first
        l = np.linalg.norm(d, axis=1, keepdims=True)
        p = first + d * np.minimum(1, most * step / np.maximum(l, 1e-12))
    v = v.copy()
    v[spots] = p
    on = np.zeros(count, bool)
    on[spots] = True
    # the corners next to an edge spread out again, each one staying on its own face
    pairs = np.unique(e, axis=0)
    a, b = np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]])
    near = np.bincount(a, on[b], count) > 0
    near = (np.bincount(a, near[b], count) > 0) & ~on
    up = np.stack([np.bincount(f.ravel(), np.repeat(n[:, k], 3), count) for k in range(3)], axis=1)
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)
    for _ in range(6):
        d = mean(a, b, v) - v
        d -= (d * up).sum(axis=1, keepdims=True) * up
        v = np.where(near[:, None], v + 0.6 * d, v)
    return v


# splits corners along every real edge. smooth_ is which way each spot faces when nothing sharp is near it
def split(v, f, smooth_, angle=32):
    n, area = facing(v, f)
    corner, who = f.ravel(), np.repeat(np.arange(len(f)), 3)
    spots = sparse.csr_matrix((np.ones(len(corner)), (np.arange(len(corner)), corner)), shape=(len(corner), len(v)))
    # how far the triangles around a spot lean away from its own direction
    lean = (n[who] * smooth_[corner]).sum(axis=1)
    worst = np.ones(len(v))
    big = area[who] > 1e-5
    np.minimum.at(worst, corner[big], lean[big])
    edge = worst < np.cos(np.radians(angle * 0.62))
    mine = np.flatnonzero(edge[corner])
    out = smooth_[corner].copy()
    if len(mine):
        # every corner on an edge takes the average of the triangles on its own side
        near = (spots[mine] @ spots[mine].T).tocoo()
        i, j = mine[near.row], mine[near.col]
        ok = (n[who[i]] * n[who[j]]).sum(axis=1) > np.cos(np.radians(angle))
        i, j = i[ok], j[ok]
        s = np.stack([np.bincount(i, area[who[j]] * n[who[j], k], len(corner)) for k in range(3)], axis=1)
        l = np.linalg.norm(s, axis=1, keepdims=True)
        out[mine] = np.where(l[mine] > 1e-9, s[mine] / np.maximum(l[mine], 1e-12), n[who[mine]])
    # corners that ended up the same become one again
    key = np.column_stack([corner, np.round(out * 60).astype(np.int64)])
    _, keep, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return v[corner[keep]], out[keep], back.reshape(-1, 3)
