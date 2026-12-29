# marks the pieces of a finished car that step aside when you swap a part: the front bumper and the hardtop of the jeep, for example.
# it only splits the lists of triangles, nothing moves. use: python spots.py folder [cars]
import json
import struct
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

KIND = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
# a spot, the box its pieces sit in from low to high (x and y), and which parts count. none means all of them
RULES = {
    "raptor": [("bumper", (2150, 2900, 380, 835), None)],
    "wrangler": [("bumper", (1700, 2100, 480, 800), None),
                 ("top", (-1870, 40, 1225, 1900), ("roof", "glass", "rubber", "trim")), ("top", (-1870, 480, 1225, 1900), ("liner",))],
    "c8": [("wing", (-2200, -1600, 880, 1100), ("wing",))],
}
# the glass in the doors stays when the top comes off
KEEP = {"wrangler": lambda low, high: low[0] > -600 and low[1] > 1290 and high[0] < 200}


def view(doc, raw, base, k, wide):
    a = doc["accessors"][k]
    v = doc["bufferViews"][a["bufferView"]]
    t = np.dtype(KIND[a["componentType"]])
    return np.ndarray((a["count"], wide), t, raw, base + v.get("byteOffset", 0) + a.get("byteOffset", 0), (v.get("byteStride", wide * t.itemsize), t.itemsize))


# which connected piece every corner belongs to, and how big each piece is
def pieces(v, t):
    k = np.unique(np.round(v, 1), axis=0, return_inverse=True)[1].reshape(-1)
    f = k[t]
    c = connected_components(coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), shape=(k.max() + 1,) * 2), directed=False)[1][k]
    low, high = np.full((c.max() + 1, 3), 1e9), np.full((c.max() + 1, 3), -1e9)
    for a in range(3):
        np.minimum.at(low[:, a], c, v[:, a])
        np.maximum.at(high[:, a], c, v[:, a])
    return c, low, high


def mark(path, car):
    raw = bytearray(open(path, "rb").read())
    n = struct.unpack("<I", raw[12:16])[0]
    doc, base = json.loads(raw[20:20 + n]), 28 + n
    blob = bytearray(raw[base:])
    keep = KEEP.get(car, lambda low, high: False)

    # adds a list of triangles to the end of the file
    def add(tri):
        while len(blob) % 4:
            blob.append(0)
        data = tri.astype(np.uint32).tobytes()
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": 34963})
        blob.extend(data)
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5125, "count": int(tri.size), "type": "SCALAR"})
        return len(doc["accessors"]) - 1

    for node in list(doc["nodes"]):
        if "mesh" not in node:
            continue
        p = doc["meshes"][node["mesh"]]["primitives"][0]
        name = doc["materials"][p["material"]]["name"]
        if ":" in name:
            continue
        a = doc["accessors"][p["attributes"]["POSITION"]]
        v = view(doc, raw, base, p["attributes"]["POSITION"], 3).astype(float)
        if a.get("normalized"):
            v = v / 32767
        v = (v * node.get("scale", [1, 1, 1]) + node.get("translation", [0, 0, 0])) * 1000
        t = view(doc, raw, base, p["indices"], 1).reshape(-1, 3).astype(np.int64)
        c, low, high = pieces(v, t)
        spot = np.full(len(low), -1)
        for k, (_, (x0, x1, y0, y1), parts) in enumerate(RULES[car]):
            if parts is None or name in parts:
                spot[(low[:, 0] > x0) & (high[:, 0] < x1) & (low[:, 1] > y0) & (high[:, 1] < y1)] = k
        if name in ("glass", "rubber"):
            spot[[i for i in range(len(low)) if keep(low[i], high[i])]] = -1
        of = spot[c[t[:, 0]]]
        for k in np.unique(of[of >= 0]):
            doc["materials"].append({**doc["materials"][p["material"]], "name": f"{RULES[car][k][0]}:{name}"})
            doc["meshes"].append({"name": f"{RULES[car][k][0]}:{name}", "primitives": [{**p, "indices": add(t[of == k]), "material": len(doc["materials"]) - 1}]})
            doc["nodes"].append({**node, "name": f"{RULES[car][k][0]}:{name}", "mesh": len(doc["meshes"]) - 1})
            doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)
            print(car, RULES[car][k][0], name, int((of == k).sum()))
        if (of >= 0).all():
            node.pop("mesh")
        elif (of >= 0).any():
            p["indices"] = add(t[of < 0])
    while len(blob) % 4:
        blob.append(0)
    doc["buffers"][0]["byteLength"] = len(blob)
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(blob)) + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(blob), 0x004E4942) + blob)


if __name__ == "__main__":
    for car in sys.argv[2:] or RULES:
        mark(f"{sys.argv[1]}/{car}.glb", car)
