# shapes the smooth cars share: arches that swell out around a wheel, and doors that pinch in and kick back out at the sill
import numpy as np

from solid import ramp


# k mm of swell, most at the arch's edge r from the hub, gone after about soft mm. toward is for the side away from the door
def arch(x, y, at, hub, r, k, soft, toward):
    off = np.maximum(np.hypot(x - at, y - hub) - r, 0)
    wide = np.where((x - at) * np.sign(at) > 0, toward, soft)
    return k * np.exp(-(off / wide) ** 2) * ramp(150, 330, y) * ramp(900, 700, y)


# deep mm in at height low, out mm at the sill, between back and front along the car
def waist(x, y, back, front, low, deep, sill, out):
    along = ramp(back - 170, back + 170, x) * ramp(front + 150, front - 150, x)
    return along * (out * np.exp(-((y - sill) / 46) ** 2) - deep * np.exp(-((y - low) / 118) ** 2))
