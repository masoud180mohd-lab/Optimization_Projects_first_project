"""Vertex extents restricted to the portions facing solid upright panels."""

import math

import numpy as np
from numba import njit


@njit(cache=True)
def clipped_max(x, y, line):
    best = 0.0
    for i in range(4):
        j = (i + 1) % 4
        if y[i] <= line:
            best = max(best, x[i])
        if (y[i] < line < y[j]) or (y[j] < line < y[i]):
            best = max(best, x[i] + (x[j] - x[i]) * (line - y[i]) / (y[j] - y[i]))
    return best


@njit(cache=True)
def panel_extents(poses, high):
    result = np.empty((len(poses), 4))
    for i in range(len(poses)):
        xx, yy, t = poses[i]
        c, s = math.cos(t) / 2, math.sin(t) / 2
        x = np.array((xx + c - s, xx - c - s, xx - c + s, xx + c + s))
        y = np.array((yy + s + c, yy - s + c, yy - s - c, yy + s - c))
        for j in range(2):
            result[i, j] = clipped_max(x, y, math.ceil(high[i, 1]) - 1 - j + 2.5e-8)
            result[i, j + 2] = clipped_max(y, x, math.ceil(high[i, 0]) - 1 - j + 2.5e-8)
    return result
