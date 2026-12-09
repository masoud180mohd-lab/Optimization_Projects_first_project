"""Four rotating wall pockets and independently sliding oblique lattice lanes.

On a line of constant oblique coordinate v, each wall square excludes an open
interval of u, obtained by intersecting its four SAT axis inequalities. Greedy
unit spacing is optimal on the remaining one-dimensional set. A spacing DP
chooses lane heights on a mesh, allowing the crystal to breathe transversely.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from src.v8.mosaic_v8 import splice


@njit(cache=True)
def rotate(q, L):
    p = q.copy()
    p[:, 0] = L - q[:, 1]
    p[:, 1] = q[:, 0]
    return p


@njit(cache=True)
def four(q, L):
    b = rotate(q, L)
    # Opposite components lie on disjoint halves by construction.
    return splice(np.vstack((q, rotate(b, L))), np.vstack((b, rotate(rotate(b, L), L))))


@njit(cache=True)
def pocket(L, t, depth, phase, mode):
    k = math.floor(L)
    c, s = math.cos(t), math.sin(t)
    q = np.empty(((k + 2) ** 2, 3))
    n = 0
    for j in range(k):
        x = 0.5 + j + phase
        height = depth + (x - L / 2) * s / c
        if mode % 2:
            # A cyclic corner belongs entirely to its outgoing wall.
            if x < depth:
                height = min(height, 0.0)
            if x > L - depth:
                height = max(height, depth)
        height = min(L / 2, height - 0.5 * s / c)
        for i in range(max(0, math.floor(height + 1e-10))):
            q[n, 0] = x
            q[n, 1] = 0.5 + i
            q[n, 2] = 0.0
            n += 1
    return q[:n]


@njit(cache=True)
def graded_pocket(L, t, depth, phase, mode, alpha, thick):
    # Shallow rotated rafts fill a band against the stepped upright pocket.
    upright = pocket(L, t, depth - thick, phase, mode)
    U = np.empty(((math.ceil(L) + 4) * (math.ceil(L) + 4), 3))
    n = 0
    c, s = math.cos(alpha), math.sin(alpha)
    h = 0.5 * (abs(c) + abs(s))
    for j in range(-math.ceil(L * 0.45) - 2, math.ceil(L * 0.75) + 2):
        for i in range(-2, math.ceil(L * 1.5) + 2):
            x = c * (i + phase) - s * j
            y = s * (i + phase) + c * j
            roof = depth + (x - L / 2) * math.tan(t)
            if (
                h <= x <= L - h
                and h <= y <= L / 2 - h
                and roof - thick - 1.05 < y < roof + 0.22
            ):
                U[n, 0] = x
                U[n, 1] = y
                U[n, 2] = alpha
                n += 1
    return splice(upright, U[:n])


@njit(cache=True)
def lanes(L, ang, wall, res, phase):
    c, s = math.cos(ang), math.sin(ang)
    h = 0.5 * (c + s)
    v0 = -s * (L - h) + c * h + phase / res
    end = -s * h + c * (L - h)
    count = max(1, 1 + math.floor((end - v0) * res + 1e-9))
    # Store exclusions only on lanes that intersect each obstacle's support.
    intervals = np.empty((count, max(1, len(wall)), 2))
    lengths = np.zeros(count, np.int64)
    for x, y, phi in wall:
        a, b = math.cos(phi), math.sin(phi)
        axes = ((c, s), (-s, c), (a, b), (-b, a))
        support = 0.5 * (1 + abs(a * c + b * s) + abs(b * c - a * s))
        vcenter = -s * x + c * y
        for m in range(
            max(0, math.ceil((vcenter - support - v0) * res)),
            min(count, 1 + math.floor((vcenter + support - v0) * res)),
        ):
            v = v0 + m / res
            lo, hi = -1e5, 1e5
            for nx, ny in axes:
                A = nx * c + ny * s
                B = v * (-nx * s + ny * c) - nx * x - ny * y
                if abs(A) < 1e-12:
                    if abs(B) >= support - 2e-11:
                        hi = -1e5
                        break
                else:
                    u1 = (-support - B) / A
                    u2 = (support - B) / A
                    lo = max(lo, min(u1, u2))
                    hi = min(hi, max(u1, u2))
            if lo < hi - 1e-10:
                i = lengths[m]
                intervals[m, i, 0] = lo
                intervals[m, i, 1] = hi
                lengths[m] += 1
    us = np.empty((count, math.ceil(1.5 * L) + 4))
    number = np.zeros(count, np.int64)
    dp = np.zeros(count + 1, np.int64)
    take = np.zeros(count + 1, np.bool_)
    for m in range(count):
        v = v0 + m / res
        lo = max((h + s * v) / c, (h - c * v) / s)
        hi = min((L - h + s * v) / c, (L - h - c * v) / s)
        length = lengths[m]
        order = np.argsort(intervals[m, :length, 0])
        nextu = lo
        for j in range(length + 1):
            stop = hi if j == length else min(hi, intervals[m, order[j], 0])
            while nextu <= stop + 1e-10:
                us[m, number[m]] = nextu
                number[m] += 1
                nextu += 1.0
            if j < length:
                nextu = max(nextu, intervals[m, order[j], 1])
        score = number[m] + dp[max(0, m + 1 - res)]
        take[m + 1] = score > dp[m]
        dp[m + 1] = max(score, dp[m])
    q = np.empty((len(wall) + dp[-1], 3))
    q[: len(wall)] = wall
    n = len(wall)
    i = count
    while i > 0:
        if not take[i]:
            i -= 1
            continue
        m = i - 1
        v = v0 + m / res
        for j in range(number[m]):
            u = us[m, j]
            q[n, 0] = c * u - s * v
            q[n, 1] = s * u + c * v
            q[n, 2] = ang
            n += 1
        i -= res
    return q


@njit(cache=True)
def search(L, graded, screen):
    k = math.floor(L)
    winner = np.empty((0, 3))
    for deg in (4.0, 7.0, 10.0, 14.0, 18.0, 22.5, 26.565051177, 32.0, 38.0, 45.0):
        ang = math.radians(deg)
        for depth in range(1, 1 + k // 2):
            for delta in (0.05, 0.55):
                for mode in range(2):
                    if graded:
                        alpha = math.radians((3.0, 6.0, 10.0)[(depth + mode) % 3])
                        if alpha >= ang:
                            continue
                        wall = graded_pocket(
                            L,
                            ang,
                            depth + delta,
                            (L - k) * mode,
                            mode,
                            alpha,
                            1.4 + depth % 3,
                        )
                    else:
                        wall = pocket(L, ang, depth + delta, (L - k) * mode, mode)
                    wall = four(wall, L)
                    q = lanes(L, ang, wall, 3 if screen else 2, 0.5 * mode)
                    if len(q) > len(winner):
                        winner = q
    return winner
