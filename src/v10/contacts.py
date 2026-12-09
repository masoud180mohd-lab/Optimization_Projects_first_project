"""Rotating-face augmented Lagrangian with exact first and second derivatives.

Each selected separating face must clear all four corners of the other square.
The owning face and the tested corner both rotate. The Hessian-vector product
includes their mixed derivative as well as each rotation's centripetal term.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.optimize import minimize

from src import contact_lp as lp

from .common import GUARD, safe


def faces(q, rng, radius=2.15):
    _, i, j, _, projection, _ = lp._geometry(q[:, :2], q[:, 2], radius)
    axis = np.argmax(abs(projection) + rng.uniform(0, 2e-9, projection.shape), axis=1)
    rev = axis >= 2
    sign = np.sign(projection[np.arange(len(i)), axis]) * np.where(rev, -1, 1)
    shift = (axis % 2) * np.pi / 2 + np.where(sign < 0, np.pi, 0.0)
    return np.where(rev, j, i), np.where(rev, i, j), shift


@njit(cache=True)
def model(z, own, other, shift, multipliers, rho, d):
    n = (len(z) - 1) // 3
    trig = np.empty((n, 2))
    arms = np.empty((n, 4, 2))
    for i in range(n):
        C, S = math.cos(z[3 * i + 2]), math.sin(z[3 * i + 2])
        trig[i, 0] = C
        trig[i, 1] = S
        for h in range(4):
            a = 0.5 if h & 1 else -0.5
            b = 0.5 if h & 2 else -0.5
            arms[i, h, 0] = C * a - S * b
            arms[i, h, 1] = S * a + C * b
    grad = np.zeros_like(z)
    grad[-1] = 1.0
    hv = np.zeros_like(z)
    cost = z[-1]
    gaps = np.empty(len(multipliers))
    row = 0
    for i in range(n):
        k = 3 * i
        for face in range(4):
            axis = face // 2
            sign = 1.0 if face % 2 else -1.0
            for h in range(4):
                rx, ry = arms[i, h]
                arm = rx if axis == 0 else ry
                tangent = -ry if axis == 0 else rx
                g = sign * (z[k + axis] + arm) - 0.5 * z[-1] + GUARD
                eta = max(0.0, multipliers[row] + rho * g)
                gaps[row] = g
                row += 1
                if eta == 0:
                    continue
                cost += eta * eta / (2 * rho)
                turn = sign * tangent
                slope = rho * (sign * d[k + axis] + turn * d[k + 2] - 0.5 * d[-1])
                grad[k + axis] += eta * sign
                grad[k + 2] += eta * turn
                grad[-1] -= 0.5 * eta
                hv[k + axis] += slope * sign
                hv[-1] -= 0.5 * slope
                hv[k + 2] += slope * turn - eta * sign * arm * d[k + 2]
    for edge in range(len(own)):
        i, j = own[edge], other[edge]
        a, b = 3 * i, 3 * j
        phi = z[a + 2] + shift[edge]
        nx, ny = math.cos(phi), math.sin(phi)
        ai, aj = d[a + 2], d[b + 2]
        for h in range(4):
            rx, ry = arms[j, h]
            dx = z[b] - z[a] + rx
            dy = z[b + 1] - z[a + 1] + ry
            gap = 0.5 + GUARD - nx * dx - ny * dy
            eta = max(0.0, multipliers[row] + rho * gap)
            gaps[row] = gap
            row += 1
            if eta == 0:
                continue
            cost += eta * eta / (2 * rho)
            rot_i = ny * dx - nx * dy
            rot_j = nx * ry - ny * rx
            slope = rho * (
                nx * (d[a] - d[b])
                + ny * (d[a + 1] - d[b + 1])
                + rot_i * ai
                + rot_j * aj
            )
            gx = slope * nx - eta * ny * ai
            gy = slope * ny + eta * nx * ai
            hv[a] += gx
            hv[a + 1] += gy
            hv[b] -= gx
            hv[b + 1] -= gy
            cross = -(nx * rx + ny * ry)
            hv[a + 2] += slope * rot_i + eta * (
                (nx * dx + ny * dy) * ai
                + ny * (d[b] - d[a])
                - nx * (d[b + 1] - d[a + 1])
                + cross * aj
            )
            hv[b + 2] += slope * rot_j + eta * (cross * ai - cross * aj)
            grad[a] += eta * nx
            grad[a + 1] += eta * ny
            grad[b] -= eta * nx
            grad[b + 1] -= eta * ny
            grad[a + 2] += eta * rot_i
            grad[b + 2] += eta * rot_j
    return cost, grad, hv, gaps


def solve(q, rng, deep=False):
    p, span = safe(q)
    best = p
    L = max(span)
    z = np.r_[(p - np.array([L / 2, L / 2, 0])).ravel(), L]
    for outer in range(2 if deep else 1):
        fixed = faces(z[:-1].reshape(-1, 3), rng)
        lam = np.zeros(16 * len(q) + 4 * len(fixed[0]))
        zero = np.zeros_like(z)
        for rho in (8.0, 90.0, 1600.0, 40000.0):

            def fun(x, lam=lam, rho=rho, fixed=fixed, zero=zero):
                v, g, _, _ = model(x, *fixed, lam, rho, zero)
                return v, g

            origin = z.copy()
            bounds = list(zip(z - 0.23, z + 0.23, strict=True))
            result = minimize(
                fun,
                z,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={
                    "maxiter": 110 if deep else 55,
                    "ftol": 1e-15,
                    "gtol": 1e-9,
                    "maxcor": 12,
                },
            )
            z = result.x
            if rho in (90.0, 1600.0):
                # A small exact-curvature trust step at the current face assignment.
                def hv(x, d, lam=lam, rho=rho, fixed=fixed):
                    return model(x, *fixed, lam, rho, d)[2]

                new = minimize(
                    fun,
                    z,
                    jac=True,
                    hessp=hv,
                    method="trust-ncg",
                    options={
                        "maxiter": 5,
                        "initial_trust_radius": 0.018,
                        "max_trust_radius": 0.07,
                    },
                )
                if np.max(abs(new.x - origin)) < 0.37 and new.fun <= result.fun:
                    z = new.x
            _, _, _, g = model(z, *fixed, lam, rho, zero)
            lam = np.maximum(0.0, lam + rho * g)
            candidate, span = safe(z[:-1].reshape(-1, 3))
            if max(span) < L:
                best, L = candidate, max(span)
        z = np.r_[(best - np.array([L / 2, L / 2, 0])).ravel(), L]
    return best, L
