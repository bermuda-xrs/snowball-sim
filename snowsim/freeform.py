"""Free-form body of revolution: spline r(x), estimated Cd, optimised with CMA-ES."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from . import MIN_THICK, NU, V0, VOL
from . import geometry as geo
from .bodies import make, teardrop_profile
from .cd import side_of_revolution
from .flight import point_mass

N_CTRL = 8
SEP_ANGLE = np.radians(22)  # aft slope beyond which the flow leaves the surface


def _features(x, r):
    """Skin-friction area ratio, forebody bluntness and separated base size. x: tail to nose."""
    x, r = x[::-1], r[::-1]                   # now nose to tail
    dx, dr = -np.diff(x), np.diff(r)
    ds = np.hypot(dx, dr)
    rmid = (r[1:] + r[:-1]) / 2
    imax = int(np.argmax(r))
    rmax = r[imax]
    wet = (2 * np.pi * rmid * ds).sum() / (np.pi * rmax ** 2)
    sin = np.divide(dr, ds, out=np.zeros_like(dr), where=ds > 0)
    dproj = np.maximum(np.diff(r ** 2), 0) / rmax ** 2
    front = sin[:imax], dproj[:imax]
    slope = np.arctan2(-dr[imax:], np.maximum(dx[imax:], 0))
    sep = np.nonzero(slope > SEP_ANGLE)[0]
    base = (r[imax + sep[0]] / rmax) ** 2 if len(sep) else 0.0
    return wet, front, base


def _model(params, x, r, re_len=1.5e5):
    kn, p, kb = params
    wet, (sin, dproj), base = _features(x, r)
    cf = 0.074 / re_len ** 0.2
    return cf * wet + kn * (np.clip(sin, 0, 1) ** p * dproj).sum() + kb * base


def _ellipse(lam, n=400):
    t = np.linspace(0, np.pi, n)
    r = 0.5 * np.sin(t)
    r[[0, -1]] = 0
    return -lam / 2 * np.cos(t), r


def _hemisphere(round_forward, n=200):
    t = np.linspace(0, np.pi / 2, n)
    x, r = np.concatenate([[0], 0.5 * np.sin(t)]), np.concatenate([[0], 0.5 * np.cos(t)])
    r[-1] = 0
    return (x, r) if round_forward else (-x[::-1], r[::-1])


ANCHORS = {"sphere": (_ellipse(1), 0.47), "2:1 spheroid": (_ellipse(2), 0.27),
           "3:1 teardrop": (teardrop_profile(3, 0.35, 400), 0.10),
           "hemisphere round fwd": (_hemisphere(True), 0.42),
           "hemisphere flat fwd": (_hemisphere(False), 1.17)}


@lru_cache(maxsize=None)
def calibration():
    """Fit the three model constants to the anchor values."""
    res = lambda p: [(_model(p, *shape) - cd) / cd for shape, cd in ANCHORS.values()]
    return tuple(least_squares(res, [1.1, 4.0, 0.2], bounds=([0.5, 1.0, 0.0], [2.0, 12.0, 1.0])).x)


def cd_of_profile(x, r):
    return float(_model(calibration(), x, r))


def profile(genes, n=160):
    """genes: N_CTRL radii in (0, 1] and the length/width ratio."""
    radii = np.clip(genes[:N_CTRL], 0.02, 1.0)
    radii = 0.5 * radii / radii.max()
    lam = np.clip(genes[N_CTRL], 1.5, 6.0)
    u = (1 - np.cos(np.linspace(0, np.pi, N_CTRL + 2))) / 2      # stations, dense at the ends
    s = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    # interpolate r^2 so that the ends stay rounded
    r = np.sqrt(np.maximum(PchipInterpolator(u, np.r_[0, radii, 0] ** 2)(s), 0))
    x = lam * (s - 0.5)
    return x, _convex(x, r)


def _convex(x, r):
    """Upper concave envelope of r(x): no needles or waists for the drag model to exploit."""
    hull = []
    for p in zip(x, r):
        while len(hull) > 1 and ((hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1])
                                 - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0])) >= 0:
            hull.pop()
        hull.append(p)
    return np.interp(x, *zip(*hull))


def _scaled(x, r):
    vol = np.pi * np.sum((r[1:] ** 2 + r[:-1] ** 2 + r[1:] * r[:-1]) / 3 * np.diff(x))
    s = (VOL / vol) ** (1 / 3)
    return x * s, r * s


def evaluate(population, angles=np.arange(34.0, 47.0, 2.0)):
    cda, penalty = [], []
    for g in population:
        x, r = _scaled(*profile(g))
        cda.append(cd_of_profile(x, r) * np.pi * r.max() ** 2)
        out = np.abs(g[:N_CTRL] - np.clip(g[:N_CTRL], 0.02, 1)).sum() + abs(g[N_CTRL] - np.clip(g[N_CTRL], 1.5, 6))
        penalty.append(2000 * max(0.0, MIN_THICK - 2 * r.max()) + out)
    ranges = point_mass(np.repeat(cda, len(angles)), np.tile(angles, len(cda)), dt=0.01)
    return -ranges.reshape(len(cda), -1).max(1) + np.array(penalty)


def cma_es(f, x0, sigma, generations, popsize=16, seed=1):
    """Standard (mu/mu_w, lambda) CMA-ES (Hansen's tutorial), batch objective, minimises."""
    rng = np.random.default_rng(seed)
    n = len(x0)
    mu = popsize // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    mean, C = np.array(x0, float), np.eye(n)
    pc, ps = np.zeros(n), np.zeros(n)
    best = (np.inf, mean)
    for g in range(generations):
        vals, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(vals, 1e-20))
        z = rng.standard_normal((popsize, n))
        y = z * D @ B.T
        X = mean + sigma * y
        fit = f(X)
        order = np.argsort(fit)[:mu]
        if fit[order[0]] < best[0]:
            best = (fit[order[0]], X[order[0]].copy())
        yw = w @ y[order]
        mean = mean + sigma * yw
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (B @ ((B.T @ yw) / D))
        hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) < (1.4 + 2 / (n + 1)) * chi
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff) * yw
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C)
             + cmu * (y[order].T * w) @ y[order])
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chi - 1))
    return best[1], best[0]


def optimize(generations=120, popsize=20, seed=1):
    u = np.linspace(0, 1, N_CTRL + 2)[1:-1]
    x0 = np.r_[np.sqrt(1 - (2 * u - 1) ** 2), 2.5]
    genes, _ = cma_es(evaluate, x0, 0.25, generations, popsize, seed)
    return genes


def freeform_body(genes, name="free-form spline (CMA-ES)"):
    x, r = profile(genes)
    front = cd_of_profile(*_scaled(x, r))
    back = cd_of_profile(*_scaled(-x[::-1], r[::-1]))
    lam = float(np.clip(genes[N_CTRL], 1.5, 6))
    side = side_of_revolution(lam)
    return make(name, "free-form", geo.revolve(x, r), [front, side, side], [back, side, side],
                source=f"3-constant profile model fitted to anchors; Re = {V0 / NU:.2e}/m; unvalidated")
