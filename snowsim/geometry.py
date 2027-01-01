"""Triangle meshes and the mass / projection properties measured from them.

Every shape goes through this one path. Body axes: +x is forward, +z is up.
"""
import numpy as np
from scipy.spatial import ConvexHull

from . import VOL


def revolve(x, r, n=72):
    """Surface of revolution of the closed-or-open profile (x, r) about the x axis.

    A profile whose ends are on the axis (r=0) gives a closed solid.
    """
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.stack([np.repeat(x[:, None], n, 1),
                  r[:, None] * np.cos(t), r[:, None] * np.sin(t)], axis=2).reshape(-1, 3)
    i = np.arange(len(x) - 1)[:, None] * n
    j = np.arange(n)[None, :]
    k = (j + 1) % n
    F = np.concatenate([np.stack([i + j, i + k, i + n + k], -1).reshape(-1, 3),
                        np.stack([i + j, i + n + k, i + n + j], -1).reshape(-1, 3)])
    return V, F


def hull(points):
    h = ConvexHull(points)
    F = h.simplices.copy()
    V = points
    normal = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = np.einsum("ij,ij->i", normal, h.equations[:, :3]) < 0
    F[flip] = F[flip][:, ::-1]
    return V, F


def superellipsoid(a, b, c, p, n=60):
    """|x/a|^p + |y/b|^p + |z/c|^p = 1, by pushing sphere directions onto the surface."""
    u = np.linspace(-1, 1, n)
    g = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)
    pts = []
    for ax in range(3):
        for s in (-1, 1):
            q = np.insert(g, ax, s, axis=1)
            pts.append(q)
    d = np.unique(np.round(np.concatenate(pts), 9), axis=0)
    if p == 1:
        d = np.concatenate([d, np.eye(3), -np.eye(3)])
    d = d / ((np.abs(d) ** p).sum(1) ** (1 / p))[:, None]
    return hull(d * [a, b, c])


def join(*meshes):
    V, F, n = [], [], 0
    for v, f in meshes:
        V.append(v)
        F.append(f + n)
        n += len(v)
    return np.concatenate(V), np.concatenate(F)


def solid_properties(V, F):
    """Volume, surface area, centre of mass, principal inertia per unit mass."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    vol = det.sum() / 6
    com = (det[:, None] * (a + b + c)).sum(0) / 24 / vol
    a, b, c = a - com, b - com, c - com
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    s = a + b + c
    second = (det[:, None] * (a * a + b * b + c * c + s * s)).sum(0) / 120  # int x_i^2 dV
    inertia = (second.sum() - second) / (det.sum() / 6)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
    return abs(vol), area, com, inertia


def is_convex(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6
    return vol > (1 - 1e-6) * ConvexHull(V).volume


def silhouette(V, F, axis, n=300):
    """Projected area and area centroid seen along `axis`, by rasterising every triangle."""
    keep = [i for i in range(3) if i != axis]
    P = V[:, keep]
    if is_convex(V, F):  # silhouette is the hull of the projected vertices
        q = P[ConvexHull(P).vertices]
        nxt = np.roll(q, -1, 0)
        cross = q[:, 0] * nxt[:, 1] - nxt[:, 0] * q[:, 1]
        cen = np.zeros(3)
        cen[keep] = ((q + nxt) * cross[:, None]).sum(0) / (3 * cross.sum())
        return abs(cross.sum()) / 2, cen
    lo, hi = P.min(0), P.max(0)
    h = (hi - lo).max() / n
    img = np.zeros((n + 1, n + 1), bool)
    T = (P[F] - lo) / h - 0.5
    for p in T:
        x0, y0 = np.maximum(np.ceil(p.min(0)), 0).astype(int)
        x1, y1 = np.minimum(np.floor(p.max(0)), n).astype(int)
        if x1 < x0 or y1 < y0:
            continue
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(d) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1), indexing="ij")
        l0 = ((p[1, 1] - p[2, 1]) * (gx - p[2, 0]) + (p[2, 0] - p[1, 0]) * (gy - p[2, 1])) / d
        l1 = ((p[2, 1] - p[0, 1]) * (gx - p[2, 0]) + (p[0, 0] - p[2, 0]) * (gy - p[2, 1])) / d
        img[x0:x1 + 1, y0:y1 + 1] |= (l0 >= -1e-9) & (l1 >= -1e-9) & (l0 + l1 <= 1 + 1e-9)
    ix, iy = np.nonzero(img)
    cen = np.zeros(3)
    cen[keep] = lo + h * (np.array([ix.mean(), iy.mean()]) + 0.5)
    return len(ix) * h * h, cen


def min_width(V):
    """Smallest distance between two parallel planes that enclose the shape."""
    k = np.arange(800) + 0.5
    phi, th = np.arccos(1 - k / 800), np.pi * (1 + 5 ** 0.5) * k
    d = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    d = np.concatenate([d, np.eye(3)])
    proj = V @ d.T
    return (proj.max(0) - proj.min(0)).min()


def scale_to_volume(V, F, vol=VOL):
    s = (vol / solid_properties(V, F)[0]) ** (1 / 3)
    return V * s, s
