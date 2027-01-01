"""Batched RK4 integrators. Every row of a batch is one throw.

World frame: x downrange, y left, z up.
"""
import numpy as np

from . import G, M, NU, RHO_AIR, V0, cd as C
from .bodies import MUNK_ETA

SPIN_DAMP = 0.01  # estimated


def _cross(a, b):
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
                     a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                     a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)


def _norm(a):
    return np.sqrt(np.einsum("ij,ij->i", a, a))


def _re_mult(table, speed, d):
    """Row-wise interpolation of each throw's Cd(Re) multiplier."""
    q = (np.log10(np.maximum(speed * d / NU, 1e3)) - C.RE_GRID[0]) / (C.RE_GRID[1] - C.RE_GRID[0])
    q = np.clip(q, 0, len(C.RE_GRID) - 1.001)
    i = q.astype(int)
    rows = np.arange(len(q))
    return table[rows, i] * (1 - (q - i)) + table[rows, i + 1] * (q - i)


def _integrate(state, deriv, dt, t_max, z, observe=None):
    """RK4 until every row has come back to z=0. Returns horizontal landing distance."""
    n = len(state)
    out = np.full(n, np.nan)
    flying = np.ones(n, bool)
    for _ in range(int(t_max / dt)):
        k1 = deriv(state)
        k2 = deriv(state + dt / 2 * k1)
        k3 = deriv(state + dt / 2 * k2)
        k4 = deriv(state + dt * k3)
        new = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if observe:
            observe(new, flying)
        hit = flying & (new[:, 2] <= 0) & (new[:, z + 2] < 0)
        if hit.any():
            f = state[hit, 2] / (state[hit, 2] - new[hit, 2])
            p = state[hit, :2] + f[:, None] * (new[hit, :2] - state[hit, :2])
            out[hit] = np.hypot(p[:, 0], p[:, 1])
            flying &= ~hit
            if not flying.any():
                return out
        state = new
    raise RuntimeError(f"{flying.sum()} throws still airborne after {t_max} s")


def point_mass(cda, angle_deg, re_table=None, d_ref=0.08, v0=V0, dt=0.005):
    """Level 1: quadratic drag only. cda and angle_deg broadcast to one batch."""
    cda, ang = np.broadcast_arrays(np.atleast_1d(cda).astype(float), np.radians(np.atleast_1d(angle_deg)))
    n = len(cda)
    s = np.zeros((n, 6))
    s[:, 3], s[:, 5] = v0 * np.cos(ang), v0 * np.sin(ang)

    def deriv(s):
        v = s[:, 3:]
        speed = _norm(v)
        k = 0.5 * RHO_AIR * cda / M
        if re_table is not None:
            k = k * _re_mult(re_table, speed, d_ref)
        a = -(k * speed)[:, None] * v
        a[:, 2] -= G
        return np.concatenate([v, a], 1)

    return _integrate(s, deriv, dt, 15.0, 3)


class Batch:
    """Per-throw arrays of body properties. `scale` multiplies every drag coefficient."""

    def __init__(self, bodies, scale=1.0):
        get = lambda f: np.array([f(b) for b in bodies], float)
        self.cda_fwd = get(lambda b: b.cd_fwd * b.area) * scale
        self.cda_back = get(lambda b: b.cd_back * b.area) * scale
        self.cda_iso = np.minimum(self.cda_fwd.min(1), self.cda_back.min(1))
        self.point = get(lambda b: b.drag_point)
        self.inertia = get(lambda b: b.inertia)
        added = get(lambda b: b.added_mass)
        disc = get(lambda b: b.disc_area)
        self.disc = disc > 0
        self.disc_area = disc
        self.disc_d = np.sqrt(4 * disc / np.pi)
        self.added = np.where(self.disc[:, None], 0.0, added)  # disc moment data covers it
        self.fin_cna = get(lambda b: b.fin_cna)
        self.fin_x = get(lambda b: b.fin_x)
        self.front = get(lambda b: b.area[0])
        self.r_eq = np.sqrt(self.front / np.pi)
        self.d_ref = bodies[0].d_ref
        self.re_table = get(lambda b: b.re_mult)
        self.scale = scale

    def aero(self, v, w):
        """Force and moment about the CM, body frame, from body-frame velocity and spin.

        Drag has an isotropic part (the smallest CdA, along -v) plus, per body axis, the
        excess over it acting on that velocity component alone, so crossflow lift on an
        elongated body grows with sin^2(alpha). At zero angle each axis Cd is exact.
        """
        speed = _norm(v)
        safe = np.maximum(speed, 1e-6)
        mult = _re_mult(self.re_table, speed, self.d_ref)
        F = np.zeros_like(v)
        T = np.zeros_like(v)
        bluff = ~self.disc
        for i in range(3):
            r = self.point[:, i]
            local = v[:, i] + _cross(w, r)[:, i]
            cda = np.where(local > 0, self.cda_fwd[:, i], self.cda_back[:, i])
            f = np.zeros_like(v)
            excess = (cda - self.cda_iso) * np.abs(local)
            f[:, i] = -0.5 * RHO_AIR * mult * (self.cda_iso * speed + excess) * local * bluff
            F += f
            T += _cross(r, f)
        # fins / annular wing
        r = np.zeros_like(v)
        r[:, 0] = self.fin_x
        local = v + _cross(w, r)
        f = -0.5 * RHO_AIR * (self.fin_cna * speed)[:, None] * local
        f[:, 0] = 0
        F += f
        T += _cross(r, f)
        # Munk moment
        T -= MUNK_ETA * _cross(v, self.added * v)

        vhat = v / safe[:, None]
        q = 0.5 * RHO_AIR * speed ** 2
        # Magnus force (baseball lift fit, applied to all non-disc shapes: estimated)
        w_perp = w - np.einsum("ij,ij->i", w, vhat)[:, None] * vhat
        wp = _norm(w_perp)
        spin = wp * self.r_eq / safe
        cl = np.where(spin > 1e-9, 1 / (2.32 + 0.4 / np.maximum(spin, 1e-9)), 0.0)
        axis = _cross(w_perp, vhat) / np.maximum(wp, 1e-9)[:, None]
        F += (q * self.front * cl * bluff)[:, None] * axis
        T -= (0.5 * RHO_AIR * speed * self.front * self.r_eq ** 2 * SPIN_DAMP)[:, None] * w

        if self.disc.any():
            d = C.DISC
            alpha = np.arctan2(-v[:, 2], np.hypot(v[:, 0], v[:, 1]))
            stalled = np.abs(alpha) > np.radians(30)
            cl = np.where(stalled, 1.1 * np.sin(alpha) * np.cos(alpha), d["cl0"] + d["cla"] * alpha)
            cdrag = np.where(stalled, d["cd0"] + 1.1 * np.sin(alpha) ** 2,
                             d["cd0"] + d["cda"] * (alpha - d["a0"]) ** 2)
            cm = np.where(stalled, 0.0, d["cm0"] + d["cma"] * alpha)
            n = np.zeros_like(v)
            n[:, 2] = 1
            lift = n - vhat[:, 2:3] * vhat
            lift /= np.maximum(_norm(lift), 1e-9)[:, None]
            pitch = _cross(vhat, n)
            pitch /= np.maximum(_norm(pitch), 1e-9)[:, None]
            qa = q * self.disc_area * self.disc
            F += qa[:, None] * (cl[:, None] * lift - (cdrag * self.scale)[:, None] * vhat)
            T += (qa * self.disc_d * cm)[:, None] * pitch
        return F, T


def _rot(qt):
    """Body-to-world rotation matrices from unit quaternions (w, x, y, z)."""
    a, b, c, d = (qt / np.sqrt(np.einsum("ij,ij->i", qt, qt))[:, None]).T
    return np.array([[1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)]]).transpose(2, 0, 1)


def six_dof(batch, angle_deg, spin_rps, spin_axis, pitch_offset_deg=2.0, v0=V0, dt=0.002):
    """Level 2. spin_axis is a body-frame unit vector per throw.

    The body x axis starts `pitch_offset_deg` nose-up of the velocity.
    Returns (range, largest angle of attack in degrees: nose to velocity, or disc plane
    to velocity). The first is meaningless for a body spinning end over end.
    """
    n = len(batch.front)
    ang = np.radians(np.broadcast_to(angle_deg, n))
    att = ang + np.radians(np.broadcast_to(pitch_offset_deg, n))
    s = np.zeros((n, 13))
    s[:, 3], s[:, 5] = v0 * np.cos(ang), v0 * np.sin(ang)
    s[:, 6], s[:, 8] = np.cos(att / 2), -np.sin(att / 2)
    s[:, 10:] = 2 * np.pi * np.broadcast_to(spin_rps, n)[:, None] * spin_axis
    I = batch.inertia

    def deriv(s):
        v, qt, w = s[:, 3:6], s[:, 6:10], s[:, 10:]
        R = _rot(qt)
        F, T = batch.aero(np.einsum("nij,ni->nj", R, v), w)
        a = np.einsum("nij,nj->ni", R, F) / M
        a[:, 2] -= G
        a0, b, c, d = qt.T
        p, q, r = w.T
        dq = 0.5 * np.stack([-b * p - c * q - d * r, a0 * p + c * r - d * q,
                             a0 * q - b * r + d * p, a0 * r + b * q - c * p], 1)
        dw = (T - _cross(w, I * w)) / I
        return np.concatenate([v, a, dq, dw], 1)

    worst = np.zeros(n)

    def observe(s, flying):
        s[:, 6:10] /= np.sqrt(np.einsum("ij,ij->i", s[:, 6:10], s[:, 6:10]))[:, None]
        v = s[:, 3:6]
        R = _rot(s[:, 6:10])
        vhat = v / np.maximum(_norm(v), 1e-9)[:, None]
        nose = np.arccos(np.clip(np.einsum("ni,ni->n", R[:, :, 0], vhat), -1, 1))
        plane = np.arcsin(np.clip(np.abs(np.einsum("ni,ni->n", R[:, :, 2], vhat)), 0, 1))
        np.maximum(worst, np.degrees(np.where(batch.disc, plane, nose)) * flying, out=worst)

    return _integrate(s, deriv, dt, 15.0, 3, observe), worst
