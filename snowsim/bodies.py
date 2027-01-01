"""Every candidate shape as a `Body`: measured geometry plus an aerodynamic description."""
from dataclasses import dataclass, field
from itertools import permutations, product

import numpy as np
from scipy.integrate import quad

from . import RHO_AIR, V0, NU, VOL, M, cd as C
from . import geometry as geo

MUNK_ETA = 0.7  # fraction of the potential-flow (Munk) moment kept; estimated


@dataclass
class Body:
    name: str
    family: str
    area: np.ndarray        # silhouette area seen along x, y, z
    cd_fwd: np.ndarray      # Cd for motion toward +x, +y, +z
    cd_back: np.ndarray     # Cd for motion toward -x, -y, -z
    drag_point: np.ndarray  # (3,3): point of application of each axis force, from CM
    inertia: np.ndarray     # principal, kg m^2
    added_mass: np.ndarray  # kg
    surface: float
    thickness: float
    length: float
    width: float
    label: str
    source: str
    re_mult: np.ndarray = field(default_factory=lambda: np.ones(len(C.RE_GRID)))
    fin_cna: float = 0.0    # extra normal-force slope times area, m^2
    fin_x: float = 0.0
    disc_area: float = 0.0  # > 0 selects the flying-disc model
    mesh: tuple = None

    @property
    def d_ref(self):
        return (6 * VOL / np.pi) ** (1 / 3)

    @property
    def cda(self):
        """CdA at zero angle of attack, nominal launch speed."""
        if self.disc_area:
            d = C.DISC
            return (d["cd0"] + d["cda"] * d["a0"] ** 2) * self.disc_area
        re = V0 * self.d_ref / NU
        return float(self.cd_fwd[0] * self.area[0] * np.interp(np.log10(re), C.RE_GRID, self.re_mult))


def lamb_added_mass(semi):
    """Added mass of the equivalent ellipsoid along its three axes (Lamb)."""
    s = np.asarray(semi, float)
    s = s / s.max()
    out = []
    for i in range(3):
        f = lambda t: 1 / ((s[i] ** 2 + t) * np.sqrt(np.prod(s ** 2 + t)))
        a0 = s.prod() * quad(f, 0, np.inf)[0]
        out.append(a0 / (2 - a0))
    return RHO_AIR * VOL * np.array(out)


def make(name, family, mesh, cd_fwd, cd_back=None, *, label="estimated", source="", thickness=None,
         raster=300, **kw):
    V, F = mesh
    V, scale = geo.scale_to_volume(V, F)
    vol, surface, com, inertia_m = geo.solid_properties(V, F)
    V = V - com
    sil = [geo.silhouette(V, F, i, raster) for i in range(3)]
    ext = V.max(0) - V.min(0)
    point = np.array([s[1] for s in sil])
    point[np.abs(point) < 2e-4] = 0.0  # raster noise
    cd_fwd = np.broadcast_to(np.asarray(cd_fwd, float), 3).copy()
    cd_back = cd_fwd.copy() if cd_back is None else np.broadcast_to(np.asarray(cd_back, float), 3).copy()
    added = lamb_added_mass(ext / 2)
    added[np.abs(added - added.mean()) < 0.03 * added.mean()] = added.mean()
    return Body(
        name=name, family=family, area=np.array([s[0] for s in sil]), cd_fwd=cd_fwd, cd_back=cd_back,
        drag_point=point, inertia=M * inertia_m, added_mass=added, surface=surface,
        thickness=geo.min_width(V) if thickness is None else thickness * scale,
        length=ext[0], width=max(ext[1], ext[2]), label=label, source=source, mesh=(V, F), **kw)


# ---- profiles (x from tail to nose, so that +x is forward) ----

def arc(n=60):
    return np.linspace(0, np.pi, n)


def teardrop_profile(lam, m, n=80):
    """Elliptical nose up to the widest point at fraction m, then a tail that closes to a point."""
    s = (1 - np.cos(arc(n))) / 2          # 0 = nose, 1 = tail
    r = np.where(s <= m, np.sqrt(np.clip(1 - ((m - s) / m) ** 2, 0, 1)),
                 1 - np.clip((s - m) / (1 - m), 0, 1) ** 1.7)
    return (lam * (0.5 - s))[::-1], (0.5 * r)[::-1]


def capsule_profile(lam, n=30):
    t = np.linspace(0, np.pi / 2, n)
    h = lam / 2 - 0.5
    x = np.concatenate([-h - 0.5 * np.cos(t), h + 0.5 * np.sin(t)])
    r = np.concatenate([0.5 * np.sin(t), 0.5 * np.cos(t)])
    return x, r


def cylinder_profile(lam):
    return np.array([-lam, -lam, lam, lam]) / 2, np.array([0, 0.5, 0.5, 0])


def cone_profile(lam, round_frac=0.0, n=20):
    """Apex toward +x, diameter 1, height lam. round_frac = apex radius / base radius."""
    if round_frac == 0:
        return np.array([0, 0, lam]), np.array([0, 0.5, 0])
    a = np.arctan(0.5 / lam)              # half angle
    rn = 0.5 * round_frac
    centre = lam - rn / np.sin(a)
    t = np.linspace(np.pi / 2 - a, 0, n)  # tangent point to tip
    x = np.concatenate([[0, 0], centre + rn * np.cos(t)])
    r = np.concatenate([[0, 0.5], rn * np.sin(t)])
    r[-1] = 0
    return x, r


def ogive_profile(lam, tapered, n=30):
    nose, tail = min(1.5, 0.6 * lam), (min(1.0, 0.35 * lam) if tapered else 0.0)
    rho = (0.25 + nose ** 2) / 1.0        # tangent ogive radius for diameter 1
    u = np.linspace(0, nose, n)
    rn = np.sqrt(rho ** 2 - u ** 2) - (rho - 0.5)
    rn[-1] = 0
    x0 = lam - nose
    if tapered:
        s = np.linspace(0, 1, 10)
        xt, rt = s * tail, 0.25 + 0.25 * np.sin(s * np.pi / 2)
    else:
        xt, rt = np.array([0.0]), np.array([0.5])
    x = np.concatenate([[0], xt, x0 + u])
    r = np.concatenate([[0], rt, rn])
    return x, r


def ring_profile(outer_r, t, length, n=16):
    """Closed rounded-rectangle section revolved about x (dimensions in metres)."""
    h = length / 2 - t / 2
    mid = outer_r - t / 2
    a = np.linspace(-np.pi / 2, np.pi / 2, n)
    b = a + np.pi
    x = np.concatenate([h + t / 2 * np.cos(a), -h + t / 2 * np.cos(b)])
    r = np.concatenate([mid + t / 2 * np.sin(a), mid + t / 2 * np.sin(b)])
    return np.append(x, x[0]), np.append(r, r[0])


# ---- shape families ----

def spheres():
    re0 = V0 * (6 * VOL / np.pi) ** (1 / 3) / NU
    for kind, fn, label in [("smooth", C.sphere_smooth_re, "measured"),
                            ("rough", C.sphere_rough_re, "estimated"),
                            ("dimpled", C.sphere_dimpled_re, "estimated")]:
        base = float(fn(re0))
        yield make(f"sphere {kind}", "sphere", geo.superellipsoid(1, 1, 1, 2, 40), base, label=label,
                   source=fn.__doc__.split("\n")[0], re_mult=fn(10 ** C.RE_GRID) / base)


def _ellipsoid(name, family, a, b, c):
    semi = np.array([a, b, c], float)
    lam = semi / np.sqrt(semi[[1, 2, 0]] * semi[[2, 0, 1]])
    cds = []
    for i in range(3):
        j, k = [q for q in range(3) if q != i]
        skew = 1 + 0.2 * (1 - min(semi[j], semi[k]) / max(semi[j], semi[k]))
        cds.append(C.spheroid(lam[i]) * skew)
    return make(name, family, geo.superellipsoid(a, b, c, 2, 40), cds,
                source="spheroid table: disk 1.17 and sphere 0.47 handbook, 2:1 given, rest interpolated")


def spheroids():
    for lam in [0.2, 0.33, 0.5, 0.75, 1.5, 2, 3, 4, 5]:
        yield _ellipsoid(f"spheroid L/W={lam}", "spheroid", lam, 1, 1)


def triaxials():
    for a, b in product([1, 1.5, 2, 3, 4], [1.25, 1.5, 2]):
        yield _ellipsoid(f"triaxial {a}:{b}:1", "triaxial", a, b, 1)


def superellipsoids():
    for p in [1, 1.25, 1.5, 3, 4, 6, 10]:
        base = float(np.interp(p, [1, 2, 3, 4, 6, 10], [0.80, 0.47, 0.65, 0.80, 0.92, 1.00]))
        yield make(f"superellipsoid p={p}", "superellipsoid", geo.superellipsoid(1, 1, 1, p), base,
                   source="between octahedron 0.80, sphere 0.47, cube 1.05")


def teardrops():
    for lam, m in product([1.5, 2, 3, 4, 5, 6], [0.2, 0.35, 0.5]):
        front = C.teardrop(lam, m)
        side = C.side_of_revolution(lam)
        yield make(f"teardrop L/W={lam} max@{int(m * 100)}%", "teardrop",
                   geo.revolve(*teardrop_profile(lam, m)),
                   [front, side, side], [2.0 * front, side, side],
                   source="3:1 value given (0.10); other L/W and position estimated")


def capsules_cylinders():
    for lam in [1.25, 1.5, 2, 3, 4, 5]:
        s = C.side_of_revolution(lam)
        yield make(f"capsule L/W={lam}", "capsule", geo.revolve(*capsule_profile(lam)),
                   [C.capsule(lam), s, s], source="sphere at L/W=1, longer ones estimated")
    for lam in [0.5, 1, 2, 3, 4, 5]:
        s = C.cylinder_side(lam)
        yield make(f"cylinder L/W={lam}", "cylinder", geo.revolve(*cylinder_profile(lam)),
                   [C.cylinder_axial(lam), s, s], label="measured",
                   source="axial and side: " + C.HOERNER)


def cones_hemispheres():
    for lam, rf in product([0.5, 1, 2], [0.0, 0.4]):
        half = np.degrees(np.arctan(0.5 / lam))
        apex = C.cone_apex(half) * (0.85 if rf else 1.0)
        base = 1.10 if rf else 1.15
        V, F = geo.revolve(*cone_profile(lam, rf))
        kind = "rounded cone" if rf else "cone"
        label = "estimated" if rf else "measured"
        src = "cone half-angle table, " + C.HOERNER
        yield make(f"{kind} L/W={lam} apex fwd", kind, (V, F), [apex, 0.7, 0.7], [base, 0.7, 0.7],
                   label=label, source=src)
        yield make(f"{kind} L/W={lam} base fwd", kind, (V * [-1, 1, 1], F[:, ::-1]),
                   [base, 0.7, 0.7], [apex, 0.7, 0.7], label=label, source=src)
    t = np.linspace(0, np.pi / 2, 30)
    x, r = np.concatenate([[0], 0.5 * np.sin(t)]), np.concatenate([[0], 0.5 * np.cos(t)])
    r[-1] = 0
    V, F = geo.revolve(x, r)
    yield make("hemisphere round fwd", "hemisphere", (V, F), [0.42, 0.8, 0.8], [1.17, 0.8, 0.8],
               label="measured", source=C.HOERNER)
    yield make("hemisphere flat fwd", "hemisphere", (V * [-1, 1, 1], F[:, ::-1]),
               [1.17, 0.8, 0.8], [0.42, 0.8, 0.8], label="measured", source=C.HOERNER)


def bullets():
    for lam, tapered in product([2, 3, 4, 5], [False, True]):
        front = (0.18 if tapered else 0.28) + 0.005 * (lam - 2)
        s = C.side_of_revolution(lam)
        yield make(f"ogive L/W={lam} {'tapered' if tapered else 'flat'} tail", "bullet",
                   geo.revolve(*ogive_profile(lam, tapered)), [front, s, s], [0.7, s, s],
                   source="blunt-base / boattail body, estimated")


def tori():
    for k in [1.2, 2, 3, 4, 6]:
        t = np.linspace(0, 2 * np.pi, 49)
        V, F = geo.revolve(np.sin(t), k - np.cos(t))  # tube radius 1, ring radius k
        hole = float(np.interp(k, [1.2, 2, 6], [0.90, 1.00, 1.20]))
        edge = float(np.interp(k, [1.2, 2, 6], [0.55, 0.65, 0.80]))
        src = "cylinder/disk analogy, estimated"
        yield make(f"torus R/a={k} hole fwd", "torus", (V, F), [hole, edge, edge],
                   thickness=2.0, source=src)
        # roll 90 deg about y so the ring axis points up
        W = np.stack([V[:, 2], V[:, 1], -V[:, 0]], 1)
        yield make(f"torus R/a={k} edge-on", "torus", (W, F), [edge, edge, hole],
                   thickness=2.0, source=src)


def ring_wings():
    for t, length in product([0.015, 0.02], [0.03, 0.045, 0.06, 0.09, 0.12]):
        mid_d = VOL / (np.pi * t * length)
        if mid_d < 2 * t:  # hole narrower than one wall
            continue
        outer = (mid_d + t) / 2
        V, F = geo.revolve(*ring_profile(outer, t, length), n=96)
        front_area = np.pi * mid_d * t
        wet = 2 * np.pi * mid_d * length
        front = C.ring_axial(length / t) + 0.006 * wet / front_area
        d, c = 2 * outer, length
        body = make(f"ring wing t={t * 100:.1f}cm L={length * 100:.1f}cm", "ring wing", (V, F),
                    [front, 1.0, 1.0], thickness=t,
                    source="rounded-lip section drag + skin friction, estimated")
        body.fin_cna = np.pi * d * c / (1 + c / d)  # annular-wing lift, estimated
        body.fin_x = c / 4
        yield body


def lenses():
    for t in [0.015, 0.02, 0.025]:
        d = np.sqrt(6 * VOL / (np.pi * t))
        body = make(f"lens/frisbee t={t * 100:.1f}cm D={d * 100:.0f}cm", "lens",
                    geo.superellipsoid(d / 2, d / 2, t / 2, 2, 40), [0.1, 0.1, 1.1],
                    source="flying-disc fit (Morrison/Hummel), transferred to a snow lens")
        body.disc_area = np.pi * d * d / 4
        yield body


def platonic():
    phi = (1 + 5 ** 0.5) / 2

    def cyc(p):
        return [np.roll(p, i) for i in range(3)]

    def signs(p):
        return [np.array(p) * s for s in product([-1, 1], repeat=3)]

    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    cube = np.array(signs([1, 1, 1]), float)
    octa = np.concatenate([np.eye(3), -np.eye(3)])
    dodeca = np.array(signs([1, 1, 1]) + [q for p in signs([0, 1 / phi, phi]) for q in cyc(p)])
    icosa = np.array([q for p in signs([0, 1, phi]) for q in cyc(p)])
    solids = {"tetrahedron": tet, "cube": cube, "octahedron": octa,
              "dodecahedron": np.unique(dodeca.round(9), axis=0),
              "icosahedron": np.unique(icosa.round(9), axis=0)}
    face_cd = {"tetrahedron": 1.15, "cube": 1.05, "octahedron": 0.85, "dodecahedron": 0.70,
               "icosahedron": 0.60}
    vertex_cd = {"tetrahedron": 0.80, "cube": 0.80, "octahedron": 0.75, "dodecahedron": 0.60,
                 "icosahedron": 0.55}
    for name, pts in solids.items():
        V, F = geo.hull(pts)
        n = np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]])
        for view, d, table in [("face", n, face_cd), ("vertex", V[0], vertex_cd)]:
            d = d / np.linalg.norm(d)
            v = np.cross(d, [1, 0, 0])
            c = d[0]
            K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R = np.eye(3) + K + K @ K / (1 + c) if c > -0.999 else np.diag([-1.0, -1.0, 1.0])
            back = vertex_cd[name] if (name == "tetrahedron" and view == "face") else table[name]
            if name == "tetrahedron" and view == "vertex":
                back = face_cd[name]
            real = name == "cube"
            yield make(f"{name} {view} fwd", "polyhedron", (V @ R.T, F),
                       [table[name], face_cd[name], face_cd[name]], [back, face_cd[name], face_cd[name]],
                       label="measured" if real else "estimated",
                       source=("cube face 1.05 / corner 0.80, " + C.HOERNER) if real
                       else "scaled between cube and sphere, estimated")


def _finned_mesh(lam, nfin, span, t_fin):
    """Teardrop plus tail fins, body size solved so that the union holds exactly VOL."""
    profile = geo.revolve(*teardrop_profile(lam, 0.35))
    share = 0.8
    for _ in range(20):
        V, s = geo.scale_to_volume(*profile, VOL * share)
        body_r, length = s * 0.5, s * lam
        x0, chord = -length / 2, 0.25 * length
        meshes = [(V, profile[1])]
        for i in range(nfin):
            a = 2 * np.pi * i / nfin + np.pi / 2
            pts = np.array([[x0 + dx, rr, side * t_fin / 2] for dx in (0, chord)
                            for rr in (0.15 * body_r, body_r + span) for side in (-1, 1)])
            fv, ff = geo.hull(pts)
            R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            meshes.append((fv @ R.T, ff))
        mesh = geo.join(*meshes)
        share += (VOL - geo.solid_properties(*mesh)[0]) / VOL
    return mesh, body_r, x0, chord


def finned():
    t_fin = 0.015
    for lam, nfin, span in product([2.5, 3, 4], [3, 4], [0.015, 0.025]):
        mesh, body_r, x0, chord = _finned_mesh(lam, nfin, span, t_fin)
        front_body = C.teardrop(lam, 0.35) * np.pi * body_r ** 2
        front_fins = nfin * t_fin * span * 0.4     # rounded leading edge
        skin_fins = 0.006 * 2 * nfin * chord * span
        area_x = np.pi * body_r ** 2 + nfin * t_fin * span
        front = (front_body + front_fins + skin_fins) / area_x
        side = C.side_of_revolution(lam, 0.47)
        body = make(f"finned teardrop L/W={lam} {nfin} fins span={span * 100:.1f}cm", "finned teardrop",
                    mesh, [front, side, side], [2 * front, side, side], thickness=t_fin,
                    source="teardrop + thin-wing fins, estimated")
        ar = 2 * span / chord
        cl_alpha = 2 * np.pi * ar / (2 + np.sqrt(4 + ar ** 2))
        body.fin_cna = cl_alpha * chord * span * nfin / 2
        body.fin_x = x0 + 0.5 * chord - geo.solid_properties(*mesh)[2][0]
        yield body


FAMILIES = [spheres, spheroids, triaxials, superellipsoids, teardrops, capsules_cylinders,
            cones_hemispheres, bullets, tori, ring_wings, lenses, platonic, finned]


def all_bodies():
    return [b for fam in FAMILIES for b in fam()]
