"""Drag data. All Cd are on frontal (silhouette) area unless stated.

Labels: "measured" = published wind-tunnel value or a fit to such data,
"CFD" (none yet), "estimated" = interpolation or engineering judgement.
The handbook numbers below were NOT checked against the primary books/papers.
"""
import numpy as np

RE_GRID = np.linspace(3.0, 6.0, 121)  # log10(Re)

HOERNER = "Hoerner 1965 / handbook tables (not re-checked)"


def _interp(x, table):
    xs, ys = zip(*table)
    return float(np.interp(x, xs, ys))


def sphere_smooth_re(re):
    """Morrison (2013) correlation for the smooth-sphere curve, fit to measurements."""
    return (24 / re + 2.6 * (re / 5) / (1 + (re / 5) ** 1.52)
            + 0.411 * (re / 2.63e5) ** -7.94 / (1 + (re / 2.63e5) ** -8.0)
            + 0.25 * (re / 1e6) / (1 + re / 1e6))


def sphere_rough_re(re):
    """Rough sphere, early drag crisis. Shape follows Achenbach (1974); points are estimated."""
    return np.interp(np.log10(re), [3, 4, 4.6, 4.8, 4.95, 5.05, 5.3, 6],
                     [0.44, 0.47, 0.47, 0.40, 0.27, 0.25, 0.32, 0.38])


def sphere_dimpled_re(re):
    """Golf-ball-like dimples. Trend from Bearman & Harvey (1976); points are estimated."""
    return np.interp(np.log10(re), [3, 4, 4.5, 4.7, 4.9, 5.1, 5.4, 6],
                     [0.44, 0.47, 0.42, 0.28, 0.25, 0.25, 0.27, 0.30])


def spheroid(lam):
    """lam = length along flow / width. 0 is a disk."""
    return _interp(np.log(lam), [(np.log(a), b) for a, b in
                                 [(0.05, 1.17), (0.2, 1.05), (0.5, 0.75), (1, 0.47),
                                  (2, 0.27), (3, 0.22), (5, 0.20), (20, 0.20)]])


def side_of_revolution(lam, at_one=0.47):
    """Broadside flow on an elongated body of revolution."""
    return _interp(lam, [(1, at_one), (2, 0.65), (5, 0.80), (10, 0.90)])


TEARDROP = [(1.5, 0.20), (2, 0.14), (3, 0.10), (4, 0.10), (6, 0.12)]


def teardrop(lam, m):
    return _interp(lam, TEARDROP) * (1 + 3.0 * (m - 0.35) ** 2)


def capsule(lam):
    return _interp(lam, [(1, 0.47), (1.25, 0.40), (1.5, 0.35), (2, 0.30), (3, 0.30), (5, 0.33)])


def cylinder_axial(lam):
    return _interp(lam, [(0.5, 1.15), (1, 0.90), (2, 0.85), (4, 0.87), (5, 0.90)])


def cylinder_side(lam):
    return _interp(lam, [(0.5, 0.80), (1, 0.75), (2, 0.80), (5, 0.90)])


def cone_apex(half_angle_deg):
    return _interp(half_angle_deg, [(10, 0.30), (20, 0.40), (30, 0.50), (45, 0.80),
                                    (60, 0.98), (90, 1.17)])


def ring_axial(chord_over_thickness):
    """Hollow tube with rounded lips, on annular frontal area, skin friction excluded."""
    return _interp(chord_over_thickness, [(1, 0.90), (2, 0.55), (4, 0.30), (8, 0.22)])


# Flying disc, planform area. Morrison "The Physics of Frisbees" (fit to Hummel's data);
# moment coefficients are recalled from Hummel (2003) and unverified.
DISC = dict(cl0=0.15, cla=1.4, cd0=0.08, cda=2.72, a0=np.radians(-4), cm0=-0.08, cma=0.43)
