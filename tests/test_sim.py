import unittest

import numpy as np

from snowsim import RHO_AIR, VOL, geometry as geo
from snowsim.bodies import finned, make
from snowsim.flight import Batch, point_mass, six_dof
from snowsim.freeform import profile
from snowsim.run import validate


def sphere(cd=0.47):
    return make("s", "sphere", geo.superellipsoid(1, 1, 1, 2, 40), cd)


class SimTests(unittest.TestCase):
    def test_reference_ranges(self):
        (_, r0, a0), (_, r1, a1) = validate()
        self.assertAlmostEqual(r0, 40.8, delta=0.05)
        self.assertAlmostEqual(a0, 45, delta=0.5)
        self.assertAlmostEqual(r1, 30.2, delta=0.2)
        self.assertAlmostEqual(a1, 43, delta=0.5)

    def test_sphere_geometry(self):
        b = sphere()
        d = (6 * VOL / np.pi) ** (1 / 3)
        self.assertAlmostEqual(b.area[0], np.pi * d * d / 4, delta=abs(np.pi * d * d / 4) * 0.005)
        self.assertAlmostEqual(b.surface, np.pi * d * d, delta=abs(np.pi * d * d) * 0.005)
        self.assertAlmostEqual(b.inertia[0], 0.12 * d * d / 10, delta=abs(0.12 * d * d / 10) * 0.005)

    def test_torus_silhouette_keeps_the_hole(self):
        t = np.linspace(0, 2 * np.pi, 49)
        V, F = geo.revolve(np.sin(t), 3 - np.cos(t))
        area, _ = geo.silhouette(V, F, 0)
        self.assertAlmostEqual(area, np.pi * (4 ** 2 - 2 ** 2), delta=abs(np.pi * (4 ** 2 - 2 ** 2)) * 0.02)

    def test_six_dof_without_spin_matches_point_mass_for_a_sphere(self):
        b = sphere()
        r6, aoa = six_dof(Batch([b]), 43, 0, np.array([[1.0, 0, 0]]), 0.0)
        r1 = point_mass(b.cda, 43)
        self.assertAlmostEqual(r6[0], r1[0], delta=abs(r1[0]) * 0.002)

    def test_backspin_carries_a_sphere_further(self):
        b = sphere()
        r, _ = six_dof(Batch([b, b]), 35, [0, 15], np.array([[0, -1.0, 0]] * 2), 0.0)
        self.assertGreater(r[1], r[0] + 0.3)

    def test_optimiser_profiles_are_convex(self):
        genes = np.r_[0.05, 1.0, 0.1, 0.9, 0.1, 0.8, 0.1, 0.05, 3.0]
        x, r = profile(genes)
        slope = np.diff(r) / np.diff(x)
        self.assertLessEqual(np.diff(slope).max(), 1e-6)

    def test_drag_is_exact_along_every_body_axis(self):
        b = make("b", "t", geo.superellipsoid(2, 1, 1, 2, 30), [0.2, 0.8, 0.6])
        v = 20 * np.eye(3)
        F, _ = Batch([b, b, b]).aero(v, np.zeros((3, 3)))
        for i in range(3):
            want = -0.5 * RHO_AIR * b.cd_fwd[i] * b.area[i] * 400
            self.assertAlmostEqual(F[i, i], want, delta=abs(want) * 0.001)

    def test_fins_keep_their_thickness_after_volume_scaling(self):
        for body in finned():
            self.assertAlmostEqual(body.thickness, 0.015, delta=1e-5, msg=body.name)

