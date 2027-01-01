# snowball-sim

Compares snowball shapes by throw range. Every shape has mass 0.12 kg and snow density 450 kg/m³, and is launched from height 0 at 20 m/s.

```
pip install -r requirements.txt
python -m snowsim.run          # about 3 minutes; writes results/
python -m unittest
```

## Results

Level 2 (6-DOF). Best launch angle and spin (0 to 15 rev/s) for each shape.

| Rank | Shape | Range (m) | Angle | Spin (rev/s) | CdA (cm²) | Range at Cd −30% / +30% |
|---|---|---|---|---|---|---|
| 1 | teardrop 2:1, widest at 35% | 38.3 | 45° | 15 spiral | 5.0 | 39.1 / 37.4 |
| 2 | teardrop 2:1, widest at 50% | 38.1 | 45° | 15 spiral | 5.2 | 39.0 / 37.3 |
| 3 | finned teardrop 4:1, 3 fins | 38.1 | 37.5° | 10 spiral | 6.7 | 39.1 / 37.2 |
| 4 | teardrop 2:1, widest at 20% | 38.0 | 45° | 15 spiral | 5.5 | 38.9 / 37.1 |
| 5 | finned teardrop 2.5:1, 4 fins | 37.8 | 42.5° | 15 spiral | 6.8 | 38.8 / 37.0 |

For comparison, with no drag the range is 40.8 m. A dimpled sphere reaches 36.8 m, a smooth sphere 33.0 m and a cube 26.2 m.

All outputs: [`results/results.csv`](results/results.csv), [`results/ranking.png`](results/ranking.png), STL files of the top 5 in `results/top5_stl/`.

### What to take from it

* **The top places are too close to separate.** The top five differ by less than 0.5 m. The drag values are mostly estimates, and their error is larger than that difference.
* **Long shapes tumble.** Held nose-first (Level 1), a 6:1 teardrop reaches 39.5 m. In 6-DOF it turns end over end and reaches 30.2 m.
* **A teardrop has no aerodynamic stability of its own.** The top results depend on 15 rev/s of spiral spin, the highest rate tested. Without spin the 2:1 teardrop reaches 32.2 m.

### Validation

| Case | Expected | Simulated |
|---|---|---|
| No drag | 40.8 m at 45° | 40.77 m at 45.0° |
| Smooth sphere, Cd 0.47 | about 30.2 m at 43° | 30.24 m at 42.75° |

These check the integrator and the drag formula. They do not check the drag data or the 6-DOF moment model. No throw has been measured.

## Model

**Level 1.** Point mass, quadratic drag, RK4. The body is assumed to stay nose-first.

**Level 2.** 6-DOF rigid body (quaternion attitude). Initial nose offset is 2°, which starts any instability.

* Drag per body axis. Exact at 0° angle of attack. The part above the smallest CdA grows with sin²α.
* Munk (added-mass) moment from the equivalent ellipsoid, multiplied by 0.7 (estimated).
* Magnus lift: baseball fit `CL = 1/(2.32 + 0.4/S)`, applied to all non-disc shapes (estimated).
* Lens/frisbee: flying-disc lift, drag and moment coefficients.
* Fins and ring wings: thin-wing lift slope at a fixed point.

**Level 3 (OpenFOAM)** is not done. The STL files are a starting point for it.

## Drag data

Each row of the CSV has `cd_label` and `cd_source`. No value is from CFD.

* **measured** means a published wind-tunnel value or a fit to such data: smooth sphere, cylinder, cone, hemisphere, cube. These numbers were **not checked against the primary books or papers**. In the 6-DOF runs, their broadside values are still estimates.
* **estimated** is everything else, including the rough and dimpled spheres, teardrops, spheroids other than the sphere, and fins.
* The disc coefficients come from V. R. Morrison, [The Physics of Frisbees](https://web.mit.edu/womens-ult/www/smite/frisbee_physics.pdf). The moment coefficients are recalled from Hummel (2003) and not verified.
* Only spheres have Cd that varies with Reynolds number.

Replace values in [`snowsim/cd.py`](snowsim/cd.py) and [`snowsim/bodies.py`](snowsim/bodies.py) when better data is available.

## Free-form shape

CMA-ES tunes 8 spline radii and the length/width ratio. The profile is kept convex. It scores 40.3 m, but **it is not ranked**.

Its Cd of 0.037 comes from a 3-constant drag model fitted to five known shapes. The optimiser places the tail just below the model's 22° separation angle. With the threshold at 20°, the same shape has Cd 0.28. Only CFD or a wind tunnel can settle it.

## Feasibility and stability

* **Minimum thickness** is the smallest overall width, tube diameter, wall or fin thickness. Sharp tips and trailing edges are ignored, although real snow will not hold them. One shape fails the 1.5 cm limit.
* **Center of pressure** is `cp_ahead_of_cm_cm`, taken at 5° angle of attack. It includes the Munk moment, so it can lie outside the body.
* **`max_aoa_deg`** is blank for backspin, where the body turns end over end by design.

## Limits of the sweep

* Angles are tried in 2.5° steps.
* The Cd ±30% runs keep each shape's spin and search the angle again.
* A capsule cannot have length/width below 1, so capsules start at 1.25.
* Shape parameters are sampled on a grid. Only the free-form profile is optimised.
