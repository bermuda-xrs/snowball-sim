"""Run every shape and write results/results.csv, ranking.png, freeform_profile.png, top5_stl/."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import G, MIN_THICK, V0, cd as C
from .bodies import all_bodies
from .flight import Batch, point_mass, six_dof
from .freeform import ANCHORS, cd_of_profile, freeform_body, optimize, profile

ANGLES = np.arange(20.0, 56.0, 2.5)
X, Y, Z = np.eye(3)


def validate():
    """The two reference cases from the brief."""
    out = []
    for name, cda in [("no drag", 0.0), ("smooth sphere Cd=0.47", 0.47 * np.pi * (6 * 0.12 / 450 / np.pi) ** (2 / 3) / 4)]:
        ang = np.arange(35, 50.01, 0.25)
        r = point_mass(cda, ang, dt=0.002)
        out.append((name, float(r.max()), float(ang[r.argmax()])))
    return out


def cases(body):
    """(spin rev/s, axis name, axis, initial nose-up offset) to try for one body."""
    if body.disc_area:
        return [(s, "disc", Z, off) for s in (0, 5, 10, 15) for off in (-5.0, 0.0, 5.0, 10.0, 15.0)]
    out = [(0, "none", X, 2.0)]
    for s in (5, 10, 15):
        out += [(s, "spiral", X, 2.0), (s, "backspin", -Y, 2.0)]
    return out


def level1(bodies, scale=1.0):
    n = len(ANGLES)
    r = point_mass(np.repeat([b.cda * scale / np.interp(np.log10(V0 * b.d_ref / 1.5e-5), C.RE_GRID, b.re_mult)
                              for b in bodies], n),
                   np.tile(ANGLES, len(bodies)),
                   np.repeat([b.re_mult for b in bodies], n, axis=0), bodies[0].d_ref).reshape(-1, n)
    return r.max(1), ANGLES[r.argmax(1)]


def level2(bodies, plan, angles, scale=1.0, dt=0.002, chunk=4000):
    """plan: list of (body index, spin, axis name, axis, offset); every angle is tried for each."""
    rows = [(p, a) for p in plan for a in angles]
    rng, aoa = [], []
    for i in range(0, len(rows), chunk):
        part = rows[i:i + chunk]
        r, w = six_dof(Batch([bodies[p[0]] for p, _ in part], scale), [a for _, a in part],
                       [p[1] for p, _ in part], np.array([p[3] for p, _ in part]),
                       [p[4] for p, _ in part], dt=dt)
        rng.append(r)
        aoa.append(w)
    n = len(angles)
    return np.concatenate(rng).reshape(-1, n), np.concatenate(aoa).reshape(-1, n)


def center_of_pressure(body):
    """CP distance ahead of the CM along x (m) at 5 deg angle of attack, no spin."""
    a = np.radians(5)
    F, T = Batch([body]).aero(V0 * np.array([[np.cos(a), 0, -np.sin(a)]]), np.zeros((1, 3)))
    return float(-T[0, 1] / F[0, 2]) if abs(F[0, 2]) > 1e-9 else 0.0


def simulate(bodies, angles=ANGLES):
    plan = [(i, *c) for i, b in enumerate(bodies) for c in cases(b)]
    rng, aoa = level2(bodies, plan, angles)
    rows = []
    l1, l1a = level1(bodies)
    for i, b in enumerate(bodies):
        idx = [k for k, p in enumerate(plan) if p[0] == i]
        k = max(idx, key=lambda k: rng[k].max())
        j = int(rng[k].argmax())
        still = max((rng[q].max() for q in idx if plan[q][1] == 0))
        xcp = center_of_pressure(b)
        margin = -xcp / b.length
        rows.append(dict(
            name=b.name, family=b.family, range_m=rng[k, j], angle_deg=angles[j], spin_rps=plan[k][1],
            spin_axis=plan[k][2], nose_offset_deg=plan[k][4], range_nospin_m=still, range_level1_m=l1[i],
            angle_level1_deg=l1a[i], cda_cm2=b.cda * 1e4, cd=b.cda / (b.disc_area or b.area[0]),
            cd_label=b.label, cd_source=b.source, surface_cm2=b.surface * 1e4,
            min_thickness_cm=b.thickness * 100, cp_ahead_of_cm_cm=xcp * 100, static_margin=margin,
            stability="stable" if margin > 0.02 else "unstable" if margin < -0.02 else "neutral",
            max_aoa_deg="" if plan[k][2] == "backspin" else aoa[k, j], feasible=b.thickness >= MIN_THICK - 1e-6, _plan=plan[k]))
    for scale, key in [(0.7, "range_cd_minus30_m"), (1.3, "range_cd_plus30_m")]:
        r, _ = level2(bodies, [r["_plan"] for r in rows], angles, scale)
        for row, v in zip(rows, r.max(1)):
            row[key] = v
    for row in rows:
        del row["_plan"]
    return rows


def ranked(row):
    """The free-form Cd sits on the model's own separation threshold, so it is not ranked."""
    return bool(row["feasible"]) and row["family"] != "free-form"


def chart(rows, path):
    ok = sorted((r for r in rows if r["feasible"]), key=lambda r: -r["range_m"])
    best = {}
    for r in ok:
        best.setdefault(r["family"], r)
    top = list(best.values())[::-1]
    y = np.arange(len(top))
    val = np.array([r["range_m"] for r in top])
    err = np.array([[r["range_m"] - r["range_cd_plus30_m"] for r in top],
                    [r["range_cd_minus30_m"] - r["range_m"] for r in top]]).clip(0)
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(top) + 2))
    bars = ax.barh(y, val, xerr=err, color="#4477aa", capsize=3)
    for bar, r in zip(bars, top):
        if not ranked(r):
            bar.set(color="#bbbbbb", hatch="//", edgecolor="#777777")
    ax.plot([r["range_level1_m"] for r in top], y, "D", color="#ee6677", label="Level 1 (held nose-first)")
    ax.set_yticks(y, [f"{r['name']}  [{r['cd_label'] if ranked(r) else 'NOT RANKED: model artefact'}]" for r in top], fontsize=8)
    for yy, r in zip(y, top):
        ax.text(0.5, yy, f"{r['range_m']:.1f} m @ {r['angle_deg']:.0f}°, {r['spin_rps']:.0f} rev/s",
                va="center", color="white", fontsize=7.5)
    ax.axvline(V0 ** 2 / G, ls=":", color="gray", label="no drag")
    ax.set_xlabel("range (m), 6-DOF; bars: Cd ±30%")
    ax.set_title("Best feasible shape of each family (0.12 kg, 20 m/s)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_stl(path, mesh):
    V, F = mesh
    with open(path, "w") as f:
        f.write("solid s\n")
        for tri in V[F] * 1000:  # millimetres
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n = n / (np.linalg.norm(n) or 1)
            f.write("facet normal %g %g %g\nouter loop\n" % tuple(n))
            f.writelines("vertex %g %g %g\n" % tuple(v) for v in tri)
            f.write("endloop\nendfacet\n")
        f.write("endsolid s\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--generations", type=int, default=150)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "top5_stl").mkdir(parents=True, exist_ok=True)

    for name, r, a in validate():
        print(f"validate {name}: {r:.2f} m at {a:.2f} deg")
    genes = optimize(args.generations)
    x, r = profile(genes)
    bodies = all_bodies() + [freeform_body(genes)]
    print(f"{len(bodies)} shapes")
    rows = simulate(bodies)
    rows.sort(key=lambda r: (not ranked(r), -r["range_m"]))
    rank = 0
    for row in rows:
        rank += ranked(row)
        row["rank"] = rank if ranked(row) else ""
    keys = ["rank"] + [k for k in rows[0] if k != "rank"]
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)
                     for k, v in row.items()} for row in rows)
    chart(rows, out / "ranking.png")

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(x, r, "k", x, -r, "k")
    ax.set_aspect("equal")
    ax.set_title(f"CMA-ES profile (nose right), model Cd = {cd_of_profile(x, r):.3f}")
    fig.tight_layout()
    fig.savefig(out / "freeform_profile.png", dpi=140)
    plt.close(fig)

    by_name = {b.name: b for b in bodies}
    for old in (out / "top5_stl").glob("*.stl"):
        old.unlink()
    for row in rows[:5]:
        stem = "".join(c if c.isalnum() else "_" for c in row["name"])
        write_stl(out / "top5_stl" / f"{row['rank']}_{stem}.stl", by_name[row["name"]].mesh)
    for name, (shape, target) in ANCHORS.items():
        print(f"free-form Cd model {name}: {cd_of_profile(*shape):.3f} (anchor {target})")
    for row in rows[:10]:
        print(f"{row['rank']:>3} {row['name']:<45} {row['range_m']:.2f} m  {row['angle_deg']} deg  "
              f"{row['spin_rps']} rps {row['spin_axis']}  aoa {row['max_aoa_deg']:.0f}  L1 {row['range_level1_m']:.2f}")


if __name__ == "__main__":
    main()
