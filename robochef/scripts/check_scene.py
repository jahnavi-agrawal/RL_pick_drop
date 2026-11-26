"""Print a validation report for the kitchen scene.

    python robochef/scripts/check_scene.py

Checks: model compiles, resting objects stay put, no unexpected contacts,
every reach target is IK-reachable without the arm hitting the scene, and
containers fit under the outlets.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from robochef.environments.base_env import KitchenBaseEnv  # noqa: E402
from robochef.environments.scene_checks import (  # noqa: E402
    check_reach_target, outlet_clearances, penetrations, resting_drift, unexpected_contacts,
)

DRIFT_TOL = 0.005


def main() -> int:
    env = KitchenBaseEnv()
    m = env.model
    print(f"Model: {m.nbody} bodies, {m.ngeom} geoms, nq={m.nq}, nu={m.nu}")
    failures = 0

    print("\nResting stability (2 s at home pose):")
    for body, moved in resting_drift(env).items():
        ok = moved < DRIFT_TOL
        failures += not ok
        print(f"  {'ok ' if ok else 'BAD'} {body:16s} moved {moved * 1000:6.2f} mm")

    contacts = unexpected_contacts(env)
    deep = penetrations(env)
    print(f"\nUnexpected contacts after settling: {len(contacts)}")
    for a, b, dist in contacts:
        print(f"  BAD {a} <-> {b} ({dist * 1000:.1f} mm)")
    print(f"Penetrations deeper than 2 mm: {len(deep)}")
    for a, b, dist in deep:
        print(f"  BAD {a} <-> {b} ({dist * 1000:.1f} mm)")
    failures += len(contacts) + len(deep)

    print("\nReachability (IK from home, gripper pointing down):")
    print(f"  {'target':20s} {'pose':9s} {'pos err':>8s} {'rot err':>8s}  collisions")
    for name, spec in env.config["reach_targets"].items():
        for r in check_reach_target(env, name, spec):
            ok = r.converged and not r.collisions
            failures += not ok
            hits = ", ".join(f"{a}<->{b}" for a, b, _ in r.collisions) or "-"
            print(f"  {'ok ' if ok else 'BAD'} {r.name:16s} {r.pose:9s} "
                  f"{r.pos_error * 1000:6.1f}mm {r.rot_error:7.3f}r  {hits}")

    print("\nOutlet clearance above a container placed in its region:")
    for label, gap in outlet_clearances(env).items():
        ok = gap > 0.02
        failures += not ok
        print(f"  {'ok ' if ok else 'BAD'} {label:40s} {gap * 1000:6.1f} mm")

    env.close()
    print(f"\n{'All checks passed.' if failures == 0 else f'{failures} check(s) failed.'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
