"""How accurate must the camera pose be for B2, and how accurately could it be recovered from the first image?

Part 1 is measured: the 13,200 B2 rollouts of the development set, sorted by their actual pose error.
Part 2 is a best-case calculation, not a trained network: the robot arm and the table corners are found in the image
with a given precision, and combined with the supplied pose and its sigma. The success for the leftover error is the
average of the 100 real B2 rollout groups with the most similar error.

Runs on the PC in under a minute:  python pose_accuracy.py      (needs numpy only)
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "results"
CAMS = np.array(json.loads((HERE / "dev_cameras.json").read_text())["poses"]).reshape(-1, 4, 4)
FOCAL = 128 / math.tan(math.radians(22.5))          # 256 x 256 image, 45 degree field of view
START = np.array([0, np.pi / 16, 0, -5 * np.pi / 6, 0, np.pi - 0.2, np.pi / 4])     # arm at the start, +-0.02 rad
_g = np.linspace(-0.2, 0.2, 5)
WORKSPACE = np.array([(x, y, z) for x in _g for y in _g for z in (0.80, 0.95)])
LEVELS = (1, 2, 5, 10)                              # sigma per axis, cm and degrees together


def turn(w):
    a = np.linalg.norm(w)
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def moved(T, dt, dr):
    out = T.copy()
    out[:3, 3] += dt
    out[:3, :3] = T[:3, :3] @ turn(dr)
    return out


def project(T, P):
    q = (P - T[:3, 3]) @ T[:3, :3]
    return np.stack([FOCAL * q[:, 0] / -q[:, 2], -FOCAL * q[:, 1] / -q[:, 2]], 1), -q[:, 2]


def error(T, N):
    """total cm, total degrees, and how many pixels the workspace is shifted between the two poses"""
    R = T[:3, :3].T @ N[:3, :3]
    deg = math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(R) - 1) / 2))))
    return 100 * np.linalg.norm(N[:3, 3] - T[:3, 3]), deg, np.linalg.norm(project(T, WORKSPACE)[0] - project(N, WORKSPACE)[0], axis=1).mean()


def rollouts():
    groups = {}
    with open(HERE / "eval_dev" / "rollouts.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] == "B2":
                groups.setdefault((int(r["sigma_t_cm"]), int(r["sigma_r_deg"]), int(r["scene"])), []).append(int(r["success"]))
    rows = []
    for (s_t, s_r, scene), wins in groups.items():
        rng, T = np.random.default_rng([1234, scene]), CAMS[scene - 100_000]
        z_t, z_r = rng.standard_normal(3), rng.standard_normal(3)
        rows.append((s_t, s_r, *error(T, moved(T, z_t * s_t / 100, z_r * math.radians(s_r))), np.mean(wins)))
    return np.array(rows)


def arm_points(q):
    """Panda: elbow, forearm, wrist, flange, both ends of the hand, both finger tips (checked on the demos: 0.5 cm)"""
    T = np.eye(4)
    T[:3, 3] = (-0.56, 0, 0.912)
    P = []
    for (a, d, al), t in zip([(0, .333, 0), (0, 0, -np.pi / 2), (0, .316, np.pi / 2), (.0825, 0, np.pi / 2),
                              (-.0825, .384, -np.pi / 2), (0, 0, np.pi / 2), (.088, 0, np.pi / 2)], q):
        ca, sa, c, s = math.cos(al), math.sin(al), math.cos(t), math.sin(t)
        T = T @ np.array([[c, -s, 0, a], [s * ca, c * ca, -sa, -d * sa], [s * sa, c * sa, ca, d * ca], [0, 0, 0, 1]])
        P.append(T[:3, 3])
    c = math.cos(np.pi / 4)
    hand = lambda x, y, z: (T @ np.array([c * x + c * y, -c * x + c * y, z + .107, 1]))[:3]
    return np.array([*P[3:7], hand(0, 0, 0), hand(0, .1, .03), hand(0, -.1, .03), hand(0, .02, .1), hand(0, -.02, .1)])


def sensitivity(cams):
    """How the visible points move with the 6 pose errors and the unknowns: 7 joint angles, table x, y and direction"""
    rng, out = np.random.default_rng(0), []
    for T in cams:
        x0, y0, a0 = rng.uniform(-.2, .2), rng.uniform(-.2, .2), rng.uniform(0, 2 * np.pi)

        def seen(v):
            c, s = math.cos(a0 + v[15]), math.sin(a0 + v[15])
            corners = [(c * a - s * b + x0 + v[13], s * a + c * b + y0 + v[14], .801) for a in (-.4, .4) for b in (-.4, .4)]
            return project(moved(T, v[:3], v[3:6]), np.r_[arm_points(START + v[6:13]), corners])
        z, depth = seen(np.zeros(16))
        ok = (depth > .05) & (np.abs(z) < 128).all(1)
        out.append((T, np.stack([(seen(h)[0] - seen(-h)[0]) / 2e-5 for h in 1e-5 * np.eye(16)], -1)[ok].reshape(-1, 16)))
    return out


def leftover(views, pixels, true_sigma, told_sigma):
    prior = lambda s: np.diag(np.r_[np.full(3, (s / 100) ** 2), np.full(3, math.radians(s) ** 2),
                                    np.full(7, .02 ** 2), np.full(2, .12 ** 2), 4.0])
    rng, out = np.random.default_rng(1), []
    for T, J in views:
        noise = pixels ** 2 * np.eye(len(J))
        K = prior(told_sigma) @ J.T @ np.linalg.inv(J @ prior(told_sigma) @ J.T + noise)
        A = np.eye(16) - K @ J
        C = (A @ prior(true_sigma) @ A.T + K @ noise @ K.T)[:6, :6]
        out += [error(T, moved(T, v[:3], v[3:])) for v in rng.multivariate_normal(np.zeros(6), (C + C.T) / 2, 2, method="eigh")]
    return np.array(out)


def main():
    X = rollouts()
    success = 100 * X[:, 5]
    print("MEASURED: B2 success by total error")
    for name, col, mask, edges in (("rotation only, degrees", 3, X[:, 0] == 0, (.01, 2, 3, 4, 5, 7, 9, 12, 40)),
                                   ("position only, cm", 2, X[:, 1] == 0, (.01, 2, 3, 4, 5, 7, 9, 12, 40)),
                                   ("all: shift of the workspace, pixels", 4, X[:, 4] >= 0, (0, .01, 6, 9, 12, 16, 20, 30, 45, 310))):
        print(" ", name)
        for a, b in zip(edges[:-1], edges[1:]):
            m = mask & (X[:, col] >= a) & (X[:, col] < b)
            print(f"    {a:>5} to {b:<4} {success[m].mean():5.1f}%  ({m.sum()} cases x 3 checkpoints)")
    clean = success[(X[:, 0] == 0) & (X[:, 1] == 0)].mean()
    now = [success[(X[:, 0] == s) & (X[:, 1] == s)].mean() for s in LEVELS]
    shift = [np.median(X[(X[:, 0] == s) & (X[:, 1] == s), 4]) for s in LEVELS]
    print("  typical shift at 1/2/5/10:", np.round(shift), "pixels")

    unit = np.array([3., 3., 6.])
    known = X[X[:, 4] > 0]

    def expected(errors):
        near = [np.argpartition((((known[:, 2:5] - e) / unit) ** 2).sum(1), 100)[:100] for e in errors]
        return np.mean([100 * known[i, 5].mean() for i in near])
    views = sensitivity(CAMS[::2])
    print("\nCALCULATED: B2 success at sigma 0/1/2/5/10 (cm and degrees), and the average")
    show = lambda name, v, first=clean: print(f"  {name:44}", " ".join(f"{x:5.1f}" for x in (first, *v)), f"  average {np.mean([first, *v]):.1f}")
    show("B2 now (measured)", now)
    for pixels in (4, 8):
        errors = [leftover(views, pixels, s, s) for s in LEVELS]
        show(f"corrected, image precision {pixels} px, knows sigma", [expected(e) for e in errors])
        show(f"corrected, image precision {pixels} px, assumes 3", [expected(leftover(views, pixels, s, 3)) for s in LEVELS],
             min(clean, expected(leftover(views, pixels, 0, 3))))      # it "corrects" a pose that was already right
        print("    leftover shift, pixels:", np.round([np.median(e[:, 2]) for e in errors], 1),
              " total cm:", np.round([np.median(e[:, 0]) for e in errors], 1), " total degrees:", np.round([np.median(e[:, 1]) for e in errors], 1))


if __name__ == "__main__":
    main()
