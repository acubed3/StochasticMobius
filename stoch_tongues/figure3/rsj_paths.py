"""Reproduce the paired first-completion experiment for Figure 3(g).

Run python rsj_paths.py [--jobs 3] from any directory. Only NumPy is needed.
Each bias has its own PCG64 stream, independent of the number of workers.
"""
import argparse
import csv
import json
import math
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


CASES = ((1.05, 63002), (1.14, 63003), (1.22, 63001))
TURN = 2 * math.pi
T = TURN  # A = omega = winding = 1
D, RC = 0.05, TURN / 64
K, PREP, HORIZON, M = 12_000, 20, 30, 512
Z = 1.959964
DEFAULT_DIR = Path(__file__).resolve().parent / "data" / "rsj"


def attracting_lift(B):
    """RK4 orbit in the shifted convention, including the final point."""
    dt = T / M
    drive = B + np.cos(np.arange(2 * M + 1) * (dt / 2))
    phi = np.empty(M + 1)
    phi[0] = 0.0
    for iteration in range(1, 201):
        for j in range(M):
            u = phi[j]
            k1 = drive[2*j] - math.cos(u)
            k2 = drive[2*j+1] - math.cos(u + 0.5*dt*k1)
            k3 = drive[2*j+1] - math.cos(u + 0.5*dt*k2)
            k4 = drive[2*j+2] - math.cos(u + dt*k3)
            phi[j+1] = u + dt*(k1 + 2*k2 + 2*k3 + k4)/6
        residual = abs(phi[-1] - phi[0] - TURN)
        if residual < 1e-13:
            break
        phi[0] = phi[-1] - TURN
    else:
        raise RuntimeError(f"No converged winding-one lift at B={B}")

    log_mu = dt * np.sin(phi[:-1]).sum()
    # Reflection symmetry gives the unstable orbit -phi_s(T-t) mod 2 pi.
    separation = np.abs((phi + phi[::-1] + math.pi) % TURN - math.pi).min()
    if not (0 < math.exp(log_mu) < 1 and separation > RC):
        raise RuntimeError(f"Stability or core separation failed at B={B}")
    return phi, dict(iterations=iteration, residual=float(residual),
                     mu=math.exp(log_mu), n_rel=float(-1/log_mu),
                     minimum_separation=float(separation))


class Ensemble:
    """Moving displacement from the last confirmed lift, never phase-wrapped."""

    def __init__(self, phi):
        self.phi = phi
        self.c = np.cos(phi)
        self.steps = len(phi) - 1
        self.dt = T / self.steps
        self.x = np.zeros(K)
        self.k = np.zeros(K, dtype=np.int32)
        self.hit = np.zeros(K, dtype=np.int32)

    def step(self, n, j, eta):
        # n=-PREP,...,-1 during preparation. n=0 begins observation.
        x, dt = self.x, self.dt
        v0 = self.c[j] - np.cos(self.phi[j] + x)
        predictor = x + dt*v0 + eta
        v1 = self.c[j+1] - np.cos(self.phi[j+1] + predictor)
        x += (0.5*dt)*(v0 + v1) + eta

        crossed = np.flatnonzero(np.abs(x) >= TURN - RC)
        if crossed.size:
            sign = np.sign(x[crossed]).astype(np.int32)
            if n >= 0:
                first = self.hit[crossed] == 0
                self.hit[crossed[first]] = sign[first] * (n*self.steps + j + 1)
            self.k[crossed] += sign
            x[crossed] -= TURN*sign  # keep the overshoot, including during preparation


def wilson(p):
    shift = Z**2 / (2*K)
    half = Z * math.sqrt(p*(1-p)/K + Z**2 / (4*K*K))
    return max(0., (p+shift-half)/(1+2*shift)), min(1., (p+shift+half)/(1+2*shift))


def simulate(case):
    B, seed = case
    phi, orbit = attracting_lift(B)
    fine, coarse = Ensemble(phi), Ensemble(phi[::2])
    rng = np.random.Generator(np.random.PCG64(seed))
    sigma = math.sqrt(2*D*T/M)
    for n in range(-PREP, HORIZON):
        if n == 0:
            initial_indices = np.stack([e.k for e in (fine, coarse)])
        for j in range(0, M, 2):
            # Keep the entire vector of K paths even after the first completion.
            a = sigma*rng.standard_normal(K)
            b = sigma*rng.standard_normal(K)
            fine.step(n, j, a)
            fine.step(n, j+1, b)
            coarse.step(n, j//2, a+b)

    rows = []
    for N in range(HORIZON+1):
        alive = [(e.hit == 0) | (np.abs(e.hit) > N*e.steps) for e in (fine, coarse)]
        counts = [int(a.sum()) for a in alive]
        disagreements = int(np.count_nonzero(alive[0] != alive[1]))
        for e, count in zip((fine, coarse), counts):
            p = count/K
            lo, hi = wilson(p)
            rows.append(dict(B=B, N=N, steps=e.steps, seed=seed, relaxation=PREP,
                             paths=K, survivors=count, survival=p, lower=lo, upper=hi,
                             disagreements=disagreements, paired_change=(counts[0]-counts[1])/K))
    return rows, orbit, initial_indices, np.stack((fine.hit, coarse.hit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if args.jobs == 1:
        results = list(map(simulate, CASES))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(simulate, CASES))

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "rsj_paths.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0][0][0].keys())
        writer.writeheader()
        for rows, *_ in results:
            writer.writerows(rows)
    np.savez_compressed(args.out / "rsj_first_hits.npz",
                        B=[b for b, _ in CASES], steps=[M, M//2],
                        initial_k=np.stack([r[2] for r in results]),
                        signed_step=np.stack([r[3] for r in results]))
    metadata = dict(
        python=platform.python_version(), numpy=np.__version__,
        drift="B + cos(t) - cos(phi)", A=1, omega=1, winding=1, D=D, r_c=RC,
        completion="Hit |x| >= 2pi-r_c after a corrected step. Recenter by one signed turn.",
        preparation="Start at x=k=0. Keep all paths and their x,k at observation phase zero.",
        solver="RK4 deterministic lift, stochastic Heun with variance 2 D dt",
        random="NumPy PCG64. One vector each fine step. Paired consecutive increments summed.",
        paths_per_bias=K, relaxation_periods=PREP, observation_periods=HORIZON,
        steps_per_period=[M, M//2], pointwise_Wilson_z=Z,
        paired_change="fine survival minus coarse survival, same value in both rows",
        disagreements="count of unequal survival indicators at this horizon",
        archive="initial_k and signed_step indexed by bias, grid, path. Signed first step is "
                "one-based, sign gives direction, zero means no completion during observation.",
        cases=[dict(B=b, seed=s, orbit=r[1]) for (b, s), r in zip(CASES, results)])
    (args.out / "rsj_paths.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    for rows, *_ in results:
        g = [r for r in rows if r["steps"] == M and r["N"] in (1, 3, 5, 10, 15, 20, 25, 30)]
        print(f"B={g[0]['B']} survivors:", [r["survivors"] for r in g],
              "max |paired change|:", max(abs(r["paired_change"]) for r in g))


if __name__ == "__main__":
    main()
