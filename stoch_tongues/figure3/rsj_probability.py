"""Stationary completion rates and direct survival for the driven RSJ cut.

Run from any directory with Python, NumPy, SciPy and Numba. No archived
activity counts or Monte Carlo observations enter the probability solver.
"""
import argparse
import csv
import json
import math
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numba
import numpy as np
import scipy
from numba import njit
from scipy.optimize import brentq

T = 2*math.pi  # A = omega = winding = 1
D, ALPHA = 0.05, 0.10
LIMIT = -math.log1p(-ALPHA)
GRIDS = [(256, 1536), (512, 6144)]
BIASES = (1.05, 1.14, 1.22)
HORIZONS = (1, 3, 5, 10, 20, 30)
OUT = Path(__file__).resolve().parent / "data" / "rsj"


@njit(nogil=True, cache=True)
def attracting_lift(B, M, radius):
    dt = T/M
    forcing = B + np.cos(np.arange(2*M+1)*(dt/2))
    phi = np.zeros(M+1)
    for it in range(200):
        for j in range(M):
            u = phi[j]
            a = forcing[2*j] - math.cos(u)
            b = forcing[2*j+1] - math.cos(u + dt*a/2)
            c = forcing[2*j+1] - math.cos(u + dt*b/2)
            d = forcing[2*j+2] - math.cos(u + dt*c)
            phi[j+1] = u + dt*(a+2*b+2*c+d)/6
        err = abs(phi[M]-phi[0]-T)
        if err < 1e-13:
            break
        phi[0] = phi[M] - T
    if err >= 1e-12:
        raise ValueError("No winding-one lift")
    log_mu = dt * np.sin(phi[:-1]).sum()
    gap = np.abs((phi+phi[::-1]+math.pi) % T - math.pi).min()
    if not (0 < math.exp(log_mu) < 1 and gap > radius):
        raise ValueError("Attracting lift or core separation check failed")
    return phi, log_mu, gap, err


@njit(inline="always")
def stage(p, out, drift, cx, sx, c, s, diff, insert, minus_rc, plus_rc):
    # Euler stage on masses. p[0] and p[-1] are absorbing endpoints, always zero.
    # diff +/- drift_i = dt * q_i^+/- . cx and sx include dt/(2h).
    end = len(p) - 1
    for i in range(1, end):
        drift[i] = c*cx[i] + s*sx[i]
    for i in range(1, end):
        out[i] = ((1-2*diff)*p[i] + (diff+drift[i-1])*p[i-1]
                  + (diff-drift[i+1])*p[i+1])
    forward = (diff+drift[end-1])*p[end-1]
    backward = (diff-drift[1])*p[1]
    if insert:
        out[minus_rc] += forward
        out[plus_rc] += backward
    return forward, backward


@njit(nogil=True, cache=True)
def propagate(B, J, M, divisor, max_n):
    if J % divisor != 0:
        raise ValueError("Capture points must lie on the grid")
    dt, h = T/M, T/J
    diff = D*dt/h**2
    # |v| <= 2 gives a uniform nonnegativity test at all phases and nodes.
    if diff < dt/h or 2*diff > 1:
        raise ValueError("Refine the space or time grid for nonnegative steps")
    phi, log_mu, gap, orbit_err = attracting_lift(B, M, T/divisor)
    cosphi, sinphi = np.cos(phi), np.sin(phi)
    r = J//divisor
    mid = J-r
    x = h*np.arange(-mid, mid+1)
    cx = (dt/(2*h))*(1-np.cos(x))
    sx = (dt/(2*h))*np.sin(x)
    drift = np.zeros_like(x)
    p = np.zeros_like(x)
    p[mid] = 1.
    predictor = np.zeros_like(p)
    corrector = np.zeros_like(p)
    survival = np.ones(max_n+1)
    max_balance, min_mass = 0., 0.
    stationary, prep = False, 0
    gamma_plus, gamma_minus, residual = 0., 0., 1.
    absorb_loss = 0.
    for period in range(1, 201+max_n):
        reinject = not stationary or period == prep+1
        start = p.copy()
        fp, fm = 0., 0.
        for j in range(M):
            a, b = stage(p, predictor, drift, cx, sx, cosphi[j], sinphi[j],
                         diff, reinject, mid-r, mid+r)
            u, v = stage(predictor, corrector, drift, cx, sx, cosphi[j+1],
                         sinphi[j+1], diff, reinject, mid-r, mid+r)
            for i in range(1, len(p)-1):
                p[i] = 0.5*(p[i]+corrector[i])
            fp += 0.5*(a+u)
            fm += 0.5*(b+v)
        mass = p.sum()
        min_mass = min(min_mass, p.min())
        if reinject:
            max_balance = max(max_balance, abs(1-mass))
            if not stationary:
                residual = np.abs(p-start).sum()
                if residual < 1e-11:
                    stationary, prep = True, period
            else:
                # The rate period and the absorbing run both start at p_*.
                gamma_plus, gamma_minus = fp, fm
                p[:] = start
                survival[0] = p.sum()
        else:
            n = period-prep-1
            absorb_loss += fp + fm
            survival[n] = mass
            max_balance = max(max_balance, abs(mass+absorb_loss-1))
            if mass > survival[n-1]+1e-12:
                raise ArithmeticError("Survival increased")
            if n == max_n:
                if max_balance > 1e-10 or min_mass < -1e-14:
                    raise ArithmeticError("Mass or flux balance failed")
                return (survival, gamma_plus, gamma_minus, math.exp(log_mu),
                        -1/log_mu, gap, orbit_err, prep, residual, max_balance, min_mass)
    raise ArithmeticError("The periodic distribution did not converge")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def calculate(jobs, out):
    evaluations = {}

    @lru_cache(maxsize=None)
    def evaluate(B, J, M, divisor=64):
        result = propagate(B, J, M, divisor, 30)
        surv, gp, gm, mu, nrel, gap, orbit_err, prep, residual, balance, minimum = result
        if not np.all(np.isfinite(surv)) or not (gp > 0 and gm > 0 and abs(surv[0]-1) < 1e-10):
            raise ArithmeticError(f"Invalid probability solution for {B=}, {J=}")
        index = dict(B=B, J=J, M=M, divisor=divisor, r_c=T/divisor, D=D)
        rates = dict(**index, multiplier=mu, n_rel=nrel, min_separation=gap,
                     orbit_residual=orbit_err, periods=prep, residual=residual,
                     max_mass_error=balance, min_mass=minimum, gamma_plus=gp,
                     gamma_minus=gm, gamma_sum=gp+gm)
        rows = [dict(**index, N=n, direct=s, rate=math.exp(-n*(gp+gm)),
                     rate_minus_direct=math.exp(-n*(gp+gm))-s)
                for n, s in enumerate(surv)]
        evaluations[J, M, divisor, B] = (rates, rows)
        return surv, gp+gm

    grid = [b/100 for b in range(105, 131)]

    def boundary(task):
        J, M, N, kind = task

        def objective(B):
            surv, rate = evaluate(B, J, M)
            Q = -math.log(surv[N]) if kind == "direct" else N*rate
            return math.log(Q/LIMIT)

        f = [objective(b) for b in grid]
        brackets = [(a, b) for a, b, fa, fb in zip(grid, grid[1:], f, f[1:])
                    if fa > 0 and fb <= 0]
        if not brackets:
            raise ValueError(f"No upward survival crossing at {task}")
        left, right = brackets[0]
        root = brentq(objective, left, right, xtol=1e-12)
        residual = objective(root)
        if abs(residual) >= 1e-8 or not (objective(root-1e-6) > 0 > objective(root+1e-6)):
            raise ArithmeticError(f"Unresolved or reversed crossing at {task}")
        return {f"B_{kind}": root, f"residual_{kind}": residual,
                f"left_{kind}": left, f"right_{kind}": right,
                f"crossings_{kind}": len(brackets), f"status_{kind}": "first upward"}

    evaluate(grid[0], *GRIDS[0])  # compile once before starting workers
    results = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for J, M in GRIDS:
            list(pool.map(lambda b: evaluate(b, J, M), grid))
            print(f"Scanned {len(grid)} biases at J={J}, M={M}", flush=True)
            tasks = [(J, M, n, k) for n in HORIZONS for k in ("direct", "rate")]
            solved = list(pool.map(boundary, tasks))
            for n, direct, rate in zip(HORIZONS, solved[::2], solved[1::2]):
                row = dict(N=n, J=J, M=M, divisor=64, r_c=T/64, D=D, alpha=ALPHA,
                           gamma_tol=LIMIT/n, **direct, **rate,
                           delta_B=direct["B_direct"]-rate["B_rate"])
                for key in ("B_direct", "B_rate", "delta_B"):
                    row["change_"+key] = row[key]-results[HORIZONS.index(n)][key] if J != GRIDS[0][0] else None
                results.append(row)
                print(J, n, row["B_direct"], row["B_rate"], row["delta_B"], flush=True)
        for divisor in (32, 128):
            list(pool.map(lambda b: evaluate(b, *GRIDS[-1], divisor), BIASES))

    out.mkdir(exist_ok=True, parents=True)
    save_csv(out / "rsj_rates.csv", [evaluations[k][0] for k in sorted(evaluations)])
    save_csv(out / "rsj_survival.csv", [r for k in sorted(evaluations) for r in evaluations[k][1]])
    save_csv(out / "rsj_boundary.csv", results)
    info = dict(python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                scipy=scipy.__version__, model="B + cos(t) - cos(phi)", A=1, omega=1,
                winding=1, D=D, T=T, phase=0, grids=GRIDS, default_divisor=64,
                radius_checks=[32, 128], r_c="2*pi/divisor", alpha=ALPHA,
                drift="cos(phi_s)-cos(phi_s+x)", noise="sqrt(2D) dW",
                solver="Periodic RK4 lift. Centered nearest-neighbor rates. Explicit Heun.",
                completion="Outflow at +/-(2*pi-r_c). Reinsert at -/+r_c for rates. "
                           "Absorb either direction for direct survival from the same periodic mass.",
                rates="integrated flux per period", preparation_l1=1e-11,
                root="Brent, log(Q/(-log(1-alpha))), first upward survival crossing",
                B_scan=grid, plot_biases=BIASES, boundary_horizons=HORIZONS,
                change="fine minus coarse", trials=len(evaluations))
    (out / "rsj_probability.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    calculate(args.jobs, args.out)


