"""Compute the first-slip survival and operational widths for Figure 4."""

import argparse
import csv
from pathlib import Path
import tomllib

import numpy as np
from scipy.optimize import brentq

BASE = Path(__file__).resolve().parent


def latest_run():
    config = tomllib.loads((BASE / "Adler_observation_times.toml").read_text(encoding="utf-8"))
    folder = BASE / config.get("output", "observation_results")
    pointer = folder / "latest.txt"
    if not pointer.is_file():
        raise FileNotFoundError("Run Adler/Adler.jl first or pass --run DIRECTORY.")
    return folder / pointer.read_text(encoding="utf-8").strip()


def delta0(D):
    return (np.asarray(D)**2 / 2)**(1/3)


def wilson(k, n):
    """Last dimension contains probability, lower bound, and upper bound."""
    p = np.asarray(k, dtype=float) / n
    z = 1.959963984540054
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return np.stack([p, np.maximum(0, center-half), np.minimum(1, center+half)], axis=-1)


def crossing(x, y, p0):
    """Return [width, grid-left, grid-right, status]; exact plateaus use their midpoint."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    missing = [np.nan, np.nan, np.nan]
    if len(x) < 2:
        return missing + ["missing"]
    equal = np.flatnonzero(y == p0)
    changes = np.flatnonzero((y[:-1]-p0)*(y[1:]-p0) < 0)
    if len(equal):
        first = equal[0]
        last = equal[-1]
        if len(changes) or last-first+1 != len(equal):
            return missing + ["ambiguous"]
        if (first and y[first-1] < p0) or (last+1 < len(y) and y[last+1] > p0):
            return missing + ["ambiguous"]
        if first == 0 or last == len(y)-1:
            return missing + ["not_bracketed"]
        status = "ok" if first == last else "plateau"
        return [float((x[first]+x[last])/2), x[first-1], x[last+1], status]
    if not len(changes):
        return missing + ["not_bracketed"]
    if len(changes) != 1 or y[changes[0]+1] > y[changes[0]]:
        return missing + ["ambiguous"]
    i = changes[0]
    width = x[i] + (p0-y[i])*(x[i+1]-x[i])/(y[i+1]-y[i])
    return [float(width), x[i], x[i+1], "ok"]


def barrier(delta):
    d = np.asarray(delta, dtype=float)
    exact = 2*(np.sqrt(2*d-d*d) - (1-d)*2*np.arcsin(np.sqrt(d/2)))
    series = 4*np.sqrt(2)/3*d**1.5*(1 + d/20 + 9*d*d/1120)
    return np.where(d < 1e-5, series, exact)


def kramers_rate(delta, D):
    return np.sqrt(2*delta-delta*delta)/(2*np.pi)*np.exp(-barrier(delta)/D)


def kramers_width(D, T, q):
    left = 2*float(delta0(D))
    right = 0.2
    f = lambda delta: T*kramers_rate(delta, D)-q
    if left >= right or f(left)*f(right) > 0:
        return np.nan
    root = brentq(f, left, right)
    slope = (1-root)/(2*root-root*root) - 4*np.arcsin(np.sqrt(root/2))/D
    return root if barrier(root)/D >= 5 and slope < 0 else np.nan


def empirical_survival(times, horizon):
    """Columns are physical time, empirical survival, lower bound, upper bound."""
    events, counts = np.unique(times[np.isfinite(times) & (times <= horizon)], return_counts=True)
    time = np.concatenate([[0.0], events, [horizon]])
    remaining = np.concatenate([[len(times)], len(times)-np.cumsum(counts),
                                [len(times)-int(counts.sum())]])
    bounds = wilson(remaining, len(times))
    bounds[0, 1:] = 1.0  # No positive-time event can occur at the initial instant.
    return np.column_stack([time, bounds])


def summarize(run, output):
    meta = tomllib.loads((run / "run.toml").read_text(encoding="utf-8"))
    if not meta.get("complete", False):
        raise ValueError(f"This run is incomplete: {run}")
    if "observation_times" not in meta:
        raise ValueError("Choose a run made with Adler_observation_times.toml.")
    observation_times = np.asarray(meta["observation_times"], dtype=float)
    p0 = float(meta["alpha"])  # Existing simulation metadata stores p_0 under "alpha".
    replicas = int(meta["replicas"])
    if not (0 < p0 < 1 and len(observation_times) and
            np.all(np.isfinite(observation_times)) and np.all(observation_times > 0) and
            np.all(np.diff(observation_times) > 0)):
        raise ValueError("The saved observation times or p_0 are invalid.")
    Tmax = float(observation_times.max())
    with (run / "first_slips.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        columns = next(reader)
        records = list(reader)

    required_columns = ["D", "delta", "replica", "observed_until", "first_slip_time", "censored"]
    if any(columns.count(name) != 1 for name in required_columns):
        raise ValueError("Missing or duplicate CSV column names.")
    if not records or any(len(row) != len(columns) for row in records):
        raise ValueError("Missing or malformed rows in first_slips.csv.")
    D_column = columns.index("D")
    delta_column = columns.index("delta")
    replica_column = columns.index("replica")
    horizon_column = columns.index("observed_until")
    event_column = columns.index("first_slip_time")
    censor_column = columns.index("censored")
    record_D = np.array([float(row[D_column]) for row in records])
    record_delta = np.array([float(row[delta_column]) for row in records])
    record_replica = np.array([int(row[replica_column]) for row in records])
    record_horizon = np.array([float(row[horizon_column]) for row in records])
    record_event = np.array([float(row[event_column]) for row in records])
    censor_text = [row[censor_column].strip().lower() for row in records]
    if any(value not in ["true", "false"] for value in censor_text):
        raise ValueError("Censoring entries must be true or false.")
    record_censored = np.array([value == "true" for value in censor_text])
    if np.any(~np.isfinite(record_horizon)) or np.any(record_horizon + 1e-9 < Tmax):
        raise ValueError("Some trajectories do not cover the longest requested physical time.")
    if np.any(record_censored & ~np.isnan(record_event)) or np.any(
            ~record_censored & (~np.isfinite(record_event) | (record_event <= 0) |
                                (record_event > record_horizon + 1e-9))):
        raise ValueError("Inconsistent event time and censoring information.")
    if replicas < 1 or np.any(record_replica < 1) or np.any(record_replica > replicas):
        raise ValueError("Invalid replica identifier in first_slips.csv.")

    D_values = np.sort(np.asarray(meta["D_values"], dtype=float))
    z_values = np.sort(np.asarray(meta["z_values"], dtype=float))
    for values in [D_values, z_values]:
        if not len(values) or np.any(~np.isfinite(values)) or np.any(values <= 0) or np.any(np.diff(values) <= 0):
            raise ValueError("The saved parameter grids must contain distinct positive values.")
    nD = len(D_values)
    nZ = len(z_values)
    nT = len(observation_times)
    if len(records) != nD*nZ*replicas:
        raise ValueError("Missing grid points or trajectories in first_slips.csv.")

    # Axes are [noise index, distance index, replica index]. NaN means no slip.
    slip_times = np.full([nD, nZ, replicas], np.nan)
    delta_values = np.empty([nD, nZ])
    record_assigned = np.zeros(len(records), dtype=bool)
    for j in range(nD):
        noise_matches = np.isclose(record_D, D_values[j], rtol=1e-10, atol=1e-14)
        for k in range(nZ):
            expected_delta = z_values[k]*delta0(D_values[j])
            matches = noise_matches & np.isclose(record_delta, expected_delta, rtol=1e-10, atol=1e-14)
            if np.count_nonzero(matches) != replicas or np.any(record_assigned[matches]):
                raise ValueError("The CSV grid does not match run.toml.")
            ids = record_replica[matches] - 1
            if len(np.unique(ids)) != replicas:
                raise ValueError("Duplicate replica identifier in first_slips.csv.")
            if len(np.unique(record_D[matches])) != 1 or len(np.unique(record_delta[matches])) != 1:
                raise ValueError("Inconsistent parameter values within a CSV grid point.")
            delta_values[j, k] = record_delta[matches][0]
            slip_times[j, k, ids] = record_event[matches]
            record_assigned[matches] = True
    if not np.all(record_assigned):
        raise ValueError("The CSV grid does not match run.toml.")

    # Axes are [observation-time index, noise index, distance index].
    slipped = np.zeros([nT, nD, nZ], dtype=int)
    for i in range(nT):
        slipped[i] = np.count_nonzero(np.isfinite(slip_times) & (slip_times <= observation_times[i]), axis=2)
    intervals = wilson(slipped, replicas)
    probability = intervals[..., 0]
    probability_lower = intervals[..., 1]
    probability_upper = intervals[..., 2]

    # Axes are [observation-time index, noise index].
    widths = np.full([nT, nD], np.nan)
    width_lower = np.full([nT, nD], np.nan)
    width_upper = np.full([nT, nD], np.nan)
    grid_left = np.full([nT, nD], np.nan)
    grid_right = np.full([nT, nD], np.nan)
    width_status = np.empty([nT, nD], dtype="U16")
    interval_status = np.empty([nT, nD], dtype="U64")
    valid_crossing = ["ok", "plateau"]
    for i in range(nT):
        for j in range(nD):
            central = crossing(delta_values[j], probability[i, j], p0)
            lower = crossing(delta_values[j], probability_lower[i, j], p0)
            upper = crossing(delta_values[j], probability_upper[i, j], p0)
            widths[i, j] = central[0]
            grid_left[i, j] = central[1]
            grid_right[i, j] = central[2]
            width_status[i, j] = central[3]
            width_lower[i, j] = lower[0]
            width_upper[i, j] = upper[0]
            interval_status[i, j] = ("ok" if lower[3] in valid_crossing and upper[3] in valid_crossing
                                     else f"lower:{lower[3]};upper:{upper[3]}")

    q = -np.log1p(-p0)
    # Use the manuscript examples when available. Quick checks use their own grid.
    selected_D_index = int(np.argmin(np.abs(D_values - 0.001)))
    selected_z_indices = sorted({int(np.argmin(np.abs(z_values - z))) for z in (2.5, 3.0, 3.25)})
    if meta.get("quick_check", False):
        selected_z_indices = list(range(nZ))
        print("Quick check only. Run Adler.jl without --quick for Figure 4.")
    print(f"Survival examples at D={D_values[selected_D_index]:g}, z={z_values[selected_z_indices]}")
    output.mkdir(parents=True, exist_ok=True)
    D_line = np.geomspace(D_values.min(), D_values.max(), 200)
    theory_widths = np.full([nT, nD], np.nan)
    theory_barriers = np.full([nT, nD], np.nan)
    for i in range(nT):
        for j in range(nD):
            theory_widths[i, j] = kramers_width(D_values[j], observation_times[i], q)
            if np.isfinite(theory_widths[i, j]):
                theory_barriers[i, j] = barrier(theory_widths[i, j])/D_values[j]

    def save_table(name, header, rows):
        with (output / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)

    probability_rows = []
    width_rows = []
    for i in range(nT):
        for j in range(nD):
            for k in range(nZ):
                probability_rows.append([observation_times[i], D_values[j], delta_values[j, k],
                    delta_values[j, k]/delta0(D_values[j]), slipped[i, j, k], replicas,
                    probability[i, j, k], probability_lower[i, j, k], probability_upper[i, j, k]])
            width_rows.append([observation_times[i], D_values[j], widths[i, j],
                width_lower[i, j], width_upper[i, j], width_status[i, j], interval_status[i, j],
                grid_left[i, j], grid_right[i, j], replicas, delta0(D_values[j]),
                theory_widths[i, j], theory_barriers[i, j]])
    save_table("probabilities.csv", ["T_obs", "D", "delta", "z", "slipped", "replicas",
        "probability", "lower", "upper"], probability_rows)
    save_table("melting_widths.csv", ["T_obs", "D", "width", "width_lower", "width_upper", "status",
        "interval_status", "grid_left", "grid_right", "replicas_min", "intrinsic_delta0",
        "kramers_width", "kramers_barrier_over_D"], width_rows)

    survival_rows = []
    survival_points = []
    j = selected_D_index
    D = D_values[j]
    for k in selected_z_indices:
        delta = delta_values[j, k]
        z = z_values[k]
        times = slip_times[j, k]
        rate = float(kramers_rate(delta, D))
        survival = empirical_survival(times, Tmax)
        events = int(np.count_nonzero(np.isfinite(times) & (times <= Tmax)))
        survival_rows.append([D, delta, z, replicas, Tmax, events, survival[-1, 1], rate,
                             np.exp(-rate*Tmax), barrier(delta)/D])
        for point in survival:
            survival_points.append([D, delta, z, point[0], point[1], point[2], point[3],
                                    np.exp(-rate*point[0])])
    save_table("survival_summary.csv", ["D", "delta", "z", "replicas", "observed_until", "events",
        "survival_at_horizon", "kramers_rate", "kramers_survival_at_horizon", "barrier_over_D"], survival_rows)
    save_table("survival_curves.csv", ["D", "delta", "z", "t", "survival", "lower", "upper",
        "kramers_survival"], survival_points)

    # Smooth theoretical curves evaluated on the same grids as the manuscript.
    save_table("kramers_widths.csv", ["T_obs", "D", "kramers_width", "intrinsic_delta0"],
               ([T, noise, kramers_width(noise, T, q), delta0(noise)]
                for T in observation_times for noise in D_line))
    save_table("kramers_survival.csv", ["D", "delta", "z", "t", "kramers_survival"],
               ([D, delta, z, t, np.exp(-rate*t)]
                for D, delta, z, _, _, _, _, rate, *_ in survival_rows
                for t in np.linspace(0, Tmax, 500)))
    print(f"Summarized {len(records):,} first-slip records in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Run folder containing run.toml and first_slips.csv")
    parser.add_argument("--out", type=Path, help="CSV destination (default is RUN/analysis)")
    args = parser.parse_args()
    run = args.run or latest_run()
    summarize(run, args.out or run / "analysis")


if __name__ == "__main__":
    main()
