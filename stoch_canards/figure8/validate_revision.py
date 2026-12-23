"""Recount the additive Figure 8 experiments from disk. No simulator is imported."""

import csv
import json
import math
import tomllib
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REV = HERE / "revision"
SOURCE = HERE.parents[1] / "canards"
THETA = ("ThetaNeuron", 0.2)
INTERVALS = {"RSJ": (1.3, 2.1), "ThetaNeuron": (1.5, 2.5), "G2": (1., 1.5)}
N, R, EPS = 2000, 0.15, 0.01


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(value, target, label, rtol=2e-12, atol=0.):
    require(math.isclose(float(value), float(target), rel_tol=rtol, abs_tol=atol),
            f"{label} mismatch: {value} vs {target}")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def metadata(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def fraction(b, window):
    edge = Decimal(window["B_edge"])
    return (Decimal(b) - edge) / (Decimal(window["B_boundary"]) - edge)


def audit_archive():
    """Reconstruct window positions and event counts without rounding B to float."""
    meta, fractions, steps, theta_exits = {}, {}, [], {}
    total, cases, max_error = 0, 0, Decimal(0)
    with localcontext() as ctx:
        ctx.prec = 110
        for model, (left, right) in INTERVALS.items():
            folder = HERE / "data" / model
            src = metadata(SOURCE / "data" / model / "config.toml")["model"]
            widths = list(rows(SOURCE / "figure7" / "data" / model / "widths.csv"))
            aggregate = [r for r in rows(folder / "summary.csv") if r["channel"] == "additive"]
            require(len(aggregate) == 56, f"Incomplete additive scan for {model}")
            for omega in (.20, .18, .16, .14):
                key = model, omega
                block = folder / ("omega_" + str(omega).replace(".", "p"))
                m = meta[key] = metadata(block / "metadata.toml")
                w, = [v for v in widths if float(v["omega"]) == omega]
                require(m["model"] == model and float(m["omega"]) == omega and
                        (m["tau_in"], m["tau_out"], m["radius"]) == (left, right, R) and
                        m["A"] == src["A"] and m["original_B"] == src["B"] and
                        all(m[f] == w[f] for f in ("B_edge", "B_boundary")), f"Reference {key}")
                if omega == .20:
                    require(m["B"] == src["B"], f"Changed original B for {model}")
                    s = fraction(src["B"], w)
                    require(0 < s < 1, f"Original orbit outside window for {model}")
                    fractions[model] = float(s)
                max_error = max(max_error, abs(fraction(m["B"], w) - s),
                                abs(Decimal(m["window_fraction"]) - s))
                require(max_error < Decimal("1e-50"), f"Window fraction changed at {key}")
                step = omega * m["dt"]
                steps.append(step)
                require(0 < step <= omega * .002500000001, f"Production time step {key}")
                # Each file records all three channels. Only additive noise enters Figure 8.
                scan = [r for r in aggregate if float(r["omega"]) == omega]
                require(len(scan) == len({r["ratio"] for r in scan}) == 14, f"Ratios {key}")
                events = {float(r["ratio"]): np.full(N, -1.) for r in scan}
                with (block / "exits.csv").open(newline="", encoding="utf-8-sig") as stream:
                    for channel, ratio, replica, exit_tau, survived, final in csv.reader(stream):
                        if channel != "additive":
                            continue
                        t, j, a = float(exit_tau), int(replica) - 1, events[float(ratio)]
                        require(0 <= j < N and a[j] == -1, f"Invalid or duplicate replica in {key}")
                        require((math.isnan(t) and survived == "1" and abs(float(final)) < R) or
                                (left < t <= right and survived == "0"), f"Invalid event {key}")
                        a[j] = t
                for r in scan:
                    ratio = float(r["ratio"])
                    e = events[ratio]
                    k = int(np.isnan(e).sum())
                    require(not np.any(e == -1) and int(r["nreplicas"]) == N and
                            k == int(r["survived"]) == N - int(r["exit_count"]) and
                            float(r["survival"]) == k / N and (ratio > 0 or k == N),
                            f"Archived counts at {key}, ratio {ratio}")
                    close(r["D"], ratio * m["D_path"][0], "Archived intensity")
                    close(r["D_path"], m["D_path"][0], "Archived D_path")
                    total += N
                    cases += 1
                if key == THETA:
                    theta_exits = events
    return meta, theta_exits, dict(cases=cases, paths=total, window_fractions=fractions,
                                  max_fraction_error=float(max_error), slow_steps=[min(steps), max(steps)])


def audit_orbit(m, original):
    """Check the incoming scale by quadrature on the archived periodic orbit."""
    require((m["A"], m["B"]) == (original["A"], original["B"]) and
            (m["omega"], m["tau0"], m["tau_in"], m["tau_out"], m["radius"], m["epsilon"])
            == (.2, -2.5, 1.5, 2.5, R, EPS), "Changed theta parameters")
    a, b = float(m["A"]), float(m["B"])
    fold = math.acos(-b/a)
    close(m["fold"], fold, "Fold phase")
    require(m["tau0"] < -fold < fold < m["tau_in"], "Both folds must precede entry")
    close(m["K_out"], original["K_out"], "K_out")
    close(m["L_out"], original["L_out"][0], "L_out")
    close(m["D_path"], original["D_path"][0], "D_path")
    close(m["D_path"], R**2 * math.exp(-2*m["K_out"]/m["omega"]) / m["L_out"], "D_path identity")
    close(m["kappa_star"], original["minimum_kappa_after_sampling_bound"], "Repulsion bound")
    close(m["C_f"], (1-b-a*math.cos(m["tau_out"]))/2, "Taylor bound")
    close(m["delta"], R*math.exp(-m["K_out"]/m["omega"]) / (1 + R*m["C_f"]/m["kappa_star"]), "delta")
    folder = HERE / "data" / "ThetaNeuron" / "omega_0p2"
    t, p = np.loadtxt(folder / "periodic_orbit.csv", skiprows=1, delimiter=",", unpack=True)
    t -= 2*np.pi
    p -= 2*np.pi*original["winding"]

    def incoming(stride):
        x = np.r_[m["tau0"], t[::stride][t[::stride] > m["tau0"]]]
        k = (1-b-a*np.cos(x)) * np.sin(np.interp(x, t[::stride], p[::stride]))
        require(k[0] < 0, "Start is outside the attracting arc")
        # Integrate kappa from each point to entry, then integrate the variance kernel.
        area = np.diff(x) * (k[:-1] + k[1:]) / 2
        kernel = np.exp(2/m["omega"] * np.r_[np.cumsum(area[::-1])[::-1], 0])
        return float(np.sum(np.diff(x) * (kernel[:-1] + kernel[1:])) / m["omega"])

    lin = (4*incoming(1) - incoming(2)) / 3
    close(m["L_in"], lin, "Independent L_in", rtol=1e-7)
    close(m["rho"], m["L_out"] / (m["L_out"] + m["L_in"]), "rho")
    close(m["D_global"], m["D_path"] * m["rho"], "D_global")
    return dict(independent_L_in=lin, L_in_relative_difference=abs(lin/m["L_in"]-1), rho=m["rho"])


def audit_samples(m, archived):
    samples = np.genfromtxt(REV / "samples.csv", names=True, delimiter=",")
    summary = list(rows(REV / "summary.csv"))
    ratios = {float(r["ratio"]) for r in summary}
    require(len(summary) == len(ratios) and set(archived) <= ratios and
            0 < min(ratios - {0.}) < m["rho"] < 1 and m["rho"] in ratios,
            "The intensity grid must cover both transitions and the original scan")
    require(len(samples) == N * len(summary), "Incomplete sample count")
    margins, outside, positive = [], 0, 0
    for r in summary:
        ratio = float(r["ratio"])
        block = np.sort(samples[samples["ratio"] == ratio], order="replica")
        require(int(r["nreplicas"]) == N and np.array_equal(block["replica"], np.arange(1, N+1)),
                f"Missing or duplicated samples at ratio {ratio}")
        local, glob, x = block["local_exit"], block["global_exit"], block["X_in"]
        require(np.isfinite(x).all(), "Nonfinite entrance deviation")
        for exits, column in ((local, "k_local"), (glob, "k_global")):
            require(np.all(np.isnan(exits) | ((m["tau_in"] <= exits) & (exits <= m["tau_out"]))),
                    f"Exit outside I at ratio {ratio}")
            require(int(r[column]) == int(np.isnan(exits).sum()), f"Incorrect {column} at {ratio}")
        require(not np.any(local == m["tau_in"]) and
                np.array_equal(glob == m["tau_in"], np.abs(x) >= R), "Wrong exit rule at entry")
        outside += int(np.count_nonzero(np.abs(x) >= R))
        if ratio in archived:
            np.testing.assert_allclose(local, archived[ratio], rtol=0, atol=2e-14, equal_nan=True,
                                       err_msg=f"Local first exits changed at {ratio}")
        if ratio == 0:
            require(np.all(x == 0.) and np.isnan(glob).all(), "Failed zero-noise control")
        d = ratio * m["D_path"]
        close(r["D"], d, "Physical intensity")
        margin = m["delta"] - math.sqrt(2*d*m["L_out"]*math.log(2/EPS))
        close(r["b"], margin, "Entrance margin", atol=1e-19)
        if margin > 0:
            count = int(np.count_nonzero(np.abs(x) <= margin))
            if ratio > 0:
                margins.append(margin)
                positive += 1
        else:
            count = -1
        require(int(r["k_in"]) == count, f"Incorrect entrance count at {ratio}")
        if ratio == m["rho"]:
            pairs = block[:3]
            comparison = {f: int(r[f]) for f in ("k_global", "k_local", "k_in")}
            comparison["b"] = margin
    require(positive > 1 and 0 <= m["entry_reference_error"] < min(margins)/100,
            "Reference error is too large relative to the smallest positive entrance margin")
    close(m["entry_reference_error"], max(m["entry_errors_h_half_quarter"]), "Reference error")
    close(m["min_positive_margin"], min(margins), "Minimum positive b")
    return pairs, dict(intensities=len(summary), paired_samples=len(samples),
                       exits_at_entry=outside, positive_noise_estimates=positive,
                       minimum_positive_b=min(margins), at_rho=comparison)


def audit_paths(m, pairs):
    data = np.genfromtxt(REV / "paths.csv", names=True, delimiter=",")
    t = data["tau"]
    require(m["illustrative_replicas"] == [1, 2, 3], "Unexpected illustrative replicas")
    require(np.all(np.diff(t) > 0) and np.isfinite(data.view(float)).all(), "Invalid path samples")
    close(t[0], m["tau0"], "Start time")
    close(t[-1], 2*math.pi, "End time")
    inside = (t >= m["tau_in"]) & (t <= m["tau_out"])
    folder = HERE / "data" / "ThetaNeuron" / "omega_0p2"
    mesh, phi = np.loadtxt(folder / "reference.csv", skiprows=1, delimiter=",", usecols=(0, 2), unpack=True)
    np.testing.assert_allclose(t[inside], mesh, atol=2e-14, rtol=0)
    lift = metadata(HERE / "trajectories" / "ThetaNeuron" / "metadata.toml")["lift_subtracted_from_local_reference"]
    np.testing.assert_allclose(data["reference"][inside], phi-lift, atol=2e-12, rtol=0)

    # Recover the additive kick from each consecutive pair of observed deviations.
    # Fixed-point inversion of the Heun corrector contracts by at most dt |f'|/2.
    post = t >= m["tau_in"]
    phase = data["reference"][post]
    dt = np.diff(t[post]) / m["omega"]
    coeff = float(m["B"]) + float(m["A"]) * np.cos(t[post]) - 1
    require(np.max(dt * np.abs(coeff[1:]) / 2) < .01, "Unresolved post-entry steps")

    def kicks(x):
        x = x[post]
        f0 = coeff[:-1] * (np.cos(phase[:-1] + x[:-1]) - np.cos(phase[:-1]))
        kick = np.diff(x)
        for _ in range(7):
            predictor = x[:-1] + dt*f0 + kick
            f1 = coeff[1:] * (np.cos(phase[1:] + predictor) - np.cos(phase[1:]))
            kick = np.diff(x) - .5*dt*(f0+f1)
        return kick

    max_difference = 0.
    for j, pair in enumerate(pairs, 1):
        require(np.all(data[f"local_{j}"][t <= m["tau_in"]] == 0) and data[f"global_{j}"][0] == 0,
                "The two protocols have incorrect starting displacements")
        close(data[f"global_{j}"][inside][0], pair["X_in"], "Entrance displacement")
        discrepancy = np.abs(kicks(data[f"local_{j}"]) - kicks(data[f"global_{j}"]))
        max_difference = max(max_difference, float(discrepancy.max()))
        for protocol in ("local", "global"):
            hits = mesh[np.abs(data[f"{protocol}_{j}"][inside]) >= R]
            exit_time = pair[f"{protocol}_exit"]
            if len(hits):
                close(hits[0], exit_time, f"First exit for {protocol} path {j}")
            else:
                require(math.isnan(exit_time), f"Unexpected exit for {protocol} path {j}")
    require(max_difference < 2e-14, "Paired paths do not share post-entry Brownian kicks")
    return dict(pairs=len(pairs), monitored_nodes=len(mesh), saved_nodes=len(t),
                max_reconstructed_kick_discrepancy=max_difference)


def audit_refinement(archive, rho):
    checks = list(rows(REV / "refinement.csv"))
    settings = {(model, omega, "entry", ratio) for model, omega in archive for ratio in (.35, 1.7, 10.)}
    settings.update((*THETA, "continuous", rho*u) for u in (.35, 1., 1.7, 10.))
    flags = {key: np.full((N, 4), -1, dtype=np.int8) for key in settings}

    def setting(r):
        return r["model"], float(r["omega"]), r["protocol"], float(r["ratio"])

    for r in rows(REV / "refinement_flags.csv"):
        key, i = setting(r), int(r["replica"]) - 1
        values = [int(r[k]) for k in ("Y_h", "Y_half", "Y_quarter", "Y_subsample")]
        require(key in flags and 0 <= i < N and flags[key][i, 0] == -1 and
                all(v in (0, 1) for v in values), f"Invalid or duplicate refinement flags at {key}")
        flags[key][i] = values
    widths, relative = [], []
    for r in checks:
        key, n, h = setting(r), int(r["nreplicas"]), float(r["h"])
        require(key in settings and n == N and h > 0, f"Invalid or duplicate refinement setting {key}")
        settings.remove(key)
        ratio = key[3]
        close(r["D"], ratio * archive[key[:2]]["D_path"][0], "Refinement D")
        close(h, key[1]*archive[key[:2]]["dt"], "Production step")
        close(r["h_half"], h/2, "Half step")
        close(r["h_quarter"], h/4, "Quarter step")
        left, right = INTERVALS[key[0]]
        spans = [right-left] + ([left+2.5] if key[2] == "continuous" else [])
        for span in spans:
            close(span/h, round(span/h), "A mesh misses a monitoring endpoint")
        coarse, middle, fine, sparse = flags[key].T
        require((flags[key] >= 0).all() and (sparse >= fine).all(), f"Missing or impossible flags {key}")
        require(int(r["missed"]) == np.count_nonzero(sparse > fine), f"Missed crossings {key}")
        for label, values in (("h", coarse), ("half", middle), ("quarter", fine)):
            require(int(r["k_"+label]) == values.sum(), f"Survival count {key}, {label}")
            close(r["P_"+label], values.mean(), "Survival fraction")
        for label, u, v in (("h", coarse, middle), ("half", middle, fine)):
            close(r["delta_"+label], (v-u).mean(), "Signed refinement difference")
            changes = np.count_nonzero(u != v)
            require(changes == int(r["changed_"+label]), f"Classification changes {key}, {label}")
            close(r["q_"+label], changes/n, "Classification disagreement")
        p, z = float(fine.mean()), 1.96
        width = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
        close(r["halfwidth"], width, "Wilson half-width")
        widths.append(width)
        relative.append(abs(float((fine-middle).mean())) / width)
    require(not settings, "Missing transition checks")
    return dict(settings=len(checks), matched_paths=N*len(checks),
                max_abs_delta_h=max(abs(float(r["delta_h"])) for r in checks),
                max_abs_delta_half=max(abs(float(r["delta_half"])) for r in checks),
                max_q_half=max(float(r["q_half"]) for r in checks),
                max_missed=max(int(r["missed"]) for r in checks),
                total_missed=sum(int(r["missed"]) for r in checks),
                finest_halfwidth_range=[min(widths), max(widths)],
                max_last_change_over_halfwidth=max(relative))


def main():
    output = REV / "validation.json"
    try:
        archive, exits, original = audit_archive()
        m = metadata(REV / "metadata.toml")
        orbit = audit_orbit(m, archive[THETA])
        pairs, samples = audit_samples(m, exits)
        paths = audit_paths(m, pairs)
        refinement = audit_refinement(archive, m["rho"])
        report = dict(status="passed", archive=original, theta=orbit, samples=samples,
                      paths=paths, refinement=refinement)
    except Exception as error:
        if REV.is_dir():
            output.write_text(json.dumps(dict(status="failed", error=str(error))) + "\n", encoding="utf-8")
        raise
    summary = json.dumps(report, indent=2, allow_nan=False)
    output.write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
