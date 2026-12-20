"""Aggregate actual completed slips and audit the Figure 3 numerical checks."""
from pathlib import Path
import csv
import argparse
import json
import math
import tomllib

import numpy as np
from scipy.stats import chi2, binomtest

ROOT = Path(__file__).resolve().parent


def read_table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def f(row, name):
    return float(row[name])


def key(row):
    return [row["kind"], row["model"], f(row, "omega"), f(row, "D"), f(row, "B")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    data = args.data.resolve()
    assert (data / "SIMULATION_COMPLETE.txt").is_file(), "Simulation is not complete"
    protocol = tomllib.loads((data / "protocol.toml").read_text())
    raw = read_table(data / "replica_counts.csv")
    summary = read_table(data / "summary_raw.csv")
    assert len(set(row["seed"] for row in raw)) == len(raw), "Duplicate random streams"
    assert all(int(row["count_plus"]) >= 0 and int(row["count_minus"]) >= 0 for row in raw)
    assert len(raw) == len(summary) * protocol["M"]
    assert len(set(str(key(row)) for row in summary)) == len(summary)
    for row in summary:
        replicas = [item for item in raw if key(item) == key(row)]
        assert len(replicas) == protocol["M"]
        plus = sum(int(item["count_plus"]) for item in replicas)
        minus = sum(int(item["count_minus"]) for item in replicas)
        exposure = sum(f(item, "exposure_periods") for item in replicas)
        assert plus == int(row["count_plus"]) and minus == int(row["count_minus"])
        assert exposure == f(row, "exposure_periods")
        n = plus + minus
        rate = n / exposure
        assert math.isclose(rate, f(row, "gamma"), abs_tol=1e-15)
        row["gamma_low"] = float(chi2.ppf(.025, 2*n) / (2*exposure)) if n else 0.0
        row["gamma_high"] = float(chi2.ppf(.975, 2*(n+1)) / (2*exposure)) if n else -math.log(.05)/exposure
        row["gamma_plus"] = plus/exposure
        row["gamma_minus"] = minus/exposure
        row["rate_time"] = rate*f(row, "omega")/(2*math.pi)
        row["rate_time_low"] = row["gamma_low"]*f(row, "omega")/(2*math.pi)
        row["rate_time_high"] = row["gamma_high"]*f(row, "omega")/(2*math.pi)
        counts = np.array([int(item["count_plus"])+int(item["count_minus"]) for item in replicas])
        row["replica_standard_error"] = float(np.std(counts/protocol["N_sim"], ddof=1)/math.sqrt(len(counts)))
        row["count_dispersion"] = float(np.var(counts, ddof=1)/np.mean(counts)) if n else math.nan
        row["u"] = (f(row,"B")-f(row,"B_left"))/(f(row,"B_right")-f(row,"B_left"))
        assert 0 < row["u"] < 1
        valid = row["theory_valid"].lower() == "true"
        if valid:
            assert f(row,"normal_form_error") <= .1 and f(row,"barrier_over_diffusion") >= 5
            assert math.isfinite(f(row,"prediction")) and f(row,"prediction") > 0
        else:
            assert math.isnan(f(row,"prediction"))

    activity = [row for row in summary if row["kind"] == "activity"]
    frequency = [row.copy() for row in summary if row["kind"] == "frequency"]
    for model in protocol["models"]:
        for noise in protocol["D"]:
            rows = [row for row in activity if row["model"] == model and f(row,"D") == noise]
            assert len(rows) == len(protocol["cut_fractions"])
            assert all(f(row,"omega") == protocol["omega0"] for row in rows)
        base = [row for row in activity if row["model"] == model and f(row,"D") == protocol["D0"]
                and math.isclose(row["u"],protocol["u0"],abs_tol=1e-10)]
        assert len(base) == 1
        reused = base[0].copy()
        reused["kind"] = "frequency"
        frequency.append(reused)
        values = sorted(f(row,"omega") for row in frequency if row["model"] == model)
        assert np.allclose(values, sorted(protocol["frequencies"]))
    assert all(math.isclose(row["u"], protocol["u0"], abs_tol=1e-10) for row in frequency)
    frequency.sort(key=lambda row: [protocol["models"].index(row["model"]), f(row,"omega")])
    write_table(data / "activity.csv", activity)
    write_table(data / "frequency.csv", frequency)

    checks = []
    for row in summary:
        if row["kind"] in ["activity", "frequency"]:
            continue
        baseline_rows = frequency if row["kind"].startswith("frequency_") else activity
        base = [item for item in baseline_rows if item["model"] == row["model"]
                and f(item,"omega") == f(row,"omega") and f(item,"D") == f(row,"D")
                and math.isclose(f(item,"B"), f(row,"B"), abs_tol=1e-12)]
        assert len(base) == 1
        base = base[0]
        count = int(row["count_plus"])+int(row["count_minus"])
        n0 = int(base["count_plus"])+int(base["count_minus"])
        E = f(row,"exposure_periods")
        E0 = f(base,"exposure_periods")
        p = float(binomtest(count, count+n0, E/(E+E0)).pvalue) if count+n0 else 1.0
        se = math.sqrt(count/E**2+n0/E0**2)
        checks.append({"model":row["model"], "check":row["kind"], "B":f(row,"B"), "D":f(row,"D"),
                       "base_rate":f(base,"gamma"), "check_rate":f(row,"gamma"),
                       "relative_change":f(row,"gamma")/f(base,"gamma")-1 if f(base,"gamma") else math.nan,
                       "difference_standard_errors":(f(row,"gamma")-f(base,"gamma"))/se if se else 0,
                       "poisson_equal_rate_p":p, "detectable_at_1percent":p < .01})
    validation = ROOT / "validation" if data == (ROOT / "data").resolve() else data / "validation"
    validation.mkdir(exist_ok=True)
    write_table(validation / "sensitivity_checks.csv", checks)
    report = {"replica_records":len(raw), "independent_ensemble_jobs":len(summary),
              "activity_points":len(activity), "frequency_points":len(frequency),
              "exposure_per_point":protocol["M"]*protocol["N_sim"],
              "count_reconciliation":"passed", "unique_seed_check":"passed",
              "frequency_protocol":"same A and ell, fixed u0; omega0 observation reused",
              "theory_points_shown":sum(math.isfinite(f(row,"prediction")) for row in activity+frequency),
              "zero_count_activity_points":sum(f(row,"gamma")==0 for row in activity),
              "sensitivity_checks":checks,
              "uncertainty_note":"Poisson-model intervals, conditional on count-process approximation; no discretization or model uncertainty included",
              "max_count_dispersion":max(row["count_dispersion"] for row in activity if math.isfinite(row["count_dispersion"]))}
    (validation / "data_validation.json").write_text(json.dumps(report, indent=2)+"\n")
    (data / "COMPLETED").write_text("Simulation and exact count aggregation completed. See validation/data_validation.json.\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
