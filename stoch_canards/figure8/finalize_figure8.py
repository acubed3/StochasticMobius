"""Write the Figure 8 probability table from the original and paired simulations."""
import csv
import math
from pathlib import Path
import tomllib

HERE = Path(__file__).resolve().parent
REV = HERE / "revision"
FIELDS = ["model", "omega", "series", "ratio", "count", "N", "scale", "value", "low95", "high95"]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def observation(model, omega, series, row, column, scale=1.0):
    """Apply the same factor to the estimate and both pointwise Wilson limits."""
    k, n = int(row[column]), int(row["nreplicas"])
    if not 0 <= k <= n or n == 0:
        raise ValueError(f"Invalid count for {model}, {omega}, {series}: {k}/{n}")
    z, p = 1.96, k / n
    center = (p + z*z/(2*n))/(1 + z*z/n)
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1 + z*z/n)
    return (model, omega, series, float(row["ratio"]), k, n, scale,
            scale*p, scale*max(0., center-half), scale*min(1., center+half))


def collect():
    with (HERE / "Figure8.toml").open("rb") as stream:
        config = tomllib.load(stream)
    with (REV / "metadata.toml").open("rb") as stream:
        meta = tomllib.load(stream)
    # The log axis excludes the zero-noise controls in both scans.
    paired = [r for r in read_rows(REV / "summary.csv") if float(r["ratio"]) > 0]
    by_ratio = {float(r["ratio"]): r for r in paired}
    if not paired or len(by_ratio) != len(paired):
        raise ValueError("Missing or repeated paired intensities")
    ratios = {float(u) for u in config["ratios"] if float(u) > 0}
    for model in config["models"]:
        data = read_rows(HERE / "data" / model / "summary.csv")
        for w in map(float, config["omegas"]):
            local = [r for r in data if r["channel"] == "additive"
                     and float(r["omega"]) == w and float(r["ratio"]) > 0]
            if len(local) != len(ratios) or {float(r["ratio"]) for r in local} != ratios:
                raise ValueError(f"Incomplete additive scan for {model}, omega={w}")
            if model == "ThetaNeuron" and w == meta["omega"]:
                for r in local:
                    p = by_ratio[float(r["ratio"])]
                    if (p["k_local"], p["nreplicas"]) != (r["survived"], r["nreplicas"]):
                        raise ValueError(f"Entry counts differ at ratio {r['ratio']}")
                for r in paired:
                    yield observation(model, w, "entry", r, "k_local")
            else:
                for r in sorted(local, key=lambda x: float(x["ratio"])):
                    yield observation(model, w, "entry", r, "survived")
        if model == "ThetaNeuron":
            for r in paired:
                yield observation(model, meta["omega"], "continuous", r, "k_global")
            for r in paired:
                if float(r["b"]) > 0:
                    yield observation(model, meta["omega"], "estimate", r, "k_in",
                                      1 - meta["epsilon"])


def main():
    rows = list(collect())
    path = REV / "plot_probabilities.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} probabilities and 95% intervals to {path}")


if __name__ == "__main__":
    main()
