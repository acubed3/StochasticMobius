"""Generate the three deterministic boundaries and nine additive maps."""
import argparse
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
MODELS = ("RSJ", "ThetaNeuron", "G2")
NOISE = ("0.05", "0.1", "0.2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--julia", default="julia", help="Julia executable")
    parser.add_argument("--smoke", action="store_true", help="Check small grids in smoke_maps only")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--deterministic-only", action="store_true", help="Generate Figure 1 maps only")
    modes.add_argument("--noisy-only", action="store_true", help="Generate the noisy maps for Figure 3 only")
    args = parser.parse_args()
    levels = NOISE if args.noisy_only else ("0.0",) if args.deterministic_only else ("0.0", *NOISE)
    output = HERE / ("smoke_maps" if args.smoke else "results")
    jobs = []
    for model in MODELS:
        dest = output / model
        for d in levels:
            prefix = dest / f"D_{d}_omega_1.0"
            if any(dest.glob(prefix.name + "*")):
                raise SystemExit(f"Existing output for {prefix}. Move the existing results before repeating this case.")
            jobs.append([args.julia, f"--project={HERE.parent}", "--threads=auto",
                         str(HERE / "MobiusTongues.jl"), str(HERE / model / f"{model}_additive.toml"),
                         f"--D={d}", "--omega=1.0", f"--output={prefix}",
                         f"--smoke={str(args.smoke).lower()}"])
    for command in jobs:
        subprocess.run(command, cwd=HERE, check=True)


if __name__ == "__main__":
    main()
