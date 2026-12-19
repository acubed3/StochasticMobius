This repository contains Julia codes that are needed to reproduce figures 3-4, 6-8 from the original manuscript. Mostly each `*.jl` script is `*.toml` configurable and all the parameters of models are shown explicitly in uploaded `*.toml` configs. The visualization of obtained data is based on Python. Below the reader can find the necessary information how the scripts are organized and how it works.

# MobiusTongues.jl

This script is the starting pont. It is used for creating fig. 1 (deterministic case) and fig. 3 (case of additive noise). The script is organized as follows: the generalized Mobius system is determined by three coefficients (see main text) and three noise channels, then these objects are parsed. Their values are readed from `*.toml` config (see examples) and used for `phase_drift` function and `floquer_rhs` function. The main idea is to just compute Laypunov exponent from the Furstenberg formula and store it for all values of parameters grid. This is done by `mobius_sweep` function that explicitly uses `*.toml` config. Where it is possible, parallelization with `Threads` is applied.  All the data is stored in `*.csv` files and metadata is also stored. Absolute tolerance and all other convergence-related parameters are specified in metadata files.

Julia setup is simple:
```julia
using Pkg
Pkg.add(["DifferentialEquations", "StochasticDiffEq", "SciMLBase", "ProgressMeter", "DelimitedFiles"])
```
The `ProgressMeter` is just used to visualize computational progress bar. 

The folder layout is following:
```text
RSJ/
    RSJ_additive_experiments.bat
    RSJ_additive.toml
    MobiusTongues.jl
ThetaNeuron/
    ThetaNeuron_additive_experiments.bat
    ThetaNeuron_additive.toml
    MobiusTongues.jl
G2/
    G2_additive_experiments.bat
    G2_additive.toml
    MobiusTongues.jl
```
Extract the archive or copy each set of three files into your own model folder. You may move or rename the enclosing folders; keep the filenames within them unchanged. Paths with spaces are supported, and all results go beside the launcher regardless of the terminal's current directory. All configs contains detailed comments. The main script contains comments, too. Also `*.bat` files are included in order to run several types of simulations.

# MobiusTrajectories.jl

This code creates the set of noisy trajectories for each model, each noise channel and deterministic trajectories. Here you can find 12 `*.toml` configs with pretty similar structure. Three `*.bat` files are used to perform all simulations,
```bat
RSJ_trajectories.bat
ThetaNeuron_trajectories.bat
G2_trajectories.bat
```
Noise-channel order is `[1, cos(phi), sin(phi)]`. The Wiener processes are independent, and the stochastic equation uses the **Stratonovich** convention. In these examples the three time envelopes are all `1.0`.

| Case | `[noise].D` | Trajectories | Stochastic term |
| --- | --- | --- | --- |
| Deterministic | `[0.0, 0.0, 0.0]` | 1 | None |
| Additive | `[0.01, 0.0, 0.0]` | 10 | `sqrt(0.02) o dW1` |
| Cosine | `[0.0, 0.01, 0.0]` | 10 | `sqrt(0.02)*cos(phi) o dW2` |
| Sine | `[0.0, 0.0, 0.01]` | 10 | `sqrt(0.02)*sin(phi) o dW3` |

`D` is an intensity: the coefficient multiplying the selected noise function is `sqrt(2*D)`, about `0.141421` at `D=0.01`. Noise is normalized in physical time with no additional frequency scaling. These are noise terms in the phase equation, including for theta-neuron and G2.

| Model / launcher | Configuration names | Output prefix |
| --- | --- | --- |
| RSJ / `RSJ_trajectories.bat` | `RSJ_deterministic.toml`, `RSJ_additive.toml`, `RSJ_cosine.toml`, `RSJ_sine.toml` | `rsj` |
| Theta-neuron / `ThetaNeuron_trajectories.bat` | `ThetaNeuron_deterministic.toml`, `ThetaNeuron_additive.toml`, `ThetaNeuron_cosine.toml`, `ThetaNeuron_sine.toml` | `thetaneuron` |
| G2 / `G2_trajectories.bat` | `G2_deterministic.toml`, `G2_additive.toml`, `G2_cosine.toml`, `G2_sine.toml` | `g2` |

Within each model, all four files use the same drift, initial phase, and time settings. The model parameters are:

| Model | `A` | `B` | `omega` |
| --- | --- | --- | --- |
| RSJ | `0.5` | `0.8` | `0.2` |
| Theta-neuron | `0.6` | `0.3` | `0.2` |
| G2 | `2.0` | `0.6` | `0.2` |

All twelve configurations use `dt=0.01`, `nperiods=20`, `burnin=0`, `phi0=0.0`, and `seed=1234`. Only the noise intensities, number of trajectories, and output filename differ between a model's deterministic and noisy cases. If you change model parameters later, apply the same changes to all four configurations for that model and update the notebook's `TARGET_PARAMETERS` setting.

With `tau=omega*t`, the drift is `a(t) + b(t)*cos(phi) + c(t)*sin(phi)`:

| Model | Drift |
| --- | --- |
| RSJ | `B + A*cos(tau) - cos(phi)` |
| Theta-neuron | `1-cos(phi) + (1+cos(phi))*(B+A*cos(tau))` |
| G2 | `1-cos(phi) + (1+cos(phi))*(1+cos(tau))*(B+A*cos(2*tau))` |

The RSJ drift retains the requested `-cos(phi)` convention. Phases remain unwrapped, and CSV orientation is unchanged.

Each BAT invocation creates a fresh `results\<model>_trajectories_<full-or-smoke>_<id>` folder, retaining the existing folder naming scheme. For example:

```text
Trajectories/
    MobiusTrajectories.jl
    MobiusPlotTrajectories.ipynb
    RSJ_trajectories.bat
    RSJ_deterministic.toml
    RSJ_additive.toml
    RSJ_cosine.toml
    RSJ_sine.toml
    ... theta-neuron and G2 launchers/configurations ...
    results/
        rsj_trajectories_full_<id>/
            rsj_deterministic.csv
            rsj_deterministic_config.toml
            rsj_additive.csv
            rsj_additive_config.toml
            rsj_cosine.csv
            rsj_cosine_config.toml
            rsj_sine.csv
            rsj_sine_config.toml
        thetaneuron_trajectories_full_<id>/
            ... the same four cases with thetaneuron_ prefixes ...
        g2_trajectories_full_<id>/
            ... the same four cases with g2_ prefixes ...
```

Each `<stem>_config.toml` records the effective simulation settings, including smoke overrides. Each headerless CSV has `N+1` rows: physical time first, followed by one unwrapped phase trajectory in radians per row. Thus, the deterministic CSV has two rows and each full noisy CSV has eleven. Columns are successive saved times. With `T=2*pi/omega`, recording covers `[burnin*T, (burnin+nperiods)*T]`; integration begins at time zero. The endpoint is always included, so the last sample interval may be shorter than `dt`.

Open `MobiusPlotTrajectories.ipynb` beside `results`, adjust its settings cell if needed, then run its cells. By default, it selects the latest complete full-run folder for each model whose saved configurations match that model's `A` and `B` in `TARGET_PARAMETERS`, the requested `omega=0.2`, and noise intensities. This prevents older theta-neuron and G2 results at `A=0.5`, `B=0.8` from being selected for the updated examples. Explicit folder selection is also available in the settings cell. The figure has model rows in the order RSJ, theta-neuron, G2 and channel columns in the order additive, cosine, sine. Each model's single deterministic trajectory is reused as the reference in all three plots of its row.

The frozen branches are computed numerically as the zero-level contour of `f(phi,tau) = a(tau) + b(tau)*cos(phi) + c(tau)*sin(phi)`, using coefficients and parameters read from each run's saved `*_config.toml`. The stable branch has `df/dphi < 0`; the unstable branch has `df/dphi > 0`. Both retain the same dashed black style over the displayed phase range from -pi to pi; marginal fold points use the same style. The contours appear only where frozen equilibria exist; no model-specific analytic branch formula is used.

**Rerun `ThetaNeuron_trajectories.bat` and `G2_trajectories.bat` after replacing their configurations, then select Run All in the notebook.** Each `*.bat` creates a new folder containing one deterministic reference and the three noisy cases at the revised parameters. RSJ parameters are unchanged, so an existing complete RSJ run at the settings above can be reused. Older folders with only three noisy cases or different parameters cannot supply the new comparison. Existing results remain available. The notebook does not generate trajectories or change simulation data, and its defaults exclude incomplete and smoke folders.

A single configuration can be run directly on any platform:

```text
julia --threads=auto MobiusTrajectories.jl RSJ_deterministic.toml
julia --threads=auto MobiusTrajectories.jl RSJ_cosine.toml
julia --threads=auto MobiusTrajectories.jl ThetaNeuron_sine.toml "--output=my results/theta_sine.csv"
```

The CLI accepts `CONFIG.toml [--output=PATH.csv] [--smoke=true|false]`. `[output].directory` is relative to the TOML; `filename` is the CSV basename. A CLI `--output` path is relative to the working directory and overrides both. Direct runs overwrite an existing destination; the BAT creates a fresh directory on every invocation.

Including the file loads its module without starting a run:

```julia
include("MobiusTrajectories.jl")
using .MobiusTrajectories

config = load_config("RSJ_cosine.toml")
run_config("RSJ_deterministic.toml"; output="results/my_rsj_reference.csv")
run_config("G2_sine.toml"; smoke=true)
```

The legacy positional RSJ interface remains available with the same `-cos(phi)` drift and its original single-CSV output:

```text
julia --threads=auto MobiusTrajectories.jl 0.5 0.8 0.2 "[0.01,0,0]" 10 0.01 --nperiods=20
```

This revision was prepared without running simulations, the notebook, checks, or test suites, as requested. Previous validation counts referred to earlier versions.

# Adler.jl

This script is used to simulated the Adler model. It is pretty simple and again `*.toml` configurable:
```powershell
julia --threads=auto Adler.jl Adler.toml --quick
julia --threads=auto Adler.jl Adler_observation_times.toml
```

Use a flat TOML file. With no filename the script uses the adjacent `Adler.toml`.

```toml
D_values = [0.0002, 0.001, 0.005]
z_values = [2.0, 2.75, 3.5]
replicas = 500
dt = 0.01
output = "results"
```
- Choose increasing positive grids with `z*(D^2/2)^(1/3) < 0.2`. Set `seed`, `alpha`, `fixed_time` and `scaled_time`. The observation horizon is the larger of `fixed_time` and `scaled_time*(4/D)^(1/3)`. For explicit physical times add `observation_times = [10.0, 30.0, 100.0]` and change `output` to `"observation_results"`.
- `<output>/run_<id>/` contains `run.toml` and `first_slips.csv` with one row per replica, first-slip time or `NaN`, and a censoring flag. `--quick` reduces the grids, horizons and replica count and still updates `latest.txt`.
- `Adler.ipynb` and `Adler_paper.ipynb` read the standard run. For `Adler_observation_times.ipynb` set `SURVIVAL_D` and `SURVIVAL_Z` to simulated points. Set `RESULTS` to pin a specific run.

# MeltingScaling.jl

# MobiusCanards.jl

# MobiusStochCanards.jl







