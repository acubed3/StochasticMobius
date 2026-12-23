# Numerical data for stochastic Mobius systems

This repository generates the data for Figures 1–4 and 6–8 of the manuscript. Julia runs the simulations. Python launches parameter sweeps and converts event records into numerical tables.

Almost all Julia scripts are TOML-configurable and example configs are attached. Config provides more flexibility and allows one to study different systems. The core script is `MobiusTongues.jl` that computes Lyapunov exponents for noisy system in accordance with Fustenberg formula. The general Mobius system is determined by the parameters of deterministic drift function (three coefficient functions `a`, `b` and `c` in `[system]` section) and by the noise channels (`envelopes` and vector of noise intensity `D` in `[noise]` section). The section `[solver]` contains all need info about tolerances.

Scripts use parallelization where it is possible, so be careful with flag `--threads=auto` (control carefully the number of available threads by modifying `*.py` script that perform whole simulations set). Computation progress is also visualized.

The generated data is stored in `*.csv` format and additional metadata files are created, too. Where it is needed, additional folders that collect data for figure plotting are attached (`figure3`, `figure7`, `figure8`, ).


## 1. Scripts

Run all commands from the repository root. Use Julia 1.12.7 and Python 3.11 or later. Make `julia` available on the system path. The Julia environment is pinned in `Project.toml` and `Manifest.toml`.

```sh
julia --project=. -e "using Pkg; Pkg.instantiate()"
python -m pip install -r requirements.txt
```

The model names are `RSJ`, `ThetaNeuron` and `G2`, in manuscript order. The driven phase has drift $a(\tau)+b(\tau)\cos\phi+c(\tau)\sin\phi$ with $\tau=\omega t$. The phase-noise channels are $1$, $\cos\phi$ and $\sin\phi$, in that order. Each active channel has Stratonovich amplitude $\sqrt{2D_i}$ in physical time.

| Scripts | Inputs and calculation | Main outputs |
|---|---|---|
| [MobiusTongues.jl](stoch_tongues/MobiusTongues.jl) and [run_maps.py](stoch_tongues/run_maps.py) | The Python driver runs the Julia solver with `stoch_tongues/<model>/<model>_additive.toml`. At $D=0$ it computes the one-period Floquet matrix. At $D>0$ it estimates the top Lyapunov exponent. | `stoch_tongues/results/<model>/` contains matrices with rows indexed by $B$ and columns by $A$, plus the grid and solver metadata. |
| [MobiusTrajectories.jl](trajectories/MobiusTrajectories.jl) and [run_trajectories.jl](trajectories/run_trajectories.jl) | The driver runs `<model>_<case>.toml` for the deterministic, additive, cosine and sine cases. | `trajectories/results/` contains each resolved configuration and a headerless CSV. The first row is physical time, followed by one unwrapped phase per row. |
| [generate_datasets.jl](stoch_tongues/figure3/generate_datasets.jl) then [finalize_data.py](stoch_tongues/figure3/finalize_data.py) | Julia locates the deterministic tongue edges and counts completed slips in both directions. The sweep is defined in `main` and recorded in `protocol.toml`. Python checks the replica totals and computes 95% Poisson intervals. | `stoch_tongues/figure3/data/` contains `calibration.csv`, `replica_counts.csv`, `summary_raw.csv`, `activity.csv` and `frequency.csv`. The sibling `validation/` directory contains the sensitivity checks. |
| [rsj_probability.py](stoch_tongues/figure3/rsj_probability.py) and [rsj_paths.py](stoch_tongues/figure3/rsj_paths.py) | For Figure 3(g,h), the first script computes stationary slip rates, survival probabilities and the 90% survival boundary. The second records the first completed slip on each simulated path. | `stoch_tongues/figure3/data/rsj/` contains `rsj_rates.csv`, `rsj_survival.csv`, `rsj_boundary.csv` and `rsj_paths.csv`. |
| [Adler.jl](Adler/Adler.jl) then [finalize_adler.py](Adler/finalize_adler.py) | `Adler_observation_times.toml` specifies the noise and detuning grids, replicas and observation times. Julia records the first forward crossing or right censoring. Python computes survival, crossing probabilities, Wilson intervals, widths and Kramers predictions. | `Adler/observation_results/run_<id>/` contains `first_slips.csv` and `run.toml`. The derived tables go to `analysis/` in that run. |
| [FoldAction.jl](fold_action/FoldAction.jl) with [action_core.jl](fold_action/action_core.jl) | The driver selects the preset and runs the Monte Carlo ensembles. The included functions compute fold coordinates, optimal paths and actions. | `fold_action/data/` contains `trajectories.csv`, `actions.csv`, `normal_form.csv`, `probabilities.csv`, `hamiltonian_check.csv` and `convergence.csv`. |
| [MobiusCanards.jl](canards/MobiusCanards.jl) and [CanardWindows.jl](canards/figure7/CanardWindows.jl) | The first script reads `canards/<model>.toml` and computes the periodic orbit, critical branches and a reference noise scan. The second uses its own high-precision continuation settings to measure the canard windows and evaluate two predictions. | `canards/data/<model>/` contains `config.toml`, `deterministic.csv`, `critical_branches.csv` and `deterministic_budget.csv`. Window widths go to `canards/figure7/data/<model>/widths.csv`. |
| [CanardPersistence.jl](stoch_canards/figure8/CanardPersistence.jl) then [CanardTrajectories.jl](stoch_canards/figure8/CanardTrajectories.jl) | [MobiusStochCanards.jl](stoch_canards/MobiusStochCanards.jl) supplies the periodic reference, covariance and stochastic integrator. `Figure8.toml` controls the first-exit ensembles. `Trajectories.toml` selects paths to continue through the period. | Under `stoch_canards/figure8/`, `data/<model>/summary.csv` gives survival by frequency, channel and noise ratio. `trajectories/<model>/` contains `deterministic.csv` and `paths.csv`. |
| [Figure8Entrance.jl](stoch_canards/figure8/Figure8Entrance.jl), [validate_revision.py](stoch_canards/figure8/validate_revision.py) and [finalize_figure8.py](stoch_canards/figure8/finalize_figure8.py) | Julia simulates paired noise protocols for the forced $\theta$-neuron. Python checks the first exits and time-step refinements, then compiles the probabilities for Figure 8(d)–(f). | `stoch_canards/figure8/revision/` contains `paths.csv`, `summary.csv`, `refinement.csv`, `validation.json` and `plot_probabilities.csv`. |

## 2. Figures

Start with fresh output directories. The two map commands below run disjoint subsets of the same sweep. To generate both at once, run `python stoch_tongues/run_maps.py` once and skip the two flagged map commands. Add `--smoke` for a separate $2\times2$ test grid.

### Figure 1 · `bandgaps`

```sh
python stoch_tongues/run_maps.py --deterministic-only
```

At $\omega=1$, the three models use $A,B\in[0,4]$ with spacing $0.005$. In `D_0.0_omega_1.0_floquet_class.csv`, $+1$ denotes a hyperbolic gap, $-1$ an elliptic band and $0$ a boundary point within the numerical tolerance. The zero contour of `D_0.0_omega_1.0_floquet_log_abs_halftrace.csv` supplies the boundaries in Figure 3.

### Figure 2 

```sh
julia --project=. --threads=auto trajectories/run_trajectories.jl RSJ
```

Compare one deterministic trajectory with ten realizations per noise channel at $A=0.5$, $B=0.8$, $\omega=0.2$ and $D_i=0.01$ in the active channel. The RSJ trajectory uses $-\cos\phi$ and the maps use the phase-shifted $-\sin\phi$. Optional arguments `ThetaNeuron` and `G2` generate the same four cases for the other models.

### Figure 3 

**Panels (a)–(c).** Use the deterministic boundaries from Figure 1 and generate the nine additive-noise maps.

```sh
python stoch_tongues/run_maps.py --noisy-only
```

Each `D_<D>_omega_1.0.csv` stores logarithmic transfer growth per period at $D=0.05,0.1,0.2$. Divide by $2\pi/\omega$ for the exponent per unit physical time.

**Panels (d)–(f) and insets.** The phase-slip calculation runs independently of the maps. Run these two commands in order.

```sh
julia --project=. --threads=auto stoch_tongues/figure3/generate_datasets.jl
python stoch_tongues/figure3/finalize_data.py
```

- At $A=1$ the selected tongues have $\ell=1,2,2$ for RSJ, ThetaNeuron and G2. The cut coordinate is $u=(B-B_\mathrm{left})/(B_\mathrm{right}-B_\mathrm{left})$. A slip counts when the trajectory reaches the core of a neighboring lift of the attracting orbit.
- `activity.csv` gives $\Gamma_\Sigma=(N_++N_-)/(16\times1000)$ per period at $\omega=1$. Each of the 16 replicas discards 100 periods before counting for 1,000 periods. The reference level is $-\log(1-0.1)/10$.
- `frequency.csv` gives $r_\Sigma=\omega\Gamma_\Sigma/(2\pi)$ at $D=0.05$, $u=0.15$ and $\omega=0.6,0.8,1$. The last point reuses the main sweep. The count intervals exclude time-step error. For G2 at $\omega=0.6$, halving the step reduced the measured activity by $8.5\%$ in the reference run. See `stoch_tongues/figure3/validation/sensitivity_checks.csv`.

**Panels (g) and (h).** Use the RSJ cut from panel (d) at $A=\omega=\ell=1$ and $D=0.05$, with fixed capture radius $r_c=2\pi/64$. The two scripts run independently of each other and of the earlier sweeps.

```sh
python stoch_tongues/figure3/rsj_probability.py --jobs 8
python stoch_tongues/figure3/rsj_paths.py --jobs 3
```

Use `steps=512` in `rsj_paths.csv` and `J=512`, `M=6144`, `divisor=64` in the other three tables under `stoch_tongues/figure3/data/rsj/`.

- **(g)** At $B=1.05,1.14,1.22$, `rsj_paths.csv` gives the fraction of 12,000 paths per bias with no completed slip in $N_{\mathrm{obs}}$ periods after 20 periods of preparation. The bars show pointwise 95% Wilson intervals. The dashed curves use the `rate` column of `rsj_survival.csv`, computed as $\exp(-N_{\mathrm{obs}}\Gamma_\Sigma)$ using the stationary rates in `rsj_rates.csv`.
- **(h)** For $N_{\mathrm{obs}}=1,3,5,10,20,30$, `rsj_boundary.csv` gives the first $B$ at which survival crosses 0.9 from below as $B$ increases. `B_direct` uses absorbing boundaries and `B_rate` uses the stationary rates. The inset shows $10^3(B_{\mathrm{direct}}-B_{\mathrm{rate}})$.

### Figure 4 

```sh
julia --project=. --threads=auto Adler/Adler.jl
python Adler/finalize_adler.py
```

The grid uses $\delta=z(D^2/2)^{1/3}$. The initial phase is $\arcsin(1-\delta)$ and the forward threshold is $3\pi/2$. `survival_curves.csv` gives $S(t)=\Pr(t_{\rm slip}>t)$ at $D=10^{-3}$. `melting_widths.csv` locates the detuning where the slip probability reaches $0.1$ at physical times $1000,3000,10000$. Censored paths remain in the denominator. The Python script reads the latest completed run, including any `--quick` check. Use `--run PATH` to select a specific run.

### Figure 6

```sh
julia --project=. --threads=auto fold_action/FoldAction.jl --preset=full
```
**Note:** `\mathcal` does not work properly with MathJax here, in order to be sure with formulas, you can see `*.md` as code.

Panels (a)–(b) compare optimal paths, noisy paths conditioned on $\mathcal{E}=\{y(1)\geq1\}$ and the normal-form limit. Panel (c) gives $`\mathcal{A}_{\mathcal{E}}`$ vs $\omega^{2/3}$ and panel (d) compares $`-D\log\Pr(\mathcal{E})/\mathcal{A}_{\mathcal{E}}`$ with unity for RSJ as $`D/(2\omega)`$ varies. Use `--preset=smoke` for a small test.

### Figure 7

```sh
julia --project=. --threads=auto canards/MobiusCanards.jl canards/RSJ.toml
julia --project=. --threads=auto canards/MobiusCanards.jl canards/ThetaNeuron.toml
julia --project=. --threads=auto canards/MobiusCanards.jl canards/G2.toml
julia --project=. canards/figure7/CanardWindows.jl
```

Panels (a)–(c) show the periodic canards and critical branches at $A=1.2$, $\omega=0.2$. Panels (d)–(f) compare `width_measured`, `width_predicted` and `width_wkb` versus $1/\omega$ for $\omega=0.20,0.18,0.16,0.14$. eserve the quoted decimal parameters in the TOML files. The window sweep resumes from completed rows.

### Figure 8

**Run Figure 7 first.** Keep its resolved configurations, deterministic trajectories and window tables in the default directories. The trajectory script reads the persistence results for `omega_0p2`.

```sh
julia --project=. --threads=auto stoch_canards/figure8/CanardPersistence.jl
julia --project=. --threads=auto stoch_canards/figure8/CanardTrajectories.jl
```

#### With globally active noise for RSJ model

After the two commands above, run the following from the repository root.

```sh
julia --project=. --threads=auto stoch_canards/figure8/Figure8Entrance.jl
python stoch_canards/figure8/validate_revision.py
python stoch_canards/figure8/finalize_figure8.py
```

- **(a) and (c)** At $\omega=0.20$, the RSJ and G2 panels retain six paths each with noise starting at entry and $D=10D_{\mathrm{path}}$.
- **(b)** For the forced $\theta$-neuron at $\omega=0.20$ and $D/D_{\mathrm{path}}\approx4.77\times10^{-4}$, `revision/paths.csv` contains three pairs of paths. Noise starts at $\tau_{\mathrm{in}}=1.5$ (solid) or at $\tau_0=-2.5$ (dashed). Each pair shares the same Brownian increments after entry. The inset shows the unwrapped phase error divided by the tube radius, $x_\tau/r$.
- **(d)–(f)** `revision/plot_probabilities.csv` gives the probability of staying within $r=0.15$ of the periodic canard throughout $[1.3,2.1]$, $[1.5,2.5]$ and $[1.0,1.5]$, respectively. Each point uses 2,000 paths per protocol with pointwise 95% Wilson intervals.
- **(e)** At $\omega=0.20$, filled circles show survival with noise from entry and open squares show survival with continuous noise. The dashed curve estimates the lower bound from the measured entrance errors for $\varepsilon=0.01$. The estimate and its Wilson limits include the factor $1-\varepsilon$.

#### Only entry active noise

Panels (a)–(c) show six additive-noise trajectories at $\omega=0.2$ and $D=10D_{\mathrm{path}}$. Panels (d)–(f) use the `additive` rows of `summary.csv`. Each point gives the fraction of 2,000 paths that stay within radius $0.15$ of the periodic canard throughout the monitored interval. Noise starts on the reference at the interval entrance. The intervals in $\tau$ are $[1.3,2.1]$, $[1.5,2.5]$ and $[1,1.5]$ in model order.
