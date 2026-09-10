# MobiusTongues.jl

`MobiusTongues.jl` computes parameter maps for periodically forced real circle Möbius systems, including RSJ, theta-neuron, and G2 models. A TOML file specifies the equation, noise, parameter grid, and numerical settings. Run the Julia script directly from a terminal or call its functions from Julia.

The two main saved quantities are **transfer growth per forcing period** (`lambda_period`) and **rotation number**. Zero noise selects a one-period Floquet calculation. Nonzero noise selects stochastic integration with independent paths.

## 1. Install and run

The basic folder layout is:

```text
my_simulation/
    MobiusTongues.jl
    model.toml
```

Install the required packages once in the Julia environment you will use for the simulations. In the Julia REPL:

```julia
using Pkg
Pkg.add(["DifferentialEquations", "StochasticDiffEq", "SciMLBase", "ProgressMeter", "DelimitedFiles"])
```

The code has been tested with Julia 1.12.7. It does not install packages automatically. If you use a project environment, install and run with that same environment.

Save the complete configuration in Section 2 as `model.toml`. From the folder containing the script, run:

```sh
julia --threads=auto MobiusTongues.jl model.toml
```

For a small installation check before using the configured grid:

```sh
julia --threads=auto MobiusTongues.jl model.toml --smoke=true --output=results/smoke_check
```

Smoke mode uses a 2-by-2 grid and short integration settings; it is not a scientific convergence check. The first invocation can take longer while Julia compiles packages and methods.

If Julia is not on PATH, use the full executable path. For example, in Windows PowerShell:

```powershell
& "C:\path\to\julia.exe" --threads=auto .\MobiusTongues.jl .\model.toml
```

A direct invocation runs one configuration over all pairs of A and B in its grid. It writes results after the entire sweep succeeds. It does not generate plots, save individual trajectories, or create automatic checkpoints.

## 2. Write a TOML configuration

The supported phase equation is

$$
d\phi =
\left[a(t;A,B)+b(t;A,B)\cos\phi+c(t;A,B)\sin\phi\right]dt
+\sum_{r=1}^{3}\sqrt{2D_r}\,g_r(t;A,B)V_r(\phi)\circ dW_r,
$$

with

$$
(V_1,V_2,V_3)=(1,\cos\phi,\sin\phi),\qquad
\tau=\omega t,\qquad T=\frac{2\pi}{\omega}.
$$

Specify `a`, `b`, and `c` in `[system]`. The noise envelopes `g_r` are specified separately in `[noise]`. The Wiener processes are independent and the stochastic interpretation is **Stratonovich**.

### Complete example: RSJ with additive phase noise

Save this as `model.toml` beside `MobiusTongues.jl`:

```toml
[system]
name = "rsj_example"
omega = 1.0
a = "B + A*cos(tau)"
b = 0.0
c = -1.0

# A and B are independent axes: every pair is simulated.
# This is a coarse 9-by-9 demonstration grid.
[grid.A]
min = 0.0
max = 4.0
step = 0.5

[grid.B]
min = 0.0
max = 4.0
step = 0.5

[noise]
# Intensities [additive, cosine, sine], not noise amplitudes.
D = [0.01, 0.0, 0.0]
envelopes = [1.0, 1.0, 1.0]

[solver]
nperiods = 50
burnin = 20
nreplicas = 2
dt = 0.01
seed = 1234
threaded = true
progress = true

# Used by the zero-noise Floquet calculation.
abstol = 1e-10
reltol = 1e-9
ode_steps_per_period = 100
floquet_tol = 1e-7

[output]
# Filename prefix, without a .csv extension.
# A relative path is resolved beside this TOML file.
prefix = "results/rsj_example"
```

This configuration represents

$$
d\phi=\left[B+A\cos(\omega t)-\sin\phi\right]dt+\sqrt{0.02}\,dW.
$$

The example uses two replicas so that standard-error maps are produced. Its coarse grid and finite observation duration are starting settings, not a claim of convergence.

### Configuration sections

| Section | Required content and purpose |
|---|---|
| `[system]` | Required: positive `omega` and coefficients `a`, `b`, `c`. Optional `name` is a descriptive label. |
| `[grid.A]`, `[grid.B]` | Required: a range or explicit values for each axis. |
| `[parameters]` | Optional named numerical constants used in coefficient/envelope formulas. |
| `[noise]` | Optional intensities `D` and three `envelopes`. Omitted means zero noise. |
| `[solver]` | Optional numerical settings; omitted entries use the defaults below. |
| `[output]` | Optional `prefix`. Default: `results/<configuration_filename_without_extension>`, relative to the config. |

The equation is determined by the coefficients, not by `system.name`. The name defaults to the configuration filename without its extension; changing that label does not change the dynamics. Unknown keys are rejected, helping catch misspelled settings.

### Choose a parameter grid

For each axis, use **either** `min`/`max`/`step` **or** `values`:

```toml
[grid.A]
values = [0.0, 0.25, 1.0, 2.0]

[grid.B]
min = -1.0
max = 2.0
step = 0.1
```

Each axis must be nonempty, finite, and strictly increasing. Range steps must be positive, with `min <= max`. A range contains `min + k*step` up to its last value no greater than `max`; the upper endpoint is included only when a step reaches it. The two axes may use different formats and spacings.

For a fixed-A section, use a singleton such as `values = [1.0]` for A and sweep B. All saved maps have **rows indexed by B and columns indexed by A**.

### Formula language and fixed parameters

Coefficients and envelopes accept numerical constants or quoted formula strings. Available variables are `t`, `tau`, `A`, `B`, and `omega`; `pi` and `π` are predefined constants. Additional constants can be declared in `[parameters]`:

```toml
[parameters]
kappa = 0.8
epsilon = 0.2

[system]
name = "custom_example"
omega = 1.0
a = "B + A*cos(tau) + epsilon*sin(2*tau)"
b = "epsilon*cos(tau)"
c = "-kappa"
```

Replace the example's `[system]` section with this block and retain its grid, noise, solver, and output sections. Parameter values must be finite numbers, not formulas; their names cannot replace built-in variables, constants, or functions.

Supported arithmetic is `+`, `-`, `*`, `/`, and `^`. Supported functions are:

```text
sin cos tan exp log sqrt abs
sinh cosh tanh asin acos atan
```

Use explicit multiplication: write `2*tau`, not `2tau`. The parser accepts arithmetic expressions rather than arbitrary Julia code. Assignments, indexing, imports, user-defined functions, and formula aliases are unsupported. A symbol such as `F` cannot stand for another expression unless it is a numerical constant declared in `[parameters]`.

The phase dependence is fixed to `a + b*cos(phi) + c*sin(phi)`; `phi` is not a formula variable. Higher phase harmonics such as `sin(2*phi)` are outside this model class. Higher forcing harmonics such as `cos(2*tau)` are allowed.

Coefficients and envelopes must be periodic with the chosen `T=2*pi/omega`. The code checks sampled values and solver evaluations for finite real values, but it does not prove periodicity or regularity. In particular, using `t` directly requires care about the forcing period.

### Define the noise

`D` contains nonnegative **intensities**; the coefficient of a channel is `sqrt(2*D[r])*envelopes[r]`. The channels are:

| Entry | Phase dependence |
|---|---|
| `D[1]` | `1`: additive in phase |
| `D[2]` | `cos(phi)` |
| `D[3]` | `sin(phi)` |

These two settings are equivalent:

```toml
D = 0.05
```

```toml
D = [0.05, 0.0, 0.0]
```

With unit envelopes they give the constant additive coefficient `sqrt(0.1)`. Set `D = [0.0, 0.0, 0.0]` for deterministic Floquet mode.

If omitted, `D` defaults to `[0,0,0]` and envelopes to `[1,1,1]`. Envelopes may also be formulas, for example `["1 + 0.2*cos(tau)", "1", "1"]`. A nonzero intensity with a zero envelope still selects stochastic mode: branch selection tests `D`, not the effective noise amplitude.

Each channel uses the same Wiener increment in the phase and its associated transfer-growth equation. Different channels, parameter points, and replicas have independent paths. For constant additive phase noise, the Itô and Stratonovich interpretations coincide; the implementation uses Stratonovich for the general model.

In the complex coordinate `z=exp(i*phi)`, the normalized noise generators are `i*z`, `i*(z^2+1)/2`, and `(z^2-1)/2`. To convert intensities specified for the unnormalized basis `[i*z, i*(z^2+1), z^2-1]`, enter the numerical values `[D1,4*D2,4*D3]`.

## 3. Define another model

Use the following `[system]` blocks with the remaining sections of the complete configuration.

### Theta neuron

For

$$
f(\phi,\tau)=1-\cos\phi+(1+\cos\phi)(B+A\cos\tau),
$$

use:

```toml
[system]
name = "theta_neuron"
omega = 1.0
a = "1 + B + A*cos(tau)"
b = "B + A*cos(tau) - 1"
c = 0.0
```

The additive channel acts directly on phase. Adding noise to the input current inside `B+A*cos(tau)` would produce phase-dependent noise and a different model.

### G2 example

For the equation implemented in the original `G2_Stoch.jl`,

$$
f(\phi,\tau)=1-\cos\phi+
(1+\cos\phi)(1+\cos\tau)(B+A\cos(2\tau)),
$$

use:

```toml
[system]
name = "g2"
omega = 1.0
a = "1 + (1 + cos(tau))*(B + A*cos(2*tau))"
b = "(1 + cos(tau))*(B + A*cos(2*tau)) - 1"
c = 0.0
```

This follows the actual G2 drift, despite the old source's RSJ header/module name. Choose a new `output.prefix` when changing models.

Additional complete examples are available in [configs/](configs/): RSJ and G2 deterministic/stochastic configurations and a custom system. Their settings need not match the demonstration configuration above.

## 4. Solver settings

All entries in `[solver]` are optional.

| Setting | Default | Meaning |
|---|---:|---|
| `nperiods` | `100` | Measured forcing periods per stochastic path, after burn-in |
| `burnin` | `20` | Discarded forcing periods before measurement |
| `nreplicas` | `1` | Independent stochastic paths per grid point |
| `dt` | `0.01` | Upper bound on the physical-time step in stochastic mode |
| `seed` | `1234` | Nonnegative integer seed |
| `phi0` | omitted | Initial phase in radians; omitted gives a seeded uniform phase per path |
| `threaded` | `true` | Use Julia threads when available |
| `progress` | `true` | Show completed cells/paths |
| `abstol` | `1e-10` | Absolute tolerance of the deterministic ODE solver |
| `reltol` | `1e-9` | Relative tolerance of the deterministic ODE solver |
| `ode_steps_per_period` | `100` | Sets the deterministic maximum step to `T/value` |
| `floquet_tol` | `1e-7` | Dimensionless tolerance around the Floquet boundary |
| `maxiters` | `100000000` | Solver iteration limit per solve |

`nperiods`, `nreplicas`, `ode_steps_per_period`, and `maxiters` must be positive integers; `burnin` and `seed` may be zero. Use TOML integers such as `100`, not `100.0`. Booleans must be literal `true` or `false`. Numerical values must be finite and fit the implementation's numerical types. Require `dt > 0`, `abstol > 0`, `reltol >= 0`, and `0 < floquet_tol < 1`.

Deterministic mode ignores `nperiods`, `burnin`, `nreplicas`, `dt`, `seed`, and `phi0`, although the loader still validates supplied values. In stochastic mode, step-size accuracy is controlled by `dt`; `abstol` and `reltol` do not control that integration.

## 5. Command-line options

The configuration filename comes first, followed by `--key=value` options:

```sh
julia --threads=auto MobiusTongues.jl model.toml --omega=0.4 --D=0.05 --output=results/rsj_omega04_D005
```

| Option | Effect |
|---|---|
| `--output=PREFIX` | Overrides the output filename prefix; relative paths use the current working directory |
| `--progress=true` or `false` | Overrides progress display |
| `--omega=NUMBER` | Overrides the forcing frequency; must be positive |
| `--D=NUMBER` | Replaces the intensities with `[NUMBER,0,0]`; must be nonnegative |
| `--smoke=true` or `false` | Enables/disables the small installation-check settings |
| `--help` or `-h` | Prints usage |

`--D` accepts a scalar, not a vector. To use multiple noise channels, edit `[noise]` in the TOML. It preserves the configured envelopes, so use unit envelopes when requesting constant additive noise.

`--threads=auto` is a **Julia** option and belongs before the script filename. The script has no `--threaded` option; use `solver.threaded` to disable threading. Unknown options and duplicate options are rejected.

Smoke mode replaces both axes with `[0.0,0.5]` and sets `nperiods=2`, `burnin=1`, `nreplicas=2`, `dt=0.05`, and `progress=false`. It preserves the equation, seed, frequency, and noise unless separately overridden. Its test points may lie outside the original grid. Zero noise still uses Floquet mode, including during a smoke check.

For a matching deterministic reference:

```sh
julia --threads=auto MobiusTongues.jl model.toml --D=0 --output=results/rsj_reference
```

### Output paths and repeat runs

A TOML prefix is relative to the **configuration's directory**. A command-line `--output` or Julia API `output_prefix` is relative to the **current working directory**. Absolute paths work in either case. Quote paths containing spaces and, in TOML strings, prefer forward slashes or escaped backslashes.

The prefix is a filename stem, such as `results/rsj_trial`, not a `.csv` filename. Missing parent directories are created automatically. Existing files with the same prefix are overwritten; there is no automatic unique run folder or resume mechanism.

Reusing a prefix does not remove old files that the new run no longer produces. Use a new prefix for each experiment, especially when switching noise modes or replacing an older script version.

## 6. Output files and their meaning

For `prefix = "results/rsj_example"`, every successful run writes:

| File | Contents |
|---|---|
| `rsj_example.csv` | Mean transfer growth per forcing period, `lambda_period` |
| `rsj_example_rotation.csv` | Mean signed turns per forcing period, `rotation` |
| `rsj_example_metadata.toml` | Effective method/settings, normalization definitions, Julia version, and exact grids |
| `rsj_example_config.toml` | Parsed configuration, including frequency/noise/smoke overrides |

Additional files depend on the mode:

| Condition | Additional files |
|---|---|
| Nonzero noise and `nreplicas > 1` | `_lambda_period_se.csv` and `_rotation_se.csv`: replica standard errors |
| Zero noise | `_floquet_class.csv` and `_floquet_log_abs_halftrace.csv`: deterministic diagnostics |

The suffixes in the second table are appended to the prefix. With one noisy replica, no standard-error files are written.

All CSVs are **headerless matrices with rows B and columns A**. Cell `[i,j]` corresponds to `B_values[i]` and `A_values[j]`. They are parameter maps, not phase trajectories or event logs.

Separate coordinate CSVs and algebraically derived growth CSVs are not written. The script also does not copy its source files into the results directory.

### Per-period growth

Let \(\ell=\log\|v\|\), where the transfer vector \(v\) has polar angle \(\phi/2\). A stochastic path measures

$$
\lambda_{\mathrm{period}}
=\frac{\ell(t_1)-\ell(t_0)}{N},
\qquad
t_0=\mathrm{burnin}\,T,\quad
t_1-t_0=NT,\quad N=\mathrm{nperiods}.
$$

The output is the mean across replicas. It is a finite-time directional estimate and can be negative; it approaches the top transfer exponent for generic initial directions over sufficiently long observation times.

At zero noise, the script instead computes the top Floquet growth from one period:

$$
\lambda_{\mathrm{period}}
=\log\!\left(\operatorname{spectral\ radius}(M)\right),
$$

outside the numerical boundary-tolerance convention described below. It is not the norm change of one arbitrarily chosen vector over one period.

Use the plain `.csv` for band-gap and tongue structure plots. In deterministic mode, growth is zero in elliptic bands and positive in hyperbolic gaps. The boundary tolerance must be considered near transitions. Under noise, the finite-time growth does not define an exact sharp band classification; preserve its signed values.

### Rotation

For a stochastic path,

$$
\rho=\frac{\phi(t_1)-\phi(t_0)}{2\pi N},
$$

using **unwrapped** phase. The output is again a replica mean. For example, \(\rho=1\) means one net full phase turn per forcing period. Deterministic rotation comes from the lifted Floquet calculation and retains its sign and full integer winding.

Rotation labels locking plateaus and complements the growth map. Mean rotation alone does not count individual phase slips: forward and backward slips can cancel. Mean phase angular velocity can be recovered as \(\omega\rho\).

### Reconstruct derived growth quantities

The retained growth map contains everything needed to obtain

$$
\lambda_{\mathrm{time}}=\frac{\lambda_{\mathrm{period}}}{T}
=\frac{\omega}{2\pi}\lambda_{\mathrm{period}},
\qquad
\lambda_{\mathrm{phase,time}}=-2\lambda_{\mathrm{time}}.
$$

The phase exponent describes infinitesimal phase separation for the corresponding transfer direction under the same noise realization. Negative values indicate contraction.

At a fixed frequency these quantities have the same zero contours. To compare growth magnitudes **per unit physical time** across different frequencies, use \(\lambda_{\mathrm{time}}\). Their replica standard errors follow by scaling the saved period-growth standard error by \(1/T\) and \(2/T\), respectively.

### Floquet diagnostics

Put \(h=\operatorname{tr}(M)/2\). The classification uses `floquet_tol`:

| Value in `_floquet_class.csv` | Condition | Interpretation |
|---:|---|---|
| `1` | \(\lvert h\rvert>1+\mathrm{floquet\_tol}\) | Hyperbolic / locked gap |
| `-1` | \(\lvert h\rvert<1-\mathrm{floquet\_tol}\) | Elliptic band |
| `0` | Within the remaining tolerance band | Unresolved near the boundary |

Class `0` is a numerical classification band, not a certified error bound. The reported growth is set to zero and rotation to its integer branch there. The file `_floquet_log_abs_halftrace.csv` contains \(\log|h|\); `-Inf` is valid when the trace vanishes.

### TOML records and reconstruction

The saved `_config.toml` contains the parsed input plus any applied frequency, noise, and smoke changes. Comments are not preserved. Omitted defaults remain omitted; `_metadata.toml` records the applicable effective method/settings and exact grids.

Separate output-prefix and progress overrides are not written back into `_config.toml`. To replay a saved case, supply a new explicit prefix:

```sh
julia --threads=auto MobiusTongues.jl results/rsj_example_config.toml --output=results/rsj_replay
```

This also avoids resolving the saved relative prefix beside the snapshot's new location.

The axes can be reconstructed from `[grid.A]` and `[grid.B]` in the snapshot. The exact arrays are additionally available as `A_values` and `B_values` in the metadata. To read the maps and their coordinates without rerunning a simulation:

```julia
using TOML
using DelimitedFiles: readdlm

prefix = "results/rsj_example"
metadata = TOML.parsefile(prefix * "_metadata.toml")
A_values = metadata["A_values"]
B_values = metadata["B_values"]

lambda_period = readdlm(prefix * ".csv", ',', Float64)
rotation = readdlm(prefix * "_rotation.csv", ',', Float64)
lambda_time = lambda_period ./ metadata["period"]
phase_lyapunov_time = -2 .* lambda_time

# Matrix orientation:
@assert size(lambda_period) == (length(B_values), length(A_values))
```

## 7. Numerical methods and convergence

### Deterministic calculation

When every intensity is zero, the code integrates the transfer system for exactly one forcing period using `Vern9`:

$$
\dot X=HX,\qquad X(0)=I,\qquad
H=\frac12
\begin{pmatrix}
-c & b-a\\
a+b & c
\end{pmatrix},
\qquad M=X(T).
$$

The matrix is continuously rescaled to limit overflow, and a lifted polar angle retains the full rotation winding. The code checks transfer consistency and unresolved trace cancellation. These checks can detect numerical failure but do not certify every extremely ill-conditioned problem.

Refine deterministic boundaries by tightening `abstol`/`reltol` and increasing `ode_steps_per_period`. Treat class `0` as unresolved. Severe conditioning may require higher precision beyond this implementation.

### Stochastic calculation

Nonzero noise uses fixed-step Stratonovich `EulerHeun`. The actual physical-time step is

$$
\Delta t=\frac{T}{\max\!\left(100,\left\lceil T/\mathrm{dt}\right\rceil\right)}.
$$

Thus it is no larger than the requested `dt`, with at least 100 steps per period. Measurement begins after burn-in. The progress indicator counts completed paths, including their burn-in, rather than individual integration steps.

For numerical convergence, compare `dt` with `dt/2` on a selected region, increase the measured periods and burn-in as needed, and use multiple replicas to assess sampling variation. Standard errors are the sample standard deviation across replicas divided by the square root of their count; they exclude discretization error and finite-time bias.

### Frequency, cost, and reproducibility

Time and noise intensities are defined in physical time; `tau=omega*t` is the forcing phase. Do not rescale D merely because omega changes. At lower omega, the same number of periods represents a longer physical observation and usually more integration work.

Stochastic cost grows approximately with

$$
n_A n_B \times \mathrm{nreplicas}
\times(\mathrm{burnin}+\mathrm{nperiods})
\times\max\!\left(100,\left\lceil T/\mathrm{dt}\right\rceil\right).
$$

Start with a coarse grid or a fixed-parameter section. For comparison, a 0-to-4 grid with step 0.005 has 801 values per axis and 641,601 parameter points.

The code assigns per-path seeds independently of thread scheduling. Repeatability requires matching the grid, numerical settings, initial-phase convention, and Julia/package environment. Reusing a seed across changed grids, replica counts, or frequencies does not guarantee identical Brownian paths. Metadata records Julia's version; preserve your package environment separately for reproducible work.

For noise melting, compare noisy maps with a zero-noise reference at the same frequency. For frequency sweeps, obtain a deterministic reference at each frequency so that changes in deterministic locking are separated from noise effects.

## 8. Use the Julia API

Including the file defines the module without starting a sweep:

```julia
include("MobiusTongues.jl")
using .MobiusTongues

# Load and validate; no simulation yet.
config = load_config("model.toml")

# Compute in memory.
result = mobius_sweep(config; progress=true, threaded=true)

# Save the retained maps and TOML settings.
paths = save_results(result, "results/from_julia")
```

`save_results` returns absolute output filenames. The in-memory result also contains derived quantities such as `result.lambda_time`, `result.phase_lyapunov_time`, and `result.lambda_time_se`, even though those arrays are not saved separately.

For loading, computing, and saving in one call:

```julia
result = run_config("model.toml";
    omega=0.4,
    additive_D=0.05,
    output_prefix="results/rsj_from_api",
    progress=false)
```

`load_config` also accepts `omega`, `additive_D`, and `smoke` keyword overrides. `run_config` accepts those plus `output_prefix` and `progress`. To override threading in memory, use `mobius_sweep` as in the first example.

A sequence of cases can be run in one Julia session:

```julia
for D in (0.0, 0.005, 0.01, 0.05)
    run_config("model.toml";
        omega=1.0,
        additive_D=D,
        output_prefix="results/noise_sweep/D_$(D)")
end
```

All these calls use the configured grids and solver settings unless an override changes them.

## 9. Common issues and validation

| Symptom | What to check |
|---|---|
| Julia cannot find a package | Install the listed dependencies in the environment used to run the script. |
| Unknown setting or symbol | Check TOML key spelling, declared parameter names, and the allowed formula language. |
| Nonfinite coefficient or solver state | Check formula domains and values throughout the chosen grid and forcing period. |
| Results appear in an unexpected directory | Distinguish TOML-relative prefixes from working-directory-relative overrides. |
| Unexpected files remain beside new output | Use a new prefix; previous files are not cleaned up automatically. |
| Floquet consistency/cancellation error | Check ODE accuracy and conditioning; do not interpret an unsuccessful solve as a band or gap. |

From the repository root, run the existing checks with:

```sh
julia --threads=2 test/runtests.jl
julia --threads=2 test/example_smoke.jl
```

The regression suite checks formula validation, model equations, known Floquet results, signed rotation winding, noise coupling, seeded reproducibility, and output round trips. The example checks use the supplied deterministic grids and reduced stochastic grids.

As of 2026-09-10, all **311 regression checks** passed for the current script. The full fine-grid experiments have not been run as part of these checks.

The repository also contains [individual-trajectory tools](trajectories/README.md) and [prepared experiment instructions](experiments/RUN_EXPERIMENTS.md). They are separate workflows; the configuration and direct Julia usage above are sufficient for `MobiusTongues.jl`.
