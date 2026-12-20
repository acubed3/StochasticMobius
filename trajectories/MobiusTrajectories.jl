#!/usr/bin/env julia

# TOML-configured unwrapped trajectories for real circle Mobius systems:
# dphi = (a + b*cos(phi) + c*sin(phi))*dt
#        + sum(sqrt(2D[r])*g[r]*V[r](phi) o dW[r]), V = [1,cos(phi),sin(phi)].
# Coefficients and noise envelopes may depend on t, tau=omega*t, A, B, omega.
# The legacy positional interface retains the supplied script's -cos(phi) drift.
# The three Wiener processes are independent; "o" denotes Stratonovich calculus.
# CSV layout: (N+1) rows x M columns, NO header and NO index column.
# Row 1: physical time. Row i+1: trajectory i, in radians, WITHOUT phase wrapping.
#
# Run: julia --threads=auto MobiusTrajectories.jl RSJ_additive.toml
# run_trajectories.jl groups the four input files for each model.
# Each invocation simulates one specified noise vector and writes one CSV.
# dt is the physical-time spacing between saved samples; M is computed automatically.
# include("MobiusTrajectories.jl") only loads the functions; it does not simulate.
# Packages:
# using Pkg; Pkg.add(["DifferentialEquations", "StochasticDiffEq", "SciMLBase"])

module MobiusTrajectories

using DifferentialEquations: ODEProblem, solve, Vern9
using StochasticDiffEq: SDEProblem, EulerHeun
import SciMLBase
using Random: MersenneTwister, rand
using DelimitedFiles: writedlm
using TOML

export simulate_trajectories, save_trajectories, run_trajectories, load_config, run_config

# Same restricted arithmetic language as MobiusTongues.jl. This file remains
# standalone; configurations never eval Julia code or load other files.
abstract type Formula end
struct Literal <: Formula
    value::Float64
end
struct Variable{S} <: Formula end
struct Operation{F,Args<:Tuple} <: Formula
    f::F
    args::Args
end
(f::Literal)(ctx) = f.value
(::Variable{S})(ctx) where {S} = getproperty(ctx, S)
(f::Operation)(ctx) = f.f(map(arg -> arg(ctx), f.args)...)

const FUNCTIONS = Dict{Symbol,Any}(
    :+ => +, :- => -, :* => *, :/ => /, :^ => ^,
    :sin => sin, :cos => cos, :tan => tan, :exp => exp, :log => log,
    :sqrt => sqrt, :abs => abs, :sinh => sinh, :cosh => cosh, :tanh => tanh,
    :asin => asin, :acos => acos, :atan => atan)
const VARIABLES = (:t, :tau, :A, :B, :omega)

function finite_number(x, label)
    (x isa Real && !(x isa Bool)) || throw(ArgumentError("$label must be a real number"))
    y = Float64(x)
    isfinite(y) || throw(ArgumentError("$label must be finite and fit Float64"))
    return y
end

function compile_formula(value, constants; label="formula")
    function build(node)
        if node isa Real && !(node isa Bool)
            return Literal(finite_number(node, label))
        elseif node isa Symbol
            node in VARIABLES && return Variable{node}()
            node in (:pi, :π) && return Literal(Float64(pi))
            haskey(constants, node) && return Literal(constants[node])
            throw(ArgumentError("Unknown symbol '$node' in $label"))
        elseif node isa Expr && node.head == :call && node.args[1] isa Symbol
            op = node.args[1]
            haskey(FUNCTIONS, op) || throw(ArgumentError("Function '$op' is not allowed in $label"))
            n = length(node.args) - 1
            valid = op in (:+, :*) ? n >= 1 : op == :- ? n in (1, 2) :
                    op in (:/, :^) ? n == 2 : n == 1
            valid || throw(ArgumentError("Wrong number of arguments for '$op' in $label"))
            return Operation(FUNCTIONS[op], Tuple(build(arg) for arg in node.args[2:end]))
        end
        throw(ArgumentError("Only arithmetic expressions are allowed in $label"))
    end
    value isa AbstractString && return build(Meta.parse(value; raise=true))
    return build(value)
end

function check_keys(table, allowed, label)
    table isa AbstractDict || throw(ArgumentError("$label must be a TOML table"))
    unknown = setdiff(collect(keys(table)), allowed)
    isempty(unknown) || throw(ArgumentError("Unknown setting(s) in $label: $(join(unknown, ", "))"))
end

function integer_setting(table, key, default; minimum=1, maximum=typemax(Int))
    x = get(table, key, default)
    (x isa Integer && !(x isa Bool) && minimum <= x <= maximum) ||
        throw(ArgumentError("solver.$key must be an integer in [$minimum, $maximum]"))
    return Int(x)
end

function bool_setting(table, key, default)
    x = get(table, key, default)
    x isa Bool || throw(ArgumentError("solver.$key must be true or false"))
    return x
end

@inline context(p, t) = (; t, tau=p.omega*t, A=p.A, B=p.B, omega=p.omega)

@inline function checked_values(formulas, ctx, label)
    values = map(f -> f(ctx), formulas)
    all(x -> x isa Real && isfinite(x), values) ||
        error("Nonfinite or non-real $label at t=$(ctx.t), A=$(ctx.A), B=$(ctx.B)")
    return values
end

const DEFAULT_COEFFICIENTS = Tuple(compile_formula(x, Dict{Symbol,Float64}())
                                  for x in ("B + A*cos(tau)", -1.0, 0.0))
const DEFAULT_ENVELOPES = (Literal(1.0), Literal(1.0), Literal(1.0))

function noise_intensities(D)
    raw = D isa Real ? (D, 0.0, 0.0) : D
    (raw isa Union{Tuple,AbstractVector} && length(raw) == 3) ||
        throw(ArgumentError("D must be a scalar or three entries [D1,D2,D3]"))
    values = Tuple(finite_number(d, "D") for d in raw)
    all(d -> d >= 0, values) ||
        throw(ArgumentError("Noise intensities must be finite and nonnegative"))
    return values
end

function phase_drift!(du, u, p, t)
    a, b, c = checked_values(p.coefficients, context(p, t), "drift")
    s, co = sincos(u[1])
    du[1] = a + b*co + c*s
    return nothing
end

function phase_noise!(G, u, p, t)
    g = checked_values(p.envelopes, context(p, t), "noise envelopes")
    s, c = sincos(u[1])
    # A 1 x 3 matrix: each COLUMN multiplies an independent Wiener increment.
    G[1, 1] = p.sigma[1]*g[1]
    G[1, 2] = p.sigma[2]*g[2]*c
    G[1, 3] = p.sigma[3]*g[3]*s
    return nothing
end

"""
    simulate_trajectories(A, B, omega, D, N, dt;
        nperiods=20, burnin=0, phi0=0.0, seed=1234, parallel=true,
        abstol=1e-10, reltol=1e-9, maxiters=100_000_000)

Return a numerical matrix with EXACTLY `N+1` rows and `M` columns:
`data[1, :]` is physical time; `data[i+1, :]` is unwrapped phase trajectory i.
The phase is integrated as a real variable and is never reduced modulo 2pi.

Noise intensities `D = [D1,D2,D3]` correspond to `[1,cos(phi),sin(phi)]`.
Use `[D,0,0]`, `[0,D,0]`, or `[0,0,D]` for a pure channel, and a general
nonnegative vector for simultaneous independent channels. Scalar D is additive.

`N` is the number of independent noise realizations, NOT the number of periods.
`dt` is the physical-time spacing between saved samples. With T=2pi/omega,
the time row spans `[burnin*T, (burnin+nperiods)*T]`. The final endpoint is
always included; the last interval is shorter if the duration is not a multiple
of dt. `M` is determined automatically, including the two endpoints. Burn-in
evolves from t=0 before recording: neither time nor phase is reset. The first
saved point is the initial condition when burnin=0.

`phi0` can be one real number (shared initial condition), a vector of N real
initial phases, or `nothing` (independent uniform initial phases on [0,2pi)).
Initial phases need not lie on [0,2pi). The default fixes all phases at zero,
so the spread between trajectories is generated by noise.

Each trajectory owns its SDE and noise seed. Results are reproducible for fixed
settings in the same Julia/package environment, independently of thread order.

Noisy solves use fixed-step Stratonovich EulerHeun (general strong order 1/2).
The internal integration step is bounded by min(dt,T/100) to resolve the forcing.
This cap does not change the requested output spacing. Every saved time is a solver stop,
so stochastic samples are taken at integration endpoints, not interpolated.
Check the effect of dt/2 on trajectory statistics for quantitative conclusions;
the same seed with a different dt does not give the same Brownian path.
For D=0, Vern9 uses abstol/reltol. These tolerances do not control EulerHeun.
Use `simulate_trajectories(load_config(path))` for a configured model. The
positional method defaults to the original `B+A*cos(omega*t)-cos(phi)` drift.
"""
function simulate_trajectories(A::Real, B::Real, omega::Real, D,
                              N::Integer, dt::Real;
                              nperiods::Real=20, burnin::Real=0,
                              phi0=0.0,
                              seed::Integer=1234, parallel::Bool=true,
                              abstol::Real=1e-10, reltol::Real=1e-9,
                              maxiters::Integer=100_000_000,
                              coefficients=DEFAULT_COEFFICIENTS,
                              envelopes=DEFAULT_ENVELOPES)
    aa, bb, om = finite_number.((A, B, omega), ("A", "B", "omega"))
    all(isfinite, (aa, bb, om)) && om > 0 ||
        throw(ArgumentError("A and B must be finite; omega must be finite and positive"))
    !(N isa Bool) && 1 <= N < typemax(Int) ||
        throw(ArgumentError("Require N >= 1 with N+1 representable as Int"))
    nperiods, burnin = finite_number(nperiods, "nperiods"), finite_number(burnin, "burnin")
    nperiods > 0 && burnin >= 0 ||
        throw(ArgumentError("Require finite nperiods > 0 and burnin >= 0"))
    step = finite_number(dt, "dt")
    isfinite(step) && step > 0 || throw(ArgumentError("dt must be finite and positive in Float64"))
    !(seed isa Bool) && 0 <= seed <= typemax(Int) || throw(ArgumentError("seed must fit a nonnegative Int"))
    abstol, reltol = finite_number(abstol, "abstol"), finite_number(reltol, "reltol")
    abstol > 0 && reltol >= 0 && !(maxiters isa Bool) && 0 < maxiters <= typemax(Int) ||
        throw(ArgumentError("Invalid solver tolerances or maxiters"))
    length(coefficients) == 3 && length(envelopes) == 3 ||
        throw(ArgumentError("Require three drift coefficients and three noise envelopes"))

    intensities = noise_intensities(D)
    deterministic = all(iszero, intensities)
    sigma = map(d -> sqrt(2.0)*sqrt(d), intensities)
    T = 2pi/om
    t_first = Float64(burnin)*T
    t_last = (Float64(burnin)+Float64(nperiods))*T
    isfinite(T) && isfinite(t_first) && isfinite(t_last) && t_last > t_first ||
        throw(ArgumentError("The integration interval is not representable in Float64"))
    dt_used = min(step, T/100)
    isfinite(dt_used) && dt_used > 0 || throw(ArgumentError("The time step underflows Float64"))
    nsteps = (t_last-t_first)/step
    isfinite(nsteps) && nsteps < typemax(Int)-2 ||
        throw(ArgumentError("The requested saved time grid is too large"))
    times = collect(t_first:step:t_last)
    # Merge only roundoff at the final endpoint, not a genuinely shorter interval.
    # Keep the initial point even when dt exceeds the entire recording duration.
    if length(times) > 1 && abs(times[end]-t_last) <= 8eps(t_last)
        times[end] = t_last
    elseif times[end] < t_last
        push!(times, t_last)
    else
        times[end] = t_last
    end
    M = length(times)
    all(j -> times[j] > times[j-1], 2:M) ||
        throw(ArgumentError("Saved times are too close to be distinct in Float64"))

    rng = MersenneTwister(Int(seed))
    initial = if phi0 === nothing
        2pi .* rand(rng, Int(N))
    elseif phi0 isa Real
        fill(finite_number(phi0, "phi0"), Int(N))
    elseif phi0 isa AbstractVector && length(phi0) == N && all(x -> x isa Real, phi0)
        [finite_number(x, "phi0") for x in phi0]
    else
        throw(ArgumentError("phi0 must be a real scalar, a real vector of length N, or nothing"))
    end
    all(isfinite, initial) || throw(ArgumentError("Initial phases must be finite"))
    path_seeds = rand(rng, 1:typemax(Int), Int(N))
    data = Matrix{Float64}(undef, Int(N)+1, M)
    data[1, :] = times
    p = (; A=aa, B=bb, omega=om, sigma, coefficients, envelopes)

    function solve_one!(i)
        u0 = [initial[i]]
        tspan = (0.0, t_last)
        # Fresh arrays per solve: no mutable solver state is shared by threads.
        stops = t_first == 0.0 ? copy(times[2:end]) : copy(times)
        common = (; saveat=copy(times), tstops=stops,
                  save_start=(t_first == 0.0), save_end=true,
                  save_everystep=false, dense=false, maxiters)
        sol = if deterministic
            prob = ODEProblem(phase_drift!, u0, tspan, p)
            solve(prob, Vern9(); common..., abstol, reltol, dtmax=dt_used)
        else
            prob = SDEProblem(phase_drift!, phase_noise!, u0, tspan, p;
                              noise_rate_prototype=zeros(1, 3))
            solve(prob, EulerHeun(); common..., dt=dt_used, adaptive=false,
                  seed=path_seeds[i], save_noise=false)
        end
        SciMLBase.successful_retcode(sol) ||
            error("Trajectory $i failed with return code $(sol.retcode)")
        length(sol.t) == M && sol.t == times ||
            error("Trajectory $i did not return exactly the requested M saved times")
        @inbounds for j in 1:M
            phase = sol.u[j][1]
            isfinite(phase) || error("Trajectory $i is nonfinite at t=$(times[j])")
            data[i+1, j] = phase
        end
        return nothing
    end

    # Ordinary independent solves avoid SciML's version-dependent ensemble callbacks.
    if parallel && Threads.nthreads() > 1 && N > 1
        Threads.@threads for i in 1:Int(N)
            solve_one!(i)
        end
    else
        for i in 1:Int(N)
            solve_one!(i)
        end
    end
    return data
end

"""
    save_trajectories(path, data)

Write the returned matrix directly to a headerless CSV and return its absolute
path. No transpose, index column, averaging, or phase wrapping is applied.
Creates missing parent directories. An existing file at path is overwritten.
"""
function save_trajectories(path::AbstractString, data::AbstractMatrix{<:Real})
    size(data, 1) >= 2 && size(data, 2) >= 2 ||
        throw(ArgumentError("Expected at least one trajectory and two saved times"))
    destination = abspath(path)
    mkpath(dirname(destination))
    writedlm(destination, data, ',')
    return destination
end

"""
    run_trajectories(A, B, omega, D, N, dt; output_dir=".", kwargs...)

Simulate one set of N trajectories, save one CSV, and return `(data, path)` as
a named tuple. kwargs are passed to simulate_trajectories.

The output basename is
`RSJ_traj_A_{A}_B_{B}_omega_{omega}_D_{D1}_{D2}_{D3}_N_{N}.csv`.
Float64 values retain their decimal points; all three D entries are written
even when D was supplied as an additive scalar. Example:
`RSJ_traj_A_0.5_B_0.8_omega_1.0_D_0.01_0.0_0.0_N_10.csv`.
An existing file with the same name is overwritten.
"""
function run_trajectories(A::Real, B::Real, omega::Real, D, N::Integer, dt::Real;
                          output_dir::AbstractString=".", kwargs...)
    intensities = noise_intensities(D)
    data = simulate_trajectories(A, B, omega, intensities, N, dt; kwargs...)
    name = trajectory_filename("RSJ", A, B, omega, intensities, N)
    path = save_trajectories(joinpath(output_dir, name), data)
    println("Saved $path  ($(size(data, 1)) rows x $(size(data, 2)) columns)")
    return (; data, path)
end

function trajectory_filename(name, A, B, omega, D, N)
    tag = replace(name, r"[^A-Za-z0-9_.-]" => "_")
    return "$(tag)_traj_A_$(Float64(A))_B_$(Float64(B))_omega_$(Float64(omega))_D_$(join(D, "_"))_N_$(N).csv"
end

"""
    load_config(path; smoke=false)

Load one trajectory experiment from TOML. `[system]` contains scalar A, B,
omega and the coefficients a,b,c of `a+b*cos(phi)+c*sin(phi)`; coefficients
and optional noise envelopes use the restricted arithmetic formula language.
`[solver]` controls the N trajectories and their saved time grid. Relative
output paths are resolved against the configuration's directory.

Smoke mode uses N=2, nperiods=0.2, burnin=0, dt=0.05, preserving N=1 for a
single-trajectory deterministic configuration. A vector phi0 is truncated to
the smoke trajectory count (or repeats its sole entry). Defaults and effective
smoke settings are retained in `config.raw` for reproduction.
"""
function load_config(path::AbstractString; smoke::Bool=false)
    source = abspath(path)
    raw = TOML.parsefile(source)
    check_keys(raw, ["system", "parameters", "noise", "solver", "output"], "configuration")
    system = get(raw, "system", Dict())
    check_keys(system, ["name", "A", "B", "omega", "a", "b", "c"], "system")
    all(haskey(system, k) for k in ("A", "B", "omega", "a", "b", "c")) ||
        throw(ArgumentError("system requires A, B, omega, a, b, and c"))
    name = get(system, "name", splitext(basename(source))[1])
    name isa AbstractString && !isempty(strip(name)) ||
        throw(ArgumentError("system.name must be nonempty text"))
    A, B, omega = (finite_number(system[k], "system.$k") for k in ("A", "B", "omega"))
    omega > 0 || throw(ArgumentError("system.omega must be positive"))

    parameters = get(raw, "parameters", Dict())
    parameters isa AbstractDict || throw(ArgumentError("parameters must be a TOML table"))
    constants = Dict{Symbol,Float64}()
    for (key, value) in parameters
        symbol = Symbol(key)
        (Base.isidentifier(key) && !(symbol in VARIABLES) &&
         !(symbol in (:pi, :π)) && !haskey(FUNCTIONS, symbol)) ||
            throw(ArgumentError("Invalid or reserved parameter name '$key'"))
        constants[symbol] = finite_number(value, "parameters.$key")
    end
    coefficients = Tuple(compile_formula(system[k], constants; label="system.$k") for k in ("a", "b", "c"))

    noise = get(raw, "noise", Dict())
    check_keys(noise, ["D", "envelopes"], "noise")
    D = noise_intensities(get(noise, "D", [0.0, 0.0, 0.0]))
    raw_g = get(noise, "envelopes", [1.0, 1.0, 1.0])
    raw_g isa AbstractVector && length(raw_g) == 3 ||
        throw(ArgumentError("noise.envelopes must contain three numbers or formulas"))
    envelopes = Tuple(compile_formula(x, constants; label="noise.envelopes[$i]") for (i, x) in enumerate(raw_g))

    solver = get(raw, "solver", Dict())
    check_keys(solver, ["N", "dt", "nperiods", "burnin", "phi0", "seed", "parallel",
                       "abstol", "reltol", "maxiters"], "solver")
    N = integer_setting(solver, "N", 10; maximum=typemax(Int)-1)
    seed = integer_setting(solver, "seed", 1234; minimum=0)
    maxiters = integer_setting(solver, "maxiters", 100_000_000)
    parallel = bool_setting(solver, "parallel", true)
    dt = finite_number(get(solver, "dt", 0.01), "solver.dt")
    nperiods = finite_number(get(solver, "nperiods", 20), "solver.nperiods")
    burnin = finite_number(get(solver, "burnin", 0), "solver.burnin")
    abstol = finite_number(get(solver, "abstol", 1e-10), "solver.abstol")
    reltol = finite_number(get(solver, "reltol", 1e-9), "solver.reltol")
    dt > 0 && nperiods > 0 && burnin >= 0 && abstol > 0 && reltol >= 0 ||
        throw(ArgumentError("Require dt, nperiods, abstol > 0 and burnin, reltol >= 0"))
    initial = get(solver, "phi0", 0.0)
    phi0 = if initial isa AbstractString && lowercase(initial) == "random"
        nothing
    elseif initial isa Real
        finite_number(initial, "solver.phi0")
    elseif initial isa AbstractVector && length(initial) == N
        [finite_number(x, "solver.phi0") for x in initial]
    else
        throw(ArgumentError("solver.phi0 must be a number, an array of N numbers, or \"random\""))
    end
    if smoke
        smoke_N = N == 1 && all(iszero, D) ? 1 : 2
        N, nperiods, burnin, dt = smoke_N, 0.2, 0.0, 0.05
        if phi0 isa AbstractVector
            phi0 = length(phi0) == 1 ? fill(only(phi0), N) : phi0[1:N]
        end
    end
    period = 2pi/omega
    t_first, t_last = burnin*period, (burnin+nperiods)*period
    isfinite(period) && isfinite(t_first) && isfinite(t_last) && t_last > t_first ||
        throw(ArgumentError("The integration interval is not representable in Float64"))
    min(dt, period/100) > 0 || throw(ArgumentError("The time step underflows Float64"))
    nsteps = (t_last-t_first)/dt
    isfinite(nsteps) && nsteps < typemax(Int)-2 ||
        throw(ArgumentError("The requested saved time grid is too large"))

    output = get(raw, "output", Dict())
    check_keys(output, ["directory", "filename"], "output")
    directory = get(output, "directory", "results")
    directory isa AbstractString && !isempty(strip(directory)) ||
        throw(ArgumentError("output.directory must be nonempty text"))
    filename = get(output, "filename", trajectory_filename(name, A, B, omega, D, N))
    filename isa AbstractString && !isempty(strip(filename)) &&
        !occursin(r"[\\/:*?\"<>|]", filename) && endswith(lowercase(filename), ".csv") ||
        throw(ArgumentError("output.filename must be a CSV basename without path separators"))
    output_path = abspath(joinpath(dirname(source), directory, filename))

    # Expand defaults so snapshots remain reproducible if defaults later change.
    raw["system"]["name"] = name
    raw["noise"] = Dict{String,Any}("D" => collect(D), "envelopes" => raw_g)
    raw["solver"] = Dict{String,Any}(
        "N" => N, "dt" => dt, "nperiods" => nperiods, "burnin" => burnin,
        "phi0" => phi0 === nothing ? "random" : phi0, "seed" => seed,
        "parallel" => parallel, "abstol" => abstol, "reltol" => reltol, "maxiters" => maxiters)
    raw["output"] = Dict("directory" => String(directory), "filename" => String(filename))
    config = (; name, A, B, omega, D, N, dt, nperiods, burnin, phi0, seed,
              parallel, abstol, reltol, maxiters, coefficients, envelopes,
              output_path, source, raw)
    # Probe only times the solver will visit, including the burn-in interval.
    for t in unique((0.0, t_last/2, t_first, t_last))
        checked_values(coefficients, context(config, t), "drift")
        checked_values(envelopes, context(config, t), "noise envelopes")
    end
    return config
end

"""Simulate a loaded TOML configuration without writing files."""
function simulate_trajectories(config::NamedTuple)
    return simulate_trajectories(config.A, config.B, config.omega, config.D, config.N, config.dt;
        config.nperiods, config.burnin, config.phi0, config.seed, config.parallel,
        config.abstol, config.reltol, config.maxiters, config.coefficients, config.envelopes)
end

"""
    run_config(path; output=nothing, smoke=false)

Load, simulate and save one CSV plus a sibling `_config.toml` containing the
effective settings. Return `(data, path, config_path)`. `output` overrides the
complete CSV path, relative to the current working directory. Files at those
paths are overwritten. Saved configuration paths are relative to the snapshot.
"""
function run_config(path::AbstractString; output=nothing, smoke::Bool=false)
    config = load_config(path; smoke)
    destination = if output === nothing
        config.output_path
    else
        output isa AbstractString && !isempty(strip(output)) && endswith(lowercase(output), ".csv") ||
            throw(ArgumentError("output must be a nonempty CSV path"))
        abspath(output)
    end
    config_path = splitext(destination)[1]*"_config.toml"
    # A saved snapshot may be rerun in place; write it only after simulation.
    data = simulate_trajectories(config)
    saved = save_trajectories(destination, data)
    raw = deepcopy(config.raw)
    raw["output"] = Dict("directory" => ".", "filename" => basename(saved))
    open(io -> TOML.print(io, raw; sorted=true), config_path, "w")
    println("Saved $saved  ($(size(data, 1)) rows x $(size(data, 2)) columns)")
    println("Effective configuration: $config_path")
    return (; data, path=saved, config_path)
end

function parse_noise_argument(value::AbstractString)
    value = strip(value)
    if startswith(value, "[") || endswith(value, "]")
        startswith(value, "[") && endswith(value, "]") ||
            throw(ArgumentError("D must be a scalar or a bracketed vector [D1,D2,D3]"))
        parts = split(value[2:end-1], ',')
        length(parts) == 3 || throw(ArgumentError("D must have exactly three entries"))
        return noise_intensities(parse.(Float64, strip.(parts)))
    end
    return noise_intensities(parse(Float64, value))
end

function print_usage()
    println("Usage: julia --threads=auto MobiusTrajectories.jl CONFIG.toml [--output=PATH.csv] [--smoke=true]")
    println("Examples: {RSJ,ThetaNeuron,G2}_{additive,cosine,sine}.toml")
    println("TOML runs save a headerless trajectory CSV and a sibling effective _config.toml.")
    println("TOML output paths are relative to the config; --output is relative to the working directory.")
    println("Smoke: 2 noisy trajectories, preserving a single deterministic reference; 0.2 periods, no burn-in, dt=0.05.")
    println()
    println("Legacy RSJ (-cos(phi)) usage: julia --threads=auto MobiusTrajectories.jl A B omega D N dt [options]")
    println("D: additive scalar or quoted vector \"[D1,D2,D3]\" for [1,cos(phi),sin(phi)].")
    println("N: number of trajectories. dt: physical-time spacing between saved samples.")
    println("Options: --nperiods=20 --burnin=0 --phi0=0.0 --seed=1234 --parallel=true --output-dir=.")
    println("Also: --abstol=1e-10 --reltol=1e-9 --maxiters=100000000; tolerances apply to D=0.")
    println("For --phi0, use a number or random. The final saved interval may be shorter than dt.")
    println("Output: one headerless CSV; first row time, remaining N rows unwrapped phases.")
    println("Filename: RSJ_traj_A_{A}_B_{B}_omega_{omega}_D_{D1}_{D2}_{D3}_N_{N}.csv")
end

function main(args=ARGS)
    if isempty(args) || any(x -> x in ("-h", "--help"), args)
        print_usage()
        return nothing
    end
    if endswith(lowercase(args[1]), ".toml") || length(args) == 1
        output, smoke = nothing, false
        seen = Set{String}()
        for arg in args[2:end]
            startswith(arg, "--") || throw(ArgumentError("Invalid option: $arg"))
            parts = split(arg[3:end], '='; limit=2)
            length(parts) == 2 || throw(ArgumentError("Use --name=value for option: $arg"))
            key, value = parts
            key in seen && throw(ArgumentError("Duplicate option: --$key"))
            push!(seen, key)
            if key == "output"
                output = value
            elseif key == "smoke"
                smoke = parse(Bool, value)
            else
                throw(ArgumentError("Unknown TOML option: $arg"))
            end
        end
        return run_config(args[1]; output, smoke)
    end
    length(args) >= 6 || throw(ArgumentError("Expected A B omega D N dt; use --help for usage"))
    A, B, omega = parse.(Float64, args[1:3])
    D = parse_noise_argument(args[4])
    N, dt = parse(Int, args[5]), parse(Float64, args[6])
    options = Dict{Symbol,Any}()
    seen = Set{String}()
    allowed = Dict("nperiods" => (:nperiods, Float64), "burnin" => (:burnin, Float64),
                   "seed" => (:seed, Int), "parallel" => (:parallel, Bool),
                   "abstol" => (:abstol, Float64), "reltol" => (:reltol, Float64),
                   "maxiters" => (:maxiters, Int), "output-dir" => (:output_dir, String))
    for arg in args[7:end]
        startswith(arg, "--") || throw(ArgumentError("Invalid option: $arg"))
        parts = split(arg[3:end], '='; limit=2)
        length(parts) == 2 || throw(ArgumentError("Use --name=value for option: $arg"))
        key, value = parts
        key in seen && throw(ArgumentError("Duplicate option: --$key"))
        push!(seen, key)
        if key == "phi0"
            options[:phi0] = lowercase(value) == "random" ? nothing : parse(Float64, value)
        else
            haskey(allowed, key) || throw(ArgumentError("Unknown option: $arg"))
            name, value_type = allowed[key]
            options[name] = value_type === String ? String(value) : parse(value_type, value)
        end
    end
    return run_trajectories(A, B, omega, D, N, dt; options...)
end

end # module MobiusTrajectories

using .MobiusTrajectories

if abspath(PROGRAM_FILE) == @__FILE__
    MobiusTrajectories.main()
end
