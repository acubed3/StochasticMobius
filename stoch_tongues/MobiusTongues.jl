#!/usr/bin/env julia

"""
Configuration-driven Arnold-tongue sweeps for real circle Möbius systems.

    dphi = (a + b*cos(phi) + c*sin(phi))*dt
           + sum(sqrt(2D[r])*g[r]*V[r](phi) ∘ dW[r])

V = (1, cos(phi), sin(phi)); a,b,c,g may depend on t,tau=omega*t,A,B.
Zero noise uses exactly one forcing period of a scaled Floquet system.
See ../README.md and the model-specific *_additive.toml files. Including this file only loads the module.
"""
module MobiusTongues

using DifferentialEquations: ODEProblem, solve, Vern9
using StochasticDiffEq: SDEProblem, EulerHeun
import SciMLBase
import ProgressMeter
using Random: MersenneTwister, rand
using Statistics: mean, std
using LinearAlgebra: norm
using DelimitedFiles: writedlm
using TOML

export load_config, mobius_sweep, run_config, save_results

# Compile a small arithmetic language into typed expression trees. No eval,
# includes, assignments, property access, or executable Julia configuration.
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

function grid_values(table, label)
    check_keys(table, ["values", "min", "max", "step"], label)
    if haskey(table, "values")
        length(table) == 1 || throw(ArgumentError("$label: use values OR min/max/step"))
        table["values"] isa AbstractVector || throw(ArgumentError("$label.values must be an array"))
        values = [finite_number(x, "$label.values") for x in table["values"]]
    else
        all(haskey(table, k) for k in ("min", "max", "step")) ||
            throw(ArgumentError("$label requires values or min/max/step"))
        lo, hi, step = (finite_number(table[k], "$label.$k") for k in ("min", "max", "step"))
        (step > 0 && hi >= lo) || throw(ArgumentError("$label requires min <= max and step > 0"))
        count = (hi - lo) / step
        (isfinite(count) && count < typemax(Int) - 1) || throw(ArgumentError("$label is too large"))
        values = collect(lo:step:hi)
    end
    !isempty(values) || throw(ArgumentError("$label must not be empty"))
    all(diff(values) .> 0) || throw(ArgumentError("$label must be strictly increasing"))
    return values
end

function integer_setting(table, key, default; minimum=1)
    x = get(table, key, default)
    (x isa Integer && !(x isa Bool) && minimum <= x <= typemax(Int)) ||
        throw(ArgumentError("solver.$key must be an integer >= $minimum that fits Int"))
    return Int(x)
end

function bool_setting(table, key, default)
    x = get(table, key, default)
    x isa Bool || throw(ArgumentError("solver.$key must be true or false"))
    return x
end

"""
    load_config(path; omega=nothing, additive_D=nothing, smoke=false)

Read and validate a TOML system definition. Relative output paths use the config
directory. Overrides are applied to the parsed configuration before validation
and are included in saved configuration snapshots. additive_D sets [D,0,0].
Smoke mode uses a 2×2 grid and short runs; it is only an installation check.
"""
function load_config(path::AbstractString; omega=nothing, additive_D=nothing, smoke::Bool=false)
    source = abspath(path)
    raw = TOML.parsefile(source)
    function table!(key)
        table = get!(raw, key, Dict{String,Any}())
        table isa AbstractDict || throw(ArgumentError("$key must be a TOML table"))
        return table
    end
    omega === nothing || (table!("system")["omega"] = omega)
    additive_D === nothing ||
        (table!("noise")["D"] = [finite_number(additive_D, "additive_D"), 0.0, 0.0])
    if smoke
        grid = table!("grid")
        for axis in ("A", "B")
            grid[axis] = Dict{String,Any}("values" => [0.0, 0.5])
        end
        merge!(table!("solver"), Dict{String,Any}("nperiods" => 2, "burnin" => 1,
               "nreplicas" => 2, "dt" => 0.05, "progress" => false))
    end
    check_keys(raw, ["system", "parameters", "grid", "noise", "solver", "output"], "configuration")
    system = get(raw, "system", Dict())
    check_keys(system, ["name", "omega", "a", "b", "c"], "system")
    all(haskey(system, k) for k in ("omega", "a", "b", "c")) ||
        throw(ArgumentError("system requires omega, a, b, and c"))
    name = get(system, "name", splitext(basename(source))[1])
    name isa AbstractString || throw(ArgumentError("system.name must be text"))
    omega = finite_number(system["omega"], "system.omega")
    omega > 0 || throw(ArgumentError("system.omega must be positive"))
    period = 2pi / omega
    (isfinite(period) && period > 0) || throw(ArgumentError("Forcing period does not fit Float64"))
    parameters = get(raw, "parameters", Dict())
    parameters isa AbstractDict || throw(ArgumentError("parameters must be a table"))
    constants = Dict{Symbol,Float64}()
    for (key, value) in parameters
        symbol = Symbol(key)
        (Base.isidentifier(key) && !(symbol in VARIABLES) &&
         !(symbol in (:pi, :π)) && !haskey(FUNCTIONS, symbol)) ||
            throw(ArgumentError("Invalid or reserved parameter name '$key'"))
        constants[symbol] = finite_number(value, "parameters.$key")
    end
    coefficients = Tuple(compile_formula(system[k], constants; label="system.$k") for k in ("a", "b", "c"))
    grid = get(raw, "grid", Dict())
    check_keys(grid, ["A", "B"], "grid")
    As = grid_values(get(grid, "A", Dict()), "grid.A")
    Bs = grid_values(get(grid, "B", Dict()), "grid.B")
    noise = get(raw, "noise", Dict())
    check_keys(noise, ["D", "envelopes"], "noise")
    raw_D = get(noise, "D", [0.0, 0.0, 0.0])
    raw_D isa Real && (raw_D = [raw_D, 0.0, 0.0])
    (raw_D isa AbstractVector && length(raw_D) == 3) ||
        throw(ArgumentError("noise.D must be a scalar or [D1,D2,D3]"))
    D = Tuple(finite_number(x, "noise.D") for x in raw_D)
    all(x -> x >= 0, D) || throw(ArgumentError("noise.D must be nonnegative"))
    raw_g = get(noise, "envelopes", [1.0, 1.0, 1.0])
    (raw_g isa AbstractVector && length(raw_g) == 3) ||
        throw(ArgumentError("noise.envelopes must have three entries"))
    envelopes = Tuple(compile_formula(x, constants; label="noise.envelopes[$i]") for (i, x) in enumerate(raw_g))
    solver = get(raw, "solver", Dict())
    check_keys(solver, ["nperiods", "nreplicas", "burnin", "dt", "seed", "phi0", "threaded", "progress",
                       "abstol", "reltol", "maxiters", "ode_steps_per_period", "floquet_tol"], "solver")
    nperiods = integer_setting(solver, "nperiods", 100)
    nreplicas = integer_setting(solver, "nreplicas", 1)
    burnin = integer_setting(solver, "burnin", 20; minimum=0)
    seed = integer_setting(solver, "seed", 1234; minimum=0)
    maxiters = integer_setting(solver, "maxiters", 100_000_000)
    ode_steps_per_period = integer_setting(solver, "ode_steps_per_period", 100)
    dt = finite_number(get(solver, "dt", 0.01), "solver.dt")
    abstol = finite_number(get(solver, "abstol", 1e-10), "solver.abstol")
    reltol = finite_number(get(solver, "reltol", 1e-9), "solver.reltol")
    floquet_tol = finite_number(get(solver, "floquet_tol", 1e-7), "solver.floquet_tol")
    (dt > 0 && abstol > 0 && reltol >= 0 && 0 < floquet_tol < 1) ||
        throw(ArgumentError("Require dt,abstol > 0, reltol >= 0, and 0 < floquet_tol < 1"))
    phi0 = haskey(solver, "phi0") ? finite_number(solver["phi0"], "solver.phi0") : nothing
    threaded = bool_setting(solver, "threaded", true)
    progress = bool_setting(solver, "progress", true)
    output = get(raw, "output", Dict())
    check_keys(output, ["prefix"], "output")
    prefix = get(output, "prefix", joinpath("results", splitext(basename(source))[1]))
    (prefix isa AbstractString && !isempty(strip(prefix))) || throw(ArgumentError("output.prefix must be nonempty text"))
    output_prefix = abspath(joinpath(dirname(source), prefix))
    config = (; name, omega, period, coefficients, envelopes, D, A_values=As, B_values=Bs,
              nperiods, nreplicas, burnin, dt, seed, maxiters, ode_steps_per_period,
              abstol, reltol, floquet_tol, phi0, threaded, progress, output_prefix,
              source, raw)
    # This catches common mistakes; periodicity remains a mathematical contract.
    # Checking every grid cell would duplicate a potentially expensive sweep.
    for A in unique([first(As), last(As)]), B in unique([first(Bs), last(Bs)]), tau in (0.0, pi, 2pi)
        ctx = (; t=tau/omega, tau, A, B, omega)
        checked_values(coefficients, ctx, "drift")
        checked_values(envelopes, ctx, "noise envelopes")
    end
    return config
end

@inline function checked_values(formulas, ctx, label)
    values = map(f -> f(ctx), formulas)
    all(x -> x isa Real && isfinite(x), values) ||
        error("Nonfinite or non-real $label at t=$(ctx.t), A=$(ctx.A), B=$(ctx.B)")
    return values
end

@inline context(p, t) = (; t, tau=p.omega*t, A=p.A, B=p.B, omega=p.omega)

function phase_drift!(du, u, p, t)
    a, b, c = checked_values(p.coefficients, context(p, t), "drift")
    s, co = sincos(u[1])
    du[1] = a + b*co + c*s
    du[2] = (b*s - c*co)/2
    return nothing
end

function phase_noise!(G, u, p, t)
    g = checked_values(p.envelopes, context(p, t), "noise envelopes")
    s, c = sincos(u[1])
    for (j, r) in enumerate(p.active_channels)
        amplitude = p.sigma[r]*g[r]
        G[1, j] = amplitude*(r == 1 ? 1.0 : r == 2 ? c : s)
        G[2, j] = amplitude*(r == 1 ? 0.0 : r == 2 ? s/2 : -c/2)
    end
    return nothing
end

# M=exp(scale)*N, with ||N||_F approximately one. Scaling prevents overflow
# without computing det(M), which loses all accuracy in strongly locked regions.
# Column-major N entries occupy u[1:4]; u[5]=scale; u[6]=lifted polar angle.
function floquet_rhs!(du, u, p, t)
    a, b, c = checked_values(p.coefficients, context(p, t), "drift")
    l11, l12, l21, l22 = -c/2, (b-a)/2, (a+b)/2, c/2
    v1 = l11*u[1] + l12*u[2]
    v2 = l21*u[1] + l22*u[2]
    v3 = l11*u[3] + l12*u[4]
    v4 = l21*u[3] + l22*u[4]
    g = (u[1]*v1 + u[2]*v2 + u[3]*v3 + u[4]*v4) /
        (u[1]^2 + u[2]^2 + u[3]^2 + u[4]^2)
    du[1] = v1 - g*u[1]
    du[2] = v2 - g*u[2]
    du[3] = v3 - g*u[3]
    du[4] = v4 - g*u[4]
    du[5] = g
    # alpha=(tr(N)+i*(N21-N12))/2 never vanishes for det(M)>0.
    # Its continuously lifted argument retains integer winding lost by tr(M).
    x, y = u[1]+u[4], u[2]-u[3]
    dx, dy = v1+v4, v2-v3
    du[6] = (x*dy-y*dx)/(x*x+y*y)
    return nothing
end

function check_solution(sol, finish_time, label)
    SciMLBase.successful_retcode(sol) || error("$label failed: $(sol.retcode)")
    (!isempty(sol.t) && sol.t[end] == finish_time) || error("$label stopped before its final time")
    all(isfinite, sol.u[end]) || error("$label produced a nonfinite state")
end

function check_transfer_state(u, config, p)
    n2 = u[1]^2 + u[2]^2 + u[3]^2 + u[4]^2
    tolerance = 100*(config.abstol + config.reltol)
    # det(M)=1 implies ||M||_F >= sqrt(2). A failed lower bound or a
    # resolvable determinant defect can reveal a lost contracting direction
    # after severe transient growth. Never repair M using this determinant.
    lognorm = u[5] + log(n2)/2
    lognorm >= log(2.0)/2-tolerance ||
        error("Floquet transfer information was lost at A=$(p.A), B=$(p.B); tighten tolerances or use higher precision")
    determinant = u[1]*u[4]-u[2]*u[3]
    expected = exp(-2u[5])
    abs(determinant-expected) <= tolerance*max(n2, expected) ||
        error("Floquet determinant consistency failed at A=$(p.A), B=$(p.B); tighten tolerances or use higher precision")
    return nothing
end

function floquet_point(config, p)
    initial = [inv(sqrt(2.0)), 0.0, 0.0, inv(sqrt(2.0)), log(sqrt(2.0)), 0.0]
    prob = ODEProblem(floquet_rhs!, initial, (0.0, config.period), p)
    consistency = SciMLBase.DiscreteCallback((u, t, integrator) -> true,
        integrator -> check_transfer_state(integrator.u, config, p);
        save_positions=(false, false))
    sol = solve(prob, Vern9(); abstol=config.abstol, reltol=config.reltol,
                dtmax=config.period/config.ode_steps_per_period, maxiters=config.maxiters,
                callback=consistency, save_start=false, save_end=true, save_everystep=false, dense=false)
    check_solution(sol, config.period, "Floquet solve at A=$(p.A), B=$(p.B)")
    u = sol.u[end]
    trace_scaled = u[1]+u[4]
    log_abs_halftrace = iszero(trace_scaled) ? -Inf : u[5] + log(abs(trace_scaled)/2)
    # A large scale with a tiny scaled trace is an unresolved cancellation,
    # not evidence for an elliptic tongue gap. Fail explicitly in that regime.
    resolution = 100*(config.abstol + config.reltol)*norm(view(u, 1:4))
    if abs(trace_scaled) <= resolution && u[5] > -log(resolution)
        error("Floquet trace is unresolved by cancellation at A=$(p.A), B=$(p.B); tighten abstol/reltol")
    end
    class = log_abs_halftrace > log1p(config.floquet_tol) ? 1 :
            log_abs_halftrace < log1p(-config.floquet_tol) ? -1 : 0
    lambda_period = class == 1 ?
        log_abs_halftrace + log1p(sqrt(-expm1(-2log_abs_halftrace))) : 0.0
    principal_rotation = if class == -1
        halftrace = sign(trace_scaled)*exp(log_abs_halftrace)
        sign(u[2]-u[3])*acos(clamp(halftrace, -1.0, 1.0))/pi
    else
        trace_scaled < 0 ? 1.0 : 0.0
    end
    # SL(2,R) retains rotation modulo TWO turns. Polar-angle lifting selects
    # that branch with better margin than a single contracting phase orbit.
    rotation = principal_rotation + 2round((u[6]/pi-principal_rotation)/2)
    all(isfinite, (lambda_period, rotation)) || error("Nonfinite Floquet diagnostics")
    return (; lambda_period, rotation, floquet_class=class, log_abs_halftrace)
end

function stochastic_point(config, p, phase, noise_seed, dt_used)
    t_burn = Float64(config.burnin)*config.period
    t_end = (Float64(config.burnin)+Float64(config.nperiods))*config.period
    initial = [phase, 0.0]
    prob = SDEProblem(phase_drift!, phase_noise!, initial, (0.0, t_end), p;
                      noise_rate_prototype=zeros(2, length(p.active_channels)))
    saves = config.burnin == 0 ? [t_end] : [t_burn, t_end]
    stops = config.burnin == 0 ? Float64[] : [t_burn]
    sol = solve(prob, EulerHeun(); dt=dt_used, adaptive=false, seed=noise_seed,
                saveat=saves, tstops=stops, save_start=false, save_end=true,
                save_everystep=false, dense=false, save_noise=false, maxiters=config.maxiters)
    check_solution(sol, t_end, "Stochastic solve at A=$(p.A), B=$(p.B)")
    start = config.burnin == 0 ? initial : sol.u[1]
    config.burnin > 0 && sol.t[1] != t_burn && error("Missing burn-in endpoint")
    all(isfinite, start) || error("Nonfinite burn-in endpoint")
    lambda_period = (sol.u[end][2]-start[2])/config.nperiods
    rotation = (sol.u[end][1]-start[1])/(2pi*config.nperiods)
    all(isfinite, (lambda_period, rotation)) || error("Nonfinite stochastic diagnostics")
    return (; lambda_period, rotation)
end

function summarize(samples, nB, nA, nreplicas)
    cube = reshape(samples, nB, nA, nreplicas)
    avg = dropdims(mean(cube; dims=3); dims=3)
    se = nreplicas > 1 ? dropdims(std(cube; dims=3); dims=3)/sqrt(nreplicas) : fill(NaN, nB, nA)
    return avg, se
end

"""
    mobius_sweep(config; progress=config.progress, threaded=config.threaded)

Sweep a config returned by load_config. Matrices have rows B and columns A.
D=0 uses one Floquet period per cell; otherwise each independently seeded path
measures nperiods after burnin. Stochastic standard errors exclude discretization
and finite-time bias. Coefficients and envelopes must be forcing-periodic.
"""
function mobius_sweep(config; progress::Bool=config.progress, threaded::Bool=config.threaded)
    deterministic = all(iszero, config.D)
    nB, nA = length(config.B_values), length(config.A_values)
    nparams = Base.Checked.checked_mul(nB, nA)
    replicas = deterministic ? 1 : config.nreplicas
    npaths = Base.Checked.checked_mul(nparams, replicas)
    dt_used = nothing
    steps_per_period = nothing
    if !deterministic
        steps = config.period/config.dt
        (isfinite(steps) && steps < typemax(Int)) || throw(ArgumentError("dt requires too many steps per period"))
        steps_per_period = max(100, ceil(Int, steps))
        dt_used = config.period/steps_per_period
        dt_used > 0 || throw(ArgumentError("dt underflows Float64"))
        t_burn = Float64(config.burnin)*config.period
        t_end = (Float64(config.burnin)+Float64(config.nperiods))*config.period
        (isfinite(t_end) && t_end > t_burn) || throw(ArgumentError("Invalid integration interval"))
    end
    # Explicit per-path seeds make Serial/Threads independent of scheduling and
    # avoid depending on changing SciML ensemble callback/RNG APIs.
    rng = MersenneTwister(config.seed)
    phases = deterministic ? Float64[] : config.phi0 === nothing ? 2pi.*rand(rng, npaths) : fill(config.phi0, npaths)
    seeds = deterministic ? Int[] : rand(rng, 1:typemax(Int), npaths)
    sigma = map(d -> sqrt(2.0)*sqrt(d), config.D)
    active_channels = Tuple(findall(x -> !iszero(x), collect(config.D)))
    lp, rho = Vector{Float64}(undef, npaths), Vector{Float64}(undef, npaths)
    classes = deterministic ? Matrix{Int}(undef, nB, nA) : nothing
    traces = deterministic ? Matrix{Float64}(undef, nB, nA) : nothing
    meter = progress ? ProgressMeter.Progress(npaths; desc=deterministic ? "Floquet cells: " : "Stochastic paths: ", dt=0.5, safe_lock=1) : nothing
    progress && ProgressMeter.update!(meter, 0; force=true)
    function run_path(i)
        k = mod1(i, nparams)
        ib, ia = mod1(k, nB), (k-1) ÷ nB+1
        p = (; omega=config.omega, A=config.A_values[ia], B=config.B_values[ib],
              coefficients=config.coefficients, envelopes=config.envelopes, sigma, active_channels)
        value = deterministic ? floquet_point(config, p) : stochastic_point(config, p, phases[i], seeds[i], dt_used)
        lp[i], rho[i] = value.lambda_period, value.rotation
        if deterministic
            classes[ib, ia] = value.floquet_class
            traces[ib, ia] = value.log_abs_halftrace
        end
        progress && ProgressMeter.next!(meter)
        return nothing
    end
    try
        if threaded && Threads.nthreads() > 1
            Threads.@threads for i in 1:npaths
                run_path(i)
            end
        else
            for i in 1:npaths
                run_path(i)
            end
        end
    catch
        progress && ProgressMeter.cancel(meter)
        rethrow()
    end
    progress && ProgressMeter.finish!(meter)
    lambda_period, lambda_period_se = summarize(lp, nB, nA, replicas)
    rotation, rotation_se = summarize(rho, nB, nA, replicas)
    return (; config, A_values=config.A_values, B_values=config.B_values, period=config.period,
              deterministic, nreplicas=replicas, dt=dt_used, steps_per_period, threaded,
              solver=deterministic ? "Vern9 (one-period scaled Floquet)" : "EulerHeun (Stratonovich)",
              lambda_period, lambda_time=lambda_period/config.period,
              phase_lyapunov_time=-2lambda_period/config.period, rotation,
              lambda_period_se, lambda_time_se=lambda_period_se/config.period, rotation_se,
              floquet_class=classes, floquet_log_abs_halftrace=traces)
end

"""Save per-period growth, rotation, uncertainties/diagnostics, and TOML settings; omit derived growth maps."""
function save_results(result, prefix::AbstractString=result.config.output_prefix)
    prefix = abspath(prefix)
    mkpath(dirname(prefix))
    outputs = [(".csv", result.lambda_period), ("_rotation.csv", result.rotation)]
    if result.deterministic
        push!(outputs, ("_floquet_class.csv", result.floquet_class))
        push!(outputs, ("_floquet_log_abs_halftrace.csv", result.floquet_log_abs_halftrace))
    elseif result.nreplicas > 1
        append!(outputs, [("_lambda_period_se.csv", result.lambda_period_se),
                          ("_rotation_se.csv", result.rotation_se)])
    end
    paths = String[]
    for (suffix, values) in outputs
        path = prefix*suffix
        writedlm(path, values, ',')
        push!(paths, path)
    end
    c = result.config
    metadata = Dict{String,Any}(
        "name" => c.name, "source_config" => c.source, "mode" => result.deterministic ? "deterministic" : "stochastic",
        "solver" => result.solver, "julia_version" => string(VERSION),
        "omega" => c.omega, "period" => c.period, "D" => collect(c.D),
        "rows" => "B_values", "columns" => "A_values", "A_values" => c.A_values, "B_values" => c.B_values,
        "lambda_period_definition" => "log transfer growth per forcing period",
        "rotation_definition" => "phase turns per forcing period, with integer winding",
        "lambda_time_definition" => "lambda_period / period (derived; not saved as CSV)",
        "phase_lyapunov_time_definition" => "-2 * lambda_period / period (derived; not saved as CSV)",
        "nreplicas_used" => result.nreplicas, "threaded" => result.threaded,
        "maxiters" => c.maxiters)
    if result.deterministic
        merge!(metadata, Dict("periods_integrated" => 1, "abstol" => c.abstol, "reltol" => c.reltol,
                            "ode_steps_per_period" => c.ode_steps_per_period, "floquet_tol" => c.floquet_tol,
                            "floquet_class_definition" => "1 hyperbolic, -1 elliptic, 0 boundary within tolerance"))
    else
        merge!(metadata, Dict("nperiods" => c.nperiods, "burnin" => c.burnin, "seed" => c.seed,
                             "phi0" => c.phi0 === nothing ? "seeded uniform" : c.phi0,
                             "dt_requested" => c.dt, "dt_used" => result.dt,
                             "steps_per_period" => result.steps_per_period,
                             "standard_error_note" => "Across replicas only; excludes finite-time and time-step bias"))
    end
    for (suffix, table) in (("_metadata.toml", metadata), ("_config.toml", c.raw))
        path = prefix*suffix
        open(io -> TOML.print(io, table; sorted=true), path, "w")
        push!(paths, path)
    end
    return paths
end

function run_config(path::AbstractString; output_prefix=nothing, progress=nothing,
                    omega=nothing, additive_D=nothing, smoke::Bool=false)
    config = load_config(path; omega, additive_D, smoke)
    result = mobius_sweep(config; progress=progress === nothing ? config.progress : progress)
    for file in save_results(result, output_prefix === nothing ? config.output_prefix : output_prefix)
        println("Saved ", file)
    end
    return result
end

function main(args=ARGS)
    if isempty(args) || any(arg -> arg in ("-h", "--help"), args)
        println("Usage: julia --threads=auto MobiusTongues.jl CONFIG.toml [--output=PREFIX] [--progress=true|false]")
        println("       [--omega=POSITIVE_NUMBER] [--D=NONNEGATIVE_NUMBER] [--smoke=true|false]")
        println("--D enables only additive noise: [D,0,0]. --smoke uses a 2x2 grid and short runs.")
        println("Set noise.D=[0,0,0] for a one-period Floquet calculation.")
        return nothing
    end
    output_prefix, progress = nothing, nothing
    omega, additive_D, smoke = nothing, nothing, false
    seen = Set{String}()
    for arg in args[2:end]
        parts = split(arg, '='; limit=2)
        length(parts) == 2 || throw(ArgumentError("Invalid option: $arg"))
        key, value = parts
        key in seen && throw(ArgumentError("Duplicate option: $key"))
        push!(seen, key)
        if key == "--output"
            isempty(strip(value)) && throw(ArgumentError("Output prefix must not be empty"))
            output_prefix = value
        elseif key == "--progress"
            value in ("true", "false") || throw(ArgumentError("--progress must be true or false"))
            progress = value == "true"
        elseif key in ("--omega", "--D")
            number = tryparse(Float64, value)
            (number !== nothing && isfinite(number)) ||
                throw(ArgumentError("$key must be a finite number"))
            if key == "--omega"
                number > 0 || throw(ArgumentError("--omega must be positive"))
                omega = number
            else
                number >= 0 || throw(ArgumentError("--D must be nonnegative"))
                additive_D = number
            end
        elseif key == "--smoke"
            value in ("true", "false") || throw(ArgumentError("--smoke must be true or false"))
            smoke = value == "true"
        else
            throw(ArgumentError("Unknown option: $arg"))
        end
    end
    return run_config(args[1]; output_prefix, progress, omega, additive_D, smoke)
end

end # module MobiusTongues

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    MobiusTongues.main()
end
