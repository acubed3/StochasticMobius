#!/usr/bin/env julia
# Generate the moving-fold figure data using Julia standard libraries only.
# Run: julia --threads=auto FoldAction.jl --preset=demo
# Full fixed-budget run: julia --threads=auto FoldAction.jl
module FoldAction

using Random, Printf, TOML, Dates
include("action_core.jl")
using .FoldActionCore

const OMEGAS = [3e-3, 1e-3, 3e-4, 1e-4]
const EPSILONS = [0.03, 0.05, 0.08, 0.12]
const MODELS = (:RSJ, :ThetaNeuron, :G2)
const S_IN = -5.0
const S_OUT = 1.0
const THRESHOLD = 1.0

"""Exact full phase models, expressed in fold coordinates (no local truncation)."""
struct Model
    name::Symbol
    omega::Float64
    alpha::Float64
    beta::Float64
    tau_f::Float64
    L_t::Float64
    L_phi::Float64
end

function Model(name::Symbol, omega::Real)
    name in MODELS || throw(ArgumentError("Unknown model: $name"))
    isfinite(omega) && omega > 0 || throw(ArgumentError("omega must be positive"))
    alpha = name == :RSJ ? 1.0 : name == :ThetaNeuron ? 2.0 : 4(1-inv(sqrt(2.0)))
    beta = 0.5
    tau_f = name == :G2 ? 3pi/4 : 3pi/2
    Model(name, omega, alpha, beta, tau_f,
          (alpha*beta*omega)^(-1/3), (alpha*omega/beta^2)^(1/3))
end

# F(s,y)=c0(s)+c2(s)*sin(L_phi*y/2)^2. This avoids cancellation
# in 1-cos(phi), and keeps the unwrapped periodic drift after phase advances.
function coefficients(m::Model, s)
    tau = m.tau_f + m.omega*m.L_t*s
    scale = m.L_t/m.L_phi
    if m.name == :RSJ
        return scale*cos(tau), 2scale
    end
    q = m.name == :ThetaNeuron ? cos(tau) : (1+cos(tau))*cos(2tau)
    return 2scale*q, 2scale*(1-q)
end

function drift(m::Model, s, y)
    c0, c2 = coefficients(m, s)
    c0 + c2*sin(m.L_phi*y/2)^2
end
function drift_y(m::Model, s, y)
    _, c2 = coefficients(m, s)
    c2*m.L_phi*sin(m.L_phi*y)/2
end
function drift_yy(m::Model, s, y)
    _, c2 = coefficients(m, s)
    c2*m.L_phi^2*cos(m.L_phi*y)/2
end

# Integer mixing makes each path reproducible independently of thread scheduling.
function mixseed(x::UInt64)
    z = x + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30))*0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27))*0x94d049bb133111eb
    z ⊻ (z >> 31)
end
pathseed(seed::UInt64, path::Int) = mixseed(seed ⊻ UInt64(path))

function table(m::Model, nsteps::Int)
    s = collect(range(S_IN, S_OUT; length=nsteps+1))
    c0 = Vector{Float64}(undef, nsteps+1)
    c2 = similar(c0)
    for i in eachindex(s)
        c0[i], c2[i] = coefficients(m, s[i])
    end
    (; s, c0, c2, h=(S_OUT-S_IN)/nsteps, halfphi=m.L_phi/2)
end

@inline function heun(y, noise, c0a, c2a, c0b, c2b, h, halfphi)
    f0 = c0a+c2a*sin(halfphi*y)^2
    prediction = y+h*f0+noise
    f1 = c0b+c2b*sin(halfphi*prediction)^2
    y + h*(f0+f1)/2 + noise
end

function simulate(tab, epsilon, seed; record=false)
    rng = Xoshiro(seed)
    y = ENTRANCE_Y
    sigma = sqrt(2epsilon*tab.h)
    ys = record ? Vector{Float64}(undef, length(tab.s)) : Float64[]
    record && (ys[1] = y)
    @inbounds for i in 1:length(tab.s)-1
        y = heun(y, sigma*randn(rng), tab.c0[i], tab.c2[i],
                 tab.c0[i+1], tab.c2[i+1], tab.h, tab.halfphi)
        record && (ys[i+1] = y)
    end
    isfinite(y) || error("Nonfinite simulated endpoint; refine the step")
    (; endpoint=y, y=ys)
end

function wilson(k::Int, n::Int)
    n > 0 && 0 <= k <= n || throw(ArgumentError("Invalid binomial counts"))
    z = 1.959963984540054
    p = k/n
    den = 1+z^2/n
    center = (p+z^2/(2n))/den
    radius = z*sqrt(p*(1-p)/n+z^2/(4n^2))/den
    (k == 0 ? 0.0 : max(0.0, center-radius), k == n ? 1.0 : min(1.0, center+radius))
end

function ensemble(m, epsilon, npaths, nsteps, seed, saved)
    tab = table(m, nsteps)
    successes = 0
    selected = Tuple{String,Int,Float64}[]
    conditioned = 0
    for path in 1:npaths
        endpoint = simulate(tab, epsilon, pathseed(seed,path)).endpoint
        event = endpoint >= THRESHOLD
        successes += event
        path <= saved && push!(selected, ("stochastic",path,endpoint))
        if event && conditioned < saved
            push!(selected, ("conditioned",path,endpoint))
            conditioned += 1
        end
    end
    p = successes/npaths
    low, high = wilson(successes, npaths)
    trajectories = [(; kind, path_id=id,
                     y=simulate(tab,epsilon,pathseed(seed,id);record=true).y,
                     event=endpoint >= THRESHOLD) for (kind,id,endpoint) in selected]
    (; model=m.name, omega=m.omega, epsilon_f=epsilon,
       D=m.alpha*m.omega/m.beta*epsilon, n_paths=npaths, n_events=successes,
       probability=p, ci_low=low, ci_high=high,
       neg_log_probability=p == 0 ? Inf : -log(p),
       neg_log_ci_low=-log(high), neg_log_ci_high=low == 0 ? Inf : -log(low),
       mc_se=sqrt(p*(1-p)/npaths), ds=tab.h, seed,
       trajectories, s=tab.s)
end

"""Coupled h and h/2 estimates with identical Brownian increments over coarse steps."""
function step_check(m, epsilon, npaths, nsteps, seed)
    coarse, fine = table(m,nsteps), table(m,2nsteps)
    sigma = sqrt(2epsilon*fine.h)
    nc = nf = discordant = 0
    sumsq = 0.0
    for path in 1:npaths
        rng = Xoshiro(pathseed(seed,path))
        yc = yf = ENTRANCE_Y
        @inbounds for i in 1:nsteps
            a, b = sigma*randn(rng), sigma*randn(rng)
            j = 2i-1
            yf = heun(yf,a,fine.c0[j],fine.c2[j],fine.c0[j+1],fine.c2[j+1],fine.h,fine.halfphi)
            yf = heun(yf,b,fine.c0[j+1],fine.c2[j+1],fine.c0[j+2],fine.c2[j+2],fine.h,fine.halfphi)
            yc = heun(yc,a+b,coarse.c0[i],coarse.c2[i],coarse.c0[i+1],coarse.c2[i+1],coarse.h,coarse.halfphi)
        end
        isfinite(yc) && isfinite(yf) || error("Nonfinite step-check endpoint")
        ec, ef = yc >= THRESHOLD, yf >= THRESHOLD
        nc += ec
        nf += ef
        discordant += ec != ef
        sumsq += (yf-yc)^2
    end
    delta = (nf-nc)/npaths
    se = npaths > 1 ? sqrt(max(0.0,discordant/npaths-delta^2)/(npaths-1)) : NaN
    # The Wilson upper bound remains informative even if no discordance is observed.
    _, discordance_upper = wilson(discordant,npaths)
    (; model=m.name, omega=m.omega, epsilon_f=epsilon, n_paths=npaths,
       ds_coarse=coarse.h, ds_fine=fine.h, coarse_events=nc, fine_events=nf,
       probability_difference=delta, paired_se=se, discordant,
       discordance_upper95=discordance_upper, endpoint_rms=sqrt(sumsq/npaths), seed)
end

function csvrow(io, values)
    println(io, join((v isa AbstractFloat ? @sprintf("%.17g",v) : string(v) for v in values), ','))
end
function write_named_csv(path, rows, names)
    open(path,"w") do io
        println(io,join(names,','))
        for row in rows
            csvrow(io,(getproperty(row,Symbol(k)) for k in names))
        end
    end
end

function write_path(io,m,epsilon,D,kind,id,s,y,event; stride=1)
    indices = unique(vcat(collect(1:stride:length(s)),length(s)))
    for i in indices
        t = m.tau_f/m.omega+m.L_t*s[i]
        csvrow(io,(m.name,m.omega,epsilon,D,kind,id,s[i],t,m.omega*t,y[i],m.L_phi*y[i],event))
    end
end

function settings(args)
    allowed = Set(["preset","out","paths","steps","action-steps","check-paths","saved-paths","seed"])
    opts = Dict{String,String}()
    for arg in args
        if arg in ("--help","-h")
            println("julia --threads=auto FoldAction.jl [--preset=full|demo|smoke] [--out=DIR]")
            println("[--paths=N] [--steps=1200] [--action-steps=1200] [--check-paths=N] [--saved-paths=4] [--seed=20260912]")
            println("--paths is a fixed base budget, multiplied by 5,1,0.5,0.25 for epsilon=0.03,0.05,0.08,0.12.")
            println("Use a new or empty output directory. The full preset writes to data/ beside the script.")
            return nothing
        end
        startswith(arg,"--") && occursin('=',arg) || throw(ArgumentError("Expected --key=value: $arg"))
        k,v = split(arg[3:end],'=';limit=2)
        k in allowed || throw(ArgumentError("Unknown option: $k"))
        haskey(opts,k) && throw(ArgumentError("Duplicate option: $k"))
        opts[k] = v
    end
    preset = get(opts,"preset","full")
    preset in ("full","demo","smoke") || throw(ArgumentError("Unknown preset"))
    defaults = preset == "full" ? (200000,1200,1200,20000) : preset == "demo" ? (20000,1200,1200,5000) : (400,300,150,400)
    npaths = parse(Int,get(opts,"paths",string(defaults[1])))
    steps = parse(Int,get(opts,"steps",string(defaults[2])))
    action_steps = parse(Int,get(opts,"action-steps",string(defaults[3])))
    check_paths = parse(Int,get(opts,"check-paths",string(defaults[4])))
    saved = parse(Int,get(opts,"saved-paths","4"))
    seed = parse(UInt64,get(opts,"seed","20260912"))
    npaths >= 4 && steps >= 100 && action_steps >= 50 && check_paths >= 2 && saved >= 0 ||
        throw(ArgumentError("Require paths>=4, steps>=100, action-steps>=50, check-paths>=2, saved-paths>=0"))
    out = abspath(get(opts,"out",joinpath(@__DIR__,preset == "full" ? "data" : "data_"*preset)))
    (; preset,npaths,steps,action_steps,check_paths,saved,seed,out)
end

function run(cfg)
    isdir(cfg.out) && !isempty(readdir(cfg.out)) &&
        error("Output directory is not empty: $(cfg.out). Choose a new --out directory to preserve existing data.")
    mkpath(cfg.out)
    # Write COMPLETED only after all tables have been saved.
    println("Output: ",cfg.out)
    nf = solve_action((s,y)->s+y*y,(s,y)->2y,(s,y)->2.0; nsteps=2cfg.action_steps)
    nf.converged || error("Normal-form minimization failed")
    nfdet = deterministic_path((s,y)->s+y*y; sgrid=nf.s)
    shoot_steps = max(6000,4cfg.action_steps)
    nfshoot = hamiltonian_shooting((s,y)->s+y*y,(s,y)->2y;nsteps=shoot_steps)
    nfshoot.converged || error("Independent normal-form Hamiltonian check failed")
    shootingrows = NamedTuple[(model=:NormalForm,omega=0.0,nsteps=shoot_steps,
        normalized_action=nfshoot.action,midpoint_action=nf.action,
        relative_action_difference=abs(nf.action-nfshoot.action)/nfshoot.action,
        endpoint_residual=nfshoot.endpoint_residual,p_initial=nfshoot.p[1],
        p_final=nfshoot.p[end],converged=nfshoot.converged)]
    normalrows = [(s=nf.s[i],deterministic=nfdet[i],optimal=nf.y[i],p=nf.p[i],normalized_action=nf.action) for i in eachindex(nf.s)]
    write_named_csv(joinpath(cfg.out,"normal_form.csv"),normalrows,["s","deterministic","optimal","p","normalized_action"])
    actionrows = NamedTuple[]
    models = [Model(name,w) for name in MODELS for w in OMEGAS]
    pathfile = open(joinpath(cfg.out,"trajectories.csv"),"w")
    println(pathfile,"model,omega,epsilon_f,D,kind,path_id,s,t,tau,y,phi,event")
    try
        for m in models
            F,Fy,Fyy = (s,y)->drift(m,s,y),(s,y)->drift_y(m,s,y),(s,y)->drift_yy(m,s,y)
            coarse = solve_action(F,Fy,Fyy; nsteps=cfg.action_steps)
            fine = solve_action(F,Fy,Fyy; nsteps=2cfg.action_steps)
            coarse.converged && fine.converged || error("Action optimization failed for $(m.name), $(m.omega)")
            independent = hamiltonian_shooting(F,Fy;nsteps=shoot_steps)
            independent.converged || error("Independent Hamiltonian check failed for $(m.name), $(m.omega)")
            push!(shootingrows,(model=m.name,omega=m.omega,nsteps=shoot_steps,
                normalized_action=independent.action,midpoint_action=fine.action,
                relative_action_difference=abs(fine.action-independent.action)/independent.action,
                endpoint_residual=independent.endpoint_residual,p_initial=independent.p[1],
                p_final=independent.p[end],converged=independent.converged))
            det = deterministic_path(F;sgrid=fine.s)
            det[end] < THRESHOLD || error("Endpoint event is not rare for $(m.name), $(m.omega)")
            rel = abs(fine.action-coarse.action)/fine.action
            push!(actionrows,(model=m.name,omega=m.omega,alpha_f=m.alpha,beta_f=m.beta,
                phi_f=0.0,tau_f=m.tau_f,L_t=m.L_t,L_phi=m.L_phi,
                action=m.alpha*m.omega/m.beta*fine.action,normalized_action=fine.action,
                coarse_normalized_action=coarse.action,relative_grid_change=rel,
                gradient_inf=fine.gradient_inf,hamilton_residual=fine.hamiltonian_residual,
                multistart_spread=fine.multistart_spread,starts_converged=fine.starts_converged,
                starts_attempted=fine.starts_attempted,smallest_hessian_eigenvalue=fine.smallest_hessian_eigenvalue,
                deterministic_endpoint=det[end],converged=fine.converged))
            write_path(pathfile,m,0.0,0.0,"deterministic",0,fine.s,det,false)
            write_path(pathfile,m,0.0,0.0,"optimal",0,fine.s,fine.y,true)
            @printf("Action %-11s omega=%.1e: normalized %.9f; mesh change %.2g\n",m.name,m.omega,fine.action,rel)
        end
        write_named_csv(joinpath(cfg.out,"actions.csv"),actionrows,String.(collect(keys(first(actionrows)))))
        write_named_csv(joinpath(cfg.out,"hamiltonian_check.csv"),shootingrows,String.(collect(keys(first(shootingrows)))))
        cases = [(m,e,j) for (j,m) in enumerate(models) for e in EPSILONS]
        results = Vector{Any}(undef,length(cases))
        checks = Vector{Any}(undef,length(cases))
        # Independent cases parallelize without changing seeds or CSV row order.
        Threads.@threads :dynamic for k in eachindex(cases)
            m,e,j = cases[k]
            multiplier = e == 0.03 ? 5.0 : e == 0.05 ? 1.0 : e == 0.08 ? 0.5 : 0.25
            n = round(Int,cfg.npaths*multiplier)
            seed = mixseed(cfg.seed+UInt64(k))
            results[k] = ensemble(m,e,n,cfg.steps,seed,cfg.saved)
            checks[k] = step_check(m,e,cfg.check_paths,cfg.steps,mixseed(seed))
            r = results[k]
            @printf("MC %-11s omega=%.1e eps=%.2f: %d/%d events\n",m.name,m.omega,e,r.n_events,r.n_paths)
        end
        probnames = ["model","omega","epsilon_f","D","n_paths","n_events","probability","ci_low","ci_high","neg_log_probability","neg_log_ci_low","neg_log_ci_high","mc_se","ds","seed"]
        write_named_csv(joinpath(cfg.out,"probabilities.csv"),results,probnames)
        write_named_csv(joinpath(cfg.out,"convergence.csv"),checks,String.(collect(keys(first(checks)))))
        for (k,r) in enumerate(results)
            m = cases[k][1]
            for p in r.trajectories
                write_path(pathfile,m,r.epsilon_f,r.D,p.kind,p.path_id,r.s,p.y,p.event;stride=max(1,cfg.steps÷300))
            end
        end
        metadata = Dict(
            "preset"=>cfg.preset,"created_utc"=>string(now(UTC)),"julia_version"=>string(VERSION),
            "threads"=>Threads.nthreads(),"seed"=>cfg.seed,"models"=>String.(collect(MODELS)),
            "omegas"=>OMEGAS,"epsilon_f"=>EPSILONS,"s_in"=>S_IN,"s_out"=>S_OUT,
            "y_in"=>ENTRANCE_Y,"endpoint_threshold"=>THRESHOLD,"base_paths"=>cfg.npaths,
            "mc_steps"=>cfg.steps,"action_coarse_steps"=>cfg.action_steps,"action_fine_steps"=>2cfg.action_steps,
            "check_paths_per_case"=>cfg.check_paths,"saved_paths_per_kind_per_case"=>cfg.saved,
            "normal_form_action"=>nf.action,"normal_form_det_endpoint"=>nfdet[end],
            "event"=>"Unwrapped y(1)>=1; noise starts at s=-5; fixed initial y; endpoint only",
            "method"=>"Exact rescaled full drift; additive stochastic Heun; fixed-budget independent Monte Carlo; Wilson 95% pointwise intervals",
            "trajectory_selection"=>"First saved-paths unconditional trials and first saved-paths successes in each fixed ensemble. A successful unconditional path may appear in both kinds with the same path_id. All trials enter probability counts. Trajectories are thinned only on export.",
            "step_check"=>"Independent validation ensemble, Brownian-coupled ds and ds/2 at every model/omega/epsilon; paired standard errors plus Wilson upper bound on disagreement. No automatic statistical convergence claim.",
            "g2"=>Dict("A"=>1.0,"B"=>0.0,"tau_f"=>3pi/4,"alpha_f"=>4(1-inv(sqrt(2.0))),"beta_f"=>0.5,
                "drift"=>"1-cos(phi)+(1+cos(phi))*(1+cos(tau))*cos(2*tau)"),
            "sources"=>["FoldAction.jl","action_core.jl"])
        open(joinpath(cfg.out,"metadata.toml"),"w") do io
            TOML.print(io,metadata)
        end
        rare = count(r->r.n_events<100,results)
        println("Completed 48 probability points. Points with fewer than 100 events: $rare.")
        println("Time-step diagnostics: convergence.csv. Stored probabilities are measured, not generated from the action.")
    finally
        close(pathfile)
    end
    write(joinpath(cfg.out,"COMPLETED"),"Completed at $(now(UTC)) UTC\n")
    cfg.out
end

function main(args=ARGS)
    cfg = settings(args)
    isnothing(cfg) || run(cfg)
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    FoldAction.main()
end
