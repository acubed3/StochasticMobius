#!/usr/bin/env julia
"""
Noisy Adler first slips, using physical time and Julia standard libraries only.

    julia --threads=auto Adler.jl             # uses the adjacent Adler_observation_times.toml
    julia --threads=auto Adler.jl --quick     # short installation check

The analysis script reads the latest completed run. Output paths are
relative to the configuration, so running from another directory also works.
"""
module Adler
using TOML, Random, Dates

const GATE = 3pi/2
scales(D) = (; delta0=cbrt(D^2/2), t0=cbrt(4/D))

function positive(x, name)
    x isa Real && !(x isa Bool) && isfinite(x) && x > 0 ||
        throw(ArgumentError("$name must be a finite positive number"))
    Float64(x)
end
function integer(x, name; minimum=1)
    x isa Integer && !(x isa Bool) && minimum <= x <= typemax(Int) ||
        throw(ArgumentError("$name must be an integer >= $minimum"))
    Int(x)
end
function values(x, name)
    x isa AbstractVector && !isempty(x) || throw(ArgumentError("$name must be a nonempty array"))
    result = [positive(y,name) for y in x]
    all(diff(result) .> 0) || throw(ArgumentError("$name must be strictly increasing"))
    result
end

function load_settings(path; quick=false)
    path=abspath(path)
    raw=TOML.parsefile(path)
    allowed=("D_values","z_values","replicas","dt","fixed_time","scaled_time","observation_times","alpha","seed","output")
    unknown=setdiff(keys(raw),allowed)
    isempty(unknown) || throw(ArgumentError("Unknown setting(s): $(join(unknown,", "))"))
    Ds=values(get(raw,"D_values",[0.0002,0.0005,0.001,0.002,0.005]),"D_values")
    zs=values(get(raw,"z_values",collect(1.75:0.25:3.75)),"z_values")
    M=integer(get(raw,"replicas",500),"replicas")
    dt=positive(get(raw,"dt",0.01),"dt")
    fixed=positive(get(raw,"fixed_time",1000.0),"fixed_time")
    scaled=positive(get(raw,"scaled_time",100.0),"scaled_time")
    observations=haskey(raw,"observation_times") ? values(raw["observation_times"],"observation_times") : nothing
    alpha=positive(get(raw,"alpha",0.1),"alpha")
    alpha < 1 || throw(ArgumentError("alpha must be below one"))
    seed=integer(get(raw,"seed",20260910),"seed";minimum=0)
    output=get(raw,"output","results")
    output isa AbstractString && !isempty(strip(output)) || throw(ArgumentError("output must be a directory name"))
    if quick
        Ds=unique([first(Ds),last(Ds)])
        zs=[2.0,2.75,3.5]
        M=32
        fixed=100.0
        scaled=10.0
        observations===nothing || (observations=[10.0,30.0,100.0])
    end
    all(D -> isfinite(scales(D).delta0) && isfinite(scales(D).t0) && scales(D).delta0>0,Ds) ||
        throw(ArgumentError("The configured noise scales cannot be represented numerically"))
    maximum(zs)*scales(maximum(Ds)).delta0 < 0.2 ||
        throw(ArgumentError("Keep delta=z*delta0 below 0.2 for this upper-edge experiment; reduce D_values or z_values"))
    for D in Ds
        horizon=observations===nothing ? max(fixed,scaled*scales(D).t0) : last(observations)
        steps=horizon/dt
        isfinite(steps) && steps < typemax(Int)-1 || throw(ArgumentError("Observation time/dt is too large"))
    end
    effective=Dict{String,Any}("D_values"=>Ds,"z_values"=>zs,"replicas"=>M,"dt"=>dt,
        "fixed_time"=>fixed,"scaled_time"=>scaled,"alpha"=>alpha,"seed"=>seed,"output"=>output)
    observations===nothing || (effective["observation_times"]=observations)
    (; source=path,Ds,zs,M,dt,fixed,scaled,observations,alpha,seed,
        output=abspath(joinpath(dirname(path),output)),effective,quick)
end

# An explicit observation-time experiment uses one common physical horizon.
# Omitting that setting preserves the original fixed/scaled-clock experiment.
observation_horizon(cfg,D)=cfg.observations===nothing ? max(cfg.fixed,cfg.scaled*scales(D).t0) : last(cfg.observations)

"""Euler–Maruyama first arrival at the unwrapped 3pi/2 gate, or NaN if censored.

The last step is shortened to end at the exact horizon. Linear interpolation
locates a detected gate crossing; within-step excursions still require a dt/2
check. Every path starts at the exact stable equilibrium with no burn-in.
"""
function first_slip(delta,D,horizon,dt,rng)
    A=1-delta
    phi=asin(A)
    full_steps=floor(Int,horizon/dt)
    amplitude=sqrt(2D*dt)
    @inbounds for step in 1:full_steps
        previous=phi
        phi += (A-sin(phi))*dt+amplitude*randn(rng)
        if phi >= GATE
            return ((step-1)+(GATE-previous)/(phi-previous))*dt
        end
    end
    remainder=horizon-full_steps*dt
    if remainder > 0
        previous=phi
        phi += (A-sin(phi))*remainder+sqrt(2D*remainder)*randn(rng)
        if phi >= GATE
            return full_steps*dt+(GATE-previous)/(phi-previous)*remainder
        end
    end
    NaN
end

function write_toml(path,table)
    open(io -> TOML.print(io,table;sorted=true),path,"w")
end

function run(path=joinpath(@__DIR__,"Adler_observation_times.toml");quick=false)
    cfg=load_settings(path;quick)
    mkpath(cfg.output)
    # A fresh directory is automatic: no repeated renaming or accidental overwrite.
    stamp=Dates.format(now(),dateformat"yyyymmdd_HHMMSS")
    folder=mktempdir(cfg.output;prefix="run_"*stamp*"_",cleanup=false)
    record=merge(copy(cfg.effective),Dict{String,Any}("B"=>1.0,"phi_gate"=>GATE,
        "model"=>"dphi=(1-delta-sin(phi))dt+sqrt(2D)dW; delta=1-A",
        "method"=>"Euler-Maruyama; unwrapped forward gate; no burn-in",
        "time_unit"=>"physical time","julia_version"=>string(VERSION),
        "threads"=>Threads.nthreads(),"quick_check"=>quick,"complete"=>false))
    write_toml(joinpath(folder,"run.toml"),record)
    println(quick ? "Adler: quick check (short horizons and 32 trajectories per point)." :
        "Adler: $(length(cfg.Ds)*length(cfg.zs)) parameter points, $(cfg.M) trajectories each.")
    println("Results: ",folder)
    # Assign independent seeds before threading; scheduling does not affect paths.
    master=MersenneTwister(cfg.seed)
    count=0
    started=time()
    open(joinpath(folder,"first_slips.csv"),"w") do io
        println(io,"D,delta,A,delta0,t0,replica,seed,first_slip_time,censored,observed_until")
        for D in cfg.Ds, z in cfg.zs
            d0,t0=scales(D)
            delta=z*d0
            horizon=observation_horizon(cfg,D)
            seeds=rand(master,UInt64,cfg.M)
            events=Vector{Float64}(undef,cfg.M)
            Threads.@threads for replica in 1:cfg.M
                events[replica]=first_slip(delta,D,horizon,cfg.dt,MersenneTwister(seeds[replica]))
            end
            for replica in 1:cfg.M
                event=events[replica]
                println(io,join((D,delta,1-delta,d0,t0,replica,seeds[replica],event,isnan(event),horizon),','))
            end
            flush(io)
            count+=1
            if cfg.observations===nothing
                p_fixed=count_events(events,cfg.fixed)/cfg.M
                p_scaled=count_events(events,cfg.scaled*t0)/cfg.M
                println("$count/$(length(cfg.Ds)*length(cfg.zs)): D=$D, z=$z; p_fixed=$(round(p_fixed;digits=3)), p_scaled=$(round(p_scaled;digits=3))")
            else
                probabilities=[round(count_events(events,T)/cfg.M;digits=3) for T in cfg.observations]
                println("$count/$(length(cfg.Ds)*length(cfg.zs)): D=$D, z=$z; p(T)=$probabilities")
            end
        end
    end
    record["complete"]=true
    record["elapsed_seconds"]=time()-started
    write_toml(joinpath(folder,"run.toml"),record)
    # Update the pointer only after the whole CSV and metadata are complete.
    pointer=joinpath(cfg.output,"latest.txt")
    temporary=joinpath(cfg.output,"latest_"*basename(folder)*".tmp")
    write(temporary,basename(folder)*"\n")
    mv(temporary,pointer;force=true)
    println("Saved first_slips.csv and run.toml in ", folder)
    folder
end

count_events(events,T)=count(t -> isfinite(t) && t <= T,events)

function main(args=ARGS)
    if any(x -> x in ("--help","-h"),args)
        println("Usage: julia --threads=auto Adler.jl [Adler_observation_times.toml] [--quick]")
        return
    end
    quick=count(==("--quick"),args)
    quick<=1 || throw(ArgumentError("--quick was repeated"))
    positional=filter(!=("--quick"),args)
    length(positional)<=1 && !any(startswith("--"),positional) ||
        throw(ArgumentError("Use Adler.jl [Adler_observation_times.toml] [--quick]"))
    run(isempty(positional) ? joinpath(@__DIR__,"Adler_observation_times.toml") : positional[1];quick=quick==1)
end
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    Adler.main()
end
