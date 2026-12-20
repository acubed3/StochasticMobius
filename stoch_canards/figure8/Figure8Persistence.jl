# Local first-exit survival around the actual globally periodic canard.
# Uses the existing validated Stratonovich solver; does not simulate upstream noise.
module Figure8Persistence

include(joinpath(@__DIR__, "..", "MobiusStochCanards.jl"))
using .MobiusStochCanards
using TOML, SHA
const MC = MobiusStochCanards
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const CHANNELS = ["additive", "cosine", "sine"]

big(x::AbstractString) = parse(BigFloat, x)
big(x::Real) = BigFloat(x)
filehash(path) = bytes2hex(sha256(read(path)))

function readcsv(path)
    rows = readlines(path)
    header = split(first(rows), ',')
    [Dict(zip(header, split(row, ','))) for row in rows[2:end] if !isempty(strip(row))]
end
function writecsv(path, header, rows)
    open(path, "w") do io
        println(io, join(header, ','))
        for row in rows
            println(io, join(row, ','))
        end
    end
end
function writetoml(path, data)
    open(path, "w") do io
        TOML.print(io, data; sorted=true)
    end
end

function wilson(k,n)
    z=1.959963984540054
    p=k/n; divisor=1+z*z/n
    center=(p+z*z/(2n))/divisor
    half=z*sqrt(p*(1-p)/n+z*z/(4n*n))/divisor
    max(0.0,center-half),min(1.0,center+half)
end

function selected_parameter(name, omega, bits)
    setprecision(BigFloat, bits) do
        source=joinpath(ROOT,"canards","data",name,"config.toml")
        original=TOML.parsefile(source)
        windowfile=joinpath(ROOT,"canards","figure7","data",name,"widths.csv")
        windows=readcsv(windowfile)
        nearest(om)=windows[argmin([abs(big(row["omega"])-big(om)) for row in windows])]
        initial=nearest("0.2"); current=nearest(omega)
        abs(big(current["omega"])-big(omega))<big("1e-12") || error("No Figure 7 window for $name omega=$omega")
        B0=big(original["model"]["B"])
        fraction=(B0-big(initial["B_edge"]))/
                 (big(initial["B_boundary"])-big(initial["B_edge"]))
        0<fraction<1 || error("Original $name trajectory is outside its Figure 7 window")
        # Retain the user's ORIGINAL decimal string exactly at the original frequency.
        B=abs(big(omega)-big("0.2"))<big("1e-15") ? original["model"]["B"] :
          string(big(current["B_edge"])+fraction*(big(current["B_boundary"])-big(current["B_edge"])))
        return (;model=Model(original["model"]["kind"],original["model"]["A"],B),
                B0=original["model"]["B"],fraction=string(fraction),windowfile,source,
                window=current,original)
    end
end

function makegrid(model, orbit, omega, interval, dt, nsave)
    om=Float64(big(omega)); left,right=Float64.(interval)
    # An even step count permits exact pairwise Brownian coupling to the coarse grid.
    nsteps=2*max(1,ceil(Int,(right-left)/(2om*dt)))
    tau=collect(range(left,right;length=nsteps+1))
    setprecision(BigFloat,orbit.precision_bits) do
        m=MC._parameters(model)
        phase=[Float64(MC._phase(orbit,big(t))) for t in tau]
        coefficients=[MC._coefficients(m,big(t)) for t in tau]
        (;tau,omega=om,reference=phase,
          bcoef=Float64.([c[2] for c in coefficients]),
          ccoef=Float64.([c[3] for c in coefficients]),offset=zeros(length(tau)),
          monitor=trues(length(tau)),saved_indices=MC._save_indices(length(tau),nsave))
    end
end
function coarsegrid(grid)
    inds=1:2:length(grid.tau); n=length(inds)
    (;tau=grid.tau[inds],omega=grid.omega,reference=grid.reference[inds],
      bcoef=grid.bcoef[inds],ccoef=grid.ccoef[inds],offset=grid.offset[inds],
      monitor=trues(n),saved_indices=collect(1:n))
end

function original_error(name,omega,orbit)
    abs(Float64(big(omega))-.2)<1e-14 || return NaN
    setprecision(BigFloat,orbit.precision_bits) do
        rows=readcsv(joinpath(ROOT,"canards","data",name,"deterministic.csv"))
        T=2big(pi)
        lift=round((MC._phase(orbit,big(rows[1]["tau"]))-big(rows[1]["phi"]))/T)*T
        Float64(maximum(abs(MC._phase(orbit,big(row["tau"]))-big(row["phi"])-lift) for row in rows))
    end
end

const SUMMARY_HEADER=["model","omega","channel","ratio","D","D_path","K_out","L_out",
    "min_kappa","radius","nreplicas","survived","exit_count","survival","ci_low","ci_high",
    "terminal_inside","dt","seed"]
const REFINEMENT_HEADER=["channel","ratio","D","D_path","nreplicas","dt_coarse","dt_fine",
    "coarse_survival","fine_survival","survival_difference","survival_difference_se",
    "survival_disagreement_fraction","rms_difference","fine_rms",
    "coarse_survived","fine_survived","disagreed"]

function run_frequency(name, modelindex, frequencyindex, omega, cfg, outroot, configpath; smoke=false)
    tag="omega_"*replace(string(round(Float64(big(omega));digits=2)),'.'=>'p')
    destination=joinpath(outroot,name,tag)
    mkpath(destination)
    parameter=selected_parameter(name,omega,cfg["precision_bits"])
    fingerprint=bytes2hex(sha256(join([filehash(@__FILE__),filehash(configpath),
        filehash(joinpath(@__DIR__,"..","MobiusStochCanards.jl")),
        filehash(parameter.windowfile),filehash(parameter.source),
        filehash(joinpath(ROOT,"canards","data",name,"deterministic.csv")),
        string(smoke),name,omega],"|")))
    marker=joinpath(destination,"COMPLETED")
    if isfile(marker)
        metadata=TOML.parsefile(joinpath(destination,"metadata.toml"))
        metadata["fingerprint"]==fingerprint || error("Completed checkpoint uses different inputs: $destination. Choose a new output directory.")
        println("Resume: ",name," omega=",omega," complete");flush(stdout)
        return destination
    end
    println("Preparing ",name," omega=",omega," B=",parameter.model.B);flush(stdout)
    # The narrow-window B values and global periodic eigenline require high precision.
    # Start at the window calculation's base tolerance; canard_orbit verifies
    # at eight additional digits (stricter than the Figure 7 refined tolerance).
    digits=max(cfg["digits"],round(Int,parse(Float64,parameter.window["solver_digits"])))
    orbit=canard_orbit(parameter.model,omega;nsamples=2001,digits,
        precision_bits=cfg["precision_bits"],min_span=0.2,shadow_tol=0.3,
        tau0=string(first(cfg["intervals"][name])),
        validation_tol=cfg["validation_tol"],verify=true,transfer=:direct)
    println("  Periodic reference verified (",orbit.digits," digits)");flush(stdout)
    orbit.winding==cfg["windings"][name] || error("Incorrect winding for $name")
    original_difference=original_error(name,omega,orbit)
    isnan(original_difference) || original_difference<cfg["validation_tol"] ||
        error("Original deterministic trajectory does not match: $original_difference")
    grid=makegrid(parameter.model,orbit,omega,cfg["intervals"][name],cfg["dt"],cfg["nsave"])
    coarse=coarsegrid(grid)
    covariance=[transport_covariance(grid,cfg["channels"][c];radius=cfg["radius"]) for c in CHANNELS]
    coarse_covariance=[transport_covariance(coarse,cfg["channels"][c];radius=cfg["radius"]) for c in CHANNELS]
    minimum(covariance[1].k)>0 || error("Selected periodic trajectory is not repelling on the complete requested interval")
    # Bound variation between adjacent sampled slopes along the exact orbit.
    A=Float64(big(parameter.model.A)); B=abs(Float64(big(parameter.model.B)))
    om=grid.omega
    slope_L = if name=="RSJ"
        (B+A+1)/om
    elseif name=="ThetaNeuron"
        2*(1+B+A)^2/om+A
    else
        2*(1+2*(B+A))^2/om+B+5A
    end
    kappa_lower=minimum(covariance[1].k)-slope_L*maximum(diff(grid.tau))/2
    kappa_lower>0 || error("Positive reference slope is not resolved between samples")
    # Verify that the chosen member still meets Figure 7's repelling-tube criterion.
    reference_mismatch=setprecision(BigFloat,orbit.precision_bits) do
        tin=string(first(cfg["intervals"][name]))
        anchor=parameter.original["budget"]["tau_anchor"]
        ref=MC._prepared_reference(parameter.model,omega,tin,anchor,orbit.digits,orbit.precision_bits)
        T=2big(pi)
        lift=round((MC._phase(orbit,big(tin))-ref(big(tin))[1])/T)*T
        Float64(maximum(abs(MC._phase(orbit,big(t))-ref(big(t))[1]-lift) for t in grid.tau))
    end
    reference_mismatch<cfg["radius"] || error("Selected orbit fails the Figure 7 repelling-tube criterion")
    println("  Local reference and covariance checked");flush(stdout)
    covariance_errors=[abs(expm1(c.log_D_path-f.log_D_path)) for (c,f) in zip(coarse_covariance,covariance)]
    maximum(covariance_errors)<1e-3 || error("Covariance quadrature is not resolved; decrease dt")
    for cov in covariance
        abs(cov.log_D_path-(2log(cfg["radius"])-cov.logV[end]))<1e-10 || error("D_path maximum is not at the interval end")
    end
    # Keep exact high-precision orbit values in a separate file for audit/reuse.
    writecsv(joinpath(destination,"periodic_orbit.csv"),["tau","phi_can"],
        ([orbit.trajectory[i,1],orbit.trajectory[i,2]] for i in axes(orbit.trajectory,1)))
    reference_header=["tau","t","phi_can","kappa","K","additive_logV","additive_logL",
                      "cosine_logV","cosine_logL","sine_logV","sine_logL"]
    writecsv(joinpath(destination,"reference.csv"),reference_header,
        ([grid.tau[i],grid.tau[i]/grid.omega,grid.reference[i],covariance[1].k[i],covariance[1].K[i],
          covariance[1].logV[i],covariance[1].logL[i],covariance[2].logV[i],covariance[2].logL[i],
          covariance[3].logV[i],covariance[3].logL[i]] for i in eachindex(grid.tau)))

    nrep=smoke ? min(cfg["replicas"],64) : cfg["replicas"]
    ratios=smoke ? [0.0,1.0,10.0] : cfg["ratios"]
    summary=Vector{Any}[]; refinement_rows=Vector{Any}[]
    open(joinpath(destination,"exits.csv"),"w") do exits
        println(exits,"channel,ratio,replica,first_exit_tau,survived,final_deviation")
        open(joinpath(destination,"paths.csv"),"w") do paths
            println(paths,"channel,ratio,replica,tau,reference,deviation")
            for (channelindex,channel) in enumerate(CHANNELS)
                cov=covariance[channelindex]
                # Same random stream at every D within this reference/channel; the
                # frequency/channel seed blocks are independent and explicitly saved.
                seed=cfg["seed"]+10000000modelindex+100000frequencyindex+10000channelindex
                for ratio in ratios
                    D=ratio*cov.D_path
                    save_paths=ratio in cfg["saved_ratios"] ? min(cfg["saved_paths"],nrep) : 0
                    sample=stochastic_ensemble(grid,D,cfg["channels"][channel];nreplicas=nrep,
                        save_paths,seed,radius=cfg["radius"],incoming_variance=0.0,threaded=true)
                    survived=count(isnan,sample.exit_tau)
                    terminal=count(x->abs(x)<cfg["radius"],sample.final_deviation)
                    low,high=wilson(survived,nrep)
                    ratio==0 && !(survived==nrep && all(iszero,sample.final_deviation)) && error("D=0 control failed")
                    push!(summary,Any[name,Float64(big(omega)),channel,ratio,D,cov.D_path,cov.K[end],
                        exp(cov.logL[end]),minimum(cov.k),cfg["radius"],nrep,survived,nrep-survived,
                        survived/nrep,low,high,terminal,sample.dt,seed])
                    for rep in 1:nrep
                        println(exits,join([channel,ratio,rep,sample.exit_tau[rep],isnan(sample.exit_tau[rep]) ? 1 : 0,sample.final_deviation[rep]],','))
                    end
                    for rep in 1:save_paths, i in eachindex(sample.tau)
                        println(paths,join([channel,ratio,rep,sample.tau[i],sample.reference[i],sample.deviation[i,rep]],','))
                    end
                    println("  ",channel," D/Dpath=",ratio," survival=",survived,"/",nrep);flush(stdout)
                end
            end
        end
    end
    writecsv(joinpath(destination,"summary.csv"),SUMMARY_HEADER,summary)

    rcfg=cfg["refinement"]
    for (channelindex,channel) in enumerate(CHANNELS)
        cov=covariance[channelindex]
        nref=smoke ? min(rcfg["replicas"],32) : rcfg["replicas"]
        for ratio in (smoke ? [1.0] : rcfg["ratios"])
            seed=rcfg["seed"]+10000000modelindex+100000frequencyindex+10000channelindex
            result=coupled_refinement(grid,ratio*cov.D_path,cfg["channels"][channel];nreplicas=nref,
                seed,radius=cfg["radius"],incoming_variance=0.0,threaded=true)
            sc=count(isnan,result.coarse_exit); sf=count(isnan,result.fine_exit)
            disagreements=count(isnan.(result.coarse_exit).!=isnan.(result.fine_exit))
            push!(refinement_rows,Any[channel,ratio,result.D,cov.D_path,nref,result.dt_coarse,
                result.dt_fine,result.coarse_survival,result.fine_survival,result.survival_difference,
                result.survival_difference_se,result.survival_disagreement_fraction,
                result.rms_difference,result.fine_rms,sc,sf,disagreements])
        end
    end
    writecsv(joinpath(destination,"refinement.csv"),REFINEMENT_HEADER,refinement_rows)
    metadata=Dict("model"=>name,"omega"=>string(omega),"A"=>parameter.model.A,"B"=>parameter.model.B,
        "original_B"=>parameter.B0,"window_fraction"=>parameter.fraction,
        "B_edge"=>parameter.window["B_edge"],"B_boundary"=>parameter.window["B_boundary"],
        "fingerprint"=>fingerprint,"window_sha256"=>filehash(parameter.windowfile),
        "original_config_sha256"=>filehash(parameter.source),
        "original_trajectory_max_error"=>original_difference,"reference_kind"=>"globally attracting periodic canard",
        "parameter_selection"=>"Original B at omega=0.2; same fractional position in the oriented Figure 7 window at other frequencies",
        "tau_in"=>first(grid.tau),"tau_out"=>last(grid.tau),"radius"=>cfg["radius"],
        "incoming_variance"=>0.0,"winding"=>orbit.winding,"halftrace"=>string(orbit.halftrace),
        "closure_error"=>Float64(orbit.closure_error),"refinement_error"=>Float64(orbit.refinement_error),
        "multiplier_error"=>Float64(orbit.multiplier_error),
        "direct_transfer_error"=>Float64(orbit.direct_transfer_error),
        "precision_bits"=>orbit.precision_bits,"solver_digits"=>orbit.digits,
        "replicas"=>nrep,"smoke"=>smoke,"dt"=>maximum(diff(grid.tau))/grid.omega,
        "minimum_sampled_kappa"=>minimum(covariance[1].k),"K_out"=>covariance[1].K[end],
        "kappa_lipschitz_bound"=>slope_L,"minimum_kappa_after_sampling_bound"=>kappa_lower,
        "figure7_reference_max_mismatch"=>reference_mismatch,
        "slope_bound_status"=>"Analytic between-sample variation bound on a numerically refined orbit; not an interval ODE enclosure",
        "covariance_relative_refinement_error"=>covariance_errors,
        "D_path"=>[c.D_path for c in covariance],"L_out"=>[exp(c.logL[end]) for c in covariance],
        "channels"=>CHANNELS,"entrance"=>"Exactly on phi_can at tau_in; no preceding noise",
        "event"=>"First |phi_D-phi_can| >= radius at any integration node; subsequent return does not restore survival",
        "event_resolution"=>"Integration-node monitoring. Coupled timestep refinement assesses discretization; excursions between nodes can be missed.",
        "confidence_interval"=>"Pointwise 95 percent Wilson interval; common random numbers correlate estimates across D",
        "julia_version"=>string(VERSION),"threads"=>Threads.nthreads())
    writetoml(joinpath(destination,"metadata.toml"),metadata)
    write(marker,"Completed and internally checked\n")
    println("Completed ",name," omega=",omega);flush(stdout)
    destination
end

function aggregate(name, destinations, outroot)
    rows=Vector{String}[]
    for destination in destinations
        append!(rows,[split(line,',') for line in readlines(joinpath(destination,"summary.csv"))[2:end]])
    end
    writecsv(joinpath(outroot,name,"summary.csv"),SUMMARY_HEADER,rows)
end

function main(args=ARGS)
    configpath=joinpath(@__DIR__,"Figure8.toml")
    filtermodel=nothing; smoke=false; outoverride=nothing; frequencyfilter=nothing
    for arg in args
        if arg=="--smoke"
            smoke=true
        elseif startswith(arg,"--out=")
            outoverride=abspath(split(arg,'=';limit=2)[2])
        elseif startswith(arg,"--omega=")
            frequencyfilter=Float64(big(split(arg,'=';limit=2)[2]))
        elseif endswith(lowercase(arg),".toml")
            configpath=abspath(arg)
        elseif arg in ["RSJ","ThetaNeuron","G2"]
            filtermodel=arg
        else
            error("Use [Figure8.toml] [RSJ|ThetaNeuron|G2] [--omega=0.2] [--smoke] [--out=directory]")
        end
    end
    cfg=TOML.parsefile(configpath)
    cfg["precision_bits"]>=256 || error("Figure 7 windows require at least 256-bit reference arithmetic")
    cfg["dt"]>0 && cfg["radius"]>0 && cfg["replicas"]>0 || error("Invalid stochastic settings")
    all(>=(0),cfg["ratios"]) && 0.0 in cfg["ratios"] || error("Ratios must include D=0 and be nonnegative")
    all(isfinite,cfg["ratios"]) || error("Nonfinite noise ratio")
    outroot=outoverride===nothing ? joinpath(dirname(configpath),smoke ? "smoke_data" : cfg["output_directory"]) : outoverride
    mkpath(outroot)
    for (modelindex,name) in enumerate(cfg["models"])
        filtermodel!==nothing && name!=filtermodel && continue
        destinations=String[]
        for (frequencyindex,omega) in enumerate(cfg["omegas"])
            frequencyfilter!==nothing && abs(Float64(big(omega))-frequencyfilter)>1e-12 && continue
            push!(destinations,run_frequency(name,modelindex,frequencyindex,omega,cfg,outroot,configpath;smoke))
        end
        isempty(destinations) || aggregate(name,destinations,outroot)
    end
    nothing
end

end # module

if abspath(PROGRAM_FILE)==@__FILE__
    Figure8Persistence.main()
end
