# Extend the first additive-noise replicas from the local Figure 8 experiment.
# This leaves the existing persistence runner, measurements and hashes unchanged.
module Figure8Trajectories

include(joinpath(@__DIR__, "Figure8Persistence.jl"))
using TOML, SHA
const F8 = Figure8Persistence
const MC = F8.MC
const ROOT = F8.ROOT
const WEIGHTS = [1.0, 0.0, 0.0]

function run_model(name, cfg, configpath)
    omega = cfg["omega"]
    om = Float64(F8.big(omega))
    tag = "omega_" * replace(string(round(om; digits=2)), '.'=>'p')
    source = joinpath(@__DIR__, "data", name, tag)
    source_metadata = TOML.parsefile(joinpath(source, "metadata.toml"))
    parameter = F8.selected_parameter(name, omega, cfg["precision_bits"])
    destination = joinpath(dirname(configpath), cfg["output_directory"], name)
    mkpath(destination)
    inputs = [@__FILE__, configpath, joinpath(@__DIR__, "Figure8Persistence.jl"),
        joinpath(@__DIR__, "..", "MobiusStochCanards.jl"), parameter.source,
        parameter.windowfile, joinpath(ROOT, "canards", "data", name, "deterministic.csv"),
        [joinpath(source, f) for f in ["metadata.toml", "reference.csv", "summary.csv", "exits.csv", "paths.csv"]]...]
    hashes = Dict(relpath(path, ROOT)=>F8.filehash(path) for path in inputs)
    fingerprint = bytes2hex(sha256(join([key*"="*hashes[key] for key in sort(collect(keys(hashes)))], "|")))
    marker = joinpath(destination, "COMPLETED")
    if isfile(marker)
        TOML.parsefile(joinpath(destination, "metadata.toml"))["fingerprint"] == fingerprint ||
            error("Completed trajectory checkpoint has different inputs: $destination")
        println("Resume: $name illustrative trajectories complete"); flush(stdout)
        return
    end
    summary = only(filter(row->row["channel"]=="additive" && parse(Float64,row["ratio"])==cfg["ratio"],
        F8.readcsv(joinpath(source,"summary.csv"))))
    D = parse(Float64, summary["D"])
    D_path = parse(Float64, summary["D_path"])
    seed = parse(Int, summary["seed"])
    radius = parse(Float64, summary["radius"])
    digits = source_metadata["solver_digits"]-8
    println("Preparing $name original periodic canard (base digits=$digits)"); flush(stdout)
    orbit = MC.canard_orbit(parameter.model, omega; nsamples=cfg["deterministic_samples"],
        digits, precision_bits=cfg["precision_bits"], min_span=0.2, shadow_tol=0.3,
        tau0=string(source_metadata["tau_in"]), validation_tol=cfg["validation_tol"],
        verify=true, transfer=:direct)
    orbit.winding == source_metadata["winding"] || error("Winding mismatch")
    original_error = F8.original_error(name, omega, orbit)
    original_error < cfg["validation_tol"] || error("Original deterministic orbit mismatch")
    println("  Periodic reference verified"); flush(stdout)
    local_rows = F8.readcsv(joinpath(source,"reference.csv"))
    local_tau = [parse(Float64,row["tau"]) for row in local_rows]
    local_phi = [parse(Float64,row["phi_can"]) for row in local_rows]
    local_count = length(local_tau)
    isodd(local_count) || error("Local grid must support paired coarsening")
    last_tau = 2pi
    extension_steps = 2*max(1,ceil(Int,(last_tau-last(local_tau))/(2om*cfg["dt"])))
    tau = vcat(local_tau, collect(range(last(local_tau),last_tau;length=extension_steps+1))[2:end])
    # Preserve every original local Float64 value: same Brownian draws and exact
    # same arithmetic through tau_out, including the originally stored reference.
    reconstruction_error, reference, bcoef, ccoef, shift, deterministic = setprecision(BigFloat, orbit.precision_bits) do
        m = MC._parameters(parameter.model)
        check = maximum(abs(Float64(MC._phase(orbit,F8.big(t)))-p) for (t,p) in zip(local_tau,local_phi))
        check < 1e-10 || error("Reconstructed local reference mismatch: $check")
        phase = vcat(local_phi,[Float64(MC._phase(orbit,F8.big(t))) for t in tau[local_count+1:end]])
        coefficients = [MC._coefficients(m,F8.big(t)) for t in tau]
        original_first = first(F8.readcsv(joinpath(ROOT,"canards","data",name,"deterministic.csv")))
        T = 2F8.big(pi)
        lift = round((MC._phase(orbit,F8.big(original_first["tau"]))-F8.big(original_first["phi"]))/T)*T
        dtau = range(0.0,last_tau;length=cfg["deterministic_samples"])
        det = [[t,Float64(MC._phase(orbit,F8.big(t))-lift)] for t in dtau]
        (check,phase,Float64.([c[2] for c in coefficients]),Float64.([c[3] for c in coefficients]),Float64(lift),det)
    end
    original_path_rows = filter(row->row["channel"]=="additive" && parse(Float64,row["ratio"])==cfg["ratio"],
        F8.readcsv(joinpath(source,"paths.csv")))
    original_indices = [searchsortedfirst(tau,parse(Float64,row["tau"])) for row in original_path_rows]
    saved_indices = sort(unique(vcat(MC._save_indices(length(tau),cfg["nsave"]), local_count, original_indices)))
    grid = (;tau, omega=om, reference, bcoef, ccoef, offset=zeros(length(tau)),
        monitor=[i<=local_count for i in eachindex(tau)], saved_indices)
    sample = MC.stochastic_ensemble(grid,D,WEIGHTS; nreplicas=cfg["npaths"],save_paths=cfg["npaths"],
        seed,radius,incoming_variance=0.0,threaded=true)
    control = MC.stochastic_ensemble(grid,0.0,WEIGHTS; nreplicas=1,save_paths=1,
        seed,radius,incoming_variance=0.0,threaded=false)
    all(iszero,control.deviation) && all(isnan,control.exit_tau) && all(isnan,control.full_exit_tau) || error("D=0 control failed")
    original_exits = filter(row->row["channel"]=="additive" && parse(Float64,row["ratio"])==cfg["ratio"] && parse(Int,row["replica"])<=cfg["npaths"],
        F8.readcsv(joinpath(source,"exits.csv")))
    at_out = findfirst(==(last(local_tau)),sample.tau)
    exit_match = all(isequal(sample.exit_tau[parse(Int,row["replica"])],parse(Float64,row["first_exit_tau"])) for row in original_exits)
    exit_match || error("Original local first-exit times were not reproduced exactly")
    deviation_error = maximum(abs(sample.deviation[at_out,parse(Int,row["replica"])]-parse(Float64,row["final_deviation"])) for row in original_exits)
    deviation_error == 0.0 || error("Original local endpoint deviations were not reproduced exactly: $deviation_error")
    path_error = isempty(original_path_rows) ? NaN : maximum(abs(sample.deviation[searchsortedfirst(sample.tau,parse(Float64,row["tau"])),parse(Int,row["replica"])]-parse(Float64,row["deviation"])) for row in original_path_rows if parse(Int,row["replica"])<=cfg["npaths"])
    isnan(path_error) || path_error==0 || error("Original saved paths were not reproduced exactly")
    println("  Original local paths and exits reproduced exactly"); flush(stdout)
    refinement = MC.coupled_refinement(grid,D,WEIGHTS;nreplicas=cfg["refinement_replicas"],seed,radius,incoming_variance=0.0,threaded=true)
    ncommon = min(cfg["npaths"],cfg["refinement_replicas"])
    all(isequal.(refinement.final_fine[1:ncommon],sample.final_deviation[1:ncommon])) || error("Paired fine paths mismatch")
    F8.writecsv(joinpath(destination,"deterministic.csv"),["tau","phi"],deterministic)
    F8.writecsv(joinpath(destination,"paths.csv"),["replica","tau","reference","deviation","phi"],
        ([r,sample.tau[i],sample.reference[i]-shift,sample.deviation[i,r],sample.reference[i]-shift+sample.deviation[i,r]]
         for r in 1:cfg["npaths"] for i in eachindex(sample.tau)))
    F8.writecsv(joinpath(destination,"exits.csv"),["replica","local_first_exit_tau","local_survived","local_final_deviation","full_first_exit_tau","full_final_deviation"],
        ([r,sample.exit_tau[r],isnan(sample.exit_tau[r]) ? 1 : 0,sample.deviation[at_out,r],sample.full_exit_tau[r],sample.final_deviation[r]] for r in 1:cfg["npaths"]))
    F8.writecsv(joinpath(destination,"refinement.csv"),["replica","coarse_local_exit_tau","fine_local_exit_tau","coarse_final_deviation","fine_final_deviation","difference"],
        ([r,refinement.coarse_exit[r],refinement.fine_exit[r],refinement.final_coarse[r],refinement.final_fine[r],refinement.final_fine[r]-refinement.final_coarse[r]] for r in 1:cfg["refinement_replicas"]))
    metadata = Dict("model"=>name,"A"=>parameter.model.A,"B"=>parameter.model.B,"omega"=>om,
        "D"=>D,"D_path"=>D_path,"ratio"=>cfg["ratio"],"channel"=>"additive","weights"=>WEIGHTS,
        "tau_in"=>first(tau),"tau_out"=>last(local_tau),"tau_end"=>last(tau),"radius"=>radius,
        "seed"=>seed,"npaths"=>cfg["npaths"],"nsave"=>length(sample.tau),"dt"=>sample.dt,
        "total_integration_nodes"=>length(tau),"local_integration_nodes"=>local_count,
        "incoming_variance"=>0.0,"lift_subtracted_from_local_reference"=>shift,
        "selection"=>"First replicas in original additive scan; no selection by outcome",
        "entrance"=>"Exactly on the periodic canard at tau_in; noise remains active through 2pi",
        "interpretation"=>"Local survival is measured only until tau_out; paths continue after exit for illustration",
        "source_survival_probability"=>parse(Float64,summary["survival"]),
        "source_survival_replicas"=>parse(Int,summary["nreplicas"]),
        "local_survived"=>count(isnan,sample.exit_tau),"D_zero_max_deviation"=>maximum(abs,control.deviation),
        "original_local_exit_times_exact"=>exit_match,"original_local_final_deviation_max_error"=>deviation_error,
        "original_local_saved_path_max_error"=>path_error,"local_reference_reconstruction_max_error"=>reconstruction_error,
        "original_deterministic_max_error"=>original_error,"closure_error"=>Float64(orbit.closure_error),
        "reference_refinement_error"=>Float64(orbit.refinement_error),"multiplier_error"=>Float64(orbit.multiplier_error),
        "solver_digits"=>orbit.digits,"precision_bits"=>orbit.precision_bits,"winding"=>orbit.winding,
        "refinement_replicas"=>cfg["refinement_replicas"],"refinement_dt_coarse"=>refinement.dt_coarse,
        "refinement_dt_fine"=>refinement.dt_fine,"refinement_full_final_rms_difference"=>refinement.rms_difference,
        "refinement_local_survival_difference"=>refinement.survival_difference,
        "refinement_local_survival_disagreement_fraction"=>refinement.survival_disagreement_fraction,
        "fingerprint"=>fingerprint,"input_sha256"=>hashes,"julia_version"=>string(VERSION))
    F8.writetoml(joinpath(destination,"metadata.toml"),metadata)
    write(marker,"Completed and internally checked\n")
    println("Completed $name: $(count(isnan,sample.exit_tau))/$(cfg["npaths"]) local survivors; paired final RMS difference=$(refinement.rms_difference)"); flush(stdout)
end

function main(args=ARGS)
    configpath = joinpath(@__DIR__,"Trajectories.toml")
    selected = nothing
    for arg in args
        if endswith(lowercase(arg),".toml")
            configpath=abspath(arg)
        elseif arg in ["RSJ","ThetaNeuron","G2"]
            selected=arg
        else
            error("Use [Trajectories.toml] [RSJ|ThetaNeuron|G2]")
        end
    end
    cfg=TOML.parsefile(configpath)
    cfg["npaths"]>0 && cfg["nsave"]>1 && cfg["dt"]>0 || error("Invalid trajectory settings")
    for name in cfg["models"]
        selected!==nothing && name!=selected && continue
        run_model(name,cfg,configpath)
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    Figure8Trajectories.main()
end
