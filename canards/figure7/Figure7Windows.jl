# Reproduce Fig. 7 deterministic windows with high-precision model calculations.
# Run from the repository root with:
# julia --startup-file=no canards/figure7/Figure7Windows.jl
# Previously completed frequency rows are retained when a run is restarted.
# Delete a model's generated widths.csv to recompute that model from scratch.
module Figure7Windows

include(joinpath(@__DIR__, "..", "MobiusCanards.jl"))
using .MobiusCanards
using DifferentialEquations
using DelimitedFiles
const MC = MobiusCanards

struct Coefficients
    kind::Symbol
    A::BigFloat
    B::BigFloat
end

struct LiftParameters
    model::Coefficients
    omega::BigFloat
end

struct Experiment
    name::String
    kind::Symbol
    seed::String
    sign_q::Int
    winding::Int
    tau_in::String
    tau_out::String
    tau_anchor::String
end

const EXPERIMENTS = [
    Experiment("RSJ", :rsj, "0.387243643241288", -1, 1, "1.3", "2.1", "4.3"),
    Experiment("ThetaNeuron", :theta, "-0.45950942447169589224257045796821426393617407798108015958560", -1, 3, "1.5", "2.5", "4.7"),
    Experiment("G2", :g2, "-0.16179415809915272749409959957706491788188346451541206668115", 1, 2, "1.0", "1.5", "2.2")]

# Independent low-accuracy continuation gives starting guesses only. Every
# center below is recalculated with high-precision ODEs before it is used.
const CENTER_GUESSES = [
    ["0.3872774715233784","0.3336649384920518","0.2790769094406872","0.223474029808410"],
    ["-0.4595094250695507","-0.5303421292488404","-0.6019219909068526","-0.6742355736348805"],
    ["-0.1617938361973573","-0.2598535774886125","-0.3593431610499107","-0.4601938953382194"]]

big(x::AbstractString) = parse(BigFloat, x)
big(x::Real) = BigFloat(x)
coefficients(e, B) = Coefficients(e.kind, big("1.2"), big(B))

function lift_sensitivity!(du, u, p, tau)
    m = p.model
    om = p.omega
    h = MC._forcing(m, tau)
    if m.kind == :rsj
        a = inv(2om); b = -h/(2om); c = h/(2om); d = -a
        bb = -inv(2om); cb = -bb
    else
        a = zero(om); b = -inv(om); c = h/om; d = a
        bb = zero(om); cb = (m.kind == :g2 ? 1+cos(tau) : one(om))/om
    end
    for j in [1,3]
        du[j] = a*u[j]+b*u[j+1]
        du[j+1] = c*u[j]+d*u[j+1]
        du[j+4] = a*u[j+4]+b*u[j+5]+bb*u[j+1]
        du[j+5] = c*u[j+4]+d*u[j+5]+cb*u[j]
        du[j+8] = a*u[j+8]+b*u[j+9]-du[j]/om
        du[j+9] = c*u[j+8]+d*u[j+9]-du[j+1]/om
    end
    nothing
end

struct Monodromy
    M::Matrix{BigFloat}
    q::BigFloat
    q_B::BigFloat
    q_omega::BigFloat
    determinant_error::BigFloat
end

function monodromy(e, B, omega; digits=26)
    p = LiftParameters(coefficients(e, B), big(omega))
    start = big(e.tau_in)
    state = BigFloat[1,0,0,1,0,0,0,0,0,0,0,0]
    sol = MC._checked_solve(ODEProblem(lift_sensitivity!,state,
        (start,start+2big(pi)),p),big(10)^(-digits))
    u = sol.u[end]
    mat = [u[1] u[3];u[2] u[4]]
    determinant = u[1]*u[4]-u[2]*u[3]
    abs(determinant-1) < big("1e-12") || error("Unresolved determinant: $(determinant-1)")
    Monodromy(mat,(u[1]+u[4])/2,(u[5]+u[8])/2,(u[9]+u[12])/2,abs(determinant-1))
end

function trace_root(e, omega, B_start, target; digits=26)
    B = big(B_start)
    for step in 1:20
        mono = monodromy(e, B, omega; digits)
        delta = (mono.q-target)/mono.q_B
        if abs(mono.q-target) < big("1e-14")
            return B
        end
        abs(delta) < big("0.05") || error("Continuation step left local resonance: delta=$delta")
        B -= delta
    end
    error("Trace root did not converge")
end

struct TubeEvaluation
    q::BigFloat
    d_in::BigFloat
    K_omega::BigFloat
    K_0::BigFloat
    nonlinear_end::BigFloat
    linear_end::BigFloat
    wkb_end::BigFloat
    slope_margin::BigFloat
    reference_sensitivity::BigFloat
    reference_transport_error::BigFloat
end

function reference_and_deviation!(du,u,p,tau)
    phase=u[1]
    coef=MC._coefficients(p.model,tau)
    du[1]=MC._drift(p.model,phase,tau)/p.omega
    du[2]=MC._deviation_drift(u[2],sin(phase),cos(phase),coef[2],coef[3])/p.omega
    nothing
end

function evaluate(e,B,omega; digits=26, nonlinear=true, sensitivity=false)
    om=big(omega)
    m=coefficients(e,B)
    lo=big(e.tau_in); hi=big(e.tau_out); anchor=big(e.tau_anchor)
    mono=MC._monodromy(m,om,lo,big(10)^(-digits))
    q=mono.halftrace
    e.sign_q*q>1-big("1e-12") || error("Return left the selected tongue edge")
    lambda=q+sign(q)*sqrt(max(zero(om),q^2-1))
    # The global return eigenline is the entrance law. It is evaluated without
    # using the subsequent nonlinear tube excursion or any measured B widths.
    phase=MC._eigenphase(mono.M,lambda)
    MC._regular_hyperbolic(m,lo,anchor)
    seeds=MC._repelling_seed(m,anchor,om)
    ref=MC._checked_solve(ODEProblem(MC._repelling_reference!,BigFloat[seeds[2],0,0],
        (anchor,lo),(m,om)),big(10)^(-digits);dense=true)
    initial=ref(lo)
    d=phase-initial[1]
    d-=round(d/(2big(pi)))*2big(pi)
    finish=ref(hi)
    Komega=finish[3]-initial[3]  # Integral f_phi(R,tau) d tau.
    K0=finish[2]-initial[2]      # Integral sqrt(discriminant) d tau.
    margin=big(Inf)
    gridlength=sensitivity ? 2001 : 101
    for tau in range(lo,hi;length=gridlength)
        R=ref(tau)[1]
        coef=MC._coefficients(m,tau)
        margin=min(margin,MC._slope(m,R,tau)-big("0.15")*sqrt(coef[2]^2+coef[3]^2))
    end
    # This sampled positive Lipschitz lower bound checks f_phi>0 over the
    # entire angular tube. Within it |delta| grows, so the endpoint threshold
    # detects the first tube crossing; refined checks use 2001 slow-time nodes.
    margin>0 || error("Tube is not wholly repelling: slope margin=$margin")
    endpoint=big(NaN)
    transport_error=big(NaN)
    if nonlinear
        # Evolve the reference and exact factored deviation together. Using
        # the reference's dense interpolant inside this high-accuracy ODE can
        # make interpolation error, rather than the ODE, limit the step size.
        p=LiftParameters(m,om)
        sol=MC._checked_solve(ODEProblem(reference_and_deviation!,
            BigFloat[initial[1],d],(lo,hi),p),big(10)^(-digits))
        endpoint=abs(sol.u[end][2])
        transport_error=abs(sol.u[end][1]-finish[1])
        transport_error<big("1e-10") || error("Reference transport unresolved: $transport_error")
    end
    sens=big(NaN)
    if sensitivity
        alt=MC._checked_solve(ODEProblem(MC._repelling_reference!,BigFloat[seeds[1],0,0],
            (anchor,lo),(m,om)),big(10)^(-digits);dense=true)
        sens=maximum(abs(ref(t)[1]-alt(t)[1]) for t in range(lo,hi;length=gridlength))
    end
    TubeEvaluation(q,d,Komega,K0,endpoint,abs(d)*exp(Komega/om),
        abs(d)*exp(K0/om),margin,sens,transport_error)
end

function explore()
    setprecision(BigFloat,256) do
        for e in EXPERIMENTS
            omega=big("0.2")
            start=time()
            center=trace_root(e,omega,big(e.seed),big(0))
            mono=monodromy(e,center,omega)
            edge=trace_root(e,omega,center,e.sign_q)
            println(e.name," center=",center," edge=",edge," qB=",mono.q_B," slope=",-mono.q_omega/mono.q_B," elapsed=",time()-start)
            for offset in [0,1,3,9,29,99]
                B=edge+e.sign_q*offset/mono.q_B
                value=evaluate(e,B,omega)
                println("  offset=",offset," q=",Float64(value.q)," d=",Float64(value.d_in)," end=",Float64(value.nonlinear_end)," linear=",Float64(value.linear_end)," K0=",Float64(value.K_0))
            end
            flush(stdout)
        end
    end
end

struct Window
    edge::BigFloat
    boundary::BigFloat
    width::BigFloat
    evaluation::TubeEvaluation
end

function boundary(e,omega,edge,scale,mode;digits=26)
    println("  solving ",mode," boundary");flush(stdout)
    evaluation_count=Ref(0)
    function value(x)
        evaluation_count[]+=1
        evaluate(e,edge+x*scale,omega;digits,nonlinear=mode==:measured)
    end
    criterion(v)=mode==:measured ? v.nonlinear_end : mode==:linear ? v.linear_end : v.wkb_end
    # All three boundaries start at the same selected tongue edge. The other
    # side is elliptic and has no attracting one-period orbit, so it is clipped.
    left=big(0); right=big(1)
    vl=value(left); fl=criterion(vl)-big("0.15")
    fl<0 || error("Selected tongue edge does not lie in requested tube")
    vr=value(right); fr=criterion(vr)-big("0.15")
    while fr<0
        # Extrapolate from this criterion's own negative values. Bounded
        # growth avoids both a very large leap and long sequences of doubling
        # when the entrance map requires a large trace-coordinate interval.
        rise=fr-fl
        proposed=rise>0 ? right-2fr*(right-left)/rise : 2right
        next_right=clamp(proposed,2right,16right)
        left=right;fl=fr
        right=next_right
        vr=value(right);fr=criterion(vr)-big("0.15")
        right<big("1e12") || error("Could not bracket canard window")
    end
    retained_side=0
    for iteration in 1:30
        x=(left*fr-right*fl)/(fr-fl)
        left<x<right || (x=(left+right)/2)
        v=value(x); f=criterion(v)-big("0.15")
        if abs(f)<big("1e-9")
            B=edge+x*scale
            println("    width=",Float64(abs(B-edge))," residual=",Float64(f),
                " iterations=",iteration," evaluations=",evaluation_count[]);flush(stdout)
            return Window(edge,B,abs(B-edge),v)
        end
        # Illinois false position: downweight an endpoint retained twice in
        # succession. Its sign remains unchanged, preserving the bracket.
        if f>0
            right=x;fr=f
            retained_side==-1 && (fl/=2)
            retained_side=-1
        else
            left=x;fl=f
            retained_side==1 && (fr/=2)
            retained_side=1
        end
    end
    error("Window boundary did not converge")
end

function refine_boundary(e,omega,window,mode;digits=32)
    criterion(v)=mode==:measured ? v.nonlinear_end : mode==:linear ? v.linear_end : v.wkb_end
    radius=big("0.15")
    base=window.boundary
    step=(window.boundary-window.edge)*big("0.001")
    v0=evaluate(e,base,omega;digits,nonlinear=mode==:measured,sensitivity=mode==:measured)
    v1=evaluate(e,base+step,omega;digits,nonlinear=mode==:measured)
    derivative=(criterion(v1)-criterion(v0))/step
    corrected=base-(criterion(v0)-radius)/derivative
    final=evaluate(e,corrected,omega;digits,nonlinear=mode==:measured)
    abs(criterion(final)-radius)<big("1e-8") || error("Refined boundary did not converge")
    Window(window.edge,corrected,abs(corrected-window.edge),v0)
end

function continue_center(e,center,omega,target;digits=26)
    while omega>target+big("1e-20")
        next=max(target,omega-big("0.005"))
        mono=monodromy(e,center,omega;digits)
        predicted=center-(next-omega)*mono.q_omega/mono.q_B
        center=trace_root(e,next,predicted,big(0);digits)
        omega=next
        println("  continued center to omega=",Float64(omega)," B=",Float64(center));flush(stdout)
    end
    center
end

function verify_orbit(e,B,omega;digits=26)
    model=MC.Model(e.kind,"1.2",string(B))
    orbit=MC.canard_orbit(model,string(omega);digits,precision_bits=256,
        verify=false,transfer=:direct,nsamples=1001,min_span=0.2,shadow_tol=0.3)
    orbit.winding==e.winding || error("Continuation switched winding")
    println("  winding=",orbit.winding," closure=",Float64(orbit.closure_error),
        " attracting_span=",orbit.attracting_legs[1].span);flush(stdout)
    orbit
end

const CSV_HEADER = "omega,B_edge,B_boundary,width_measured,width_predicted,width_wkb,K_omega,K_0,d_in,entrance_slope_not_assumed,width_error,refinement_rel_error,winding,closure_error,slope_margin,reference_sensitivity,B_predicted,B_wkb,tau_in,tau_out,tau_anchor,radius,solver_digits,refinement_digits,reference_transport_error"

function frequency_row(e,model_index,frequency_index,omega,digits)
    println("  ODE digits=",digits,"; refinement digits=",digits+4);flush(stdout)
    center=trace_root(e,omega,big(CENTER_GUESSES[model_index][frequency_index]),big(0);digits)
    mono=monodromy(e,center,omega;digits)
    edge=trace_root(e,omega,center,e.sign_q;digits)
    scale=e.sign_q/mono.q_B
    measured=boundary(e,omega,edge,scale,:measured;digits)
    linear=boundary(e,omega,edge,scale,:linear;digits)
    wkb=boundary(e,omega,edge,scale,:wkb;digits)
    # Independently recompute the edge and all three endpoints with ODE
    # tolerances 10,000 times tighter. Both predictors remain width-free.
    println("  refining edge and measured boundary");flush(stdout)
    refined_edge=trace_root(e,omega,edge,e.sign_q;digits=digits+4)
    fine_measured=refine_boundary(e,omega,measured,:measured;digits=digits+4)
    println("  refining finite-frequency and WKB predictions");flush(stdout)
    fine_linear=refine_boundary(e,omega,linear,:linear;digits=digits+4)
    fine_wkb=refine_boundary(e,omega,wkb,:wkb;digits=digits+4)
    fine=fine_measured.evaluation
    error_estimate=abs(fine_measured.width-measured.width)+abs(refined_edge-edge)
    residual=max(error_estimate/measured.width,
        (abs(fine_linear.width-linear.width)+abs(refined_edge-edge))/linear.width,
        (abs(fine_wkb.width-wkb.width)+abs(refined_edge-edge))/wkb.width)
    residual<big("1e-4") || error("Width endpoints did not converge: $residual")
    orbit=verify_orbit(e,(edge+measured.boundary)/2,omega;digits)
    [omega,edge,measured.boundary,measured.width,linear.width,wkb.width,
        fine.K_omega,fine.K_0,fine.d_in,big(NaN),error_estimate,residual,
        big(orbit.winding),orbit.closure_error,fine.slope_margin,fine.reference_sensitivity,
        linear.boundary,wkb.boundary,big(e.tau_in),big(e.tau_out),big(e.tau_anchor),
        big("0.15"),big(digits),big(digits+4),fine.reference_transport_error]
end

function adaptive_frequency_row(e,model_index,frequency_index,omega)
    digits=20+2*frequency_index
    for attempt in 1:3
        try
            return frequency_row(e,model_index,frequency_index,omega,digits)
        catch problem
            message=sprint(showerror,problem)
            accuracy_failure=any(occursin(word,message) for word in
                ["determinant","unresolved","Periodic-orbit checks failed",
                 "Width endpoints did not converge","Trace root did not converge",
                 "Refined boundary did not converge"])
            accuracy_failure && attempt<3 || rethrow()
            digits+=4
            println("  Accuracy check requested retry at ",digits," digits: ",message);flush(stdout)
        end
    end
    error("Unreachable precision retry state")
end

function prepare_csv(filename)
    if !isfile(filename)
        write(filename,CSV_HEADER*"\n")
        return BigFloat[]
    end
    lines=readlines(filename)
    # Early validated rows predate the adaptive tolerance schedule. Record
    # their actual original schedule when resuming without recalculating them.
    old_columns=length(split(lines[1],','))
    if old_columns<25
        revised=String[CSV_HEADER]
        for line in lines[2:end]
            isempty(strip(line)) && continue
            omega=parse(BigFloat,split(line,',')[1])
            if old_columns==22
                old_digits=26+round(Int,100*(big("0.2")-omega))
                line*=","*string(old_digits)*","*string(old_digits+6)
            end
            push!(revised,line*",NaN")
        end
        write(filename,join(revised,"\n")*"\n")
        lines=revised
    end
    [parse(BigFloat,split(row,',')[1]) for row in lines[2:end] if !isempty(strip(row))]
end

function production(selected_models=String[])
    all(name in [e.name for e in EXPERIMENTS] for name in selected_models) ||
        throw(ArgumentError("Select model names from RSJ, ThetaNeuron, G2, or omit names for the full sweep"))
    setprecision(BigFloat,256) do
        for model_index in eachindex(EXPERIMENTS)
            e=EXPERIMENTS[model_index]
            isempty(selected_models) || e.name in selected_models || continue
            println("MODEL ",e.name);flush(stdout)
            folder=joinpath(@__DIR__,"data",e.name)
            mkpath(folder)
            filename=joinpath(folder,"widths.csv")
            completion_file=joinpath(folder,"COMPLETED.txt")
            isfile(completion_file) && rm(completion_file)
            completed=prepare_csv(filename)
            frequencies=["0.20","0.18","0.16","0.14"]
            for frequency_index in eachindex(frequencies)
                frequency=frequencies[frequency_index]
                target=big(frequency)
                if any(abs(target-old)<big("1e-20") for old in completed)
                    println("  resuming after saved omega=",frequency);flush(stdout)
                    continue
                end
                omega=target
                println("FREQUENCY ",e.name," ",frequency);flush(stdout)
                row=adaptive_frequency_row(e,model_index,frequency_index,omega)
                open(filename,"a") do io
                    println(io,join(string.(row),","))
                end
                println("SAVED ",filename," omega=",frequency);flush(stdout)
            end
            write(completion_file,"All frequency nodes and independent precision checks completed.\n")
        end
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    Figure7Windows.production(ARGS)
end
