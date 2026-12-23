# Add the theta entrance experiment and nested first-exit tests to Figure 8.
# Reads the original archived orbits and local counts. Julia stdlib only.
module Figure8Entrance
using Random: Xoshiro, randn
using TOML
using SHA

const ROOT = @__DIR__
const OUT = joinpath(ROOT, "revision")
const CFG = TOML.parsefile(joinpath(ROOT, "Figure8.toml"))
const N = CFG["replicas"]
const R = CFG["radius"]
const T0 = -2.5
const EPS = 0.01
const PRE_SEED = 47938201
const PAIRS = 1:3  # Fixed replica IDs, independent of all outcomes.
const MODELS = CFG["models"]
const OMEGAS = parse.(Float64, CFG["omegas"])
const LOCAL_RATIOS = [0.35, 1.7, 10.0]
const FACTORS = [0.03, 0.06, 0.10, 0.20, 0.35, 0.60, 1., 1.7, 3., 5., 10., 20., 40.]
csv(io, row) = println(io, join(row, ','))
number(s) = parse(Float64, s)
folder(model, w) = joinpath(ROOT, "data", model, "omega_" * replace(string(w), '.'=>'p'))

function read_columns(path, cols)
    lines = readlines(path)
    idx = [findfirst(==(s), split(lines[1], ',')) for s in cols]
    a = zeros(length(lines)-1, length(idx))
    for (i,line) in enumerate(@view lines[2:end])
        a[i,:] .= number.(split(line,',')[idx])
    end
    return a
end

function reference(model, w)
    dir = folder(model, w)
    m = TOML.parsefile(joinpath(dir, "metadata.toml"))
    @assert model == m["model"] && w == number(m["omega"]) && R == m["radius"]
    @assert m["channels"][1] == "additive" && m["replicas"] == N
    xy = read_columns(joinpath(dir,"reference.csv"), ["tau","phi_can"])
    n = size(xy,1)-1
    h = (m["tau_out"]-m["tau_in"])/n
    @assert maximum(abs.(diff(xy[:,1]) .- h)) < 1e-14
    (; model,w,m,n,h,t=xy[:,1],p=xy[:,2],A=number(m["A"]),B=number(m["B"]),
       dpath=m["D_path"][1],tin=m["tau_in"],tout=m["tau_out"])
end

@inline function forcing(a,t)
    a.model == "G2" && return (1+cos(t))*(a.B+a.A*cos(2t))
    a.B+a.A*cos(t)
end
@inline function speed(a,t,p)
    f = forcing(a,t)
    (a.model == "RSJ" ? f-sin(p) : (1+f)+(f-1)*cos(p))/a.w
end
function rk4(a,p,t,h)
    k1 = speed(a,t,p)
    k2 = speed(a,t+h/2,p+h*k1/2)
    k3 = speed(a,t+h/2,p+h*k2/2)
    k4 = speed(a,t+h,p+h*k3)
    p+h*(k1+2k2+2k3+k4)/6
end

# Re-anchor to the saved high-precision periodic solution at each nearby node.
# A local RK4 interpolation avoids a long unstable shooting problem in Float64.
function periodic(a)
    orbit = read_columns(joinpath(folder(a.model,a.w),"periodic_orbit.csv"),["tau","phi_can"])
    t,p = orbit[:,1],orbit[:,2]
    wind = a.m["winding"]
    @assert abs(p[end]-p[1]-2pi*wind)<1e-12
    function phase(x)
        before = x<a.tin
        u = before ? x+2pi : x
        j = clamp(round(Int, (u-t[1])/(t[2]-t[1]))+1, 1, length(t))
        dt = (u-t[j])/8
        q = p[j]
        for k in 0:7
            q = rk4(a,q,t[j]+k*dt,dt)
        end
        q - (before ? 2pi*wind : 0.)
    end
    phase
end

# V(t) = Var(linearized error)/D. Integrate up to the entrance only.
function incoming(a, phase, n)
    dt = (a.tin-T0)/n
    slope(t) = (1-forcing(a,t))*sin(phase(t))
    rhs(k,v) = 2*(1+k*v)/a.w
    v = 0.
    k = slope(T0)
    p = phase(T0)
    for i in 1:n
        t = T0+(i-1)*dt
        km,ke = slope(t+dt/2),slope(t+dt)
        v1 = rhs(k,v)
        v2 = rhs(km,v+dt*v1/2)
        v3 = rhs(km,v+dt*v2/2)
        v4 = rhs(ke,v+dt*v3)
        v += dt*(v1+2v2+2v3+v4)/6
        k = ke
        p = rk4(a,p,t,dt)  # Independent forward check, without re-anchoring.
    end
    v,abs(p-first(a.p))
end

function parameters(a, phase)
    m = a.m
    fold = acos(-a.B/a.A)
    @assert T0 < -fold < fold < a.tin < a.tout < pi
    @assert (1-forcing(a,T0))*sin(phase(T0)) < 0
    @assert a.tin-T0 == 4*(a.tout-a.tin)
    v0,e0 = incoming(a,phase,4a.n)
    v1,e1 = incoming(a,phase,8a.n)
    lin,e2 = incoming(a,phase,16a.n)
    @assert abs(v0/lin-1)<1e-7 && abs(v1/lin-1)<1e-8
    ref_error = maximum(abs.(phase.(a.t).-a.p))
    @assert ref_error < 1.e-11
    lout,kout = m["L_out"][1],m["K_out"]
    rho = lout/(lin+lout)
    @assert isapprox(a.dpath,R^2*exp(-2kout/a.w)/lout,rtol=1.e-12)
    # The archived lower slope includes an allowance for variation between samples.
    # On I, |f_phi_phi| <= 1-B-A cos(tout), throughout the entire tube.
    kstar = m["minimum_kappa_after_sampling_bound"]
    cf = (1-forcing(a,a.tout))/2
    delta = R*exp(-kout/a.w)/(1+cf*R/kstar)
    @assert kstar>0 && delta>0
    (;rho,lin,lout,kout,fold,kstar,cf,delta,ref_error,errors=[e0,e1,e2],
       lin_relative_change=abs(v1/lin-1))
end
margin(z,D) = z.delta-sqrt(2D*z.lout*log(2/EPS))

# The exact nonlinear deviation drift is
# f(phi+x)-f(phi) = 2 sin(x/2) [kappa cos(x/2) + f_phi_phi sin(x/2)].
# This keeps tiny errors resolved even on a large lift.
function grid(a,t,p)
    b = a.model=="RSJ" ? zeros(length(t)) : forcing.(Ref(a),t).-1
    c = a.model=="RSJ" ? -1. : 0.
    k = -b.*sin.(p) .+ c.*cos.(p)
    d2 = -b.*cos.(p) .- c.*sin.(p)
    (;t,p,k,d2,dt=diff(t)./a.w)
end
@inline function drift(g,i,x)
    s,c = sincos(x/2)
    @inbounds 2s*(g.k[i]*c+g.d2[i]*s)
end
@inline function heun(g,i,j,x,dt,kick)
    f = drift(g,i,x)
    y = x+dt*f+kick
    x+(dt*(f+drift(g,j,y))+kick+kick)/2
end
@inline firstexit(e,t,x) = isnan(e) && abs(x)>=R ? t : e

function production_grid(a,phase)
    pre = collect(range(T0,a.tin,length=4a.n+1))[1:end-1]
    post = collect(range(a.tout,2pi,length=1+ceil(Int,(2pi-a.tout)/a.h)))[2:end]
    t = vcat(pre,a.t,post)
    p = vcat(phase.(pre),a.p,phase.(post))
    grid(a,t,p),length(pre)+1,length(pre)+1+a.n
end

function pair!(paths,g,enter,leave,D,rep,post_seed,save)
    pre_rng = Xoshiro(PRE_SEED+rep-1)
    rng = Xoshiro(post_seed+rep-1)
    # Match the original three-channel stream, including its initial zero-variance draw.
    randn(rng)
    amp = sqrt(2.)*sqrt(D)
    x,y = 0.,0.
    for i in 1:enter-1
        dt = g.dt[i]
        y = heun(g,i,i+1,y,dt,amp*(sqrt(dt)*randn(pre_rng)))
        save && (paths[i+1,rep+3]=y)
    end
    xin = y
    ex,ey = NaN,firstexit(NaN,g.t[enter],xin)
    for i in enter:(save ? length(g.dt) : leave-1)
        dt = g.dt[i]
        kick = amp*(sqrt(dt)*randn(rng))
        randn(rng); randn(rng)  # inactive cosine and sine channels
        x = heun(g,i,i+1,x,dt,kick)
        y = heun(g,i,i+1,y,dt,kick)
        if i<leave
            ex = firstexit(ex,g.t[i+1],x)
            ey = firstexit(ey,g.t[i+1],y)
        end
        if save
            paths[i+1,rep] = x
            paths[i+1,rep+3] = y
        end
    end
    isfinite(x) && isfinite(y) && isfinite(xin) || error("Nonfinite trajectory")
    xin,ex,ey
end

function scan(a,z,phase)
    g,enter,leave = production_grid(a,phase)
    paths = zeros(length(g.t),6)
    lift = TOML.parsefile(joinpath(ROOT,"trajectories",a.model,"metadata.toml"))["lift_subtracted_from_local_reference"]
    original = readlines(joinpath(folder(a.model,a.w),"summary.csv"))
    head = split(original[1],',')
    field(row,name) = split(row,',')[findfirst(==(name),head)]
    orig = filter(row->field(row,"channel")=="additive", original[2:end])
    post_seed = only(unique(parse(Int,field(row,"seed")) for row in orig))
    counts = Dict(number(field(row,"ratio"))=>parse(Int,field(row,"survived")) for row in orig)
    ratios = sort(unique(vcat(collect(keys(counts)),z.rho.*FACTORS,[0.05,0.07])))
    minb = minimum(filter(>(0),[margin(z,u*a.dpath) for u in ratios]))
    @assert maximum(z.errors)<minb/1000
    open(joinpath(OUT,"samples.csv"),"w") do raw
        println(raw,"ratio,replica,X_in,local_exit,global_exit")
        open(joinpath(OUT,"summary.csv"),"w") do out
            println(out,"ratio,D,nreplicas,k_local,k_global,k_in,b")
            for u in ratios
                D = u*a.dpath
                b = margin(z,D)
                xin,ex,ey = zeros(N),zeros(N),zeros(N)
                Threads.@threads for j in 1:N
                    xin[j],ex[j],ey[j] = pair!(paths,g,enter,leave,D,j,post_seed,u==z.rho && j in PAIRS)
                end
                kl,kg = count(isnan,ex),count(isnan,ey)
                ki = b>0 ? count(x->abs(x)<=b,xin) : -1
                haskey(counts,u) && @assert kl == counts[u]
                for j in 1:N
                    csv(raw,(u,j,xin[j],ex[j],ey[j]))
                end
                csv(out,(u,D,N,kl,kg,ki,b))
                println("ratio=$u   entry=$kl   continuous=$kg   margin=$ki"); flush(stdout)
            end
        end
    end
    open(joinpath(OUT,"paths.csv"),"w") do io
        println(io,"tau,reference,local_1,local_2,local_3,global_1,global_2,global_3")
        for i in eachindex(g.t)
            csv(io,(g.t[i],g.p[i]-lift,paths[i,:]...))
        end
    end
    data = Dict("A"=>a.m["A"],"B"=>a.m["B"],"omega"=>a.w,"radius"=>R,
        "tau0"=>T0,"tau_in"=>a.tin,"tau_out"=>a.tout,"K_out"=>z.kout,
        "L_out"=>z.lout,"L_in"=>z.lin,"D_path"=>a.dpath,"rho"=>z.rho,
        "D_global"=>a.dpath*z.rho,"kappa_star"=>z.kstar,"C_f"=>z.cf,
        "epsilon"=>EPS,"delta"=>z.delta,"fold"=>z.fold,"h"=>a.h,
        "entry_reference_error"=>maximum(z.errors),"entry_errors_h_half_quarter"=>z.errors,
        "reference_interpolation_error"=>z.ref_error,"min_positive_margin"=>minb,
        "L_in_relative_change"=>z.lin_relative_change,"lift_subtracted"=>lift,
        "solver"=>"Nonlinear additive stochastic Heun on the lifted deviation",
        "seed_before_entry"=>PRE_SEED,"seed_from_entry"=>post_seed,"replicas"=>N,
        "illustrative_replicas"=>collect(PAIRS),"julia_version"=>string(VERSION),
        "source_sha256"=>bytes2hex(sha256(read(@__FILE__))))
    open(io->TOML.print(io,data,sorted=true),joinpath(OUT,"metadata.toml"),"w")
end

# Make h/4 nodes, retaining all original nodes exactly. Between saved samples
# use short RK4 steps from the left node, then check against the right node.
function fine_grid(a, continuous)
    npre = continuous ? 4a.n : 0
    t = Vector{Float64}(undef,4*(npre+a.n)+1)
    p = similar(t)
    enter = 4npre+1
    if continuous
        phase = periodic(a)
        t[1:enter] .= range(T0,a.tin,length=enter)
        p[1:enter] .= phase.(t[1:enter])
    end
    maxerr = 0.
    for j in 1:a.n
        i = enter+4*(j-1)
        t[i],p[i] = a.t[j],a.p[j]
        step = (a.t[j+1]-a.t[j])/4
        for k in i:i+3
            t[k+1] = t[k]+step
            p[k+1] = rk4(a,p[k],t[k],step)
        end
        maxerr = max(maxerr,abs(p[i+4]-a.p[j+1]))
    end
    t[end],p[end] = a.t[end],a.p[end]
    @assert maxerr<1e-11 && t[enter]==a.tin && t[end]==a.tout
    grid(a,t,p),enter
end

function coupled(g,enter,D,seed)
    rng = Xoshiro(seed)
    amp = sqrt(2.)*sqrt(D)
    x,y,z = 0.,0.,0.
    sx,sy,sz,sparse = true,true,true,true
    # i=1 is the deterministic initial node (x=y=z=0). Entry and exit
    # are common nodes. All checks on the incoming arc are deliberately off.
    for i in 1:4:length(g.dt)
        dw = 0.
        for j in (i,i+2)
            v = 0.
            for k in j:j+1
                dt = g.dt[k]
                u = sqrt(dt)*randn(rng)
                v += u
                z = heun(g,k,k+1,z,dt,amp*u)
                if k+1>=enter
                    sz &= abs(z)<R
                end
            end
            y = heun(g,j,j+2,y,g.dt[j]+g.dt[j+1],amp*v)
            if j+2>=enter
                sy &= abs(y)<R
                sparse &= abs(z)<R
            end
            dw += v
        end
        dt4 = (g.dt[i]+g.dt[i+1])+(g.dt[i+2]+g.dt[i+3])
        x = heun(g,i,i+4,x,dt4,amp*dw)
        if i+4>=enter
            sx &= abs(x)<R
        end
    end
    @assert all(isfinite,(x,y,z)) && (!sz || sparse)
    (sx,sy,sz,sparse)
end

function refine(rho)
    open(joinpath(OUT,"refinement.csv"),"w") do out
        println(out,"model,protocol,omega,ratio,D,nreplicas,h,k_h,k_half,k_quarter,delta_h,delta_half,q_h,q_half,missed,halfwidth,P_h,P_half,P_quarter,seed,changed_h,changed_half,h_half,h_quarter")
        open(joinpath(OUT,"refinement_flags.csv"),"w") do flags
            println(flags,"model,protocol,omega,ratio,replica,Y_h,Y_half,Y_quarter,Y_subsample")
            case = 0
            for name in MODELS, w in OMEGAS, continuous in (false,true)
                continuous && !(name=="ThetaNeuron" && w==0.20) && continue
                a = reference(name,w)
                g,enter = fine_grid(a,continuous)
                protocol = continuous ? "continuous" : "entry"
                for ratio in (continuous ? rho.*[0.35,1.,1.7,10.] : LOCAL_RATIOS)
                    D = ratio*a.dpath
                    case += 1
                    seed = 67215000+case*10000
                    result = Vector{NTuple{4,Bool}}(undef,N)
                    Threads.@threads for j in 1:N
                        result[j] = coupled(g,enter,D,seed+j-1)
                    end
                    for j in 1:N
                        csv(flags,(name,protocol,w,ratio,j,Int.(result[j])...))
                    end
                    k1,k2,k3 = (count(r->r[j],result) for j in 1:3)
                    c1,c2 = (count(r->r[j]!=r[j+1],result) for j in 1:2)
                    missed = count(r->r[4] && !r[3],result)
                    p = k3/N
                    halfwidth = 1.96*sqrt(p*(1-p)/N+1.96^2/(4N^2))/(1+1.96^2/N)
                    csv(out,(name,protocol,w,ratio,D,N,a.h,k1,k2,k3,(k2-k1)/N,(k3-k2)/N,
                        c1/N,c2/N,missed,halfwidth,k1/N,k2/N,p,seed,c1,c2,a.h/2,a.h/4))
                    println("$name $w $protocol $ratio   $k1 / $k2 / $k3   changed=$c1,$c2   missed=$missed")
                    flush(stdout)
                end
            end
        end
    end
end

function main()
    mkpath(OUT)
    a = reference("ThetaNeuron",0.20)
    phase = periodic(a)
    params = parameters(a,phase)
    @show params
    scan(a,params,phase)
    refine(params.rho)
end
abspath(PROGRAM_FILE) == (@__FILE__) && main()
end
