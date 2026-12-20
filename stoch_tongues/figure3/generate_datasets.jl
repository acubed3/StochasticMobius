#!/usr/bin/env julia
# Figure 3: independent deterministic calibration and completed-slip ensembles.
# Standard-library only. Run: julia --threads=auto figure3/generate_datasets.jl
using Random, LinearAlgebra, Statistics, Printf, TOML, Dates, SHA

const MODEL_NAMES = ["RSJ", "ThetaNeuron", "G2"]
const ROOT = @__DIR__
const OUT_ARG = findfirst(startswith("--out="),ARGS)
const DATA = OUT_ARG===nothing ? joinpath(ROOT,"data") : abspath(split(ARGS[OUT_ARG],"=";limit=2)[2])
mkpath(DATA)

@inline function coefficients(model, A, B, tau)
    if model == 1
        return B+A*cos(tau), 0.0, -1.0, 1.0, 0.0
    end
    factor = model == 2 ? 1.0 : 1+cos(tau)
    F = factor*(B+A*cos((model == 2 ? 1 : 2)*tau))
    return 1+F, F-1, 0.0, factor, factor
end
@inline drift(phi,a,b,c) = a+b*cos(phi)+c*sin(phi)

@inline function vrhs(y, cf)
    phi,J,H,Q,K=y
    a,b,c,aB,bB=cf
    s,co=sincos(phi)
    fp=-b*s+c*co
    fpp=-b*co-c*s
    (a+b*co+c*s, fp*J, fp*H+fpp*J*J, fp*Q+aB+bB*co, 2fp*K+1)
end
@inline addscaled(a,b,h) = ntuple(j -> a[j]+h*b[j],5)

"""RK4 integrates phase, P_phi, P_phiphi, P_B and noise propagation K."""
function variations(model,A,B,omega,phi; steps=2048, trajectory=false)
    h=2pi/(omega*steps)
    y=(phi,1.0,0.0,0.0,0.0)
    orbit=trajectory ? zeros(steps+1) : Float64[]
    trajectory && (orbit[1]=phi)
    for j in 1:steps
        c0=coefficients(model,A,B,2pi*(j-1)/steps)
        cm=coefficients(model,A,B,2pi*(j-.5)/steps)
        c1=coefficients(model,A,B,2pi*j/steps)
        k1=vrhs(y,c0)
        k2=vrhs(addscaled(y,k1,h/2),cm)
        k3=vrhs(addscaled(y,k2,h/2),cm)
        k4=vrhs(addscaled(y,k3,h),c1)
        y=ntuple(k -> y[k]+h*(k1[k]+2k2[k]+2k3[k]+k4[k])/6,5)
        trajectory && (orbit[j+1]=y[1])
    end
    return y,orbit
end

@inline function mrhs(y,cf)
    a,b,c=cf[1:3]
    l11=c/2; l12=(a+b)/2; l21=(b-a)/2; l22=-c/2
    (l11*y[1]+l12*y[3], l11*y[2]+l12*y[4],
     l21*y[1]+l22*y[3], l21*y[2]+l22*y[4])
end
@inline madd(a,b,h) = ntuple(j -> a[j]+h*b[j],4)

"""Half-angle linear flow; eigenvalue coalescence independently locates folds."""
function monodromy(model,A,B,omega; steps=1024)
    h=2pi/(omega*steps); y=(1.0,0.0,0.0,1.0)
    for j in 1:steps
        c0=coefficients(model,A,B,2pi*(j-1)/steps)
        cm=coefficients(model,A,B,2pi*(j-.5)/steps)
        c1=coefficients(model,A,B,2pi*j/steps)
        k1=mrhs(y,c0); k2=mrhs(madd(y,k1,h/2),cm)
        k3=mrhs(madd(y,k2,h/2),cm); k4=mrhs(madd(y,k3,h),c1)
        y=ntuple(k -> y[k]+h*(k1[k]+2k2[k]+2k3[k]+k4[k])/6,4)
    end
    det=y[1]*y[4]-y[2]*y[3]
    disc=(y[1]+y[4])^2-4det
    return y,disc
end

function eigenphase(y,lambda)
    x,yv=y[2],lambda-y[1]
    if abs(x)+abs(yv)<1e-9
        x,yv=lambda-y[4],y[3]
    end
    return 2atan(x,yv)
end

function locked_phases(model,A,B,omega; steps=2048)
    y,disc=monodromy(model,A,B,omega;steps)
    disc>0 || error("No hyperbolic locked pair at B=$B omega=$omega")
    tr=y[1]+y[4]
    l1=(tr+sqrt(disc))/2; l2=(tr-sqrt(disc))/2
    ls,lu=abs(l1)>abs(l2) ? (l1,l2) : (l2,l1)
    return eigenphase(y,ls),eigenphase(y,lu)
end

function tongue(model,A,ell,omega; steps=2048)
    # Locate every hyperbolic interval in the displayed domain, then identify
    # the requested integer using the actual phase lift (not the matrix sign).
    Bs=collect(range(0,4;length=401))
    ds=[monodromy(model,A,B,omega;steps=256)[2] for B in Bs]
    candidates=Int[]
    for i in 2:length(Bs)-1
        if ds[i]>0 && (ds[i-1]<=0 || i==2)
            push!(candidates,i)
        end
    end
    for i in candidates
        j=i
        while j<length(Bs) && ds[j]>0
            j+=1
        end
        j==length(Bs) && ds[j]>0 && continue
        mid=(Bs[i]+Bs[j-1])/2
        ps,pu=locked_phases(model,A,mid,omega;steps)
        v,_=variations(model,A,mid,omega,ps;steps)
        winding=round(Int,(v[1]-ps)/(2pi))
        winding==ell || continue
        boundaries=Float64[]
        for bracket in [[Bs[i-1],Bs[i]],[Bs[j-1],Bs[j]]]
            lo,hi=bracket; flo=monodromy(model,A,lo,omega;steps)[2]
            for k in 1:45
                b=(lo+hi)/2; f=monodromy(model,A,b,omega;steps)[2]
                if sign(f)==sign(flo)
                    lo=b; flo=f
                else
                    hi=b
                end
            end
            push!(boundaries,(lo+hi)/2)
        end
        return boundaries
    end
    error("Requested ell=$ell model=$model omega=$omega has no finite tongue in B=[0,4]")
end

function edge_calibration(model,A,ell,omega,Bleft; steps=4096)
    y,_=monodromy(model,A,Bleft,omega;steps)
    phic=eigenphase(y,(y[1]+y[4])/2)
    # Newton solve F=P(phi)-phi-2pi ell=0 and J-1=0, removing
    # monodromy-discretization differences in the phase coordinate.
    B=Bleft
    for iteration in 1:12
        v,_=variations(model,A,B,omega,phic;steps)
        f=v[1]-phic-2pi*ell; g=v[2]-1
        maximum(abs.([f,g]))<1e-11 && break
        epsB=1e-5
        vp,_=variations(model,A,B+epsB,omega,phic;steps)
        vm,_=variations(model,A,B-epsB,omega,phic;steps)
        JB=(vp[2]-vm[2])/(2epsB)
        det=v[4]*v[3]-(v[2]-1)*JB
        B+=(-v[3]*f+(v[2]-1)*g)/det
        phic+=(JB*f-v[4]*g)/det
    end
    v,_=variations(model,A,B,omega,phic;steps)
    reflection=v[3]>0 ? -1.0 : 1.0
    c1=reflection*v[4]; c2=-reflection*v[3]/2
    c1>0 && c2>0 || error("Wrong regular edge orientation")
    return (B=B,phi=phic,c1=c1,c2=c2,K=v[5],kappa=omega*v[5],reflection=reflection,
            residual=max(abs(v[1]-phic-2pi*ell),abs(v[2]-1)))
end

function theory(model,A,ell,omega,B,D,edge)
    delta=B-edge.B
    xnf=sqrt(edge.c1*delta/edge.c2)
    err=0.0
    for x in xnf.*[-1.5,-1.0,-.5,0,.5,1.,1.5]
        phi=edge.phi+edge.reflection*x
        v,_=variations(model,A,B,omega,phi)
        exact=edge.reflection*(v[1]-phi-2pi*ell)
        expected=edge.c1*delta-edge.c2*x*x
        err=max(err,abs(exact-expected)/(edge.c1*delta+edge.c2*x*x))
    end
    barrier=4*(edge.c1*delta)^1.5/(3sqrt(edge.c2))
    ratio=barrier/(D*edge.K)
    # Conservative screened asymptotics, computed without noisy outcomes.
    # The action-error proxy also excludes a large exponent times map error.
    valid=err<=.1 && ratio>=5 && ratio*err<=.25 && xnf<=.5
    prediction=valid ? sqrt(edge.c1*edge.c2*delta)/pi*exp(-ratio) : NaN
    return prediction,err,barrier,ratio,valid
end

"""Return stable orbit at every SDE endpoint and a core inside both separators."""
function reference(model,A,B,omega,ell,steps,core_fraction)
    ps,pu=locked_phases(model,A,B,omega;steps=max(4096,steps))
    vs,os=variations(model,A,B,omega,ps;steps,trajectory=true)
    vu,ou=variations(model,A,B,omega,pu;steps,trajectory=true)
    # Refine roots at this integration grid, so the reference closes exactly.
    for k in 1:6
        fs=vs[1]-ps-2pi*ell; fu=vu[1]-pu-2pi*ell
        max(abs(fs),abs(fu))<1e-10 && break
        ps-=fs/(vs[2]-1); pu-=fu/(vu[2]-1)
        vs,os=variations(model,A,B,omega,ps;steps,trajectory=true)
        vu,ou=variations(model,A,B,omega,pu;steps,trajectory=true)
    end
    gap=mod.(os.-ou,2pi)
    min_gap=min(minimum(gap),minimum(2pi.-gap))
    radius=min(.25,core_fraction*min_gap)
    closure=abs(os[end]-os[1]-2pi*ell)
    closure<1e-8 || error("Locked reference did not close")
    0<vs[2]<1 && vu[2]>1 || error("Incorrect stable/unstable reference")
    return os,radius,min_gap,closure,vs[2]
end

"""Endpoint-segment core entry, equivalent to scaling/CommitmentDetector.

The relative lift q=phi-phi_s(t) removes all deterministic rotations. The lift
index changes only upon arrival at the adjacent attracting core, not at a
separator. Index persists through burn-in; counts begin after burn-in.
"""
function replica(model,A,B,omega,D,ell,periods,burnin,steps,seed,os,radius)
    rng=Xoshiro(seed); h=2pi/(omega*steps); sigma=sqrt(2D*h)
    aa=zeros(steps+1); bb=similar(aa); cc=similar(aa)
    for j in 1:steps+1
        cf=coefficients(model,A,B,2pi*(j-1)/steps)
        aa[j],bb[j],cc[j]=cf[1:3]
    end
    phi=os[1]; index=0; plus=0; minus=0; previous=0.0
    for n in 1:burnin+periods
        for j in 1:steps
            # Additive-noise stochastic Heun, same physical-time sqrt(2D).
            dW=sigma*randn(rng)
            f=drift(phi,aa[j],bb[j],cc[j])
            pred=phi+h*f+dW
            phi+=h*(f+drift(pred,aa[j+1],bb[j+1],cc[j+1]))/2+dW
            q=phi-os[j+1]
            abs(q-previous)<pi || error("Underresolved phase increment")
            if q>previous
                entry=2pi*(index+1)-radius
                if previous<=entry<=q
                    index+=1
                    n>burnin && (plus+=1)
                end
            elseif q<previous
                entry=2pi*(index-1)+radius
                if q<=entry<=previous
                    index-=1
                    n>burnin && (minus+=1)
                end
            end
            previous=q
        end
        # Keep the numerical lift near zero without changing relative q/index.
        phi-=2pi*ell
    end
    return plus,minus
end

function writecsv(path,header,rows)
    open(path,"w") do io
        println(io,join(header,","))
        for row in rows
            println(io,join(row,","))
        end
    end
end

function main()
    pilot="--pilot" in ARGS
    !pilot && any(isfile(joinpath(DATA,name)) for name in
        ["SIMULATION_COMPLETE.txt","COMPLETED.json","replica_counts.csv","summary_raw.csv"]) &&
        error("Outputs already exist; choose a fresh --out=PATH for a reproducible rerun")
    models=collect(1:3); As=[1.,1.,1.]; ells=[1,2,2]
    # .4 was piloted: theta ell=2 is not a finite tongue in B=[0,4].
    # Retain the same common continuation domain for all three rows.
    frequencies=[.6,.8,1.0]
    calibrations=[]
    for model in models,omega in frequencies
        try
            bounds=tongue(model,As[model],ells[model],omega)
            edge=edge_calibration(model,As[model],ells[model],omega,bounds[1])
            println("CALIBRATION ",MODEL_NAMES[model]," omega=",omega," B=",bounds," c1,c2,K=",[edge.c1,edge.c2,edge.K]); flush(stdout)
            push!(calibrations,[model,omega,bounds,edge])
        catch ex
            println("CALIBRATION_FAILED ",MODEL_NAMES[model]," omega=",omega," ",sprint(showerror,ex)); flush(stdout)
        end
    end
    calheader=["model","A","omega","ell","B_left","B_right","phi_edge","c1","c2","K","kappa","edge_residual"]
    calrows=[]
    for cal in calibrations
        model,omega,bounds,edge=cal
        push!(calrows,[MODEL_NAMES[model],As[model],omega,ells[model],edge.B,bounds[2],edge.phi,edge.c1,edge.c2,edge.K,edge.kappa,edge.residual])
    end
    writecsv(joinpath(DATA,pilot ? "calibration_pilot.csv" : "calibration.csv"),calheader,calrows)
    pilot && return
    length(calibrations)==length(models)*length(frequencies) ||
        error("Incomplete requested frequency continuation; inspect pilot calibration before simulation")
    source_bytes=read(@__FILE__)
    write(joinpath(DATA,"generator_snapshot.jl"),source_bytes)
    source_hash=bytes2hex(sha256(source_bytes))
    mkpath(joinpath(DATA,"checkpoints"))
    periods=1000; replicas=16; burnin=100; dt=.01; u0=.15
    Ds=[.05,.1,.2]; fractions=[.02,.04,.07,.10,.15,.22,.30,.42]
    jobs=[]
    for cal in calibrations
        model,omega,bounds,edge=cal
        if omega==1.0
            for D in Ds,u in fractions
                B=edge.B+u*(bounds[2]-edge.B)
                push!(jobs,["activity",model,omega,bounds,edge,D,B,dt,burnin,.2])
            end
        end
        B=edge.B+u0*(bounds[2]-edge.B)
        # omega=1 inset reuses exactly the activity observation; avoid double
        # counting this estimate as independent exposure.
        omega!=1.0 && push!(jobs,["frequency",model,omega,bounds,edge,Ds[1],B,dt,burnin,.2])
        if omega==1.0
            B=edge.B+u0*(bounds[2]-edge.B)
            push!(jobs,["half_step",model,omega,bounds,edge,.1,B,dt/2,burnin,.2])
            push!(jobs,["small_core",model,omega,bounds,edge,.1,B,dt,burnin,.1])
            push!(jobs,["long_burnin",model,omega,bounds,edge,.1,B,dt,2burnin,.2])
        elseif omega==minimum(frequencies)
            push!(jobs,["frequency_half_step",model,omega,bounds,edge,Ds[1],B,dt/2,burnin,.2])
        end
    end
    rawheader=["kind","model","A","omega","D","B","ell","replica","seed","count_plus","count_minus","exposure_periods","burnin_periods","dt","core_radius","min_basin_gap","closure_error","stable_multiplier"]
    allraw=Vector{Vector{Any}}(undef,length(jobs)*replicas)
    results=Vector{Vector{Any}}(undef,length(jobs))
    counter=Threads.Atomic{Int}(0)
    Threads.@threads for i in eachindex(jobs)
        kind,model,omega,bounds,edge,D,B,requested_dt,burn,core_fraction=jobs[i]
        steps=ceil(Int,2pi/(omega*requested_dt))
        actual_dt=2pi/(omega*steps)
        os,radius,gap,closure,mult=reference(model,As[model],B,omega,ells[model],steps,core_fraction)
        counts=zeros(Int,replicas,2)
        for rep in 1:replicas
            seed=2026100200+10000i+rep
            cp,cm=replica(model,As[model],B,omega,D,ells[model],periods,burn,steps,seed,os,radius)
            counts[rep,:]=[cp,cm]
            allraw[(i-1)*replicas+rep]=Any[kind,MODEL_NAMES[model],As[model],omega,D,B,ells[model],rep,seed,cp,cm,periods,burn,actual_dt,radius,gap,closure,mult]
        end
        cp=sum(counts[:,1]); cm=sum(counts[:,2]); E=periods*replicas
        prediction,err,barrier,ratio,valid=theory(model,As[model],ells[model],omega,B,D,edge)
        # Poisson-model intervals are filled by finalize_data.py (no fit).
        results[i]=Any[kind,MODEL_NAMES[model],As[model],omega,D,B,ells[model],edge.B,bounds[2],cp,cm,E,(cp+cm)/E,prediction,err,barrier,ratio,valid,radius,gap,actual_dt,burn,replicas,periods]
        writecsv(joinpath(DATA,"checkpoints",@sprintf("job_%04d.csv",i)),rawheader,
                 allraw[(i-1)*replicas+1:i*replicas])
        done=Threads.atomic_add!(counter,1)+1
        println("COMPLETE ",done,"/",length(jobs)," ",kind," ",MODEL_NAMES[model]," omega=",omega," D=",D," B=",round(B;digits=5)," counts=",cp+cm);flush(stdout)
    end
    writecsv(joinpath(DATA,"replica_counts.csv"),rawheader,allraw)
    header=["kind","model","A","omega","D","B","ell","B_left","B_right","count_plus","count_minus","exposure_periods","gamma","prediction","normal_form_error","barrier","barrier_over_diffusion","theory_valid","core_radius","min_basin_gap","dt","burnin_periods","M","N_sim"]
    writecsv(joinpath(DATA,"summary_raw.csv"),header,results)
    config=Dict("created_utc"=>string(now(UTC)),"A"=>As,"ell"=>ells,"models"=>MODEL_NAMES,"D"=>Ds,"noise_channels"=>[1.,0.,0.],"omega0"=>1.,"D0"=>Ds[1],"u0"=>u0,"frequencies"=>frequencies,"cut_fractions"=>fractions,"M"=>replicas,"N_sim"=>periods,"burnin_periods"=>burnin,"requested_dt"=>dt,"N_obs"=>10,"alpha"=>.1,"gamma_tolerance"=>-log1p(-.1)/10,"core_fraction"=>.2,"core_radius_cap"=>.25,"seed_formula"=>"2026100200 + 10000*job_index + replica_index","scheme"=>"additive stochastic Heun; deterministic RK4","theory_rule"=>"normal_form_error<=.1; barrier/(D*K)>=5; error*barrier/(D*K)<=.25; xnf<=.5","confidence"=>"Poisson-model 95% two-sided intervals for positive counts; one-sided 95% zero-count upper limits")
    config["generator_sha256"]=source_hash
    open(joinpath(DATA,"protocol.toml"),"w") do io
        TOML.print(io,config;sorted=true)
    end
    write(joinpath(DATA,"SIMULATION_COMPLETE.txt"),"Completed all $(length(jobs)) ensemble jobs and $(length(allraw)) replica observations.\n")
end

abspath(PROGRAM_FILE)==(@__FILE__) && main()
