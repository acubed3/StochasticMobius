module MobiusCanards

# dphi = f(phi,tau)*dt + sqrt(2D)*dW_t, tau=omega*t.
# RSJ: f=B+A*cos(tau)-sin(phi).
# ThetaNeuron: f=1-cos(phi)+(1+cos(phi))*(B+A*cos(tau)).
# G2: replace the theta-neuron input by (1+cos(tau))*(B+A*cos(2*tau)).
# Additive phase noise has identical Ito and Stratonovich interpretations.
# Dependencies: DifferentialEquations, SciMLBase, ProgressMeter.
# WKB mode factors are explicit in the default periodic-canard construction.
# This companion is independent of the parameter-sweep module.

using DifferentialEquations
using SciMLBase: successful_retcode
using Random: Xoshiro, randn
using DelimitedFiles: writedlm
import ProgressMeter

export Model, turning_points, find_canard, canard_orbit, locate_canard_parameter, orbit_phase,
       slow_branches, tube_prediction, noise_ensemble, save_trajectory,
       wkb_monodromy, wkb_action, wkb_budget, wkb_noise_prediction

_big(x::AbstractString) = parse(BigFloat, x)
_big(x::Real) = BigFloat(x)
_period() = 2 * BigFloat(pi)

"""Fixed model coefficients; decimal strings retain all input digits.
Supported models are RSJ, ThetaNeuron, and the workspace G2 equation.
Only omega is a free runtime control; constructing another Model changes the preset.
"""
struct Model
    kind::Symbol
    A::String
    B::String
    function Model(kind, A, B)
        key = lowercase(replace(string(kind), "_"=>"", "-"=>""))
        name = key == "rsj" ? :rsj : key in ("theta", "thetaneuron") ? :theta :
               key == "g2" ? :g2 : throw(ArgumentError("Unknown model: $kind"))
        new(name,string(A),string(B))
    end
end

_parameters(m::Model) = (; kind=m.kind,A=_big(m.A),B=_big(m.B))
_parameters(m::NamedTuple) = m

function _forcing(m,tau)
    h = m.B+m.A*cos(tau)
    m.kind == :g2 && return (1+cos(tau))*(m.B+m.A*cos(2*tau))
    return h
end
function _forcing_derivative(m,tau)
    m.kind == :g2 && return -sin(tau)*(m.B+m.A*cos(2*tau))-2*m.A*(1+cos(tau))*sin(2*tau)
    return -m.A*sin(tau)
end
function _coefficients(m,tau)
    h = _forcing(m,tau)
    return m.kind == :rsj ? (h,zero(h),-one(h)) : (1+h,h-1,zero(h))
end
function _discriminant(m,tau)
    h = _forcing(m,tau)
    return m.kind == :rsj ? 1-h*h : -4*h
end
function _drift(m,phi,tau)
    a,b,c = _coefficients(m,tau)
    s,co = sincos(phi)
    return a+b*co+c*s
end
function _slope(m,phi,tau)
    _,b,c = _coefficients(m,tau)
    s,co = sincos(phi)
    return -b*s+c*co
end
function _critical(m,tau)
    h = _forcing(m,tau)
    if m.kind == :rsj
        p = asin(clamp(h,-one(h),one(h)))
        return p,oftype(h,pi)-p
    end
    p = 2*atan(sqrt(max(zero(h),-h)))
    return -p,p
end
function _repelling_seed(m,tau,omega)
    _,leading = _critical(m,tau)
    h,dh = _forcing(m,tau),_forcing_derivative(m,tau)
    correction = m.kind == :rsj ? -omega*dh/(1-h*h) :
        omega*dh/(2*h*(1-h))
    return leading,leading+correction
end

"""Real discriminant zeros on one period, including their degeneracy.
The G2 zero at pi is double (or higher when B=-A), not a simple fold.
"""
function turning_points(model::Model; tau0=0)
    setprecision(BigFloat,256) do
        m = _parameters(model)
        points = _turning_points(m)
        t0,T = _big(tau0),_period()
        return [(; tau=p.tau+ceil((t0-p.tau)/T)*T,simple=p.simple) for p in points]
    end
end
function _turning_points(m)
    T = _period()
    points = NamedTuple[]
    if m.kind == :rsj
        if m.A != 0
            for level in (-one(m.A),one(m.A))
                z=(level-m.B)/m.A
                if abs(z)<=1
                    theta=acos(z)
                    for t in unique([mod(theta,T),mod(T-theta,T)])
                        push!(points,(;tau=t,simple=abs(z)<1))
                    end
                end
            end
        end
    elseif m.A != 0 && abs(m.B/m.A)<=1
        z=-m.B/m.A
        theta=acos(z)
        frequency=m.kind==:g2 ? 2 : 1
        for j in 0:frequency-1, root in (theta,T-theta)
            t=mod((root+j*T)/frequency,T)
            any(p->p.tau==t,points) || push!(points,(;tau=t,simple=abs(z)<1))
        end
    end
    if m.kind==:g2
        p=BigFloat(pi)
        filter!(x->x.tau!=p,points)
        push!(points,(;tau=p,simple=false))
    end
    sort!(points;by=x->x.tau)
    return points
end

function _settings(model, omega, digits, precision_bits)
    digits >= 16 || throw(ArgumentError("digits must be at least 16"))
    precision_bits >= ceil(Int, (digits + 20)*log2(10)) ||
        throw(ArgumentError("precision_bits must leave at least 20 guard decimal digits beyond digits"))
    m, om = _parameters(model), _big(omega)
    all(isfinite, (m.A,m.B,om)) && om > 0 ||
        throw(ArgumentError("A, B must be finite and omega positive"))
    return m, om, BigFloat(10)^(-digits)
end

function _checked_solve(prob, tol; dense=false)
    sol = solve(prob, Vern9(); abstol=tol, reltol=tol,
                dtmax=abs(prob.tspan[2]-prob.tspan[1])/100,
                dense=dense, save_everystep=dense,
                save_start=true, save_end=true, maxiters=10^7)
    successful_retcode(sol) && sol.t[end] == prob.tspan[2] ||
        error("Deterministic integration failed: $(sol.retcode)")
    all(isfinite, sol.u[end]) || error("Nonfinite deterministic solution")
    return sol
end

# For f=a+b*cos(phi)+c*sin(phi), v has direction (cos(phi/2),sin(phi/2))
# and omega*v'=[-c -(a-b); a+b c]*v/2. This pole-free traceless lift has det(M)=1.
function _lift!(du, u, p, tau)
    m, omega = p
    a,b,c = _coefficients(m,tau)
    scale = inv(2*omega)
    du[1] = (-c*u[1]-(a-b)*u[2])*scale
    du[2] = ((a+b)*u[1]+c*u[2])*scale
    du[3] = (-c*u[3]-(a-b)*u[4])*scale
    du[4] = ((a+b)*u[3]+c*u[4])*scale
    return nothing
end

function _monodromy(m, omega, tau0, tol)
    u0 = BigFloat[1,0,0,1]  # Column-major 2 x 2 matrix.
    sol = _checked_solve(ODEProblem(_lift!, u0, (tau0,tau0+_period()),
                                   (m,omega)), tol)
    m11,m21,m12,m22 = sol.u[end]
    determinant = m11*m22-m12*m21
    defect = abs(determinant-1)
    determinant > 0 && defect < BigFloat("1e-10") ||
        error("Monodromy determinant is unresolved (defect=$defect). Increase digits and precision_bits.")
    # Remove the small numerical common scale, after checking its defect.
    scale = sqrt(determinant)
    M = [m11 m12; m21 m22] / scale
    return (; M, halftrace=(M[1,1]+M[2,2])/2, determinant_error=defect)
end

# Eigenvectors of the traceless lift, with determinant-one WKB
# normalization. Columns are the attracting and repelling slow sheets.
function _wkb_frame(m, tau)
    h = _forcing(m,tau)
    if m.kind == :rsj
        kappa = sqrt(1-h*h)
        s,c = sincos(asin(h)/2)
        return [c s; s c]/sqrt(kappa)
    end
    r = sqrt(-h)
    return [one(r) one(r); -r r]/sqrt(2*r)
end

# Exact interaction equation after factoring out the leading WKB modes:
# v(tau) = E(tau) diag(exp(K/2omega),exp(-K/2omega)) C(tau) E(entry)^(-1) v(entry),
# where K'=kappa and C starts at the identity on each regular segment.
function _wkb_connection!(du, u, p, tau)
    m, omega, corrections = p
    h,dh = _forcing(m,tau),_forcing_derivative(m,tau)
    kappa2 = _discriminant(m,tau)
    du[5] = sqrt(kappa2)
    if corrections
        # E^-1 E' has identical off-diagonal entries g in these frames.
        g = m.kind == :rsj ? dh/(2*kappa2) : -dh/(4*h)
        positive = exp(u[5]/omega)
        negative = inv(positive)
        du[1] = -g*negative*u[2]
        du[2] = -g*positive*u[1]
        du[3] = -g*negative*u[4]
        du[4] = -g*positive*u[3]
    else
        du[1] = du[2] = du[3] = du[4] = zero(u[1])
    end
    return nothing
end

# Boundaries of regular hyperbolic regions; roots are located analytically,
# so narrow arcs do not disappear through coarse sampling.
function _wkb_partition(m, tau0, kappa_cut)
    period = _period()
    tau1 = tau0+period
    endpoints = BigFloat[tau0,tau1]
    # Analytic extrema partition the forcing into monotone pieces. Bisection
    # then resolves even very narrow regular arcs without a sampling mask.
    extrema = BigFloat[0,BigFloat(pi),period]
    if m.kind == :g2 && m.A != 0
        # F(x)=(1+x)*(B-A+2A*x^2), x=cos(tau).
        z = 40*m.A*m.A-24*m.A*m.B
        if z >= 0
            for x in ((-4*m.A+sqrt(z))/(12*m.A),(-4*m.A-sqrt(z))/(12*m.A))
                if -1 < x < 1
                    theta=acos(x)
                    append!(extrema,[theta,period-theta])
                end
            end
        end
    end
    sort!(unique!(extrema))
    levels = m.kind == :rsj ? [-sqrt(1-kappa_cut*kappa_cut),sqrt(1-kappa_cut*kappa_cut)] :
        [-kappa_cut*kappa_cut/4]
    roots = BigFloat[]
    for level in levels, j in 1:length(extrema)-1
        lo,hi=extrema[j],extrema[j+1]
        fl,fr=_forcing(m,lo)-level,_forcing(m,hi)-level
        fl==0 && push!(roots,lo)
        fr==0 && push!(roots,hi)
        sign(fl)==sign(fr) && continue
        for _ in 1:precision(BigFloat)+4
            mid=(lo+hi)/2
            (mid==lo || mid==hi) && break
            fm=_forcing(m,mid)-level
            if sign(fm)==sign(fl)
                lo=mid; fl=fm
            else
                hi=mid
            end
        end
        push!(roots,(lo+hi)/2)
    end
    for root in roots
        shift=floor(BigInt,(tau0-root)/period)
        for j in 0:2
            candidate=root+(shift+j)*period
            tau0 < candidate < tau1 && push!(endpoints,candidate)
        end
    end
    return sort!(unique!(endpoints))
end

function _wkb_monodromy(m, omega, tau0, tol;
                         kappa_cut=0.25, max_segment_action=1.5,
                         connection_corrections::Bool=true)
    cut = _big(kappa_cut)
    cap = _big(max_segment_action)
    isfinite(cut) && 0 < cut < 1 && isfinite(cap) && cap > 0 ||
        throw(ArgumentError("Need 0 < kappa_cut < 1 and positive max_segment_action"))
    endpoints = _wkb_partition(m,tau0,cut)
    M = BigFloat[1 0; 0 1]
    segments = NamedTuple[]
    total_growth_action = zero(omega)
    maxkappa = m.kind == :rsj ? one(omega) :
        2*sqrt((m.kind == :g2 ? 2 : 1)*(abs(m.B)+abs(m.A)))
    for i in 1:length(endpoints)-1
        left,right = endpoints[i],endpoints[i+1]
        regular = _discriminant(m,(left+right)/2) > cut*cut
        # A model-specific upper bound on kappa caps K/omega inside each
        # exponential interaction equation without a preliminary quadrature.
        nreal = regular ? ceil(maxkappa*(right-left)/(cap*omega)) : one(omega)
        isfinite(nreal) && nreal <= typemax(Int) ||
            throw(ArgumentError("Requested WKB segmentation exceeds integer range"))
        nsegments = max(1,Int(nreal))
        for j in 1:nsegments
            lo = left+(right-left)*(j-1)/nsegments
            hi = j == nsegments ? right : left+(right-left)*j/nsegments
            if regular
                sol = _checked_solve(ODEProblem(_wkb_connection!,
                    BigFloat[1,0,0,1,0], (lo,hi),
                    (m,omega,connection_corrections)),tol)
                u = sol.u[end]
                K = u[5]
                C = [u[1] u[3]; u[2] u[4]]
                mode = exp(K/(2*omega))
                D = [mode zero(omega); zero(omega) inv(mode)]
                entrance = _wkb_frame(m,lo)
                # det(entrance)=1 analytically; write its analytic inverse.
                entrance_inverse = [entrance[2,2] -entrance[1,2];
                                    -entrance[2,1] entrance[1,1]]
                transfer = _wkb_frame(m,hi)*D*C*entrance_inverse
                total_growth_action += K
                method = connection_corrections ? :matched_wkb : :leading_wkb
            else
                sol = _checked_solve(ODEProblem(_lift!, BigFloat[1,0,0,1],
                                               (lo,hi),(m,omega)),tol)
                u = sol.u[end]
                transfer = [u[1] u[3]; u[2] u[4]]
                K = zero(omega)
                method = :direct_fold_or_elliptic
            end
            local_determinant = transfer[1,1]*transfer[2,2]-transfer[1,2]*transfer[2,1]
            push!(segments,(; tau_in=lo, tau_out=hi, method,
                growth_action=K, mode_action=K/2,
                log_mode_amplification=K/(2*omega),
                determinant_error=abs(local_determinant-1)))
            M = transfer*M
        end
    end
    determinant = M[1,1]*M[2,2]-M[1,2]*M[2,1]
    defect = abs(determinant-1)
    determinant > 0 && defect < BigFloat("1e-10") ||
        error("WKB-matched monodromy determinant is unresolved (defect=$defect). Increase digits and precision_bits.")
    M ./= sqrt(determinant)
    return (; M, halftrace=(M[1,1]+M[2,2])/2,
        determinant_error=defect, segments, total_growth_action,
        total_mode_action=total_growth_action/2,
        action_domain=:regular_hyperbolic_segments_only,
        transfer_method=connection_corrections ? :numerically_matched_wkb : :leading_wkb_with_direct_folds,
        kappa_cut=cut, max_segment_action=cap, connection_corrections)
end

"""
    wkb_monodromy(model,omega; tau0=0, digits=26, precision_bits=192,
                   kappa_cut=0.25, max_segment_action=1.5,
                   connection_corrections=true)

Construct the one-period transfer using explicit WKB actions on regular
hyperbolic arcs and direct numerical connection through folds/elliptic arcs.
On each regular arc the growing/decaying mode factors are exp(+-K/(2omega)),
where K is the integral of sqrt(Delta), Delta=b^2+c^2-a^2. The moving
eigenbasis has determinant one and includes the leading WKB amplitude.
For RSJ, Delta=1-(B+A*cos(tau))^2; for theta/G2, Delta=-4*F(tau).

With connection_corrections=true, the interaction equation is an EXACT change
of coordinates in the linear Mobius lift: the numerically integrated corrections
retain the matching information that the leading action alone cannot supply.
The periodic eigenline can therefore be found from the returned M. This is
numerically matched WKB, not an analytic Borel-resummation calculation.

The optional false setting drops the interaction corrections on regular
segments; it is a leading-WKB diagnostic and need not locate a canard correctly.
No exactness or independence from the partition is claimed in that setting.

`segments` records individual growth and one-mode actions. `total_growth_action`
and `total_mode_action` sum ONLY regular segments with kappa >= kappa_cut;
they exclude the directly integrated fold neighborhoods and are not full
barrier/cycle actions. They must not be used as an asserted tongue width.
`max_segment_action` caps K/omega within each regular interaction solve.
BigFloat setup is serial; do not call concurrently in threads.
"""
function wkb_monodromy(model::Model, omega; tau0=0, digits::Integer=26,
                        precision_bits::Integer=192, kappa_cut=0.25,
                        max_segment_action=1.5,
                        connection_corrections::Bool=true)
    setprecision(BigFloat,precision_bits) do
        m,om,tol = _settings(model,omega,digits,precision_bits)
        t0 = _big(tau0)
        isfinite(t0) || throw(ArgumentError("tau0 must be finite"))
        return _wkb_monodromy(m,om,t0,tol;
            kappa_cut,max_segment_action,connection_corrections)
    end
end

function _phase_log!(du, u, p, tau)
    m, omega = p
    du[1] = _drift(m,u[1],tau)/omega
    du[2] = _slope(m,u[1],tau)/omega
    return nothing
end

function _eigenphase(M, lambda)
    # A perpendicular to the larger row of M-lambda*I is its null direction.
    a,b,c,d = M[1,1]-lambda, M[1,2], M[2,1], M[2,2]-lambda
    x,y = a*a+b*b >= c*c+d*d ? (-b,a) : (-d,c)
    hypot(x,y) > 0 || error("Scalar monodromy has no distinguished periodic line")
    return 2*atan(y,x)
end

_circle_distance(x,y) = abs(mod(x-y+pi, 2pi)-pi)

"""Critical branches: columns tau, attracting phase, repelling phase.
The two phase columns are NaN where the real critical curve does not exist.
Other lifts are obtained by adding 2pi*k to either phase column.
"""
function slow_branches(tau, model::Model)
    ts = Float64.(collect(tau))
    m = (; kind=model.kind,A=parse(Float64,model.A),B=parse(Float64,model.B))
    all(isfinite, ts) && all(isfinite, (m.A,m.B)) || throw(ArgumentError("Nonfinite input"))
    out = hcat(ts, fill(NaN,length(ts)), fill(NaN,length(ts)))
    for i in eachindex(ts)
        if _discriminant(m,ts[i]) >= 0
            out[i,2],out[i,3] = _critical(m,ts[i])
        end
    end
    return out
end

# Connected runs on the forcing circle, including runs across tau0.
function _legs(mask, tau, kappa)
    n = length(mask)-1              # Exclude duplicated periodic endpoint.
    h = Float64(tau[2]-tau[1])
    runs = NamedTuple[]
    any(@view mask[1:n]) || return runs
    all(@view mask[1:n]) && return runs  # No distinct folded itinerary.
    for i in 1:n
        if mask[i] && !mask[mod1(i-1,n)]
            count = 1
            while count < n && mask[mod1(i+count,n)]
                count += 1
            end
            count >= 2 || continue
            K = 0.0
            for j in 0:count-2
                K += h*(kappa[mod1(i+j,n)]+kappa[mod1(i+j+1,n)])/2
            end
            tin = Float64(tau[i])
            push!(runs, (; tau_in=tin, tau_out=tin+(count-1)*h,
                          span=(count-1)*h, K))
        end
    end
    sort!(runs; by=x -> x.span, rev=true)
    return runs
end

function _geometry(trajectory, model, shadow_tol, kappa_min)
    tau,phi = trajectory[:,1], Float64.(trajectory[:,2])
    branches = slow_branches(tau,model)
    m = (; kind=model.kind,A=parse(Float64,model.A),B=parse(Float64,model.B))
    ka = zeros(length(tau))
    attracting = falses(length(tau)); repelling = falses(length(tau))
    for i in eachindex(tau)
        if isfinite(branches[i,2])
            ka[i] = sqrt(max(0.0,_discriminant(m,Float64(tau[i]))))
            if ka[i] >= kappa_min
                slope = _slope(m,phi[i],Float64(tau[i]))
                attracting[i] = _circle_distance(phi[i],branches[i,2]) <= shadow_tol && slope < 0
                repelling[i] = _circle_distance(phi[i],branches[i,3]) <= shadow_tol && slope > 0
            end
        end
    end
    return _legs(attracting,tau,ka), _legs(repelling,tau,ka)
end

function _orbit_once(model, omega; nsamples, shadow_tol, min_span, kappa_min,
                     digits, precision_bits, branch, tau0, validation_tol,
                     kappa_cut, max_segment_action, transfer)
    setprecision(BigFloat, precision_bits) do
        m,om,tol = _settings(model,omega,digits,precision_bits)
        t0 = _big(tau0); T = _period()
        isfinite(t0) || throw(ArgumentError("tau0 must be finite"))
        # At least one simple discriminant zero is required for this finder.
        any(p->p.simple,_turning_points(m)) ||
            throw(ArgumentError("No simple real fold: this finder targets folded periodic canards"))
        mono = if transfer == :wkb
            _wkb_monodromy(m,om,t0,tol; kappa_cut,max_segment_action)
        else
            merge(_monodromy(m,om,t0,tol),
                (; segments=NamedTuple[],total_growth_action=BigFloat(NaN),
                total_mode_action=BigFloat(NaN),action_domain=:not_computed,
                transfer_method=:direct_lift,kappa_cut=_big(kappa_cut),
                max_segment_action=_big(max_segment_action),connection_corrections=true))
        end
        q = mono.halftrace
        gap = abs(q)-1
        resolution = BigFloat(10)^(-(digits÷2))
        gap > resolution || throw(ArgumentError(gap < -resolution ?
            "Elliptic return: no real fixed line for a one-period canard at these parameters" :
            "Parabolic/edge return is unresolved. Move slightly inside the tongue or increase accuracy"))
        large = q+sign(q)*sqrt(q*q-1)
        lambda = branch == :attracting ? large : inv(large)
        initial = _eigenphase(mono.M,lambda)
        # A globally repelling cycle is reconstructed backwards for stability.
        tspan = branch == :attracting ? (t0,t0+T) : (t0+T,t0)
        sol = _checked_solve(ODEProblem(_phase_log!, BigFloat[initial,0],
                                       tspan,(m,om)), tol; dense=true)
        ts = collect(range(t0,t0+T; length=nsamples))
        values = [sol(t) for t in ts]
        phases = [v[1] for v in values]
        winding = round(Int,(phases[end]-phases[1])/T)
        closure = abs(phases[end]-phases[1]-winding*T)
        logmult = values[end][2]-values[1][2]
        multiplier_error = abs(logmult+2*log(abs(lambda)))
        max(closure,multiplier_error) <= validation_tol ||
            error("Periodic-orbit checks failed. Increase digits and precision_bits; closure=$closure, multiplier error=$multiplier_error")
        trajectory = hcat(ts,phases)
        att,rep = _geometry(trajectory,model,shadow_tol,kappa_min)
        !isempty(att) && !isempty(rep) && att[1].span >= min_span && rep[1].span >= min_span ||
            throw(ArgumentError("Periodic $branch orbit found, but it fails the requested attracting/repelling shadowing criterion. Try parameters closer to an admissible tongue edge"))
        return (; trajectory, solution=sol, model, A=m.A, B=m.B, omega=om, tau0=t0,
                 winding, branch, halftrace=q, log_multiplier=logmult,
                 closure_error=closure, multiplier_error,
                 determinant_error=mono.determinant_error, wkb=mono,
                 attracting_legs=att, repelling_legs=rep, leg=rep[1],
                 digits, precision_bits, shadow_tol, kappa_min, min_span,
                 turning_points=_turning_points(m))
    end
end

"""
    canard_orbit(model, omega; branch=:attracting, nsamples=4001, ...)

Construct the periodic canard at the SPECIFIED parameters using the explicit
WKB transport factors exp(+-K/(2omega)), with exact numerical connection
corrections and fold matching. The globally matched periodic eigenline then
fixes the orbit. Thus WKB action enters the computation, not just its diagnostics.
This is numerically matched WKB; it does not analytically compute Borel sums or
infer the exponentially accurate matching prefactor from the leading action alone.
Test sustained shadowing of both real slow branches. Returns a record
containing `trajectory` (N x 2 BigFloat matrix, columns tau and UNWRAPPED phi),
the continuous orbit, its longest repelling `leg`, and numerical diagnostics.
No parameter is silently tuned. Elliptic returns, unresolved edges and orbits
without the requested itinerary raise informative errors. `branch=:repelling`
selects the other periodic line; the default selects the globally attracting one.

`shadow_tol` is circular angular distance in radians; `kappa_min` excludes
fold neighborhoods; `min_span` is a minimum contiguous duration in SLOW time
on EACH branch. This is a finite-resolution geometric criterion, not a proof
of an asymptotic WKB collar or its width. Repeat with denser sampling when
leg endpoints matter. All leg intervals are in [tau0,tau0+4pi); a leg crossing
the period cut is joined using periodicity. `leg.K` integrates the CRITICAL
repelling rate sqrt(Delta) on the detected leg. G2's double zero at pi is
not accepted as a simple fold. `transfer=:direct` selects direct lift transport
instead of explicit WKB factoring; the default is `transfer=:wkb`.

`verify=true` repeats at 8 extra decimal solver digits and 64 extra precision
bits, compares the entire sampled orbit, and returns the finer solution.
Each pass checks closure and the integrated Floquet multiplier independently.
The finer WKB transfer is also checked against an independent direct lift solve.
Digits set ODE tolerances 10^(-digits); precision_bits sets arithmetic precision.
Very small omega may need BOTH increased. Supply finely tuned parameters as
strings or BigFloat: extra arithmetic precision cannot recover rounded inputs.
BigFloat construction is serial; do not call this finder concurrently in threads.
"""
function canard_orbit(model::Model, omega; branch::Symbol=:attracting,
                      nsamples::Integer=4001, shadow_tol::Real=0.3,
                      min_span::Real=0.5, kappa_min::Real=0.2,
                      digits::Integer=26, precision_bits::Integer=192,
                      tau0=0, validation_tol::Real=1e-7, verify::Bool=true,
                      kappa_cut::Real=0.25, max_segment_action::Real=1.5,
                      transfer::Symbol=:wkb)
    branch in (:attracting,:repelling) || throw(ArgumentError("branch must be :attracting or :repelling"))
    transfer in (:wkb,:direct) || throw(ArgumentError("transfer must be :wkb or :direct"))
    nsamples >= 101 && 0 < shadow_tol < pi/2 && 0 < kappa_min < 1 &&
        0 < min_span < 2pi && isfinite(validation_tol) && validation_tol > 0 ||
        throw(ArgumentError("Invalid sampling, geometry or validation settings"))
    kwargs = (; nsamples, shadow_tol, min_span, kappa_min, branch, tau0,
              validation_tol, kappa_cut, max_segment_action, transfer)
    coarse = _orbit_once(model,omega; kwargs...,digits,precision_bits)
    if !verify
        return merge(coarse,(; refinement_error=BigFloat(NaN), direct_transfer_error=BigFloat(NaN),
                              direct_trace_error=BigFloat(NaN), verified=false))
    end
    fine = _orbit_once(model,omega; kwargs...,digits=digits+8,precision_bits=precision_bits+64)
    difference = setprecision(BigFloat,precision_bits+64) do
        T = _period()
        offset = round((fine.trajectory[1,2]-coarse.trajectory[1,2])/T)*T
        maximum(abs.(fine.trajectory[:,2].-coarse.trajectory[:,2].-offset))
    end
    coarse.winding == fine.winding && difference <= validation_tol ||
        error("Canard is not converged under accuracy refinement (difference=$difference). Increase digits and precision_bits")
    direct_error,trace_error = setprecision(BigFloat,precision_bits+64) do
        direct = _monodromy(_parameters(model),fine.omega,fine.tau0,BigFloat(10)^(-fine.digits))
        relative_matrix = maximum(abs.(fine.wkb.M.-direct.M)) / max(one(BigFloat),maximum(abs.(direct.M)))
        relative_trace = abs(fine.halftrace-direct.halftrace)/max(one(BigFloat),abs(direct.halftrace))
        relative_matrix,relative_trace
    end
    max(direct_error,trace_error) <= validation_tol ||
        error("WKB matching disagrees with independent direct transfer: matrix=$direct_error, trace=$trace_error")
    return merge(fine,(; refinement_error=difference, direct_transfer_error=direct_error,
                        direct_trace_error=trace_error, verified=true))
end

"""`find_canard(model,omega; kwargs...)` returns ONLY the N x 2 trajectory matrix.
Use `canard_orbit` for the continuous reference required by `noise_ensemble`.
"""
find_canard(model::Model,omega; kwargs...) = canard_orbit(model,omega; kwargs...).trajectory

"""
    locate_canard_parameter(model, omega, (B1,B2); target=1.05, ...)

Bisect a LOCAL bracket to |tr(M)|/2 = target > 1, just inside a tongue.
One endpoint must have |tr(M)|/2 < 1 (elliptic), the other above target.
The bracket must contain the intended single band/tongue crossing; this is
not a global edge search. Returns high-precision B, halftrace and final bracket.
Then construct `Model(model.kind,model.A,result.B)` and test its orbit.
This explicit offline preset-calibration helper is never called by the TOML
runner; changing omega never silently changes the model's A or B.
Closeness of the trace to 1 does not by itself establish a canard or WKB width.
"""
function locate_canard_parameter(model::Model, omega, B_bracket; target::Real=1.05,
                                  digits::Integer=26, precision_bits::Integer=192,
                                  trace_tol::Real=1e-8, maxiters::Integer=160,
                                  tau0=0)
    length(B_bracket) == 2 && isfinite(target) && target > 1 &&
        0 < trace_tol < (target-1)/10 && maxiters > 0 || throw(ArgumentError("Invalid local bracket or target"))
    setprecision(BigFloat,precision_bits) do
        m,om,tol = _settings(model,omega,digits,precision_bits)
        b1 = _big(B_bracket[1])
        b2 = _big(B_bracket[2]); t0 = _big(tau0)
        isfinite(b2) && b1 != b2 && isfinite(t0) || throw(ArgumentError("Invalid bracket or tau0"))
        getq(b) = abs(_wkb_monodromy((;m.kind,m.A,B=b),om,t0,tol).halftrace)
        q1,q2 = getq(b1),getq(b2)
        if q2 < 1 && q1 > target
            b1,b2 = b2,b1
            q1,q2 = q2,q1
        end
        q1 < 1 && q2 > target || throw(ArgumentError("Need one elliptic endpoint and one endpoint above target; narrow and inspect the bracket"))
        for _ in 1:maxiters
            b = (b1+b2)/2
            b != b1 && b != b2 || error("B bracket exhausted arithmetic precision")
            q = getq(b)
            if abs(q-target) <= trace_tol
                # An independent, tighter solve checks the sensitive trace.
                qr = setprecision(BigFloat,precision_bits+64) do
                    mm = _parameters(model)
                    _wkb_monodromy((;mm.kind,mm.A,B=b),_big(omega),_big(tau0),tol/BigFloat(10)^8).halftrace
                end
                abs(abs(qr)-q) <= 10*trace_tol || error("Tuned parameter is unresolved; increase digits and precision_bits")
                return (; B=b, halftrace=qr, bracket=minmax(b1,b2), target)
            elseif q < target
                b1 = b
            else
                b2 = b
            end
        end
        error("Local B search exceeded maxiters")
    end
end

function _phase(orbit,tau)
    t = _big(tau); T = _period()
    cycles = floor(Int,(t-orbit.tau0)/T)
    s = t-cycles*T
    return orbit.solution(s)[1]+cycles*T*orbit.winding
end

"""Evaluate the unwrapped deterministic reference, extended periodically in tau."""
orbit_phase(orbit,tau) = setprecision(BigFloat,orbit.precision_bits) do
    _phase(orbit,tau)
end

function _regular_hyperbolic(m,left,right)
    left < right || throw(ArgumentError("Need increasing section times"))
    all(_discriminant(m,t)>0 for t in (left,right)) ||
        throw(ArgumentError("Sections must lie strictly inside one regular hyperbolic arc"))
    T = _period()
    for p in _turning_points(m)
        t = p.tau+ceil((left-p.tau)/T)*T
        left <= t <= right && throw(ArgumentError("Sections cross a fold or degenerate turning point"))
    end
    return nothing
end

function _action!(du,u,p,tau)
    du[1] = sqrt(_discriminant(p,tau))
    return nothing
end

"""Compute a regular-arc WKB action BEFORE constructing any trajectory.
Returns `growth_action=K=int(sqrt(Delta))` and `mode_action=K/2`.
The sections must stay inside one hyperbolic arc; neither action is, by itself,
a global connection coefficient or an asserted parameter-space collar width.
"""
function wkb_action(model::Model,omega,tau_span; digits::Integer=26,precision_bits::Integer=192)
    length(tau_span) == 2 || throw(ArgumentError("tau_span must have two endpoints"))
    setprecision(BigFloat,precision_bits) do
        m,om,tol = _settings(model,omega,digits,precision_bits)
        lo,hi = _big.(tau_span)
        all(isfinite,(lo,hi)) || throw(ArgumentError("Nonfinite section times"))
        _regular_hyperbolic(m,lo,hi)
        sol = _checked_solve(ODEProblem(_action!,BigFloat[0],(lo,hi),m),tol)
        K = sol.u[end][1]
        return (; tau_in=lo,tau_out=hi,growth_action=K,mode_action=K/2,
                 projective_scale=exp(-K/om),mode_scale=exp(-K/(2*om)))
    end
end

# A finite-omega repelling reference, its leading action and its exact linear
# growth. Backward evolution stabilizes this otherwise repelling solution.
function _repelling_reference!(du,u,p,tau)
    m,omega = p
    du[1] = _drift(m,u[1],tau)/omega
    du[2] = sqrt(_discriminant(m,tau))
    du[3] = _slope(m,u[1],tau)
    return nothing
end

function _first_crossing(tau,values,level)
    i = findfirst(x -> x >= level,values)
    i === nothing && return NaN
    i == 1 && return Float64(tau[1])
    fraction = (level-values[i-1])/(values[i]-values[i-1])
    return Float64(tau[i-1]+fraction*(tau[i]-tau[i-1]))
end

function _observed_exit(orbit,reference,shift,tau,radius)
    f(t) = abs(_phase(orbit,t)-reference(t)[1]-shift)-radius
    values = [f(t) for t in tau]
    i = findfirst(x -> x >= 0,values)
    i === nothing && return NaN
    i == 1 && return Float64(tau[1])
    left,right = tau[i-1],tau[i]
    for _ in 1:70
        middle = (left+right)/2
        if f(middle) >= 0
            right = middle
        else
            left = middle
        end
    end
    return Float64((left+right)/2)
end

"""
    wkb_budget(orbit; tau_in, tau_end, tau_anchor, tau_target=tau_end,
                radius=0.15, nsamples=1501)

Compute the matched incoming canard budget and an explicit WKB exit prediction.
All sections must lie in one regular hyperbolic arc, with
tau_in < tau_target <= tau_end < tau_anchor. The reference is a finite-omega
repelling slow solution, integrated BACKWARDS from the downstream anchor with
R(anchor)=phi_r(anchor)+omega*phi_r'(anchor)/sqrt(Delta(anchor)).
A second solution with the zeroth-order
anchor estimates sensitivity to the reference convention. An additional terminal
perturbation min(0.1,omega^2) prevents a blind spot where h'(anchor)=0.
The larger discrepancy is used. This is a numerical
sensitivity check, not a rigorous bound on the slow-manifold remainder.

The global periodic matching used to construct `orbit` fixes d_in=phi_c-R.
Normalize it by the WKB scale epsilon=exp(-K(tau_target)/omega):
    c_match = d_in/epsilon,
    B_can = K(tau_target)-omega*log(abs(c_match)) = -omega*log(abs(d_in)).
The numerical matching supplies c_match; it is NOT assumed to equal one.
The chosen tau_target only normalizes c_match and cannot change B_can or the
trajectory. In particular, no universal factor-of-two collar formula is imposed.

The leading prediction solves K(tau_exit)=B_can+omega*log(radius).
Also returns the finite-omega linear prediction using int(f_phi(R,tau)) instead of K,
and the first observed nonlinear exit from |phi_c-R|<radius. NaN means no exit
within [tau_in,tau_end]. Predicted roots are linearly interpolated on this grid;
the observed root is refined by bisection. This is a tube about R, distinct from
the tube about the periodic canard used for stochastic pathwise shadowing.

Requires a verified orbit and a mismatch exceeding both reference sensitivity
and orbit-refinement discrepancy by a factor ten. At an unresolved/ideal match,
move the anchor downstream or improve precision instead of inventing a budget.
"""
function wkb_budget(orbit; tau_in, tau_end, tau_anchor, tau_target=tau_end,
                    radius::Real=0.15, nsamples::Integer=1501)
    orbit.verified || throw(ArgumentError("Compute the orbit with verify=true before extracting its budget"))
    nsamples >= 101 && isfinite(radius) && 0 < radius < pi ||
        throw(ArgumentError("Need nsamples >= 101 and 0 < radius < pi"))
    setprecision(BigFloat,orbit.precision_bits) do
        lo,hi,anchor,target = _big(tau_in),_big(tau_end),_big(tau_anchor),_big(tau_target)
        all(isfinite,(lo,hi,anchor,target)) && lo < target <= hi < anchor ||
            throw(ArgumentError("Need tau_in < tau_target <= tau_end < tau_anchor"))
        m,om = _parameters(orbit.model),orbit.omega
        _regular_hyperbolic(m,lo,anchor)
        leading,corrected = _repelling_seed(m,anchor,om)
        probe = min(BigFloat("0.1"),om*om)
        _slope(m,corrected,anchor) > 0 && _slope(m,corrected+probe,anchor) > 0 ||
            throw(ArgumentError("First-order anchor leaves the repelling branch; choose an anchor farther from its fold"))
        tol = BigFloat(10)^(-orbit.digits)
        solve_reference(phi) = _checked_solve(ODEProblem(_repelling_reference!,
            BigFloat[phi,0,0],(anchor,lo),(m,om)),tol; dense=true)
        ref = solve_reference(corrected)
        alternative = solve_reference(leading)
        perturbed = solve_reference(corrected+probe)
        T = _period()
        shift = round((_phase(orbit,lo)-ref(lo)[1])/T)*T
        alternate_shift = round((ref(lo)[1]+shift-alternative(lo)[1])/T)*T
        perturbed_shift = round((ref(lo)[1]+shift-perturbed(lo)[1])/T)*T
        initial = ref(lo)
        d0 = _phase(orbit,lo)-initial[1]-shift
        sensitivity = max(abs(initial[1]+shift-alternative(lo)[1]-alternate_shift),
                          abs(initial[1]+shift-perturbed(lo)[1]-perturbed_shift))
        numerical_floor = max(sensitivity,orbit.refinement_error)
        abs(d0) > 10*numerical_floor && d0 != 0 ||
            error("Incoming mismatch is unresolved relative to reference sensitivity/refinement. Move the anchor downstream or increase accuracy; d_in=$d0, sensitivity=$sensitivity")
        abs(d0) < radius || throw(ArgumentError("The periodic orbit is already outside the chosen repelling-reference tube at entry"))
        ts = collect(range(lo,hi;length=nsamples))
        values = [ref(t) for t in ts]
        phases = [_phase(orbit,t) for t in ts]
        reference = [v[1]+shift for v in values]
        all(_slope(m,values[i][1],ts[i]) > 0 for i in eachindex(ts)) ||
            throw(ArgumentError("The backward reference is not repelling throughout the observation interval; adjust the sections"))
        K = [v[2]-initial[2] for v in values]
        growth = [v[3]-initial[3] for v in values]
        target_action = ref(target)[2]-initial[2]
        scale = exp(-target_action/om)
        prefactor = d0/scale
        Bcan = target_action-om*log(abs(prefactor))
        level = Bcan+om*log(_big(radius))
        sensitivities = [max(abs(reference[i]-alternative(ts[i])[1]-alternate_shift),
                             abs(reference[i]-perturbed(ts[i])[1]-perturbed_shift)) for i in eachindex(ts)]
        observed = _observed_exit(orbit,ref,shift,ts,_big(radius))
        return (; model=orbit.model,A=m.A,B=m.B,omega=om,precision_bits=orbit.precision_bits,
            tau=ts, reference, orbit_phase=phases, deterministic_offset=phases.-reference,
            K, exact_growth_action=growth, d_in=d0, action_target=target_action,
            wkb_scale=scale, matched_prefactor=prefactor, canard_budget=Bcan,
            radius=Float64(radius), exit_level=level,
            predicted_exit_wkb=_first_crossing(ts,K,level),
            predicted_exit_linear=_first_crossing(ts,growth,level), observed_exit=observed,
            reference_sensitivity_entry=sensitivity, reference_sensitivity_max=maximum(sensitivities),
            reference_sensitivity=sensitivities, anchor_probe=probe, resolved=true,
            tau_in=lo,tau_end=hi,tau_anchor=anchor,tau_target=target,
            solution=ref, phase_shift=shift, initial_action=initial[2], orbit)
    end
end

function _interval(orbit,tau_span,radius; monitor_span=nothing)
    length(tau_span) == 2 || throw(ArgumentError("tau_span must have two endpoints"))
    lo,hi = Float64.(tau_span)
    all(isfinite,(lo,hi,radius)) && lo < hi && 0 < radius < pi ||
        throw(ArgumentError("Need increasing finite tau_span and 0 < radius < pi"))
    (monitor_span === nothing || length(monitor_span) == 2) ||
        throw(ArgumentError("monitor_span must have two endpoints"))
    leg = monitor_span === nothing ? orbit.leg :
          (; tau_in=Float64(monitor_span[1]),tau_out=Float64(monitor_span[2]))
    isfinite(leg.tau_in) && isfinite(leg.tau_out) && leg.tau_in < leg.tau_out ||
        throw(ArgumentError("Invalid monitor_span"))
    lo <= leg.tau_in && hi >= leg.tau_out ||
        throw(ArgumentError("tau_span must contain the whole selected repelling leg"))
    return lo,hi,(; tau_in=leg.tau_in,tau_out=leg.tau_out)
end

_logadd(x,y) = x == -Inf ? y : (y == -Inf ? x : max(x,y)+log1p(exp(-abs(x-y))))
function _logexprel(z)
    abs(z) < 1e-6 && return log1p(z/2+z*z/6+z*z*z/24)
    z > 50 && return z+log1p(-exp(-z))-log(z)
    return log(expm1(z)/z)
end

function _noise_intensities(D_values)
    raw = D_values isa Real ? [D_values] : collect(D_values)
    !isempty(raw) && all(d -> d isa Real && !(d isa Bool) && isfinite(d) && d >= 0,raw) ||
        throw(ArgumentError("D values must be finite, nonnegative intensities"))
    Ds = Float64.(raw)
    all(isfinite,Ds) || throw(ArgumentError("D exceeds Float64 range"))
    any(raw[i] > 0 && Ds[i] == 0 for i in eachindex(Ds)) &&
        throw(ArgumentError("Positive D underflows Float64; this stochastic loop cannot resolve that intensity"))
    return Ds
end

"""
    wkb_noise_prediction(budget,D_values; tau_end=budget.tau_end,nsamples=1001)

Use the WKB action explicitly in the pulled-back covariance and noise budget:
    L(tau) = (2/omega)*int(exp(-2K(u)/omega),u=tau_in..tau),
    V_WKB = L*exp(2K/omega),
    B_noise = -omega/2*log(D*L), B_eff=min(B_can,B_noise).
Noise starts on the PERIODIC CANARD at entry. Thus the deterministic offset
from the repelling reference is d_in, while the random deviation starts at zero.
`predicted_exit` uses K=B_eff+omega*log(radius). `rms_exit` uses the first
crossing of sqrt(d_in^2+D*L)*exp(K/omega)=radius. Both are typical scale
benchmarks, NOT first-passage probabilities or predictions of the median exit.

`D_path` uses the full radius; `D_margin` uses the remaining margin of the
ACTUAL deterministic orbit from the repelling reference at each sampled time.
The latter is zero if the deterministic orbit has already left this tube.
Neither includes phase-slip actions. Compare WKB variance with `unit_variance`
from noise_ensemble, which uses the actual periodic orbit's linearization.
All arrays use Float64; logarithmic outputs preserve extreme action scales.
"""
function wkb_noise_prediction(budget,D_values; tau_end=budget.tau_end,
                              nsamples::Integer=1001)
    Ds = _noise_intensities(D_values)
    nsamples >= 3 || throw(ArgumentError("nsamples must be at least 3"))
    data = setprecision(BigFloat,budget.precision_bits) do
        hi = _big(tau_end)
        budget.tau_in < hi <= budget.tau_end || throw(ArgumentError("tau_end must lie inside the budget interval"))
        ts = collect(range(budget.tau_in,hi;length=nsamples))
        vals = [budget.solution(t) for t in ts]
        K = [v[2]-budget.initial_action for v in vals]
        ref = [v[1]+budget.phase_shift for v in vals]
        offset = [_phase(budget.orbit,ts[i])-ref[i] for i in eachindex(ts)]
        (; tau=Float64.(ts),K=Float64.(K),reference=Float64.(ref),offset=Float64.(offset))
    end
    tau,K = data.tau,data.K
    omega = Float64(budget.omega)
    isfinite(omega) && omega > 0 && all(diff(tau) .> 0) ||
        throw(ArgumentError("Prediction time scale exceeds Float64 resolution"))
    # Exact propagation with the average kappa on each quadrature cell.
    # Equivalently integrates the WKB pulled-back covariance L.
    logV = fill(-Inf,length(tau))
    for i in 1:length(tau)-1
        h = tau[i+1]-tau[i]
        z = 2*(K[i+1]-K[i])/omega
        logV[i+1] = _logadd(logV[i]+z,log(2*h/omega)+_logexprel(z))
    end
    logL = logV.-2 .* K ./ omega
    r = budget.radius
    log_D_path = 2*log(r)-maximum(logV)
    margin = r.-abs.(data.offset)
    log_D_margin = any(margin .<= 0) ? -Inf :
        minimum(2 .* log.(margin[2:end]).-logV[2:end])
    nt,nd = length(tau),length(Ds)
    noise_budget = Matrix{Float64}(undef,nt,nd)
    effective = similar(noise_budget); noise_rms = similar(noise_budget)
    combined = similar(noise_budget)
    Bcan = Float64(budget.canard_budget)
    logd = Float64(log(abs(budget.d_in)))
    detabs = exp.(logd.+K./omega)
    predicted = fill(NaN,nd); rms_exit = fill(NaN,nd)
    for j in eachindex(Ds)
        logD = Ds[j] == 0 ? -Inf : log(Ds[j])
        for i in eachindex(tau)
            noise_budget[i,j] = -omega*(logD+logL[i])/2
            effective[i,j] = min(Bcan,noise_budget[i,j])
            noise_rms[i,j] = exp((logD+logV[i])/2)
            combined[i,j] = exp(_logadd(2*logd+2*K[i]/omega,logD+logV[i])/2)
        end
        predicted[j] = _first_crossing(tau,K.-view(effective,:,j),omega*log(r))
        rms_exit[j] = _first_crossing(tau,view(combined,:,j),r)
    end
    return (; tau,K,reference=data.reference,deterministic_offset=data.offset,
        log_L=logL,L=exp.(logL),unit_variance=exp.(logV),log_unit_variance=logV,
        D=Ds,D_path=exp(log_D_path),log_D_path,D_margin=exp(log_D_margin),log_D_margin,
        noise_budget,effective_budget=effective,noise_rms,combined_rms=combined,
        deterministic_abs=detabs,predicted_exit=predicted,rms_exit,radius=r,
        canard_budget=Bcan)
end

function _variance_grid(model,tau, midpoint_phase, omega)
    # V' = 2*f_phi(phi_det,tau)*V/omega + 2/omega, V(start)=0.
    # Midpoint-frozen exact OU step; logarithms avoid intermediate overflow.
    logV = fill(-Inf,length(tau))
    growth = zeros(length(tau))
    for i in 1:length(tau)-1
        h = tau[i+1]-tau[i]
        z = 2*_slope(model,midpoint_phase[i],(tau[i]+tau[i+1])/2)*h/omega
        logV[i+1] = _logadd(logV[i]+z,log(2*h/omega)+_logexprel(z))
        growth[i+1] = growth[i]+z/2
    end
    return logV,growth
end

function _reference_grid(orbit,tau)
    setprecision(BigFloat,orbit.precision_bits) do
        phi = [Float64(_phase(orbit,t)) for t in tau]
        mid = [Float64(_phase(orbit,(BigFloat(tau[i])+BigFloat(tau[i+1]))/2))
               for i in 1:length(tau)-1]
        return phi,mid
    end
end

"""
    tube_prediction(orbit; tau_span=(leg.tau_in,leg.tau_out), radius=0.15, nsamples=1001)

Linear variance per unit D along the ACTUAL deterministic trajectory, initialized
with zero deviation at tau_span[1]. Noise starting before entry therefore supplies
the incoming variance automatically. Returns D_path = radius^2 / max(V) over
the selected repelling leg, plus V, log(V) and accumulated linear growth.
This tube is centered on the deterministic orbit. D/D_path is a linear
amplification benchmark, not an exact first-passage probability or slip action.
The midpoint variance quadrature converges as nsamples increases.
"""
function tube_prediction(orbit; tau_span=(orbit.leg.tau_in,orbit.leg.tau_out),
                         radius::Real=0.15, nsamples::Integer=1001)
    nsamples >= 3 || throw(ArgumentError("nsamples must be at least 3"))
    lo,hi,monitor = _interval(orbit,tau_span,radius)
    tau = sort!(unique!(vcat(collect(range(lo,hi;length=nsamples)),
                            [monitor.tau_in,monitor.tau_out])))
    reference,mid = _reference_grid(orbit,tau)
    m=(;kind=orbit.model.kind,A=Float64(orbit.A),B=Float64(orbit.B))
    logV,growth = _variance_grid(m,tau,mid,Float64(orbit.omega))
    selected = findall(t -> monitor.tau_in <= t <= monitor.tau_out,tau)
    log_D_path = 2*log(radius)-maximum(logV[selected])
    return (; tau, reference, unit_variance=exp.(logV), log_unit_variance=logV,
             D_path=exp(log_D_path), log_D_path, log_amplification=growth,
             radius=Float64(radius), monitored_interval=monitor)
end

# Exact first-harmonic drift difference f(phi_ref+delta,tau)-f(phi_ref,tau).
# The factorization preserves exponentially tiny delta and exact zero at delta=0.
function _deviation_drift(delta,s,c,bcoef,ccoef)
    sh,ch = sincos(delta/2)
    return 2*sh*(-bcoef*(s*ch+c*sh)+ccoef*(c*ch-s*sh))
end

"""
    noise_ensemble(orbit,D_values; nreplicas=200, radius=0.15, dt=0.01, ...)

Independent additive-noise paths, initialized exactly on the deterministic orbit
at tau_span[1]. Defaults to CONDITIONED entry at the selected repelling leg.
Choose tau_span=(orbit.tau0,orbit.tau0+2pi) to include earlier noise if that span
contains the whole selected leg; a leg across the cut needs a longer interval.
`monitor_span=(entry,exit)` can select a different observation interval.
With `repelling_budget=budget`, also measure first exit from the tube centered
on that finite-omega repelling reference, using the SAME radius. The original
`survival`/`exit_tau` always concern the periodic-canard-centered tube; the new
`repelling_survival`/`repelling_exit_tau` concern the repelling-reference tube.
An initial point outside either tube is counted as an immediate exit.

Integrates the EXACT deviation equation with stochastic Heun (same Gaussian
increment in predictor/corrector). `dt` is a maximum PHYSICAL-time step, as in
RSJ_Stoch.jl; slow-time noise increment is sqrt(2D*Delta_tau/omega)*randn().
For additive noise this is a strong-order-one method. Refine dt for quantitative
exit probabilities. D=0 preserves deviation=0 exactly; no burn-in is used.

First exit means |unwrapped deviation| >= radius at ANY integration-grid point
within the selected repelling leg; endpoints are included exactly. The process
continues after exit. Crossings between steps can still be missed, so discrete
survival overestimates continuous-time survival. Output times are included in
the integration grid; changing `nsave` can change the effective step and seeded paths.
`survival` retains failures even after reentry. Outside this leg it is held fixed.
`net_turn_mismatch=round(delta_end/(2pi))` is only a final lifted-displacement
diagnostic, not a separatrix-crossing count or phase-slip rate.

Arrays `phase` and `deviation` have axes (saved time, replica, D index).
Keep `deviation`: adding very small fluctuations to an O(1) Float64 phase can
round them away. Independent path RNGs make results independent of thread count
and scheduling for a fixed Julia version, seed and grid. Preparation is serial;
only Float64 path loops are threaded. Progress counts completed replicas.
"""
function noise_ensemble(orbit,D_values; tau_span=(orbit.leg.tau_in,orbit.leg.tau_out),
                        nreplicas::Integer=200, radius::Real=0.15, dt::Real=0.01,
                        nsave::Integer=1001, seed::Integer=1234,
                        threaded::Bool=true, progress::Bool=true,
                        monitor_span=nothing, repelling_budget=nothing)
    Ds = _noise_intensities(D_values)
    nreplicas > 0 && nsave >= 2 && isfinite(dt) && dt > 0 ||
        throw(ArgumentError("Need positive nreplicas/dt and nsave >= 2"))
    npaths = Base.Checked.checked_mul(Int(nreplicas),length(Ds))
    0 <= seed <= typemax(Int)-npaths || throw(ArgumentError("seed is out of range"))
    lo,hi,monitor = _interval(orbit,tau_span,radius; monitor_span)
    om = Float64(orbit.omega)
    isfinite(om) && om > 0 || throw(ArgumentError("omega exceeds Float64 range"))
    save_tau = collect(range(lo,hi;length=nsave))
    substeps_real = (hi-lo)/(nsave-1)/om/dt
    isfinite(substeps_real) && substeps_real < typemax(Int) || throw(ArgumentError("dt is too small"))
    nsub = max(1,ceil(Int,substeps_real))
    nsteps = Base.Checked.checked_mul(nsave-1,nsub)
    grid = Vector{Float64}(undef,nsteps+1)
    for i in 1:nsave-1, j in 0:nsub-1
        grid[(i-1)*nsub+j+1] = save_tau[i]+(save_tau[i+1]-save_tau[i])*(j/nsub)
    end
    grid[end] = hi
    append!(grid,[monitor.tau_in,monitor.tau_out])
    sort!(unique!(grid))
    all(diff(grid) .> 0) || throw(ArgumentError("Time grid exceeds Float64 resolution"))
    output_index = zeros(Int,length(grid))
    saved_indices = searchsortedfirst.(Ref(grid),save_tau)
    output_index[saved_indices] .= 1:nsave
    phi,mid = _reference_grid(orbit,grid)
    has_repeller = repelling_budget !== nothing
    repeller,offset = if has_repeller
        bgt = repelling_budget
        (bgt.model.kind,bgt.A,bgt.B,bgt.omega) == (orbit.model.kind,orbit.A,orbit.B,orbit.omega) ||
            throw(ArgumentError("Repelling budget belongs to different model parameters"))
        Float64(bgt.tau_in) <= lo && hi <= Float64(bgt.tau_end) ||
            throw(ArgumentError("The noise span must lie inside the repelling budget interval"))
        setprecision(BigFloat,bgt.precision_bits) do
            times = [clamp(BigFloat(t),bgt.tau_in,bgt.tau_end) for t in grid]
            rr = [bgt.solution(t)[1]+bgt.phase_shift for t in times]
            # Subtract at high precision before converting. Preserve a tiny
            # deterministic mismatch as well as the stochastic deviation.
            dd = [_phase(orbit,times[i])-rr[i] for i in eachindex(times)]
            Float64.(rr),Float64.(dd)
        end
    else
        Float64[],Float64[]
    end
    ss,cc = sin.(phi),cos.(phi)
    m = (;kind=orbit.model.kind,A=Float64(orbit.A),B=Float64(orbit.B))
    coefficients = [_coefficients(m,t) for t in grid]
    bcoef = [v[2] for v in coefficients]
    ccoef = [v[3] for v in coefficients]
    steps = diff(grid)./om
    monitored = [monitor.tau_in <= t <= monitor.tau_out for t in grid]
    logV,_ = _variance_grid(m,grid,mid,om)
    log_D_path = 2*log(radius)-maximum(logV[monitored])
    D_path = exp(log_D_path)
    deviations = Array{Float64}(undef,nsave,nreplicas,length(Ds))
    exits = fill(NaN,nreplicas,length(Ds))
    repelling_exits = has_repeller ? fill(NaN,nreplicas,length(Ds)) : nothing
    meter = progress ? ProgressMeter.Progress(npaths; desc="Canard paths: ",dt=0.5,safe_lock=1) : nothing

    function one_path(id)
        r = mod1(id,nreplicas)
        k = (id-1)÷nreplicas+1
        rng = Xoshiro(Int(seed)+id-1)
        amplitude = sqrt(2.0)*sqrt(Ds[k])
        delta = 0.0
        deviations[1,r,k] = delta
        if has_repeller && monitored[1] && abs(offset[1]) >= radius
            repelling_exits[r,k] = grid[1]
        end
        for i in eachindex(steps)
            h = steps[i]
            dW = amplitude*sqrt(h)*randn(rng)
            a0 = _deviation_drift(delta,ss[i],cc[i],bcoef[i],ccoef[i])
            predictor = delta+h*a0+dW
            a1 = _deviation_drift(predictor,ss[i+1],cc[i+1],bcoef[i+1],ccoef[i+1])
            delta += h*(a0+a1)/2+dW
            isfinite(delta) || error("Nonfinite stochastic path $id")
            if monitored[i+1] && isnan(exits[r,k]) && abs(delta) >= radius
                exits[r,k] = grid[i+1]
            end
            if has_repeller && monitored[i+1] && isnan(repelling_exits[r,k]) && abs(offset[i+1]+delta) >= radius
                repelling_exits[r,k] = grid[i+1]
            end
            out = output_index[i+1]
            out == 0 || (deviations[out,r,k] = delta)
        end
        progress && ProgressMeter.next!(meter)
        return nothing
    end
    try
        if threaded && Threads.nthreads() > 1
            Threads.@threads for id in 1:npaths
                one_path(id)
            end
        else
            for id in 1:npaths
                one_path(id)
            end
        end
    catch
        progress && ProgressMeter.cancel(meter)
        rethrow()
    end
    progress && ProgressMeter.finish!(meter)
    survival = Matrix{Float64}(undef,nsave,length(Ds))
    repelling_survival = has_repeller ? similar(survival) : nothing
    for k in eachindex(Ds), i in eachindex(save_tau)
        survival[i,k] = count(x -> isnan(x) || x > save_tau[i],view(exits,:,k))/nreplicas
        if has_repeller
            repelling_survival[i,k] = count(x -> isnan(x) || x > save_tau[i],view(repelling_exits,:,k))/nreplicas
        end
    end
    reference = phi[saved_indices]
    phase = reshape(reference,:,1,1).+deviations
    net_turn_mismatch = round.(Int,reshape(deviations[end,:,:],nreplicas,length(Ds))./(2pi))
    return (; tau=save_tau, reference, D=Ds, phase, deviation=deviations,
             survival, exit_tau=exits, unit_variance=exp.(logV[saved_indices]),
             log_unit_variance=logV[saved_indices], D_path, log_D_path,
             radius=Float64(radius), dt=maximum(steps), seed=Int(seed),
             nreplicas, monitored_interval=monitor, net_turn_mismatch,
             repelling_reference=has_repeller ? repeller[saved_indices] : nothing,
             deterministic_offset=has_repeller ? offset[saved_indices] : nothing,
             repelling_exit_tau=repelling_exits,repelling_survival)
end

"""Write a two-column (tau,unwrapped phi) CSV, headerless by default."""
function save_trajectory(path::AbstractString,trajectory::AbstractMatrix; header::Bool=false)
    size(trajectory,2) == 2 || throw(ArgumentError("Expected two columns: tau, phi"))
    mkpath(dirname(abspath(path)))
    open(path,"w") do io
        header && println(io,"tau,phi")
        writedlm(io,trajectory,',')
    end
    return abspath(path)
end

# Configuration and file interface (assembled into the standalone module).
using TOML
using Statistics: mean

export load_config, run_config, main

function _keys(table, allowed, location)
    table isa AbstractDict || throw(ArgumentError("$location must be a TOML table"))
    unknown = setdiff(collect(keys(table)), allowed)
    isempty(unknown) || throw(ArgumentError("Unknown $location keys: $(join(unknown, ", "))"))
end

function _number(x, name; positive=false)
    x isa Bool && throw(ArgumentError("$name must be numerical"))
    y = try Float64(_big(x)) catch; throw(ArgumentError("$name must be numerical")) end
    isfinite(y) && (!positive || y > 0) || throw(ArgumentError("Invalid $name"))
    return y
end

function _integer(x, name, lower)
    x isa Integer && !(x isa Bool) && x >= lower ||
        throw(ArgumentError("$name must be an integer >= $lower"))
    return Int(x)
end

"""Read a preset. omega is the only free experimental parameter; model constants
are held fixed. Changing omega never silently retunes a tongue or model constant.
Numerical, observation and dimensionless noise-comparison settings are explicit.
"""
function load_config(path::AbstractString; omega=nothing, smoke::Bool=false, output=nothing)
    raw = TOML.parsefile(path)
    _keys(raw, ["omega", "model", "orbit", "budget", "noise", "output"], "root")
    haskey(raw, "omega") || throw(ArgumentError("Missing omega"))
    mt = get(raw, "model", Dict())
    _keys(mt, ["kind", "A", "B"], "model")
    all(haskey(mt,k) for k in ("kind","A","B")) || throw(ArgumentError("model requires kind, A, B"))
    mt["kind"] in ("RSJ", "ThetaNeuron", "G2") || throw(ArgumentError("Unknown model kind"))
    _number(mt["A"], "model.A"); _number(mt["B"], "model.B")
    model = Model(mt["kind"], mt["A"], mt["B"])
    om = omega === nothing ? raw["omega"] : omega
    _number(om, "omega"; positive=true)
    ot = get(raw, "orbit", Dict())
    _keys(ot, ["nsamples", "digits", "precision_bits", "shadow_tol", "min_span", "kappa_min",
               "branch", "tau0", "validation_tol", "kappa_cut", "max_segment_action"], "orbit")
    orbit = (;
        nsamples=_integer(get(ot,"nsamples",2001),"orbit.nsamples",101),
        digits=_integer(get(ot,"digits",26),"orbit.digits",16),
        precision_bits=_integer(get(ot,"precision_bits",192),"orbit.precision_bits",128),
        shadow_tol=_number(get(ot,"shadow_tol",0.3),"shadow_tol"; positive=true),
        min_span=_number(get(ot,"min_span",0.5),"min_span"; positive=true),
        kappa_min=_number(get(ot,"kappa_min",0.2),"kappa_min"; positive=true),
        branch=Symbol(get(ot,"branch","attracting")), tau0=get(ot,"tau0",0),
        validation_tol=_number(get(ot,"validation_tol",1e-7),"validation_tol"; positive=true),
        kappa_cut=_number(get(ot,"kappa_cut",0.25),"kappa_cut"; positive=true),
        max_segment_action=_number(get(ot,"max_segment_action",1.5),"max_segment_action"; positive=true),
        verify=true)
    bt = get(raw,"budget",Dict())
    _keys(bt,["tau_in","tau_end","tau_anchor","tau_target","noise_end","radius","nsamples"],"budget")
    all(haskey(bt,k) for k in ("tau_in","tau_end","tau_anchor","noise_end")) ||
        throw(ArgumentError("budget requires tau_in, tau_end, tau_anchor, noise_end"))
    for k in ("tau_in","tau_end","tau_anchor","noise_end"); _number(bt[k],"budget.$k"); end
    budget = (; tau_in=bt["tau_in"], tau_end=bt["tau_end"], tau_anchor=bt["tau_anchor"],
        tau_target=get(bt,"tau_target",bt["tau_end"]),
        radius=_number(get(bt,"radius",0.15),"radius"; positive=true),
        nsamples=_integer(get(bt,"nsamples",1001),"budget.nsamples",101))
    noise_end = _number(bt["noise_end"],"noise_end")
    _number(bt["tau_in"],"tau_in") < noise_end <= _number(bt["tau_end"],"tau_end") ||
        throw(ArgumentError("Need tau_in < noise_end <= tau_end"))
    nt = get(raw,"noise",Dict())
    _keys(nt,["ratios","replicas","dt","nsave","saved_paths","seed","threaded","progress"],"noise")
    ratios = _noise_intensities(get(nt,"ratios",[0.01,0.1,1.0,10.0]))
    all(ratios .> 0) && all(diff(ratios) .> 0) || throw(ArgumentError("noise.ratios must be positive and strictly increasing"))
    replicas = _integer(get(nt,"replicas",400),"noise.replicas",1)
    saved_paths = _integer(get(nt,"saved_paths",12),"noise.saved_paths",1)
    saved_paths <= replicas || throw(ArgumentError("saved_paths exceeds replicas"))
    for k in ("threaded","progress")
        get(nt,k,true) isa Bool || throw(ArgumentError("noise.$k must be boolean"))
    end
    noise = (; nreplicas=smoke ? min(replicas,12) : replicas,
        dt=_number(get(nt,"dt",0.005),"noise.dt"; positive=true),
        nsave=smoke ? 101 : _integer(get(nt,"nsave",501),"noise.nsave",3),
        seed=_integer(get(nt,"seed",1234),"noise.seed",0),
        threaded=get(nt,"threaded",true),progress=get(nt,"progress",true))
    out = get(raw,"output",Dict())
    _keys(out,["directory"],"output")
    name = mt["kind"]
    directory = output === nothing ? get(out,"directory",joinpath("data",name)) : output
    directory isa AbstractString && !isempty(strip(directory)) || throw(ArgumentError("output.directory must be a nonempty path"))
    if smoke && output === nothing; directory *= "_smoke"; end
    directory = isabspath(directory) ? normpath(directory) : normpath(joinpath(dirname(abspath(path)),directory))
    return (; model,omega=om,orbit,budget,noise,noise_end,ratios,
        saved_paths=min(saved_paths,noise.nreplicas),directory,name,smoke,
        source=abspath(path),raw)
end

function _finite_prediction(budget, prediction)
    K = setprecision(BigFloat,budget.precision_bits) do
        start = budget.solution(budget.tau_in)[3]
        [Float64(budget.solution(clamp(_big(t),budget.tau_in,budget.tau_end))[3]-start) for t in prediction.tau]
    end
    K[1] = 0.0
    om = Float64(budget.omega)
    logV = fill(-Inf,length(K))
    for i in 1:length(K)-1
        h = prediction.tau[i+1]-prediction.tau[i]
        z = 2*(K[i+1]-K[i])/om
        logV[i+1] = _logadd(logV[i]+z,log(2*h/om)+_logexprel(z))
    end
    logL = logV.-2 .* K ./ om
    log_D_path = 2*log(budget.radius)-maximum(logV)
    margin = budget.radius.-abs.(prediction.deterministic_offset)
    log_D_margin = any(margin .<= 0) ? -Inf : minimum(2 .* log.(margin[2:end]).-logV[2:end])
    dlog = Float64(log(abs(budget.d_in)))
    rms = [exp(_logadd(2*dlog+2*K[i]/om,log(D)+logV[i])/2) for i in eachindex(K), D in prediction.D]
    effective = [min(Float64(budget.canard_budget),-om*(log(D)+logL[i])/2) for i in eachindex(K), D in prediction.D]
    return (; K,logV,logL,unit_variance=exp.(logV),D_path=exp(log_D_path),log_D_path,
              D_margin=exp(log_D_margin),log_D_margin,combined_rms=rms,effective_budget=effective)
end

function _csv(path, header, data)
    open(path,"w") do io
        println(io,header)
        writedlm(io,data,',')
    end
end

"""Run one fixed model/omega preset, verify matching, and export a complete dataset.
Refuses a nonempty output directory. COMPLETED appears only after every CSV and
metadata file is written. Noise is additive physical phase noise sqrt(2D) dW_t.
"""
function run_config(config)
    c = config isa AbstractString ? load_config(config) : config
    (!ispath(c.directory) || (isdir(c.directory) && isempty(readdir(c.directory)))) ||
        throw(ArgumentError("Output must be new or empty: $(c.directory). Choose --out=..."))
    println("$(c.name): constructing and verifying the periodic orbit at omega=$(c.omega)")
    orbit = canard_orbit(c.model,c.omega; c.orbit...)
    budget = wkb_budget(orbit; c.budget...)
    preliminary = wkb_noise_prediction(budget,[0.0]; tau_end=c.noise_end,nsamples=c.noise.nsave)
    finite0 = _finite_prediction(budget,preliminary)
    isfinite(finite0.D_path) && finite0.D_path > 0 || error("D_path is outside Float64 range; change omega/sections")
    finite0.D_margin > 0 || error("No strict deterministic tube margin over the noise interval; shorten noise_end")
    Ds = c.ratios .* finite0.D_path
    all(isfinite,Ds) && all(Ds .> 0) || error("Noise intensities exceed Float64 resolution")
    prediction = wkb_noise_prediction(budget,Ds;tau_end=c.noise_end,nsamples=c.noise.nsave)
    finite = _finite_prediction(budget,prediction)
    span = (_number(c.budget.tau_in,"tau_in"),c.noise_end)
    zero_check = noise_ensemble(orbit,[0.0];tau_span=span,monitor_span=span,
        repelling_budget=budget,radius=budget.radius,nreplicas=1,dt=c.noise.dt,
        nsave=c.noise.nsave,seed=c.noise.seed,threaded=false,progress=false)
    all(iszero,zero_check.deviation) && all(isone,zero_check.survival) &&
        all(isone,zero_check.repelling_survival) || error("Zero-noise invariant failed")
    println("$(c.name): verified winding $(orbit.winding); D_path=$(finite.D_path), D_margin=$(finite.D_margin)")
    ens = noise_ensemble(orbit,Ds; tau_span=span,monitor_span=span,
        repelling_budget=budget,radius=budget.radius,c.noise...)
    maximum(abs.(ens.tau.-prediction.tau)) < 1e-12 || error("Prediction and output grids disagree")
    mkpath(c.directory)
    save_trajectory(joinpath(c.directory,"deterministic.csv"),orbit.trajectory;header=true)
    _csv(joinpath(c.directory,"critical_branches.csv"),"tau,attracting,repelling",
        slow_branches(orbit.trajectory[:,1],c.model))
    _csv(joinpath(c.directory,"deterministic_budget.csv"),
        "tau,K,finite_omega_growth,repelling_reference,phi,deterministic_offset",
        hcat(budget.tau,budget.K,budget.exact_growth_action,budget.reference,budget.orbit_phase,budget.deterministic_offset))
    open(joinpath(c.directory,"noise_predictions.csv"),"w") do io
        println(io,"tau,D,ratio,K,log_L,unit_variance,noise_budget,effective_budget,noise_rms,combined_rms,deterministic_abs,finite_omega_growth,finite_omega_unit_variance,finite_omega_combined_rms,finite_omega_effective_budget,finite_omega_log_variance")
        for k in eachindex(Ds)
            n = length(prediction.tau)
            writedlm(io,hcat(prediction.tau,fill(Ds[k],n),fill(c.ratios[k],n),prediction.K,
                prediction.log_L,prediction.unit_variance,prediction.noise_budget[:,k],
                prediction.effective_budget[:,k],prediction.noise_rms[:,k],prediction.combined_rms[:,k],
                prediction.deterministic_abs,finite.K,finite.unit_variance,finite.combined_rms[:,k],
                finite.effective_budget[:,k],finite.logV),',')
        end
    end
    open(joinpath(c.directory,"noisy_trajectories.csv"),"w") do io
        println(io,"tau,phi,delta,replica,D,ratio")
        n=length(ens.tau)
        for k in eachindex(Ds), j in 1:c.saved_paths
            writedlm(io,hcat(ens.tau,ens.phase[:,j,k],ens.deviation[:,j,k],fill(j,n),fill(Ds[k],n),fill(c.ratios[k],n)),',')
        end
    end
    open(joinpath(c.directory,"survival.csv"),"w") do io
        println(io,"tau,D,ratio,survival_repelling_reference,survival_deterministic_orbit,rms_repelling_reference,rms_deterministic_orbit,linear_rms_orbit")
        for k in eachindex(Ds)
            rms_r = sqrt.(vec(mean(abs2,ens.deviation[:,:,k].+ens.deterministic_offset;dims=2)))
            rms_o = sqrt.(vec(mean(abs2,ens.deviation[:,:,k];dims=2)))
            n=length(ens.tau)
            writedlm(io,hcat(ens.tau,fill(Ds[k],n),fill(c.ratios[k],n),ens.repelling_survival[:,k],
                ens.survival[:,k],rms_r,rms_o,sqrt.(Ds[k].*ens.unit_variance)),',')
        end
    end
    open(joinpath(c.directory,"first_exits.csv"),"w") do io
        println(io,"replica,D,ratio,exit_repelling_reference,exit_deterministic_orbit")
        for k in eachindex(Ds), j in 1:c.noise.nreplicas
            println(io,join((j,Ds[k],c.ratios[k],ens.repelling_exit_tau[j,k],ens.exit_tau[j,k]),','))
        end
    end
    metadata = Dict{String,Any}(
        "model"=>c.name,"omega"=>string(orbit.omega),"A"=>string(orbit.A),"B"=>string(orbit.B),
        "radius"=>budget.radius,"replicas"=>c.noise.nreplicas,"saved_paths"=>c.saved_paths,
        "ratios"=>c.ratios,"D_values"=>Ds,"D_path"=>finite.D_path,"D_margin"=>finite.D_margin,
        "D_path_wkb"=>prediction.D_path,"D_margin_wkb"=>prediction.D_margin,
        "log_D_path"=>finite.log_D_path,"D_normalization"=>"finite-omega repelling-reference linear variance",
        "tau_in"=>span[1],"tau_noise_end"=>span[2],"tau_budget_end"=>Float64(budget.tau_end),
        "tau_anchor"=>Float64(budget.tau_anchor),"tau_target"=>Float64(budget.tau_target),
        "canard_budget"=>Float64(budget.canard_budget),"exit_level"=>Float64(budget.exit_level),
        "d_in"=>string(budget.d_in),"matched_prefactor"=>string(budget.matched_prefactor),
        "normalization_action"=>Float64(budget.action_target),
        "observed_deterministic_exit"=>budget.observed_exit,
        "predicted_exit_wkb"=>budget.predicted_exit_wkb,"predicted_exit_linear"=>budget.predicted_exit_linear,
        "reference_sensitivity_entry"=>Float64(budget.reference_sensitivity_entry),
        "reference_sensitivity_max"=>Float64(budget.reference_sensitivity_max),
        "winding"=>orbit.winding,"halftrace"=>string(orbit.halftrace),
        "log_multiplier"=>Float64(orbit.log_multiplier),
        "closure_error"=>Float64(orbit.closure_error),"multiplier_error"=>Float64(orbit.multiplier_error),
        "determinant_error"=>Float64(orbit.determinant_error),
        "refinement_error"=>Float64(orbit.refinement_error),
        "direct_transfer_error"=>Float64(orbit.direct_transfer_error),
        "direct_trace_error"=>Float64(orbit.direct_trace_error),
        "transfer_method"=>string(orbit.wkb.transfer_method),
        "digits"=>orbit.digits,"precision_bits"=>orbit.precision_bits,
        "physical_dt_requested"=>c.noise.dt,"physical_dt_actual"=>ens.dt,
        "seed"=>c.noise.seed,"nsave"=>length(ens.tau),"smoke"=>c.smoke,
        "julia_version"=>string(VERSION),"threads"=>Threads.nthreads(),
        "DifferentialEquations_version"=>string(Base.pkgversion(DifferentialEquations)),
        "ProgressMeter_version"=>string(Base.pkgversion(ProgressMeter)),
        "noise_method"=>"additive stochastic Heun; physical phase noise sqrt(2D) dW_t",
        "event"=>"first sampled exit from each specified unwrapped phase tube; not a completed slip",
        "zero_noise_verified"=>true,"orbit_verified"=>orbit.verified)
    open(joinpath(c.directory,"metadata.toml"),"w") do io; TOML.print(io,metadata;sorted=true); end
    resolved = deepcopy(c.raw)
    resolved["omega"] = string(c.omega)
    resolved["orbit"] = Dict(string(k)=>(v isa Symbol ? string(v) : v) for (k,v) in pairs(c.orbit) if k != :verify)
    resolved["budget"] = Dict(string(k)=>v for (k,v) in pairs(c.budget))
    resolved["budget"]["noise_end"] = c.noise_end
    resolved["noise"] = Dict("ratios"=>c.ratios,"replicas"=>c.noise.nreplicas,"dt"=>c.noise.dt,
        "nsave"=>c.noise.nsave,"saved_paths"=>c.saved_paths,"seed"=>c.noise.seed,
        "threaded"=>c.noise.threaded,"progress"=>c.noise.progress)
    resolved["output"] = Dict("directory"=>c.directory)
    open(joinpath(c.directory,"config.toml"),"w") do io; TOML.print(io,resolved;sorted=true); end
    write(joinpath(c.directory,"COMPLETED"),"All numerical checks and CSV writes completed.\n")
    println("Saved $(c.directory)")
    return (; directory=c.directory,orbit,budget,prediction,finite,ensemble=ens,metadata)
end

function main(args=ARGS)
    if isempty(args) || "--help" in args || "-h" in args
        println("Usage: julia --threads=auto MobiusCanards.jl MODEL.toml [--omega=0.2] [--out=data/new_run] [--smoke]")
        println("omega is used literally. A failed canard/section check requires a valid preset; no hidden parameter tuning occurs.")
        return nothing
    end
    path=first(args); omega=nothing; output=nothing; smoke=false
    for arg in args[2:end]
        if startswith(arg,"--omega="); omega=split(arg,'=';limit=2)[2]
        elseif startswith(arg,"--out="); output=split(arg,'=';limit=2)[2]
        elseif arg=="--smoke"; smoke=true
        else; throw(ArgumentError("Unknown argument: $arg"))
        end
    end
    run_config(load_config(path;omega,output,smoke))
    return nothing
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    MobiusCanards.main()
end

