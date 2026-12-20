module MobiusStochCanards

# Three fixed models; three independent Stratonovich phase-noise channels.
# dphi = f(phi,tau) dt + sqrt(2D) sum_j sqrt(nu_j) V_j(phi) o dW_j,
# tau=omega*t; V=(1,cos(phi),sin(phi)). See README for event definitions.
# The deterministic core is shared with the validated MobiusCanards workflow.

using DifferentialEquations
using SciMLBase: successful_retcode
using Random: Xoshiro, randn

using TOML
using Statistics: mean
export Model, turning_points, canard_orbit, orbit_phase, slow_branches,
       wkb_monodromy, wkb_action, wkb_budget, stochastic_ensemble,
       coupled_refinement, transport_covariance, load_config, run_config, main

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


_logadd(x,y) = x == -Inf ? y : (y == -Inf ? x : max(x,y)+log1p(exp(-abs(x-y))))
function _logexprel(z)
    abs(z) < 1e-6 && return log1p(z/2+z*z/6+z*z*z/24)
    z > 50 && return z+log1p(-exp(-z))-log(z)
    return log(expm1(z)/z)
end


# Included in MobiusStochCanards. The detector observes displacement from the
# SAME lifted globally attracting periodic orbit throughout the full record.
# Deterministic winding therefore never increments a commitment index.

export CommitmentDetector, SectionCommitmentDetector, observe!,
       stable_core_radius, hazard_summary

const _COMMITMENT_PERIOD = 2pi
const _CORE_RESOLUTION_FLOOR = 64eps(_COMMITMENT_PERIOD)

function _validated_core_radius(radius)
    radius isa Real && !(radius isa Bool) || throw(ArgumentError("Core radius must be real"))
    r=Float64(radius)
    isfinite(r) && _CORE_RESOLUTION_FLOOR < r < pi ||
        throw(ArgumentError("Core radius must lie above the Float64 resolution floor $(_CORE_RESOLUTION_FLOOR) and below pi"))
    return r
end

"""
    stable_core_radius(basin_gap; fraction=0.1, cap=0.25, reference_error=0)

Choose a core strictly inside the basin of the stable periodic orbit. For
continuous completion, basin_gap is the minimum gap to either neighboring
repelling lift over the ENTIRE period. For section completion it is the smaller
gap at the selected section. A section radius must never be used continuously.
The supplied gap must already have been resolved by the reference calculation.

The radius is min(fraction*basin_gap,cap), with 0<fraction<1/2. Unresolved small
cores raise an error rather than being enlarged beyond the known basin. The
reference error must be less than one tenth of the resulting radius.
"""
function stable_core_radius(basin_gap; fraction=0.1, cap=0.25, reference_error=0.0)
    all(x->x isa Real && !(x isa Bool), (basin_gap,fraction,cap,reference_error)) ||
        throw(ArgumentError("Core geometry must be numerical"))
    gap,frac,limit,err=Float64.((basin_gap,fraction,cap,reference_error))
    all(isfinite,(gap,frac,limit,err)) && 0 < gap <= pi && 0 < frac < .5 &&
        0 < limit < pi && err >= 0 || throw(ArgumentError("Invalid stable-core geometry or fraction"))
    radius=_validated_core_radius(min(frac*gap,limit))
    10err < radius || throw(ArgumentError("Stable reference error is too large for this commitment core"))
    return radius
end

function _check_core_resolution(radius,index)
    center=_COMMITMENT_PERIOD*index
    isfinite(center) && radius > 64eps(max(abs(center),_COMMITMENT_PERIOD)) ||
        throw(ArgumentError("The selected commitment core is unresolved at this lifted phase; increase precision or use a resolved section core"))
    return center
end

"""
    CommitmentDetector(radius; q0=0, index=0, max_increment=pi)

Continuous sampled-segment detector. index is the LAST core reached, not a
rounded winding estimate. q0 is the current displacement from the chosen
stable periodic lift. Typical production initialization is q0=index=0.
The radius must be valid over the entire forcing period.
"""
mutable struct CommitmentDetector
    index::Int
    previous::Float64
    radius::Float64
    max_increment::Float64
    last_jump::Int
    function CommitmentDetector(radius; q0=0.0,index::Integer=0,max_increment=pi)
        index isa Bool && throw(ArgumentError("Core index must be an integer"))
        r=_validated_core_radius(radius)
        q,h=Float64(q0),Float64(max_increment)
        isfinite(q) && isfinite(h) && 0<h<=pi || throw(ArgumentError("Invalid commitment initialization or maximum increment"))
        k=Int(index)
        center=_check_core_resolution(r,k)
        abs(q-center)<_COMMITMENT_PERIOD-r ||
            throw(ArgumentError("Initial displacement has already passed a neighboring core; supply its actual last committed index"))
        new(k,q,r,h,0)
    end
end

"""
    observe!(det::CommitmentDetector,q) -> (direction,fraction)

Consume one continuous integration-grid segment in RELATIVE phase. A completed
transfer requires arrival in the adjacent stable core |q-2pi*k|<=radius.
Separator crossings and recrossings of the same core boundary are not new
events. A narrow core skipped by the endpoints is detected by linear segment
intersection. At most one adjacent core can be reached when |Delta q|<=pi.

direction is +/-1 on completion and 0 otherwise; fraction locates arrival in
the current numerical segment (NaN if none). Exact endpoint arrivals count.
Unresolved Brownian excursions between numerical endpoints can still be missed;
this is a step-refined observable, not an exact continuous first-passage time.
"""
function observe!(det::CommitmentDetector,q)
    value=Float64(q)
    isfinite(value) || throw(ArgumentError("Nonfinite phase in commitment detector"))
    old=det.previous
    abs(value-old)<=det.max_increment ||
        throw(ArgumentError("Relative phase increment exceeds the commitment limit; reduce the physical timestep"))
    det.last_jump=0
    direction=sign(value-old)
    fraction=NaN
    if direction!=0
        next=Base.Checked.checked_add(det.index,Int(direction))
        center=_check_core_resolution(det.radius,next)
        entry=center-direction*det.radius
        if (direction>0 && old<=entry<=value) || (direction<0 && value<=entry<=old)
            fraction=(entry-old)/(value-old)
            det.index=next
            det.last_jump=Int(direction)
        end
    end
    det.previous=value
    return (det.last_jump,fraction)
end

"""
    SectionCommitmentDetector(radius; index=0)

Section-confirmed completion. Call observe! ONLY at the configured forcing
section, where radius is known to fit inside the stable basin. No interpolation
between successive sections is performed. A change of committed core requires
the sampled state to be INSIDE that new core; being closer to another lift is
insufficient. Repeated observations in the same core produce no new event.

An observed index jump can exceed one. This is ONE confirmed transfer with a
reported net index jump, not evidence for observed intermediate completions.
First-event times are confirmation times; actual slip times can be earlier,
and slips followed by a return between sections remain unobserved.
"""
mutable struct SectionCommitmentDetector
    index::Int
    radius::Float64
    last_jump::Int
    function SectionCommitmentDetector(radius; index::Integer=0)
        index isa Bool && throw(ArgumentError("Core index must be an integer"))
        r=_validated_core_radius(radius)
        k=Int(index)
        _check_core_resolution(r,k)
        new(k,r,0)
    end
end

function observe!(det::SectionCommitmentDetector,q)
    value=Float64(q)
    isfinite(value) || throw(ArgumentError("Nonfinite phase in section commitment detector"))
    scaled=value/_COMMITMENT_PERIOD
    abs(scaled)<typemax(Int)-1 || throw(ArgumentError("Section core index exceeds integer range"))
    # Rounding finds a candidate only. Explicit core membership is REQUIRED.
    candidate=round(Int,scaled)
    center=_check_core_resolution(det.radius,candidate)
    det.last_jump=0
    if candidate!=det.index && abs(value-center)<=det.radius
        det.last_jump=Base.Checked.checked_sub(candidate,det.index)
        det.index=candidate
        return (sign(det.last_jump),1.0)
    end
    return (0,NaN)
end

function _first_event_bins(times,start,ends,label)
    bins=Vector{Int}(undef,length(times))
    for (i,t) in enumerate(times)
        t isa Real && !(t isa Bool) || throw(ArgumentError("$label times must be numerical (NaN means right-censored)"))
        value=Float64(t)
        if isnan(value)
            bins[i]=length(ends)+1
        elseif isfinite(value) && start<=value<=ends[end]
            # Each period is (previous endpoint,endpoint]; start-time events
            # belong to period one. No epsilon shifts move endpoint events.
            bins[i]=searchsortedfirst(ends,value)
        else
            throw(ArgumentError("$label time $value lies outside the shared observation horizon"))
        end
    end
    return bins
end

"""
    hazard_summary(first_exit_tau,first_slip_tau;
                   start_tau=0,period=2pi,nperiods)

Empirical conditional MARGINAL failure probabilities and joint persistence from
the same uninterrupted replicas. q_n conditions on no earlier tube exit;
p_n conditions on no earlier completed/section-confirmed slip. Neither is
conditioned on the other event. Every replica must be observed through the same
full horizon, even after either event. NaN means administrative right censoring
at that horizon; lost or failed integrations must not be encoded as NaN.

Times at a period endpoint belong to the preceding period, and initial-time
failures belong to period one. Once no replicas remain at risk, subsequent
conditional probabilities are undefined (NaN), survival stays zero, and the
cumulative hazard stays Inf. Recrossing never erases a recorded first failure.

E_N=-sum(log(1-q_n)), H_N=-sum(log(1-p_n)); their empirical survivals telescope
exactly to survivor fractions, without an independence or renewal assumption.
Joint survival is counted directly on the paired replicas. Its Frechet bounds
are max(0,S_exit+S_slip-1) and min(S_exit,S_slip), not a product approximation.
For section completion, all slip quantities refer to the confirmation protocol;
they are not unrestricted physical slip rates or exact slip-time survival.
"""
function hazard_summary(first_exit_tau::AbstractVector,first_slip_tau::AbstractVector;
                        start_tau=0.0,period=2pi,nperiods::Integer)
    length(first_exit_tau)==length(first_slip_tau)>0 ||
        throw(ArgumentError("Paired first-event arrays must have equal positive length"))
    nperiods isa Bool && throw(ArgumentError("nperiods must be a positive integer"))
    nperiods>0 || throw(ArgumentError("nperiods must be positive"))
    start,T=Float64(start_tau),Float64(period)
    isfinite(start) && isfinite(T) && T>0 || throw(ArgumentError("Invalid forcing period or observation start"))
    ends=[start+n*T for n in 1:nperiods]
    all(isfinite,ends) && first(ends)>start && all(diff(ends).>0) ||
        throw(ArgumentError("Period endpoints exceed numerical time resolution"))
    exits=_first_event_bins(first_exit_tau,start,ends,"Tube exit")
    slips=_first_event_bins(first_slip_tau,start,ends,"Slip")
    joint=min.(exits,slips)
    N=length(exits)
    exit_at_risk=zeros(Int,nperiods); slip_at_risk=similar(exit_at_risk); joint_at_risk=similar(exit_at_risk)
    exit_events=similar(exit_at_risk); slip_events=similar(exit_at_risk); joint_events=similar(exit_at_risk)
    q=fill(NaN,nperiods); p=copy(q); conditional_joint_failure=copy(q)
    E=zeros(nperiods); H=similar(E); J=similar(E)
    shadowing_survival=similar(E); no_slip_survival=similar(E); joint_survival=similar(E)
    lower=similar(E); upper=similar(E)
    for n in 1:nperiods
        exit_at_risk[n]=count(>=(n),exits)
        slip_at_risk[n]=count(>=(n),slips)
        joint_at_risk[n]=count(>=(n),joint)
        exit_events[n]=count(==(n),exits)
        slip_events[n]=count(==(n),slips)
        joint_events[n]=count(==(n),joint)
        exit_at_risk[n]>0 && (q[n]=exit_events[n]/exit_at_risk[n])
        slip_at_risk[n]>0 && (p[n]=slip_events[n]/slip_at_risk[n])
        joint_at_risk[n]>0 && (conditional_joint_failure[n]=joint_events[n]/joint_at_risk[n])
        E[n]=n==1 ? 0.0 : E[n-1]
        H[n]=n==1 ? 0.0 : H[n-1]
        J[n]=n==1 ? 0.0 : J[n-1]
        !isnan(q[n]) && (E[n]-=log1p(-q[n]))
        !isnan(p[n]) && (H[n]-=log1p(-p[n]))
        !isnan(conditional_joint_failure[n]) && (J[n]-=log1p(-conditional_joint_failure[n]))
        shadowing_survival[n]=count(>(n),exits)/N
        no_slip_survival[n]=count(>(n),slips)/N
        joint_survival[n]=count(>(n),joint)/N
        lower[n]=max(0.0,shadowing_survival[n]+no_slip_survival[n]-1)
        upper[n]=min(shadowing_survival[n],no_slip_survival[n])
    end
    return (; period_index=collect(1:nperiods),tau_end=ends,nreplicas=N,
        exit_at_risk,slip_at_risk,joint_at_risk,exit_events,slip_events,joint_events,
        q,p,E,H,conditional_joint_failure,joint_hazard=J,
        shadowing_survival,no_slip_survival,joint_survival,
        joint_lower=lower,joint_upper=upper,
        exit_censored=isnan.(first_exit_tau),slip_censored=isnan.(first_slip_tau))
end

# Integration fragment for inclusion inside module MobiusStochCanards.
# This fragment requires only Random (Xoshiro, randn) and Julia Base/Threads.
# All grids and deterministic reference differences are prepared serially.

struct _StochGrid
    tau::Vector{Float64}
    steps::Vector{Float64}
    reference::Vector{Float64}
    s::Vector{Float64}
    c::Vector{Float64}
    b::Vector{Float64}
    q::Vector{Float64}
    offset::Vector{Float64}
    monitor::BitVector
    saved_indices::Vector{Int}
    output_index::Vector{Int}
end

function _stoch_grid(grid)
    tau = Float64.(grid.tau)
    n = length(tau)
    n >= 2 && all(isfinite,tau) && all(diff(tau) .> 0) ||
        throw(ArgumentError("Need a finite, strictly increasing stochastic grid"))
    omega = Float64(grid.omega)
    isfinite(omega) && omega > 0 || throw(ArgumentError("omega must be positive and finite"))
    arrays = [Float64.(grid.reference), Float64.(grid.bcoef),
              Float64.(grid.ccoef), Float64.(grid.offset)]
    all(x -> length(x)==n && all(isfinite,x),arrays) ||
        throw(ArgumentError("Reference, bcoef, ccoef and offset must be finite grid-length arrays"))
    monitor = BitVector(grid.monitor)
    length(monitor)==n && any(monitor) || throw(ArgumentError("monitor must select grid points"))
    saved = Int.(grid.saved_indices)
    length(saved)>=2 && first(saved)==1 && last(saved)==n && all(diff(saved) .> 0) ||
        throw(ArgumentError("saved_indices must increase from 1 through the final grid index"))
    out = zeros(Int,n)
    out[saved] .= eachindex(saved)
    ref,b,q,offset = arrays
    return _StochGrid(tau,diff(tau)./omega,ref,sin.(ref),cos.(ref),b,q,
                      offset,monitor,saved,out)
end

function _stoch_inputs(D,weights,nreplicas,save_paths,seed,radius,incoming_variance)
    dd = Float64(D)
    isfinite(dd) && dd >= 0 || throw(ArgumentError("D must be nonnegative and finite"))
    D > 0 && dd == 0 && throw(ArgumentError("D underflows Float64"))
    length(weights)==3 || throw(ArgumentError("weights must have entries for additive, cosine and sine noise"))
    ww = Tuple(Float64.(weights))
    all(w->isfinite(w)&&w>=0,ww) && any(>(0),ww) ||
        throw(ArgumentError("Noise weights must be finite, nonnegative and not all zero"))
    isfinite(radius) && radius > 0 || throw(ArgumentError("radius must be positive and finite"))
    isfinite(incoming_variance) && incoming_variance >= 0 ||
        throw(ArgumentError("incoming_variance must be finite and nonnegative"))
    nreplicas > 0 && 0 <= save_paths <= nreplicas ||
        throw(ArgumentError("Need nreplicas > 0 and 0 <= save_paths <= nreplicas"))
    0 <= seed <= typemax(Int)-nreplicas || throw(ArgumentError("seed is out of range"))
    # sqrt(D)*sqrt(weight), instead of sqrt(D*weight), avoids intermediate underflow.
    amplitudes = ntuple(j->sqrt(2.0)*sqrt(dd)*sqrt(ww[j]),3)
    all(isfinite,amplitudes) || throw(ArgumentError("Noise amplitude overflows Float64"))
    return dd,ww,amplitudes
end

# f(phi_ref+delta)-f(phi_ref), factored to preserve exponentially tiny delta.
@inline function _stoch_drift(delta,s,c,b,q)
    sh,ch = sincos(delta/2)
    return 2*sh*(-b*(s*ch+c*sh)+q*(c*ch-s*sh))
end

# Independent increments are shared by the predictor/corrector of each step.
# Resolve sin/cos(phi_ref+delta) by angle addition, retaining tiny perturbations.
@inline function _stoch_kick(delta,s,c,amplitudes,dw)
    sd,cd = sincos(delta)
    phase_cos = c*cd-s*sd
    phase_sin = s*cd+c*sd
    return amplitudes[1]*dw[1] + amplitudes[2]*phase_cos*dw[2] +
           amplitudes[3]*phase_sin*dw[3]
end

@inline _stoch_dw(rng,h) = (sqrt(h)*randn(rng),sqrt(h)*randn(rng),sqrt(h)*randn(rng))
@inline _stoch_slope(g,i) = -g.b[i]*g.s[i]+g.q[i]*g.c[i]

@inline function _stoch_step(delta,g,i,j,h,amplitudes,dw)
    a0 = _stoch_drift(delta,g.s[i],g.c[i],g.b[i],g.q[i])
    kick0 = _stoch_kick(delta,g.s[i],g.c[i],amplitudes,dw)
    predictor = delta+h*a0+kick0
    a1 = _stoch_drift(predictor,g.s[j],g.c[j],g.b[j],g.q[j])
    kick1 = _stoch_kick(predictor,g.s[j],g.c[j],amplitudes,dw)
    return delta+(h*(a0+a1)+kick0+kick1)/2
end

@inline function _stoch_linear_step(eta,g,i,j,h,amplitudes,dw)
    a0 = _stoch_slope(g,i)*eta
    kick0 = _stoch_kick(0.0,g.s[i],g.c[i],amplitudes,dw)
    predictor = eta+h*a0+kick0
    a1 = _stoch_slope(g,j)*predictor
    kick1 = _stoch_kick(0.0,g.s[j],g.c[j],amplitudes,dw)
    return eta+(h*(a0+a1)+kick0+kick1)/2
end

function _stoch_survival(exits,tau)
    n = length(exits)
    return [count(x->isnan(x)||x>t,exits)/n for t in tau]
end

function _stoch_completion(grid,g)
    hasproperty(grid,:core_radius) || return (;mode=:none,radius=NaN,selected=falses(length(g.tau)))
    mode = hasproperty(grid,:completion_mode) ? Symbol(grid.completion_mode) : :section
    mode in (:section,:continuous) || throw(ArgumentError("completion_mode must be section or continuous"))
    radius = _validated_core_radius(grid.core_radius)
    selected = falses(length(g.tau))
    if mode == :continuous
        selected .= true
    else
        hasproperty(grid,:completion_indices) || throw(ArgumentError("Section completion needs completion_indices"))
        indices = Int.(grid.completion_indices)
        !isempty(indices) && all(i->1<=i<=length(g.tau),indices) && all(diff(indices).>0) ||
            throw(ArgumentError("completion_indices must be nonempty, valid and strictly increasing"))
        selected[indices] .= true
    end
    return (;mode,radius,selected)
end

"""
    stochastic_ensemble(grid,D,weights; nreplicas=256, save_paths=12,
                        seed=1234, radius=0.1, incoming_variance=0.0,
                        threaded=true)

Simulate Stratonovich phase noise with three INDEPENDENT Brownian drivers and
V=(1,cos(phi),sin(phi)); weights are nonnegative variance weights, not amplitudes.
`grid` fields: tau, omega, reference, bcoef, ccoef, offset (periodic reference
minus repelling reference, subtracted in high precision), monitor, saved_indices.
The equation integrated is the exact nonlinear deviation about the supplied
periodic reference. A separate leading linear process uses the same increments.
Both processes start at the same N(0,incoming_variance) displacement. The caller
sets incoming_variance=D*L_in if an externally prepared entrance law is desired.

Stochastic Heun uses one shared increment in predictor and corrector. It converges
to the Stratonovich equation; generic multichannel mixtures have noncommuting
fields, so strong order one is NOT claimed. Refine the grid for exit statistics.
Noise, time, and drift are in physical-time units, dt=Delta_tau/omega.

First exits are detected at EVERY integration node, including the initial point,
even when trajectory saving is sparse. All paths continue after exit. A detected
exit remains a failure after reentry. Crossings between nodes may be missed,
so discrete survival can exceed continuous survival. `exit_tau` and
`repelling_exit_tau` monitor only grid.monitor; `full_exit_tau` monitors the
periodic-orbit tube throughout the entire supplied horizon. `net_turn_mismatch`
is a final lifted displacement diagnostic, not a separatrix crossing count.

Optional grid fields `core_radius`, `completion_mode` (:section by default), and
`completion_indices` enable the separately defined commitment detector. Section
completion is observed only at those nodes, without interpolation. Continuous
completion requires a core radius valid across the entire horizon. The first
observed completion is recorded in first_slip_tau; no event is NaN (right
censoring at the common final horizon). `completion_count`/`slip_count` counts
observed core changes, while `signed_core_change`/`signed_slip_count` is the sum
of changes in committed core index. A section index jump can exceed one and
does not establish the number or times of intermediate completed slips.

Only the first save_paths trajectories are retained. Moment accumulation uses
eight fixed deterministic blocks (independent of available threads). Each path
has its own RNG keyed by seed+replica-1. Saved paths, exits and moments are exactly
reproducible across thread counts for a fixed Julia version, seed, and grid.
`deviation` must be saved separately: phase = reference+deviation can round away
fluctuations smaller than the floating-point spacing of an O(1) phase.
"""
function stochastic_ensemble(grid,D,weights; nreplicas::Integer=256,
        save_paths::Integer=min(12,nreplicas),seed::Integer=1234,radius::Real=0.1,
        incoming_variance::Real=0.0,threaded::Bool=true)
    dd,ww,amplitudes = _stoch_inputs(D,weights,nreplicas,save_paths,seed,radius,incoming_variance)
    g = _stoch_grid(grid)
    completion = _stoch_completion(grid,g)
    nsave = length(g.saved_indices)
    # Each fixed block owns its column, avoiding races and scheduling-dependent sums.
    nblocks = min(8,Int(nreplicas))
    sums = zeros(nsave,nblocks)
    squares = zeros(nsave,nblocks)
    repelling_squares = zeros(nsave,nblocks)
    linear_sums = zeros(nsave,nblocks)
    linear_squares = zeros(nsave,nblocks)
    deviation = Matrix{Float64}(undef,nsave,save_paths)
    linear_deviation = Matrix{Float64}(undef,nsave,save_paths)
    exits = fill(NaN,nreplicas)
    repelling_exits = fill(NaN,nreplicas)
    full_exits = fill(NaN,nreplicas)
    final_deviation = zeros(nreplicas)
    final_linear_deviation = zeros(nreplicas)
    initial_deviation = zeros(nreplicas)
    first_slip_tau = fill(NaN,nreplicas)
    completion_count = zeros(Int,nreplicas)
    signed_core_change = zeros(Int,nreplicas)
    forward_completion_count = zeros(Int,nreplicas)
    backward_completion_count = zeros(Int,nreplicas)
    sigma_in = sqrt(Float64(incoming_variance))

    function save_point(i,r,block,delta,eta)
        k = g.output_index[i]
        k == 0 && return
        sums[k,block] += delta
        squares[k,block] += delta*delta
        repelling_squares[k,block] += (delta+g.offset[i])^2
        linear_sums[k,block] += eta
        linear_squares[k,block] += eta*eta
        if r <= save_paths
            deviation[k,r] = delta
            linear_deviation[k,r] = eta
        end
        return nothing
    end

    function detect(i,r,delta,detector)
        if isnan(full_exits[r]) && abs(delta) >= radius
            full_exits[r] = g.tau[i]
        end
        if g.monitor[i]
            if isnan(exits[r]) && abs(delta) >= radius
                exits[r] = g.tau[i]
            end
            if isnan(repelling_exits[r]) && abs(delta+g.offset[i]) >= radius
                repelling_exits[r] = g.tau[i]
            end
        end
        if detector !== nothing && completion.selected[i]
            direction,fraction = observe!(detector,delta)
            if direction != 0
                completion_count[r] += 1
                signed_core_change[r] += detector.last_jump
                direction>0 ? (forward_completion_count[r]+=1) : (backward_completion_count[r]+=1)
                if isnan(first_slip_tau[r])
                    first_slip_tau[r] = i==1 || completion.mode==:section ? g.tau[i] :
                        g.tau[i-1]+fraction*(g.tau[i]-g.tau[i-1])
                end
            end
        end
        return nothing
    end

    function one_block(block)
        for r in block:nblocks:nreplicas
            rng = Xoshiro(Int(seed)+r-1)
            # Draw even for zero variance so entrance-law changes retain increments.
            delta = sigma_in*randn(rng)
            eta = delta
            detector = completion.mode==:none ? nothing : completion.mode==:section ?
                SectionCommitmentDetector(completion.radius) : CommitmentDetector(completion.radius;q0=delta)
            initial_deviation[r] = delta
            detect(1,r,delta,detector)
            save_point(1,r,block,delta,eta)
            for i in eachindex(g.steps)
                h = g.steps[i]
                dw = _stoch_dw(rng,h)
                delta = _stoch_step(delta,g,i,i+1,h,amplitudes,dw)
                eta = _stoch_linear_step(eta,g,i,i+1,h,amplitudes,dw)
                isfinite(delta) && isfinite(eta) || error("Nonfinite stochastic path $r at grid node $(i+1)")
                detect(i+1,r,delta,detector)
                save_point(i+1,r,block,delta,eta)
            end
            final_deviation[r] = delta
            final_linear_deviation[r] = eta
        end
        return nothing
    end
    if threaded && Threads.nthreads()>1
        Threads.@threads for block in 1:nblocks
            one_block(block)
        end
    else
        for block in 1:nblocks
            one_block(block)
        end
    end
    mean_deviation = vec(sum(sums;dims=2))./nreplicas
    second_moment = vec(sum(squares;dims=2))./nreplicas
    mean_linear = vec(sum(linear_sums;dims=2))./nreplicas
    second_linear = vec(sum(linear_squares;dims=2))./nreplicas
    rms_repelling = sqrt.(vec(sum(repelling_squares;dims=2))./nreplicas)
    correction = nreplicas>1 ? nreplicas/(nreplicas-1) : 0.0
    variance = correction.*max.(0.0,second_moment.-mean_deviation.^2)
    linear_variance = correction.*max.(0.0,second_linear.-mean_linear.^2)
    tau = g.tau[g.saved_indices]
    reference = g.reference[g.saved_indices]
    net_turn_mismatch = [round(Int,x/(2pi)) for x in final_deviation]
    return (;tau,reference,deviation,linear_deviation,
        phase=reference.+deviation,deterministic_offset=g.offset[g.saved_indices],
        mean_deviation,rms=sqrt.(second_moment),variance,rms_repelling,
        mean_linear,linear_rms=sqrt.(second_linear),linear_variance,
        survival=_stoch_survival(exits,tau),
        repelling_survival=_stoch_survival(repelling_exits,tau),
        full_survival=_stoch_survival(full_exits,tau),
        exit_tau=exits,repelling_exit_tau=repelling_exits,full_exit_tau=full_exits,
        initial_deviation,final_deviation,final_linear_deviation,net_turn_mismatch,
        first_slip_tau,completion_count,signed_core_change,forward_completion_count,backward_completion_count,
        slip_count=completion_count,signed_slip_count=signed_core_change,D=dd,weights=ww,
        incoming_variance=Float64(incoming_variance),radius=Float64(radius),
        dt=maximum(g.steps),nreplicas=Int(nreplicas),save_paths=Int(save_paths),seed=Int(seed))
end

"""
    coupled_refinement(fine_grid,D,weights; nreplicas=128,seed=5678,
                       radius=0.1,incoming_variance=0.0,threaded=true)

Brownian-coupled step-halving diagnostic. Every pair of adjacent fine steps is
one coarse step, and each coarse Brownian increment is the SUM of the two fine
increments, independently for every channel. The supplied grid must have an odd
number of nodes, and monitor entry/exit nodes must have odd indices so both
resolutions include the same boundaries. The actual fine intervals need not be
uniform. Comparison is pathwise final RMS/mean-absolute discrepancy plus paired
first-exit survival; no asymptotic convergence order is inferred from two grids.
The deterministic reference must be prepared on fine nodes by the caller.
"""
function coupled_refinement(fine_grid,D,weights; nreplicas::Integer=128,
        seed::Integer=5678,radius::Real=0.1,incoming_variance::Real=0.0,
        threaded::Bool=true)
    dd,ww,amplitudes = _stoch_inputs(D,weights,nreplicas,0,seed,radius,incoming_variance)
    g = _stoch_grid(fine_grid)
    n = length(g.tau)
    isodd(n) || throw(ArgumentError("fine_grid must have odd node count for paired coarsening"))
    runs = findall(g.monitor)
    isodd(first(runs)) && isodd(last(runs)) ||
        throw(ArgumentError("Monitor boundaries must belong to both coupled grids"))
    final_coarse = zeros(nreplicas)
    final_fine = zeros(nreplicas)
    coarse_exit = fill(NaN,nreplicas)
    fine_exit = fill(NaN,nreplicas)
    coarse_repelling_exit = fill(NaN,nreplicas)
    fine_repelling_exit = fill(NaN,nreplicas)
    sigma_in = sqrt(Float64(incoming_variance))
    function detect(i,r,delta,exits,repexits)
        if g.monitor[i]
            isnan(exits[r]) && abs(delta)>=radius && (exits[r]=g.tau[i])
            isnan(repexits[r]) && abs(delta+g.offset[i])>=radius && (repexits[r]=g.tau[i])
        end
        return nothing
    end
    function one_path(r)
        rng = Xoshiro(Int(seed)+r-1)
        fine = sigma_in*randn(rng)
        coarse = fine
        detect(1,r,fine,fine_exit,fine_repelling_exit)
        detect(1,r,coarse,coarse_exit,coarse_repelling_exit)
        for i in 1:2:n-2
            h1,h2 = g.steps[i],g.steps[i+1]
            dw1,dw2 = _stoch_dw(rng,h1),_stoch_dw(rng,h2)
            fine = _stoch_step(fine,g,i,i+1,h1,amplitudes,dw1)
            detect(i+1,r,fine,fine_exit,fine_repelling_exit)
            fine = _stoch_step(fine,g,i+1,i+2,h2,amplitudes,dw2)
            detect(i+2,r,fine,fine_exit,fine_repelling_exit)
            dw = ntuple(j->dw1[j]+dw2[j],3)
            coarse = _stoch_step(coarse,g,i,i+2,h1+h2,amplitudes,dw)
            detect(i+2,r,coarse,coarse_exit,coarse_repelling_exit)
            isfinite(fine) && isfinite(coarse) || error("Nonfinite coupled path $r")
        end
        final_fine[r],final_coarse[r] = fine,coarse
        return nothing
    end
    if threaded && Threads.nthreads()>1
        Threads.@threads for r in 1:nreplicas
            one_path(r)
        end
    else
        for r in 1:nreplicas
            one_path(r)
        end
    end
    discrepancy = final_fine.-final_coarse
    fine_survived = isnan.(fine_exit)
    coarse_survived = isnan.(coarse_exit)
    sf,sc = sum(fine_survived)/nreplicas,sum(coarse_survived)/nreplicas
    paired = Float64.(fine_survived).-Float64.(coarse_survived)
    paired_mean = sum(paired)/nreplicas
    paired_se = nreplicas>1 ? sqrt(sum((paired.-paired_mean).^2)/(nreplicas*(nreplicas-1))) : NaN
    dtfine = maximum(g.steps)
    dtcoarse = maximum(g.steps[1:2:end].+g.steps[2:2:end])
    return (;D=dd,weights=ww,nreplicas=Int(nreplicas),seed=Int(seed),
        dt_coarse=dtcoarse,dt_fine=dtfine,
        final_coarse,final_fine,coarse_exit,fine_exit,
        coarse_repelling_exit,fine_repelling_exit,
        rms_difference=sqrt(sum(abs2,discrepancy)/nreplicas),
        mean_absolute_difference=sum(abs,discrepancy)/nreplicas,
        coarse_rms=sqrt(sum(abs2,final_coarse)/nreplicas),
        fine_rms=sqrt(sum(abs2,final_fine)/nreplicas),
        coarse_survival=sc,fine_survival=sf,
        survival_difference=paired_mean,survival_difference_se=paired_se,
        survival_disagreement_fraction=sum(fine_survived.!=coarse_survived)/nreplicas,
        coarse_repelling_survival=count(isnan,coarse_repelling_exit)/nreplicas,
        fine_repelling_survival=count(isnan,fine_repelling_exit)/nreplicas)
end

# Covariance, high-precision reference preparation, and CSV experiment driver.

"""Leading small-noise covariance with the SIGNED drift derivative.

Returns log V for Var(delta)=D*V, including an entrance variance D*incoming.
On each cell the slope and diffusion intensity are averaged at its endpoints;
the resulting constant-coefficient covariance equation is integrated exactly.
This is a quadrature approximation to V'=2*kappa*V/omega+2*a/omega, not
the covariance of the nonlinear multiplicative SDE at finite D.
"""
function transport_covariance(grid, weights; incoming=0.0, radius=0.1)
    length(weights)==3 && all(x->isfinite(x)&&x>=0,weights) && any(>(0),weights) ||
        throw(ArgumentError("Need three finite nonnegative noise weights, at least one positive"))
    isfinite(incoming) && incoming>=0 || throw(ArgumentError("Invalid entrance covariance"))
    k = -grid.bcoef.*sin.(grid.reference).+grid.ccoef.*cos.(grid.reference)
    a = weights[1] .+ weights[2] .* cos.(grid.reference).^2 .+ weights[3] .* sin.(grid.reference).^2
    n=length(k); K=zeros(n); logV=fill(-Inf,n)
    logV[1]=incoming==0 ? -Inf : log(incoming)
    for i in 1:n-1
        h=(grid.tau[i+1]-grid.tau[i])/grid.omega
        z=h*(k[i]+k[i+1])
        K[i+1]=K[i]+z*grid.omega/2
        abar=(a[i]+a[i+1])/2
        source=abar==0 ? -Inf : log(2h*abar)+_logexprel(z)
        logV[i+1]=_logadd(logV[i]+z,source)
    end
    logL=logV.-2 .*K./grid.omega
    log_D_path=2log(radius)-maximum(logV)
    isfinite(log_D_path) || throw(ArgumentError("Unresolved covariance threshold"))
    D_path=exp(log_D_path)
    D_path>0 && isfinite(D_path) || throw(ArgumentError("D_path outside Float64 range; shorten leg or increase omega"))
    return (;k,a,K,logV,logL,D_path,log_D_path)
end

function _segments_grid(breaks,omega,dt)
    points=sort(unique(Float64.(_big.(breaks))))
    all(isfinite,points) && length(points)>=2 && omega>0 && dt>0 ||
        throw(ArgumentError("Invalid grid endpoints, omega or dt"))
    tau=[points[1]]
    for (lo,hi) in zip(points[1:end-1],points[2:end])
        n=max(1,ceil(Int,(hi-lo)/(omega*dt)))
        append!(tau,collect(range(lo,hi;length=n+1))[2:end])
    end
    return tau
end

_save_indices(n,nsave)=unique(round.(Int,range(1,n;length=min(n,nsave))))

function _local_grid(model,omega,reference,tin,tend,dt,nsave; orbit=nothing,shift=0,precision_bits=256,tau_nodes=nothing)
    setprecision(BigFloat,precision_bits) do
        tau=tau_nodes===nothing ? _segments_grid([tin,tend],Float64(omega),dt) : Float64.(tau_nodes)
        m=_parameters(model); om=_big(omega)
        ts=_big.(tau); ts[1]=_big(tin); ts[end]=_big(tend)
        R=[reference(t)[1]+shift for t in ts]
        phase=orbit===nothing ? R : [_phase(orbit,t) for t in ts]
        offset=Float64.(phase.-R)
        bc=[_coefficients(m,t) for t in ts]
        base=(;tau,omega=Float64(om),reference=Float64.(phase),
            bcoef=Float64.([v[2] for v in bc]),ccoef=Float64.([v[3] for v in bc]),
            offset,monitor=trues(length(tau)),saved_indices=_save_indices(length(tau),nsave))
        repelling=merge(base,(;reference=Float64.(R),offset=zeros(length(tau))))
        K0=Float64.([reference(t)[2]-reference(ts[1])[2] for t in ts])
        return base,repelling,K0
    end
end

function _prepared_reference(model,omega,tin,anchor,digits,bits)
    setprecision(BigFloat,bits) do
        m=_parameters(model); om=_big(omega); lo=_big(tin); hi=_big(anchor)
        _regular_hyperbolic(m,lo,hi)
        _,seed=_repelling_seed(m,hi,om)
        _slope(m,seed,hi)>0 || throw(ArgumentError("Prepared reference anchor is not repelling"))
        sol=_checked_solve(ODEProblem(_repelling_reference!,BigFloat[seed,0,0],
                          (hi,lo),(m,om)),BigFloat(10)^(-digits);dense=true)
        return sol
    end
end

# The unstable partner is needed for basin geometry, not for a second canard test.
function _unstable_partner(orbit)
    setprecision(BigFloat,orbit.precision_bits) do
        m=_parameters(orbit.model); om=orbit.omega; t0=orbit.tau0; T=_period()
        q=orbit.halftrace; lambda=inv(q+sign(q)*sqrt(q*q-1))
        initial=_eigenphase(orbit.wkb.M,lambda)
        tol=BigFloat(10)^(-orbit.digits)
        sol=_checked_solve(ODEProblem(_phase_log!,BigFloat[initial,0],(t0+T,t0),(m,om)),tol;dense=true)
        closure=abs(sol(t0+T)[1]-sol(t0)[1]-orbit.winding*T)
        multiplier=abs(sol(t0+T)[2]-sol(t0)[2]+2log(abs(lambda)))
        max(closure,multiplier)<BigFloat("1e-8") || error("Unstable partner verification failed")
        return (;solution=sol,tau0=t0,winding=orbit.winding,closure_error=closure,multiplier_error=multiplier)
    end
end

"""Choose a numerically resolved full-period core, or a section fallback.
For exact ordered lifts, |d log(gap)/d tau|<=M/omega. Nearest-point sampling
therefore gives gap>=sample_min*exp(-M*sample_step/(2omega)). The numerical
phase-error allowance below is estimated from refinement and closure, so the
result is a conservative numerical bound, not an interval-arithmetic proof.
"""
function _select_completion(model,omega,source,fraction;requested="auto",reference_error=0.0)
    requested in ("auto","continuous","section") || throw(ArgumentError("Unknown completion_mode"))
    meta=Dict{String,Any}(source)
    m=_parameters(model); om=Float64(_big(omega))
    A=abs(Float64(m.A));B=abs(Float64(m.B))
    M=m.kind==:rsj ? 1.0 : m.kind==:theta ? 1+A+B : 1+2(A+B)
    sample_step=Float64(get(meta,"gap_sample_step",2pi/2000))
    partner_error=abs(Float64(_big(meta["partner_closure_error"])))
    sampled_gap=Float64(meta["sampled_min_period_gap"])
    all(isfinite,(om,M,sample_step,partner_error,reference_error,sampled_gap)) &&
        om>0 && M>0 && 0<sample_step<=2pi && reference_error>=0 && 0<=sampled_gap<=pi ||
        throw(ArgumentError("Invalid gap geometry or numerical error allowance"))
    allowance=10*(Float64(reference_error)+partner_error)
    lower=0.5*max(0.0,sampled_gap-allowance)*exp(-M*sample_step/(2om))
    section_radius=stable_core_radius(meta["basin_gap"];fraction,reference_error)
    continuous_radius=try
        stable_core_radius(lower;fraction,reference_error)
    catch err
        err isa ArgumentError || rethrow()
        requested=="continuous" && rethrow()
        NaN
    end
    mode=requested=="section" || !isfinite(continuous_radius) ? "section" : "continuous"
    meta["requested_mode"]=requested;meta["mode"]=mode
    meta["radius"]=mode=="continuous" ? continuous_radius : section_radius
    meta["section_radius"]=section_radius
    meta["gap_sample_step"]=sample_step;meta["gap_lipschitz_M"]=M
    meta["gap_error_allowance"]=allowance;meta["gap_safety_factor"]=.5
    meta["estimated_global_gap_lower_bound"]=lower
    meta["gap_bound_status"]="Analytic sampling inequality with estimated numerical phase errors; not a rigorous ODE enclosure"
    meta["event"]=mode=="continuous" ?
        "First arrival in an adjacent lifted stable core detected from consecutive integration nodes; core radius fits the estimated full-period basin gap, event time interpolated within its sampled bracket" :
        "First observed arrival inside a different lifted stable core at the fixed forcing section; delayed and censored relative to continuous completed slips"
    return meta
end

function _persistence_grid(orbit,budget,noise_end,dt,nsave,nperiods,core_fraction;
        completion_mode="auto",core_geometry=nothing)
    setprecision(BigFloat,orbit.precision_bits) do
        m=_parameters(orbit.model);T=_period()
        if core_geometry===nothing
            partner=_unstable_partner(orbit)
            candidates=collect(range(orbit.tau0,orbit.tau0+T;length=2001))[1:end-1]
            gaps=[min(mod(_phase(partner,t)-_phase(orbit,t),T),mod(_phase(orbit,t)-_phase(partner,t),T)) for t in candidates]
            eligible=[_slope(m,_phase(orbit,t),t)<0 for t in candidates]
            any(eligible) || error("No attracting section for a completion core")
            idx=argmax([eligible[i] ? gaps[i] : -one(T) for i in eachindex(gaps)])
            geometry=Dict("tau_core"=>Float64(candidates[idx]),"basin_gap"=>Float64(gaps[idx]),
                "sampled_min_period_gap"=>Float64(minimum(gaps)),"partner_closure_error"=>string(partner.closure_error),
                "partner_multiplier_error"=>string(partner.multiplier_error),"gap_sample_step"=>Float64(T/2000))
        else
            geometry=core_geometry
        end
        metadata=_select_completion(orbit.model,orbit.omega,geometry,core_fraction;
            requested=completion_mode,reference_error=Float64(orbit.refinement_error))
        core=_big(metadata["tau_core"]);radius=metadata["radius"]
        lo=Float64(core); Tf=2pi; om=Float64(orbit.omega)
        a=Float64(budget.tau_in); b=Float64(noise_end)
        aa=lo+mod(a-lo,Tf); bb=aa+b-a
        breaks=[lo,lo+Tf,aa]
        bb<lo+Tf ? push!(breaks,bb) : append!(breaks,[lo+(bb-lo-Tf)])
        base=_segments_grid(breaks,om,dt)
        phis=BigFloat[]; offsets=Float64[]; bs=Float64[]; cs=Float64[]; monitor=Bool[]
        for t in base
            tt=_big(t); phi=_phase(orbit,tt)
            local_t=budget.tau_in+mod(tt-budget.tau_in,T)
            # Exact breakpoints can round a fraction of an ulp across the section.
            tol=BigFloat("1e-12")
            abs(local_t-budget.tau_in-T)<tol && (local_t=budget.tau_in)
            watched=_big(a)-tol<=local_t<=_big(b)+tol
            if watched
                local_t=clamp(local_t,budget.tau_in,_big(noise_end))
                offset=_phase(orbit,local_t)-budget.solution(local_t)[1]-budget.phase_shift
            else
                offset=zero(T)
            end
            co=_coefficients(m,tt)
            push!(phis,phi);push!(offsets,Float64(offset));push!(bs,Float64(co[2]));push!(cs,Float64(co[3]));push!(monitor,watched)
        end
        nbase=length(base)-1
        tau=Float64[]; ref=Float64[]; off=Float64[]; bc=Float64[]; cc=Float64[]; mon=Bool[]
        for n in 0:nperiods-1
            append!(tau,base[1:end-1].+n*Tf)
            append!(ref,Float64.(phis[1:end-1].+n*orbit.winding*T))
            append!(off,offsets[1:end-1]);append!(bc,bs[1:end-1]);append!(cc,cs[1:end-1]);append!(mon,monitor[1:end-1])
        end
        push!(tau,lo+nperiods*Tf);push!(ref,Float64(phis[1]+nperiods*orbit.winding*T))
        push!(off,offsets[1]);push!(bc,bs[1]);push!(cc,cs[1]);push!(mon,monitor[1])
        completion_indices=collect(1:nbase:length(tau))
        saved_indices=sort(unique(vcat(_save_indices(length(tau),nsave),completion_indices)))
        grid=(;tau,omega=om,reference=ref,bcoef=bc,ccoef=cc,offset=off,monitor=BitVector(mon),
            saved_indices,completion_indices,core_radius=radius,completion_mode=Symbol(metadata["mode"]))
        return grid,metadata
    end
end

function _keys(table,allowed,where)
    table isa AbstractDict || throw(ArgumentError("$where must be a table"))
    extra=setdiff(collect(keys(table)),allowed)
    isempty(extra) || throw(ArgumentError("Unknown $where keys: $(join(extra,", "))"))
end
function _num(x,name;positive=false,nonnegative=false)
    x isa Bool && throw(ArgumentError("$name must be numerical"))
    y=try Float64(_big(x)) catch; throw(ArgumentError("$name must be numerical")) end
    isfinite(y) && (!positive||y>0) && (!nonnegative||y>=0) || throw(ArgumentError("Invalid $name"))
    return y
end
function _int(x,name,lo)
    x isa Integer && !(x isa Bool) && x>=lo || throw(ArgumentError("$name must be integer >= $lo"))
    return Int(x)
end
function _positive_list(x,name)
    x isa AbstractVector && !isempty(x) || throw(ArgumentError("$name must be a nonempty array"))
    values=[_num(v,name;positive=true) for v in x]
    length(unique(values))==length(values) || throw(ArgumentError("Duplicate $name values"))
    return values
end

"""Read a strict TOML preset. The model's A/B stay fixed when omega is changed.
The frequency scan prepares a local repeller at each omega; it never claims
that the same fixed A/B has a periodic canard at every scan frequency.
"""
function load_config(path::AbstractString;omega=nothing,smoke=false,output=nothing)
    raw=TOML.parsefile(path)
    _keys(raw,["omega","model","orbit","budget","noise","channels","frequency","persistence","output"],"root")
    mt=raw["model"];_keys(mt,["kind","A","B"],"model")
    name=mt["kind"];name in ("RSJ","ThetaNeuron","G2") || throw(ArgumentError("Unknown model"))
    model=Model(name,mt["A"],mt["B"]);_num(mt["A"],"A");_num(mt["B"],"B")
    om=omega===nothing ? raw["omega"] : omega;_num(om,"omega";positive=true)
    ot=get(raw,"orbit",Dict());_keys(ot,["nsamples","digits","precision_bits","shadow_tol","min_span","kappa_min","validation_tol"],"orbit")
    orbit=(;nsamples=_int(get(ot,"nsamples",2001),"orbit.nsamples",101),digits=_int(get(ot,"digits",26),"digits",16),
        precision_bits=_int(get(ot,"precision_bits",192),"precision_bits",128),
        shadow_tol=_num(get(ot,"shadow_tol",.3),"shadow_tol";positive=true),
        min_span=_num(get(ot,"min_span",.5),"min_span";positive=true),
        kappa_min=_num(get(ot,"kappa_min",.2),"kappa_min";positive=true),
        validation_tol=_num(get(ot,"validation_tol",1e-7),"validation_tol";positive=true),verify=true)
    bt=raw["budget"];_keys(bt,["tau_in","tau_end","tau_anchor","tau_target","noise_end","radius","nsamples"],"budget")
    budget=(;tau_in=bt["tau_in"],tau_end=bt["tau_end"],tau_anchor=bt["tau_anchor"],tau_target=get(bt,"tau_target",bt["tau_end"]),
        radius=_num(get(bt,"radius",.15),"radius";positive=true),nsamples=_int(get(bt,"nsamples",1001),"budget.nsamples",101))
    noise_end=_num(bt["noise_end"],"noise_end")
    _num(budget.tau_in,"tau_in")<noise_end<=_num(budget.tau_end,"tau_end")< _num(budget.tau_anchor,"anchor") || throw(ArgumentError("Invalid budget sections"))
    nt=get(raw,"noise",Dict());_keys(nt,["ratios","replicas","dt","nsave","saved_paths","seed","threaded","incoming_covariance"],"noise")
    replicas=_int(get(nt,"replicas",400),"replicas",2)
    saved_paths=_int(get(nt,"saved_paths",8),"saved_paths",0);saved_paths<=replicas || throw(ArgumentError("saved_paths exceeds replicas"))
    threaded=get(nt,"threaded",true);threaded isa Bool || throw(ArgumentError("threaded must be boolean"))
    noise=(;replicas=smoke ? min(replicas,16) : replicas,dt=_num(get(nt,"dt",.005),"dt";positive=true),
        nsave=smoke ? 101 : _int(get(nt,"nsave",301),"nsave",3),saved_paths=min(saved_paths,smoke ? 16 : replicas),
        seed=_int(get(nt,"seed",1234),"seed",0),threaded,
        incoming=_num(get(nt,"incoming_covariance",0),"incoming_covariance";nonnegative=true),
        ratios=sort(_positive_list(get(nt,"ratios",[.01,.1,1,10]),"noise.ratios")))
    ct=get(raw,"channels",Dict("additive"=>[1,0,0],"cosine"=>[0,1,0],"sine"=>[0,0,1]))
    ct isa AbstractDict && !isempty(ct) || throw(ArgumentError("channels must be a nonempty table"))
    channels=Pair{String,Vector{Float64}}[]
    for key in sort(collect(keys(ct));by=x->x=="additive" ? "0" : x)
        occursin(r"^[A-Za-z][A-Za-z0-9_]*$",key) || throw(ArgumentError("Unsafe channel name"))
        length(ct[key])==3 || throw(ArgumentError("Each channel case needs three weights"))
        weights=[_num(v,"channel weight";nonnegative=true) for v in ct[key]]
        any(>(0),weights) || throw(ArgumentError("Empty channel intensity"))
        push!(channels,key=>weights)
    end
    ft=get(raw,"frequency",Dict());_keys(ft,["omegas","ratios","radius","replicas","enabled"],"frequency")
    f_enabled=get(ft,"enabled",true);f_enabled isa Bool || throw(ArgumentError("frequency.enabled must be boolean"))
    freq_om=sort(_positive_list(get(ft,"omegas",[.2,.15,.1,.075,.05]),"frequency.omegas");rev=true)
    frequency=(;enabled=f_enabled,omegas=smoke ? freq_om[[1,end]] : freq_om,
        ratios=sort(_positive_list(get(ft,"ratios",[.1,.3,1,3,10]),"frequency.ratios")),
        radius=_num(get(ft,"radius",.05),"frequency.radius";positive=true),
        replicas=smoke ? 16 : _int(get(ft,"replicas",400),"frequency.replicas",2))
    pt=get(raw,"persistence",Dict());_keys(pt,["enabled","periods","replicas","ratios","nsave","core_fraction","completion_mode"],"persistence")
    p_enabled=get(pt,"enabled",true);p_enabled isa Bool || throw(ArgumentError("persistence.enabled must be boolean"))
    persistence=(;enabled=p_enabled,periods=smoke ? 2 : _int(get(pt,"periods",12),"persistence.periods",1),
        replicas=smoke ? 16 : _int(get(pt,"replicas",400),"persistence.replicas",2),
        ratios=sort(_positive_list(get(pt,"ratios",[.01,.1,1]),"persistence.ratios")),
        nsave=smoke ? 301 : _int(get(pt,"nsave",2401),"persistence.nsave",3),
        core_fraction=_num(get(pt,"core_fraction",.1),"core_fraction";positive=true),
        completion_mode=get(pt,"completion_mode","auto"))
    persistence.core_fraction<.5 || throw(ArgumentError("core_fraction must be < 1/2"))
    persistence.completion_mode in ("auto","continuous","section") || throw(ArgumentError("Invalid completion_mode"))
    out=get(raw,"output",Dict());_keys(out,["directory"],"output")
    directory=output===nothing ? get(out,"directory",joinpath("data",name)) : output
    directory isa AbstractString && !isempty(strip(directory)) || throw(ArgumentError("Invalid output directory"))
    smoke && output===nothing && (directory*="_smoke")
    directory=isabspath(directory) ? normpath(directory) : normpath(joinpath(dirname(abspath(path)),directory))
    return (;model,name,omega=om,orbit,budget,noise_end,noise,channels,frequency,persistence,directory,smoke,raw,source=abspath(path))
end

function _csvfile(f,path,header)
    open(path,"w") do io
        println(io,header); f(io)
    end
end
_row(io,values)=println(io,join(values,','))
function _wilson(k,n)
    z=1.959963984540054;p=k/n;den=1+z*z/n
    center=(p+z*z/(2n))/den;half=z*sqrt(p*(1-p)/n+z*z/(4n*n))/den
    return k==0 ? 0.0 : max(0.0,center-half), k==n ? 1.0 : min(1.0,center+half)
end
function _case_id(channel,index)
    return "$(channel)_$(lpad(index,2,'0'))"
end
function _export_paths(io,id,channel,D,result)
    for r in 1:result.save_paths,i in eachindex(result.tau)
        _row(io,(id,channel,D,r,result.tau[i],result.reference[i],result.deviation[i,r],
            result.linear_deviation[i,r],result.deterministic_offset[i]))
    end
end

function _export_passages(c,orbit,budget,grid,rgrid,K0,ios)
    add=transport_covariance(rgrid,[1.,0,0];incoming=c.noise.incoming,radius=c.budget.radius)
    Ds=vcat(0.,c.noise.ratios.*add.D_path)
    for (chidx,(channel,weights)) in enumerate(c.channels)
        covR=transport_covariance(rgrid,weights;incoming=c.noise.incoming,radius=c.budget.radius)
        cov=transport_covariance(grid,weights;incoming=c.noise.incoming,radius=c.budget.radius)
        margin=c.budget.radius.-abs.(grid.offset)
        Dmargin=any(margin.<=0) ? 0. : exp(minimum(2log.(margin).-covR.logV))
        for i in grid.saved_indices
            _row(ios.cov,(channel,grid.tau[i],covR.a[i],covR.K[i],covR.logV[i],covR.logL[i],cov.logV[i],covR.D_path,Dmargin))
        end
        for (j,D) in enumerate(Ds)
            id=_case_id(channel,j)
            println("$(c.name): passage $id, D=$D")
            result=stochastic_ensemble(grid,D,weights;nreplicas=c.noise.replicas,save_paths=c.noise.saved_paths,
                seed=c.noise.seed+10000chidx,radius=c.budget.radius,incoming_variance=D*c.noise.incoming,threaded=c.noise.threaded)
            nex=count(isfinite,result.exit_tau); nr=count(isfinite,result.repelling_exit_tau)
            # Terminal displacement about the periodic orbit: distinct from first exit.
            kt=count(x->abs(x)>=c.budget.radius,result.final_deviation)
            kl=count(x->abs(x)>=c.budget.radius,result.final_linear_deviation)
            ci=_wilson(kt,result.nreplicas);vp=D==0 ? 0. : exp(log(D)+cov.logV[end])
            _row(ios.summary,(id,channel,D,D/covR.D_path,result.nreplicas,nex,nr,kt,kl,
                result.variance[end],result.linear_variance[end],vp,result.mean_deviation[end],result.mean_linear[end],
                covR.D_path,Dmargin,1-nex/result.nreplicas,1-nr/result.nreplicas,kt/result.nreplicas,ci...))
            for (k,i) in enumerate(grid.saved_indices)
                v=D==0 ? 0. : exp(log(D)+cov.logV[i])
                noise_budget=D==0 || covR.logL[i]==-Inf ? Inf : -grid.omega*(log(D)+covR.logL[i])/2
                effective=min(Float64(budget.canard_budget),noise_budget)+grid.omega*log(c.budget.radius)
                _row(ios.stats,(id,channel,D,result.tau[k],grid.offset[i],result.mean_deviation[k],result.variance[k],
                    result.linear_variance[k],v,result.rms_repelling[k],result.survival[k],result.repelling_survival[k],covR.logV[i],effective))
            end
            _export_paths(ios.paths,id,channel,D,result)
            for r in 1:result.nreplicas
                _row(ios.exits,(id,channel,D,r,result.exit_tau[r],result.repelling_exit_tau[r],result.final_deviation[r],result.final_linear_deviation[r]))
            end
        end
    end
    return add.D_path
end

function _export_frequency(c,io)
    c.frequency.enabled || return
    constants=Dict{String,Float64}()
    for (oidx,omega) in enumerate(c.frequency.omegas)
        println("$(c.name): prepared local repeller at omega=$omega (no periodic-canard claim)")
        bits=c.orbit.precision_bits+64
        ref=_prepared_reference(c.model,omega,c.budget.tau_in,c.budget.tau_anchor,c.orbit.digits+8,bits)
        grid,rgrid,K0=_local_grid(c.model,omega,ref,c.budget.tau_in,c.noise_end,c.noise.dt,3;precision_bits=bits)
        covariances=[transport_covariance(grid,w;radius=c.frequency.radius) for (_,w) in c.channels]
        all(all(cov.k.>0) for cov in covariances) || error("Prepared passage is not repelling")
        for (chidx,((channel,weights),cov)) in enumerate(zip(c.channels,covariances))
            oidx==1 && (constants[channel]=.01cov.D_path/omega^2)
            cases=vcat([("ratio",ratio,ratio*cov.D_path,c.frequency.radius) for ratio in c.frequency.ratios],
                       [("algebraic",NaN,constants[channel]*omega^2,c.frequency.radius),
                        ("radius_half",1.0,.25cov.D_path,c.frequency.radius/2)])
            for (j,(policy,ratio,D,radius)) in enumerate(cases)
                result=stochastic_ensemble(grid,D,weights;nreplicas=c.frequency.replicas,save_paths=0,
                    seed=c.noise.seed+100000+10000chidx+100oidx,radius,threaded=c.noise.threaded)
                kt=count(x->abs(x)>=radius,result.final_deviation)
                kl=count(x->abs(x)>=radius,result.final_linear_deviation)
                ci=_wilson(kt,result.nreplicas)
                local_D_path=cov.D_path*(radius/c.frequency.radius)^2
                _row(io,(channel,omega,policy,ratio,D,local_D_path,K0[end],cov.K[end],radius,
                    result.nreplicas,count(isfinite,result.exit_tau),kt,kl,kt/result.nreplicas,ci...,
                    result.variance[end],result.linear_variance[end],exp(log(D)+cov.logV[end]),result.mean_deviation[end]))
            end
        end
    end
end

function _export_persistence(c,orbit,budget,Dscale,ios;core_geometry=nothing)
    c.persistence.enabled || return Dict("enabled"=>false)
    println("$(c.name): constructing the full-period reference and resolved completion section")
    grid,metadata=_persistence_grid(orbit,budget,c.noise_end,c.noise.dt,c.persistence.nsave,c.persistence.periods,c.persistence.core_fraction;
        completion_mode=c.persistence.completion_mode,core_geometry)
    # Continuous upstream noise can be much more damaging than fresh noise at
    # the local entrance. Use its transported covariance to set a visible range.
    baseline=transport_covariance(grid,[1.,0,0];radius=c.budget.radius)
    monitored=findall(grid.monitor)
    margins=c.budget.radius.-abs.(grid.offset[monitored])
    all(margins.>0) || error("No strict deterministic margin on the repeated monitored leg")
    logscale=minimum(2log.(margins).-baseline.logV[monitored])
    persistence_Dscale=exp(logscale)
    isfinite(persistence_Dscale) && persistence_Dscale>0 || error("Persistence noise scale is unresolved")
    metadata["D_scale"]=persistence_Dscale
    metadata["noise_scale_definition"]="Minimum squared remaining deterministic tube margin divided by full-horizon additive covariance, over monitored nodes; all channels use the same physical D list"
    for (chidx,(channel,weights)) in enumerate(c.channels)
        cov=transport_covariance(grid,weights;radius=c.budget.radius)
        for (j,ratio) in enumerate(vcat(0.,c.persistence.ratios))
            D=ratio*persistence_Dscale;id=_case_id(channel,j)
            println("$(c.name): persistence $id, $(c.persistence.periods) periods, D=$D")
            result=stochastic_ensemble(grid,D,weights;nreplicas=c.persistence.replicas,
                save_paths=min(c.noise.saved_paths,c.persistence.replicas),seed=c.noise.seed+200000+10000chidx,
                radius=c.budget.radius,threaded=c.noise.threaded)
            haz=hazard_summary(result.repelling_exit_tau,result.first_slip_tau;
                start_tau=grid.tau[1],nperiods=c.persistence.periods)
            for i in 1:c.persistence.periods
                _row(ios.summary,(id,channel,D,i,haz.tau_end[i],result.nreplicas,haz.exit_at_risk[i],haz.slip_at_risk[i],
                    haz.exit_events[i],haz.slip_events[i],haz.q[i],haz.p[i],haz.E[i],haz.H[i],
                    haz.shadowing_survival[i],haz.no_slip_survival[i],haz.joint_survival[i],haz.joint_lower[i],haz.joint_upper[i]))
            end
            for (k,i) in enumerate(grid.saved_indices)
                v=D==0 ? 0. : exp(log(D)+cov.logV[i])
                _row(ios.stats,(id,channel,D,grid.tau[i],result.mean_deviation[k],result.variance[k],result.linear_variance[k],
                    v,result.survival[k],result.repelling_survival[k],result.full_survival[k]))
            end
            _export_paths(ios.paths,id,channel,D,result)
            for r in 1:result.nreplicas
                _row(ios.exits,(id,channel,D,r,result.repelling_exit_tau[r],result.exit_tau[r],result.full_exit_tau[r],
                    result.first_slip_tau[r],result.final_deviation[r]))
            end
        end
    end
    return metadata
end

function _open_tables(f,directory,specs)
    handles=IO[]
    try
        for (filename,header) in specs
            io=open(joinpath(directory,filename),"w");push!(handles,io);println(io,header)
        end
        return f(handles)
    finally
        foreach(close,handles)
    end
end

function run_config(config)
    c=config isa AbstractString ? load_config(config) : config
    (!ispath(c.directory)||(isdir(c.directory)&&isempty(readdir(c.directory)))) ||
        throw(ArgumentError("Output must be new or empty: $(c.directory); use --out=..."))
    println("$(c.name): constructing and verifying the matched periodic canard at omega=$(c.omega)")
    orbit=canard_orbit(c.model,c.omega;c.orbit...)
    budget=wkb_budget(orbit;c.budget...)
    grid,rgrid,K0=_local_grid(c.model,orbit.omega,budget.solution,budget.tau_in,c.noise_end,c.noise.dt,c.noise.nsave;
        orbit,shift=budget.phase_shift,precision_bits=orbit.precision_bits)
    mkpath(c.directory)
    _csvfile(joinpath(c.directory,"deterministic.csv"),"tau,phase,attracting,repelling") do io
        branches=slow_branches(orbit.trajectory[:,1],c.model)
        for i in axes(orbit.trajectory,1)
            _row(io,(orbit.trajectory[i,1],orbit.trajectory[i,2],branches[i,2],branches[i,3]))
        end
    end
    _csvfile(joinpath(c.directory,"budget.csv"),"tau,R,phase,offset,K0,Komega,entry_budget,exit_level") do io
        for i in eachindex(budget.tau)
            _row(io,(budget.tau[i],budget.reference[i],budget.orbit_phase[i],budget.deterministic_offset[i],
                budget.K[i],budget.exact_growth_action[i],budget.canard_budget,budget.exit_level))
        end
    end
    paths="case,channel,D,replica,tau,reference,deviation,linear_deviation,offset"
    Dscale=_open_tables(c.directory,[
        "passage_covariance.csv"=>"channel,tau,a_R,K_R,logV_R,logL_R,logV_orbit,D_path,D_margin",
        "passage_summary.csv"=>"case,channel,D,R,nreplicas,exit_count,repelling_exit_count,terminal_count,terminal_linear_count,variance,linear_variance,predicted_variance,mean,linear_mean,D_path,D_margin,survival,repelling_survival,terminal_probability,terminal_lower,terminal_upper",
        "passage_statistics.csv"=>"case,channel,D,tau,offset,mean,variance,linear_variance,predicted_variance,rms_repelling,survival,repelling_survival,logV_R,effective_budget",
        "passage_paths.csv"=>paths,
        "passage_exits.csv"=>"case,channel,D,replica,orbit_exit_tau,repelling_exit_tau,final_deviation,final_linear_deviation"]) do io
        _export_passages(c,orbit,budget,grid,rgrid,K0,(;cov=io[1],summary=io[2],stats=io[3],paths=io[4],exits=io[5]))
    end
    _csvfile(joinpath(c.directory,"refinement.csv"),REFINEMENT_HEADER) do io
        _export_refinement(c,orbit,budget,grid,Dscale,io)
    end
    _csvfile(joinpath(c.directory,"frequency.csv"),"channel,omega,policy,ratio,D,D_path,K0,Komega,radius,nreplicas,exit_count,terminal_count,terminal_linear_count,terminal_probability,terminal_lower,terminal_upper,variance,linear_variance,predicted_variance,mean") do io
        _export_frequency(c,io)
    end
    completion=_open_tables(c.directory,[
        "persistence_summary.csv"=>"case,channel,D,period,tau_end,nreplicas,exit_at_risk,slip_at_risk,exit_events,slip_events,q,p,E,H,shadow_survival,no_slip_survival,joint_survival,joint_lower,joint_upper",
        "persistence_statistics.csv"=>"case,channel,D,tau,mean,variance,linear_variance,predicted_variance,survival,repelling_survival,full_survival",
        "persistence_paths.csv"=>paths,
        "persistence_exits.csv"=>"case,channel,D,replica,shadow_exit_tau,orbit_exit_tau,full_orbit_exit_tau,first_slip_tau,final_deviation"]) do io
        _export_persistence(c,orbit,budget,Dscale,(;summary=io[1],stats=io[2],paths=io[3],exits=io[4]))
    end
    metadata=Dict("model"=>c.name,"omega"=>string(c.omega),"A"=>c.model.A,"B"=>c.model.B,
        "halftrace"=>string(orbit.halftrace),"winding"=>orbit.winding,"log_multiplier"=>string(orbit.log_multiplier),
        "orbit_refinement_error"=>string(orbit.refinement_error),"direct_transfer_error"=>string(orbit.direct_transfer_error),
        "reference_sensitivity_entry"=>string(budget.reference_sensitivity_entry),"d_in"=>string(budget.d_in),
        "additive_D_path"=>Dscale,"completion"=>completion,"config"=>c.raw,
        "actual"=>Dict("smoke"=>c.smoke,"replicas"=>c.noise.replicas,"frequency_replicas"=>c.frequency.replicas,
            "persistence_replicas"=>c.persistence.replicas,"periods"=>c.persistence.periods,"dt_max"=>maximum(diff(grid.tau))/grid.omega,
            "frequency_omegas"=>c.frequency.omegas),
        "runtime"=>Dict("julia"=>string(VERSION),"threads"=>Threads.nthreads(),"DifferentialEquations"=>string(pkgversion(DifferentialEquations))),
        "noise_convention"=>"Independent Stratonovich fields (1, cos(phi), sin(phi)); amplitudes sqrt(2D*weight); tau=omega*t",
        "terminal_event"=>"Absolute final displacement from the deterministic reference >= radius; distinct from sampled first exit",
        "shadow_event"=>"First sampled exit from selected repelling-reference tubes; repeated without noise or covariance resets",
        "frequency_event"=>"Prepared local repeller, zero deterministic mismatch and entrance variance; no assertion of periodic canards away from the configured omega")
    open(joinpath(c.directory,"metadata.toml"),"w") do io;TOML.print(io,metadata);end
    cp(c.source,joinpath(c.directory,"config.toml"))
    write(joinpath(c.directory,"COMPLETED"),"All configured experiments completed successfully.\n")
    println("Completed $(c.directory)")
    return (;directory=c.directory,orbit,budget,Dscale,completion)
end

function main(args=ARGS)
    if isempty(args)||"--help" in args
        println("Usage: julia --threads=auto MobiusStochCanards.jl MODEL.toml [--omega=0.2] [--out=directory] [--smoke]")
        return nothing
    end
    path=args[1];omega=nothing;output=nothing;smoke=false
    for arg in args[2:end]
        if arg=="--smoke";smoke=true
        elseif startswith(arg,"--omega=");omega=split(arg,'=';limit=2)[2]
        elseif startswith(arg,"--out=");output=split(arg,'=';limit=2)[2]
        else;throw(ArgumentError("Unknown argument: $arg"))
        end
    end
    return run_config(load_config(path;omega,smoke,output))
end

# Included after experiment_core.jl in MobiusStochCanards.

const REFINEMENT_HEADER = "channel,D,nreplicas,dt_coarse,dt_fine,coarse_rms,fine_rms,rms_difference,relative_rms_difference,mean_absolute_difference,coarse_survival,fine_survival,survival_difference,survival_difference_se,survival_disagreement_fraction,coarse_repelling_survival,fine_repelling_survival,coarse_unit_variance,fine_unit_variance,covariance_relative_error,D_small,small_nreplicas,predicted_small_variance,observed_linear_variance,observed_nonlinear_variance,linear_variance_relative_error,linear_variance_gaussian_z,nonlinear_to_linear_variance_ratio,linear_mean_z,nonlinear_mean_z"

"""
    _export_refinement(c,orbit,budget,grid,Dscale,io)

Validate time resolution using the already verified actual periodic canard.
Each original interval is split into two, and deterministic reference values
are evaluated anew at the added nodes. No orbit calibration is repeated.
For every configured noise case and a cosine+sine mixture, compare nonlinear
paths at D=Dscale using Brownian increments coupled independently by channel.
Export terminal path discrepancy and paired first-exit differences; this is a
resolution diagnostic, not an inference of convergence order or a proof that
between-node first exits are resolved. Pure-cosine + pure-sine noise is included
as a noncommuting two-driver test, even when the main cases are single-channel.

Also compare coarse/fine covariance quadrature along the actual periodic orbit
and simulate a leading linear companion at D_small=0.001*Dscale. Its sample
variance is compared with the predicted Gaussian covariance; the exported
Gaussian z is an asymptotic variance diagnostic with standard error
V*sqrt(2/(n-1)). The nonlinear/linear variance ratio quantifies a separate
weak-noise discrepancy. These empirical checks report their sampling uncertainty
and do not enforce an arbitrary relative tolerance at small replica counts.

The caller writes REFINEMENT_HEADER before invoking this function.
"""
function _export_refinement(c,orbit,budget,grid,Dscale,io)
    isfinite(Dscale) && Dscale>0 || throw(ArgumentError("Refinement needs a finite positive noise scale"))
    original=Float64.(grid.tau)
    fine_tau=Vector{Float64}(undef,2length(original)-1)
    fine_tau[1:2:end].=original
    for i in 1:length(original)-1
        fine_tau[2i]=original[i]+(original[i+1]-original[i])/2
    end
    all(diff(fine_tau).>0) || throw(ArgumentError("The refinement midpoint exceeds Float64 time resolution"))
    finegrid,_,_=_local_grid(c.model,orbit.omega,budget.solution,budget.tau_in,
        c.noise_end,c.noise.dt,c.noise.nsave;orbit,shift=budget.phase_shift,
        precision_bits=orbit.precision_bits,tau_nodes=fine_tau)
    finegrid.tau[1:2:end]==original || error("Refinement changed an original integration node")
    nreplicas=c.smoke ? 16 : 256
    cases=copy(c.channels)
    mixture_name="validation_cosine_sine"
    while any(pair->first(pair)==mixture_name,cases)
        mixture_name*="_mixed"
    end
    push!(cases,mixture_name=>[0.0,1.0,1.0])
    Dsmall=0.001Dscale
    Dsmall>0 || throw(ArgumentError("Weak-noise validation intensity underflows Float64"))
    for (chidx,(channel,weights)) in enumerate(cases)
        println("$(c.name): coupled step-halving validation for $channel")
        seed=c.noise.seed+400000+10000chidx
        coupled=coupled_refinement(finegrid,Dscale,weights;nreplicas,seed,
            radius=c.budget.radius,incoming_variance=Dscale*c.noise.incoming,
            threaded=c.noise.threaded)
        coarse_cov=transport_covariance(grid,weights;incoming=c.noise.incoming,radius=c.budget.radius)
        fine_cov=transport_covariance(finegrid,weights;incoming=c.noise.incoming,radius=c.budget.radius)
        cov_relative=abs(expm1(coarse_cov.logV[end]-fine_cov.logV[end]))
        small=stochastic_ensemble(finegrid,Dsmall,weights;nreplicas,
            save_paths=0,seed=seed+5000,radius=c.budget.radius,
            incoming_variance=Dsmall*c.noise.incoming,threaded=c.noise.threaded)
        predicted=exp(log(Dsmall)+fine_cov.logV[end])
        isfinite(predicted) && predicted>0 || error("Weak-noise covariance is outside Float64 range")
        linear_relative=small.linear_variance[end]/predicted-1
        linear_z=linear_relative/sqrt(2/(nreplicas-1))
        nonlinear_ratio=small.variance[end]/small.linear_variance[end]
        mean_se=sqrt(predicted/nreplicas)
        relative_rms=coupled.fine_rms==0 ? 0.0 : coupled.rms_difference/coupled.fine_rms
        _row(io,(channel,Dscale,nreplicas,coupled.dt_coarse,coupled.dt_fine,
            coupled.coarse_rms,coupled.fine_rms,coupled.rms_difference,relative_rms,
            coupled.mean_absolute_difference,coupled.coarse_survival,coupled.fine_survival,
            coupled.survival_difference,coupled.survival_difference_se,
            coupled.survival_disagreement_fraction,coupled.coarse_repelling_survival,
            coupled.fine_repelling_survival,exp(coarse_cov.logV[end]),exp(fine_cov.logV[end]),
            cov_relative,Dsmall,nreplicas,predicted,small.linear_variance[end],
            small.variance[end],linear_relative,linear_z,nonlinear_ratio,
            small.mean_linear[end]/mean_se,small.mean_deviation[end]/mean_se))
    end
    return (;cases=length(cases),nreplicas,D=Float64(Dscale),D_small=Float64(Dsmall))
end

end # module MobiusStochCanards

if abspath(PROGRAM_FILE) == @__FILE__
    MobiusStochCanards.main()
end
