module FoldActionCore

using LinearAlgebra

export ENTRANCE_Y, deterministic_path, solve_action, hamiltonian_shooting

# Ai'(5)/Ai(5); the prescribed entrance, not an equilibrated initial ensemble.
const ENTRANCE_Y = -2.283586660845399

"""Integrate y'=F(s,y) on a supplied increasing grid using classical RK4."""
function deterministic_path(F; sgrid=range(-5.0, 1.0; length=1201), y0=ENTRANCE_Y)
    s = Float64.(collect(sgrid))
    length(s) >= 2 || throw(ArgumentError("At least two time nodes are required"))
    all(diff(s) .> 0) || throw(ArgumentError("The time grid must increase strictly"))
    y = zeros(length(s))
    y[1] = y0
    @inbounds for i in 1:length(s)-1
        h = s[i+1] - s[i]
        k1 = F(s[i], y[i])
        k2 = F(s[i]+h/2, y[i]+h*k1/2)
        k3 = F(s[i]+h/2, y[i]+h*k2/2)
        k4 = F(s[i+1], y[i]+h*k3)
        y[i+1] = y[i] + h*(k1+2k2+2k3+k4)/6
        isfinite(y[i+1]) || error("Deterministic integration overflowed at s=$(s[i+1])")
    end
    return y
end

function _objective(F, s, y)
    action = 0.0
    @inbounds for i in 1:length(s)-1
        h = s[i+1]-s[i]
        r = (y[i+1]-y[i])/h - F((s[i+1]+s[i])/2, (y[i+1]+y[i])/2)
        action += h*r*r/4
    end
    return action
end

# The midpoint action is a sum of functions of adjacent nodes. Its exact
# Hessian is tridiagonal; neither numerical differentiation nor a dense solve
# is needed. Endpoints are held fixed, so only nodes 2:end-1 are variables.
function _derivatives!(g, diagonal, offdiagonal, F, Fy, Fyy, s, y)
    fill!(g, 0.0)
    fill!(diagonal, 0.0)
    fill!(offdiagonal, 0.0)
    action = 0.0
    n = length(s)-1
    @inbounds for i in 1:n
        h = s[i+1]-s[i]
        sm = (s[i+1]+s[i])/2
        ym = (y[i+1]+y[i])/2
        r = (y[i+1]-y[i])/h-F(sm,ym)
        fy = Fy(sm,ym)
        fyy = Fyy(sm,ym)
        left = -1/h-fy/2
        right = 1/h-fy/2
        curvature = -r*fyy/4
        action += h*r*r/4
        if i > 1
            g[i-1] += h*r*left/2
            diagonal[i-1] += h*(left*left+curvature)/2
        end
        if i < n
            g[i] += h*r*right/2
            diagonal[i] += h*(right*right+curvature)/2
        end
        if 1 < i < n
            offdiagonal[i-1] += h*(left*right+curvature)/2
        end
    end
    return action
end

# LDL factorization with an explicit positive-pivot check. A nonpositive
# Hessian is regularized only for the search direction; the objective and
# derivatives always remain the unmodified variational action.
function _newton_direction!(step, pivots, diagonal, offdiagonal, g, damping)
    n = length(g)
    floor = eps(Float64)*max(1.0, maximum(abs,diagonal))*16
    pivots[1] = diagonal[1]+damping
    pivots[1] > floor || return false
    step[1] = -g[1]
    @inbounds for j in 2:n
        ell = offdiagonal[j-1]/pivots[j-1]
        pivots[j] = diagonal[j]+damping-ell*offdiagonal[j-1]
        pivots[j] > floor || return false
        step[j] = -g[j]-ell*step[j-1]
    end
    step[n] /= pivots[n]
    @inbounds for j in n-1:-1:1
        step[j] = (step[j]-offdiagonal[j]*step[j+1])/pivots[j]
    end
    return all(isfinite,step)
end

function _minimize(F, Fy, Fyy, s, initial; tolerance=1e-9, maxiter=200)
    y = copy(initial)
    n = length(s)-2
    g = zeros(n)
    diagonal = zeros(n)
    offdiagonal = zeros(n-1)
    step = zeros(n)
    pivots = zeros(n)
    trial = copy(y)
    action = Inf
    iterations = 0
    for iteration in 1:maxiter
        iterations = iteration
        action = _derivatives!(g,diagonal,offdiagonal,F,Fy,Fyy,s,y)
        maximum(abs,g) <= tolerance && break
        damping = 0.0
        accepted = false
        for attempt in 1:25
            if _newton_direction!(step,pivots,diagonal,offdiagonal,g,damping)
                slope = dot(g,step)
                if slope < 0
                    rate = 1.0
                    for backtrack in 1:45
                        @views trial[2:end-1] .= y[2:end-1] .+ rate .* step
                        trial_action = _objective(F,s,trial)
                        if isfinite(trial_action) && trial_action <= action+1e-4*rate*slope
                            y, trial = trial, y
                            accepted = true
                            break
                        end
                        rate /= 2
                    end
                end
            end
            accepted && break
            damping = damping == 0 ? 1e-4 : damping*10
        end
        accepted || break
    end
    action = _derivatives!(g,diagonal,offdiagonal,F,Fy,Fyy,s,y)
    gradient_inf = maximum(abs,g)
    lambda_min = eigmin(SymTridiagonal(diagonal,offdiagonal))
    return (; y,action,gradient_inf,iterations,
              converged=gradient_inf<=tolerance && lambda_min>0,
              smallest_hessian_eigenvalue=lambda_min)
end

function _interpolate_uniform(values, s)
    nold = length(values)-1
    nold >= 1 || throw(ArgumentError("An initial path needs at least two nodes"))
    y = similar(s)
    @inbounds for i in eachindex(s)
        u = (i-1)*nold/(length(s)-1)
        j = min(floor(Int,u)+1,nold)
        y[i] = (1-(u-j+1))*values[j]+(u-j+1)*values[j+1]
    end
    return y
end

"""
    solve_action(F, Fy, Fyy; nsteps=1200, initial=nothing, multistart=true, ...)

Minimize (1/4) integral (y'-F)^2 ds with fixed endpoint values, using the
midpoint discrete action and exact tridiagonal Newton derivatives. `Fy` and
`Fyy` are first and second derivatives in y. The default event boundary is
y(-5)=Ai'(5)/Ai(5), y(1)=1. All returned paths use normalized coordinates.

`p_mid=(discrete_velocity-F)/2` lives on interval midpoints. `p` is a linear
interpolation/extrapolation onto the time nodes for plotting. Its numerical
Hamiltonian residual is a diagnostic of mesh error, not an independent BVP
test. `hamiltonian_shooting` provides that independent check.

With multistart enabled, deterministic-plus-ramp and perturbed initial paths
are minimized independently. A positive discrete Hessian certifies a local
minimum; agreement between these starts is evidence, not a proof, of global
minimality. Grid convergence must be checked by a separate finer call.
"""
function solve_action(F, Fy, Fyy; nsteps=1200, initial=nothing,
                      multistart=true, sin=-5.0, sout=1.0,
                      ystart=ENTRANCE_Y, yend=1.0,
                      tolerance=1e-9, maxiter=200)
    nsteps >= 4 || throw(ArgumentError("nsteps must be at least four"))
    sout > sin || throw(ArgumentError("The observation interval must have positive length"))
    tolerance > 0 || throw(ArgumentError("tolerance must be positive"))
    s = collect(range(Float64(sin),Float64(sout); length=nsteps+1))
    det = deterministic_path(F; sgrid=s,y0=ystart)
    u = (s .- sin)./(sout-sin)
    correction = yend-det[end]
    starts = Vector{Vector{Float64}}()
    if initial !== nothing
        push!(starts,_interpolate_uniform(Float64.(initial),s))
    end
    if initial === nothing || multistart
        push!(starts,det .+ correction.*u.^2)
    end
    if multistart
        push!(starts,det .+ correction.*u)
        push!(starts,det .+ correction.*u.^4 .+ 0.35.*Base.sin.(pi.*u))
        push!(starts,collect(range(Float64(ystart),Float64(yend); length=nsteps+1)))
    end
    results = map(starts) do start
        start[1],start[end] = ystart,yend
        _minimize(F,Fy,Fyy,s,start; tolerance,maxiter)
    end
    valid = filter(r->r.converged,results)
    candidate_results = isempty(valid) ? results : valid
    best = candidate_results[argmin([r.action for r in candidate_results])]
    p_mid = [(best.y[i+1]-best.y[i])/(s[i+1]-s[i])/2-
             F((s[i+1]+s[i])/2,(best.y[i+1]+best.y[i])/2)/2 for i in 1:nsteps]
    p = vcat((3p_mid[1]-p_mid[2])/2,
             (p_mid[1:end-1]+p_mid[2:end])/2,
             (3p_mid[end]-p_mid[end-1])/2)
    h = (sout-sin)/nsteps
    # Evaluate p'=-Fy*p at interior node times. A centered finite difference
    # across adjacent midpoint momenta is second order in this smooth problem.
    hamiltonian_residual = maximum(abs((p_mid[j]-p_mid[j-1])/h+
        Fy(s[j],best.y[j])*p[j]) for j in 2:nsteps)
    actions = [r.action for r in valid]
    multistart_spread = isempty(actions) ? NaN : maximum(actions)-minimum(actions)
    return merge(best,(;s,p,p_mid,multistart_spread,
        starts_attempted=length(results),starts_converged=length(valid),
        all_starts_converged=length(valid)==length(results),
        start_actions=[r.action for r in results],hamiltonian_residual))
end

# Independent continuous Hamiltonian calculation. Evolve q=log(p), which
# resolves the very small entrance momentum more reliably than shooting p.
function _shoot_integrate(F,Fy,q0,s,ystart; keep=false)
    y = Float64(ystart)
    q = Float64(q0)
    action = 0.0
    ys = keep ? zeros(length(s)) : Float64[]
    ps = keep ? zeros(length(s)) : Float64[]
    if keep
        ys[1] = y
        ps[1] = exp(q)
    end
    @inbounds for i in 1:length(s)-1
        h = s[i+1]-s[i]
        sm = (s[i+1]+s[i])/2
        p1 = exp(q)
        k1y = F(s[i],y)+2p1
        k1q = -Fy(s[i],y)
        p2 = exp(q+h*k1q/2)
        k2y = F(sm,y+h*k1y/2)+2p2
        k2q = -Fy(sm,y+h*k1y/2)
        p3 = exp(q+h*k2q/2)
        k3y = F(sm,y+h*k2y/2)+2p3
        k3q = -Fy(sm,y+h*k2y/2)
        p4 = exp(q+h*k3q)
        k4y = F(s[i+1],y+h*k3y)+2p4
        k4q = -Fy(s[i+1],y+h*k3y)
        y += h*(k1y+2k2y+2k3y+k4y)/6
        q += h*(k1q+2k2q+2k3q+k4q)/6
        action += h*(p1*p1+2p2*p2+2p3*p3+p4*p4)/6
        if !isfinite(y) || !isfinite(q) || !isfinite(action) || y > 1e8
            return (; endpoint=Inf,action=Inf,y=ys,p=ps,finite=false)
        end
        if keep
            ys[i+1] = y
            ps[i+1] = exp(q)
        end
    end
    return (;endpoint=y,action,y=ys,p=ps,finite=true)
end

"""
    hamiltonian_shooting(F, Fy; nsteps=12000, ...)

Independently solve y'=F+2p, p'=-Fy*p by RK4 and bisection of log(p(start)).
This checks the positive-momentum branch for an endpoint above deterministic
motion. It does not certify the global minimum. Default boundaries match
`solve_action`. Compare its action and path to the discrete minimizer and
repeat at a finer grid if continuous-solution accuracy is material.
"""
function hamiltonian_shooting(F,Fy; nsteps=12000,sin=-5.0,sout=1.0,
                             ystart=ENTRANCE_Y,yend=1.0,tolerance=1e-10)
    nsteps >= 4 || throw(ArgumentError("nsteps must be at least four"))
    sout > sin || throw(ArgumentError("The interval must have positive length"))
    s = collect(range(Float64(sin),Float64(sout); length=nsteps+1))
    det = deterministic_path(F; sgrid=s,y0=ystart)
    yend > det[end] || throw(ArgumentError("Positive-momentum shooting requires an endpoint above deterministic motion"))
    low = -40.0
    high = 0.0
    low_trial = _shoot_integrate(F,Fy,low,s,ystart)
    for attempt in 1:10
        low_trial.endpoint < yend && break
        low -= 20
        low_trial = _shoot_integrate(F,Fy,low,s,ystart)
    end
    high_trial = _shoot_integrate(F,Fy,high,s,ystart)
    for attempt in 1:20
        high_trial.endpoint > yend && break
        high += 2
        high_trial = _shoot_integrate(F,Fy,high,s,ystart)
    end
    low_trial.endpoint < yend < high_trial.endpoint || error("Hamiltonian endpoint could not be bracketed")
    q0 = (low+high)/2
    iterations = 0
    for iteration in 1:100
        iterations = iteration
        q0 = (low+high)/2
        trial = _shoot_integrate(F,Fy,q0,s,ystart)
        abs(trial.endpoint-yend) <= tolerance && break
        if trial.endpoint > yend
            high = q0
        else
            low = q0
        end
    end
    result = _shoot_integrate(F,Fy,q0,s,ystart; keep=true)
    residual = result.endpoint-yend
    return merge(result,(;s,log_p_initial=q0,endpoint_residual=residual,
                          iterations,converged=abs(residual)<=tolerance))
end

end # module
