module CredibleBandsDP
using Random
using Statistics: quantile

# Return a concrete struct to make type inference easier
struct PointwiseBandsResult{T<:AbstractFloat}
    grid::Vector{T}          # evaluation grid (size K)     
    postmean_cdf::Vector{T}  #  posterior mean CDF (cumulative distribution function) on grid (size K)
    Fvals::Matrix{T}         # MC draws of CDF on grid (size K×N)
    lower::Vector{T}         # pointwise lower band (size K)
    upper::Vector{T}         # pointwise upper band (size K)
    idx_gray::Vector{Int}    # indices of a subset of MC draws to display (size ≤ Jgray)

    qlow::T     # α/2 quantile level
    qhigh::T    # 1-α/2 quantile level
    α::T    #Metadata
    θ::T
    n::Int
    m::Int      # m (urn sample size per replicate)
    N::Int      # N (number of replicates)
    K::Int      # K (grid size)
    Jgray::Int  # number of gray curves requested
end


export PointwiseBandsResult, sample_polya_urn_prioruniform01!, ecdf_on_grid_sorted!, posterior_mean_cdf_prioruniform01, pointwise_bands_prioruniform01

#Fill the preallocated vector `Y` (length m) with a draw Y1:m from the Polya urn scheme for the 
#Dirihchlet Process (DP) posterior under:
#- observed data `x` (length n)
#- concentration parameter `θ` (the higher, the higher the degree of belief in the chosen prior distribution P0)
#- base measure P0 = Uniform(0,1) 
#ALGORITHM (for i = 1..m):
#with prob θ/(θ+n+i-1): draw from P0 (Uniform(0,1))
#with prob n/(θ+n+i-1): resample from data x
#with prob (i-1)/(θ+n+i-1): resample from previous Y[1:i-1] 
function sample_polya_urn_prioruniform01!(rng::AbstractRNG,
    Y::Vector{Float64}, x::Vector{Float64}, θ::Float64)
    n = length(x)
    m = length(Y)

    @inbounds for i in 1:m
        denom = θ + n + (i - 1)
        u = rand(rng)
        p0 = θ / denom
        pdata = n / denom
        if u < p0   # From P0 = Uniform(0,1)
            Y[i] = rand(rng)
        elseif u < p0 + pdata   # From observed data
            Y[i] = x[rand(rng, 1:n)]
        else
            Y[i] = Y[rand(rng, 1:(i-1))]  # valid only for i>1, but else cannot happen when i==1
        end
    end     #complexity O(m)
    return Y
end
#Returns the Y^j_i i=1..m, allowing (through the next function) to compute one of the F_j(x), j=1..N,
#(i.e. one of the realizations in gray in Figure 19 and others)

# ECDF on a fixed grid (samples must be SORTED)
# at k, returns (1/m) * #{i: samples[i] <= grid[k]}
function ecdf_on_grid_sorted!(out::AbstractVector{Float64},
    samples_sorted::AbstractVector{Float64}, grid::AbstractVector{Float64})
    m = length(samples_sorted)
    K = length(grid)
    i = 0

    @inbounds for k in 1:K
        t = grid[k]
        while i < m && samples_sorted[i + 1] <= t
            i += 1
        end
        out[k] = i / m
    end
    return out
end     # Complexity: O(m + K)
#sort!(Y) costs O(mlogm) so for each replica is O(mlogm + k)

# Computes the posterior mean CDF for DP(θ, P0) with P0 = Uniform(0,1) according to the following: 
# at t, E[F(t) | x]= (θ/(θ+n))*t + (1/(θ+n))*#{xi <= t} (the empirical CDF in black in Figure 19 and others)
function posterior_mean_cdf_prioruniform01(grid::Vector{Float64},
    x::Vector{Float64}, θ::Float64)
    xs = sort(x)    #complexity O(nlogn)
    n = length(xs)
    out = Vector{Float64}(undef, length(grid))

    i = 0
    @inbounds for k in eachindex(grid)  #as above O(n + k)
        t = grid[k]
        while i < n && xs[i + 1] <= t
            i += 1
        end
        out[k] = (θ / (θ + n)) * t + (i / (θ + n))
    end
    return out
end     # Total complexity: O(n log n + K)

#computes DP posterior pointwise credible bands (prior = Uniform(0,1))
function pointwise_bands_prioruniform01(rng::AbstractRNG, grid::AbstractVector{<:Real},
    x::AbstractVector{<:Real}, θ::Real; m::Integer = 500, N::Integer = 100,
    α::Real = 0.05, Jgray::Integer = min(N, 20),
)
    grid64 = (grid isa Vector{Float64}) ? grid : collect(Float64, grid)
    x64    = (x    isa Vector{Float64}) ? x    : collect(Float64, x)
    θ64    = Float64(θ)
    α64    = Float64(α)

    K = length(grid64)
    qlow  = α64/2
    qhigh = 1 - α64/2

    postmean_cdf = posterior_mean_cdf_prioruniform01(grid64, x64, θ64)    # Posterior mean CDF (black in Figure 19 and others)
    # Draw N posterior predictive samples (Y^j_i for j=1..N) and compute Fj(t) := ECDF of Y_j at t, j=1..N
    Y       = Vector{Float64}(undef, m)
    Ysorted = similar(Y)
    Fvals   = Matrix{Float64}(undef, K, N)   #in column j, Fj(t) for t in grid

    @inbounds for j in 1:N
        sample_polya_urn_prioruniform01!(rng, Y, x64, θ64)  #fills Y
        copyto!(Ysorted, Y)
        sort!(Ysorted)
        ecdf_on_grid_sorted!(view(Fvals, :, j), Ysorted, grid64)
    end

    # Pick indices roughly evenly spaced among 1..N (deterministic)
    idx_gray = round.(Int, range(1, N; length=Jgray))
    #take upper and lower quantile at each grid point
    lower = Vector{Float64}(undef, K)
    upper = Vector{Float64}(undef, K)
    @inbounds for k in 1:K
        v = view(Fvals, k, :)
        lower[k] = quantile(v, qlow)
        upper[k] = quantile(v, qhigh)
    end

    # Package outputs into a typed struct 
    T = eltype(postmean_cdf)  # should be Float64 for the current implementation
    return PointwiseBandsResult{T}(
        grid64,              # grid
        postmean_cdf,        # posterior mean CDF
        Fvals,               # MC CDF draws
        lower,               # lower pointwise band
        upper,               # upper pointwise band
        idx_gray,            # subset of draws for plotting
        qlow,                # α/2 quantile level
        qhigh,               # 1-α/2 quantile level
        T(α64),              # α (band level)
        T(θ64),              # θ (concentration)
        length(x64),           # n (data size)
        m,                   # m (urn sample size per replicate)
        N,                   # N (number of replicates)
        K,                   # K (grid size)
        Jgray                # number of gray curves requested
    )

end
#Returns a NamedTuple: (postmean_cdf, Fvals, lower, upper, idx_gray, qlow, qhigh)

end # module
