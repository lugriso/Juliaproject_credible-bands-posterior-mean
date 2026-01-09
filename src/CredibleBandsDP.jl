module CredibleBandsDP

using Random

export sample_polya_urn_prioruniform01!, ecdf_on_grid_sorted!, posterior_mean_cdf_prioruniform01


#   sample_polya_urn_uniform01!(rng, Y, x, Î¸)

#Fill the preallocated vector `Y` (length m) with a draw Yâ‚:m from the
#PÃ³lyaâ€“urn scheme for the DP posterior under:
#- observed data `x` (length n)
#- concentration parameter `θ` (the higher, the higher the degree of belief in the chosen prior P0)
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
#Returns the Y^j_i i=1..m, allowing (through the next function) used to compute one of the F_j(x), j=1..N,
#(i.e. one of the realizations in gray in Figure 19 and others)

# Empirical CDF on a fixed grid (samples must be SORTED)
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


# Computes the posterior mean CDF for DP(θ, P0) with P0 = Uniform(0,1)
# at t, F(t) = (θ/(θ+n))*t + (1/(θ+n))*#{xi <= t}
# (the empirical CDF in black in Figure 19 and others)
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

end # module
