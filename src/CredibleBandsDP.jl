module CredibleBandsDP

using Random

export sample_polya_urn_uniform01!

"""
    sample_polya_urn_uniform01!(rng, Y, x, θ)

Fill the preallocated vector `Y` (length m) with a draw Y₁:m from the
Pólya–urn scheme for the DP posterior predictive under:
- observed data `x` (length n)
- concentration parameter `θ` (the higher, the higher the degree of belief in the chosen prior P0)
- base measure P0 = Uniform(0,1) 

Algorithm (for i = 1..m):
with prob θ/(θ+n+i-1): draw from P0 (Uniform(0,1))
with prob n/(θ+n+i-1): resample from data x
with prob (i-1)/(θ+n+i-1): resample from previous Y[1:i-1]
"""
function sample_polya_urn_uniform01!(rng::AbstractRNG,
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
    end
    return Y
end

end # module
