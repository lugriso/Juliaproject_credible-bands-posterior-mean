using Random
using Distributions
using Plots
using Statistics
include(joinpath(@__DIR__, "..", "src", "CredibleBandsDP.jl"))
using .CredibleBandsDP 

# Settings 
seed = 1234
rng = MersenneTwister(seed)

n = 100     # x_n sample size (notes use 10/100)
θ = 10.0    # concentration parameter
m = 500     # Y_m sample size (per replicate)
N = 100     # number of replicates (empirical CDF) for bands
K = 300     # grid size
grid = collect(range(0.0, 1.0; length=K))
α = 0.05         # 95% pointwise bands, lower and upper quantile
qlow  = α/2
qhigh = 1 - α/2
Jgray = min(N, 20)  #how many posterior draws to plot in gray

# Data (x_n) generating model: mixture of Beta 
w1, w2 = 0.3, 0.7
d1 = Beta(10.0, 25.0)
d2 = Beta(25.0, 10.0)
dist_true = MixtureModel([d1, d2], [w1, w2])
x = rand(rng, dist_true, n)

# True CDF on grid (for plots)
true_cdf = w1 .* cdf.(Ref(d1), grid) .+ w2 .* cdf.(Ref(d2), grid)
# Posterior mean CDF (black in Figure 19 and others)
postmean_cdf = posterior_mean_cdf_prioruniform01(grid, x, θ)

# Draw N posterior predictive samples (Y^j_i for j=1..N )
# and compute Fj(t) := ECDF of Y_j at t, j=1..N
Y = Vector{Float64}(undef, m)
Ysorted = similar(Y)

Fvals = Matrix{Float64}(undef, K, N)    #in column j, Fj(t) for t in grid
for j in 1:N
    sample_polya_urn_prioruniform01!(rng, Y, x, θ)  #fills Y
    copyto!(Ysorted, Y)
    sort!(Ysorted)
    ecdf_on_grid_sorted!(view(Fvals, :, j), Ysorted, grid)
end

prior_cdf = grid    #prior cdf (dotted diagonal) here for Uniform(0,1)
# Pick indices roughly evenly spaced among 1..N (deterministic)
idx_gray = round.(Int, range(1, N; length=Jgray))

#take upper and lower quantile at each grid point
lower = Vector{Float64}(undef, K)
upper = Vector{Float64}(undef, K)
for k in 1:K
    v = view(Fvals, k, :)
    lower[k] = quantile(v, qlow)
    upper[k] = quantile(v, qhigh)
end

#POINTWISE CREDIBLE BANDS
p = plot(
    grid, true_cdf;
    color=:blue,
    linewidth=3,
    label="True CDF F*",
    xlabel="",
    ylabel="",
    title="DP posterior: pointwise credible bands around\nposterior mean (n=$n, theta=$θ)"
)

# Subset of posterior CDF realizations (gray)
for j in idx_gray
    plot!(p, grid, view(Fvals, :, j); color=:gray40, alpha = 0.6, linewidth=1, label=false)
end
# Prior CDF as dotted diagonal
plot!(p, grid, prior_cdf; color=:gray, linestyle=:dot, linewidth=2, label="Prior CDF (Uniform)")
# Upper and lower pointwise quantiles
plot!(p, grid, lower;  seriestype=:steppost, color=:green, linewidth=2,  label="Lower $(Int((1-α)*100))% band")
plot!(p, grid, upper;  seriestype=:steppost, color=:red,   linewidth=2,  label="Upper $(Int((1-α)*100))% band")
plot!(p, grid, postmean_cdf; color=:black, linewidth=2, seriestype=:steppost, label="Posterior mean")
scatter!(p, x, fill(-0.02, length(x)); markershape=:vline, markerstrokewidth=2, markersize=10, color=:black, label=false)
ylims!(p, -0.05, 1.02)


mkpath("figures")
outname = "figures/95pointwise_credible_intervals_n$(n)_theta$(θ).pdf"
savefig(p, outname)
println("Saved $outname")
