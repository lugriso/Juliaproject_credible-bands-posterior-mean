using Random
using Distributions
using Plots

include(joinpath(@__DIR__, "..", "src", "CredibleBandsDP.jl"))
using .CredibleBandsDP

mkpath("figures")

seed = 2026     #reproducibility
rng_data = MersenneTwister(seed)

rngθ1   = MersenneTwister(seed + 1)
rngθ10  = MersenneTwister(seed + 10)
rngθ100 = MersenneTwister(seed + 100)

#STATISTICAL model
w1, w2 = 0.3, 0.7
d1 = Beta(10.0, 25.0)
d2 = Beta(25.0, 10.0)
dist_true = MixtureModel([d1, d2], [w1, w2])
K = 400     # Grid and reference curves
tgrid = collect(range(0.0, 1.0; length=K))
true_cdf = cdf.(Ref(dist_true), tgrid)
prior_cdf = tgrid  # prior CDF(cumulative distribution function) here Uniform(0,1)


# diagonalata (x_n) generating model: mixture of Beta
n = 20  # same data for all panels
x = rand(rng_data, dist_true, n)

# simulation parameters
α = 0.05         # 95% pointwise bands, lower and upper quantile
m = 500          # Y_m sample size (per replicate)
N = 200          # number of replicates (empirical CDF) for bands
Jgray = min(N, 20) #how many posterior draws to plot in gray

function plot_panel(res, x; title_str="")
    p = plot(res.grid, true_cdf; linewidth=3, label="True CDF", title=title_str)
   
    for j in res.idx_gray       # gray draws
        plot!(p, res.grid, view(res.Fvals, :, j); color=:gray60, alpha=0.6, linewidth=1, label=false)
    end

    # prior diagonal
    plot!(p, res.grid, prior_cdf; color=:gray, linestyle=:dot, linewidth=2, label="Prior CDF (Uniform)")

    # credible bands + posterior mean
    plot!(p, res.grid, res.lower; seriestype=:steppost, color=:red, linewidth=2, label="95% bands")
    plot!(p, res.grid, res.upper; seriestype=:steppost, color=:red, linewidth=2, label=false)
    plot!(p, res.grid, res.postmean_cdf; seriestype=:steppost, color=:black, linewidth=2, label="Posterior mean")

    # data ticks at bottom
    scatter!(p, x, fill(-0.02, length(x)); markershape=:vline, markerstrokewidth=2, markersize=9,
             color=:black, label=false)

    ylims!(p, -0.05, 1.02)
    return p
end

# θ comparison (left to right)
thetas = [1.0, 10.0, 100.0]
rngs   = [rngθ1, rngθ10, rngθ100]

plots = Plots.Plot[]
for (θ, rngθ) in zip(thetas, rngs)
    res = pointwise_bands_prioruniform01(rngθ, tgrid, x, θ; m=m, N=N, α=α, Jgray=Jgray)
    push!(plots, plot_panel(res, x; title_str="data used $n, θ = $θ"))
end

p_all = plot(plots...; layout=(1, 3), size=(1500, 450))
outname = joinpath("figures", "compare_pointwise_bands_theta1_vs_10_vs_100_n20.pdf")
savefig(p_all, outname)
println("Saved: ", abspath(outname))
