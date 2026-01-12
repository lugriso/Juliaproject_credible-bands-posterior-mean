using Random
using Distributions
using Plots
using Statistics
include(joinpath(@__DIR__, "..", "src", "CredibleBandsDP.jl"))
using .CredibleBandsDP  #import the module with useful functions

seed = 1234     #reproducibility
rng_data = MersenneTwister(seed)
rng10    = MersenneTwister(seed + 10)
rng100   = MersenneTwister(seed + 100)
rng1000  = MersenneTwister(seed + 1000)

#simulation parameters
m = 500     # Y_m sample size (per replicate)
N = 200     # number of replicates (empirical CDF) for bands
K = 400     # [0,1] grid size
grid = collect(range(0.0, 1.0; length=K))
Jgray = min(N, 20)  #how many posterior draws to plot in gray

#STATISTICAL model
w1, w2 = 0.3, 0.7
d1 = Beta(10.0, 25.0)
d2 = Beta(25.0, 10.0)
dist_true = MixtureModel([d1, d2], [w1, w2])
true_cdf = w1 .* cdf.(Ref(d1), grid) .+ w2 .* cdf.(Ref(d2), grid)   # True CDF on grid
prior_cdf = grid    #prior cdf (dotted diagonal) here Uniform(0,1)

# Data (x_n) generating model: mixture of Beta
x = rand(rng_data, dist_true, 1000)      #n=1000 as is the highest sample size we are going to use
α = 0.05         # 95% pointwise bands, lower and upper quantile
θ = 10.0    # concentration parameter

mkpath("figures")

#POINTWISE CREDIBLE BANDS construction
# ------------------------------------------------------------
n10 = 10     # x_n sample size (plot n=10)
# ------------------------------------------------------------
x10 = x[1:n10]

res10 = pointwise_bands_prioruniform01(rng10, grid, x10, θ; m=m, N=N, α=α, Jgray=Jgray)   #call helper function
postmean_cdf_10 = res10.postmean_cdf
Fvals10         = res10.Fvals
lower10         = res10.lower
upper10         = res10.upper
idx_gray10      = res10.idx_gray

# n=10 plot
p10 = plot(
    grid, true_cdf; color=:blue,
    linewidth=3, label="True CDF F*", xlabel="",
    ylabel="", title="DP posterior: pointwise credible bands around\nposterior mean (n=$n10, theta=$θ)"
)
for j in idx_gray10
    plot!(p10, grid, view(Fvals10, :, j); color=:gray40, alpha=0.6, linewidth=1, label=false)
end
plot!(p10, grid, prior_cdf; color=:gray, linestyle=:dot, linewidth=2, label="Prior CDF (Uniform)")
plot!(p10, grid, lower10; seriestype=:steppost, color=:green, linewidth=2, label="Lower $(Int((1-α)*100))% band")
plot!(p10, grid, upper10; seriestype=:steppost, color=:red,   linewidth=2, label="Upper $(Int((1-α)*100))% band")
plot!(p10, grid, postmean_cdf_10; color=:black, linewidth=2, seriestype=:steppost, label="Posterior mean")
scatter!(p10, x10, fill(-0.02, length(x10)); markershape=:vline, markerstrokewidth=2, markersize=10, color=:black, label=false)
ylims!(p10, -0.05, 1.02)

outname10 = "figures/95pointwise_credible_intervals_n$(n10)_theta$(θ).pdf"
savefig(p10, outname10)
println("Saved $outname10")


#------------------------------------------------------------
n100 = 100     # x_n sample size (plot n=100)
# -----------------------------------------------------------
x100 = x[1:n100]
res100 = pointwise_bands_prioruniform01(rng100, grid, x100, θ; m=m, N=N, α=α, Jgray=Jgray)

postmean_cdf = res100.postmean_cdf
Fvals        = res100.Fvals
lower        = res100.lower
upper        = res100.upper
idx_gray     = res100.idx_gray

# n=100 plot
p = plot(grid, true_cdf; color=:blue, linewidth=3,
    label="True CDF F*", xlabel="", ylabel="",
    title="DP posterior: pointwise credible bands around\nposterior mean (n=$n100, theta=$θ)"
)

for j in idx_gray
    plot!(p, grid, view(Fvals, :, j); color=:gray40, alpha=0.6, linewidth=1, label=false)
end
plot!(p, grid, prior_cdf; color=:gray, linestyle=:dot, linewidth=2, label="Prior CDF (Uniform)")
plot!(p, grid, lower; seriestype=:steppost, color=:green, linewidth=2, label="Lower $(Int((1-α)*100))% band")
plot!(p, grid, upper; seriestype=:steppost, color=:red,   linewidth=2, label="Upper $(Int((1-α)*100))% band")
plot!(p, grid, postmean_cdf; color=:black, linewidth=2, seriestype=:steppost, label="Posterior mean")
scatter!(p, x100, fill(-0.02, length(x100)); markershape=:vline, markerstrokewidth=2, markersize=10, color=:black, label=false)
ylims!(p, -0.05, 1.02)

mkpath("figures")
outname = "figures/95pointwise_credible_intervals_n$(n100)_theta$(θ).pdf"
savefig(p, outname)
println("Saved $outname")


#------------------------------------------------------------
n1000 = 1000     # x_n sample size (plot n=1000)
# -----------------------------------------------------------
res1000 = pointwise_bands_prioruniform01(rng1000, grid, x, θ; m=m, N=N, α=α, Jgray=Jgray)

postmean_cdf = res1000.postmean_cdf
Fvals        = res1000.Fvals
lower        = res1000.lower
upper        = res1000.upper
idx_gray     = res1000.idx_gray

# n=1000 plot
p1000 = plot(grid, true_cdf; color=:blue,linewidth=3,
    label="True CDF F*", xlabel="", ylabel="",
    title="DP posterior: pointwise credible bands around\nposterior mean (n=$n1000, theta=$θ)"
)

for j in idx_gray
    plot!(p1000, grid, view(Fvals, :, j); color=:gray40, alpha=0.6, linewidth=1, label=false)
end
plot!(p1000, grid, prior_cdf; color=:gray, linestyle=:dot, linewidth=2, label="Prior CDF (Uniform)")
plot!(p1000, grid, lower; seriestype=:steppost, color=:green, linewidth=2, label="Lower $(Int((1-α)*100))% band")
plot!(p1000, grid, upper; seriestype=:steppost, color=:red,   linewidth=2, label="Upper $(Int((1-α)*100))% band")
plot!(p1000, grid, postmean_cdf; color=:black, linewidth=2, seriestype=:steppost, label="Posterior mean")
scatter!(p1000, x, fill(-0.02, length(x)); markershape=:vline, markerstrokewidth=2, markersize=10, color=:black, label=false)
ylims!(p1000, -0.05, 1.02)

outname = "figures/95pointwise_credible_intervals_n$(n1000)_theta$(θ).pdf"
savefig(p1000, outname)
println("Saved $outname")


# ============================================================
# (n=10 vs n=100) comparison
# ============================================================
p_cmp  = plot(p;  title="")
p10_cmp = plot(p10; title="")

p_compare = plot(
    p10_cmp, p_cmp;
    layout=(1, 2),
    size=(1200, 480),
    plot_title = "DP posterior: pointwise credible bands around posterior mean. Comparison n=10 vs n=100 (theta=$θ) ",
    plot_titlefontsize = 12
)

outcmp = "figures/compare_pointwise_bands_n10_vs_n100_theta$(θ).pdf"
savefig(p_compare, outcmp)
println("Saved $outcmp")



# ============================================================
# (n=10 vs n=100 vs n=1000) comparison
# ============================================================
p10_cmp   = plot(p10;   title="")
p100_cmp  = plot(p;     title="")
p1000_cmp = plot(p1000; title="")

p_compare3 = plot(
    p10_cmp, p100_cmp, p1000_cmp;
    layout=(1, 3),
    size=(1800, 480),
    plot_title = "DP posterior: pointwise credible bands around posterior mean. Comparison n=10 vs n=100 vs n=1000 (theta=$θ)",
    plot_titlefontsize = 12
)
outcmp3 = "figures/compare_pointwise_bands_n10_vs_n100_vs_n1000_theta$(θ).pdf"
savefig(p_compare3, outcmp3)
println("Saved $outcmp3")

