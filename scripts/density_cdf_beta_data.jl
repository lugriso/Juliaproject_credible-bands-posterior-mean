using Random
using Distributions
using Plots
using StatsBase 
                                                           
# Simulate data from the true density (PDF) f*: 
# f*(x) = 0.3 * Beta(x; 10, 25) + 0.7 * Beta(x; 25, 10)
Random.seed!(1234)
w1, w2 = 0.3, 0.7
d1 = Beta(10.0, 25.0)
d2 = Beta(25.0, 10.0)
dist_true = MixtureModel([d1, d2], [w1, w2])

n = 100 #sample size
x = rand(dist_true, n)
K = 600 #create a grid on [0,1] for plotting
grid = range(0.0, 1.0; length=K)

# Broadcast to compute pdf on the grid 
pdf1 = pdf.(Ref(d1), grid)
pdf2 = pdf.(Ref(d2), grid)
true_pdf = w1 .* pdf1 .+ w2 .* pdf2
#same for the cumulative distribution function (CDF)
cdf1 = cdf.(Ref(d1), grid)
cdf2 = cdf.(Ref(d2), grid)
true_cdf = w1 .* cdf1 .+ w2 .* cdf2

# Empirical CDF (ECDF): Fhat(t) = (1/n) * #{i: x_i <= t}
F_hat = ecdf(x)              
emp_cdf = F_hat.(grid)

# Plot 1: Histogram + true PDF
p_pdf = histogram(x; bins=30, normalize=true, label="Histogram (density)", title="True pdf vs data histogram (mixture Beta)", xlabel="x",
    ylabel="", color=:dodgerblue, fillalpha=0.35, linealpha=0.6,)
plot!(p_pdf, grid, true_pdf; linewidth=3, color=:black, label="true PDF")
# Show mixture components (dashed)
plot!(p_pdf, grid, w1 .* pdf1; linestyle=:dash, linewidth=3, color=:forestgreen, label="0.3 * Beta(10,25)",)
plot!(p_pdf, grid, w2 .* pdf2; linestyle=:dash, linewidth=3, color=:purple, label="0.7 * Beta(25,10)",)

# Plot 2: True CDF + ECDF
p_cdf = plot(grid, true_cdf; linewidth=2, label="True CDF", title="True CDF vs empirical one (n=$n)", xlabel="x", ylabel="")
plot!(p_cdf, grid, emp_cdf; linewidth=2, label="Empirical CDF (data)")

mkpath("figures")
savefig(p_cdf, "figures/true_cdf_n$(n).pdf")
println("Saved figures/true_cdf_n$(n).pdf")

# Save to figures/
mkpath("figures")
plot(p_pdf, p_cdf; layout=(1, 2), size=(1100, 420))
savefig("figures/histog, true_cdf_beta_mixture_n$(n).pdf")
println("Saved figures/histog, true_cdf_beta_mixture_n$(n).pdf")