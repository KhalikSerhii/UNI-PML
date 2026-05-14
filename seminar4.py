import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(42)

# ------------------------------------------------------------------ #
#  Target distribution  pi(x) ~ exp(-(x^4 - x^2))
# ------------------------------------------------------------------ #
def log_pi(x):
    return -(x**4 - x**2)

def pi_unnorm(x):
    return np.exp(log_pi(x))

x_grid = np.linspace(-2.5, 2.5, 10000)
y_grid = pi_unnorm(x_grid)
Z = np.trapezoid(y_grid, x_grid)
def pi_norm(x):
    return pi_unnorm(x) / Z

# ------------------------------------------------------------------ #
#  Generic Metropolis sampler
# ------------------------------------------------------------------ #
def metropolis(log_pi_fn, proposal_fn, n_iter=60000, x0=0.0):
    samples = np.empty(n_iter)
    x = x0
    accepted = 0
    for i in range(n_iter):
        x_prop = proposal_fn(x)
        log_alpha = log_pi_fn(x_prop) - log_pi_fn(x)
        if np.log(np.random.rand()) < log_alpha:
            x = x_prop
            accepted += 1
        samples[i] = x
    return samples, accepted / n_iter

# ------------------------------------------------------------------ #
#  Proposal 1 : Gaussian  q(x'|x) = N(x, sigma^2)
# ------------------------------------------------------------------ #
sigma = 1.0
samples_gauss, acc_gauss = metropolis(log_pi, lambda x: np.random.normal(x, sigma))

# ------------------------------------------------------------------ #
#  Proposal 2 : Laplace  q(x'|x) = (lam/2)*exp(-lam|x'-x|)
# ------------------------------------------------------------------ #
lam = 1.5
samples_laplace, acc_laplace = metropolis(log_pi, lambda x: np.random.laplace(x, 1.0 / lam))

BURNIN = 5000
sg = samples_gauss[BURNIN:]
sl = samples_laplace[BURNIN:]

# ------------------------------------------------------------------ #
#  Chi-square goodness-of-fit test
# ------------------------------------------------------------------ #
def chi2_gof(samples, n_bins=30, n_sub=5000):
    rng = np.random.default_rng(1)
    sub = rng.choice(samples, size=min(n_sub, len(samples)), replace=False)
    hist, edges = np.histogram(sub, bins=n_bins, range=(-2.5, 2.5))
    centers = 0.5 * (edges[:-1] + edges[1:])
    exp_raw = pi_norm(centers) * np.diff(edges) * len(sub)
    mask = exp_raw >= 5
    o, e = hist[mask], exp_raw[mask]
    stat = ((o - e)**2 / e).sum()
    df = mask.sum() - 1
    p = 1 - stats.chi2.cdf(stat, df)
    return stat, df, p

chi2_g, df_g, p_g = chi2_gof(sg)
chi2_l, df_l, p_l = chi2_gof(sl)
ks_stat, ks_p = stats.ks_2samp(sg, sl)

print("=" * 55)
print(f"Gaussian proposal  (sigma={sigma})")
print(f"  Acceptance rate : {acc_gauss:.3f}")
print(f"  chi2={chi2_g:.2f}, df={df_g}, p={p_g:.4f}")
print()
print(f"Laplace proposal   (lambda={lam})")
print(f"  Acceptance rate : {acc_laplace:.3f}")
print(f"  chi2={chi2_l:.2f}, df={df_l}, p={p_l:.4f}")
print()
print(f"KS two-sample test: stat={ks_stat:.4f}, p={ks_p:.4f}")
print("=" * 55)

# ================================================================== #
#  Figures
# ================================================================== #

# Fig 1 : target density
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(x_grid, pi_norm(x_grid), 'k-', lw=2)
ax.fill_between(x_grid, pi_norm(x_grid), alpha=0.15, color='purple')
ax.set_title(r"Target distribution $\pi(x)≈ e^{-(x^4-x^2)}$", fontsize=13)
ax.set_xlabel("x"); ax.set_ylabel("Density")
plt.tight_layout()
plt.show()
plt.close()

# Fig 2 : histograms vs true density
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
configs = [
    (axes[0], sg,  f"Gaussian (sigma={sigma})", "steelblue", acc_gauss, chi2_g, df_g, p_g),
    (axes[1], sl,  f"Laplace (lambda={lam})",   "darkorange", acc_laplace, chi2_l, df_l, p_l),
]
for ax, samp, title, col, acc, chi2, df, p in configs:
    ax.hist(samp, bins=70, density=True, alpha=0.5, color=col,
            edgecolor='white', lw=0.3, label="MCMC samples")
    ax.plot(x_grid, pi_norm(x_grid), 'k-', lw=2, label="Target density")
    ax.set_title(f"{title}\nAcc={acc:.2f}  chi2={chi2:.1f}, df={df}, p={p:.3f}", fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("Density")
    ax.legend(fontsize=8); ax.set_xlim(-2.5, 2.5)
plt.tight_layout()
plt.show()
plt.close()

# Fig 3 : trace plots
fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
for ax, samp, title, col in [
    (axes[0], samples_gauss[:3000],   f"Trace - Gauss (sigma={sigma})", "steelblue"),
    (axes[1], samples_laplace[:3000], f"Trace - Laplace (lambda={lam})", "darkorange"),
]:
    ax.plot(samp, lw=0.5, color=col, alpha=0.85)
    ax.set_ylabel("x"); ax.set_title(title)
    ax.axhline(0, color='gray', lw=0.5, ls='--')
axes[1].set_xlabel("Iteration")
plt.tight_layout()
plt.show()
plt.close()

# Fig 4 : autocorrelation
def acf(x, lags=300):
    x = x - x.mean()
    c = np.correlate(x, x, mode='full')
    c = c[c.size // 2:]
    return c[:lags] / c[0]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, samp, title, col in [
    (axes[0], sg,  f"ACF - Gauss (sigma={sigma})", "steelblue"),
    (axes[1], sl,  f"ACF - Laplace (lambda={lam})", "darkorange"),
]:
    a = acf(samp)
    ax.bar(range(len(a)), a, color=col, alpha=0.7, width=1.0)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_title(title); ax.set_xlabel("Lag"); ax.set_ylabel("ACF")
    ax.set_ylim(-0.15, 1.05)
plt.tight_layout()
plt.show()
plt.close()
