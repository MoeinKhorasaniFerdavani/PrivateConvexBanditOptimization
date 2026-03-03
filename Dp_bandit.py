import numpy as np
import matplotlib.pyplot as plt
import random

# ===============================
# Setup
# ===============================
GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)
random.seed(GLOBAL_SEED)

T = 1000            # time horizon
d = 5              # dimension
delta = 0.1        # gradient perturbation
epsilon_meta = 0.005      # meta-algorithm learning rate
N_pbgd = 20        # number of experts
H_pbgd = np.linspace(0.005, 0.04, N_pbgd)  # expert step sizes
H_bgd = [0.02]     # BGD step size
num_runs = 10      # number of seeds for smoothing
K_tp = 5           # top-K experts for TPBGD refinement

# Differential Privacy parameters
max_grad_norm = 5.0
sigma = 0.05  # Gaussian noise scale

# ===============================
# Synthetic Datasets
# ===============================
def synGradual(t):
    return np.sin(np.pi * t / T) * np.ones(d)

def synAbrupt(t):
    return (-1.0 if t < T//2 else 1.0) * np.ones(d)

def hyperplane(t):
    return np.cos(2 * np.pi * t / T) * np.ones(d)

datasets = {
    "synGradual": synGradual,
    "synAbrupt": synAbrupt,
    "hyperplane": hyperplane
}

# ===============================
# Gradient Helpers
# ===============================
def clip_gradient(g_hat, max_norm=max_grad_norm):
    norm = np.linalg.norm(g_hat)
    if norm > max_norm:
        g_hat = g_hat * (max_norm / norm)
    return g_hat

def add_dp_noise(g_hat, sigma=sigma):
    noise = np.random.normal(loc=0.0, scale=sigma, size=g_hat.shape)
    return g_hat + noise

# ===============================
# Gradient Estimators
# ===============================
def one_point(y_t, t, a_func, dp=False, sigma_val=sigma):
    s_t = np.random.choice([-1, 1], size=d)
    x_t = y_t + delta * s_t
    f = 0.5 * np.sum((x_t - a_func(t))**2)
    g_hat = (d / delta) * f * s_t
    g_hat = clip_gradient(g_hat)
    if dp:
        g_hat = add_dp_noise(g_hat, sigma_val)
    return x_t, g_hat, f

def two_point(y_t, t, a_func, dp=False, sigma_val=sigma):
    s_t = np.random.choice([-1, 1], size=d)
    x1, x2 = y_t + delta*s_t, y_t - delta*s_t
    f1, f2 = 0.5*np.sum((x1 - a_func(t))**2), 0.5*np.sum((x2 - a_func(t))**2)
    g_hat = (d / (2 * delta)) * (f1 - f2) * s_t
    g_hat = clip_gradient(g_hat)
    if dp:
        g_hat = add_dp_noise(g_hat, sigma_val)
    f = 0.5 * (f1 + f2)
    return (x1, x2), g_hat, f

# ===============================
# BGD Algorithms
# ===============================
def run_BGD(a_func, method="one-point", seed=None):
    if seed is not None:
        np.random.seed(seed)
    y = np.zeros(d)
    cum_loss = []
    total = 0
    for t in range(T):
        if method=="one-point":
            _, g_hat, loss = one_point(y, t, a_func)
        else:
            _, g_hat, loss = two_point(y, t, a_func)
        y -= H_bgd[0] * g_hat
        total += loss
        cum_loss.append(total)
    return np.array(cum_loss)

# ===============================
# PBGD Algorithms (with optional DP)
# ===============================
def run_PBGD(a_func, method="one-point", seed=None, dp=False):
    if seed is not None:
        np.random.seed(seed)
    experts_y = np.zeros((N_pbgd, d))
    weights = np.array([(N_pbgd+1)/N_pbgd * (1/((i+1)*(i+2))) for i in range(N_pbgd)])
    weights /= np.sum(weights)
    cum_loss = []
    total = 0

    for t in range(T):
        # Weighted combination
        y_t = np.dot(weights, experts_y)
        if method=="one-point":
            _, g_hat, loss = one_point(y_t, t, a_func, dp=dp)
        else:
            _, g_hat, loss = two_point(y_t, t, a_func, dp=dp)

        # Expert-wise updates
        surrogate = np.zeros(N_pbgd)
        for i in range(N_pbgd):
            if method=="one-point":
                _, g_hat_i, _ = one_point(experts_y[i], t, a_func, dp=dp)
            else:
                _, g_hat_i, _ = two_point(experts_y[i], t, a_func, dp=dp)
            experts_y[i] -= H_pbgd[i] * g_hat_i
            surrogate[i] = np.dot(g_hat_i, experts_y[i])

        # Update weights
        log_weights = np.log(weights + 1e-12) - epsilon_meta * surrogate
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights) / np.sum(np.exp(log_weights))

        total += loss
        cum_loss.append(total)
    return np.array(cum_loss)

# ===============================
# TPBGD Algorithms (Top-K Refinement)
# ===============================
def run_TPBGD(a_func, method="one-point", seed=None, dp=False, K_tp=5):
    """
    Two-Phase Bandit Gradient Descent (TPBGD) with optional Differential Privacy.

    Args:
        a_func: Target function for the synthetic dataset.
        method: "one-point" or "two-point" gradient estimator.
        seed: Random seed.
        dp: If True, add Gaussian DP noise.
        K_tp: Number of top experts to refine in phase 2.

    Returns:
        cum_loss: Cumulative loss over T steps.
    """
    if seed is not None:
        np.random.seed(seed)

    # Initialize experts and weights
    experts_y = np.zeros((N_pbgd, d))
    weights = np.array([(N_pbgd + 1) / N_pbgd * (1 / ((i + 1) * (i + 2))) for i in range(N_pbgd)])
    weights /= np.sum(weights)

    cum_loss = []
    total = 0

    for t in range(T):
        # ----------------------------
        # Weighted combination for meta-algorithm
        # ----------------------------
        y_t = np.dot(weights, experts_y)
        if method == "one-point":
            _, g_hat, loss = one_point(y_t, t, a_func, dp=dp)
        else:
            _, g_hat, loss = two_point(y_t, t, a_func, dp=dp)

        # ----------------------------
        # Phase 1: update all experts normally
        # ----------------------------
        surrogate = np.zeros(N_pbgd)
        for i in range(N_pbgd):
            if method == "one-point":
                _, g_hat_i, _ = one_point(experts_y[i], t, a_func, dp=dp)
            else:
                _, g_hat_i, _ = two_point(experts_y[i], t, a_func, dp=dp)

            experts_y[i] -= H_pbgd[i] * g_hat_i
            surrogate[i] = np.dot(g_hat_i, experts_y[i])

        # ----------------------------
        # Phase 2: Top-K refinement using three-point median
        # ----------------------------
        topk_idx = np.argsort(surrogate)[:K_tp]  # select K experts with lowest surrogate
        for i in topk_idx:
            refined_delta = delta / 2
            s_t = np.random.choice([-1, 1], size=d)

            # Three points: center, positive, negative
            x_center = experts_y[i]
            x_pos = x_center + refined_delta * s_t
            x_neg = x_center - refined_delta * s_t

            # Compute losses
            f_center = 0.5 * np.sum((x_center - a_func(t))**2)
            f_pos = 0.5 * np.sum((x_pos - a_func(t))**2)
            f_neg = 0.5 * np.sum((x_neg - a_func(t))**2)

            # Median of three for stable reference
            f_median = np.median([f_center, f_pos, f_neg])

            # Compute refined gradient using two-point difference (pos - neg)
            g_hat_ref = (d / (2 * refined_delta)) * (f_pos - f_neg) * s_t
            g_hat_ref = clip_gradient(g_hat_ref)

            if dp:
                # DP noise scaled for TP refinement
                g_hat_ref = add_dp_noise(g_hat_ref, sigma=np.sqrt(3/2) * sigma)

            # Update expert
            experts_y[i] -= H_pbgd[i] * g_hat_ref
            surrogate[i] = np.dot(g_hat_ref, experts_y[i])

        # ----------------------------
        # Update expert weights (meta-algorithm)
        # ----------------------------
        log_weights = np.log(weights + 1e-12) - epsilon_meta * surrogate
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights) / np.sum(np.exp(log_weights))

        total += loss
        cum_loss.append(total)

    return np.array(cum_loss)
# ===============================
# Methods Dictionary
# ===============================
methods = {
    "BGD1": lambda f, seed=None: run_BGD(f, "one-point", seed=seed),
    "BGD2": lambda f, seed=None: run_BGD(f, "two-point", seed=seed),
    "PBGD1_DP": lambda f, seed=None: run_PBGD(f, "one-point", seed=seed, dp=True),
    "PBGD2_DP": lambda f, seed=None: run_PBGD(f, "two-point", seed=seed, dp=True),
    "TPBGD1": lambda f, seed=None: run_TPBGD(f, "one-point", seed=seed, dp=True),
    "TPBGD2": lambda f, seed=None: run_TPBGD(f, "two-point", seed=seed, dp=True)
}

# ===============================
# Run Experiments & Compute Mean + Std
# ===============================
fig, axs = plt.subplots(1, 3, figsize=(18, 5))

for idx, (name, a_func) in enumerate(datasets.items()):
    for mname, func in methods.items():
        all_runs = []
        for r in range(num_runs):
            all_runs.append(func(a_func, seed=42+r))
        all_runs = np.array(all_runs)
        mean_loss = all_runs.mean(axis=0)
        std_loss = all_runs.std(axis=0)
        axs[idx].plot(mean_loss, label=mname)
        axs[idx].fill_between(np.arange(T), mean_loss - std_loss, mean_loss + std_loss, alpha=0.2)
    axs[idx].set_title(name)
    axs[idx].set_xlabel("Time")
    axs[idx].set_ylabel("Cumulative Loss")
    axs[idx].grid(True)
    axs[idx].legend()

plt.suptitle("Cumulative Loss of All BGD / PBGD / TPBGD Algorithms with DP\nMean ± Std over Multiple Runs")
plt.show()