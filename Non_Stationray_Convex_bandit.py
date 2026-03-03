import numpy as np
import matplotlib.pyplot as plt
import random
GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)
random.seed(GLOBAL_SEED)
# ===============================
# Setup
# ===============================
T = 100            # time horizon
d = 5              # dimension
delta = 0.1         # gradient perturbation
epsilon = 0.005      # meta-algorithm learning rate
N_pbgd = 20         # number of experts
H_pbgd = np.linspace(0.005, 0.04, N_pbgd)  # expert step sizes evenly spread
H_bgd = [0.02]       # BGD step size
num_runs = 10       # number of seeds for smoothing

# ===============================
# Synthetic Datasets (vector outputs)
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
# Gradient Estimators
# ===============================
import numpy as np

def clip_gradient(g_hat, max_norm=10.0):
    """
    Clips a gradient vector to have at most max_norm magnitude.

    Args:
        g_hat (np.ndarray): The gradient vector.
        max_norm (float): Maximum allowed norm of the gradient.

    Returns:
        np.ndarray: Clipped gradient vector.
    """
    norm = np.linalg.norm(g_hat)
    if norm > max_norm:
        g_hat = g_hat * (max_norm / norm)
    return g_hat
def one_point(y_t, t, a_func):
    s_t = np.random.choice([-1, 1], size=d)
    x_t = y_t + delta * s_t
    f = 0.5 * np.sum((x_t - a_func(t))**2)
    g_hat = (d / delta) * f * s_t
    g_hat_clipped = clip_gradient(g_hat)
    return x_t, g_hat_clipped, f

def two_point(y_t, t, a_func):
    s_t = np.random.choice([-1, 1], size=d)
    x1, x2 = y_t + delta*s_t, y_t - delta*s_t
    f1, f2 = 0.5*np.sum((x1 - a_func(t))**2), 0.5*np.sum((x2 - a_func(t))**2)
    g_hat = (d / (2 * delta)) * (f1 - f2) * s_t
    f = 0.5 * (f1 + f2)
    return (x1, x2), g_hat, f

# ===============================
# BGD Algorithm
# ===============================
def run_BGD(a_func, method="one-point", seed=None):
    if seed is not None:
        np.random.seed(seed)
    y = np.zeros(d)
    cum_loss = []
    total = 0
    for t in range(T):
        if method=="one-point":
            x_t, g_hat, loss = one_point(y, t, a_func)
        else:
            x_t, g_hat, loss = two_point(y, t, a_func)
        y -= H_bgd[0] * g_hat
        total += loss
        cum_loss.append(total)
    return np.array(cum_loss)

# ===============================
# PBGD Algorithm
# ===============================
def run_PBGD(a_func, method="one-point", seed=None):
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
            x_t, g_hat, loss = one_point(y_t, t, a_func)
        else:
            x_t, g_hat, loss = two_point(y_t, t, a_func)

        # Expert-wise updates and surrogate loss
        surrogate = np.zeros(N_pbgd)
        for i in range(N_pbgd):
            if method=="one-point":
                _, g_hat_i, _ = one_point(experts_y[i], t, a_func)
            else:
                _, g_hat_i, _ = two_point(experts_y[i], t, a_func)
            experts_y[i] -= H_pbgd[i] * g_hat_i
            surrogate[i] = np.dot(g_hat_i, experts_y[i])

        # Update expert weights
        log_weights = np.log(weights + 1e-12) - epsilon * surrogate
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
    "PBGD1": lambda f, seed=None: run_PBGD(f, "one-point", seed=seed),
    "PBGD2": lambda f, seed=None: run_PBGD(f, "two-point", seed=seed)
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

plt.suptitle("Cumulative Loss of BGD and PBGD on Multi-Dimensional Datasets\nMean ± Std over Multiple Runs")
plt.show()