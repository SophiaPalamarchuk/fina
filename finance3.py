import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import shapiro

# =========================================================
# Налаштування
# =========================================================
DT = 0.01
T0 = 0.0
T1 = 1.0
t_grid = np.arange(T0, T1 + DT, DT)

K_REALIZATIONS = 150   # не менше 150
M_BS = 3000            # для Блека–Шоулза
M_HESTON = 5000        # для Хестона
SEED = 42

np.random.seed(SEED)

# =========================================================
# Допоміжні функції
# =========================================================
def safe_shapiro(sample, max_n=5000):
    sample = np.asarray(sample)
    if len(sample) > max_n:
        idx = np.random.choice(len(sample), size=max_n, replace=False)
        sample = sample[idx]
    stat, p_value = shapiro(sample)
    return stat, p_value

def print_shapiro_result(name, sample):
    stat, p_value = safe_shapiro(sample)
    print(f"{name}:")
    print(f"  Shapiro-Wilk statistic = {stat:.6f}")
    print(f"  p-value                = {p_value:.6f}")
    if p_value > 0.05:
        print("  Висновок: гіпотеза про нормальний розподіл НЕ відхиляється.\n")
    else:
        print("  Висновок: гіпотеза про нормальний розподіл відхиляється.\n")

def estimate_mean_variance(paths):
    mean_est = np.mean(paths, axis=0)
    var_est = np.var(paths, axis=0, ddof=1)
    return mean_est, var_est

def plot_paths_with_stats(t, paths, mean_est, var_est, title, ylabel, n_show=7):
    plt.figure(figsize=(10, 6))
    for i in range(min(n_show, len(paths))):
        plt.plot(t, paths[i], lw=1)

    plt.plot(t, mean_est, label="Середнє", lw=2)
    plt.plot(t, mean_est + np.sqrt(var_est), "--", label="+σ", lw=2)
    plt.plot(t, mean_est - np.sqrt(var_est), "--", label="-σ", lw=2)

    plt.title(title)
    plt.xlabel("t")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_hist_terminal(values, title):
    plt.figure(figsize=(8, 5))
    plt.hist(values, bins=20, edgecolor="black")
    plt.title(title)
    plt.xlabel("Значення")
    plt.ylabel("Частота")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# =========================================================
# Вінерівський процес W1
# W1(M,t) = sqrt(2) * sum eta_k * sin((k-1/2)πt) / (π(k-1/2))
# =========================================================
def simulate_w1_single(M, t):
    k = np.arange(1, M + 1)
    eta = np.random.normal(0, 1, size=M)

    denom = np.pi * (k - 0.5)
    basis = np.sin(np.outer(k - 0.5, np.pi * t))

    w = np.sqrt(2) * np.sum((eta / denom)[:, None] * basis, axis=0)
    return w, eta

def simulate_w1_many(M, t, K):
    paths = []
    etas_all = []

    for _ in range(K):
        w, eta = simulate_w1_single(M, t)
        paths.append(w)
        etas_all.append(eta)

    return np.array(paths), np.array(etas_all)

# =========================================================
# Побудова корельованих вінерівських процесів для Хестона
# W2 = rho*W1 + sqrt(1-rho^2)*W3
# =========================================================
def correlate_brownian_paths(w1_paths, w3_paths, rho):
    return rho * w1_paths + np.sqrt(1 - rho**2) * w3_paths

# =========================================================
# Завдання 1. Модель Блека–Шоулза
# dS(t) = mu*S(t)dt + sqrt(sigma)*S(t)dW(t)
# =========================================================
def simulate_black_scholes(K=150, M=3000, dt=0.01, mu=0.08, sigma=0.04):
    w_paths, etas = simulate_w1_many(M, t_grid, K)

    print("=" * 70)
    print("ЗАВДАННЯ 1. МОДЕЛЬ БЛЕКА–ШОУЛЗА")
    print("=" * 70)

    print_shapiro_result("eta_i для вінерівського процесу W", etas.ravel())

    # Початкові значення S0: можна брати рівномірний або нормальний розподіл
    # Тут беремо рівномірний розподіл поблизу 100
    S0 = np.random.uniform(95, 105, size=K)

    s_paths = np.zeros((K, len(t_grid)))
    s_paths[:, 0] = S0

    for j in range(K):
        for n in range(len(t_grid) - 1):
            dW = w_paths[j, n + 1] - w_paths[j, n]
            s_paths[j, n + 1] = s_paths[j, n] + mu * s_paths[j, n] * dt + np.sqrt(sigma) * s_paths[j, n] * dW

    mean_w, var_w = estimate_mean_variance(w_paths)
    mean_s, var_s = estimate_mean_variance(s_paths)

    print(f"Середнє значення W(1): {mean_w[-1]:.6f}")
    print(f"Дисперсія W(1):        {var_w[-1]:.6f}")
    print(f"Середнє значення S(1): {mean_s[-1]:.6f}")
    print(f"Дисперсія S(1):        {var_s[-1]:.6f}\n")

    plot_paths_with_stats(
        t_grid, w_paths, mean_w, var_w,
        title="Вінерівський процес: реалізації, середнє та дисперсія",
        ylabel="W(t)"
    )

    plot_paths_with_stats(
        t_grid, s_paths, mean_s, var_s,
        title="Модель Блека–Шоулза: траєкторії ціни акцій",
        ylabel="S(t)"
    )

    plot_hist_terminal(s_paths[:, -1], "Гістограма значень S(T) для моделі Блека–Шоулза")

    return {
        "W_paths": w_paths,
        "S_paths": s_paths,
        "mean_W": mean_w,
        "var_W": var_w,
        "mean_S": mean_s,
        "var_S": var_s
    }

# =========================================================
# Завдання 2. Модель Хестона
# dS(t) = mu*S(t)dt + sqrt(sigma(t))*S(t)dW1(t)
# dσ(t) = k*(theta - σ(t))dt + eps*sqrt(σ(t))dW2(t)
# =========================================================
def simulate_heston_one_case(K=150, M=5000, dt=0.01, mu=0.4, kappa=2.0, theta=0.1, eps=1.3, rho=0.0):
    # W1 і W3 незалежні
    w1_paths, eta1 = simulate_w1_many(M, t_grid, K)
    w3_paths, eta3 = simulate_w1_many(M, t_grid, K)

    # Створюємо W2 з потрібною кореляцією
    w2_paths = correlate_brownian_paths(w1_paths, w3_paths, rho)

    S0 = np.random.uniform(0.9, 1.1, size=K)
    sigma0 = np.random.uniform(0.05, 0.15, size=K)

    s_paths = np.zeros((K, len(t_grid)))
    sigma_paths = np.zeros((K, len(t_grid)))

    s_paths[:, 0] = S0
    sigma_paths[:, 0] = sigma0

    for j in range(K):
        for n in range(len(t_grid) - 1):
            dW1 = w1_paths[j, n + 1] - w1_paths[j, n]
            dW2 = w2_paths[j, n + 1] - w2_paths[j, n]

            sigma_now = max(sigma_paths[j, n], 0.0)
            s_now = s_paths[j, n]

            s_next = s_now + mu * s_now * dt + np.sqrt(sigma_now) * s_now * dW1
            sigma_next = sigma_now + kappa * (theta - sigma_now) * dt + eps * np.sqrt(sigma_now) * dW2

            s_paths[j, n + 1] = s_next
            sigma_paths[j, n + 1] = max(sigma_next, 0.0)

    return {
        "W1_paths": w1_paths,
        "W2_paths": w2_paths,
        "S_paths": s_paths,
        "sigma_paths": sigma_paths,
        "eta1": eta1,
        "eta3": eta3
    }

def run_heston_experiment():
    print("=" * 70)
    print("ЗАВДАННЯ 2. МОДЕЛЬ ХЕСТОНА")
    print("=" * 70)

    # Параметри з таблиці
    param_sets = [
        {"mu": 0.4, "kappa": 2.0, "theta": 0.1, "eps": 1.3},
        {"mu": -0.3, "kappa": 1.0, "theta": 0.9, "eps": 0.7},
        {"mu": 1.1, "kappa": -0.5, "theta": -0.7, "eps": -0.5},
    ]

    for idx, params in enumerate(param_sets, start=1):
        print(f"\n--- Набір параметрів {idx} ---")
        print(params)

        result = simulate_heston_one_case(
            K=K_REALIZATIONS,
            M=M_HESTON,
            dt=DT,
            mu=params["mu"],
            kappa=params["kappa"],
            theta=params["theta"],
            eps=params["eps"],
            rho=0.0
        )

        print_shapiro_result("eta_i для побудови вінерівського процесу", result["eta1"].ravel())

        mean_w1, var_w1 = estimate_mean_variance(result["W1_paths"])
        mean_w2, var_w2 = estimate_mean_variance(result["W2_paths"])
        mean_s, var_s = estimate_mean_variance(result["S_paths"])
        mean_sigma, var_sigma = estimate_mean_variance(result["sigma_paths"])

        print(f"mean(W1(1))    = {mean_w1[-1]:.6f}")
        print(f"var(W1(1))     = {var_w1[-1]:.6f}")
        print(f"mean(S(1))     = {mean_s[-1]:.6f}")
        print(f"var(S(1))      = {var_s[-1]:.6f}")
        print(f"mean(sigma(1)) = {mean_sigma[-1]:.6f}")
        print(f"var(sigma(1))  = {var_sigma[-1]:.6f}")

        # Графік вінерівського процесу
        plot_paths_with_stats(
            t_grid, result["W1_paths"], mean_w1, var_w1,
            title=f"Хестон: вінерівський процес W1, набір {idx}",
            ylabel="W1(t)"
        )

        # Графік ціни акції
        plot_paths_with_stats(
            t_grid, result["S_paths"], mean_s, var_s,
            title=f"Хестон: траєкторії ціни акцій, набір {idx}",
            ylabel="S(t)"
        )

        # Графік волатильності
        plot_paths_with_stats(
            t_grid, result["sigma_paths"], mean_sigma, var_sigma,
            title=f"Хестон: траєкторії волатильності, набір {idx}",
            ylabel="sigma(t)"
        )

        plot_hist_terminal(result["S_paths"][:, -1], f"Гістограма S(T), модель Хестона, набір {idx}")
        plot_hist_terminal(result["sigma_paths"][:, -1], f"Гістограма sigma(T), модель Хестона, набір {idx}")

# =========================================================
# Головна частина
# =========================================================
if __name__ == "__main__":
    # Завдання 1
    bs_result = simulate_black_scholes(
        K=K_REALIZATIONS,
        M=M_BS,
        dt=DT,
        mu=0.08,
        sigma=0.04
    )

    # Завдання 2
    run_heston_experiment()