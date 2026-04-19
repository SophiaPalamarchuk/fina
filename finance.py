import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import shapiro, pearsonr

# =========================
# Налаштування
# =========================
DT = 0.01
T0 = 0.0
T1 = 1.0
t_grid = np.arange(T0, T1 + DT, DT)

K_REALIZATIONS = 150      # не менше 150
M_LIST = [1000, 3000, 10000]
SEED = 42

np.random.seed(SEED)

# =========================
# Допоміжні функції
# =========================
def safe_shapiro(sample, max_n=5000):
    """
    Shapiro-Wilk краще застосовувати не до дуже великих вибірок.
    Якщо вибірка більша за max_n, беремо випадкову підвибірку.
    """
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
    """
    paths: масив форми (K, N)
    """
    mean_est = np.mean(paths, axis=0)
    var_est = np.var(paths, axis=0, ddof=1)
    return mean_est, var_est

def plot_paths_with_stats(t, paths, mean_est, var_est, title, n_show=7):
    plt.figure(figsize=(10, 6))
    for i in range(min(n_show, len(paths))):
        plt.plot(t, paths[i], lw=1)

    plt.plot(t, mean_est, label="Середнє", lw=2)
    plt.plot(t, mean_est + np.sqrt(var_est), "--", label="+sqrt(var)", lw=2)
    plt.plot(t, mean_est - np.sqrt(var_est), "--", label="-sqrt(var)", lw=2)

    plt.title(title)
    plt.xlabel("t")
    plt.ylabel("W(t)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

def check_increments_normality(paths, name):
    """
    Перевіряємо нормальність приростів.
    """
    increments = np.diff(paths, axis=1).ravel()
    stat, p_value = safe_shapiro(increments)
    print(f"Перевірка приростів для {name}:")
    print(f"  Shapiro-Wilk statistic = {stat:.6f}")
    print(f"  p-value                = {p_value:.6f}")
    if p_value > 0.05:
        print("  Висновок: прирости узгоджуються з нормальним розподілом.\n")
    else:
        print("  Висновок: прирости НЕ узгоджуються з нормальним розподілом.\n")

# =========================
# Завдання 1
# W1(M,t) = sqrt(2) * sum_{k=1}^M eta_k * sin((k-1/2)πt) / (π(k-1/2))
# =========================
def simulate_w1_single(M, t):
    k = np.arange(1, M + 1)
    eta = np.random.normal(0, 1, size=M)

    denom = np.pi * (k - 0.5)                  # (M,)
    basis = np.sin(np.outer(k - 0.5, np.pi * t))  # (M, N)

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

# =========================
# Завдання 2
# W3(M,t) = t*eta0 + sqrt(2) * sum_{i=1}^M [
#             eta1_i * sin(2πit)/(2πi) + eta2_i * (1-cos(2πit))/(2πi)
#          ]
# =========================
def simulate_w3_single(M, t):
    i = np.arange(1, M + 1)
    eta0 = np.random.normal(0, 1)
    eta1 = np.random.normal(0, 1, size=M)
    eta2 = np.random.normal(0, 1, size=M)

    denom = 2 * np.pi * i  # (M,)
    sin_part = np.sin(np.outer(i, 2 * np.pi * t)) / denom[:, None]
    cos_part = (1 - np.cos(np.outer(i, 2 * np.pi * t))) / denom[:, None]

    w = t * eta0 + np.sqrt(2) * np.sum(eta1[:, None] * sin_part + eta2[:, None] * cos_part, axis=0)
    return w, eta0, eta1, eta2

def simulate_w3_many(M, t, K):
    paths = []
    eta1_all = []
    eta2_all = []

    for _ in range(K):
        w, eta0, eta1, eta2 = simulate_w3_single(M, t)
        paths.append(w)
        eta1_all.append(eta1)
        eta2_all.append(eta2)

    return np.array(paths), np.array(eta1_all), np.array(eta2_all)

# =========================
# Завдання 3
# W2(M,t) = t*eta0 + sqrt(2) * sum_{i=1}^M eta_i * sin(iπt)/(iπ)
# =========================
def simulate_w2_single(M, t):
    i = np.arange(1, M + 1)
    eta0 = np.random.normal(0, 1)
    eta = np.random.normal(0, 1, size=M)

    denom = i * np.pi
    basis = np.sin(np.outer(i, np.pi * t)) / denom[:, None]

    w = t * eta0 + np.sqrt(2) * np.sum(eta[:, None] * basis, axis=0)
    return w, eta0, eta

def simulate_w2_many(M, t, K):
    paths = []
    etas_all = []

    for _ in range(K):
        w, eta0, eta = simulate_w2_single(M, t)
        paths.append(w)
        etas_all.append(eta)

    return np.array(paths), np.array(etas_all)

# =========================
# Основна частина
# =========================
def task_1():
    print("=" * 70)
    print("ЗАВДАННЯ 1: моделювання W1")
    print("=" * 70)

    for M in M_LIST:
        print(f"\n--- M = {M} ---")

        paths, etas = simulate_w1_many(M, t_grid, K_REALIZATIONS)

        # Перевірка нормальності eta_k
        all_eta = etas.ravel()
        print_shapiro_result(f"eta_k для W1 при M={M}", all_eta)

        # Перевірка нормальності приростів
        check_increments_normality(paths, f"W1, M={M}")

        # Оцінки середнього та дисперсії
        mean_est, var_est = estimate_mean_variance(paths)

        print(f"Оцінка mean(W(1)) = {mean_est[-1]:.6f}")
        print(f"Оцінка var(W(1))  = {var_est[-1]:.6f}")
        print("Теоретично для вінерівського процесу: E[W(t)] = 0, Var[W(t)] = t\n")

        plot_paths_with_stats(
            t_grid, paths, mean_est, var_est,
            title=f"W1: реалізації, середнє та дисперсія (M={M})"
        )

def task_2():
    print("=" * 70)
    print("ЗАВДАННЯ 2: моделювання W3")
    print("=" * 70)

    for M in M_LIST:
        print(f"\n--- M = {M} ---")

        paths, eta1_all, eta2_all = simulate_w3_many(M, t_grid, K_REALIZATIONS)

        # Перевірка нормальності eta1_i та eta2_i
        eta1_flat = eta1_all.ravel()
        eta2_flat = eta2_all.ravel()

        print_shapiro_result(f"eta1_i для W3 при M={M}", eta1_flat)
        print_shapiro_result(f"eta2_i для W3 при M={M}", eta2_flat)

        # Перевірка незалежності через коефіцієнт кореляції
        corr, p_corr = pearsonr(eta1_flat[:5000], eta2_flat[:5000])
        print(f"Кореляція між eta1_i та eta2_i при M={M}:")
        print(f"  Pearson r = {corr:.6f}")
        print(f"  p-value   = {p_corr:.6f}")
        print("  Якщо |r| близьке до 0, послідовності можна вважати незалежними.\n")

        # Перевірка приростів
        check_increments_normality(paths, f"W3, M={M}")

        # Оцінки середнього та дисперсії
        mean_est, var_est = estimate_mean_variance(paths)

        print(f"Оцінка mean(W(1)) = {mean_est[-1]:.6f}")
        print(f"Оцінка var(W(1))  = {var_est[-1]:.6f}")
        print("Теоретично для вінерівського процесу: E[W(t)] = 0, Var[W(t)] = t\n")

        plot_paths_with_stats(
            t_grid, paths, mean_est, var_est,
            title=f"W3: реалізації, середнє та дисперсія (M={M})"
        )

def task_3():
    print("=" * 70)
    print("ЗАВДАННЯ 3: моделювання W2")
    print("=" * 70)

    for M in M_LIST:
        print(f"\n--- M = {M} ---")

        paths, etas = simulate_w2_many(M, t_grid, K_REALIZATIONS)

        # Перевірка нормальності eta_i
        eta_flat = etas.ravel()
        print_shapiro_result(f"eta_i для W2 при M={M}", eta_flat)

        # Перевірка приростів
        check_increments_normality(paths, f"W2, M={M}")

        # Оцінки середнього та дисперсії
        mean_est, var_est = estimate_mean_variance(paths)

        print(f"Оцінка mean(W(1)) = {mean_est[-1]:.6f}")
        print(f"Оцінка var(W(1))  = {var_est[-1]:.6f}")
        print("Теоретично для вінерівського процесу: E[W(t)] = 0, Var[W(t)] = t\n")

        plot_paths_with_stats(
            t_grid, paths, mean_est, var_est,
            title=f"W2: реалізації, середнє та дисперсія (M={M})"
        )

def compare_w1_w2(M=3000):
    """
    Порівняння реалізацій із завдань 1 і 3 при однаковому M.
    """
    print("=" * 70)
    print(f"ПОРІВНЯННЯ W1 та W2 при M={M}")
    print("=" * 70)

    paths_w1, _ = simulate_w1_many(M, t_grid, K_REALIZATIONS)
    paths_w2, _ = simulate_w2_many(M, t_grid, K_REALIZATIONS)

    mean_w1, var_w1 = estimate_mean_variance(paths_w1)
    mean_w2, var_w2 = estimate_mean_variance(paths_w2)

    plt.figure(figsize=(10, 6))
    plt.plot(t_grid, mean_w1, label="mean W1", lw=2)
    plt.plot(t_grid, mean_w2, label="mean W2", lw=2)
    plt.plot(t_grid, var_w1, "--", label="var W1", lw=2)
    plt.plot(t_grid, var_w2, "--", label="var W2", lw=2)
    plt.title(f"Порівняння оцінок для W1 та W2 (M={M})")
    plt.xlabel("t")
    plt.ylabel("value")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    task_1()
    task_2()
    task_3()
    compare_w1_w2(M=3000)